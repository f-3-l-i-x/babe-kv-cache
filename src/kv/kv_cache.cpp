// kv_cache: port of llama_kv_cache (src/llama-kv-cache.cpp at 32da68d):
// metadata, tensor data (cpy_k/cpy_v/get_k/get_v) and immediate stream
// copies. Deviations: docs/semantics.md (S-18 ff.).
#include <babe_kv/allocator.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/ops.hpp>
#include <babe_kv/version.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "digest.hpp"

namespace babe::kv {

namespace {

constexpr pos_t pos_inf = std::numeric_limits<pos_t>::max();

// llama.h: p0 < 0 -> 0, p1 < 0 -> infinity
void normalize_range(pos_t& p0, pos_t& p1) noexcept {
  if (p0 < 0) {
    p0 = 0;
  }
  if (p1 < 0) {
    p1 = pos_inf;
  }
}

uint32_t round_up(uint32_t x, uint32_t n) noexcept {
  const uint64_t r = (static_cast<uint64_t>(x) + n - 1) / n * n;
  return r > std::numeric_limits<uint32_t>::max() ? std::numeric_limits<uint32_t>::max()
                                                  : static_cast<uint32_t>(r);
}

size_t align_up(size_t x) {
  const size_t a = buffer_alignment;
  if (x > detail::max_object_bytes - (a - 1)) {
    throw error(errc::invalid_arg, "kv_cache: cache size overflows");
  }
  return (x + a - 1) / a * a;
}

size_t tensor_bytes(dtype t, const std::array<int64_t, 4>& ne) {
  size_t bytes = row_bytes(t, ne[0]);
  for (size_t d = 1; d < 4; ++d) {
    if (!detail::checked_mul(bytes, static_cast<size_t>(ne[d]), bytes)) {
      throw error(errc::invalid_arg, "kv_cache: tensor size overflows");
    }
  }
  return bytes;
}

[[noreturn]] void fail_invariant(const std::string& msg) {
  throw error(errc::internal, "kv_cache invariant violated: " + msg);
}

// The K or V rows of a ubatch as a 2-D view {n_embd, n_tokens} with dense
// rows. Accepted inputs (f32 or f16): {n_embd, n_tokens, 1, 1} (plan 5) or
// {head_dim, n_head_kv, n_tokens, 1} with packed heads (nb[1] ==
// row_bytes(head_dim), llama_kv_cache::cpy_k/cpy_v). The token stride is free.
bool token_rows(const tensor_view& cur, int64_t head_dim, int64_t n_head_kv, int64_t n_tokens,
                tensor_view& rows) noexcept {
  if (cur.data == nullptr || (cur.type != dtype::f32 && cur.type != dtype::f16) || cur.ne[3] != 1) {
    return false;
  }
  const size_t es = cur.type == dtype::f32 ? sizeof(float) : sizeof(uint16_t);
  const int64_t n_embd = head_dim * n_head_kv;
  size_t stride = 0;
  if (cur.ne[0] == head_dim && cur.ne[1] == n_head_kv && cur.ne[2] == n_tokens && cur.nb[0] == es &&
      (n_head_kv == 1 || cur.nb[1] == static_cast<size_t>(head_dim) * es)) {
    stride = cur.nb[2];
  } else if (cur.ne[0] == n_embd && cur.ne[1] == n_tokens && cur.ne[2] == 1 && cur.nb[0] == es) {
    stride = cur.nb[1];
  } else {
    return false;
  }
  if (n_tokens > 1 && stride < static_cast<size_t>(n_embd) * es) {
    return false;  // rows would overlap
  }
  rows = tensor_view{};
  rows.data = cur.data;
  rows.type = cur.type;
  rows.ne = {n_embd, n_tokens, 1, 1};
  rows.nb = {es, stride, 0, 0};
  return true;
}

// Rows [first, first + n) of a 2-D view from token_rows.
tensor_view row_range(const tensor_view& rows, int64_t first, int64_t n) noexcept {
  tensor_view v = rows;
  v.data = static_cast<std::byte*>(rows.data) + static_cast<size_t>(first) * rows.nb[1];
  v.ne[1] = n;
  return v;
}

// Stream s of a cache tensor (ne[2] = streams).
tensor_view stream_of(const tensor_view& t, uint32_t s) noexcept {
  tensor_view v = t;
  v.data = static_cast<std::byte*>(t.data) + static_cast<size_t>(s) * t.nb[2];
  v.ne[2] = 1;
  return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// slot_info

bool kv_cache::slot_info::is_contiguous() const noexcept {
  for (const auto& v : idxs) {
    for (size_t k = 1; k < v.size(); ++k) {
      if (v[k] != v[k - 1] + 1) {
        return false;
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// construction

kv_cache::kv_cache(const model_memory_spec& spec, const memory_params& params,
                   const layer_filter& filter, uint32_t kv_size_override, uint32_t n_swa,
                   swa_type swa)
    : spec_(spec),
      params_(params),
      kv_size_(kv_size_override != 0 ? kv_size_override : params.kv_size),
      n_stream_(params.n_stream()) {
  params_.validate(spec_);

  std::vector<int32_t> ids;
  bool has_full = false;
  bool has_swa = false;
  for (size_t i = 0; i < spec_.layers.size(); ++i) {
    const auto il = static_cast<int32_t>(i);
    const layer_kind k = spec_.layers[i].kind;
    if (!is_attention(k) || (filter && !filter(il))) {
      continue;
    }
    ids.push_back(il);
    has_full = has_full || k == layer_kind::attn_full;
    has_swa = has_swa || k == layer_kind::attn_swa;
  }

  if (!is_valid(swa)) {
    throw error(errc::invalid_arg, "kv_cache: invalid swa_type");
  }
  if (swa == swa_type::none && n_swa == 0 && has_swa && !has_full) {
    swa = spec_.swa;  // pure SWA model (plan 4.3 rule 5)
    n_swa = spec_.n_swa;
  }
  if (swa == swa_type::none && n_swa != 0) {
    throw error(errc::invalid_arg, "kv_cache: n_swa > 0 needs a swa_type");
  }
  if (swa != swa_type::none && n_swa == 0) {
    throw error(errc::invalid_arg, "kv_cache: a sliding window needs n_swa >= 1");
  }
  if (has_full && has_swa) {
    throw error(errc::invalid_arg,
                "kv_cache: attn_full and attn_swa layers mixed in one cache (use kv_cache_iswa)");
  }
  if (swa != swa_type::none && has_full) {
    throw error(errc::invalid_arg, "kv_cache: a sliding window cannot apply to attn_full layers");
  }
  n_swa_ = n_swa;
  swa_ = swa;

  // layout: one buffer, tensors 64-byte aligned
  struct plan_t {
    int32_t il;
    std::array<int64_t, 4> ne_k, ne_v;
    size_t off_k, off_v;
  };
  std::vector<plan_t> plan;
  size_t total = 0;
  const auto kv = static_cast<int64_t>(kv_size_);
  const auto ns = static_cast<int64_t>(n_stream_);
  // like llama.cpp, a transposed V has n_embd_v_gqa_max rows in every layer
  // (llama-kv-cache.cpp:208-210, TAG_V_CACHE_VARIABLE); a layer with fewer
  // uses the first n_embd_v_gqa(il) rows, the others stay zero (S-35)
  const auto ev_max = static_cast<int64_t>(spec_.n_embd_v_gqa_max());
  for (const int32_t il : ids) {
    const auto ek = static_cast<int64_t>(spec_.n_embd_k_gqa(il));
    const auto ev = static_cast<int64_t>(spec_.n_embd_v_gqa(il));
    plan_t p{il, {ek, kv, ns, 1}, {ev, kv, ns, 1}, 0, 0};
    if (params_.v_trans) {
      p.ne_v = {kv, ev_max, ns, 1};
    }
    p.off_k = total;
    total = align_up(total + tensor_bytes(params_.type_k, p.ne_k));
    p.off_v = total;
    total = align_up(total + tensor_bytes(params_.type_v, p.ne_v));
    plan.push_back(p);
  }
  allocator_i& alloc = params_.alloc != nullptr ? *params_.alloc : default_allocator();
  buf_ = std::make_unique<buffer>(total, alloc);
  layers_.reserve(plan.size());
  for (const plan_t& p : plan) {
    const std::string suffix = std::to_string(p.il);
    layers_.push_back(layer{p.il,
                            tensor("cache_k_l" + suffix, params_.type_k, p.ne_k, *buf_, p.off_k),
                            tensor("cache_v_l" + suffix, params_.type_v, p.ne_v, *buf_, p.off_v)});
    map_layer_ids_[p.il] = layers_.size() - 1;
  }

  v_cells_.resize(n_stream_);
  for (auto& c : v_cells_) {
    c.resize(kv_size_);
  }
  v_heads_.assign(n_stream_, 0);
  seq_to_stream_.resize(params_.n_seq_max);
  for (uint32_t s = 0; s < params_.n_seq_max; ++s) {
    seq_to_stream_[s] = params_.unified ? 0 : s;
  }
  swa_floor_.assign(params_.n_seq_max, -1);

  info_.name = "kv";
  info_.version = BABE_KV_VERSION_STRING;
  info_.origin = "builtin";
  info_.state_format_id = "babe.kv.1";
  info_.kind = memory_kind::attention;
  info_.caps = cap_seq_cp | cap_shift | cap_partial_seq_rm | cap_state_io | cap_unified |
               cap_multi_stream | cap_f16 | cap_q8_0 | cap_seq_add | cap_composable;
  info_.caps |= swa_ == swa_type::none ? cap_attn_full : cap_attn_swa;
  info_.n_stream = n_stream_;
  info_.unified = params_.unified;
  info_.swa = swa_;
  info_.n_swa = n_swa_;
}

kv_cache::~kv_cache() = default;

// ---------------------------------------------------------------------------
// accessors

uint32_t kv_cache::head(uint32_t stream) const {
  if (stream >= n_stream_) {
    throw error(errc::invalid_arg, "kv_cache::head: stream out of range");
  }
  return v_heads_[stream];
}

uint32_t kv_cache::seq_to_stream(seq_id_t seq) const {
  check_seq(seq, "seq_to_stream");
  return seq_to_stream_[static_cast<size_t>(seq)];
}

const kv_cells& kv_cache::cells(uint32_t stream) const {
  if (stream >= n_stream_) {
    throw error(errc::invalid_arg, "kv_cache::cells: stream out of range");
  }
  return v_cells_[stream];
}

bool kv_cache::has_layer(int32_t il) const noexcept {
  return map_layer_ids_.count(il) != 0;
}

std::vector<int32_t> kv_cache::layer_ids() const {
  std::vector<int32_t> ids;
  ids.reserve(layers_.size());
  for (const layer& l : layers_) {
    ids.push_back(l.il);
  }
  return ids;
}

tensor_view kv_cache::k_tensor(int32_t il) const noexcept {
  const auto it = map_layer_ids_.find(il);
  return it == map_layer_ids_.end() ? tensor_view{} : layers_[it->second].k.view();
}

tensor_view kv_cache::v_tensor(int32_t il) const noexcept {
  const auto it = map_layer_ids_.find(il);
  return it == map_layer_ids_.end() ? tensor_view{} : layers_[it->second].v.view();
}

tensor_view kv_cache::k_view(int32_t il, uint32_t s, uint32_t n_kv) const noexcept {
  const auto it = map_layer_ids_.find(il);
  if (it == map_layer_ids_.end() || s >= n_stream_ || n_kv > kv_size_) {
    return {};
  }
  const tensor_view t = layers_[it->second].k.view();
  const layer_spec& ls = spec_.layers[static_cast<size_t>(il)];
  tensor_view v;
  v.data = stream_of(t, s).data;
  v.type = t.type;
  v.ne = {ls.head_dim_k, ls.n_head_kv, n_kv, 1};
  v.nb = {t.nb[0], try_row_bytes(t.type, ls.head_dim_k).value_or(0), t.nb[1], t.nb[2]};
  return v;
}

tensor_view kv_cache::v_view(int32_t il, uint32_t s, uint32_t n_kv) const noexcept {
  const auto it = map_layer_ids_.find(il);
  if (it == map_layer_ids_.end() || s >= n_stream_ || n_kv > kv_size_) {
    return {};
  }
  const tensor_view t = layers_[it->second].v.view();
  const layer_spec& ls = spec_.layers[static_cast<size_t>(il)];
  tensor_view v;
  v.data = stream_of(t, s).data;
  v.type = t.type;
  v.ne = {ls.head_dim_v, ls.n_head_kv, n_kv, 1};
  if (!params_.v_trans) {
    v.nb = {t.nb[0], try_row_bytes(t.type, ls.head_dim_v).value_or(0), t.nb[1], t.nb[2]};
  } else {
    // t = [kv_size, n_embd_v_gqa, n_stream]: t.nb[0] = element size,
    // t.nb[1] = kv_size elements (one dimension of every cell)
    v.nb = {t.nb[1], t.nb[1] * ls.head_dim_v, t.nb[0], t.nb[2]};
  }
  return v;
}

bool kv_cache::has_pending_shift() const noexcept {
  return std::any_of(v_cells_.begin(), v_cells_.end(),
                     [](const kv_cells& c) { return c.get_has_shift(); });
}

bool kv_cache::pending_shift_is_noop() const noexcept {
  for (const kv_cells& c : v_cells_) {
    if (!c.get_has_shift()) {
      continue;  // every shift of the stream is 0
    }
    for (uint32_t i = 0; i < c.size(); ++i) {
      if (!c.is_empty(i) && c.get_shift(i) != 0) {
        return false;
      }
    }
  }
  return true;
}

bool kv_cache::get_can_shift() const {
  // llama_kv_cache::get_can_shift: false only for M-RoPE (n_pos_per_embd > 1);
  // no RoPE requirement (verified part 1, 3.13)
  return spec_.n_pos_per_token == 1;
}

uint32_t kv_cache::get_n_kv(const slot_info& sinfo) const noexcept {
  const uint32_t pad = std::max<uint32_t>(params_.n_kv_pad, 1);
  uint32_t result = 0;
  for (const uint32_t s : sinfo.strm) {
    if (s >= n_stream_) {
      continue;  // not a stream of this cache
    }
    const uint32_t used = v_cells_[s].used_max_p1();
    result = std::max(result, std::min(kv_size_, std::max(pad, round_up(used, pad))));
  }
  return result;
}

bool kv_cache::is_masked_swa(uint32_t n_swa, swa_type type, pos_t p_cell, pos_t p_token) noexcept {
  const int64_t d = static_cast<int64_t>(p_token) - p_cell;
  switch (type) {
    case swa_type::none:
      return false;
    case swa_type::standard:
      return d >= static_cast<int64_t>(n_swa);
    case swa_type::chunked: {
      if (n_swa == 0) {
        return true;
      }
      const int64_t n = n_swa;
      const int64_t start = (static_cast<int64_t>(p_token) / n) * n;
      return p_cell < start;
    }
    case swa_type::symmetric: {
      const int64_t half = static_cast<int64_t>(n_swa / 2);
      return d < -half || d > half;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// validation helpers

void kv_cache::check_seq(seq_id_t seq, const char* what) const {
  if (seq < 0 || static_cast<uint32_t>(seq) >= params_.n_seq_max) {
    throw error(errc::invalid_arg, std::string("kv_cache::") + what + ": sequence id " +
                                       std::to_string(seq) + " outside [0, " +
                                       std::to_string(params_.n_seq_max) + ")");
  }
}

void kv_cache::validate_op(const detail::seq_op& op) const {
  pos_t p0 = op.p0;
  pos_t p1 = op.p1;
  switch (op.kind) {
    case detail::seq_op::cp: {
      check_seq(op.seq, "seq_cp");
      check_seq(op.dst, "seq_cp");
      if (op.seq == op.dst) {
        return;
      }
      normalize_range(p0, p1);
      const uint32_t s_src = seq_to_stream_[static_cast<size_t>(op.seq)];
      const uint32_t s_dst = seq_to_stream_[static_cast<size_t>(op.dst)];
      if (s_src != s_dst) {
        if (shift_partial()) {
          throw error(errc::pending_update,
                      "kv_cache::seq_cp: a K-shift was applied to only some layers; run "
                      "init_update().apply() again first");
        }
        const kv_cells& c = v_cells_[s_src];
        const pos_t pmin = c.seq_pos_min(op.seq);
        const pos_t pmax = c.seq_pos_max(op.seq);
        if (pmin >= 0 && (p0 > pmin || p1 <= pmax)) {
          throw error(errc::unsupported,
                      "kv_cache::seq_cp: copies between streams take whole sequences only "
                      "(range must cover [" +
                          std::to_string(pmin) + ", " + std::to_string(pmax) + "])");
        }
      }
      return;
    }
    case detail::seq_op::keep:
      check_seq(op.seq, "seq_keep");
      return;
    case detail::seq_op::add:
    case detail::seq_op::div: {
      const bool is_add = op.kind == detail::seq_op::add;
      check_seq(op.seq, is_add ? "seq_add" : "seq_div");
      if (!is_add && op.arg < 1) {
        throw error(errc::invalid_arg,
                    "kv_cache::seq_div: divisor " + std::to_string(op.arg) + " < 1");
      }
      if ((is_add && op.arg == 0) || (!is_add && op.arg == 1)) {
        return;
      }
      normalize_range(p0, p1);
      if (p0 == p1) {
        return;
      }
      if (shift_partial()) {
        throw error(errc::pending_update, std::string("kv_cache::") +
                                              (is_add ? "seq_add" : "seq_div") +
                                              ": a K-shift was applied to only some layers; run "
                                              "init_update().apply() again first");
      }
      const kv_cells& c = v_cells_[seq_to_stream_[static_cast<size_t>(op.seq)]];
      // without allocating: a composite runs this check of its second child
      // after the first child changed (S-87)
      c.for_each_cell(op.seq, p0, p1, [&](uint32_t i) {
        if (c.seq_count(i) > 1) {
          throw error(errc::unsupported,
                      std::string("kv_cache::") + (is_add ? "seq_add" : "seq_div") + ": cell " +
                          std::to_string(i) + " (pos " + std::to_string(c.pos_get(i)) +
                          ") is shared by several sequences");
        }
        const int64_t p = c.pos_get(i);
        const int64_t new_p = is_add ? p + op.arg : p / op.arg;
        const int64_t sh = static_cast<int64_t>(c.get_shift(i)) + (new_p - p);
        // INT32_MAX is no storable position (S-28)
        if (new_p > max_pos || sh > pos_inf || sh < std::numeric_limits<pos_t>::min()) {
          throw error(errc::invalid_arg, std::string("kv_cache::") +
                                             (is_add ? "seq_add" : "seq_div") +
                                             ": position or shift overflows");
        }
      });
      return;
    }
  }
  throw error(errc::invalid_arg, "kv_cache: unknown seq_op kind");
}

errc kv_cache::check_seq_op(const detail::seq_op& op) const {
  try {
    validate_op(op);
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

void kv_cache::validate_seq_op(const detail::seq_op& op) const {
  validate_op(op);
}

void kv_cache::validate_ubatch(const ubatch& ub) const {
  auto fail = [](const std::string& msg) { throw error(errc::invalid_batch, "kv_cache: " + msg); };
  const uint32_t n = ub.n_tokens;
  if (n == 0) {
    fail("empty ubatch");
  }
  if (ub.pos.size() < n || ub.n_seq_id.size() < n || ub.seq_id.size() < n) {
    fail("ubatch arrays shorter than n_tokens");
  }
  for (uint32_t i = 0; i < n; ++i) {
    if (ub.pos[i] < 0 || ub.pos[i] > max_pos) {
      fail("position " + std::to_string(ub.pos[i]) + " outside [0, max_pos]");
    }
    const int32_t k = ub.n_seq_id[i];
    if (k < 1 || ub.seq_id[i] == nullptr) {
      fail("token without sequence");
    }
    for (int32_t a = 0; a < k; ++a) {
      const seq_id_t s = ub.seq_id[i][a];
      if (s < 0 || static_cast<uint32_t>(s) >= params_.n_seq_max) {
        fail("sequence id " + std::to_string(s) + " outside [0, " +
             std::to_string(params_.n_seq_max) + ")");
      }
      for (int32_t b = 0; b < a; ++b) {
        if (ub.seq_id[i][b] == s) {
          fail("repeated sequence id in a token");
        }
      }
    }
  }
  if (n_stream_ > 1) {
    const uint32_t ng = ub.n_seqs_unq;
    if (ng == 0 || n % ng != 0) {
      fail("n_tokens is not a multiple of n_seqs_unq (multi-stream ubatches need an equal split)");
    }
    const uint32_t per = n / ng;
    std::vector<bool> seen(params_.n_seq_max, false);
    for (uint32_t g = 0; g < ng; ++g) {
      const seq_id_t s = ub.seq_id[static_cast<size_t>(g) * per][0];
      if (seen[static_cast<size_t>(s)]) {
        fail("a sequence appears in two groups of a multi-stream ubatch");
      }
      seen[static_cast<size_t>(s)] = true;
      for (uint32_t ii = 0; ii < per; ++ii) {
        const uint32_t i = g * per + ii;
        if (ub.n_seq_id[i] != 1 || ub.seq_id[i][0] != s) {
          fail("multi-stream ubatch: every group must hold exactly one sequence");
        }
      }
    }
  }
}

void kv_cache::validate_positions(std::span<const ubatch> ubatches) const {
  // S-29: every sequence continues behind its stored positions and its
  // positions increase strictly across the ubatches (I6, I7, V4), whatever
  // allocator (or none) produced the ubatches
  std::vector<int64_t> last(params_.n_seq_max, -2);  // -2: not looked up yet
  for (const ubatch& ub : ubatches) {
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
      for (int32_t k = 0; k < ub.n_seq_id[i]; ++k) {
        const seq_id_t s = ub.seq_id[i][k];
        int64_t& l = last[static_cast<size_t>(s)];
        if (l == -2) {
          l = v_cells_[seq_to_stream_[static_cast<size_t>(s)]].seq_pos_max(s);
        }
        if (ub.pos[i] <= l) {
          throw error(errc::invalid_batch,
                      "kv_cache: position " + std::to_string(ub.pos[i]) + " of sequence " +
                          std::to_string(s) + " does not follow its position " + std::to_string(l) +
                          " (positions must increase beyond the stored ones)");
        }
        l = ub.pos[i];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// slots

kv_cache::slot_info kv_cache::find_slot(const ubatch& ub, bool cont) const {
  cont = cont || params_.require_contiguous;
  uint32_t n_tokens = ub.n_tokens;
  uint32_t n_groups = 1;
  if (n_stream_ > 1) {
    n_groups = ub.n_seqs_unq;
    if (n_groups == 0 || n_tokens % n_groups != 0) {
      return {};
    }
    n_tokens /= n_groups;
  }
  if (n_tokens == 0) {
    return {};
  }

  slot_info res;
  res.s0 = std::numeric_limits<uint32_t>::max();
  res.s1 = 0;
  res.strm.resize(n_groups);
  res.idxs.resize(n_groups);

  for (uint32_t g = 0; g < n_groups; ++g) {
    const seq_id_t seq = ub.seq_id[static_cast<size_t>(g) * n_tokens][0];
    const uint32_t strm = seq_to_stream_[static_cast<size_t>(seq)];
    res.s0 = std::min(res.s0, strm);
    res.s1 = std::max(res.s1, strm);
    res.strm[g] = strm;
    auto& idxs = res.idxs[g];
    idxs.reserve(n_tokens);

    const kv_cells& cells = v_cells_[strm];
    const std::span<const pos_t> cell_pos = cells.positions();
    const uint32_t size = cells.size();
    uint32_t head_cur = v_heads_[strm];

    // enough unused cells before the head -> search from the start, hoping to fill it
    if (static_cast<uint64_t>(head_cur) > cells.get_used() + 2ULL * n_tokens) {
      head_cur = 0;
    }
    if (n_tokens > size) {
      return {};
    }

    uint32_t n_tested = 0;
    const uint32_t n_test = cont ? n_tokens : 1;
    while (true) {
      if (static_cast<uint64_t>(head_cur) + n_test > size) {
        n_tested += size - head_cur;
        head_cur = 0;
        continue;
      }
      for (uint32_t k = 0; k < n_test; ++k) {
        const uint32_t idx = head_cur;
        ++head_cur;
        ++n_tested;

        bool can_use = cell_pos[idx] == -1;  // empty (kv_cells I1)
        // without a window an occupied cell is never reused
        if (!can_use && swa_ != swa_type::none) {
          if (cells.seq_count(idx) == 1) {
            // SWA: reuse a cell that is masked for its sequence's next token
            // (and, with keep_last_, not its sequence's last position, S-82)
            const pos_t p_last = cells.seq_pos_max(cells.seq_get(idx));
            can_use = is_masked_swa(n_swa_, swa_, cells.pos_get(idx), p_last + 1) &&
                      !(keep_last_ && cells.pos_get(idx) == p_last);
          } else if (n_swa_ > 0) {
            // shared cell: must be masked for every owner (verified part 1, 3.2)
            const pos_t p_cell = cells.pos_get(idx);
            can_use = true;
            cells.seq_get_all(idx).for_each([&](seq_id_t s) {
              const pos_t p_last = cells.seq_pos_max(s);
              if (can_use && (!is_masked_swa(n_swa_, swa_, p_cell, p_last + 1) ||
                              (keep_last_ && p_cell == p_last))) {
                can_use = false;
              }
            });
          }
        }

        if (can_use) {
          idxs.push_back(idx);
        } else if (cont) {
          break;
        }
      }
      if (idxs.size() == n_tokens) {
        break;
      }
      if (cont) {
        idxs.clear();
      }
      if (n_tested >= size) {
        return {};
      }
    }
    if (idxs.size() < n_tokens) {
      return {};
    }
  }
  return res;
}

bool kv_cache::ubatch_reserve::covers(const ubatch& ub, uint32_t n_seq_max) const noexcept {
  size_t n_ids = 0;
  for (uint32_t i = 0; i < ub.n_tokens && i < ub.n_seq_id.size(); ++i) {
    n_ids += static_cast<size_t>(std::max(ub.n_seq_id[i], 0));
  }
  return max_rm.size() == n_seq_max && pool.n_cell_nodes() >= ub.n_tokens &&
         pool.n_seq_nodes() >= n_ids;
}

void kv_cache::reserve_ubatch(const slot_info& sinfo, const ubatch& ub, ubatch_reserve& res) const {
  const size_t per = sinfo.size();
  if (sinfo.empty() || sinfo.strm.size() != sinfo.idxs.size() ||
      per * sinfo.n_groups() != ub.n_tokens || ub.n_seq_id.size() < ub.n_tokens) {
    throw error(errc::invalid_arg, "kv_cache::apply_ubatch: slot does not match the ubatch");
  }
  size_t n_ids = 0;
  for (uint32_t i = 0; i < ub.n_tokens; ++i) {
    n_ids += static_cast<size_t>(std::max(ub.n_seq_id[i], 0));
  }
  res.max_rm.resize(params_.n_seq_max, -1);
  const size_t n_cell = res.pool.n_cell_nodes();
  const size_t n_seq = res.pool.n_seq_nodes();
  kv_cells::reserve(res.pool, ub.n_tokens > n_cell ? ub.n_tokens - n_cell : 0,
                    n_ids > n_seq ? n_ids - n_seq : 0);
}

void kv_cache::apply_ubatch(const slot_info& sinfo, const ubatch& ub) {
  ubatch_reserve res;
  apply_ubatch(sinfo, ub, res);
}

void kv_cache::apply_ubatch(const slot_info& sinfo, const ubatch& ub, ubatch_reserve& res) {
  // Strong guarantee (semantics.md S-87): every allocation comes before the
  // first change. The index nodes of the new cells come from the
  // reservation, the removals (SWA reuse, I7 purge) only erase nodes. The
  // slot was found on this very state (the context checks the generation),
  // so the cell operations below cannot refuse.
  if (!res.covers(ub, params_.n_seq_max)) {
    reserve_ubatch(sinfo, ub, res);
  } else {
    const size_t per = sinfo.size();
    if (sinfo.empty() || sinfo.strm.size() != sinfo.idxs.size() ||
        per * sinfo.n_groups() != ub.n_tokens) {
      throw error(errc::invalid_arg, "kv_cache::apply_ubatch: slot does not match the ubatch");
    }
  }
  const size_t per = sinfo.size();
  std::vector<pos_t>& max_rm = res.max_rm;
  std::fill(max_rm.begin(), max_rm.end(), -1);

  ++gen_;
  sync_swa_floors();
  bool any_rm = false;
  for (uint32_t g = 0; g < sinfo.n_groups(); ++g) {
    kv_cells& cells = v_cells_[sinfo.strm[g]];
    for (size_t ii = 0; ii < per; ++ii) {
      const size_t i = g * per + ii;
      const uint32_t idx = sinfo.idxs[g][ii];
      if (!cells.is_empty(idx)) {
        // SWA reuse; the cell can be shared by several sequences
        const pos_t p = cells.pos_get(idx);
        cells.seq_get_all(idx).for_each([&](seq_id_t s) {
          max_rm[static_cast<size_t>(s)] = std::max(max_rm[static_cast<size_t>(s)], p);
        });
        any_rm = true;
        cells.rm(idx);
      }
      cells.pos_set(idx, ub.pos[i], res.pool);
      for (int32_t k = 0; k < ub.n_seq_id[i]; ++k) {
        cells.seq_add(idx, ub.seq_id[i][k], res.pool);
      }
    }
  }

  // I7: purge every position of an evicted sequence up to the evicted one,
  // so that reuse leaves no holes (llama.cpp PR #13746)
  if (any_rm) {
    for (size_t s = 0; s < max_rm.size(); ++s) {
      if (max_rm[s] == -1) {
        continue;
      }
      const auto sid = static_cast<seq_id_t>(s);
      const kv_cells& cells = v_cells_[seq_to_stream_[s]];
      const pos_t pmin = cells.seq_pos_min(sid);
      if (pmin >= 0 && pmin <= max_rm[s]) {
        seq_rm_impl(sid, pmin, max_rm[s] + 1);
      }
      swa_floor_[s] = std::max(swa_floor_[s], max_rm[s]);
    }
    sync_swa_floors();
  }

  for (uint32_t g = 0; g < sinfo.n_groups(); ++g) {
    v_heads_[sinfo.strm[g]] = sinfo.idxs[g].back() + 1;
  }
}

std::vector<kv_cache::slot_info> kv_cache::prepare(std::span<const ubatch> ubatches) {
  for (const ubatch& ub : ubatches) {
    validate_ubatch(ub);
  }
  validate_positions(ubatches);

  // The dry run places every ubatch but the last one (find_slot of the next
  // ubatch must see the cells of the previous ones; nothing follows the
  // last one, so it is only searched) and then undoes the placements. The
  // undo log holds the previous state of every cell that apply_ubatch
  // changes: the slot cells and, after SWA reuse, every cell of an evicted
  // sequence up to the evicted position (the I7 purge), plus the flags of
  // every touched stream. It is restored in reverse order without
  // allocating (the index nodes are reserved before each placement), so a
  // failed allocation during the dry run leaves the cache unchanged
  // (semantics.md S-87); its size is that of the placed ubatches, not that
  // of a stream (design.md, "Dry run").
  struct undo_cell {
    uint32_t stream;
    uint32_t idx;
    kv_cells::cell_state st;
  };
  std::vector<undo_cell> undo;
  size_t n_undo = 0;  // entries whose nodes are reserved: restored on undo
  kv_cells::node_pool undo_pool;
  std::vector<std::pair<uint32_t, kv_cells::flags_state>> flags;  // per touched stream
  std::vector<uint32_t> heads_old;
  std::vector<pos_t> floors_old;
  const uint64_t gen_old = gen_;
  bool placed = false;

  auto restore = [&]() noexcept {
    if (!placed) {
      return;
    }
    for (size_t k = n_undo; k-- > 0;) {
      v_cells_[undo[k].stream].restore_cell(undo[k].idx, undo[k].st, undo_pool);
    }
    for (const auto& [strm, f] : flags) {
      v_cells_[strm].flags_set(f);
    }
    v_heads_ = std::move(heads_old);
    swa_floor_ = std::move(floors_old);
    gen_ = gen_old;
  };

  std::vector<slot_info> res;
  res.reserve(ubatches.size());
  bool success = true;
  try {
    if (ubatches.size() > 1) {
      size_t n_placed = 0;  // tokens of every ubatch but the last
      for (size_t u = 0; u + 1 < ubatches.size(); ++u) {
        n_placed += ubatches[u].n_tokens;
      }
      undo.reserve(n_placed);
    }
    for (size_t u = 0; u < ubatches.size(); ++u) {
      const ubatch& ub = ubatches[u];
      slot_info sinfo = find_slot(ub, false);
      if (sinfo.empty()) {
        success = false;
        break;
      }
      if (u + 1 == ubatches.size()) {
        res.push_back(std::move(sinfo));
        break;
      }
      if (!placed) {
        heads_old = v_heads_;
        floors_old = swa_floor_;
      }
      // record the cells this placement changes, then reserve their nodes
      const size_t first = undo.size();
      std::vector<pos_t> max_rm;
      for (uint32_t g = 0; g < sinfo.n_groups(); ++g) {
        const uint32_t strm = sinfo.strm[g];
        const kv_cells& cells = v_cells_[strm];
        if (std::none_of(flags.begin(), flags.end(),
                         [&](const auto& f) { return f.first == strm; })) {
          flags.emplace_back(strm, cells.flags_get());
        }
        for (const uint32_t idx : sinfo.idxs[g]) {
          undo.push_back({strm, idx, cells.cell_get(idx)});
          const kv_cells::cell_state& st = undo.back().st;
          if (st.pos != -1) {
            max_rm.resize(params_.n_seq_max, -1);
            st.seq.for_each([&](seq_id_t s) {
              max_rm[static_cast<size_t>(s)] = std::max(max_rm[static_cast<size_t>(s)], st.pos);
            });
          }
        }
      }
      // I7: the positions of an evicted sequence up to the evicted one (the
      // new tokens of the ubatch lie behind them, S-29), except the slot
      // cells logged above
      std::vector<std::pair<uint32_t, uint32_t>> slot_cells;  // (stream, cell), sorted
      if (!max_rm.empty()) {
        for (uint32_t g = 0; g < sinfo.n_groups(); ++g) {
          for (const uint32_t idx : sinfo.idxs[g]) {
            slot_cells.emplace_back(sinfo.strm[g], idx);
          }
        }
        std::sort(slot_cells.begin(), slot_cells.end());
      }
      for (size_t s = 0; s < max_rm.size(); ++s) {
        if (max_rm[s] == -1) {
          continue;
        }
        const uint32_t strm = seq_to_stream_[s];
        const kv_cells& cells = v_cells_[strm];
        if (std::none_of(flags.begin(), flags.end(),
                         [&](const auto& f) { return f.first == strm; })) {
          flags.emplace_back(strm, cells.flags_get());
        }
        cells.for_each_cell(static_cast<seq_id_t>(s), 0, max_rm[s] + 1, [&](uint32_t idx) {
          if (!std::binary_search(slot_cells.begin(), slot_cells.end(), std::pair{strm, idx})) {
            undo.push_back({strm, idx, cells.cell_get(idx)});
          }
        });
      }
      size_t n_cell = 0;
      size_t n_seq = 0;
      for (size_t k = first; k < undo.size(); ++k) {
        n_cell += undo[k].st.n_cell_nodes();
        n_seq += undo[k].st.n_seq_nodes();
      }
      kv_cells::reserve(undo_pool, n_cell, n_seq);
      n_undo = undo.size();
      placed = true;
      apply_ubatch(sinfo, ub);  // throws only before its first change
      res.push_back(std::move(sinfo));
    }
  } catch (...) {
    restore();
    throw;
  }
  restore();
  if (!success) {
    return {};
  }
  return res;
}

// ---------------------------------------------------------------------------
// batch / update contexts

memory_context_ptr kv_cache::make_batch_context(std::span<const ubatch> ubatches,
                                                batch_allocr::epoch_token epoch) {
  if (has_pending_shift()) {
    return std::make_unique<kv_cache_context>(memory_status::failed_prepare);  // V5
  }
  std::vector<slot_info> sinfos = prepare(ubatches);
  if (sinfos.empty()) {
    return std::make_unique<kv_cache_context>(memory_status::failed_prepare);
  }
  auto ctx = std::make_unique<kv_cache_context>(
      this, std::move(sinfos), std::vector<ubatch>(ubatches.begin(), ubatches.end()));
  ctx->set_epoch(std::move(epoch));
  return ctx;
}

memory_context_ptr kv_cache::init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) {
  if (n_ubatch == 0 || n_ubatch > params_.n_ubatch) {
    throw error(errc::invalid_arg,
                "kv_cache::init_batch: n_ubatch " + std::to_string(n_ubatch) +
                    " outside [1, params.n_ubatch = " + std::to_string(params_.n_ubatch) + "]");
  }
  if (has_pending_shift()) {
    return std::make_unique<kv_cache_context>(memory_status::failed_prepare);  // V5
  }
  balloc.split_reset();
  std::vector<ubatch> ubatches;
  while (true) {
    ubatch ub = n_stream_ == 1 ? balloc.split_simple(n_ubatch)
                : embd_all     ? balloc.split_seq(n_ubatch)
                               : balloc.split_equal(n_ubatch, true);
    if (ub.n_tokens == 0) {
      break;
    }
    ubatches.push_back(ub);
  }
  if (ubatches.empty() || balloc.n_used() < balloc.n_tokens()) {
    return std::make_unique<kv_cache_context>(memory_status::failed_prepare);
  }
  return make_batch_context(ubatches, balloc.epoch());
}

memory_context_ptr kv_cache::init_ubatches(std::span<const ubatch> ubatches) {
  if (ubatches.empty()) {
    return std::make_unique<kv_cache_context>(memory_status::failed_prepare);
  }
  return make_batch_context(ubatches, {});
}

memory_context_ptr kv_cache::init_full() {
  return kv_cache_context::make_full(this);
}

memory_context_ptr kv_cache::init_update(const shift_fn* fn, bool /*optimize: defrag is a no-op*/) {
  if (!has_pending_shift()) {
    return std::make_unique<kv_cache_context>(memory_status::no_update);
  }
  const bool need_fn = spec_.rope.has_value() && !layers_.empty();
  if (!get_can_shift() || (need_fn && (fn == nullptr || !*fn))) {
    return std::make_unique<kv_cache_context>(memory_status::failed_compute);
  }
  std::optional<shift_fn> f;
  if (fn != nullptr && *fn) {
    f = *fn;
  }
  return std::make_unique<kv_cache_context>(this, std::move(f));
}

bool kv_cache::update(const shift_fn* fn) {
  if (!has_pending_shift() || !get_can_shift()) {
    return false;
  }
  if (spec_.rope.has_value() && !layers_.empty()) {
    if (fn == nullptr || !*fn) {
      return false;
    }
    // Every (stream, layer) is rotated at most once per shift: a call that
    // throws is undone from a backup of that layer's K rows, and the pairs
    // already done are remembered, so a retry neither skips nor repeats a
    // rotation (semantics.md S-47).
    const size_t n_layer = layers_.size();
    shift_done_.resize(static_cast<size_t>(n_stream_) * n_layer, 0);
    std::vector<pos_t> delta(kv_size_);
    std::vector<std::byte> backup;
    for (uint32_t s = 0; s < n_stream_; ++s) {
      const kv_cells& cells = v_cells_[s];
      if (!cells.get_has_shift()) {
        continue;
      }
      for (uint32_t i = 0; i < kv_size_; ++i) {
        delta[i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
      }
      for (size_t li = 0; li < n_layer; ++li) {
        uint8_t& done = shift_done_[static_cast<size_t>(s) * n_layer + li];
        if (done != 0) {
          continue;
        }
        const tensor_view k = layers_[li].k.stream(s);
        auto* data = static_cast<std::byte*>(k.data);
        const size_t bytes = static_cast<size_t>(kv_size_) * k.nb[1];
        backup.assign(data, data + bytes);
        try {
          (*fn)(layers_[li].il, s, k, delta, *spec_.rope);
        } catch (...) {
          std::memcpy(data, backup.data(), bytes);
          ++gen_;
          return false;
        }
        done = 1;
      }
    }
  }
  for (auto& c : v_cells_) {
    c.reset_shift();
  }
  shift_done_.clear();
  ++gen_;
  return true;
}

bool kv_cache::shift_partial() const noexcept {
  return std::any_of(shift_done_.begin(), shift_done_.end(), [](uint8_t d) { return d != 0; });
}

// ---------------------------------------------------------------------------
// sequence operations

void kv_cache::move_head_back(uint32_t stream, uint32_t new_head) noexcept {
  if (new_head != kv_size_ && new_head < v_heads_[stream]) {
    v_heads_[stream] = new_head;
  }
}

void kv_cache::sync_swa_floors() noexcept {
  for (size_t s = 0; s < swa_floor_.size(); ++s) {
    if (swa_floor_[s] != -1 &&
        v_cells_[seq_to_stream_[s]].seq_pos_min(static_cast<seq_id_t>(s)) < 0) {
      swa_floor_[s] = -1;
    }
  }
}

void kv_cache::seq_rm_impl(seq_id_t seq, pos_t p0, pos_t p1) {
  if (seq >= 0) {
    const uint32_t strm = seq_to_stream_[static_cast<size_t>(seq)];
    move_head_back(strm, v_cells_[strm].seq_rm(seq, p0, p1));
    return;
  }
  for (uint32_t s = 0; s < n_stream_; ++s) {
    kv_cells& cells = v_cells_[s];
    uint32_t new_head = kv_size_;
    const uint32_t end = cells.used_max_p1();
    for (uint32_t i = 0; i < end; ++i) {
      if (!cells.is_empty(i) && cells.pos_in(i, p0, p1)) {
        cells.rm(i);
        new_head = std::min(new_head, i);
      }
    }
    move_head_back(s, new_head);
  }
}

void kv_cache::clear(bool data) {
  for (auto& c : v_cells_) {
    c.reset();
  }
  shift_done_.clear();
  std::fill(v_heads_.begin(), v_heads_.end(), 0);
  std::fill(swa_floor_.begin(), swa_floor_.end(), -1);
  if (data) {
    buf_->zero();
  }
  ++gen_;
}

bool kv_cache::can_seq_rm(seq_id_t seq, pos_t /*p0*/, pos_t /*p1*/) const {
  if (seq != -1) {
    check_seq(seq, "can_seq_rm");
  }
  return true;  // the attention cache can always remove (verified part 1, 3.9)
}

bool kv_cache::seq_rm(seq_id_t seq, pos_t p0, pos_t p1) {
  if (seq != -1) {
    check_seq(seq, "seq_rm");
  }
  normalize_range(p0, p1);
  seq_rm_impl(seq, p0, p1);
  sync_swa_floors();
  ++gen_;
  return true;
}

// Everything a sequence operation allocates, made before its first change,
// so that the operation is atomic also when memory runs out (S-87).
struct kv_cache::seq_op_plan {
  detail::seq_op op;
  uint64_t gen = 0;
  // seq_cp within a stream: the cells of src in the range, and a node for
  // each; seq_add / seq_div: the cells of the sequence in the range
  std::vector<uint32_t> cells;
  kv_cells::node_pool pool;
  // seq_cp across streams: the new cells of the dst stream
  std::unique_ptr<kv_cells> next;
};

std::unique_ptr<kv_cache::seq_op_plan> kv_cache::make_plan(const detail::seq_op& op) const {
  auto plan = std::make_unique<seq_op_plan>();
  plan->op = op;
  plan->gen = gen_;
  pos_t p0 = op.p0;
  pos_t p1 = op.p1;
  normalize_range(p0, p1);
  switch (op.kind) {
    case detail::seq_op::cp: {
      if (op.seq == op.dst) {
        break;
      }
      const uint32_t s_src = seq_to_stream_[static_cast<size_t>(op.seq)];
      const uint32_t s_dst = seq_to_stream_[static_cast<size_t>(op.dst)];
      const kv_cells& from = v_cells_[s_src];
      if (s_src == s_dst) {
        plan->cells = from.seq_cells(op.seq, p0, p1);
        kv_cells::reserve(plan->pool, 0, plan->cells.size());
        break;
      }
      // the dst stream takes over the cells of src (same indices, pending
      // shifts kept)
      plan->next = std::make_unique<kv_cells>();
      kv_cells& next = *plan->next;
      next.resize(from.size());
      const uint32_t end = from.used_max_p1();
      for (uint32_t i = 0; i < end; ++i) {
        if (from.is_empty(i) || !from.seq_has(i, op.seq)) {
          continue;
        }
        const pos_t shift = from.get_shift(i);
        next.pos_set(i, from.pos_get(i) - shift);
        next.seq_add(i, op.dst);
        if (shift != 0) {
          (void)next.pos_add(i, shift);
        }
      }
      if (from.seq_merged(op.seq)) {
        next.seq_mark_merged(op.dst);
      }
      break;
    }
    case detail::seq_op::keep:
      break;
    case detail::seq_op::add:
    case detail::seq_op::div: {
      const bool noop = op.kind == detail::seq_op::add ? op.arg == 0 : op.arg == 1;
      if (!noop && p0 < p1) {
        const kv_cells& cells = v_cells_[seq_to_stream_[static_cast<size_t>(op.seq)]];
        plan->cells = cells.seq_cells(op.seq, p0, p1);
      }
      break;
    }
  }
  return plan;
}

std::unique_ptr<kv_cache::seq_op_plan> kv_cache::take_plan(const detail::seq_op& op) {
  std::unique_ptr<seq_op_plan> plan = std::move(plan_);
  if (plan && plan->gen == gen_ && plan->op.kind == op.kind && plan->op.seq == op.seq &&
      plan->op.dst == op.dst && plan->op.p0 == op.p0 && plan->op.p1 == op.p1 &&
      plan->op.arg == op.arg) {
    return plan;
  }
  return make_plan(op);
}

void kv_cache::prepare_seq_op(const detail::seq_op& op) {
  validate_op(op);
  plan_ = make_plan(op);
}

bool kv_cache::prepare_apply(memory_context_i& ctx) {
  auto* kc = dynamic_cast<kv_cache_context*>(&ctx);
  return kc != nullptr && kc->owner() == this && kc->prepare_apply();
}

void kv_cache::seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
  const detail::seq_op op{detail::seq_op::cp, src, dst, p0, p1, 0};
  validate_op(op);
  if (src == dst) {
    return;
  }
  const std::unique_ptr<seq_op_plan> plan = take_plan(op);  // every allocation (S-87)
  normalize_range(p0, p1);
  const uint32_t s_src = seq_to_stream_[static_cast<size_t>(src)];
  const uint32_t s_dst = seq_to_stream_[static_cast<size_t>(dst)];
  if (s_src != s_dst && !plan->next) {
    throw error(errc::internal, "kv_cache::seq_cp: the plan has no cells for the dst stream");
  }
  ++gen_;

  if (s_src == s_dst) {
    // implicit seq_rm(dst, p0, p1) keeps I6 (deliberate deviation, semantics.md)
    kv_cells& cells = v_cells_[s_src];
    move_head_back(s_src, cells.seq_rm(dst, p0, p1));
    for (const uint32_t i : plan->cells) {
      cells.seq_add(i, dst, plan->pool);
    }
    if (cells.seq_merged(src)) {
      cells.seq_mark_merged(dst);
    }
    swa_floor_[static_cast<size_t>(dst)] = -1;
    sync_swa_floors();
    return;
  }

  // across streams: the dst stream takes over the cells built by the plan
  // and the head; the data is copied immediately
  static_assert(std::is_nothrow_move_assignable_v<kv_cells>);
  v_cells_[s_dst] = std::move(*plan->next);
  v_heads_[s_dst] = v_heads_[s_src];
  for (const layer& l : layers_) {
    const bool ok_k = ops::copy_stream(l.k.stream(s_dst), l.k.stream(s_src));
    const bool ok_v = ops::copy_stream(l.v.stream(s_dst), l.v.stream(s_src));
    if (!ok_k || !ok_v) {
      throw error(errc::internal, "kv_cache::seq_cp: stream copy failed");
    }
  }
  swa_floor_[static_cast<size_t>(dst)] = swa_floor_[static_cast<size_t>(src)];
  sync_swa_floors();
}

void kv_cache::seq_keep(seq_id_t seq) {
  validate_op({detail::seq_op::keep, seq, 0, -1, -1, 0});
  const uint32_t strm = seq_to_stream_[static_cast<size_t>(seq)];
  kv_cells& cells = v_cells_[strm];
  uint32_t new_head = kv_size_;
  const uint32_t end = cells.used_max_p1();
  for (uint32_t i = 0; i < end; ++i) {
    if (cells.seq_keep(i, seq)) {
      new_head = std::min(new_head, i);
    }
  }
  move_head_back(strm, new_head);
  sync_swa_floors();
  ++gen_;
}

void kv_cache::seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) {
  const detail::seq_op op{detail::seq_op::add, seq, 0, p0, p1, shift};
  validate_op(op);
  if (shift == 0) {
    return;
  }
  normalize_range(p0, p1);
  if (p0 == p1) {
    return;
  }
  // every allocation first (S-87); pos_add re-keys without allocating
  const std::unique_ptr<seq_op_plan> plan = take_plan(op);
  const uint32_t strm = seq_to_stream_[static_cast<size_t>(seq)];
  kv_cells& cells = v_cells_[strm];
  uint32_t new_head = kv_size_;
  for (const uint32_t i : plan->cells) {
    if (cells.pos_add(i, shift)) {
      new_head = std::min(new_head, i);
    }
  }
  // llama.cpp always resets the head here: first freed cell, else 0
  v_heads_[strm] = new_head != kv_size_ ? new_head : 0;
  swa_floor_[static_cast<size_t>(seq)] = -1;
  sync_swa_floors();
  ++gen_;
}

void kv_cache::seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) {
  const detail::seq_op op{detail::seq_op::div, seq, 0, p0, p1, d};
  validate_op(op);
  if (d == 1) {
    return;
  }
  normalize_range(p0, p1);
  if (p0 == p1) {
    return;
  }
  // every allocation first (S-87); pos_div re-keys without allocating
  const std::unique_ptr<seq_op_plan> plan = take_plan(op);
  kv_cells& cells = v_cells_[seq_to_stream_[static_cast<size_t>(seq)]];
  for (const uint32_t i : plan->cells) {
    cells.pos_div(i, d);
  }
  // the head is not touched (verified part 1, 3.12)
  swa_floor_[static_cast<size_t>(seq)] = -1;
  ++gen_;
}

pos_t kv_cache::seq_pos_min(seq_id_t seq) const {
  check_seq(seq, "seq_pos_min");
  return v_cells_[seq_to_stream_[static_cast<size_t>(seq)]].seq_pos_min(seq);
}

pos_t kv_cache::seq_pos_max(seq_id_t seq) const {
  check_seq(seq, "seq_pos_max");
  return v_cells_[seq_to_stream_[static_cast<size_t>(seq)]].seq_pos_max(seq);
}

// ---------------------------------------------------------------------------
// state (payload "babe.kv.1", docs/state-format.md; llama_kv_cache::state_*
// at 32da68d, verified part 1, 3.17)

namespace {

// Tensor rows are written as they are stored; the format is little-endian.
static_assert(std::endian::native == std::endian::little,
              "the state format assumes a little-endian host");

void put_u32(io_write_i& io, uint32_t v) {
  io.write(&v, sizeof v);
}
void put_i32(io_write_i& io, int32_t v) {
  io.write(&v, sizeof v);
}
void put_u64(io_write_i& io, uint64_t v) {
  io.write(&v, sizeof v);
}
uint32_t get_u32(io_read_i& io) {
  uint32_t v = 0;
  io.read_to(&v, sizeof v);
  return v;
}
int32_t get_i32(io_read_i& io) {
  int32_t v = 0;
  io.read_to(&v, sizeof v);
  return v;
}
uint64_t get_u64(io_read_i& io) {
  uint64_t v = 0;
  io.read_to(&v, sizeof v);
  return v;
}

[[noreturn]] void state_fail(errc code, const std::string& msg) {
  throw error(code, "kv_cache::state_read: " + msg);
}

void check_state_flags(uint32_t flags, const char* what) {
  if ((flags & ~static_cast<uint32_t>(state_partial_only)) != 0) {
    throw error(errc::invalid_arg, std::string("kv_cache::") + what + ": unknown state flags " +
                                       std::to_string(flags));
  }
}

// Half-open runs [first, second) of consecutive cell indices.
using cell_runs = std::vector<std::pair<uint32_t, uint32_t>>;

cell_runs make_runs(std::span<const uint32_t> idxs) {
  cell_runs runs;
  for (const uint32_t i : idxs) {
    if (!runs.empty() && runs.back().second == i) {
      ++runs.back().second;
    } else {
      runs.emplace_back(i, i + 1);
    }
  }
  return runs;
}

// One stream block of a payload, read completely before anything changes.
struct staged_block {
  uint32_t n_cells = 0;
  std::vector<pos_t> pos;
  std::vector<std::vector<seq_id_t>> seqs;  // whole state: the cell's ids; sequence state: unused
  std::vector<std::vector<std::byte>> k;    // per cache layer: n_cells rows
  std::vector<std::vector<std::byte>> v;  // rows, or with v_trans [n_embd_v_gqa][n_cells] elements
};

// true if some sequence holds a position twice in the cells (merged by
// seq_add / seq_div before the state was written, S-24)
std::vector<seq_id_t> merged_seqs(const std::vector<pos_t>& pos,
                                  const std::vector<std::vector<seq_id_t>>& seqs) {
  std::vector<std::pair<seq_id_t, pos_t>> pairs;
  for (size_t i = 0; i < pos.size(); ++i) {
    for (const seq_id_t s : seqs[i]) {
      pairs.emplace_back(s, pos[i]);
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::vector<seq_id_t> out;
  for (size_t i = 1; i < pairs.size(); ++i) {
    if (pairs[i] == pairs[i - 1] && (out.empty() || out.back() != pairs[i].first)) {
      out.push_back(pairs[i].first);
    }
  }
  return out;
}

}  // namespace

void kv_cache::state_write(io_write_i& io, seq_id_t seq, uint32_t flags) const {
  if (seq != -1) {
    check_seq(seq, "state_write");
  }
  check_state_flags(flags, "state_write");
  if (has_pending_shift()) {
    throw error(errc::pending_update,
                "kv_cache::state_write: a K-shift is pending; run init_update().apply() first");
  }
  // partial_only names the SWA part; a cache without a window has none and
  // writes nothing (llama_kv_cache::state_write, verified part 1, 3.17)
  if ((flags & state_partial_only) != 0 && swa_ == swa_type::none) {
    return;
  }
  put_u32(io, n_stream_);
  for (uint32_t s = 0; s < n_stream_; ++s) {
    const kv_cells& cells = v_cells_[s];
    std::vector<uint32_t> idxs;
    const bool own = seq == -1 || seq_to_stream_[static_cast<size_t>(seq)] == s;
    const pos_t p_max = seq == -1 || !own ? -1 : cells.seq_pos_max(seq);
    const uint32_t end = own ? cells.used_max_p1() : 0;
    for (uint32_t i = 0; i < end; ++i) {
      if (cells.is_empty(i)) {
        continue;
      }
      if (seq != -1) {
        // a sequence state keeps only the cells inside the window of its
        // last position (no +1, unlike find_slot; verified part 1, 3.15)
        if (!cells.seq_has(i, seq) || is_masked_swa(n_swa_, swa_, cells.pos_get(i), p_max)) {
          continue;
        }
      }
      idxs.push_back(i);
    }
    put_u32(io, static_cast<uint32_t>(idxs.size()));
    if (idxs.empty()) {
      continue;
    }
    // meta: per cell pos, n_seq_id, seq ids (a sequence state: only seq)
    std::vector<seq_id_t> ids;
    for (const uint32_t i : idxs) {
      ids.clear();
      if (seq == -1) {
        cells.seq_get_all(i).for_each([&](seq_id_t q) { ids.push_back(q); });
      } else {
        ids.push_back(seq);
      }
      put_i32(io, cells.pos_get(i));
      put_u32(io, static_cast<uint32_t>(ids.size()));
      for (const seq_id_t q : ids) {
        put_i32(io, q);
      }
    }
    // data: v_trans, n_layer, n_rot_k, n_rot_v (babe has no K/V rotation, S-34)
    const cell_runs runs = make_runs(idxs);
    put_u32(io, params_.v_trans ? 1U : 0U);
    put_u32(io, static_cast<uint32_t>(layers_.size()));
    put_u32(io, 0);
    put_u32(io, 0);
    for (const layer& l : layers_) {
      const tensor_view t = l.k.stream(s);
      const uint64_t row = row_bytes(params_.type_k, spec_.n_embd_k_gqa(l.il));
      put_i32(io, static_cast<int32_t>(params_.type_k));
      put_u64(io, row);
      for (const auto& [a, b] : runs) {
        io.write(static_cast<const std::byte*>(t.data) + a * t.nb[1], (b - a) * t.nb[1]);
      }
    }
    for (const layer& l : layers_) {
      const tensor_view t = l.v.stream(s);
      const uint32_t n_embd_v = spec_.n_embd_v_gqa(l.il);
      put_i32(io, static_cast<int32_t>(params_.type_v));
      if (!params_.v_trans) {
        put_u64(io, row_bytes(params_.type_v, n_embd_v));
        for (const auto& [a, b] : runs) {
          io.write(static_cast<const std::byte*>(t.data) + a * t.nb[1], (b - a) * t.nb[1]);
        }
        continue;
      }
      // transposed: element size, n_embd_v_gqa(il) (not the padded maximum,
      // S-35), then per dimension the elements of every run
      put_u32(io, static_cast<uint32_t>(t.nb[0]));
      put_u32(io, n_embd_v);
      for (uint32_t j = 0; j < n_embd_v; ++j) {
        const std::byte* dim = static_cast<const std::byte*>(t.data) + j * t.nb[1];
        for (const auto& [a, b] : runs) {
          io.write(dim + a * t.nb[0], (b - a) * t.nb[0]);
        }
      }
    }
  }
}

// A state payload of state_read, read, checked and placed, not applied yet.
struct kv_cache::kv_stage final : detail::state_stage {
  const kv_cache* owner = nullptr;
  uint64_t gen = 0;   // generation of the owner when staged
  bool noop = false;  // partial_only on a cache without a window
  bool committed = false;
  seq_id_t seq = -1;
  std::vector<staged_block> blocks;
  // whole state: the new cell tables of every stream
  std::vector<kv_cells> next;
  // sequence state: the new cells of stream strm, heads and I7 floors, and
  // the cells that receive the staged rows (in staged order)
  uint32_t strm = 0;
  kv_cells cells;
  std::vector<uint32_t> heads;
  std::vector<pos_t> floors;
  std::vector<uint32_t> idxs;

  [[nodiscard]] pos_t seq_pos_max(seq_id_t q) const override {
    if (q < 0 || static_cast<uint32_t>(q) >= owner->params_.n_seq_max) {
      return -1;
    }
    const uint32_t s = owner->seq_to_stream_[static_cast<size_t>(q)];
    if (noop) {
      return owner->v_cells_[s].seq_pos_max(q);
    }
    if (seq == -1) {
      return next[s].seq_pos_max(q);
    }
    return s == strm ? cells.seq_pos_max(q) : owner->v_cells_[s].seq_pos_max(q);
  }
};

std::unique_ptr<detail::state_stage> kv_cache::stage_state_read(io_read_i& io, seq_id_t seq,
                                                                uint32_t flags) {
  if (seq != -1) {
    check_seq(seq, "state_read");
  }
  check_state_flags(flags, "state_read");
  if (shift_partial()) {
    throw error(errc::pending_update,
                "kv_cache::state_read: a K-shift was applied to only some layers; run "
                "init_update().apply() again first");
  }
  auto st = std::make_unique<kv_stage>();
  st->owner = this;
  st->gen = gen_;
  st->seq = seq;
  if ((flags & state_partial_only) != 0 && swa_ == swa_type::none) {
    st->noop = true;  // empty payload, nothing changes
    return st;
  }

  // 1. read and check the whole payload; nothing changes yet
  const bool whole = seq == -1;
  const uint32_t n_stream_saved = get_u32(io);
  if (whole && n_stream_saved != n_stream_) {
    state_fail(errc::state_mismatch, "the state has " + std::to_string(n_stream_saved) +
                                         " streams, this cache " + std::to_string(n_stream_));
  }
  if (n_stream_saved == 0 || n_stream_saved > static_cast<uint32_t>(max_seq)) {
    state_fail(errc::state_format, "stream count " + std::to_string(n_stream_saved));
  }
  std::vector<staged_block>& blocks = st->blocks;
  blocks.resize(whole ? n_stream_ : 1);
  bool have_block = false;
  for (uint32_t s = 0; s < n_stream_saved; ++s) {
    const uint32_t n = get_u32(io);
    if (n == 0) {
      continue;
    }
    if (!whole && have_block) {
      state_fail(errc::state_format, "a sequence state holds cells in several streams");
    }
    if (n > kv_size_) {
      state_fail(errc::no_slot, std::to_string(n) + " cells do not fit into " +
                                    std::to_string(kv_size_) + " cells per stream");
    }
    have_block = true;
    staged_block& b = blocks[whole ? s : 0];
    b.n_cells = n;
    b.pos.resize(n);
    if (whole) {
      b.seqs.resize(n);
    }
    for (uint32_t i = 0; i < n; ++i) {
      const pos_t p = get_i32(io);
      if (p < 0 || p > max_pos) {
        state_fail(errc::state_format, "cell position " + std::to_string(p));
      }
      b.pos[i] = p;
      const uint32_t n_seq = get_u32(io);
      if (!whole) {
        if (n_seq != 1) {
          state_fail(errc::state_format,
                     "a cell of a sequence state has " + std::to_string(n_seq) + " sequence ids");
        }
        const seq_id_t q = get_i32(io);  // the saved id; the target is seq
        if (q < 0 || q >= max_seq) {
          state_fail(errc::state_format, "sequence id " + std::to_string(q));
        }
        continue;
      }
      if (n_seq == 0 || n_seq > params_.n_seq_max) {
        state_fail(errc::state_format, "a cell has " + std::to_string(n_seq) +
                                           " sequence ids (n_seq_max " +
                                           std::to_string(params_.n_seq_max) + ")");
      }
      auto& ids = b.seqs[i];
      for (uint32_t k = 0; k < n_seq; ++k) {
        const seq_id_t q = get_i32(io);
        if (q < 0 || static_cast<uint32_t>(q) >= params_.n_seq_max) {
          state_fail(errc::state_format, "sequence id " + std::to_string(q) + " outside [0, " +
                                             std::to_string(params_.n_seq_max) + ")");
        }
        if (seq_to_stream_[static_cast<size_t>(q)] != s) {
          state_fail(errc::state_format, "sequence " + std::to_string(q) + " stored in stream " +
                                             std::to_string(s) + " (I5)");
        }
        if (std::find(ids.begin(), ids.end(), q) != ids.end()) {
          state_fail(errc::state_format, "a cell repeats sequence id " + std::to_string(q));
        }
        ids.push_back(q);
      }
    }
    // data header
    const uint32_t v_trans = get_u32(io);
    const uint32_t n_layer = get_u32(io);
    const uint32_t n_rot_k = get_u32(io);
    const uint32_t n_rot_v = get_u32(io);
    if (v_trans != (params_.v_trans ? 1U : 0U)) {
      state_fail(errc::state_mismatch,
                 "V layout differs (v_trans " + std::to_string(v_trans) + ")");
    }
    if (n_layer != layers_.size()) {
      state_fail(errc::state_mismatch, "the state has " + std::to_string(n_layer) +
                                           " layers, this cache " + std::to_string(layers_.size()));
    }
    if (n_rot_k != 0 || n_rot_v != 0) {
      state_fail(errc::state_mismatch, "K/V rotation is not supported (S-34)");
    }
    b.k.resize(layers_.size());
    b.v.resize(layers_.size());
    for (size_t li = 0; li < layers_.size(); ++li) {
      const int32_t il = layers_[li].il;
      const int32_t type = get_i32(io);
      const uint64_t row = get_u64(io);
      const size_t want = row_bytes(params_.type_k, spec_.n_embd_k_gqa(il));
      if (type != static_cast<int32_t>(params_.type_k) || row != want) {
        state_fail(errc::state_mismatch, "layer " + std::to_string(il) + ": K type " +
                                             std::to_string(type) + " row " + std::to_string(row) +
                                             ", expected " +
                                             std::to_string(static_cast<int32_t>(params_.type_k)) +
                                             " row " + std::to_string(want));
      }
      b.k[li].resize(want * n);
      io.read_to(b.k[li].data(), b.k[li].size());
    }
    for (size_t li = 0; li < layers_.size(); ++li) {
      const int32_t il = layers_[li].il;
      const uint32_t n_embd_v = spec_.n_embd_v_gqa(il);
      const int32_t type = get_i32(io);
      if (type != static_cast<int32_t>(params_.type_v)) {
        state_fail(errc::state_mismatch, "layer " + std::to_string(il) + ": V type " +
                                             std::to_string(type) + ", expected " +
                                             std::to_string(static_cast<int32_t>(params_.type_v)));
      }
      size_t bytes = 0;
      if (!params_.v_trans) {
        const uint64_t row = get_u64(io);
        const size_t want = row_bytes(params_.type_v, n_embd_v);
        if (row != want) {
          state_fail(errc::state_mismatch, "layer " + std::to_string(il) + ": V row " +
                                               std::to_string(row) + ", expected " +
                                               std::to_string(want));
        }
        bytes = want * n;
      } else {
        const uint32_t el = get_u32(io);
        const uint32_t n_embd = get_u32(io);
        const size_t want_el = layers_[li].v.view().nb[0];
        if (el != want_el || n_embd != n_embd_v) {
          state_fail(errc::state_mismatch, "layer " + std::to_string(il) + ": transposed V " +
                                               std::to_string(n_embd) + " x " + std::to_string(el) +
                                               " B, expected " + std::to_string(n_embd_v) + " x " +
                                               std::to_string(want_el) + " B");
        }
        bytes = static_cast<size_t>(n_embd_v) * n * want_el;
      }
      b.v[li].resize(bytes);
      io.read_to(b.v[li].data(), b.v[li].size());
    }
  }

  // 2. place the cells on a copy of the metadata (the live metadata is used
  //    for find_slot / apply_ubatch and restored before returning)
  if (whole) {
    st->next.resize(n_stream_);
    for (uint32_t s = 0; s < n_stream_; ++s) {
      kv_cells& c = st->next[s];
      c.resize(kv_size_);
      const staged_block& b = blocks[s];
      for (uint32_t i = 0; i < b.n_cells; ++i) {
        c.pos_set(i, b.pos[i]);
        for (const seq_id_t q : b.seqs[i]) {
          c.seq_add(i, q);
        }
      }
      for (const seq_id_t q : merged_seqs(b.pos, b.seqs)) {
        c.seq_mark_merged(q);
      }
      // the cells go to indices 0..n_cells-1 (allocated here, commit cannot fail)
      if (st->idxs.size() < b.n_cells) {
        st->idxs.resize(b.n_cells);
        for (uint32_t i = 0; i < b.n_cells; ++i) {
          st->idxs[i] = i;
        }
      }
    }
    return st;
  }

  const uint32_t strm = seq_to_stream_[static_cast<size_t>(seq)];
  st->strm = strm;
  kv_cells saved_cells = v_cells_[strm];
  std::vector<uint32_t> saved_heads = v_heads_;
  std::vector<pos_t> saved_floors = swa_floor_;
  const uint64_t saved_gen = gen_;
  const auto restore = [&]() noexcept {
    v_cells_[strm] = std::move(saved_cells);
    v_heads_ = std::move(saved_heads);
    swa_floor_ = std::move(saved_floors);
    gen_ = saved_gen;
  };
  try {
    // the target sequence is cleared first, also for an empty state (S-44)
    seq_rm_impl(seq, 0, pos_inf);
    sync_swa_floors();
    const staged_block& b = blocks[0];
    if (b.n_cells > 0) {
      const std::vector<int32_t> n_seq_id(b.n_cells, 1);
      const std::vector<const seq_id_t*> seq_ids(b.n_cells, &seq);
      const std::array<seq_id_t, 1> unq{seq};
      ubatch ub;
      ub.n_tokens = b.n_cells;
      ub.n_seq_tokens = b.n_cells;
      ub.n_seqs = 1;
      ub.n_seqs_unq = 1;
      ub.equal_seqs = true;
      ub.pos = b.pos;
      ub.n_seq_id = n_seq_id;
      ub.seq_id = seq_ids;
      ub.seq_id_unq = unq;
      const slot_info sinfo = find_slot(ub, false);
      if (sinfo.empty()) {
        state_fail(errc::no_slot, "no room for the " + std::to_string(b.n_cells) +
                                      " cells of the state in stream " + std::to_string(strm));
      }
      apply_ubatch(sinfo, ub);
      std::vector<std::vector<seq_id_t>> one(b.n_cells, std::vector<seq_id_t>{seq});
      if (!merged_seqs(b.pos, one).empty()) {
        v_cells_[strm].seq_mark_merged(seq);
      }
      st->idxs = sinfo.idxs[0];
    }
    st->cells = v_cells_[strm];
    st->heads = v_heads_;
    st->floors = swa_floor_;
  } catch (...) {
    restore();
    throw;
  }
  restore();
  return st;
}

bool kv_cache::commit_state_read(detail::state_stage& stage) noexcept {
  auto* st = dynamic_cast<kv_stage*>(&stage);
  if (st == nullptr || st->owner != this || st->committed || st->gen != gen_) {
    return false;
  }
  st->committed = true;
  if (st->noop) {
    return true;
  }
  if (st->seq == -1) {
    // like llama.cpp: clear(true), then the cells from index 0 of every stream
    buf_->zero();
    v_cells_ = std::move(st->next);
    std::fill(v_heads_.begin(), v_heads_.end(), 0);
    std::fill(swa_floor_.begin(), swa_floor_.end(), -1);
    shift_done_.clear();
    for (uint32_t s = 0; s < n_stream_; ++s) {
      const uint32_t n = st->blocks[s].n_cells;
      if (n == 0) {
        continue;
      }
      write_state_rows(s, std::span<const uint32_t>(st->idxs).first(n), st->blocks[s].k,
                       st->blocks[s].v);
    }
    ++gen_;
    return true;
  }
  v_cells_[st->strm] = std::move(st->cells);
  v_heads_ = std::move(st->heads);
  swa_floor_ = std::move(st->floors);
  if (!st->idxs.empty()) {
    write_state_rows(st->strm, st->idxs, st->blocks[0].k, st->blocks[0].v);
  }
  ++gen_;
  return true;
}

void kv_cache::state_read(io_read_i& io, seq_id_t seq, uint32_t flags) {
  const std::unique_ptr<detail::state_stage> st = stage_state_read(io, seq, flags);
  io.commit_point();
  if (!commit_state_read(*st)) {
    throw error(errc::internal, "kv_cache::state_read: the staged state could not be committed");
  }
}

void kv_cache::write_state_rows(uint32_t s, std::span<const uint32_t> idxs,
                                const std::vector<std::vector<std::byte>>& k,
                                const std::vector<std::vector<std::byte>>& v) noexcept {
  const size_t n = idxs.size();
  for (size_t li = 0; li < layers_.size(); ++li) {
    const layer& l = layers_[li];
    const tensor_view tk = l.k.stream(s);
    const size_t k_row = tk.nb[1];
    for (size_t c = 0; c < n; ++c) {
      std::memcpy(static_cast<std::byte*>(tk.data) + idxs[c] * k_row, k[li].data() + c * k_row,
                  k_row);
    }
    const tensor_view tv = l.v.stream(s);
    if (!params_.v_trans) {
      const size_t v_row = tv.nb[1];
      for (size_t c = 0; c < n; ++c) {
        std::memcpy(static_cast<std::byte*>(tv.data) + idxs[c] * v_row, v[li].data() + c * v_row,
                    v_row);
      }
      continue;
    }
    const size_t es = tv.nb[0];
    const uint32_t n_embd_v = spec_.n_embd_v_gqa(l.il);
    for (uint32_t j = 0; j < n_embd_v; ++j) {
      std::byte* dim = static_cast<std::byte*>(tv.data) + j * tv.nb[1];
      const std::byte* src = v[li].data() + static_cast<size_t>(j) * n * es;
      for (size_t c = 0; c < n; ++c) {
        std::memcpy(dim + idxs[c] * es, src + c * es, es);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// diagnostics

uint64_t kv_cache::state_digest() const {
  detail::digest_hasher h;
  h.u32(kv_size_);
  h.u32(n_stream_);
  for (const uint32_t hd : v_heads_) {
    h.u32(hd);
  }
  for (const pos_t f : swa_floor_) {
    h.i32(f);
  }
  for (const kv_cells& c : v_cells_) {
    h.u64(c.digest());
  }
  h.bytes(buf_->data(), buf_->size());
  return h.value();
}

memory_breakdown kv_cache::get_breakdown() const {
  memory_breakdown b;
  for (const layer& l : layers_) {
    b.k_bytes += l.k.bytes();
    b.v_bytes += l.v.bytes();
    b.per_layer.push_back(l.k.bytes() + l.v.bytes());
  }
  for (const kv_cells& c : v_cells_) {
    b.cells_used += c.get_used();
    b.cells_total += c.size();
  }
  b.head_per_stream = v_heads_;
  return b;
}

void kv_cache::check_invariants() const {
  if (v_cells_.size() != n_stream_ || v_heads_.size() != n_stream_) {
    fail_invariant("stream count");
  }
  for (uint32_t s = 0; s < n_stream_; ++s) {
    const kv_cells& c = v_cells_[s];
    if (c.size() != kv_size_) {
      fail_invariant("stream " + std::to_string(s) + " has " + std::to_string(c.size()) +
                     " cells, expected " + std::to_string(kv_size_));
    }
    if (v_heads_[s] > kv_size_) {
      fail_invariant("head of stream " + std::to_string(s) + " is " + std::to_string(v_heads_[s]));
    }
    try {
      c.check_invariants();
    } catch (const error& e) {
      fail_invariant("stream " + std::to_string(s) + ": " + e.what());
    }
    // I5 (and: no sequence id >= n_seq_max anywhere)
    for (seq_id_t q = 0; q < max_seq; ++q) {
      const bool own = static_cast<uint32_t>(q) < params_.n_seq_max &&
                       seq_to_stream_[static_cast<size_t>(q)] == s;
      if (!own && c.seq_n_cells(q) != 0) {
        fail_invariant("I5: sequence " + std::to_string(q) + " has cells in stream " +
                       std::to_string(s));
      }
    }
  }
  // I7
  for (size_t q = 0; q < swa_floor_.size(); ++q) {
    const pos_t f = swa_floor_[q];
    if (f == -1) {
      continue;
    }
    const pos_t pmin = v_cells_[seq_to_stream_[q]].seq_pos_min(static_cast<seq_id_t>(q));
    if (pmin < 0) {
      fail_invariant("I7: bookkeeping of empty sequence " + std::to_string(q));
    }
    if (pmin <= f) {
      fail_invariant("I7: sequence " + std::to_string(q) + " still holds position " +
                     std::to_string(pmin) + " although position " + std::to_string(f) +
                     " was evicted by SWA reuse");
    }
  }
}

void kv_cache::dump(std::ostream& os) const {
  os << "kv_cache: n_stream " << n_stream_ << ", kv_size " << kv_size_ << ", layers "
     << layers_.size() << ", swa " << to_string(swa_) << " n_swa " << n_swa_ << ", pending shift "
     << (has_pending_shift() ? (shift_partial() ? "yes (partially applied)" : "yes") : "no")
     << '\n';
  for (uint32_t s = 0; s < n_stream_; ++s) {
    const kv_cells& c = v_cells_[s];
    os << "stream " << s << ": head " << v_heads_[s] << ", used " << c.get_used()
       << ", used_max_p1 " << c.used_max_p1() << '\n';
    for (seq_id_t q = 0; q < max_seq; ++q) {
      if (c.seq_n_cells(q) != 0) {
        os << "  seq " << q << ": cells " << c.seq_n_cells(q) << ", pos [" << c.seq_pos_min(q)
           << ", " << c.seq_pos_max(q) << "]\n";
      }
    }
    // cell map: '.' empty, the sequence id, or 'M' for a shared cell
    const uint32_t end = c.used_max_p1();
    std::string line;
    for (uint32_t i = 0; i < end; ++i) {
      if (c.is_empty(i)) {
        line += '.';
      } else if (c.seq_count(i) == 1) {
        line += std::to_string(c.seq_get(i));
      } else {
        line += 'M';
      }
      line += ' ';
      if (i % 64 == 63 || i + 1 == end) {
        os << "  " << line << '\n';
        line.clear();
      }
    }
  }
}

// ---------------------------------------------------------------------------
// kv_cache_context

kv_cache_context::kv_cache_context(memory_status status) : status_(status) {}

kv_cache_context::kv_cache_context(kv_cache* kv, std::vector<kv_cache::slot_info> sinfos,
                                   std::vector<ubatch> ubatches)
    : kv_(kv), sinfos_(std::move(sinfos)), ubatches_(std::move(ubatches)), gen_(kv->generation()) {
  const uint32_t ns = kv_->n_stream();
  size_t per_max = 0;
  for (const kv_cache::slot_info& si : sinfos_) {
    per_max = std::max(per_max, si.size());
  }
  stream_tokens_.resize(ns);
  for (auto& toks : stream_tokens_) {
    toks.reserve(per_max);
  }
  stream_group_.assign(ns, -1);
  build_stream_maps();
}

kv_cache_context::kv_cache_context(kv_cache* kv, std::optional<shift_fn> fn)
    : kv_(kv), is_update_(true), fn_(std::move(fn)), gen_(kv->generation()) {}

std::unique_ptr<kv_cache_context> kv_cache_context::make_full(kv_cache* kv) {
  // worst case: n_ubatch tokens spread over all streams (at most kv_size per stream)
  const uint32_t ns = kv->n_stream();
  const uint32_t per =
      std::max<uint32_t>(1, std::min<uint32_t>(kv->params().n_ubatch / ns, kv->get_size()));
  auto balloc = std::make_shared<batch_allocr>();
  const ubatch ub = balloc->ubatch_reserve(per, ns);
  kv_cache::slot_info sinfo;
  sinfo.s0 = 0;
  sinfo.s1 = ns - 1;
  for (uint32_t s = 0; s < ns; ++s) {
    sinfo.strm.push_back(s);
    std::vector<uint32_t> idx(per);
    for (uint32_t k = 0; k < per; ++k) {
      idx[k] = k;
    }
    sinfo.idxs.push_back(std::move(idx));
  }
  std::vector<kv_cache::slot_info> sinfos;
  sinfos.push_back(std::move(sinfo));
  auto ctx = std::make_unique<kv_cache_context>(kv, std::move(sinfos), std::vector<ubatch>{ub});
  ctx->reserve_ = std::move(balloc);
  ctx->is_full_ = true;
  ctx->applied_ = true;
  ctx->n_kv_ = kv->get_size();
  return ctx;
}

kv_cache_context::~kv_cache_context() = default;

void kv_cache_context::build_stream_maps() noexcept {
  // allocates only in the constructor (the capacities cover every ubatch),
  // so that next() of a composite cannot fail in one child after another
  // one moved on
  for (auto& toks : stream_tokens_) {
    toks.clear();
  }
  std::fill(stream_group_.begin(), stream_group_.end(), -1);
  if (i_cur_ >= sinfos_.size()) {
    return;
  }
  const kv_cache::slot_info& si = sinfos_[i_cur_];
  const auto per = static_cast<uint32_t>(si.size());
  for (uint32_t g = 0; g < si.n_groups(); ++g) {
    const uint32_t s = si.strm[g];
    if (s >= stream_tokens_.size()) {
      continue;
    }
    stream_group_[s] = static_cast<int32_t>(g);
    auto& toks = stream_tokens_[s];
    for (uint32_t k = 0; k < per && toks.size() < toks.capacity(); ++k) {
      toks.push_back(g * per + k);
    }
  }
}

bool kv_cache_context::can_apply_batch() const noexcept {
  return kv_ != nullptr && !is_fail(status_) && status_ != memory_status::no_update && !is_full_ &&
         !is_update_ && kv_->generation() == gen_ && !epoch_.expired() && !applied_ &&
         i_cur_ < ubatches_.size();
}

bool kv_cache_context::prepare_apply() {
  if (!can_apply_batch()) {
    return false;
  }
  if (!res_.covers(ubatches_[i_cur_], kv_->n_seq_max())) {
    kv_->reserve_ubatch(sinfos_[i_cur_], ubatches_[i_cur_], res_);
  }
  return true;
}

bool kv_cache_context::apply() noexcept {
  if (kv_ == nullptr || is_fail(status_) || status_ == memory_status::no_update || is_full_) {
    return false;
  }
  if (kv_->generation() != gen_) {
    return false;  // the memory changed since this context was created (stale)
  }
  if (epoch_.expired()) {
    return false;  // L2: the batch_allocr was re-initialised or destroyed
  }
  try {
    if (is_update_) {
      const bool ok = kv_->update(fn_ ? &*fn_ : nullptr);
      gen_ = kv_->generation();
      return ok;
    }
    if (applied_ || i_cur_ >= ubatches_.size()) {
      return false;
    }
    // with a reservation of prepare_apply this does not allocate
    kv_->apply_ubatch(sinfos_[i_cur_], ubatches_[i_cur_], res_);
    n_kv_ = kv_->get_n_kv(sinfos_[i_cur_]);
    applied_ = true;
    gen_ = kv_->generation();
    return true;
  } catch (...) {
    return false;
  }
}

bool kv_cache_context::next() {
  if (kv_ == nullptr || is_update_ || is_full_ || i_cur_ >= ubatches_.size()) {
    return false;
  }
  if (++i_cur_ >= ubatches_.size()) {
    return false;
  }
  applied_ = false;
  n_kv_ = 0;
  build_stream_maps();
  return true;
}

const ubatch& kv_cache_context::get_ubatch() const {
  if (i_cur_ < ubatches_.size() && !epoch_.expired()) {
    return ubatches_[i_cur_];
  }
  return empty_ubatch_;
}

attn_context_i* kv_cache_context::attn() {
  return (kv_ != nullptr && !is_update_ && !ubatches_.empty()) ? this : nullptr;
}

const kv_cache::slot_info& kv_cache_context::slot() const noexcept {
  static const kv_cache::slot_info empty_slot;
  return i_cur_ < sinfos_.size() ? sinfos_[i_cur_] : empty_slot;
}

bool kv_cache_context::has_layer(int32_t il) const noexcept {
  return kv_ != nullptr && kv_->has_layer(il);
}

uint32_t kv_cache_context::n_stream() const noexcept {
  return kv_ != nullptr ? kv_->n_stream() : 0;
}

std::span<const uint32_t> kv_cache_context::stream_tokens(uint32_t s) const noexcept {
  if (s >= stream_tokens_.size()) {
    return {};
  }
  return stream_tokens_[s];
}

std::span<const uint32_t> kv_cache_context::slot_indices(uint32_t s) const noexcept {
  if (s >= stream_group_.size() || stream_group_[s] < 0 || i_cur_ >= sinfos_.size()) {
    return {};
  }
  return sinfos_[i_cur_].idxs[static_cast<size_t>(stream_group_[s])];
}

uint32_t kv_cache_context::get_n_kv(int32_t il) const noexcept {
  return has_layer(il) ? n_kv_ : 0;
}

bool kv_cache_context::data_ready() const noexcept {
  return kv_ != nullptr && !is_update_ && applied_ && i_cur_ < ubatches_.size() &&
         i_cur_ < sinfos_.size() && kv_->generation() == gen_ && !epoch_.expired();
}

bool kv_cache_context::cpy(int32_t il, const tensor_view& cur, bool is_v) const noexcept {
  // init_full is a reservation: its slot cells are not occupied
  if (!data_ready() || is_full_ || !kv_->has_layer(il)) {
    return false;
  }
  const ubatch& ub = ubatches_[i_cur_];
  const kv_cache::slot_info& si = sinfos_[i_cur_];
  const layer_spec& ls = kv_->spec().layers[static_cast<size_t>(il)];
  tensor_view rows;
  if (!token_rows(cur, is_v ? ls.head_dim_v : ls.head_dim_k, ls.n_head_kv, ub.n_tokens, rows)) {
    return false;
  }
  const tensor_view t = is_v ? kv_->v_tensor(il) : kv_->k_tensor(il);
  const bool trans = is_v && kv_->params().v_trans;
  const auto per = static_cast<int64_t>(si.size());
  // Group g holds the ubatch tokens [g * per, (g + 1) * per) (slot_info).
  // All groups have the same shapes, so if the first write passes the
  // validation of the op, every later one does too: a refusal never leaves a
  // partial write behind.
  for (uint32_t g = 0; g < si.n_groups(); ++g) {
    const tensor_view src = row_range(rows, static_cast<int64_t>(g) * per, per);
    tensor_view dst = stream_of(t, si.strm[g]);
    if (trans) {
      dst.ne[1] = rows.ne[0];  // the layer's n_embd_v_gqa of the n_embd_v_gqa_max rows (S-35)
    }
    const bool ok =
        trans ? ops::set_cols(dst, src, si.idxs[g]) : ops::set_rows(dst, src, si.idxs[g]);
    if (!ok) {
      return false;
    }
  }
  return true;
}

bool kv_cache_context::cpy_k(int32_t il, const tensor_view& k_cur) noexcept {
  return cpy(il, k_cur, false);
}

bool kv_cache_context::cpy_v(int32_t il, const tensor_view& v_cur) noexcept {
  return cpy(il, v_cur, true);
}

tensor_view kv_cache_context::get_k(int32_t il, uint32_t s) const noexcept {
  return data_ready() ? kv_->k_view(il, s, n_kv_) : tensor_view{};
}

tensor_view kv_cache_context::get_v(int32_t il, uint32_t s) const noexcept {
  return data_ready() ? kv_->v_view(il, s, n_kv_) : tensor_view{};
}

namespace {

// The cell positions a token at p_tok sees, [lo, hi] (lo > hi: none): the
// causal rule (p_cell <= p_tok) and kv_cache::is_masked_swa as an interval.
// Occupied cells have positions >= 0 (kv_cells I1), so lo >= 0 also masks
// the -1 of an empty or foreign cell.
struct mask_window {
  int64_t lo = 0;
  int64_t hi = std::numeric_limits<int64_t>::max();

  static mask_window of(pos_t p_tok, bool causal, uint32_t n_swa, swa_type swa) noexcept {
    mask_window w;
    const int64_t p = p_tok;
    if (causal) {
      w.hi = p;
    }
    switch (swa) {
      case swa_type::none:
        break;
      case swa_type::standard:  // masked if p - p_cell >= n_swa
        w.lo = std::max(w.lo, p - static_cast<int64_t>(n_swa) + 1);
        break;
      case swa_type::chunked:  // masked if p_cell < (p / n_swa) * n_swa; n_swa 0: all
        if (n_swa == 0) {
          w.lo = 1;
          w.hi = 0;
        } else {
          const int64_t n = n_swa;
          w.lo = std::max(w.lo, (p / n) * n);
        }
        break;
      case swa_type::symmetric: {  // masked if |p - p_cell| > n_swa / 2
        const int64_t half = static_cast<int64_t>(n_swa / 2);
        w.lo = std::max(w.lo, p - half);
        w.hi = std::min(w.hi, p + half);
        break;
      }
    }
    return w;
  }
};

// One mask row over nb columns: 0 (or -|p_cell - p_tok| with ALiBi) where the
// cell position vis[k] lies in the window, -INFINITY elsewhere.
void fill_mask_row(float* row, const pos_t* vis, uint32_t nb, const mask_window& w, pos_t p_tok,
                   bool alibi) noexcept {
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  if (!alibi) {
    for (uint32_t k = 0; k < nb; ++k) {
      const int64_t pc = vis[k];
      row[k] = pc >= w.lo && pc <= w.hi ? 0.0f : neg_inf;
    }
    return;
  }
  for (uint32_t k = 0; k < nb; ++k) {
    const int64_t pc = vis[k];
    row[k] = pc >= w.lo && pc <= w.hi ? -static_cast<float>(std::abs(pc - p_tok)) : neg_inf;
  }
}

}  // namespace

bool kv_cache_context::set_input_kq_mask(int32_t il, uint32_t s, float* dst, size_t row_stride,
                                         mask_flags flags) const noexcept {
  if (!has_layer(il) || s >= kv_->n_stream() || !applied_ || i_cur_ >= ubatches_.size() ||
      epoch_.expired()) {
    return false;
  }
  const uint32_t n_kv = n_kv_;
  const auto toks = stream_tokens(s);
  if (toks.empty()) {
    return true;  // stream takes no part in the ubatch: nothing to write
  }
  if (dst == nullptr || row_stride < n_kv) {
    return false;
  }
  const ubatch& ub = ubatches_[i_cur_];
  const kv_cells& cells = kv_->cells(s);
  const std::span<const pos_t> cell_pos = cells.positions();
  const std::span<const seq_set> cell_seq = cells.seq_sets();
  const uint32_t n_cells = std::min<uint32_t>(n_kv, cells.size());  // columns past it: masked
  const uint32_t n_swa = kv_->n_swa();
  const swa_type swa = kv_->swa();
  // Column blocks: per block the position of every cell that holds the
  // row's sequence (-1 otherwise: empty cells, other sequences, columns past
  // the cells), recomputed only when the sequence changes; then a row is a
  // comparison of those positions with the row's visible window [lo, hi]
  // (mask_window: causal and SWA together), which the compiler vectorises.
  constexpr uint32_t block = 256;
  std::array<pos_t, block> vis{};
  for (uint32_t j0 = 0; j0 < n_kv; j0 += block) {
    const uint32_t nb = std::min(block, n_kv - j0);
    seq_id_t vis_seq = -1;
    for (size_t r = 0; r < toks.size(); ++r) {
      const uint32_t i = toks[r];
      const seq_id_t seq = ub.seq_id[i][0];  // first sequence of the token (verified part 1, 3.14)
      if (seq != vis_seq) {
        for (uint32_t k = 0; k < nb; ++k) {
          const uint32_t j = j0 + k;
          vis[k] = j < n_cells && cell_seq[j].test(seq) ? cell_pos[j] : -1;
        }
        vis_seq = seq;
      }
      const pos_t p_tok = ub.pos[i];
      const mask_window w = mask_window::of(p_tok, flags.causal, n_swa, swa);
      fill_mask_row(dst + r * row_stride + j0, vis.data(), nb, w, p_tok, flags.alibi);
    }
  }
  return true;
}

}  // namespace babe::kv
