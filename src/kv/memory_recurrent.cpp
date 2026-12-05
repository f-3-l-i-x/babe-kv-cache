// memory_recurrent: port of llama_memory_recurrent (src/llama-memory-recurrent.cpp
// at 32da68d, verified in docs/llama-verification.md part 2, section B) with
// the data moves of the graph (s_copy gather, rs_z zeroing) done in apply().
// Deviations: docs/semantics.md (S-07, S-64 ff.).
#include <babe_kv/allocator.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/version.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "digest.hpp"

namespace babe::kv {

namespace {

constexpr pos_t pos_inf = std::numeric_limits<pos_t>::max();

static_assert(std::endian::native == std::endian::little,
              "the state format assumes a little-endian host");

// llama.h: p0 < 0 -> 0, p1 < 0 -> infinity
void normalize_range(pos_t& p0, pos_t& p1) noexcept {
  if (p0 < 0) {
    p0 = 0;
  }
  if (p1 < 0) {
    p1 = pos_inf;
  }
}

size_t align_up(size_t x) {
  const size_t a = buffer_alignment;
  if (x > detail::max_object_bytes - (a - 1)) {
    throw error(errc::invalid_arg, "memory_recurrent: memory size overflows");
  }
  return (x + a - 1) / a * a;
}

size_t rows_bytes(uint32_t n_embd, uint32_t n_rows) {
  size_t bytes = row_bytes(dtype::f32, n_embd);
  if (!detail::checked_mul(bytes, static_cast<size_t>(n_rows), bytes)) {
    throw error(errc::invalid_arg, "memory_recurrent: tensor size overflows");
  }
  return bytes;
}

[[noreturn]] void fail_invariant(const std::string& msg) {
  throw error(errc::internal, "memory_recurrent invariant violated: " + msg);
}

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
  throw error(code, "memory_recurrent::state_read: " + msg);
}

void check_state_flags(uint32_t flags, const char* what) {
  if ((flags & ~static_cast<uint32_t>(state_partial_only)) != 0) {
    throw error(errc::invalid_arg, std::string("memory_recurrent::") + what +
                                       ": unknown state flags " + std::to_string(flags));
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// construction

memory_recurrent::memory_recurrent(const model_memory_spec& spec, const memory_params& params,
                                   const layer_filter& filter)
    : spec_(spec), params_(params), size_(params.rs_cells()) {
  params_.validate(spec_);
  // B1: rs_size, or max(1, n_seq_max); validate() guarantees rs_size >= n_seq_max
  if (size_ < params_.n_seq_max) {
    throw error(errc::invalid_arg,
                "memory_recurrent: " + std::to_string(size_) +
                    " cells are fewer than n_seq_max = " + std::to_string(params_.n_seq_max));
  }

  std::vector<int32_t> ids;
  for (size_t i = 0; i < spec_.layers.size(); ++i) {
    const auto il = static_cast<int32_t>(i);
    const layer_kind k = spec_.layers[i].kind;
    if (filter) {
      if (!filter(il)) {
        continue;
      }
      if (k != layer_kind::recurrent) {
        throw error(errc::invalid_arg, "memory_recurrent: layer " + std::to_string(il) + " is " +
                                           std::string(to_string(k)) + ", not recurrent");
      }
    } else if (k != layer_kind::recurrent) {
      continue;
    }
    ids.push_back(il);
  }

  // layout: one buffer, tensors 64-byte aligned; r and s are f32 (B2)
  struct plan_t {
    int32_t il;
    size_t off_r, off_s;
  };
  std::vector<plan_t> plan;
  size_t total = 0;
  for (const int32_t il : ids) {
    const layer_spec& l = spec_.layers[static_cast<size_t>(il)];
    plan_t p{il, total, 0};
    total = align_up(total + rows_bytes(l.n_embd_r, size_));
    p.off_s = total;
    total = align_up(total + rows_bytes(l.n_embd_s, size_));
    plan.push_back(p);
  }
  allocator_i& alloc = params_.alloc != nullptr ? *params_.alloc : default_allocator();
  buf_ = std::make_unique<buffer>(total, alloc);
  layers_.reserve(plan.size());
  for (const plan_t& p : plan) {
    const layer_spec& l = spec_.layers[static_cast<size_t>(p.il)];
    const std::string suffix = std::to_string(p.il);
    const auto n = static_cast<int64_t>(size_);
    layers_.push_back(
        layer{p.il, tensor("cache_r_l" + suffix, dtype::f32, {l.n_embd_r, n, 1, 1}, *buf_, p.off_r),
              tensor("cache_s_l" + suffix, dtype::f32, {l.n_embd_s, n, 1, 1}, *buf_, p.off_s)});
    map_layer_ids_[p.il] = layers_.size() - 1;
  }
  cells_.resize(size_);

  info_.name = "recurrent";
  info_.version = BABE_KV_VERSION_STRING;
  info_.origin = "builtin";
  info_.state_format_id = "babe.recurrent.1";
  info_.kind = memory_kind::recurrent;
  info_.caps = cap_recurrent | cap_seq_cp | cap_shift | cap_state_io | cap_seq_add | cap_composable;
  info_.n_stream = 1;
  info_.unified = params_.unified;
  info_.swa = swa_type::none;
  info_.n_swa = 0;
}

memory_recurrent::~memory_recurrent() = default;

// ---------------------------------------------------------------------------
// accessors

const memory_recurrent::cell& memory_recurrent::cell_at(uint32_t i) const {
  if (i >= size_) {
    throw error(errc::invalid_arg, "memory_recurrent::cell_at: index " + std::to_string(i) +
                                       " >= size " + std::to_string(size_));
  }
  return cells_[i];
}

int32_t memory_recurrent::tail(seq_id_t seq) const {
  check_seq(seq, "tail");
  return cells_[static_cast<size_t>(seq)].tail;
}

bool memory_recurrent::has_layer(int32_t il) const noexcept {
  return map_layer_ids_.count(il) != 0;
}

std::vector<int32_t> memory_recurrent::layer_ids() const {
  std::vector<int32_t> ids;
  ids.reserve(layers_.size());
  for (const layer& l : layers_) {
    ids.push_back(l.il);
  }
  return ids;
}

tensor_view memory_recurrent::r_tensor(int32_t il) const noexcept {
  const auto it = map_layer_ids_.find(il);
  return it == map_layer_ids_.end() ? tensor_view{} : layers_[it->second].r.view();
}

tensor_view memory_recurrent::s_tensor(int32_t il) const noexcept {
  const auto it = map_layer_ids_.find(il);
  return it == map_layer_ids_.end() ? tensor_view{} : layers_[it->second].s.view();
}

// ---------------------------------------------------------------------------
// validation helpers

void memory_recurrent::check_seq(seq_id_t seq, const char* what) const {
  if (seq < 0 || static_cast<uint32_t>(seq) >= params_.n_seq_max) {
    throw error(errc::invalid_arg, std::string("memory_recurrent::") + what + ": sequence id " +
                                       std::to_string(seq) + " outside [0, " +
                                       std::to_string(params_.n_seq_max) + ")");
  }
}

void memory_recurrent::validate_op(const detail::seq_op& op) const {
  pos_t p0 = op.p0;
  pos_t p1 = op.p1;
  switch (op.kind) {
    case detail::seq_op::cp:
      check_seq(op.seq, "seq_cp");
      check_seq(op.dst, "seq_cp");
      return;
    case detail::seq_op::keep:
      check_seq(op.seq, "seq_keep");
      return;
    case detail::seq_op::add:
    case detail::seq_op::div: {
      const bool is_add = op.kind == detail::seq_op::add;
      const char* what = is_add ? "seq_add" : "seq_div";
      check_seq(op.seq, what);
      if (!is_add && op.arg < 1) {
        throw error(errc::invalid_arg,
                    "memory_recurrent::seq_div: divisor " + std::to_string(op.arg) + " < 1");
      }
      if ((is_add && op.arg == 0) || (!is_add && op.arg == 1)) {
        return;
      }
      normalize_range(p0, p1);
      if (p0 == p1) {
        return;
      }
      const int32_t t = cells_[static_cast<size_t>(op.seq)].tail;
      if (t < 0) {
        return;
      }
      const cell& c = cells_[static_cast<size_t>(t)];
      if (c.pos < p0 || c.pos >= p1) {
        return;
      }
      if (c.seq_count() > 1) {
        throw error(errc::unsupported,
                    std::string("memory_recurrent::") + what + ": the state of " + "sequence " +
                        std::to_string(op.seq) + " (cell " + std::to_string(t) + ") is shared by " +
                        std::to_string(c.seq_count()) + " sequences");
      }
      if (is_add && static_cast<int64_t>(c.pos) + op.arg > max_pos) {
        throw error(errc::invalid_arg, "memory_recurrent::seq_add: position overflows");
      }
      return;
    }
  }
  throw error(errc::invalid_arg, "memory_recurrent: unknown seq_op kind");
}

errc memory_recurrent::check_seq_op(const detail::seq_op& op) const {
  try {
    validate_op(op);
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

void memory_recurrent::validate_seq_op(const detail::seq_op& op) const {
  validate_op(op);
}

void memory_recurrent::validate_ubatch(const ubatch& ub) const {
  auto fail = [](const std::string& msg) {
    throw error(errc::invalid_batch, "memory_recurrent: " + msg);
  };
  const uint32_t n = ub.n_tokens;
  if (n == 0) {
    fail("empty ubatch");
  }
  if (ub.pos.size() < n || ub.n_seq_id.size() < n || ub.seq_id.size() < n) {
    fail("ubatch arrays shorter than n_tokens");
  }
  if (ub.n_seq_tokens == 0 || ub.n_seqs == 0 ||
      static_cast<uint64_t>(ub.n_seq_tokens) * ub.n_seqs != n) {
    fail("n_tokens != n_seq_tokens * n_seqs (recurrent ubatches need an equal split)");
  }
  std::bitset<max_seq> all;
  for (uint32_t s = 0; s < ub.n_seqs; ++s) {
    std::bitset<max_seq> set;
    for (uint32_t k = 0; k < ub.n_seq_tokens; ++k) {
      const uint32_t i = s * ub.n_seq_tokens + k;
      if (ub.pos[i] < 0 || ub.pos[i] > max_pos) {
        fail("position " + std::to_string(ub.pos[i]) + " outside [0, max_pos]");
      }
      const int32_t m = ub.n_seq_id[i];
      if (m < 1 || ub.seq_id[i] == nullptr) {
        fail("token without sequence");
      }
      std::bitset<max_seq> ids;
      for (int32_t a = 0; a < m; ++a) {
        const seq_id_t q = ub.seq_id[i][a];
        if (q < 0 || static_cast<uint32_t>(q) >= params_.n_seq_max) {
          fail("sequence id " + std::to_string(q) + " outside [0, " +
               std::to_string(params_.n_seq_max) + ")");
        }
        if (ids.test(static_cast<size_t>(q))) {
          fail("repeated sequence id in a token");
        }
        ids.set(static_cast<size_t>(q));
      }
      if (k == 0) {
        set = ids;
      } else if (ids != set) {
        fail("the tokens of a sequence set differ in their sequences");
      }
    }
    if ((all & set).any()) {
      fail("a sequence appears in two sequence sets of a ubatch");
    }
    all |= set;
  }
  if (ub.seq_id_unq.size() < ub.n_seqs_unq || ub.n_seqs_unq != all.count()) {
    fail("seq_id_unq does not list the sequences of the ubatch");
  }
  for (uint32_t k = 0; k < ub.n_seqs_unq; ++k) {
    const seq_id_t q = ub.seq_id_unq[k];
    if (q < 0 || q >= max_seq || !all.test(static_cast<size_t>(q))) {
      fail("seq_id_unq does not list the sequences of the ubatch");
    }
  }
}

void memory_recurrent::validate_positions(std::span<const ubatch> ubatches) const {
  // like kv_cache (S-29): the positions of every sequence increase strictly
  // beyond its stored position and across the ubatches (S-65)
  std::vector<int64_t> last(params_.n_seq_max, -2);  // -2: not looked up yet
  for (const ubatch& ub : ubatches) {
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
      for (int32_t k = 0; k < ub.n_seq_id[i]; ++k) {
        const seq_id_t s = ub.seq_id[i][k];
        int64_t& l = last[static_cast<size_t>(s)];
        if (l == -2) {
          const int32_t t = cells_[static_cast<size_t>(s)].tail;
          l = t < 0 ? -1 : cells_[static_cast<size_t>(t)].pos;
        }
        if (ub.pos[i] <= l) {
          throw error(errc::invalid_batch,
                      "memory_recurrent: position " + std::to_string(ub.pos[i]) + " of sequence " +
                          std::to_string(s) + " does not follow its position " + std::to_string(l) +
                          " (a state only moves forward)");
        }
        l = ub.pos[i];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// slots (B4)

void memory_recurrent::free_cell(uint32_t i) noexcept {
  cell& c = cells_[i];
  if (c.pos >= 0) {
    --used_;
  }
  c.pos = -1;
  c.src = -1;
  c.seq.reset();
}

void memory_recurrent::drop_seq(seq_id_t seq) noexcept {
  int32_t& t = cells_[static_cast<size_t>(seq)].tail;
  if (t < 0) {
    return;
  }
  cell& c = cells_[static_cast<size_t>(t)];
  c.seq.reset(static_cast<size_t>(seq));
  if (c.is_empty()) {
    free_cell(static_cast<uint32_t>(t));
  }
  t = -1;
}

void memory_recurrent::move_head_back(uint32_t new_head) noexcept {
  if (new_head < size_ && new_head < head_) {
    head_ = new_head;
  }
}

bool memory_recurrent::find_slot(const ubatch& ub, slot_info* slot) {
  ++gen_;  // before: the metadata may change also if the search throws
  return find_slot_impl(ub, slot);
}

bool memory_recurrent::find_slot_impl(const ubatch& ub, slot_info* slot) {
  const uint32_t n_seq_tokens = ub.n_seq_tokens;
  const uint32_t n_seqs = ub.n_seqs;
  if (n_seqs == 0 || n_seq_tokens == 0 || !ub.equal_seqs) {
    return false;
  }

  // enough unused cells before the head -> search from the start
  if (static_cast<uint64_t>(head_) > used_ + 2ULL * n_seqs) {
    head_ = 0;
  }

  // every sequence id must be a meta entry; the extra sequences of a token
  // lose their own state (the token's cell is shared by all of them)
  for (uint32_t s = 0; s < n_seqs; ++s) {
    const uint32_t i = s * n_seq_tokens;
    for (int32_t j = 0; j < ub.n_seq_id[i]; ++j) {
      const seq_id_t q = ub.seq_id[i][j];
      if (q < 0 || static_cast<uint32_t>(q) >= size_) {
        return false;
      }
      if (j > 0) {
        drop_seq(q);
      }
    }
  }

  // first empty cell, ring search from the head
  const auto next_empty = [&](uint32_t from, bool skip_first) -> int64_t {
    uint32_t c = from;
    for (uint32_t k = 0; k < size_; ++k) {
      if (skip_first || k > 0) {
        c = c + 1 >= size_ ? 0 : c + 1;
      }
      if (cells_[c].is_empty()) {
        return c;
      }
    }
    return -1;
  };
  int64_t next = next_empty(head_ >= size_ ? 0 : head_, false);

  int32_t min = static_cast<int32_t>(size_) - 1;
  int32_t max = 0;
  for (uint32_t s = 0; s < n_seqs; ++s) {
    const uint32_t i = s * n_seq_tokens;
    const seq_id_t q = ub.seq_id[i][0];
    cell& meta = cells_[static_cast<size_t>(q)];
    const bool has_cell = meta.tail >= 0 && cells_[static_cast<size_t>(meta.tail)].seq_count() == 1;
    if (!has_cell) {
      if (next < 0) {
        return false;  // unreachable while size >= n_seq_max
      }
      cell& empty = cells_[static_cast<size_t>(next)];
      if (meta.tail >= 0) {
        // copy-on-write: the new cell takes the state of the shared one
        cell& orig = cells_[static_cast<size_t>(meta.tail)];
        empty.pos = orig.pos;
        empty.src = orig.src;
        orig.seq.reset(static_cast<size_t>(q));
      }
      // reserved for q (the update below sets the final sequences), so that
      // the search for the next empty cell cannot hand it out again
      empty.seq.set(static_cast<size_t>(q));
      meta.tail = static_cast<int32_t>(next);
      if (s + 1 < n_seqs) {
        next = next_empty(static_cast<uint32_t>(next), true);
      }
    }
    min = std::min(min, meta.tail);
    max = std::max(max, meta.tail);
  }

  // gather and reorder: sequence set s goes to cell min + s
  for (uint32_t s = 0; s < n_seqs; ++s) {
    const uint32_t i = s * n_seq_tokens;
    const int32_t dst_id = min + static_cast<int32_t>(s);
    const int32_t src_id = cells_[static_cast<size_t>(ub.seq_id[i][0])].tail;
    if (dst_id == src_id) {
      continue;
    }
    cell& d = cells_[static_cast<size_t>(dst_id)];
    cell& c = cells_[static_cast<size_t>(src_id)];
    std::swap(d.pos, c.pos);
    std::swap(d.src, c.src);
    std::swap(d.seq, c.seq);
    for (cell& x : cells_) {
      if (x.tail == src_id) {
        x.tail = dst_id;
      } else if (x.tail == dst_id) {
        x.tail = src_id;
      }
    }
  }

  // positions and sequences of the cells of the ubatch
  for (uint32_t s = 0; s < n_seqs; ++s) {
    const uint32_t i = s * n_seq_tokens;
    const int32_t cell_id = min + static_cast<int32_t>(s);
    cell& c = cells_[static_cast<size_t>(cell_id)];
    c.pos = ub.pos[i + n_seq_tokens - 1];
    c.seq.reset();
    for (int32_t j = 0; j < ub.n_seq_id[i]; ++j) {
      const seq_id_t q = ub.seq_id[i][j];
      c.seq.set(static_cast<size_t>(q));
      cells_[static_cast<size_t>(q)].tail = cell_id;
    }
  }

  // sources of the rows of [min, max]: an occupied cell takes its state from
  // src (-1 = zeroed), then holds it itself; empty cells are left alone (S-64)
  if (slot != nullptr) {
    slot->head = static_cast<uint32_t>(min);
    slot->n = static_cast<uint32_t>(max - min + 1);
    slot->src0.assign(slot->n, -1);
  }
  for (int32_t k = min; k <= max; ++k) {
    cell& c = cells_[static_cast<size_t>(k)];
    int32_t src0 = k;
    if (!c.is_empty()) {
      src0 = c.src;
      c.src = k;
    }
    if (slot != nullptr) {
      slot->src0[static_cast<size_t>(k - min)] = src0;
    }
  }

  head_ = static_cast<uint32_t>(min);
  used_ = static_cast<uint32_t>(
      std::count_if(cells_.begin(), cells_.end(), [](const cell& c) { return !c.is_empty(); }));
  return static_cast<uint32_t>(max - min + 1) >= n_seqs;
}

bool memory_recurrent::prepare_apply(memory_context_i& ctx) {
  auto* rc = dynamic_cast<memory_recurrent_context*>(&ctx);
  return rc != nullptr && rc->owner() == this && rc->prepare_apply();
}

bool memory_recurrent::prepare(std::span<const ubatch> ubatches) {
  // the metadata is small: save it whole (like llama.cpp)
  std::vector<cell> saved = cells_;
  const uint32_t head_old = head_;
  const uint32_t used_old = used_;
  bool ok = true;
  try {
    for (const ubatch& ub : ubatches) {
      if (!find_slot_impl(ub, nullptr)) {
        ok = false;
        break;
      }
    }
  } catch (...) {
    cells_ = std::move(saved);
    head_ = head_old;
    used_ = used_old;
    throw;
  }
  cells_ = std::move(saved);
  head_ = head_old;
  used_ = used_old;
  return ok;
}

void memory_recurrent::plan_ubatch(const ubatch& ub, ubatch_plan& plan) {
  plan.ready = false;
  // find_slot works on the metadata: run it on cells_ and swap the result
  // into the plan (the metadata is small, like the copy of prepare())
  std::vector<cell> saved = cells_;
  const uint32_t head_old = head_;
  const uint32_t used_old = used_;
  const auto restore = [&]() noexcept {
    cells_ = std::move(saved);
    head_ = head_old;
    used_ = used_old;
  };
  bool fits = false;
  try {
    fits = find_slot_impl(ub, &plan.slot);
  } catch (...) {
    restore();
    throw;
  }
  plan.cells = std::move(cells_);
  plan.head = head_;
  plan.used = used_;
  restore();
  if (!fits) {
    throw error(errc::no_slot, "memory_recurrent::apply_ubatch: the ubatch does not fit");
  }
  size_t max_row = 0;
  for (const layer& l : layers_) {
    max_row = std::max({max_row, l.r.view().nb[1], l.s.view().nb[1]});
  }
  plan.moves.clear();
  plan.zero.clear();
  for (uint32_t k = 0; k < plan.slot.n; ++k) {
    const uint32_t dst = plan.slot.head + k;
    const int32_t src = plan.slot.src0[k];
    if (src < 0) {
      plan.zero.push_back(dst);
    } else if (static_cast<uint32_t>(src) != dst) {
      plan.moves.emplace_back(dst, static_cast<uint32_t>(src));
    }
  }
  plan.tmp.resize(plan.moves.size() * max_row);
  plan.gen = gen_;
  plan.ready = true;
}

memory_recurrent::slot_info memory_recurrent::apply_ubatch(const ubatch& ub) {
  ubatch_plan plan;
  return apply_ubatch(ub, plan);
}

memory_recurrent::slot_info memory_recurrent::apply_ubatch(const ubatch& ub, ubatch_plan& plan) {
  if (!plan.ready || plan.gen != gen_) {
    plan_ubatch(ub, plan);  // throws before any change
  }
  // from here on nothing can fail: the sources are read before any row is
  // written (the reorder may permute rows), like ggml_get_rows into a copy
  plan.ready = false;
  cells_.swap(plan.cells);
  head_ = plan.head;
  used_ = plan.used;
  for (const layer& l : layers_) {
    for (const tensor* t : {&l.r, &l.s}) {
      const tensor_view v = t->view();
      const size_t row = v.nb[1];
      if (row == 0) {
        continue;
      }
      auto* base = static_cast<std::byte*>(v.data);
      for (size_t m = 0; m < plan.moves.size(); ++m) {
        std::memcpy(plan.tmp.data() + m * row, base + plan.moves[m].second * row, row);
      }
      for (size_t m = 0; m < plan.moves.size(); ++m) {
        std::memcpy(base + plan.moves[m].first * row, plan.tmp.data() + m * row, row);
      }
      for (const uint32_t z : plan.zero) {
        std::memset(base + z * row, 0, row);
      }
    }
  }
  ++gen_;
  return std::move(plan.slot);
}

// ---------------------------------------------------------------------------
// batch / update contexts

memory_context_ptr memory_recurrent::make_batch_context(std::span<const ubatch> ubatches,
                                                        batch_allocr::epoch_token epoch) {
  for (const ubatch& ub : ubatches) {
    if (!ub.equal_seqs) {
      // plan 4.4: recurrent memories need equal splits (llama.cpp asserts)
      return std::make_unique<memory_recurrent_context>(memory_status::failed_prepare);
    }
  }
  for (const ubatch& ub : ubatches) {
    validate_ubatch(ub);
  }
  validate_positions(ubatches);
  if (!prepare(ubatches)) {
    return std::make_unique<memory_recurrent_context>(memory_status::failed_prepare);
  }
  auto ctx = std::make_unique<memory_recurrent_context>(
      this, std::vector<ubatch>(ubatches.begin(), ubatches.end()));
  ctx->set_epoch(std::move(epoch));
  return ctx;
}

memory_context_ptr memory_recurrent::init_batch(batch_allocr& balloc, uint32_t n_ubatch,
                                                bool embd_all) {
  if (n_ubatch == 0 || n_ubatch > params_.n_ubatch) {
    throw error(errc::invalid_arg,
                "memory_recurrent::init_batch: n_ubatch " + std::to_string(n_ubatch) +
                    " outside [1, params.n_ubatch = " + std::to_string(params_.n_ubatch) + "]");
  }
  balloc.split_reset();
  std::vector<ubatch> ubatches;
  while (true) {
    // B10: sequential equal split (llama.cpp: "non-sequential equal split can
    // be done if using unified KV cache")
    ubatch ub = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true);
    if (ub.n_tokens == 0) {
      break;
    }
    ubatches.push_back(ub);
  }
  if (ubatches.empty() || balloc.n_used() < balloc.n_tokens()) {
    return std::make_unique<memory_recurrent_context>(memory_status::failed_prepare);
  }
  return make_batch_context(ubatches, balloc.epoch());
}

memory_context_ptr memory_recurrent::init_ubatches(std::span<const ubatch> ubatches) {
  if (ubatches.empty()) {
    return std::make_unique<memory_recurrent_context>(memory_status::failed_prepare);
  }
  return make_batch_context(ubatches, {});
}

memory_context_ptr memory_recurrent::init_full() {
  return memory_recurrent_context::make_full(this);
}

memory_context_ptr memory_recurrent::init_update(const shift_fn* /*fn*/, bool /*optimize*/) {
  return std::make_unique<memory_recurrent_context>(memory_status::no_update);
}

// ---------------------------------------------------------------------------
// sequence operations

void memory_recurrent::clear(bool data) {
  for (cell& c : cells_) {
    c = cell{};
  }
  head_ = 0;
  used_ = 0;
  if (data) {
    buf_->zero();
  }
  ++gen_;
}

memory_recurrent::rm_kind memory_recurrent::rm_decision(seq_id_t seq, pos_t p0,
                                                        pos_t p1) const noexcept {
  normalize_range(p0, p1);
  if (seq < 0) {
    // S-07 (decision D3): the range must cover everything or nothing
    if (p0 == p1) {
      return rm_kind::noop;
    }
    return p0 == 0 && p1 == pos_inf ? rm_kind::drop_all : rm_kind::refuse;
  }
  if (static_cast<uint32_t>(seq) >= params_.n_seq_max) {
    return rm_kind::refuse;  // llama.cpp: invalid seq_id (also covers seq >= size)
  }
  const int32_t t = cells_[static_cast<size_t>(seq)].tail;
  if (t < 0) {
    return rm_kind::noop;
  }
  const cell& c = cells_[static_cast<size_t>(t)];
  if (0 < p0 && p0 <= c.pos && p1 > c.pos) {
    // a suffix cut through the state: a recurrence cannot be undone
    if (c.seq_count() > 1) {
      return rm_kind::refuse;
    }
    return layers_.empty() ? rm_kind::truncate : rm_kind::refuse;
  }
  if (p0 <= c.pos && c.pos < p1) {
    return rm_kind::drop_tail;
  }
  return rm_kind::noop;
}

bool memory_recurrent::can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const {
  return rm_decision(seq, p0, p1) != rm_kind::refuse;
}

bool memory_recurrent::seq_rm(seq_id_t seq, pos_t p0, pos_t p1) {
  switch (rm_decision(seq, p0, p1)) {
    case rm_kind::refuse:
      return false;
    case rm_kind::noop:
      ++gen_;  // a mutating call ends views and contexts (L1), like kv_cache
      return true;
    case rm_kind::truncate: {
      // no recurrent layer: only the position moves back (llama.cpp is_empty())
      const int32_t t = cells_[static_cast<size_t>(seq)].tail;
      cells_[static_cast<size_t>(t)].pos = (p0 < 0 ? 0 : p0) - 1;
      ++gen_;
      return true;
    }
    case rm_kind::drop_tail: {
      const int32_t t = cells_[static_cast<size_t>(seq)].tail;
      drop_seq(seq);
      if (cells_[static_cast<size_t>(t)].is_empty()) {
        move_head_back(static_cast<uint32_t>(t));
      }
      ++gen_;
      return true;
    }
    case rm_kind::drop_all:
      for (cell& c : cells_) {
        c = cell{};
      }
      head_ = 0;
      used_ = 0;
      ++gen_;
      return true;
  }
  return false;
}

void memory_recurrent::seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
  validate_op({detail::seq_op::cp, src, dst, p0, p1, 0});
  if (src == dst) {
    return;
  }
  // B6: the range is ignored, dst always shares the whole state of src
  drop_seq(dst);
  const int32_t t = cells_[static_cast<size_t>(src)].tail;
  if (t >= 0) {
    cells_[static_cast<size_t>(t)].seq.set(static_cast<size_t>(dst));
    cells_[static_cast<size_t>(dst)].tail = t;
  }
  ++gen_;
}

void memory_recurrent::seq_keep(seq_id_t seq) {
  validate_op({detail::seq_op::keep, seq, 0, -1, -1, 0});
  uint32_t new_head = size_;
  for (uint32_t i = 0; i < size_; ++i) {
    cell& c = cells_[i];
    if (static_cast<seq_id_t>(i) != seq) {
      c.tail = -1;
    }
    if (!c.has_seq(seq)) {
      free_cell(i);
      new_head = std::min(new_head, i);
    } else {
      c.seq.reset();
      c.seq.set(static_cast<size_t>(seq));
    }
  }
  move_head_back(new_head);
  ++gen_;
}

void memory_recurrent::seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) {
  validate_op({detail::seq_op::add, seq, 0, p0, p1, shift});
  if (shift == 0) {
    return;
  }
  normalize_range(p0, p1);
  if (p0 == p1) {
    return;
  }
  const int32_t t = cells_[static_cast<size_t>(seq)].tail;
  if (t < 0) {
    return;
  }
  cell& c = cells_[static_cast<size_t>(t)];
  if (c.pos < p0 || c.pos >= p1) {
    return;
  }
  const int64_t p = static_cast<int64_t>(c.pos) + shift;
  if (p < 0) {
    // like kv_cells::pos_add: a position moved below 0 drops the state (S-66)
    drop_seq(seq);
    move_head_back(static_cast<uint32_t>(t));
  } else {
    c.pos = static_cast<pos_t>(p);
  }
  ++gen_;
}

void memory_recurrent::seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) {
  validate_op({detail::seq_op::div, seq, 0, p0, p1, d});
  if (d == 1) {
    return;
  }
  normalize_range(p0, p1);
  if (p0 == p1) {
    return;
  }
  const int32_t t = cells_[static_cast<size_t>(seq)].tail;
  if (t < 0) {
    return;
  }
  cell& c = cells_[static_cast<size_t>(t)];
  if (c.pos >= p0 && c.pos < p1) {
    c.pos /= d;
    ++gen_;
  }
}

pos_t memory_recurrent::seq_pos_min(seq_id_t seq) const {
  check_seq(seq, "seq_pos_min");
  const int32_t t = cells_[static_cast<size_t>(seq)].tail;
  return t < 0 ? -1 : cells_[static_cast<size_t>(t)].pos;
}

pos_t memory_recurrent::seq_pos_max(seq_id_t seq) const {
  check_seq(seq, "seq_pos_max");
  const int32_t t = cells_[static_cast<size_t>(seq)].tail;
  return t < 0 ? -1 : cells_[static_cast<size_t>(t)].pos;
}

// ---------------------------------------------------------------------------
// state (payload "babe.recurrent.1", docs/state-format.md; B11)

void memory_recurrent::state_write(io_write_i& io, seq_id_t seq, uint32_t flags) const {
  if (seq != -1) {
    check_seq(seq, "state_write");
  }
  check_state_flags(flags, "state_write");  // partial_only == the full state
  std::vector<uint32_t> idxs;
  for (uint32_t i = 0; i < size_; ++i) {
    const cell& c = cells_[i];
    if ((seq == -1 && !c.is_empty()) || c.has_seq(seq)) {
      idxs.push_back(i);
    }
  }
  put_u32(io, static_cast<uint32_t>(idxs.size()));
  for (const uint32_t i : idxs) {
    const cell& c = cells_[i];
    put_i32(io, c.pos);
    if (seq != -1) {
      put_u32(io, 0);  // a sequence state carries no ids (llama.cpp)
      continue;
    }
    put_u32(io, c.seq_count());
    for (size_t q = 0; q < c.seq.size(); ++q) {
      if (c.seq.test(q)) {
        put_i32(io, static_cast<int32_t>(q));
      }
    }
  }
  // data: s_trans (0), n_layer (every layer of the model, like hparams.n_layer())
  put_u32(io, 0);
  put_u32(io, static_cast<uint32_t>(spec_.layers.size()));
  for (const bool is_s : {false, true}) {
    for (const layer& l : layers_) {
      const tensor_view t = is_s ? l.s.view() : l.r.view();
      put_i32(io, static_cast<int32_t>(dtype::f32));
      put_u64(io, t.nb[1]);
      for (const uint32_t i : idxs) {
        // outside find_slot an occupied cell holds its own state (src == i)
        io.write(static_cast<const std::byte*>(t.data) + i * t.nb[1], t.nb[1]);
      }
    }
  }
}

// A state payload of state_read, read, checked and placed, not applied yet.
struct memory_recurrent::recr_stage final : detail::state_stage {
  const memory_recurrent* owner = nullptr;
  uint64_t gen = 0;
  bool committed = false;
  bool whole = false;
  std::vector<cell> cells;
  uint32_t head = 0;
  uint32_t used = 0;
  std::vector<uint32_t> idxs;             // target cells of the staged rows
  std::vector<std::vector<std::byte>> r;  // per layer: rows of the cells
  std::vector<std::vector<std::byte>> s;

  [[nodiscard]] pos_t seq_pos_max(seq_id_t q) const override {
    if (q < 0 || static_cast<uint32_t>(q) >= owner->params_.n_seq_max) {
      return -1;
    }
    const int32_t t = cells[static_cast<size_t>(q)].tail;
    return t < 0 ? -1 : cells[static_cast<size_t>(t)].pos;
  }
};

std::unique_ptr<detail::state_stage> memory_recurrent::stage_state_read(io_read_i& io, seq_id_t seq,
                                                                        uint32_t flags) {
  if (seq != -1) {
    check_seq(seq, "state_read");
  }
  check_state_flags(flags, "state_read");
  auto st = std::make_unique<recr_stage>();
  st->owner = this;
  st->gen = gen_;
  st->whole = seq == -1;

  // 1. read and check the whole payload; nothing changes yet
  const uint32_t n = get_u32(io);
  if (n > size_) {
    state_fail(errc::no_slot,
               std::to_string(n) + " cells do not fit into " + std::to_string(size_) + " cells");
  }
  if (!st->whole && n > 1) {
    state_fail(errc::state_format,
               "a sequence state holds " + std::to_string(n) + " cells (at most one)");
  }
  std::vector<pos_t> pos(n);
  std::vector<std::bitset<max_seq>> ids(n);
  std::bitset<max_seq> seen;
  for (uint32_t i = 0; i < n; ++i) {
    pos[i] = get_i32(io);
    if (pos[i] < 0 || pos[i] > max_pos) {
      state_fail(errc::state_format, "cell position " + std::to_string(pos[i]));
    }
    const uint32_t n_seq = get_u32(io);
    if (!st->whole) {
      if (n_seq != 0) {
        state_fail(errc::state_format, "a cell of a sequence state has " + std::to_string(n_seq) +
                                           " sequence ids (expected 0)");
      }
      continue;
    }
    if (n_seq == 0 || n_seq > params_.n_seq_max) {
      state_fail(errc::state_format, "a cell has " + std::to_string(n_seq) +
                                         " sequence ids (n_seq_max " +
                                         std::to_string(params_.n_seq_max) + ")");
    }
    for (uint32_t k = 0; k < n_seq; ++k) {
      const seq_id_t q = get_i32(io);
      if (q < 0 || static_cast<uint32_t>(q) >= params_.n_seq_max) {
        state_fail(errc::state_format, "sequence id " + std::to_string(q) + " outside [0, " +
                                           std::to_string(params_.n_seq_max) + ")");
      }
      if (seen.test(static_cast<size_t>(q))) {
        state_fail(errc::state_format,
                   "sequence " + std::to_string(q) + " has two states (duplicate tail)");
      }
      seen.set(static_cast<size_t>(q));
      ids[i].set(static_cast<size_t>(q));
    }
  }
  const uint32_t s_trans = get_u32(io);
  const uint32_t n_layer = get_u32(io);
  if (s_trans != 0) {
    state_fail(errc::state_mismatch, "transposed s states are not supported");
  }
  if (n_layer != spec_.layers.size()) {
    state_fail(errc::state_mismatch, "the state has " + std::to_string(n_layer) +
                                         " layers, the model " +
                                         std::to_string(spec_.layers.size()));
  }
  st->r.resize(layers_.size());
  st->s.resize(layers_.size());
  for (const bool is_s : {false, true}) {
    for (size_t li = 0; li < layers_.size(); ++li) {
      const layer& l = layers_[li];
      const size_t want = (is_s ? l.s : l.r).view().nb[1];
      const int32_t type = get_i32(io);
      const uint64_t row = get_u64(io);
      if (type != static_cast<int32_t>(dtype::f32) || row != want) {
        state_fail(errc::state_mismatch, "layer " + std::to_string(l.il) + ": " +
                                             (is_s ? "s" : "r") + " type " + std::to_string(type) +
                                             " row " + std::to_string(row) + ", expected 0 row " +
                                             std::to_string(want));
      }
      std::vector<std::byte>& rows = is_s ? st->s[li] : st->r[li];
      rows.resize(want * n);
      io.read_to(rows.data(), rows.size());
    }
  }

  // 2. place the cells on a copy of the metadata
  if (st->whole) {
    // like llama.cpp: clear(true), the cells at 0..n-1, head 0
    st->cells.assign(size_, cell{});
    for (uint32_t i = 0; i < n; ++i) {
      cell& c = st->cells[i];
      c.pos = pos[i];
      c.src = static_cast<int32_t>(i);
      c.seq = ids[i];
      for (size_t q = 0; q < max_seq; ++q) {
        if (ids[i].test(q)) {
          st->cells[q].tail = static_cast<int32_t>(i);
        }
      }
      st->idxs.push_back(i);
    }
    st->head = 0;
    st->used = n;
    return st;
  }

  std::vector<cell> saved = cells_;
  const uint32_t head_old = head_;
  const uint32_t used_old = used_;
  const auto restore = [&]() noexcept {
    cells_.swap(saved);
    head_ = head_old;
    used_ = used_old;
  };
  try {
    // the target sequence is cleared first, also for an empty state (S-44),
    // like seq_rm(seq, -1, -1)
    const int32_t t_old = cells_[static_cast<size_t>(seq)].tail;
    drop_seq(seq);
    if (t_old >= 0 && cells_[static_cast<size_t>(t_old)].is_empty()) {
      move_head_back(static_cast<uint32_t>(t_old));
    }
    if (n == 1) {
      // one token of seq at the restored position (ubatch_reserve(1, 1))
      const std::array<int32_t, 1> n_seq_id{1};
      const std::array<const seq_id_t*, 1> seq_ids{&seq};
      const std::array<seq_id_t, 1> unq{seq};
      ubatch ub;
      ub.n_tokens = 1;
      ub.n_seq_tokens = 1;
      ub.n_seqs = 1;
      ub.n_seqs_unq = 1;
      ub.equal_seqs = true;
      ub.pos = std::span<const pos_t>(pos.data(), 1);
      ub.n_seq_id = n_seq_id;
      ub.seq_id = seq_ids;
      ub.seq_id_unq = unq;
      if (!find_slot_impl(ub, nullptr)) {
        state_fail(errc::no_slot, "no free cell for the state");  // unreachable
      }
      st->idxs.push_back(static_cast<uint32_t>(cells_[static_cast<size_t>(seq)].tail));
    }
    st->cells = cells_;
    st->head = head_;
    st->used = used_;
  } catch (...) {
    restore();
    throw;
  }
  restore();
  return st;
}

bool memory_recurrent::commit_state_read(detail::state_stage& stage) noexcept {
  auto* st = dynamic_cast<recr_stage*>(&stage);
  if (st == nullptr || st->owner != this || st->committed || st->gen != gen_) {
    return false;
  }
  st->committed = true;
  if (st->whole) {
    buf_->zero();
  }
  cells_ = std::move(st->cells);
  head_ = st->head;
  used_ = st->used;
  for (size_t li = 0; li < layers_.size(); ++li) {
    for (const bool is_s : {false, true}) {
      const tensor_view t = is_s ? layers_[li].s.view() : layers_[li].r.view();
      const std::vector<std::byte>& rows = is_s ? st->s[li] : st->r[li];
      const size_t row = t.nb[1];
      for (size_t k = 0; k < st->idxs.size(); ++k) {
        if (row != 0) {
          std::memcpy(static_cast<std::byte*>(t.data) + st->idxs[k] * row, rows.data() + k * row,
                      row);
        }
      }
    }
  }
  ++gen_;
  return true;
}

void memory_recurrent::state_read(io_read_i& io, seq_id_t seq, uint32_t flags) {
  const std::unique_ptr<detail::state_stage> st = stage_state_read(io, seq, flags);
  io.commit_point();
  if (!commit_state_read(*st)) {
    throw error(errc::internal,
                "memory_recurrent::state_read: the staged state could not be committed");
  }
}

// ---------------------------------------------------------------------------
// diagnostics

uint64_t memory_recurrent::state_digest() const {
  detail::digest_hasher h;
  h.u32(size_);
  h.u32(head_);
  h.u32(used_);
  for (const cell& c : cells_) {
    h.i32(c.pos);
    h.i32(c.src);
    h.i32(c.tail);
    for (size_t w = 0; w < max_seq; w += 64) {
      uint64_t bits = 0;
      for (size_t b = 0; b < 64; ++b) {
        if (c.seq.test(w + b)) {
          bits |= uint64_t{1} << b;
        }
      }
      h.u64(bits);
    }
  }
  h.bytes(buf_->data(), buf_->size());
  return h.value();
}

memory_breakdown memory_recurrent::get_breakdown() const {
  memory_breakdown b;
  for (const layer& l : layers_) {
    b.r_bytes += l.r.bytes();
    b.s_bytes += l.s.bytes();
    b.per_layer.push_back(l.r.bytes() + l.s.bytes());
  }
  b.cells_used = used_;
  b.cells_total = size_;
  b.head_per_stream.assign(1, head_);
  return b;
}

void memory_recurrent::check_invariants() const {
  if (cells_.size() != size_) {
    fail_invariant("cell count " + std::to_string(cells_.size()) + ", expected " +
                   std::to_string(size_));
  }
  if (head_ >= size_) {
    fail_invariant("head " + std::to_string(head_) + " >= size " + std::to_string(size_));
  }
  uint32_t used = 0;
  std::vector<int32_t> owner(max_seq, -1);
  for (uint32_t i = 0; i < size_; ++i) {
    const cell& c = cells_[i];
    const std::string at = "cell " + std::to_string(i);
    if (c.is_empty()) {
      if (c.pos != -1 || c.src != -1) {
        fail_invariant(at + " is empty but has pos " + std::to_string(c.pos) + ", src " +
                       std::to_string(c.src));
      }
      continue;
    }
    ++used;
    if (c.pos < 0 || c.pos > max_pos) {
      fail_invariant(at + " is occupied with position " + std::to_string(c.pos));
    }
    if (c.src != static_cast<int32_t>(i)) {
      fail_invariant(at + " takes its state from " + std::to_string(c.src));
    }
    for (size_t q = 0; q < max_seq; ++q) {
      if (!c.seq.test(q)) {
        continue;
      }
      if (q >= params_.n_seq_max) {
        fail_invariant(at + " holds sequence " + std::to_string(q) + " >= n_seq_max");
      }
      if (owner[q] != -1) {
        fail_invariant("sequence " + std::to_string(q) + " has states in cells " +
                       std::to_string(owner[q]) + " and " + std::to_string(i));
      }
      owner[q] = static_cast<int32_t>(i);
    }
  }
  if (used != used_) {
    fail_invariant("used " + std::to_string(used_) + ", counted " + std::to_string(used));
  }
  for (uint32_t i = 0; i < size_; ++i) {
    const int32_t want = i < max_seq ? owner[i] : -1;
    if (cells_[i].tail != want) {
      fail_invariant("tail of sequence " + std::to_string(i) + " is " +
                     std::to_string(cells_[i].tail) + ", its state is in cell " +
                     std::to_string(want));
    }
  }
}

void memory_recurrent::dump(std::ostream& os) const {
  os << "memory_recurrent: size " << size_ << ", head " << head_ << ", used " << used_
     << ", layers " << layers_.size() << '\n';
  for (uint32_t q = 0; q < params_.n_seq_max; ++q) {
    const int32_t t = cells_[q].tail;
    if (t >= 0) {
      os << "  seq " << q << ": cell " << t << ", pos " << cells_[static_cast<size_t>(t)].pos
         << (cells_[static_cast<size_t>(t)].seq_count() > 1 ? " (shared)" : "") << '\n';
    }
  }
  // cell map: '.' empty, the sequence id, or 'M' for a shared cell
  std::string line;
  for (uint32_t i = 0; i < size_; ++i) {
    const cell& c = cells_[i];
    if (c.is_empty()) {
      line += '.';
    } else if (c.seq_count() == 1) {
      for (size_t q = 0; q < max_seq; ++q) {
        if (c.seq.test(q)) {
          line += std::to_string(q);
        }
      }
    } else {
      line += 'M';
    }
    line += ' ';
    if (i % 64 == 63 || i + 1 == size_) {
      os << "  " << line << '\n';
      line.clear();
    }
  }
}

// ---------------------------------------------------------------------------
// memory_recurrent_context

memory_recurrent_context::memory_recurrent_context(memory_status status) : status_(status) {}

memory_recurrent_context::memory_recurrent_context(memory_recurrent* mem,
                                                   std::vector<ubatch> ubatches)
    : mem_(mem), ubatches_(std::move(ubatches)), gen_(mem->generation()) {}

std::unique_ptr<memory_recurrent_context> memory_recurrent_context::make_full(
    memory_recurrent* mem) {
  const uint32_t ns = mem->n_seq_max();
  // like llama_context::graph_reserve: n_ubatch rounded up to a multiple of
  // the sequences, so the reservation covers every real ubatch (S-64)
  const auto per = static_cast<uint32_t>(
      std::max<uint64_t>(1, (uint64_t{mem->params().n_ubatch} + ns - 1) / ns));
  auto balloc = std::make_shared<batch_allocr>();
  const ubatch ub = balloc->ubatch_reserve(per, ns);
  auto ctx = std::make_unique<memory_recurrent_context>(mem, std::vector<ubatch>{ub});
  ctx->reserve_ = std::move(balloc);
  ctx->is_full_ = true;
  ctx->applied_ = true;
  ctx->slot_.head = 0;
  ctx->slot_.n = ns;
  for (uint32_t i = 0; i < ns; ++i) {
    ctx->cells_.push_back(static_cast<int32_t>(i));
    ctx->copies_.push_back(static_cast<int32_t>(i));
    ctx->slot_.src0.push_back(static_cast<int32_t>(i));
  }
  return ctx;
}

memory_recurrent_context::~memory_recurrent_context() = default;

bool memory_recurrent_context::can_apply_batch() const noexcept {
  return mem_ != nullptr && status_ == memory_status::success && !is_full_ && !applied_ &&
         i_cur_ < ubatches_.size() && mem_->generation() == gen_ && !epoch_.expired();
}

bool memory_recurrent_context::prepare_apply() {
  if (!can_apply_batch()) {
    return false;  // stale (L1), the ubatches are gone (L2) or nothing to apply
  }
  if (plan_.ready && plan_i_ == i_cur_ && plan_.gen == mem_->generation()) {
    return true;
  }
  // The plan counts as made for this ubatch only once every allocation of
  // the preparation succeeded: a preparation that throws half-way (here or
  // in plan_ubatch) leaves no ready plan behind, so the next attempt plans
  // again instead of applying a plan without its views (S-89).
  plan_.ready = false;
  const ubatch& ub = ubatches_[i_cur_];
  // the views of the ubatch first (the plan cannot be ready without them),
  // filled from the metadata after the slot below without allocating
  next_cells_.assign(ub.n_seqs_unq, -1);
  next_copies_.assign(ub.n_seqs_unq, -1);
  mem_->plan_ubatch(ub, plan_);  // sets plan_.ready last
  const memory_recurrent::slot_info& slot = plan_.slot;
  for (uint32_t k = 0; k < ub.n_seqs_unq && k < ub.seq_id_unq.size(); ++k) {
    const seq_id_t q = ub.seq_id_unq[k];
    if (q < 0 || static_cast<size_t>(q) >= plan_.cells.size()) {
      continue;
    }
    const int32_t c = plan_.cells[static_cast<size_t>(q)].tail;
    next_cells_[k] = c;
    if (c >= 0 && static_cast<uint32_t>(c) >= slot.head &&
        static_cast<uint32_t>(c) < slot.head + slot.n) {
      next_copies_[k] = slot.src0[static_cast<size_t>(c) - slot.head];
    }
  }
  plan_i_ = i_cur_;
  return true;
}

bool memory_recurrent_context::apply() noexcept {
  if (!can_apply_batch()) {
    return false;  // stale (L1), the ubatches are gone (L2) or nothing to apply
  }
  try {
    if (!prepare_apply()) {
      return false;
    }
  } catch (...) {
    return false;  // nothing changed
  }
  // with the plan of prepare_apply nothing below allocates or throws
  slot_ = mem_->apply_ubatch(ubatches_[i_cur_], plan_);
  cells_.swap(next_cells_);
  copies_.swap(next_copies_);
  applied_ = true;
  gen_ = mem_->generation();
  return true;
}

bool memory_recurrent_context::next() {
  if (mem_ == nullptr || is_full_ || i_cur_ >= ubatches_.size()) {
    return false;
  }
  if (++i_cur_ >= ubatches_.size()) {
    return false;
  }
  applied_ = false;
  cells_.clear();
  copies_.clear();
  return true;
}

const ubatch& memory_recurrent_context::get_ubatch() const {
  if (i_cur_ < ubatches_.size() && !epoch_.expired()) {
    return ubatches_[i_cur_];
  }
  return empty_ubatch_;
}

recr_context_i* memory_recurrent_context::recr() {
  return mem_ != nullptr && !ubatches_.empty() ? this : nullptr;
}

bool memory_recurrent_context::data_ready() const noexcept {
  return mem_ != nullptr && applied_ && i_cur_ < ubatches_.size() && mem_->generation() == gen_ &&
         !epoch_.expired();
}

bool memory_recurrent_context::has_layer(int32_t il) const noexcept {
  return mem_ != nullptr && mem_->has_layer(il);
}

uint32_t memory_recurrent_context::n_seqs() const noexcept {
  if (mem_ == nullptr || i_cur_ >= ubatches_.size() || epoch_.expired()) {
    return 0;
  }
  return ubatches_[i_cur_].n_seqs_unq;
}

int32_t memory_recurrent_context::cell(uint32_t i_seq) const noexcept {
  if (!data_ready() || i_seq >= cells_.size()) {
    return -1;
  }
  return cells_[i_seq];
}

int32_t memory_recurrent_context::s_copy(uint32_t i_seq) const noexcept {
  if (!data_ready() || i_seq >= copies_.size()) {
    return -1;
  }
  return copies_[i_seq];
}

tensor_view memory_recurrent_context::get_r(int32_t il) const noexcept {
  return data_ready() ? mem_->r_tensor(il) : tensor_view{};
}

tensor_view memory_recurrent_context::get_s(int32_t il) const noexcept {
  return data_ready() ? mem_->s_tensor(il) : tensor_view{};
}

}  // namespace babe::kv
