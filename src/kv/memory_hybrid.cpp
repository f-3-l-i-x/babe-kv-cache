// memory_hybrid: port of llama_memory_hybrid (src/llama-memory-hybrid.cpp at
// 32da68d) on top of composite_memory. Deviations: docs/semantics.md S-75 ff.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/version.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv {

namespace {

constexpr pos_t pos_inf = std::numeric_limits<pos_t>::max();

// llama.cpp's normalisation of a sequence range: p0 < 0 -> 0, p1 < 0 -> inf
void normalize_range(pos_t& p0, pos_t& p1) noexcept {
  if (p0 < 0) {
    p0 = 0;
  }
  if (p1 < 0) {
    p1 = pos_inf;
  }
}

bool is_attn_layer(const model_memory_spec& spec, int32_t il) {
  return il >= 0 && static_cast<size_t>(il) < spec.layers.size() &&
         is_attention(spec.layers[static_cast<size_t>(il)].kind);
}

bool is_recr_layer(const model_memory_spec& spec, int32_t il) {
  return il >= 0 && static_cast<size_t>(il) < spec.layers.size() &&
         spec.layers[static_cast<size_t>(il)].kind == layer_kind::recurrent;
}

void checked(const model_memory_spec& spec, const memory_params& params) {
  params.validate(spec);
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::hybrid) {
    throw error(errc::invalid_arg,
                "memory_hybrid: the model must mix attention and recurrent layers (memory class "
                "hybrid), this one is " +
                    std::string(to_string(kind)));
  }
  bool full = false;
  bool swa = false;
  for (const layer_spec& l : spec.layers) {
    full = full || l.kind == layer_kind::attn_full;
    swa = swa || l.kind == layer_kind::attn_swa;
  }
  if (full && swa) {
    throw error(errc::unsupported,
                "memory_hybrid: attention layers that mix attn_full and attn_swa next to "
                "recurrent layers (llama_memory_hybrid_iswa) are not supported in v0.1");
  }
}

// true if every attention layer is attn_swa: the attention child then has
// the window of the spec (kv_cache, plan 4.3 rule 5)
bool all_attn_swa(const model_memory_spec& spec) {
  bool any = false;
  for (const layer_spec& l : spec.layers) {
    if (l.kind == layer_kind::attn_full) {
      return false;
    }
    any = any || l.kind == layer_kind::attn_swa;
  }
  return any;
}

memory_info make_info(const model_memory_spec& spec, const memory_params& params) {
  memory_info info;
  info.name = "hybrid";
  info.version = BABE_KV_VERSION_STRING;
  info.origin = "builtin";
  info.state_format_id = "babe.hybrid.1";
  info.kind = memory_kind::hybrid;
  info.caps = cap_attn_full | cap_attn_swa | cap_recurrent | cap_seq_cp | cap_shift | cap_state_io |
              cap_unified | cap_multi_stream | cap_f16 | cap_q8_0 | cap_seq_add | cap_composable;
  info.n_stream = params.n_stream();
  info.unified = params.unified;
  info.swa = all_attn_swa(spec) ? spec.swa : swa_type::none;
  info.n_swa = all_attn_swa(spec) ? spec.n_swa : 0;
  return info;
}

}  // namespace

std::vector<composite_memory::child> memory_hybrid::make_children(const model_memory_spec& spec,
                                                                  const memory_params& params) {
  checked(spec, params);
  const auto attn_layers = [spec](int32_t il) { return is_attn_layer(spec, il); };
  const auto recr_layers = [spec](int32_t il) { return is_recr_layer(spec, il); };
  std::vector<child> c(2);
  // attn: every attention layer, kv_size cells; the window of the spec if
  // every attention layer is attn_swa (C1, plan 4.3)
  auto attn = std::make_unique<kv_cache>(spec, params, attn_layers);
  const bool windowed = attn->swa() != swa_type::none;
  // the window's reuse never takes a sequence's last position, so the
  // attention child keeps the position the recurrent state is at (H1) also
  // where the window masks it for the next token (S-82)
  attn->set_keep_last_position(true);
  c[0].comp = attn.get();
  c[0].mem = std::move(attn);
  c[0].layers = attn_layers;
  c[0].name = "attn";
  c[0].tag = tag_attn;
  // a windowed attention child is part of a checkpoint, like the SWA child
  // of llama_memory_hybrid_iswa (S-78)
  c[0].partial = windowed;
  // recr: every recurrent layer, rs_cells() cells
  auto recr = std::make_unique<memory_recurrent>(spec, params, recr_layers);
  c[1].comp = recr.get();
  c[1].mem = std::move(recr);
  c[1].layers = recr_layers;
  c[1].name = "recr";
  c[1].tag = tag_recr;
  c[1].partial = true;
  return c;
}

memory_hybrid::memory_hybrid(const model_memory_spec& spec, const memory_params& params)
    : memory_hybrid(spec, params, make_children(spec, params)) {}

memory_hybrid::memory_hybrid(const model_memory_spec& spec, const memory_params& params,
                             std::vector<child> children)
    : composite_memory(
          spec, params, std::move(children),
          // C2: one attempt; split_seq with embd_all, otherwise
          // split_equal(sequential = !unified), unified = one attention stream
          [unified = params.n_stream() == 1](
              batch_allocr& balloc, uint32_t n_ubatch, bool embd_all,
              uint32_t attempt) -> std::optional<std::vector<ubatch>> {
            if (attempt > 0) {
              return std::nullopt;
            }
            std::vector<ubatch> ubatches;
            while (true) {
              ubatch ub =
                  embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified);
              if (ub.n_tokens == 0) {
                break;
              }
              ubatches.push_back(ub);
            }
            return ubatches;
          },
          make_info(spec, params)),
      attn_(dynamic_cast<kv_cache*>(&child_memory(0))),
      recr_(dynamic_cast<memory_recurrent*>(&child_memory(1))) {
  // C2: the recurrent child prepares first; it also applies first (both
  // children reserve before either applies, so the order only matters for a
  // child that cannot prepare, S-79)
  set_batch_order({1, 0});
}

memory_hybrid::~memory_hybrid() = default;

bool memory_hybrid::get_can_shift() const {
  return attn_->get_can_shift();
}

// ---------------------------------------------------------------------------
// sequence operations

bool memory_hybrid::can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const {
  // C3: the recurrent child first; its refusal ends the call without asking
  // the attention child, which would throw for ids it does not know (S-76)
  if (!recr_->can_seq_rm(seq, p0, p1)) {
    return false;
  }
  return attn_->can_seq_rm(seq < 0 ? -1 : seq, p0, p1);
}

bool memory_hybrid::seq_rm(seq_id_t seq, pos_t p0, pos_t p1) {
  if (!can_seq_rm(seq, p0, p1)) {
    return false;  // no child changes (V2)
  }
  const bool ok_recr = recr_->seq_rm(seq, p0, p1);
  const bool ok_attn = attn_->seq_rm(seq < 0 ? -1 : seq, p0, p1);
  return ok_recr && ok_attn;
}

void memory_hybrid::seq_keep(seq_id_t seq) {
  composite_memory::seq_keep(seq);  // checked on both children first
  if (attn_->n_stream() == 1) {
    return;  // the attention child kept only seq in its single stream
  }
  // kv_cache::seq_keep acts on the stream of seq only (verified part 1,
  // 3.11), the recurrent child drops every other state (B7): remove the
  // other sequences from the attention child too, so that H1 holds (S-77).
  // These removals cannot fail after the children changed: the ids are
  // valid and kv_cache::seq_rm never allocates (S-87), so seq_keep stays
  // atomic (V2).
  for (uint32_t s = 0; s < params().n_seq_max; ++s) {
    const auto t = static_cast<seq_id_t>(s);
    if (t != seq && attn_->seq_pos_max(t) >= 0) {
      (void)attn_->seq_rm(t, -1, -1);
    }
  }
}

pos_t memory_hybrid::attn_pos_max_after(const detail::seq_op& op, pos_t p0, pos_t p1) const {
  const bool is_add = op.kind == detail::seq_op::add;
  const kv_cells& cells = attn_->cells(attn_->seq_to_stream(op.seq));
  int64_t best = -1;
  cells.for_each_cell(op.seq, 0, pos_inf, [&](uint32_t i) {
    const int64_t x = cells.pos_get(i);
    int64_t y = x;
    if (x >= p0 && x < p1) {
      y = is_add ? x + op.arg : x / op.arg;
    }
    best = std::max(best, y < 0 ? int64_t{-1} : y);
  });
  return static_cast<pos_t>(best);
}

void memory_hybrid::validate_seq_op(const detail::seq_op& op) const {
  composite_memory::validate_seq_op(op);  // ids, shared cells, overflow (child named)
  pos_t p0 = op.p0;
  pos_t p1 = op.p1;
  switch (op.kind) {
    case detail::seq_op::cp: {
      if (op.seq == op.dst) {
        return;
      }
      // the recurrent child shares the whole state of src (B6): the
      // attention child must copy the whole sequence as well, and dst must
      // lose every position of its own, or the children would hold two
      // different histories of dst (H1, S-77)
      normalize_range(p0, p1);
      for (const seq_id_t q : {op.seq, op.dst}) {
        const pos_t lo = attn_->seq_pos_min(q);
        const pos_t hi = attn_->seq_pos_max(q);
        if (lo >= 0 && (p0 > lo || p1 <= hi)) {
          throw error(errc::unsupported,
                      "memory_hybrid::seq_cp: the recurrent state is copied whole, so the range "
                      "must cover every position of sequence " +
                          std::to_string(q) + " ([" + std::to_string(lo) + ", " +
                          std::to_string(hi) + "])");
        }
      }
      return;
    }
    case detail::seq_op::keep:
      return;
    case detail::seq_op::add:
    case detail::seq_op::div: {
      const bool is_add = op.kind == detail::seq_op::add;
      if ((is_add && op.arg == 0) || (!is_add && op.arg == 1)) {
        return;
      }
      normalize_range(p0, p1);
      if (p0 == p1) {
        return;
      }
      const pos_t a = attn_pos_max_after(op, p0, p1);
      const pos_t tail = recr_->seq_pos_max(op.seq);
      int64_t r = tail;
      if (tail >= p0 && tail < p1) {
        r = is_add ? static_cast<int64_t>(tail) + op.arg : tail / op.arg;
      }
      r = r < 0 ? -1 : r;
      if (a != r) {
        const char* what = is_add ? "seq_add" : "seq_div";
        throw error(errc::unsupported, std::string("memory_hybrid::") + what + ": sequence " +
                                           std::to_string(op.seq) + " would end at position " +
                                           std::to_string(a) + " in the attention child and at " +
                                           std::to_string(r) + " in the recurrent state (H1)");
      }
      return;
    }
  }
}

errc memory_hybrid::check_seq_op(const detail::seq_op& op) const {
  try {
    validate_seq_op(op);
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

// ---------------------------------------------------------------------------
// state

std::unique_ptr<detail::state_stage> memory_hybrid::stage_state_read(io_read_i& io, seq_id_t seq,
                                                                     uint32_t flags) {
  std::unique_ptr<detail::state_stage> st = composite_memory::stage_state_read(io, seq, flags);
  // H1 for the result: the position each child will end at
  std::vector<seq_id_t> seqs;
  if (seq >= 0) {
    seqs.push_back(seq);
  } else {
    for (uint32_t s = 0; s < params().n_seq_max; ++s) {
      seqs.push_back(static_cast<seq_id_t>(s));
    }
  }
  for (const seq_id_t s : seqs) {
    const std::optional<pos_t> r = staged_seq_pos_max(*st, 1, s);
    if (!r) {
      throw error(errc::internal,
                  "memory_hybrid::state_read: the recurrent section was not staged");
    }
    std::optional<pos_t> a = staged_seq_pos_max(*st, 0, s);
    if (!a) {
      // truncated behind the restored position (seq_rm(s, r + 1, -1)): the
      // attention child then ends at its last position <= r
      a = -1;
      if (*r >= 0) {
        const kv_cells& cells = attn_->cells(attn_->seq_to_stream(s));
        const std::vector<uint32_t> keep = cells.seq_cells(s, 0, *r + 1);
        a = keep.empty() ? -1 : cells.pos_get(keep.back());
      }
    }
    if (*a != *r) {
      throw error(errc::state_mismatch,
                  "memory_hybrid::state_read: sequence " + std::to_string(s) +
                      " would end at position " + std::to_string(*a) +
                      " in the attention child and at " + std::to_string(*r) +
                      " in the recurrent state (H1)" +
                      (*a < *r ? "; the attention child does not hold the restored position" : ""));
    }
  }
  return st;
}

// ---------------------------------------------------------------------------
// diagnostics

void memory_hybrid::check_invariants() const {
  composite_memory::check_invariants();
  for (uint32_t s = 0; s < params().n_seq_max; ++s) {
    const auto q = static_cast<seq_id_t>(s);
    const pos_t a = attn_->seq_pos_max(q);
    const pos_t r = recr_->seq_pos_max(q);
    if (a != r) {
      throw error(errc::internal, "hybrid invariant H1 violated: sequence " + std::to_string(s) +
                                      " ends at position " + std::to_string(a) +
                                      " in the attention child and at " + std::to_string(r) +
                                      " in the recurrent child");
    }
  }
}

void memory_hybrid::dump(std::ostream& os) const {
  composite_memory::dump(os);
  os << "H1 (last positions, attn == recr):";
  bool any = false;
  for (uint32_t s = 0; s < params().n_seq_max; ++s) {
    const auto q = static_cast<seq_id_t>(s);
    const pos_t a = attn_->seq_pos_max(q);
    const pos_t r = recr_->seq_pos_max(q);
    if (a < 0 && r < 0) {
      continue;
    }
    any = true;
    os << " seq " << s << ": " << a << (a == r ? " == " : " != ") << r << ';';
  }
  os << (any ? "\n" : " no sequence\n");
}

}  // namespace babe::kv
