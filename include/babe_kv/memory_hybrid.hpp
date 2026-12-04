// Hybrid memory of models that mix attention and recurrent layers
// (docs/plan.md section 9; llama_memory_hybrid in src/llama-memory-hybrid.cpp
// at 32da68d, verified in docs/llama-verification.md part 2, section C).
//
// Two built-in children over the same sequences and ubatches:
//   attn  one kv_cache for every attention layer (params.kv_size cells per
//         stream); if every attention layer is attn_swa, the cache gets the
//         window of the spec as its mask (plan 4.3, semantics.md S-13);
//   recr  one memory_recurrent for every recurrent layer (params.rs_cells()
//         cells).
// Models that mix attn_full and attn_swa layers next to recurrent layers
// (llama_memory_hybrid_iswa) are error(unsupported) in v0.1.
//
// Split (C2): a single attempt, split_seq with embd_all, otherwise
// split_equal(n_ubatch, sequential = !unified) with unified = (the attention
// child has one stream); both children place the same ubatches, the
// recurrent child first (prepare and apply, semantics.md S-79).
// Context: attn() forwards by layer to the attention child, recr() is the
// recurrent child's view.
// seq_rm (C3): the recurrent child decides first; false changes nothing,
// otherwise the attention child removes the same range. Every negative id
// means "every sequence" (D3, S-07), an id >= n_seq_max returns false.
// seq_cp / seq_keep / seq_add / seq_div are checked on both children and
// against H1 first, then run on both (S-77).
// Positions (C4): seq_pos_min = max(attn, recr), seq_pos_max = min(attn,
// recr); get_can_shift() is the attention child's.
// H1: seq_pos_max(attn) == seq_pos_max(recr) for every sequence after every
// public operation (check_invariants).
// State (C5): payload "babe.hybrid.1", sections attn (tag 1) and recr (tag
// 2); state_partial_only holds the recurrent section (and the windowed
// attention section, if the attention child has a window) and reading it
// truncates the attention child behind the restored position in the same
// call, so that H1 holds at once (S-78).
#pragma once

#include <babe_kv/composite_memory.hpp>
#include <babe_kv/export.h>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <vector>

namespace babe::kv {

class BABE_KV_EXPORT memory_hybrid final : public composite_memory {
 public:
  /// State section tags of the children.
  static constexpr uint32_t tag_attn = 1;
  static constexpr uint32_t tag_recr = 2;

  /// params.validate(spec) first; error(invalid_arg) unless spec.classify()
  /// is hybrid; error(unsupported) if the attention layers mix attn_full and
  /// attn_swa; allocation failure throws error(oom).
  memory_hybrid(const model_memory_spec& spec, const memory_params& params);
  ~memory_hybrid() override;
  memory_hybrid(const memory_hybrid&) = delete;
  memory_hybrid& operator=(const memory_hybrid&) = delete;

  [[nodiscard]] kv_cache* get_mem_attn() const noexcept { return attn_; }
  [[nodiscard]] memory_recurrent* get_mem_recr() const noexcept { return recr_; }

  /// The attention child's (C4).
  [[nodiscard]] bool get_can_shift() const override;

  /// C3: false if the recurrent child refuses (no child changes, nothing is
  /// thrown for any id), otherwise the attention child's answer for the same
  /// range (a negative id is passed on as -1).
  [[nodiscard]] bool can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const override;
  bool seq_rm(seq_id_t seq, pos_t p0, pos_t p1) override;
  /// Like every composite, then (non-unified) the other sequences' cells of
  /// the attention child are removed as well, like the recurrent child drops
  /// their states (H1, S-77).
  void seq_keep(seq_id_t seq) override;

  /// The children's checks plus the hybrid rules (S-77): seq_cp needs a
  /// range that covers every position of src and dst in the attention
  /// child (the recurrent state is always copied whole); seq_add / seq_div
  /// must leave the attention child and the recurrent state at the same
  /// last position. error(unsupported) otherwise.
  [[nodiscard]] errc check_seq_op(const detail::seq_op& op) const override;
  void validate_seq_op(const detail::seq_op& op) const override;

  /// The composite's staged read, plus H1 for the result: every affected
  /// sequence must end at the same position in both children (a checkpoint
  /// needs the attention child to hold the restored position itself),
  /// otherwise error(state_mismatch) and nothing changes (S-78).
  std::unique_ptr<detail::state_stage> stage_state_read(io_read_i& io, seq_id_t seq,
                                                        uint32_t flags) override;

  /// The children's invariants and H1 (error(internal)).
  void check_invariants() const override;
  void dump(std::ostream& os) const override;

 private:
  memory_hybrid(const model_memory_spec& spec, const memory_params& params,
                std::vector<child> children);
  static std::vector<child> make_children(const model_memory_spec& spec,
                                          const memory_params& params);
  /// Last position of seq in the attention child after the shift of op
  /// (add / div), -1 if none is left.
  [[nodiscard]] pos_t attn_pos_max_after(const detail::seq_op& op, pos_t p0, pos_t p1) const;

  kv_cache* attn_ = nullptr;
  memory_recurrent* recr_ = nullptr;
};

}  // namespace babe::kv
