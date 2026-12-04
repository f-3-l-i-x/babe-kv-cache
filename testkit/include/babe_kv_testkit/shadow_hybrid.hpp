// shadow_hybrid: the reference model of a memory_hybrid (docs/plan.md 13.1
// "shadow_model" for hybrid, 13.4 P-HYB, P-ATOM, P-STATE; docs/semantics.md
// S-75 .. S-81).
//
// Built from the two existing models: a shadow_kv for the attention child
// (kv_size cells per stream, the window of the spec if the attention layers
// are attn_swa) and a shadow_recurrent for the recurrent child (rs_size or
// n_seq_max states). The hybrid rules are written here as plain code:
//
//   - positions (C4): seq_pos_min = max over the children, seq_pos_max =
//     min (-1 if a child has no position); get_can_shift is the attention
//     child's (always true here, n_pos_per_token == 1);
//   - H1: the attention child's and the recurrent child's last position of
//     every sequence agree after every operation (h1_holds());
//   - seq_rm (C3, S-76): the recurrent child decides (S-66; D3 for negative
//     ids, S-07); a refusal changes neither child, otherwise the attention
//     child removes the same range (a negative id as -1);
//   - seq_cp / seq_keep / seq_add / seq_div (S-77): the attention child's
//     error, then the recurrent child's, then the hybrid rules: a seq_cp of
//     src != dst needs a range that covers every attention position of src
//     and of dst; seq_add / seq_div must leave the attention child and the
//     state at the same last position (unsupported otherwise); nothing
//     changes on an error (P-ATOM). seq_keep with several streams also
//     removes the other sequences from the attention child (D5);
//   - decode (C2): batch validation against the composite positions,
//     n_ubatch <= params.n_ubatch, one split attempt (split_seq with
//     embd_all, otherwise split_equal(n_ubatch, sequential = several
//     streams); several streams: the independent split_by_sequence, one
//     stream: the ubatches of batch_allocr, verified on their own); a split
//     that cannot take the whole batch is failed_prepare; then the
//     recurrent child (equal splits, the sequence sets of S-65:
//     invalid_batch from init_batch) and the attention child (a pending
//     shift or no room in the reference ring search: failed_prepare);
//   - init_update: the attention child's status (the recurrent child never
//     has anything pending);
//   - state (S-78): sections attn and recr; state_partial_only holds the
//     recurrent section (and the attention section if it has a window); a
//     read stages the sections (attention first), checks that the attention
//     child holds a partially restored sequence up to its restored position
//     (S-63) and H1 for the result (state_mismatch otherwise), fails at the
//     commit point for a damaged blob, and changes nothing on any error; a
//     partial read without the attention section truncates the attention
//     child behind the restored position of every affected sequence.
#pragma once

#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/shadow_model.hpp>
#include <babe_kv_testkit/shadow_recurrent.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace babe::kv::testkit {

/// A saved memory_hybrid state as the model sees it.
struct shadow_hybrid_state {
  seq_id_t seq = -1;
  bool partial = false;
  bool has_attn = false;  // the attention section (state_all, or partial with a window)
  shadow_state attn;
  shadow_rec_state recr;
  friend bool operator==(const shadow_hybrid_state&, const shadow_hybrid_state&) = default;
};

/// Predicted outcome of a decode op on the hybrid memory.
struct hybrid_decode_plan {
  errc error = errc::ok;         // invalid_batch, invalid_arg (n_ubatch)
  bool from_init_batch = false;  // the error is thrown by init_batch, not batch_allocr::init
  memory_status status = memory_status::failed_prepare;
  bool attn_full = false;  // failed_prepare because the attention child has no room
  std::vector<shadow_ubatch> ubatches;
  std::vector<shadow_slot> attn_slots;  // per ubatch, on success
  std::vector<pos_t> positions;
  std::string note;
};

class shadow_hybrid {
 public:
  explicit shadow_hybrid(const kv_case_config& cfg);

  [[nodiscard]] const kv_case_config& config() const noexcept { return cfg_; }
  [[nodiscard]] const shadow_kv& attn() const noexcept { return attn_; }
  [[nodiscard]] const shadow_recurrent& recr() const noexcept { return recr_; }
  /// The attention child has the window of the spec.
  [[nodiscard]] bool windowed() const noexcept { return cfg_.swa != swa_type::none; }

  // --- the queries the op_generator uses (same names as shadow_kv)
  [[nodiscard]] uint32_t n_stream() const noexcept { return attn_.n_stream(); }
  [[nodiscard]] uint32_t size() const noexcept { return attn_.size(); }
  [[nodiscard]] uint32_t used(uint32_t stream) const { return attn_.used(stream); }
  [[nodiscard]] bool pending_shift() const { return attn_.pending_shift(); }
  [[nodiscard]] bool valid_seq(seq_id_t s) const noexcept { return attn_.valid_seq(s); }
  [[nodiscard]] uint32_t seq_to_stream(seq_id_t s) const { return attn_.seq_to_stream(s); }
  /// The composite's positions (C4).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const;
  [[nodiscard]] static bool can_shift() noexcept { return true; }
  /// H1 in the model: every sequence ends at the same position in both children.
  [[nodiscard]] bool h1_holds() const;

  // --- sequence operations
  /// seq_rm never throws (the recurrent child decides first): the result.
  bool seq_rm(seq_id_t s, pos_t p0, pos_t p1);
  [[nodiscard]] bool can_seq_rm(seq_id_t s, pos_t p0, pos_t p1) const;
  /// seq_cp / keep / add / div: the predicted error code.
  [[nodiscard]] errc check_seq_op(const op& o) const;
  /// The error of the hybrid rules alone (after both children accepted).
  [[nodiscard]] errc h1_rule(const op& o) const;
  errc seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1);
  errc seq_keep(seq_id_t s);
  errc seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift);
  errc seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d);
  void clear(bool data = false);

  // --- update (the attention child's)
  [[nodiscard]] memory_status init_update_status(bool with_fn) const;
  void apply_update();

  // --- state I/O
  errc save_state(seq_id_t seq, bool partial, shadow_hybrid_state& out) const;
  /// corrupt: the blob is damaged, so a read that gets past the staging
  /// fails with state_format at the commit point.
  errc load_state(const shadow_hybrid_state& st, seq_id_t dst, bool corrupt = false);
  errc checkpoint_save(int32_t slot, seq_id_t seq, bool partial);
  errc checkpoint_load(int32_t slot, seq_id_t dst);
  [[nodiscard]] const shadow_hybrid_state* checkpoint(int32_t slot) const;
  errc state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt);

  // --- decode
  [[nodiscard]] hybrid_decode_plan plan_decode(const op& o) const;
  /// Places ubatch k of a successful plan in both children (the recurrent
  /// placement and folds as shadow_recurrent::apply_ubatch reports them).
  rec_apply_info apply_ubatch(const hybrid_decode_plan& plan, size_t k);

  void set_fault(shadow_fault f) noexcept;
  [[nodiscard]] shadow_fault fault() const noexcept { return fault_; }
  [[nodiscard]] std::string dump() const;

 private:
  /// Last attention position of s at or before p (-1 if none).
  [[nodiscard]] pos_t attn_last_at_or_before(seq_id_t s, pos_t p) const;

  kv_case_config cfg_;
  shadow_kv attn_;
  shadow_recurrent recr_;
  std::map<int32_t, shadow_hybrid_state> slots_;  // checkpoints
  shadow_fault fault_ = shadow_fault::none;
};

/// Applies an op to the model as the runner would.
void apply_to_model(shadow_hybrid& m, const op& o);

}  // namespace babe::kv::testkit
