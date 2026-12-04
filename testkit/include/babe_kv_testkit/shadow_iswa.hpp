// shadow_iswa: the reference model of a kv_cache_iswa (docs/plan.md 13.1
// "shadow_model" for kv_iswa, 13.4 P-SWA-1/2, P-SWA-ATOM, P-ATOM for
// composites; docs/semantics.md S-52 .. S-56).
//
// Two shadow_kv children (kv_case_config::iswa_child): base (kv_size cells,
// no window) and swa (the SWA size, the window, SWA eviction and the I7
// purge of shadow_kv). The composite rules are written here as plain code:
//
//   - positions: seq_pos_min / seq_pos_max of the SWA child (S-54);
//   - seq_rm: an invalid id is invalid_arg, otherwise both children (the
//     attention children never refuse, V3);
//   - seq_cp / keep / add / div: the first error of the base child, then of
//     the SWA child; nothing changes on an error (P-ATOM, S-52);
//   - decode: batch validation against the composite positions, n_ubatch
//     <= params.n_ubatch, a pending shift in any child is failed_prepare
//     (V5), a position that does not follow the base child's last position
//     of its sequence is invalid_batch from init_batch (S-29 in the base
//     child: a sequence whose window was lost must be removed before it
//     starts over, S-58), then the split attempts of A2 / S-56: attempt 0 split_simple
//     (only with one unified stream), attempt 1 split_seq with embd_all,
//     otherwise split_equal(sequential = !unified); an attempt succeeds if
//     both children place all of its ubatches (shadow_kv ring search on a
//     copy). Attempt 0 and the multi-stream splits are the independent
//     references of shadow_kv; the unified attempt 1 (sequence sets of
//     shared tokens, S-11 / S-12) takes its ubatches from batch_allocr, whose
//     splits are verified on their own (BatchAllocrSplit.*);
//   - init_update: the children's statuses combined in child order; a
//     success that the composite cannot perform (sizes differ, A4) is
//     failed_compute and the shift stays pending (S-53), unless no occupied
//     cell carries a non-zero shift any more (S-63);
//   - state (S-55): a full state holds both children's states, a
//     state_partial_only state only the SWA child's; a read stages both
//     (base first) and changes nothing on any error; a partial read
//     requires that the base child holds every restored sequence up to its
//     restored last position (state_mismatch otherwise, S-63) and truncates
//     the base child behind that position.
#pragma once

#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/shadow_model.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace babe::kv::testkit {

/// A saved kv_cache_iswa state as the model sees it.
struct shadow_iswa_state {
  seq_id_t seq = -1;
  bool partial = false;
  shadow_state base;  // unused if partial
  shadow_state swa;
  friend bool operator==(const shadow_iswa_state&, const shadow_iswa_state&) = default;
};

/// Predicted outcome of a decode op on the composite.
struct iswa_decode_plan {
  errc error = errc::ok;         // invalid_batch, invalid_arg (n_ubatch)
  bool from_init_batch = false;  // the error is thrown by init_batch, not batch_allocr::init
  memory_status status = memory_status::failed_prepare;
  uint32_t attempt = 0;  // split attempt that placed the batch
  std::vector<shadow_ubatch> ubatches;
  std::vector<shadow_slot> base_slots;  // per ubatch, on success
  std::vector<shadow_slot> swa_slots;
  std::vector<pos_t> positions;
  std::string note;
};

class shadow_iswa {
 public:
  explicit shadow_iswa(const kv_case_config& cfg);

  [[nodiscard]] const kv_case_config& config() const noexcept { return cfg_; }
  [[nodiscard]] const shadow_kv& base() const noexcept { return base_; }
  [[nodiscard]] const shadow_kv& swa() const noexcept { return swa_; }
  /// The child that holds layer il (odd layers: swa).
  [[nodiscard]] const shadow_kv& child_of(int32_t il) const noexcept {
    return il % 2 == 1 ? swa_ : base_;
  }

  // --- the queries the op_generator uses (same names as shadow_kv)
  [[nodiscard]] uint32_t n_stream() const noexcept { return base_.n_stream(); }
  [[nodiscard]] uint32_t size() const noexcept { return base_.size(); }
  [[nodiscard]] uint32_t used(uint32_t stream) const { return base_.used(stream); }
  [[nodiscard]] bool pending_shift() const { return base_.pending_shift() || swa_.pending_shift(); }
  [[nodiscard]] bool valid_seq(seq_id_t s) const noexcept { return base_.valid_seq(s); }
  [[nodiscard]] uint32_t seq_to_stream(seq_id_t s) const { return base_.seq_to_stream(s); }
  /// The composite's positions: those of the SWA child (S-54).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const;
  /// get_can_shift: both children have the same size (A4).
  [[nodiscard]] bool can_shift() const noexcept { return base_.size() == swa_.size(); }

  // --- sequence operations: predicted error code; the state changes only on ok
  errc seq_rm(seq_id_t s, pos_t p0, pos_t p1);
  [[nodiscard]] errc check_seq_op(const op& o) const;
  errc seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1);
  errc seq_keep(seq_id_t s);
  errc seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift);
  errc seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d);
  void clear(bool data = false);

  // --- update
  [[nodiscard]] memory_status init_update_status(bool with_fn) const;
  void apply_update();

  // --- state I/O
  errc save_state(seq_id_t seq, bool partial, shadow_iswa_state& out) const;
  /// corrupt: the blob is damaged, so a read that gets past the staging
  /// fails with state_format at the commit point.
  errc load_state(const shadow_iswa_state& st, seq_id_t dst, bool corrupt = false);
  errc checkpoint_save(int32_t slot, seq_id_t seq, bool partial);
  errc checkpoint_load(int32_t slot, seq_id_t dst);
  [[nodiscard]] const shadow_iswa_state* checkpoint(int32_t slot) const;
  errc state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt);

  // --- decode
  [[nodiscard]] iswa_decode_plan plan_decode(const op& o) const;
  /// The ubatches of split attempt `attempt` (empty if the attempt does not
  /// apply); positions are the resolved positions of the batch.
  [[nodiscard]] std::vector<shadow_ubatch> split(const op& o, const std::vector<pos_t>& positions,
                                                 uint32_t n_ubatch, uint32_t attempt) const;
  /// Places ubatch k of a successful plan in both children.
  void apply_ubatch(const iswa_decode_plan& plan, size_t k);

  void set_fault(shadow_fault f) noexcept;
  [[nodiscard]] shadow_fault fault() const noexcept { return fault_; }
  [[nodiscard]] std::string dump() const;

 private:
  kv_case_config cfg_;
  shadow_kv base_;
  shadow_kv swa_;
  std::map<int32_t, shadow_iswa_state> slots_;  // checkpoints
  shadow_fault fault_ = shadow_fault::none;
};

/// Applies an op to the model as the runner would.
void apply_to_model(shadow_iswa& m, const op& o);

}  // namespace babe::kv::testkit
