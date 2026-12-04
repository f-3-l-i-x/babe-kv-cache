// shadow_recurrent: the reference model of a memory_recurrent (docs/plan.md
// 13.1 "shadow_model" for recurrent, 13.4 P-REC, P-ATOM, P-STATE;
// docs/semantics.md S-07, S-64 .. S-69).
//
// The model knows no cells: it keeps, per sequence, the state it holds as a
// group (the last position folded into the state, the sequences that share
// it, and its data: the r then s elements of every layer, concatenated).
// Sharing a group is what sharing a cell means in the memory; where a state
// lives (cell index, head, reorder) is left to the implementation, whose
// placement the runner checks through the rules that hold for any placement
// (one cell per group, the cells of a ubatch form the contiguous block of
// llama.cpp's reorder, B4). The rules are written as plain code:
//
//   - seq_rm (verified rule, S-66 / S-69; D3 for negative ids, S-07): after
//     p0 < 0 -> 0, p1 < 0 -> inf, for a state at P: 0 < p0 <= P < p1 is
//     refused; p0 <= P < p1 drops the state; anything else changes nothing;
//     ids >= n_seq_max are refused; a negative id: an empty range changes
//     nothing, [0, inf) drops every state, any other range is refused;
//   - seq_cp: ids outside [0, n_seq_max) are invalid_arg; dst drops its
//     state and joins src's group (the range is ignored); seq_keep: every
//     other sequence loses its state; seq_add / seq_div: only a state whose
//     position lies in [p0, p1) moves, a shared one is unsupported, a result
//     above max_pos invalid_arg, below 0 drops the state;
//   - decode: the batch rules of batch_allocr::init (check_batch with the
//     state positions), n_ubatch <= params.n_ubatch, then the split of B10:
//     split_seq with embd_all, otherwise split_equal(n_ubatch, sequential =
//     true); for batches with one sequence per token the independent
//     reference split_by_sequence, for tokens of several sequences the
//     ubatches of batch_allocr (verified on their own, BatchAllocrSplit.*).
//     A split that cannot take the whole batch is failed_prepare; a ubatch
//     whose sequence sets do not have equal sequences is invalid_batch from
//     init_batch (S-65). There is always room (size >= n_seq_max).
//   - placement of a ubatch: the extra sequences of a token drop their own
//     state; the first sequence of a set keeps its unshared state, copies a
//     shared one (copy-on-write) or starts from zeros; then every sequence of
//     the set shares the result, and each token folds into it;
//   - nothing is ever pending: init_update is no_update;
//   - state I/O (S-67): partial_only is the full state; a whole state holds
//     every group, a sequence state the sequence's state alone; a sequence
//     read clears the target first, a whole read replaces everything; a
//     whole state into a sequence (or the reverse) is state_mismatch, a bad
//     target id invalid_arg, and a damaged blob fails at the commit point
//     (state_format) without any change.
//
// Data: every token of a decode op gets a payload id (in the order the
// ubatches are applied); its fold of a state element is
// rec_fold(x, payload, il, is_s, d) = x * 0.5 + payload_value(payload, il,
// is_s, d), applied to the r elements then the s elements of every layer.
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

/// One element of a state after a token with this payload id: the engine's
/// update of the toy runner (the same arithmetic on both sides).
[[nodiscard]] float rec_fold(float x, uint64_t payload, int32_t il, bool is_s, uint32_t d) noexcept;

/// The state of one or more sequences (one cell of the memory).
struct shadow_rec_group {
  pos_t pos = -1;
  std::vector<seq_id_t> seqs;  // ascending
  std::vector<float> data;     // r then s of every layer, in layer order
  friend bool operator==(const shadow_rec_group&, const shadow_rec_group&) = default;
};

/// A saved state as the model sees it.
struct shadow_rec_state {
  seq_id_t seq = -1;  // -1 = whole memory
  bool partial = false;
  std::vector<shadow_rec_group> cells;  // a sequence state: at most one, seqs empty
  friend bool operator==(const shadow_rec_state&, const shadow_rec_state&) = default;
};

/// Predicted outcome of a decode op.
struct rec_decode_plan {
  errc error = errc::ok;         // invalid_batch, invalid_arg (n_ubatch)
  bool from_init_batch = false;  // the error is thrown by init_batch, not batch_allocr::init
  memory_status status = memory_status::failed_prepare;
  std::vector<shadow_ubatch> ubatches;
  std::vector<pos_t> positions;
  std::string note;
};

/// What the placement of one ubatch did, per sequence set.
struct rec_apply_info {
  std::vector<bool> fresh;                     // the state started from zeros
  std::vector<bool> copied;                    // copy-on-write of a shared state
  std::vector<std::vector<float>> before;      // the state before the set's tokens
  std::vector<std::vector<uint64_t>> payload;  // the payload id of every token of the set
};

class shadow_recurrent {
 public:
  explicit shadow_recurrent(const kv_case_config& cfg);

  [[nodiscard]] const kv_case_config& config() const noexcept { return cfg_; }
  /// Elements of a state (sum of n_embd_r + n_embd_s over the layers) and
  /// the r / s widths of layer il.
  [[nodiscard]] uint32_t width() const noexcept { return width_; }
  [[nodiscard]] uint32_t n_embd_r(int32_t il) const;
  [[nodiscard]] uint32_t n_embd_s(int32_t il) const;

  // --- the queries the op_generator uses (same names as shadow_kv)
  [[nodiscard]] uint32_t n_stream() const noexcept { return 1; }
  /// Cells of the memory (rs_size or n_seq_max).
  [[nodiscard]] uint32_t size() const noexcept { return size_; }
  /// Occupied cells (= groups).
  [[nodiscard]] uint32_t used(uint32_t /*stream*/ = 0) const noexcept {
    return static_cast<uint32_t>(groups_.size());
  }
  [[nodiscard]] bool pending_shift() const noexcept { return false; }
  [[nodiscard]] bool valid_seq(seq_id_t s) const noexcept;
  [[nodiscard]] uint32_t seq_to_stream(seq_id_t /*s*/) const noexcept { return 0; }
  /// The state position (min == max), -1 without a state or for a bad id.
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const;

  /// The group of sequence s (nullptr without a state).
  [[nodiscard]] const shadow_rec_group* group_of(seq_id_t s) const;
  [[nodiscard]] const std::vector<shadow_rec_group>& groups() const noexcept { return groups_; }

  // --- sequence operations
  /// seq_rm never throws: the result (false = refused, nothing changed).
  bool seq_rm(seq_id_t s, pos_t p0, pos_t p1);
  [[nodiscard]] bool can_seq_rm(seq_id_t s, pos_t p0, pos_t p1) const;
  [[nodiscard]] errc check_seq_op(const op& o) const;  // seq_cp / keep / add / div
  errc seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1);
  errc seq_keep(seq_id_t s);
  errc seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift);
  errc seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d);
  void clear(bool data = false);

  // --- update: nothing is ever pending
  [[nodiscard]] static memory_status init_update_status(bool /*with_fn*/) noexcept {
    return memory_status::no_update;
  }

  // --- state I/O
  errc save_state(seq_id_t seq, bool partial, shadow_rec_state& out) const;
  errc load_state(const shadow_rec_state& st, seq_id_t dst);
  errc checkpoint_save(int32_t slot, seq_id_t seq, bool partial);
  errc checkpoint_load(int32_t slot, seq_id_t dst);
  [[nodiscard]] const shadow_rec_state* checkpoint(int32_t slot) const;
  errc state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt);

  // --- decode
  [[nodiscard]] rec_decode_plan plan_decode(const op& o) const;
  /// Places one ubatch of a successful plan and folds its tokens.
  rec_apply_info apply_ubatch(const shadow_ubatch& ub);

  void set_fault(shadow_fault f) noexcept { fault_ = f; }
  [[nodiscard]] shadow_fault fault() const noexcept { return fault_; }
  [[nodiscard]] std::string dump() const;

 private:
  enum class rm_kind : uint8_t {
    refuse,
    noop,
    drop,
    drop_all
  };
  [[nodiscard]] rm_kind rm_decision(seq_id_t s, pos_t p0, pos_t p1) const;
  [[nodiscard]] int find(seq_id_t s) const;  // index of s's group, -1 if none
  void drop(seq_id_t s);
  void fold(std::vector<float>& st, uint64_t payload) const;

  kv_case_config cfg_;
  uint32_t size_ = 0;
  uint32_t width_ = 0;
  std::vector<uint32_t> r_width_;
  std::vector<uint32_t> s_width_;
  std::vector<shadow_rec_group> groups_;
  std::map<int32_t, shadow_rec_state> slots_;  // checkpoints
  uint64_t next_payload_ = 1;
  shadow_fault fault_ = shadow_fault::none;
};

/// Applies an op to the model as the runner would.
void apply_to_model(shadow_recurrent& m, const op& o);

}  // namespace babe::kv::testkit
