// shadow_kv: an obviously correct, slow reference model of the kv_cache
// metadata (docs/plan.md 13.1 "shadow_model", 13.4 P-MB / P-RING / P-ATOM).
//
// The model keeps, per stream, a plain array of cells (position, sorted
// sequence list, accumulated shift, payload id) plus the head of every
// stream and the pending-shift flag. Every operation is written as a direct
// loop over the cells, following the documented babe semantics
// (docs/semantics.md S-18 .. S-29, plan 6.2), not the cache's data
// structures:
//
//   - seq ids: only seq_rm accepts -1; ids outside [0, n_seq_max) are
//     invalid_arg (S-22); a throwing op changes nothing (V2);
//   - seq_rm: cells lose the sequence; the head jumps back to the lowest cell
//     that became empty if that is below the head;
//   - seq_cp in a stream: seq_rm(dst, range) first, then dst joins every cell
//     of src in the range (S-19); across streams: whole sequences only
//     (otherwise unsupported), dst stream := src cells with their shifts,
//     head copied (S-20);
//   - seq_keep: only the stream of the sequence (plan 6.2);
//   - seq_add / seq_div: a shared cell in the range is unsupported (S-21),
//     overflow beyond max_pos is invalid_arg (S-28), a negative position
//     clears the cell; seq_add resets the head (first freed cell, else 0),
//     seq_div leaves it (S-27); shifts accumulate new - old (S-08);
//   - decode: batch validation (S-09, S-16) with its own automatic
//     positions, V5 (pending shift -> failed_prepare), its own reference
//     split (reference_split, written from plan 4.4 / S-11 / S-27 as plain
//     loops; batch_allocr is used only on the implementation side), then
//     per ubatch a reference ring search (find_slot) and placement
//     with SWA eviction and the I7 purge (plan 6.2, S-27). The search is the
//     llama.cpp rule written as a scan: start at the head (or at 0 if
//     head > used + 2 n), take the first n usable cells in ring order, or
//     with require_contiguous the first block of n usable cells that does
//     not wrap. A cell is usable if it is empty or SWA-masked for every
//     owner's next position.
//   - state I/O (M7, docs/state-format.md): state_write refuses with a
//     pending shift (V5); a sequence state holds the sequence's cells in
//     cell order without the SWA-masked ones (window of its last position);
//     partial_only without a window is empty; a whole state is read back
//     into cells 0.. of every stream (heads 0, data of all other cells
//     zeroed); a sequence state first clears the target, then is placed by
//     the ring search like one ubatch (also SWA eviction and I7 purge); no
//     room is no_slot and every failed read changes nothing (S-44).
//
// The model predicts the outcome of every operation (error code or status)
// and the exact cell placement, so the kv_runner can compare the cache with
// it cell by cell after every step.
#pragma once

#include <babe_kv/batch.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_testkit/op.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace babe::kv::testkit {

/// Deliberate oracle bugs for mutation tests of the property harness: a
/// property run with a fault must fail (otherwise the checks are vacuous).
enum class shadow_fault : uint8_t {
  none,
  no_head_jump_back,    // seq_rm never moves the head back
  keep_all_streams,     // seq_keep clears the other sequences in every stream
  no_swa_purge,         // placement skips the I7 purge after SWA reuse
  seq_cp_no_rm,         // seq_cp within a stream keeps dst's old cells (llama.cpp)
  no_stream_data_copy,  // seq_cp across streams copies the metadata but not the K/V data
  rm_zeroes_data,       // seq_rm zeroes the K/V data of the cells it empties
  split_short,          // the reference split uses n_ubatch - 1 (n_ubatch > 1)
  state_no_window,      // a sequence state also keeps SWA-masked cells
  load_keeps_target,    // reading a sequence state does not clear the target first
  // shadow_iswa (M8)
  iswa_base_positions,  // the composite reports the base child's positions
  iswa_no_truncate,     // a state_partial_only read leaves the base child as it was
  iswa_no_precheck,     // a sequence operation changes the children that accept it
  // shadow_recurrent (M9)
  rec_old_rm_rule,      // seq_rm uses plan 8's older formula (a cut at the tail drops it)
  rec_shared_in_place,  // a decode of a shared state updates it in place (no copy-on-write)
  rec_neg_id_refused,   // seq_rm with a negative id always refuses (llama.cpp, not D3)
  // shadow_hybrid (M10)
  hyb_one_sided_rm,  // seq_rm removes from the attention child even if the recurrent child refuses
  hyb_keep_one_stream,  // seq_keep keeps the other streams' attention cells (llama.cpp, H1 broken)
  hyb_cp_partial,       // seq_cp accepts a partial range (attention copies it, the state is shared)
  hyb_no_truncate,      // a state_partial_only read leaves the attention child as it was
};

/// Element d (of n_embd_{k,v}_gqa) of the K (is_v = false) or V row that the
/// token with this payload id writes in layer il: a deterministic value in
/// [-2, 2), different for every (payload, il, K/V, d). Payload 0 means "no
/// token" (zero bytes) and has no value.
[[nodiscard]] float payload_value(uint64_t payload, int32_t il, bool is_v, uint32_t d) noexcept;

struct shadow_cell {
  pos_t pos = -1;
  std::vector<seq_id_t> seqs;  // ascending
  pos_t shift = 0;
  uint64_t payload = 0;  // id of the token placed in the cell (0 = empty cell)

  [[nodiscard]] bool empty() const noexcept { return pos < 0; }
  [[nodiscard]] bool has(seq_id_t s) const noexcept;
  friend bool operator==(const shadow_cell&, const shadow_cell&) = default;
};

/// A saved state as the model sees it (state_write of the whole memory or
/// of one sequence).
struct shadow_state {
  struct cell {
    pos_t pos = -1;
    std::vector<seq_id_t> seqs;  // ascending; a sequence state: only that sequence
    uint64_t data = 0;           // payload id of the K/V bytes
    friend bool operator==(const cell&, const cell&) = default;
  };
  seq_id_t seq = -1;                       // -1 = whole memory
  bool partial = false;                    // written with state_partial_only
  bool empty = false;                      // partial_only without a window: nothing was written
  std::vector<std::vector<cell>> streams;  // whole: per stream; sequence: one list
  friend bool operator==(const shadow_state&, const shadow_state&) = default;
};

/// Batch validation of batch_allocr::init (S-09, S-16) for a memory with
/// n_seq_max sequences whose stored positions are pos_min / pos_max (-1 for
/// an empty sequence): ids in range, no shared token with several streams
/// (multi_stream), automatic positions behind the stored ones, positions in
/// [0, max_pos], every sequence continues at pos_max + 1 without gaps, and
/// coupled sequences have the same stored range. false with the reason if
/// the batch is invalid, otherwise the resolved position of every token.
[[nodiscard]] bool check_batch(const op& o, uint32_t n_seq_max, bool multi_stream,
                               const std::function<pos_t(seq_id_t)>& pos_min,
                               const std::function<pos_t(seq_id_t)>& pos_max,
                               std::vector<pos_t>& positions, std::string& why);

/// Reference split of batch_allocr::split_equal(n_ubatch, sequential = true)
/// (or split_seq with embd_all) for a batch whose tokens have exactly one
/// sequence each, written from plan 4.4 / S-11 / S-27 as plain loops: the
/// token indices of every ubatch, set-major (the tokens of the first
/// sequence set, then the next).
[[nodiscard]] std::vector<std::vector<uint32_t>> split_by_sequence(
    const std::vector<std::vector<seq_id_t>>& seqs, uint32_t n_seq_max, uint32_t n_ubatch,
    bool embd_all);

/// Owned copy of a ubatch: per token its index in the batch, output flag,
/// position and sequence ids, plus the shape fields.
struct shadow_ubatch {
  std::vector<uint32_t> idx;  // batch_idx
  std::vector<bool> output;
  std::vector<pos_t> pos;
  std::vector<std::vector<seq_id_t>> seqs;
  uint32_t n_seqs = 0;
  uint32_t n_seqs_unq = 0;
  bool equal_seqs = false;

  [[nodiscard]] uint32_t n_tokens() const noexcept { return static_cast<uint32_t>(pos.size()); }
  [[nodiscard]] static shadow_ubatch from(const ubatch& ub);
  [[nodiscard]] std::string describe() const;
  friend bool operator==(const shadow_ubatch&, const shadow_ubatch&) = default;
};

/// Placement of one ubatch (kv_cache::slot_info without s0/s1).
struct shadow_slot {
  std::vector<uint32_t> strm;
  std::vector<std::vector<uint32_t>> idxs;

  [[nodiscard]] bool empty() const noexcept { return idxs.empty(); }
  [[nodiscard]] std::string describe() const;
  friend bool operator==(const shadow_slot&, const shadow_slot&) = default;
};

/// Predicted outcome of a decode op.
struct shadow_decode_plan {
  errc error = errc::ok;  // invalid_batch (batch_allocr::init), invalid_arg (n_ubatch)
  memory_status status = memory_status::failed_prepare;
  std::vector<shadow_ubatch> ubatches;
  std::vector<shadow_slot> slots;  // per ubatch, on success
  std::vector<pos_t> positions;    // per token (resolved auto positions)
  std::string note;                // why it fails (for messages)
};

class shadow_kv {
 public:
  explicit shadow_kv(const kv_case_config& cfg);

  [[nodiscard]] const kv_case_config& config() const noexcept { return cfg_; }
  [[nodiscard]] uint32_t n_stream() const noexcept { return static_cast<uint32_t>(cells_.size()); }
  [[nodiscard]] uint32_t size() const noexcept { return cfg_.kv_size; }
  [[nodiscard]] const shadow_cell& cell(uint32_t stream, uint32_t i) const;
  [[nodiscard]] uint32_t head(uint32_t stream) const;
  [[nodiscard]] uint32_t used(uint32_t stream) const;
  [[nodiscard]] uint32_t used_max_p1(uint32_t stream) const;
  [[nodiscard]] bool has_shift(uint32_t stream) const;
  [[nodiscard]] bool pending_shift() const;
  [[nodiscard]] bool valid_seq(seq_id_t s) const noexcept;
  [[nodiscard]] uint32_t seq_to_stream(seq_id_t s) const;
  /// -1 if the sequence holds no cell (also for invalid ids).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const;
  /// Sorted positions of s (a multiset if seq_add/seq_div merged positions).
  [[nodiscard]] std::vector<pos_t> positions(seq_id_t s) const;
  /// Number of cells that are not usable by a new token (occupied and not
  /// SWA-masked for every owner).
  [[nodiscard]] uint32_t unusable(uint32_t stream) const;
  /// Payload id whose K/V bytes cell i of the stream holds in every layer (0 =
  /// zero bytes). Unlike shadow_cell::payload it survives seq_rm & co. (the
  /// cache never touches the data of freed cells) and is only changed by a
  /// placement (the runner writes the token's K/V), a copy between streams
  /// (whole stream) and clear(true).
  [[nodiscard]] uint64_t data(uint32_t stream, uint32_t i) const;

  // --- sequence operations: predicted error code; the state changes only on ok
  errc seq_rm(seq_id_t s, pos_t p0, pos_t p1);
  [[nodiscard]] errc check_seq_op(const op& o) const;  // seq_cp / keep / add / div
  errc seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1);
  errc seq_keep(seq_id_t s);
  errc seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift);
  errc seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d);
  void clear(bool data = false);

  // --- state I/O (M7)
  /// Predicted state_write(seq, partial ? state_partial_only : state_all):
  /// invalid_arg for a bad id, pending_update with a pending shift, else ok
  /// and `out` holds the saved state.
  errc save_state(seq_id_t seq, bool partial, shadow_state& out) const;
  /// Predicted load_state of `st` into dst (-1 = whole memory): state_mismatch
  /// if whole and dst disagree, invalid_arg for a bad dst, no_slot if the
  /// cells do not fit, else ok. Changes the model only on ok.
  errc load_state(const shadow_state& st, seq_id_t dst);
  /// Checkpoint slots (kept outside the memory, like an engine's blobs):
  /// save stores the state on ok; load of an empty slot is a no-op (ok).
  errc checkpoint_save(int32_t slot, seq_id_t seq, bool partial);
  errc checkpoint_load(int32_t slot, seq_id_t dst);
  [[nodiscard]] const shadow_state* checkpoint(int32_t slot) const;
  /// state_rt: save, then load into dst; a corrupted blob (corrupt != 0)
  /// fails with state_format at the commit point unless the load fails
  /// earlier.
  errc state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt);

  /// Status of init_update(fn or nullptr): no_update without pending shift,
  /// failed_compute if the spec has RoPE but no fn is given, else success.
  [[nodiscard]] memory_status init_update_status(bool with_fn) const;
  /// The shift that apply() of an update context hands to fn for a cell
  /// (0 for empty cells), and the reset afterwards.
  [[nodiscard]] pos_t update_delta(uint32_t stream, uint32_t i) const;
  void apply_update();

  // --- decode
  /// Predicts init_batch for the op (no change).
  [[nodiscard]] shadow_decode_plan plan_decode(const op& o) const;
  /// Batch validation of plan_decode (batch_allocr::init with this memory):
  /// false with the reason if the batch is invalid, otherwise the resolved
  /// position of every token.
  [[nodiscard]] bool validate_batch(const op& o, std::vector<pos_t>& positions,
                                    std::string& why) const {
    return batch_valid(o, positions, why);
  }
  /// Reference split of init_batch, independent of batch_allocr: the token
  /// indices of every ubatch. One stream: split_simple (input order, n_ubatch
  /// at a time); several streams (one sequence per token): split_seq with
  /// embd_all, otherwise split_equal(n_ubatch, sequential = true).
  [[nodiscard]] std::vector<std::vector<uint32_t>> reference_split(
      const std::vector<std::vector<seq_id_t>>& seqs, uint32_t n_ubatch, bool embd_all) const;
  /// Places one ubatch (eviction, I7 purge, heads).
  void apply_ubatch(const shadow_slot& slot, const shadow_ubatch& ub);
  /// Reference ring search; empty slot if there is no room.
  [[nodiscard]] shadow_slot find_slot(const shadow_ubatch& ub) const;
  /// Expected get_n_kv for a slot: max over its streams of
  /// min(size, max(pad, round_up(used_max_p1, pad))).
  [[nodiscard]] uint32_t n_kv(const shadow_slot& slot) const;
  /// Expected mask entry (true = visible) for a token of sequence `seq` at
  /// position p_tok and cell i of stream `stream`.
  [[nodiscard]] bool visible(uint32_t stream, uint32_t i, seq_id_t seq, pos_t p_tok,
                             bool causal) const;
  /// is_masked_swa written from the definition (plan 6.2 / S-27).
  [[nodiscard]] static bool swa_masked(swa_type t, uint32_t n_swa, pos_t p_cell, pos_t p_tok);

  void set_fault(shadow_fault f) noexcept { fault_ = f; }
  [[nodiscard]] shadow_fault fault() const noexcept { return fault_; }
  /// kv_cache::set_keep_last_position: the SWA reuse never takes a cell that
  /// holds the last position of one of its sequences (S-82).
  void set_keep_last(bool on) noexcept { keep_last_ = on; }
  [[nodiscard]] std::string dump() const;

 private:
  void normalize(pos_t& p0, pos_t& p1) const noexcept;
  void move_head_back(uint32_t stream, uint32_t freed) noexcept;
  void clear_cell(shadow_cell& c) noexcept;
  bool remove_seq(shadow_cell& c, seq_id_t s);  // true if the cell became empty
  [[nodiscard]] bool usable(uint32_t stream, uint32_t i) const;
  [[nodiscard]] bool batch_valid(const op& o, std::vector<pos_t>& positions,
                                 std::string& why) const;

  kv_case_config cfg_;
  std::vector<std::vector<shadow_cell>> cells_;
  std::vector<uint32_t> heads_;
  std::vector<bool> has_shift_;
  std::vector<std::vector<uint64_t>> data_;  // per stream and cell, see data()
  std::map<int32_t, shadow_state> slots_;    // checkpoints
  uint64_t next_payload_ = 1;
  shadow_fault fault_ = shadow_fault::none;
  bool keep_last_ = false;
};

/// Owns the arrays of a batch_view built from the tokens of a decode op.
class batch_storage {
 public:
  explicit batch_storage(const op& o);
  /// pos == nullptr if the op uses automatic positions.
  [[nodiscard]] batch_view view() const;

 private:
  bool auto_pos_ = false;
  std::vector<pos_t> pos_;
  std::vector<int32_t> n_seq_id_;
  std::vector<std::vector<seq_id_t>> seqs_;
  std::vector<const seq_id_t*> seq_ptr_;
  std::vector<int8_t> output_;
};

}  // namespace babe::kv::testkit
