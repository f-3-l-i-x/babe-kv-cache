// Recurrent memory (docs/plan.md section 8; llama_memory_recurrent /
// llama_memory_recurrent_context in src/llama-memory-recurrent.{h,cpp} at
// 32da68d, verified in docs/llama-verification.md part 2, section B).
// Deviations: docs/semantics.md (S-07, S-64 ff.).
//
// One state per sequence: a cell holds the conv (r) and SSM (s) state rows of
// one or more sequences (several after seq_cp or for a token of several
// sequences) and the position of the last token folded into the state. The
// cell vector is overloaded like in llama.cpp: cells_[s].tail is the cell of
// sequence s (or -1), so a sequence id must be smaller than the cell count.
//
// Size (B1): params.rs_cells() cells = rs_size, or max(1, n_seq_max);
// rs_size >= n_seq_max (params.validate), so there is always a free cell for
// every sequence. Tensors per recurrent layer (B2): r = [n_embd_r, size] and
// s = [n_embd_s, size], f32, zeroed on creation.
//
// Batches (B10): init_batch splits with split_seq (embd_all) or
// split_equal(n_ubatch, sequential = true); ubatches without equal_seqs are
// failed_prepare. find_slot follows llama.cpp step by step (B4): own tail
// reused, a sequence without a tail gets an empty cell (zeroed in apply), a
// shared tail is copied into an empty cell (copy-on-write in apply), and the
// cells of the ubatch are reordered into the contiguous block [head, head +
// n_seqs) in ubatch order. apply() performs the row moves of that reorder,
// the copies and the zeroing with memcpy / memset (the engine needs no
// s_copy gather); the engine then updates the rows of cell(i) in place.
//
// Sequence operations (B5-B8): seq_rm can only drop a whole state (or a
// range behind it); seq_cp shares the source's cell; seq_add / seq_div move
// the position of the tail only. Positions: seq_pos_min == seq_pos_max ==
// tail position. get_can_shift() is true, init_update is no_update (B9).
//
// State (B11, payload "babe.recurrent.1", docs/state-format.md): the cells
// and their r/s rows; state_partial_only is the full state. state_read
// reads and checks the whole payload before it changes anything (S-44).
#pragma once

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/export.h>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace babe::kv {

namespace test {
struct memory_recurrent_access;  // white-box tests: corrupts internals to test check_invariants
}  // namespace test

class BABE_KV_EXPORT memory_recurrent final : public memory_i, public detail::composable_i {
 public:
  /// llama_memory_recurrent::mem_cell without the rollback fields (B3).
  struct cell {
    pos_t pos = -1;  // last position folded into the state; -1 = empty
    int32_t src =
        -1;  // where the cell's state is (outside find_slot: the cell itself, -1 if empty)
    int32_t tail = -1;  // as "sequence meta" entry cells_[s]: the cell of sequence s
    std::bitset<max_seq> seq;

    [[nodiscard]] bool is_empty() const noexcept { return seq.none(); }
    [[nodiscard]] bool has_seq(seq_id_t s) const noexcept {
      return s >= 0 && s < max_seq && seq.test(static_cast<size_t>(s));
    }
    [[nodiscard]] uint32_t seq_count() const noexcept { return static_cast<uint32_t>(seq.count()); }
  };

  /// Where a ubatch went (find_slot): the block [head, head + n) and, for
  /// every cell of the block, the row its state comes from (src0 in
  /// llama.cpp): the cell itself (unchanged), another cell (moved by the
  /// reorder or copied on write) or -1 (zeroed; llama.cpp names the zero
  /// row rs_z instead, S-64).
  struct slot_info {
    uint32_t head = 0;
    uint32_t n = 0;
    std::vector<int32_t> src0;  // n entries
  };

  /// Selects the global layer indices that this memory holds (default: all
  /// recurrent layers). Every selected layer must be recurrent.
  using layer_filter = std::function<bool(int32_t il)>;

  /// params.validate(spec) first; error(invalid_arg) if a selected layer is
  /// not recurrent; allocation failure throws error(oom).
  memory_recurrent(const model_memory_spec& spec, const memory_params& params,
                   const layer_filter& filter = {});
  ~memory_recurrent() override;
  memory_recurrent(const memory_recurrent&) = delete;
  memory_recurrent& operator=(const memory_recurrent&) = delete;

  // --- memory_i
  [[nodiscard]] const memory_info& info() const override { return info_; }
  /// split_seq (embd_all) or split_equal(n_ubatch, true) (B10); failed_prepare
  /// if the split cannot take the whole batch (e.g. a token of several
  /// sequences without embd_all) or a ubatch does not fit.
  memory_context_ptr init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) override;
  /// Reservation context: n_seq_max sequences of max(1, n_ubatch / n_seq_max)
  /// tokens in the cells 0..n_seq_max-1; views of the whole tensors; apply()
  /// returns false.
  memory_context_ptr init_full() override;
  /// Always a no_update context (nothing to rotate, B9).
  memory_context_ptr init_update(const shift_fn* fn, bool optimize) override;
  /// true (B9).
  [[nodiscard]] bool get_can_shift() const override { return true; }

  void clear(bool data) override;
  [[nodiscard]] bool can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const override;
  /// llama.cpp's rule (B5) after normalising p0 < 0 -> 0, p1 < 0 -> inf, for a
  /// tail at position P:
  ///   seq >= n_seq_max                 false
  ///   no tail                          true, no change
  ///   0 < p0 <= P < p1                 false (a suffix cut through the state;
  ///                                    without recurrent layers: P = p0 - 1)
  ///   p0 <= P < p1 (p0 == 0)           true, the state is dropped
  ///   otherwise (P outside [p0, p1))   true, no change
  ///   seq < 0 (S-07, decision D3)      p0 == p1: true, no change;
  ///                                    [0, inf): every state dropped, true;
  ///                                    any other range: false
  bool seq_rm(seq_id_t seq, pos_t p0, pos_t p1) override;
  /// dst shares the cell of src (the range is ignored, B6); dst's own state
  /// is dropped first. Ids outside [0, n_seq_max): error(invalid_arg).
  void seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) override;
  /// Drops every state that seq does not own and unshares its cell (B7).
  void seq_keep(seq_id_t seq) override;
  /// Moves the tail position if it lies in [p0, p1) (B8). A shared tail is
  /// error(unsupported); a result above max_pos error(invalid_arg); a negative
  /// result drops the state (like kv_cells::pos_add, S-64).
  void seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) override;
  void seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) override;
  /// Tail position, -1 without a state (min == max).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t seq) const override;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t seq) const override;

  /// state_partial_only writes the full state (B11).
  void state_write(io_write_i& io, seq_id_t seq = -1, uint32_t flags = state_all) const override;
  void state_read(io_read_i& io, seq_id_t seq = -1, uint32_t flags = state_all) override;

  [[nodiscard]] uint64_t state_digest() const override;
  [[nodiscard]] memory_breakdown get_breakdown() const override;
  void check_invariants() const override;
  void dump(std::ostream& os) const override;

  // --- detail::composable_i
  memory_context_ptr init_ubatches(std::span<const ubatch> ubatches) override;
  [[nodiscard]] errc check_seq_op(const detail::seq_op& op) const override;
  void validate_seq_op(const detail::seq_op& op) const override;
  /// memory_recurrent_context::prepare_apply of a batch context of this memory.
  bool prepare_apply(memory_context_i& ctx) override;
  [[nodiscard]] uint64_t generation() const noexcept override { return gen_; }
  /// Nothing is ever pending.
  [[nodiscard]] bool pending_shift_is_noop() const noexcept override { return true; }
  std::unique_ptr<detail::state_stage> stage_state_read(io_read_i& io, seq_id_t seq,
                                                        uint32_t flags) override;
  [[nodiscard]] bool commit_state_read(detail::state_stage& stage) noexcept override;

  // --- llama-like internals (public for contexts, composites, white-box tests)
  /// Simulates find_slot for every ubatch, then restores cells, head and
  /// used exactly (V1). false = some ubatch does not fit.
  bool prepare(std::span<const ubatch> ubatches);
  /// llama_memory_recurrent::find_slot on the metadata (B4); the row moves of
  /// the slot are made by apply_ubatch. false (metadata possibly changed;
  /// prepare and apply_ubatch restore it) if there is no empty cell for a
  /// copy-on-write. A mutating call: advances the generation, so that the
  /// contexts and plans made before are refused (L1, S-89).
  bool find_slot(const ubatch& ub, slot_info* slot = nullptr);
  /// find_slot plus the data moves of the slot (reorder, copy-on-write,
  /// zeroing). Throws (and changes nothing) if the ubatch does not fit or
  /// memory for the moves cannot be allocated.
  slot_info apply_ubatch(const ubatch& ub);
  /// Everything apply_ubatch computes and allocates before its first change:
  /// the metadata after find_slot, the slot and the scratch rows of the
  /// moves (plan_ubatch).
  struct ubatch_plan {
    std::vector<cell> cells;  // cells_ after find_slot
    uint32_t head = 0;
    uint32_t used = 0;
    slot_info slot;
    std::vector<std::pair<uint32_t, uint32_t>> moves;  // (dst, src)
    std::vector<uint32_t> zero;
    std::vector<std::byte> tmp;
    uint64_t gen = 0;    // generation of the memory the plan was made for
    bool ready = false;  // made and not committed yet
  };
  /// Computes the plan of apply_ubatch(ub) on the current state without
  /// changing the memory. Throws error(no_slot) if the ubatch does not fit
  /// and std::bad_alloc on an allocation failure.
  void plan_ubatch(const ubatch& ub, ubatch_plan& plan);
  /// apply_ubatch with a plan of plan_ubatch(ub) made on the current state
  /// (otherwise the plan is made first): does not allocate; the plan is used
  /// up.
  slot_info apply_ubatch(const ubatch& ub, ubatch_plan& plan);

  [[nodiscard]] uint32_t get_size() const noexcept { return size_; }
  [[nodiscard]] uint32_t get_head() const noexcept { return head_; }
  [[nodiscard]] uint32_t get_used() const noexcept { return used_; }
  [[nodiscard]] uint32_t n_seq_max() const noexcept { return params_.n_seq_max; }
  /// Cell i (also the sequence meta entry of sequence i); error(invalid_arg)
  /// if i >= size.
  [[nodiscard]] const cell& cell_at(uint32_t i) const;
  /// Cell of sequence seq, -1 without a state; error(invalid_arg) for an id
  /// outside [0, n_seq_max).
  [[nodiscard]] int32_t tail(seq_id_t seq) const;
  [[nodiscard]] bool has_layer(int32_t il) const noexcept;
  /// Global layer indices held by this memory, ascending.
  [[nodiscard]] std::vector<int32_t> layer_ids() const;
  /// Whole r / s tensor of a layer ([n_embd, size], f32, writable); data ==
  /// nullptr for an unknown layer.
  [[nodiscard]] tensor_view r_tensor(int32_t il) const noexcept;
  [[nodiscard]] tensor_view s_tensor(int32_t il) const noexcept;
  [[nodiscard]] const memory_params& params() const noexcept { return params_; }
  [[nodiscard]] const model_memory_spec& spec() const noexcept { return spec_; }

 private:
  friend struct test::memory_recurrent_access;
  struct recr_stage;  // stage_state_read / commit_state_read

  struct layer {
    int32_t il = -1;
    tensor r;
    tensor s;
  };
  enum class rm_kind : uint8_t {
    refuse,
    noop,
    drop_tail,
    truncate,
    drop_all
  };

  void check_seq(seq_id_t seq, const char* what) const;
  void validate_op(const detail::seq_op& op) const;  // throws like the operation
  void validate_ubatch(const ubatch& ub) const;
  void validate_positions(std::span<const ubatch> ubatches) const;
  [[nodiscard]] rm_kind rm_decision(seq_id_t seq, pos_t p0, pos_t p1) const noexcept;
  void drop_seq(seq_id_t seq) noexcept;  // erases seq from its tail cell
  void free_cell(uint32_t i) noexcept;   // an emptied cell
  void move_head_back(uint32_t new_head) noexcept;
  // find_slot without advancing the generation: for the callers that
  // restore the metadata afterwards (prepare, plan_ubatch, state staging)
  bool find_slot_impl(const ubatch& ub, slot_info* slot);
  memory_context_ptr make_batch_context(std::span<const ubatch> ubatches,
                                        batch_allocr::epoch_token epoch);

  model_memory_spec spec_;
  memory_params params_;
  uint32_t size_ = 0;
  uint32_t head_ = 0;
  uint32_t used_ = 0;
  memory_info info_;

  std::unique_ptr<buffer> buf_;
  std::vector<layer> layers_;
  std::unordered_map<int32_t, size_t> map_layer_ids_;
  std::vector<cell> cells_;
  uint64_t gen_ = 0;
};

/// Context of memory_recurrent::init_batch / init_ubatches / init_full /
/// init_update (llama_memory_recurrent_context).
class BABE_KV_EXPORT memory_recurrent_context final : public memory_context_i,
                                                      public recr_context_i {
 public:
  /// A context without ubatches and with the given status (failed_prepare,
  /// no_update).
  explicit memory_recurrent_context(memory_status status);
  /// Batch context: apply() places ubatches[i] (prepared before).
  memory_recurrent_context(memory_recurrent* mem, std::vector<ubatch> ubatches);
  /// Reservation context of init_full.
  static std::unique_ptr<memory_recurrent_context> make_full(memory_recurrent* mem);
  ~memory_recurrent_context() override;

  // --- memory_context_i
  [[nodiscard]] memory_status get_status() const override { return status_; }
  /// Places the current ubatch (memory_recurrent::apply_ubatch). false for a
  /// status-only or reservation context, a second apply of the same ubatch,
  /// a stale context (the memory changed since it was created or last
  /// applied, L1) or an expired allocator (L2).
  [[nodiscard]] bool apply() noexcept override;
  bool next() override;
  [[nodiscard]] const ubatch& get_ubatch() const override;
  [[nodiscard]] recr_context_i* recr() override;

  // --- recr_context_i (valid after apply() until the next mutation)
  [[nodiscard]] bool has_layer(int32_t il) const noexcept override;
  /// n_seqs_unq of the current ubatch.
  [[nodiscard]] uint32_t n_seqs() const noexcept override;
  /// Cell of the i-th unique sequence of the ubatch (seq_id_unq[i]); the
  /// unique sequences of one token of several sequences share their cell.
  /// -1 before apply() or for i >= n_seqs().
  [[nodiscard]] int32_t cell(uint32_t i_seq) const noexcept override;
  [[nodiscard]] tensor_view get_r(int32_t il) const noexcept override;
  [[nodiscard]] tensor_view get_s(int32_t il) const noexcept override;
  /// Row the state of cell(i) was taken from by apply(): cell(i) itself
  /// (kept in place), another cell (moved by the reorder or copied on
  /// write) or -1 (zeroed, a new state).
  [[nodiscard]] int32_t s_copy(uint32_t i_seq) const noexcept override;

  /// true once apply() succeeded for the current ubatch (always for init_full).
  [[nodiscard]] bool applied() const noexcept { return applied_; }
  /// The slot of the last apply() (empty before).
  [[nodiscard]] const memory_recurrent::slot_info& slot() const noexcept { return slot_; }
  /// L2: ties the ubatches to the allocator that produced them (init_batch).
  void set_epoch(batch_allocr::epoch_token epoch) noexcept { epoch_ = std::move(epoch); }
  /// Plans the current ubatch (memory_recurrent::plan_ubatch, with the
  /// scratch rows of its moves) and sizes the context's own views, so that
  /// apply() cannot fail on an allocation afterwards; changes nothing in the
  /// memory. false (nothing planned) if apply() would return false (not a
  /// batch context, stale, applied); throws on an allocation failure and
  /// then leaves nothing prepared (the next attempt plans again, S-89).
  [[nodiscard]] bool prepare_apply();
  /// The memory of the context (nullptr for a context without one).
  [[nodiscard]] const memory_recurrent* owner() const noexcept { return mem_; }

 private:
  [[nodiscard]] bool data_ready() const noexcept;
  [[nodiscard]] bool can_apply_batch() const noexcept;

  memory_status status_ = memory_status::success;
  memory_recurrent* mem_ = nullptr;
  std::vector<ubatch> ubatches_;
  size_t i_cur_ = 0;
  bool applied_ = false;
  bool is_full_ = false;
  uint64_t gen_ = 0;
  memory_recurrent::slot_info slot_;
  std::vector<int32_t> cells_;          // per unique sequence of the current ubatch
  std::vector<int32_t> copies_;         // per unique sequence: source row, -1 = zeroed
  memory_recurrent::ubatch_plan plan_;  // prepare_apply / apply
  size_t plan_i_ = 0;                   // ubatch of plan_
  std::vector<int32_t> next_cells_;     // cells_ / copies_ once plan_ is applied
  std::vector<int32_t> next_copies_;
  std::shared_ptr<batch_allocr> reserve_;  // init_full: owns the reservation ubatch
  batch_allocr::epoch_token epoch_;
  ubatch empty_ubatch_;
};

}  // namespace babe::kv
