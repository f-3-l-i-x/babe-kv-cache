// Composite memory (docs/plan.md section 7): the base of kv_cache_iswa (M8)
// and memory_hybrid (M10). A composite owns built-in children that each hold
// a subset of the layers and share one sequence space:
//
//   init_batch     the split policy proposes ubatches (attempt 0, 1, ...);
//                  every child must place the same ubatches
//                  (composable_i::init_ubatches), otherwise the next attempt
//                  runs; if none is left: failed_prepare, every child
//                  unchanged (V1);
//   context        next() / apply() run the child contexts in lockstep
//                  (in the batch order, default: child order); apply()
//                  lets every child reserve first (prepare_apply), so a
//                  ubatch is applied by every child or by none (S-79);
//                  attn() forwards by the global layer index il to the child
//                  that holds the layer; a context is refused once any child
//                  changed after it was created (L1) or its allocator was
//                  re-initialised (L2);
//   seq_rm         can_seq_rm on every child first, then seq_rm on all;
//   seq_cp/keep/   validate_seq_op on every child first: an error leaves
//   add/div        every child unchanged (P-ATOM);
//   positions      seq_pos_min = max over the children, seq_pos_max = min
//                  (overridable, kv_cache_iswa follows llama.cpp);
//   init_update    the pending K-shift of every child that has one, only
//                  if get_can_shift() or no occupied cell moves (otherwise
//                  failed_compute, V5);
//   state          tagged sections, one per child (docs/state-format.md,
//                  "Composite payload"); state_read stages every child and
//                  commits only after all of them were read and checked;
//                  state_partial_only reads the partial children and
//                  truncates the others behind the restored position in the
//                  same call (atomic checkpoint restore).
//
// Deviations from llama.cpp: docs/semantics.md S-52 ff.
#pragma once

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/export.h>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace babe::kv {

class composite_context;

class BABE_KV_EXPORT composite_memory : public memory_i, public detail::composable_i {
 public:
  ~composite_memory() override;
  composite_memory(const composite_memory&) = delete;
  composite_memory& operator=(const composite_memory&) = delete;

  // --- memory_i
  [[nodiscard]] const memory_info& info() const override { return info_; }
  /// n_ubatch == 0 or > params.n_ubatch: error(invalid_arg). Then the split
  /// attempts of the policy; failed_prepare if none fits into every child.
  memory_context_ptr init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) override;
  /// Reservation context over the children's init_full contexts.
  memory_context_ptr init_full() override;
  /// no_update if no child has a pending shift; failed_compute if one has,
  /// it moves an occupied cell and !get_can_shift(), or a child cannot
  /// shift; otherwise apply() shifts every child that has a pending shift
  /// (a shift that moves no cell is performed also without get_can_shift(),
  /// semantics.md S-63).
  memory_context_ptr init_update(const shift_fn* fn, bool optimize) override;
  /// Default: every child can shift.
  [[nodiscard]] bool get_can_shift() const override;

  void clear(bool data) override;
  [[nodiscard]] bool can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const override;
  bool seq_rm(seq_id_t seq, pos_t p0, pos_t p1) override;
  void seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) override;
  void seq_keep(seq_id_t seq) override;
  void seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) override;
  void seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) override;
  /// Default: max over the children (-1 if any child has no position).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t seq) const override;
  /// Default: min over the children.
  [[nodiscard]] pos_t seq_pos_max(seq_id_t seq) const override;

  [[nodiscard]] size_t state_size(seq_id_t seq = -1, uint32_t flags = state_all) const override;
  void state_write(io_write_i& io, seq_id_t seq = -1, uint32_t flags = state_all) const override;
  void state_read(io_read_i& io, seq_id_t seq = -1, uint32_t flags = state_all) override;

  /// Hash over the children's digests, in child order.
  [[nodiscard]] uint64_t state_digest() const override;
  /// Sums of the children; per_layer in global layer order; cells_used and
  /// cells_total over every child (a token held by two children counts
  /// twice); head_per_stream of the children, in child order.
  [[nodiscard]] memory_breakdown get_breakdown() const override;
  /// The children's invariants (error(internal) naming the child).
  void check_invariants() const override;
  void dump(std::ostream& os) const override;

  // --- detail::composable_i
  /// init_ubatches on every child; failed_prepare unless all succeed.
  memory_context_ptr init_ubatches(std::span<const ubatch> ubatches) override;
  [[nodiscard]] errc check_seq_op(const detail::seq_op& op) const override;
  void validate_seq_op(const detail::seq_op& op) const override;
  /// composite_context::prepare_apply of a batch context of this composite.
  bool prepare_apply(memory_context_i& ctx) override;
  /// Sum of the children's generations.
  [[nodiscard]] uint64_t generation() const noexcept override;
  std::unique_ptr<detail::state_stage> stage_state_read(io_read_i& io, seq_id_t seq,
                                                        uint32_t flags) override;
  [[nodiscard]] bool commit_state_read(detail::state_stage& stage) noexcept override;
  /// Every child's pending shift is a no-op.
  [[nodiscard]] bool pending_shift_is_noop() const noexcept override;

  // --- children
  [[nodiscard]] size_t n_children() const noexcept { return children_.size(); }
  /// Child i (in child order); error(invalid_arg) if out of range.
  [[nodiscard]] memory_i& child_memory(size_t i) const;
  [[nodiscard]] std::string_view child_name(size_t i) const;
  /// Index of the child that holds layer il, -1 if none does.
  [[nodiscard]] int32_t layer_child(int32_t il) const noexcept;
  /// Order in which the children prepare and apply a batch (child indices).
  [[nodiscard]] const std::vector<size_t>& batch_order() const noexcept { return order_; }
  [[nodiscard]] const model_memory_spec& spec() const noexcept { return spec_; }
  [[nodiscard]] const memory_params& params() const noexcept { return params_; }

 protected:
  struct child {
    std::unique_ptr<memory_i> mem;
    detail::composable_i* comp = nullptr;    // the same object as mem
    std::function<bool(int32_t il)> layers;  // the global layers the child holds
    std::string name;                        // e.g. "base", "swa"
    uint32_t tag = 0;                        // tag of its state section
    bool partial = false;                    // its state is the state_partial_only part
  };
  /// Ubatches of split attempt `attempt` (0, 1, ...; balloc was split_reset
  /// before the call): an empty vector if the attempt does not apply,
  /// std::nullopt once there is no attempt with this number.
  using split_policy = std::function<std::optional<std::vector<ubatch>>(
      batch_allocr& balloc, uint32_t n_ubatch, bool embd_all, uint32_t attempt)>;

  /// Takes the children (each with comp set, non-empty name, distinct tags,
  /// disjoint layers; at least one) and the policy. error(invalid_arg) on a
  /// violated rule.
  composite_memory(const model_memory_spec& spec, const memory_params& params,
                   std::vector<child> children, split_policy split, memory_info info);

  [[nodiscard]] const child& child_at(size_t i) const { return children_.at(i); }

  /// Order in which the children prepare (init_ubatches) and apply a batch
  /// (a permutation of the child indices; default: child order). The state
  /// sections and the sequence operations keep the child order.
  /// error(invalid_arg) if `order` is not a permutation.
  void set_batch_order(std::vector<size_t> order);

  /// For a stage of this composite (stage_state_read): the last position of
  /// `seq` that child i holds once the stage is committed, if child i has a
  /// section in the stage; std::nullopt for a child without a section (it
  /// is truncated or untouched) or a stage of another memory.
  [[nodiscard]] std::optional<pos_t> staged_seq_pos_max(const detail::state_stage& stage, size_t i,
                                                        seq_id_t seq) const;

  /// Name used in error messages ("kv_cache_iswa").
  [[nodiscard]] std::string_view kind_name() const noexcept { return info_.name; }

 private:
  struct composite_stage;
  friend class composite_context;

  [[noreturn]] void fail(errc code, const std::string& what) const;
  void check_flags(uint32_t flags, const char* what) const;
  /// Children whose sections a state of `flags` holds.
  [[nodiscard]] std::vector<size_t> sections(uint32_t flags) const;
  void run_seq_op(const detail::seq_op& op);
  memory_context_ptr make_batch_context(std::span<const ubatch> ubatches,
                                        batch_allocr::epoch_token epoch);

  model_memory_spec spec_;
  memory_params params_;
  std::vector<child> children_;
  split_policy split_;
  memory_info info_;
  std::vector<int32_t> layer_owner_;  // per global layer: child index or -1
  std::vector<size_t> order_;         // batch order (prepare / apply)
};

/// Context of a composite: the child contexts in lockstep (batch), the
/// children's reservation contexts (init_full) or their update contexts.
class BABE_KV_EXPORT composite_context final : public memory_context_i, public attn_context_i {
 public:
  enum class kind_t : uint32_t {
    batch,
    full,
    update
  };

  /// A context without children and with the given status.
  explicit composite_context(memory_status status);
  /// Batch context: child contexts of init_ubatches(ubatches), all success.
  composite_context(composite_memory* mem, std::vector<memory_context_ptr> children,
                    std::vector<ubatch> ubatches, kind_t kind, memory_status status);
  ~composite_context() override;

  // --- memory_context_i
  [[nodiscard]] memory_status get_status() const override { return status_; }
  /// batch: prepares every child (prepare_apply), then applies the current
  /// ubatch in every child, so that a failed allocation changes no child
  /// (unless a child cannot prepare, S-79); update: performs the
  /// pending shift of every child whose update context is success and that
  /// has not completed it in an earlier apply() of this context (a retry
  /// after a failed rotation resumes the failed children only, S-47; false
  /// once nothing is left); full: false. false without a change if the
  /// context is stale (any child changed since it was created or last
  /// applied; the allocator of init_batch was re-initialised).
  [[nodiscard]] bool apply() noexcept override;
  bool next() override;
  [[nodiscard]] const ubatch& get_ubatch() const override;
  [[nodiscard]] attn_context_i* attn() override;
  /// The recurrent view of the first child that has one (M10).
  [[nodiscard]] recr_context_i* recr() override;

  // --- attn_context_i (forwarded by layer; stream_tokens / slot_indices /
  //     n_stream of the first child with an attention view)
  [[nodiscard]] bool has_layer(int32_t il) const noexcept override;
  [[nodiscard]] uint32_t n_stream() const noexcept override;
  [[nodiscard]] std::span<const uint32_t> stream_tokens(uint32_t s) const noexcept override;
  [[nodiscard]] std::span<const uint32_t> slot_indices(uint32_t s) const noexcept override;
  [[nodiscard]] uint32_t get_n_kv(int32_t il) const noexcept override;
  [[nodiscard]] bool cpy_k(int32_t il, const tensor_view& k_cur) noexcept override;
  [[nodiscard]] bool cpy_v(int32_t il, const tensor_view& v_cur) noexcept override;
  [[nodiscard]] tensor_view get_k(int32_t il, uint32_t s) const noexcept override;
  [[nodiscard]] tensor_view get_v(int32_t il, uint32_t s) const noexcept override;
  [[nodiscard]] bool set_input_kq_mask(int32_t il, uint32_t s, float* dst, size_t row_stride,
                                       mask_flags flags) const noexcept override;

  [[nodiscard]] kind_t kind() const noexcept { return kind_; }
  [[nodiscard]] size_t n_children() const noexcept { return children_.size(); }
  /// Context of child i (nullptr if out of range), for inspection only: a
  /// child context must not apply alone (S-52). It shares the composite's
  /// epoch, so its views are refused once the allocator was re-initialised.
  [[nodiscard]] const memory_context_i* child_context(size_t i) const noexcept;
  /// L2: ties the ubatches to the allocator of init_batch, also in the child
  /// contexts of built-in children (kv_cache, composites).
  void set_epoch(batch_allocr::epoch_token epoch) noexcept;
  /// true if no child changed since the context was created or last applied
  /// and the allocator still holds the ubatches.
  [[nodiscard]] bool valid() const noexcept;
  /// Batch context: lets every child reserve what its apply() of the current
  /// ubatch allocates (composable_i::prepare_apply, in the batch order);
  /// changes no child. false if apply() would return false; throws on an
  /// allocation failure.
  [[nodiscard]] bool prepare_apply();
  /// The composite of the context (nullptr for a status-only context).
  [[nodiscard]] const composite_memory* owner() const noexcept { return mem_; }

 private:
  [[nodiscard]] attn_context_i* attn_of(int32_t il) const noexcept;
  [[nodiscard]] attn_context_i* first_attn() const noexcept;
  void record_generations() noexcept;

  memory_status status_ = memory_status::success;
  composite_memory* mem_ = nullptr;
  std::vector<memory_context_ptr> children_;
  std::vector<ubatch> ubatches_;
  kind_t kind_ = kind_t::batch;
  size_t i_cur_ = 0;
  bool applied_ = false;
  bool broken_ = false;  // a child failed to apply after another one applied (S-79)
  std::vector<uint64_t> gens_;
  std::vector<bool> done_;  // update: child contexts that completed their shift
  batch_allocr::epoch_token epoch_;
  ubatch empty_ubatch_;
};

}  // namespace babe::kv
