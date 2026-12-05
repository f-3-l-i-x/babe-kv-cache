// Standard KV cache (docs/plan.md 6.2; llama_kv_cache / llama_kv_cache_context
// in src/llama-kv-cache.{h,cpp}, verified in docs/llama-verification.md part 1,
// section 3). Deviations: docs/semantics.md.
//
// Layout per layer (allocated once in the constructor, zeroed):
//   K: [n_embd_k_gqa, kv_size, n_stream]
//   V: [n_embd_v_gqa, kv_size, n_stream], with v_trans [kv_size, n_embd_v_gqa_max, n_stream]
//      (every transposed V has the row count of the widest layer, like
//      llama.cpp; docs/semantics.md S-35)
// kv_size counts cells per stream. n_stream = unified ? 1 : n_seq_max and
// sequence s lives in stream seq_to_stream(s) = unified ? 0 : s.
//
// Tensor data (M5): the attention context writes the K/V rows of a ubatch
// into its slot cells (cpy_k / cpy_v, converted to the cache dtype like
// ggml_set_rows) and exposes the cells [0, n_kv) of a stream as views in
// ggml's stride convention (get_k / get_v). Copies between streams
// (seq_cp) happen immediately.
//
// State (M7, payload "babe.kv.1", docs/state-format.md): per stream the
// cells (position, sequence ids) and per layer the K rows and V rows (or
// transposed V elements) of those cells, like llama_kv_cache::state_write.
// state_read reads and checks the complete payload before it changes
// anything, so a failed read leaves the cache unchanged (S-44).
#pragma once

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/export.h>
#include <babe_kv/kv_cells.hpp>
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace babe::kv {

namespace test {
struct kv_cache_access;  // white-box tests: corrupts internals to test check_invariants
}  // namespace test

class BABE_KV_EXPORT kv_cache final : public memory_i, public detail::composable_i {
 public:
  /// Where the tokens of one ubatch go (llama_kv_cache::slot_info). One group
  /// per stream involved: a single group if n_stream == 1, otherwise one per
  /// sequence of the ubatch; group g holds the ubatch tokens
  /// [g * size(), (g + 1) * size()).
  struct slot_info {
    uint32_t s0 = 0;                          // smallest stream used
    uint32_t s1 = 0;                          // largest stream used
    std::vector<uint32_t> strm;               // stream per group
    std::vector<std::vector<uint32_t>> idxs;  // cell indices per group, in token order

    [[nodiscard]] bool empty() const noexcept { return idxs.empty(); }
    /// Tokens per group (all groups have the same size).
    [[nodiscard]] size_t size() const noexcept { return idxs.empty() ? 0 : idxs[0].size(); }
    [[nodiscard]] uint32_t n_groups() const noexcept { return static_cast<uint32_t>(idxs.size()); }
    /// Every group occupies consecutive cells.
    [[nodiscard]] bool is_contiguous() const noexcept;
  };
  /// Selects the global layer indices that this cache holds (default: all
  /// attention layers).
  using layer_filter = std::function<bool(int32_t il)>;

  /// Builds a cache for the attention layers of `spec` accepted by `filter`.
  /// kv_size_override != 0 replaces params.kv_size (SWA child of an iSWA).
  /// The SWA window applies to every layer of the cache: swa != none needs
  /// n_swa >= 1 and only attn_swa layers. If swa == none, n_swa == 0 and the
  /// selected layers are all attn_swa (a pure SWA model, plan 4.3), the
  /// window of the spec is taken. Mixed attn_full / attn_swa layers in one
  /// cache are error(invalid_arg) (use kv_cache_iswa). params.validate(spec)
  /// runs first; allocation failure throws error(oom).
  kv_cache(const model_memory_spec& spec, const memory_params& params,
           const layer_filter& filter = {}, uint32_t kv_size_override = 0, uint32_t n_swa = 0,
           swa_type swa = swa_type::none);
  ~kv_cache() override;
  kv_cache(const kv_cache&) = delete;
  kv_cache& operator=(const kv_cache&) = delete;

  // --- memory_i
  [[nodiscard]] const memory_info& info() const override { return info_; }
  memory_context_ptr init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) override;
  memory_context_ptr init_full() override;
  memory_context_ptr init_update(const shift_fn* fn, bool optimize) override;
  [[nodiscard]] bool get_can_shift() const override;

  void clear(bool data) override;
  [[nodiscard]] bool can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const override;
  bool seq_rm(seq_id_t seq, pos_t p0, pos_t p1) override;
  void seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) override;
  void seq_keep(seq_id_t seq) override;
  void seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) override;
  void seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) override;
  [[nodiscard]] pos_t seq_pos_min(seq_id_t seq) const override;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t seq) const override;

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
  void prepare_seq_op(const detail::seq_op& op) override;
  /// kv_cache_context::prepare_apply of a batch context of this cache.
  bool prepare_apply(memory_context_i& ctx) override;
  /// Reads and checks the whole payload and simulates the placement of its
  /// cells (state_read without the commit point and without a change).
  std::unique_ptr<detail::state_stage> stage_state_read(io_read_i& io, seq_id_t seq,
                                                        uint32_t flags) override;
  /// Applies a stage of this cache (state_read after its commit point).
  [[nodiscard]] bool commit_state_read(detail::state_stage& stage) noexcept override;
  /// Every occupied cell has shift 0.
  [[nodiscard]] bool pending_shift_is_noop() const noexcept override;

  // --- llama-like internals (public for contexts, composites, white-box tests)
  /// Simulates placing every ubatch (find_slot + apply_ubatch), then restores
  /// cells, heads and SWA bookkeeping exactly (V1, also after SWA reuse).
  /// Empty result = no room for some ubatch.
  std::vector<slot_info> prepare(std::span<const ubatch> ubatches);
  /// Cells for the ubatch starting at the stream head (ring search;
  /// non-contiguous unless cont or params.require_contiguous); empty if
  /// there are not enough usable cells.
  [[nodiscard]] slot_info find_slot(const ubatch& ub, bool cont) const;
  /// Everything apply_ubatch allocates, made in advance (reserve_ubatch).
  struct ubatch_reserve {
    kv_cells::node_pool pool;   // index nodes of the new cells
    std::vector<pos_t> max_rm;  // per sequence: highest evicted position
    [[nodiscard]] bool covers(const ubatch& ub, uint32_t n_seq_max) const noexcept;
  };
  /// Allocates what apply_ubatch(sinfo, ub, res) needs and checks that the
  /// slot matches the ubatch (error(invalid_arg) otherwise); changes nothing
  /// in the cache.
  void reserve_ubatch(const slot_info& sinfo, const ubatch& ub, ubatch_reserve& res) const;
  /// Occupies the slot: evicts reused SWA cells, sets positions and
  /// sequences, purges older positions of evicted sequences (I7) and moves
  /// the heads behind the slot. Allocates its reservation first, so it
  /// throws only before its first change (S-87).
  void apply_ubatch(const slot_info& sinfo, const ubatch& ub);
  /// apply_ubatch with a reservation of reserve_ubatch for this slot and
  /// ubatch: does not allocate (the reservation is used up).
  void apply_ubatch(const slot_info& sinfo, const ubatch& ub, ubatch_reserve& res);
  /// Performs a pending K-shift (calls fn per layer and shifted stream if the
  /// spec has RoPE), then resets the shifts. false if nothing was pending or
  /// the shift is not possible / fn is missing or throws. A call of fn that
  /// throws is undone (the K rows of that layer and stream are restored);
  /// the layers already rotated stay rotated and are skipped by the next
  /// update, which completes the shift (semantics.md S-47).
  bool update(const shift_fn* fn);
  [[nodiscard]] bool has_pending_shift() const noexcept;
  /// true after an update that failed once some layers were rotated: until
  /// an update completes (or clear), seq_add, seq_div, seq_cp between
  /// streams and state_read throw error(pending_update), because they would
  /// mix rotated and unrotated layers.
  [[nodiscard]] bool shift_partial() const noexcept;
  /// min(size, max(n_kv_pad, round_up(used_max_p1, n_kv_pad))), maximised
  /// over the streams of the slot; streams >= n_stream() are ignored (0 if
  /// the slot names no stream of this cache).
  [[nodiscard]] uint32_t get_n_kv(const slot_info& sinfo) const noexcept;
  /// Cells per stream.
  [[nodiscard]] uint32_t get_size() const noexcept { return kv_size_; }
  [[nodiscard]] uint32_t head(uint32_t stream) const;
  [[nodiscard]] uint32_t seq_to_stream(seq_id_t seq) const;
  [[nodiscard]] uint32_t n_stream() const noexcept { return n_stream_; }
  [[nodiscard]] uint32_t n_seq_max() const noexcept { return params_.n_seq_max; }
  [[nodiscard]] uint32_t n_swa() const noexcept { return n_swa_; }
  [[nodiscard]] swa_type swa() const noexcept { return swa_; }
  /// With `on`, the SWA reuse of find_slot never takes a cell that holds the
  /// last position of one of its sequences, so a sequence keeps its last
  /// position even where the window masks it for the next token (a window
  /// of 1, a chunk boundary). memory_hybrid sets it for its attention child
  /// (H1, docs/semantics.md S-82); off by default, as in llama.cpp.
  void set_keep_last_position(bool on) noexcept { keep_last_ = on; }
  [[nodiscard]] bool keeps_last_position() const noexcept { return keep_last_; }
  [[nodiscard]] const kv_cells& cells(uint32_t stream) const;
  [[nodiscard]] bool has_layer(int32_t il) const noexcept;
  /// Global layer indices held by this cache, ascending.
  [[nodiscard]] std::vector<int32_t> layer_ids() const;
  [[nodiscard]] const memory_params& params() const noexcept { return params_; }
  [[nodiscard]] const model_memory_spec& spec() const noexcept { return spec_; }
  /// Whole K / V tensor of a layer (all streams); data == nullptr for an
  /// unknown layer.
  [[nodiscard]] tensor_view k_tensor(int32_t il) const noexcept;
  [[nodiscard]] tensor_view v_tensor(int32_t il) const noexcept;
  /// View of the cells [0, n_kv) of stream s of layer il in the layout of
  /// attn_context_i::get_k / get_v: ne = {head_dim, n_head_kv, n_kv, 1}.
  /// K and row-major V: nb = {block bytes, row_bytes(head_dim),
  /// row_bytes(n_embd_gqa), stream stride}. Transposed V (v_trans, f32/f16
  /// only): element (j, h, c) lies at (h * head_dim + j) * kv_size + c, i.e.
  /// nb = {kv_size * es, head_dim * kv_size * es, es, stream stride} (the
  /// same bytes as llama.cpp's view {n_kv, n_head_kv, head_dim_v}).
  /// data == nullptr for an unknown layer, s >= n_stream() or n_kv > kv_size.
  [[nodiscard]] tensor_view k_view(int32_t il, uint32_t s, uint32_t n_kv) const noexcept;
  [[nodiscard]] tensor_view v_view(int32_t il, uint32_t s, uint32_t n_kv) const noexcept;
  /// Changes on every mutation (seq_*, clear, apply_ubatch, update); a
  /// context created before a mutation is stale and refuses apply().
  [[nodiscard]] uint64_t generation() const noexcept override { return gen_; }

  /// llama_hparams::is_masked_swa (src/llama-hparams.h:569-603, verified part
  /// 1, 3.15), p_cell = cell position, p_token = token position:
  ///   none      never masked
  ///   standard  p_token - p_cell >= n_swa
  ///   chunked   p_cell < (p_token / n_swa) * n_swa
  ///   symmetric |p_token - p_cell| > n_swa / 2 (integer division)
  /// standard and chunked with n_swa == 0 mask every cell (llama.cpp divides
  /// by zero for chunked).
  [[nodiscard]] static bool is_masked_swa(uint32_t n_swa, swa_type type, pos_t p_cell,
                                          pos_t p_token) noexcept;

 private:
  friend struct test::kv_cache_access;
  struct kv_stage;     // stage_state_read / commit_state_read
  struct seq_op_plan;  // the allocations of a sequence operation (S-87)

  struct layer {
    int32_t il = -1;
    tensor k;
    tensor v;
  };

  void check_seq(seq_id_t seq, const char* what) const;
  void validate_op(const detail::seq_op& op) const;  // throws like the operation
  // everything a valid sequence operation allocates, before its first change
  [[nodiscard]] std::unique_ptr<seq_op_plan> make_plan(const detail::seq_op& op) const;
  // the plan of prepare_seq_op if it is for op and the cache did not change
  // since, otherwise a new one
  [[nodiscard]] std::unique_ptr<seq_op_plan> take_plan(const detail::seq_op& op);
  void validate_ubatch(const ubatch& ub) const;
  void validate_positions(std::span<const ubatch> ubatches) const;  // S-29
  void seq_rm_impl(seq_id_t seq, pos_t p0, pos_t p1);
  /// state_read: copies the staged K/V of a stream block into the cells idxs
  /// of stream s (k: per layer rows; v: rows or [n_embd_v_gqa][n] elements).
  void write_state_rows(uint32_t s, std::span<const uint32_t> idxs,
                        const std::vector<std::vector<std::byte>>& k,
                        const std::vector<std::vector<std::byte>>& v) noexcept;
  void move_head_back(uint32_t stream, uint32_t new_head) noexcept;
  void sync_swa_floors() noexcept;
  memory_context_ptr make_batch_context(std::span<const ubatch> ubatches,
                                        batch_allocr::epoch_token epoch);

  model_memory_spec spec_;
  memory_params params_;
  uint32_t kv_size_ = 0;
  uint32_t n_stream_ = 1;
  uint32_t n_swa_ = 0;
  swa_type swa_ = swa_type::none;
  bool keep_last_ = false;  // set_keep_last_position
  memory_info info_;

  std::unique_ptr<buffer> buf_;
  std::vector<layer> layers_;
  std::unordered_map<int32_t, size_t> map_layer_ids_;

  std::vector<kv_cells> v_cells_;
  std::vector<uint32_t> v_heads_;
  std::vector<uint32_t> seq_to_stream_;
  // I7 bookkeeping: highest position of sequence s evicted by SWA reuse since
  // s was last emptied, shifted or copied into (-1 = none).
  std::vector<pos_t> swa_floor_;
  // update(): (stream, layer) pairs whose K rows the pending shift has
  // already rotated (n_stream x n_layer, empty when no update is partial)
  std::vector<uint8_t> shift_done_;
  uint64_t gen_ = 0;
  std::unique_ptr<seq_op_plan> plan_;  // prepare_seq_op
};

/// Context of kv_cache::init_batch / init_ubatches / init_full / init_update
/// (llama_kv_cache_context).
class BABE_KV_EXPORT kv_cache_context final : public memory_context_i, public attn_context_i {
 public:
  /// A context without ubatches and with the given status (failed_prepare,
  /// failed_compute, no_update).
  explicit kv_cache_context(memory_status status);
  /// Batch context: applies sinfos[i] for ubatches[i].
  kv_cache_context(kv_cache* kv, std::vector<kv_cache::slot_info> sinfos,
                   std::vector<ubatch> ubatches);
  /// Update context (pending K-shift); apply() calls kv->update(fn).
  kv_cache_context(kv_cache* kv, std::optional<shift_fn> fn);
  /// Reservation context of init_full: n_kv = kv_size, one reservation
  /// ubatch spread over all streams; apply() returns false.
  static std::unique_ptr<kv_cache_context> make_full(kv_cache* kv);
  ~kv_cache_context() override;

  // --- memory_context_i
  [[nodiscard]] memory_status get_status() const override { return status_; }
  [[nodiscard]] bool apply() noexcept override;
  bool next() override;
  [[nodiscard]] const ubatch& get_ubatch() const override;
  [[nodiscard]] attn_context_i* attn() override;

  // --- attn_context_i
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

  /// Reserves what apply() of the current ubatch allocates (the index nodes
  /// of its cells), so that apply() cannot fail on an allocation afterwards;
  /// changes nothing in the cache. false (nothing reserved) if apply() would
  /// return false (not a batch context, stale, applied); throws on an
  /// allocation failure. An unused reservation also serves the next ubatch
  /// (it is topped up where it does not cover it).
  [[nodiscard]] bool prepare_apply();
  /// The cache of the context (nullptr for a context without one).
  [[nodiscard]] const kv_cache* owner() const noexcept { return kv_; }
  /// Slot of the current ubatch (empty for failed / update contexts).
  [[nodiscard]] const kv_cache::slot_info& slot() const noexcept;
  /// true once apply() succeeded for the current ubatch (always for init_full).
  [[nodiscard]] bool applied() const noexcept { return applied_; }
  /// L2: ties the ubatches to the allocator that produced them (init_batch).
  /// Once it is re-initialised or destroyed, apply() and set_input_kq_mask()
  /// return false and get_ubatch() returns an empty ubatch.
  void set_epoch(batch_allocr::epoch_token epoch) noexcept { epoch_ = std::move(epoch); }
  /// true if the ubatches of this context are no longer valid (L2).
  [[nodiscard]] bool batch_expired() const noexcept { return epoch_.expired(); }

 private:
  void build_stream_maps() noexcept;
  /// apply() would apply the current ubatch of a batch context.
  [[nodiscard]] bool can_apply_batch() const noexcept;
  /// The current ubatch was applied and neither the cache nor the allocator
  /// changed since (L1, L2): views and writes are valid.
  [[nodiscard]] bool data_ready() const noexcept;
  [[nodiscard]] bool cpy(int32_t il, const tensor_view& cur, bool is_v) const noexcept;

  memory_status status_ = memory_status::success;
  kv_cache* kv_ = nullptr;
  std::vector<kv_cache::slot_info> sinfos_;
  std::vector<ubatch> ubatches_;
  size_t i_cur_ = 0;
  uint32_t n_kv_ = 0;
  bool applied_ = false;
  kv_cache::ubatch_reserve res_;  // prepare_apply / apply
  bool is_update_ = false;
  bool is_full_ = false;
  std::optional<shift_fn> fn_;
  uint64_t gen_ = 0;
  std::shared_ptr<batch_allocr> reserve_;  // init_full: owns the reservation ubatch
  batch_allocr::epoch_token epoch_;        // L2 (untracked for init_ubatches)
  // per stream of the current ubatch: token indices and group index (-1 = none)
  std::vector<std::vector<uint32_t>> stream_tokens_;
  std::vector<int32_t> stream_group_;
  ubatch empty_ubatch_;
};

}  // namespace babe::kv
