// Memory interface (docs/plan.md section 5): memory_i, memory_context_i and
// the attention / recurrent views of a context.
//
// Counterpart of llama_memory_i / llama_memory_context_i (src/llama-memory.h,
// verified in docs/llama-verification.md part 1, section 1). babe additions:
// attn()/recr() views instead of a graph, can_seq_rm, state_size,
// state_digest, get_breakdown, check_invariants, dump and the internal
// detail::composable_i used by composites (iSWA, hybrid) and the C ABI adapter.
//
// Conventions of the sequence operations (llama.h, verified part 1, 1.3):
//   - range [p0, p1); p0 < 0 means 0, p1 < 0 means "to infinity";
//   - only seq_rm accepts seq == -1 ("every sequence"); every other negative
//     id and every id >= n_seq_max is error(invalid_arg) (llama.cpp asserts);
//     memory_recurrent (and memory_hybrid, which asks it first) follows
//     llama.cpp's recurrent rule instead: seq_rm with any negative id means
//     "every sequence" and an id >= n_seq_max returns false (semantics.md
//     S-07, S-66, S-76);
//   - an operation that throws leaves the state unchanged (contract V2).
#pragma once

#include <babe_kv/batch.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/export.h>
#include <babe_kv/io.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace babe::kv {

class batch_allocr;

/// Same values and meaning as llama_memory_status (src/llama-memory.h:61-66).
enum class memory_status : uint32_t {
  success = 0,
  no_update,
  failed_prepare,  // "failed to find a memory slot"
  failed_compute,
};

/// llama_memory_status_is_fail: true for failed_prepare and failed_compute.
constexpr bool is_fail(memory_status s) noexcept {
  return s == memory_status::failed_prepare || s == memory_status::failed_compute;
}

/// llama_memory_status_combine (src/llama-memory.cpp): a failure of s0 wins,
/// then a failure of s1; otherwise success if either is success, else
/// no_update. Used by composites over their children in child order.
constexpr memory_status combine(memory_status s0, memory_status s1) noexcept {
  if (is_fail(s0)) {
    return s0;
  }
  if (is_fail(s1)) {
    return s1;
  }
  if (s0 == memory_status::success || s1 == memory_status::success) {
    return memory_status::success;
  }
  return memory_status::no_update;
}

BABE_KV_EXPORT std::string_view to_string(memory_status s) noexcept;

/// LLAMA_STATE_SEQ_FLAGS_* (include/llama.h:926-936).
enum state_flags : uint32_t {
  state_all = 0,
  state_partial_only = 1,  // SWA part (iSWA) or recurrent part (hybrid)
};

/// Capability bits reported in memory_info::caps.
enum capability : uint64_t {
  cap_attn_full = 1,
  cap_attn_swa = 2,
  cap_recurrent = 4,
  cap_seq_cp = 8,
  cap_shift = 16,  // K-shift / context shift via init_update
  cap_partial_seq_rm = 32,
  cap_state_io = 64,
  cap_unified = 128,
  cap_multi_stream = 256,
  cap_f16 = 512,
  cap_q8_0 = 1024,
  cap_seq_add = 2048,     // seq_add / seq_div (metadata)
  cap_composable = 4096,  // detail::composable_i (init_ubatches, check_seq_op)
};

/// Mask options of the caller (engine), see attn_context_i::set_input_kq_mask.
struct mask_flags {
  bool causal = true;
  bool alibi = false;
};

/// Description of a memory instance.
struct memory_info {
  std::string name;             // e.g. "kv", "kv_iswa", "recurrent", "hybrid"
  std::string version;          // implementation version
  std::string origin;           // "builtin" or the plugin path
  std::string state_format_id;  // identifies the state payload format
  memory_kind kind = memory_kind::attention;
  uint64_t caps = 0;      // capability bits
  uint32_t n_stream = 1;  // KV streams; 1 if unified or without KV streams
  bool unified = false;
  swa_type swa = swa_type::none;
  uint32_t n_swa = 0;
};

/// Sizes and occupancy (babe extension; llama.cpp only has memory_breakdown()
/// as bytes per buffer type).
struct memory_breakdown {
  size_t k_bytes = 0;             // all K tensors
  size_t v_bytes = 0;             // all V tensors
  size_t r_bytes = 0;             // recurrent conv states
  size_t s_bytes = 0;             // recurrent SSM states
  std::vector<size_t> per_layer;  // bytes per cache layer, in layer order
  uint32_t cells_used = 0;        // over all streams
  uint32_t cells_total = 0;       // over all streams
  std::vector<uint32_t> head_per_stream;
};

/// K-shift callback: rotates the K rows of one stream of one layer by
/// delta[cell] (0 = unchanged). k_rows covers all kv_size cells of the stream
/// (ne = {n_embd_k_gqa, kv_size, 1, 1}) in the cache dtype; f16/q8_0 are
/// dequantized, rotated and requantized (ref::rope_shift_rows).
using shift_fn = std::function<void(int32_t il, uint32_t stream, tensor_view k_rows,
                                    std::span<const pos_t> delta, const rope_spec& rope)>;

/// Attention view of the current ubatch of a context; il is the global layer
/// index of the model_memory_spec.
class BABE_KV_EXPORT attn_context_i {
 public:
  attn_context_i() = default;
  attn_context_i(const attn_context_i&) = delete;
  attn_context_i& operator=(const attn_context_i&) = delete;
  virtual ~attn_context_i();

  [[nodiscard]] virtual bool has_layer(int32_t il) const noexcept = 0;
  [[nodiscard]] virtual uint32_t n_stream() const noexcept = 0;
  /// Indices (into the ubatch) of the tokens that live in stream s, in
  /// ubatch order; empty if the stream takes no part in the ubatch.
  [[nodiscard]] virtual std::span<const uint32_t> stream_tokens(uint32_t s) const noexcept = 0;
  /// Target cells of those tokens, parallel to stream_tokens(s).
  [[nodiscard]] virtual std::span<const uint32_t> slot_indices(uint32_t s) const noexcept = 0;
  /// Visible cells [0, n_kv) after apply(), padded to n_kv_pad; 0 for a layer
  /// that is not in this memory.
  [[nodiscard]] virtual uint32_t get_n_kv(int32_t il) const noexcept = 0;
  /// Write K/V of the current ubatch (f32|f16, ne = {n_embd_{k,v}_gqa, n_tokens}
  /// or {head_dim, n_head_kv, n_tokens} with packed heads; dense elements,
  /// any token stride) into the slot cells, converted to the cache dtype.
  /// Only after apply() of the current ubatch. false (nothing written) on a
  /// wrong layer, shape or dtype, before apply() or on a stale context.
  [[nodiscard]] virtual bool cpy_k(int32_t il, const tensor_view& k_cur) noexcept = 0;
  [[nodiscard]] virtual bool cpy_v(int32_t il, const tensor_view& v_cur) noexcept = 0;
  /// View of the cells [0, n_kv) of stream s, ne = {head_dim_k, n_head_kv,
  /// n_kv, 1} in the cache dtype (ggml strides; for q8_0 nb[0] is the block
  /// size). Valid after apply() until the next mutating call (L1); data ==
  /// nullptr on error (wrong layer or stream, not applied, stale context).
  [[nodiscard]] virtual tensor_view get_k(int32_t il, uint32_t s) const noexcept = 0;
  /// Like get_k with head_dim_v; rows, or with v_trans the transposed layout
  /// expressed through the strides (nb[0] > nb[2]).
  [[nodiscard]] virtual tensor_view get_v(int32_t il, uint32_t s) const noexcept = 0;
  /// KQ mask of stream s: rows = stream_tokens(s), columns = cells [0, n_kv);
  /// element (r, j) at dst[r * row_stride + j] (row_stride in elements, no
  /// padding rows), 0 (visible), -INFINITY (masked) or -|p_token - p_cell|
  /// with ALiBi. false on a wrong layer or stream, dst == nullptr or
  /// row_stride < n_kv.
  [[nodiscard]] virtual bool set_input_kq_mask(int32_t il, uint32_t s, float* dst,
                                               size_t row_stride,
                                               mask_flags flags) const noexcept = 0;
};

/// Recurrent view of the current ubatch of a context (M9).
class BABE_KV_EXPORT recr_context_i {
 public:
  recr_context_i() = default;
  recr_context_i(const recr_context_i&) = delete;
  recr_context_i& operator=(const recr_context_i&) = delete;
  virtual ~recr_context_i();

  [[nodiscard]] virtual bool has_layer(int32_t il) const noexcept = 0;
  [[nodiscard]] virtual uint32_t n_seqs() const noexcept = 0;  // = ubatch.n_seqs_unq
  /// Row in the state tensors for sequence i of the ubatch.
  [[nodiscard]] virtual int32_t cell(uint32_t i_seq) const noexcept = 0;
  [[nodiscard]] virtual tensor_view get_r(int32_t il) const noexcept = 0;  // [n_embd_r, mem_size]
  [[nodiscard]] virtual tensor_view get_s(int32_t il) const noexcept = 0;  // [n_embd_s, mem_size]
  /// Diagnostics: source of the copy-on-write copy, -1 = zeroed.
  [[nodiscard]] virtual int32_t s_copy(uint32_t i_seq) const noexcept = 0;
};

/// One batch (or update) in progress: the ubatches and where they go.
/// Two phases: memory_i::init_* only simulates, apply() writes.
class BABE_KV_EXPORT memory_context_i {
 public:
  memory_context_i() = default;
  memory_context_i(const memory_context_i&) = delete;
  memory_context_i& operator=(const memory_context_i&) = delete;
  virtual ~memory_context_i();

  [[nodiscard]] virtual memory_status get_status() const = 0;
  /// Occupies the cells of the current ubatch (or performs the update). false
  /// if the context cannot be applied (failed status, stale context).
  [[nodiscard]] virtual bool apply() noexcept = 0;
  /// Moves to the next ubatch; false at the end.
  virtual bool next() = 0;
  /// Current ubatch (an empty ubatch for failed / update contexts).
  [[nodiscard]] virtual const ubatch& get_ubatch() const = 0;
  [[nodiscard]] virtual attn_context_i* attn() { return nullptr; }
  [[nodiscard]] virtual recr_context_i* recr() { return nullptr; }
};
using memory_context_ptr = std::unique_ptr<memory_context_i>;

/// Contracts (plan section 5), checked in the tests:
///   V1 init_batch / init_ubatches change nothing (state_digest unchanged);
///   V2 seq_rm == false or a throwing seq_* leaves the state unchanged;
///   V3 can_seq_rm(a) == seq_rm(a);
///   V4 check_invariants() holds after every public operation;
///   V5 a pending K-shift makes init_batch return failed_prepare and
///      state_write throw error(pending_update) until init_update().apply();
///   L1 views are valid until the next mutating call;
///   L2 a context outlives neither its memory nor its batch_allocr.
class BABE_KV_EXPORT memory_i {
 public:
  memory_i() = default;
  memory_i(const memory_i&) = delete;
  memory_i& operator=(const memory_i&) = delete;
  virtual ~memory_i();

  [[nodiscard]] virtual const memory_info& info() const = 0;

  // --- batch (board step 2)
  /// Splits the batch and simulates placing every ubatch. n_ubatch == 0 or
  /// n_ubatch > params.n_ubatch -> error(invalid_arg); a pending shift or no
  /// room -> a context with status failed_prepare (V1, V5).
  virtual memory_context_ptr init_batch(batch_allocr& balloc, uint32_t n_ubatch, bool embd_all) = 0;
  /// Worst-case reservation context (n_kv = full size); not applicable.
  virtual memory_context_ptr init_full() = 0;
  /// Pending K-shift: no_update if nothing is pending; failed_compute if the
  /// shift is not possible; otherwise apply() performs it. optimize (defrag)
  /// is a no-op.
  virtual memory_context_ptr init_update(const shift_fn* fn, bool optimize) = 0;
  [[nodiscard]] virtual bool get_can_shift() const = 0;

  // --- sequences
  /// Removes everything; with data the tensors are zeroed as well.
  virtual void clear(bool data) = 0;
  /// Dry run of seq_rm: same result, no change.
  [[nodiscard]] virtual bool can_seq_rm(seq_id_t seq, pos_t p0, pos_t p1) const = 0;
  /// false => state unchanged.
  virtual bool seq_rm(seq_id_t seq, pos_t p0, pos_t p1) = 0;
  virtual void seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) = 0;
  virtual void seq_keep(seq_id_t seq) = 0;
  /// Without cap_seq_add: error(unsupported).
  virtual void seq_add(seq_id_t seq, pos_t p0, pos_t p1, pos_t shift) = 0;
  virtual void seq_div(seq_id_t seq, pos_t p0, pos_t p1, int d) = 0;
  /// -1 if the sequence is empty.
  [[nodiscard]] virtual pos_t seq_pos_min(seq_id_t seq) const = 0;
  [[nodiscard]] virtual pos_t seq_pos_max(seq_id_t seq) const = 0;

  // --- state
  /// Bytes state_write would write; the default runs state_write into a
  /// counting_writer.
  [[nodiscard]] virtual size_t state_size(seq_id_t seq = -1, uint32_t flags = state_all) const;
  /// Pending shift: error(pending_update).
  virtual void state_write(io_write_i& io, seq_id_t seq = -1, uint32_t flags = state_all) const = 0;
  /// First clears the target sequence; on error it throws and the memory
  /// (every child of a composite) is unchanged (semantics.md S-44, S-55).
  virtual void state_read(io_read_i& io, seq_id_t seq = -1, uint32_t flags = state_all) = 0;

  // --- diagnostics (babe extension)
  /// Hash over metadata, heads and tensor bytes; V1/V2 checks before M7.
  [[nodiscard]] virtual uint64_t state_digest() const = 0;
  [[nodiscard]] virtual memory_breakdown get_breakdown() const = 0;
  /// Throws error(internal) with a description of the violated invariant.
  virtual void check_invariants() const = 0;
  virtual void dump(std::ostream& os) const = 0;
};

namespace detail {

/// A sequence operation for the dry run of composites (check_seq_op).
struct seq_op {
  enum kind_t : uint32_t {
    cp,
    keep,
    add,
    div
  };
  kind_t kind = cp;
  seq_id_t seq = 0;  // source (cp) or target sequence
  seq_id_t dst = 0;  // cp only
  pos_t p0 = -1;
  pos_t p1 = -1;
  int32_t arg = 0;  // add: shift, div: divisor
};

/// A state payload that composable_i::stage_state_read has read and checked
/// completely but not applied yet. Composites stage every child before any
/// of them changes (atomic state_read across children).
class BABE_KV_EXPORT state_stage {
 public:
  state_stage() = default;
  state_stage(const state_stage&) = delete;
  state_stage& operator=(const state_stage&) = delete;
  virtual ~state_stage();

  /// Highest position of `seq` in the memory once the stage is committed
  /// (-1 = the sequence will be empty).
  [[nodiscard]] virtual pos_t seq_pos_max(seq_id_t seq) const = 0;
};

/// Internal interface of built-in memories (and of the C ABI adapter with
/// cap_composable). Deliberately not part of memory_i, so that the engine
/// cannot bypass the validation of batch_allocr.
class BABE_KV_EXPORT composable_i {
 public:
  composable_i() = default;
  composable_i(const composable_i&) = delete;
  composable_i& operator=(const composable_i&) = delete;
  virtual ~composable_i();

  /// Like init_batch, with the ubatches already split by the composite. The
  /// ubatches are validated (seq ids, stream groups); a malformed ubatch
  /// throws error(invalid_batch).
  virtual memory_context_ptr init_ubatches(std::span<const ubatch> ubatches) = 0;
  /// Dry run of a seq_cp / seq_keep / seq_add / seq_div: errc::ok if the
  /// operation would succeed, otherwise the code it would throw.
  [[nodiscard]] virtual errc check_seq_op(const seq_op& op) const = 0;
  /// Like check_seq_op, but throws the error (with its message) that the
  /// operation would throw. The default throws error(check_seq_op(op)) with
  /// a generic message.
  virtual void validate_seq_op(const seq_op& op) const;
  /// Allocates in advance everything that the next call of exactly this
  /// (valid) operation needs, so that the call cannot fail on an allocation
  /// as long as the memory does not change in between. A composite prepares
  /// every child before the first child changes, so that a sequence
  /// operation is atomic across its children also when memory runs out
  /// (V2, docs/semantics.md S-87). The default does nothing: for a memory
  /// whose sequence operations do not allocate.
  virtual void prepare_seq_op(const seq_op& op) { (void)op; }
  /// The counterpart of prepare_seq_op for a batch context `ctx` that this
  /// memory's init_ubatches returned: allocates in advance everything that
  /// the next ctx.apply() of its current ubatch needs, so that the apply
  /// cannot fail on an allocation as long as neither the memory nor ctx
  /// changes in between. Changes nothing in the memory; throws (e.g.
  /// std::bad_alloc) on an allocation failure. Returns false if ctx.apply()
  /// would return false anyway (stale or applied context, not a context of
  /// this memory). A composite context prepares every child before the
  /// first child applies, so that a ubatch is applied by every child or by
  /// none, also when memory runs out (semantics.md S-79, S-87). The default
  /// prepares nothing and returns true: for a memory whose apply() does not
  /// allocate, or that cannot reserve in advance (the C ABI adapter: a
  /// plugin child's apply() may still fail after another child applied,
  /// which breaks the composite context, S-79).
  virtual bool prepare_apply(memory_context_i& ctx) {
    (void)ctx;
    return true;
  }
  /// Changes on every mutation of the memory, so that a composite can refuse
  /// a context once any child changed (contract L1/L2 across children).
  /// 0 = not tracked (the default).
  [[nodiscard]] virtual uint64_t generation() const noexcept { return 0; }
  /// true if no occupied cell carries a non-zero K-shift, so that a pending
  /// shift would rotate nothing (e.g. after seq_add the shifted cells were
  /// removed). Composites that cannot shift perform such an update instead
  /// of refusing it (semantics.md S-63). The default: false (unknown).
  [[nodiscard]] virtual bool pending_shift_is_noop() const noexcept { return false; }
  /// First half of memory_i::state_read: reads and checks the complete
  /// payload of (seq, flags) and everything the placement needs, without
  /// changing the memory and without calling io.commit_point(). Throws the
  /// errors of state_read. The default throws error(unsupported).
  virtual std::unique_ptr<state_stage> stage_state_read(io_read_i& io, seq_id_t seq,
                                                        uint32_t flags);
  /// Second half: applies a stage of this memory. Must follow
  /// stage_state_read without a mutation in between; returns false (and
  /// changes nothing) for a stage of another memory, a stage that was
  /// already committed or a memory that changed since. The default returns
  /// false.
  [[nodiscard]] virtual bool commit_state_read(state_stage& stage) noexcept;
};

}  // namespace detail

}  // namespace babe::kv
