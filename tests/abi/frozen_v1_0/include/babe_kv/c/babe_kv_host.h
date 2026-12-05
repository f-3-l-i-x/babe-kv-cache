/* FROZEN COPY of the babe_kv C ABI 1.0 header (docs/abi.md, "ABI 1.0 freeze
 * and evolution"). Never edit: plugins and hosts built against it must keep
 * working with every 1.x library. tests/abi checks that the live header
 * (include/babe_kv/c/) keeps every layout, constant and signature of this
 * copy, and that this copy is unchanged (AbiFreeze.FrozenFilesAreUnchanged).
 */
/* babe_kv_host.h: host C facade of babe_kv (C11), docs/plan.md 11.5 and
 * docs/abi.md ("Host C facade").
 *
 * A narrow C interface to the host side of babe_kv for Python (ctypes) and a
 * future engine (e.g. via cgo). It follows the rules of the plugin ABI
 * (babe_kv_types.h): fixed-width types, struct_size in every struct, status
 * codes (BABE_KV_OK or a negative BABE_KV_E_*) and an optional caller-provided
 * babe_kv_error buffer (NULL is allowed). No C++ exception leaves a facade
 * function.
 *
 * Objects (all opaque, created and destroyed by the facade):
 *   babe_kv_registry  memory registry with the built-ins; plugins are loaded
 *                     from explicit paths only, every load is logged;
 *   babe_kv_handle    one memory instance (memory_i). It keeps its plugin
 *                     library alive, so it may outlive the registry;
 *   babe_kv_decode    one batch in progress: owns a copy of the batch, the
 *                     batch allocator and the memory context. It keeps the
 *                     memory alive (destroying the handle first is allowed),
 *                     but its views follow contract L1: any mutating call on
 *                     the handle (seq_*, clear, state_read, update) makes the
 *                     views of a live decode stale.
 *
 * One handle (and its decodes) must be used by one thread at a time;
 * different handles may be used in parallel. Registries are thread-safe.
 *
 * Sequence conventions are those of babe::kv::memory_i (llama.cpp): ranges
 * [p0, p1), p0 < 0 means 0, p1 < 0 means "to infinity"; seq_rm accepts
 * seq == -1 for every sequence.
 */
#ifndef BABE_KV_C_HOST_H
#define BABE_KV_C_HOST_H

#include <babe_kv/c/babe_kv_types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Facade functions have default visibility in every build (also in the
 * static library); plugins hide them through their version script. */
#if defined(__GNUC__) || defined(__clang__)
#define BABE_KV_HOST_API __attribute__((visibility("default")))
#else
#define BABE_KV_HOST_API
#endif

typedef struct babe_kv_registry babe_kv_registry;
typedef struct babe_kv_handle babe_kv_handle;
typedef struct babe_kv_decode babe_kv_decode;

/* Memory classes (babe::kv::memory_kind, model_memory_spec::classify). */
enum {
  BABE_KV_KIND_ATTENTION = 0,
  BABE_KV_KIND_ATTENTION_SWA = 1,
  BABE_KV_KIND_RECURRENT = 2,
  BABE_KV_KIND_HYBRID = 3,
  BABE_KV_KIND_CUSTOM = 4
};

/* ------------------------------------------------------------------------
 * library */

/* "0.1.0" (static string) */
BABE_KV_HOST_API const char* babe_kv_version(void);
/* BABE_KV_ABI_MAJOR << 16 | BABE_KV_ABI_MINOR of the library */
BABE_KV_HOST_API uint32_t babe_kv_abi_version(void);
/* Stable name of a status ("OK", "E_INVALID", ...; "E_UNKNOWN"). */
BABE_KV_HOST_API const char* babe_kv_status_name(babe_kv_status st);

/* Log sink of the process (babe::kv::set_log_callback); fn == NULL restores
 * the default sink (stderr for warnings and errors). `user` is passed back
 * unchanged. Messages are UTF-8 and only valid during the call. */
typedef void (*babe_kv_log_fn)(void* user, int32_t level, const char* msg);
BABE_KV_HOST_API void babe_kv_set_log_callback(babe_kv_log_fn fn, void* user);

/* ------------------------------------------------------------------------
 * model spec helpers (no registry needed) */

/* Memory class of a spec (BABE_KV_KIND_*). */
BABE_KV_HOST_API babe_kv_status babe_kv_spec_classify(const babe_kv_model_spec* spec,
                                                      uint32_t* kind, babe_kv_error* err);
/* Bytes of all cache tensors a built-in memory would allocate
 * (model_memory_spec::estimate_bytes); E_UNSUPPORTED for a custom spec. */
BABE_KV_HOST_API babe_kv_status babe_kv_estimate_bytes(const babe_kv_model_spec* spec,
                                                       const babe_kv_params* params,
                                                       uint64_t* bytes, babe_kv_error* err);
/* Capabilities an implementation needs for spec and params
 * (memory_registry::required_caps). */
BABE_KV_HOST_API babe_kv_status babe_kv_required_caps(const babe_kv_model_spec* spec,
                                                      const babe_kv_params* params, uint64_t* caps,
                                                      babe_kv_error* err);

/* ------------------------------------------------------------------------
 * registry */

/* A registry with the built-in implementations. */
BABE_KV_HOST_API babe_kv_status babe_kv_registry_create(babe_kv_registry** out, babe_kv_error* err);
/* Loads a plugin library from an explicit path and registers all of its
 * implementations (all or nothing). *n_loaded (may be NULL) receives their
 * number. */
BABE_KV_HOST_API babe_kv_status babe_kv_registry_load_plugin(babe_kv_registry* reg,
                                                             const char* path, uint32_t* n_loaded,
                                                             babe_kv_error* err);
BABE_KV_HOST_API void babe_kv_registry_destroy(babe_kv_registry* reg);
/* Number of registered implementations. */
BABE_KV_HOST_API uint32_t babe_kv_registry_count(const babe_kv_registry* reg);

/* Description of one registered implementation. The strings stay valid as
 * long as the registry lives. */
typedef struct babe_kv_factory_info {
  uint32_t struct_size;
  uint32_t n_arch_bindings;
  const char* name;
  const char* version;
  const char* description;
  const char* origin; /* "builtin" or the canonical library path */
  const char* state_format_id;
  uint64_t caps; /* BABE_KV_CAP_* */
  const char* const* arch_bindings;
  const uint32_t* layer_kind_bindings;
  uint32_t n_layer_kind_bindings;
  uint32_t reserved;
} babe_kv_factory_info;
#define BABE_KV_FACTORY_INFO_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_factory_info, reserved)

/* Implementation i in registration order (out->struct_size set by the
 * caller). E_INVALID if i is out of range. */
BABE_KV_HOST_API babe_kv_status babe_kv_registry_info(const babe_kv_registry* reg, uint32_t i,
                                                      babe_kv_factory_info* out,
                                                      babe_kv_error* err);

/* Selection for spec and params (memory_registry::select). impl overrides
 * the choice like memory_params::impl (NULL or "" = the architecture
 * decides). Writes the chosen name (or "") to name[name_len] and the
 * one-line description of the selection rule or the rejection reasons to
 * why[why_len] (both NUL-terminated, cut to fit, may be NULL). Returns
 * BABE_KV_OK if an implementation was chosen, otherwise the code create
 * would fail with. */
BABE_KV_HOST_API babe_kv_status babe_kv_registry_select(const babe_kv_registry* reg,
                                                        const babe_kv_model_spec* spec,
                                                        const babe_kv_params* params,
                                                        const char* impl, char* name,
                                                        uint32_t name_len, char* why,
                                                        uint32_t why_len, babe_kv_error* err);

/* ------------------------------------------------------------------------
 * memory instances */

/* Creates a memory through the registry's selection. impl as in
 * babe_kv_registry_select (NULL or "": the architecture decides). */
BABE_KV_HOST_API babe_kv_status babe_kv_create(const babe_kv_registry* reg,
                                               const babe_kv_model_spec* spec,
                                               const babe_kv_params* params, const char* impl,
                                               babe_kv_handle** out, babe_kv_error* err);
/* Convenience: loads the plugin library at `path` (explicit path, logged)
 * and creates the implementation `name` from it (NULL: the library must
 * contain exactly one implementation). A name the library does not contain
 * is E_INVALID, also if it names a built-in. Uses a private registry with
 * the built-ins; the instance keeps the library alive. */
BABE_KV_HOST_API babe_kv_status babe_kv_create_from_plugin(const char* path, const char* name,
                                                           const babe_kv_model_spec* spec,
                                                           const babe_kv_params* params,
                                                           babe_kv_handle** out,
                                                           babe_kv_error* err);
BABE_KV_HOST_API void babe_kv_destroy(babe_kv_handle* h);

/* memory_info of an instance; strings stay valid as long as the handle. */
typedef struct babe_kv_memory_info {
  uint32_t struct_size;
  uint32_t kind; /* BABE_KV_KIND_* */
  const char* name;
  const char* version;
  const char* origin;
  const char* state_format_id;
  uint64_t caps;
  uint32_t n_stream;
  uint32_t unified;  /* 0 or 1 */
  uint32_t swa_type; /* BABE_KV_SWA_* */
  uint32_t n_swa;
  uint32_t n_seq_max;
  uint32_t can_shift; /* get_can_shift() */
} babe_kv_memory_info;
#define BABE_KV_MEMORY_INFO_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_memory_info, can_shift)

BABE_KV_HOST_API babe_kv_status babe_kv_info(const babe_kv_handle* h, babe_kv_memory_info* out,
                                             babe_kv_error* err);

/* memory_breakdown (sizes in bytes; plugins report their total in k_bytes). */
typedef struct babe_kv_breakdown {
  uint32_t struct_size;
  uint32_t cells_used;
  uint64_t k_bytes;
  uint64_t v_bytes;
  uint64_t r_bytes;
  uint64_t s_bytes;
  uint32_t cells_total;
  uint32_t reserved;
} babe_kv_breakdown;
#define BABE_KV_BREAKDOWN_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_breakdown, reserved)

BABE_KV_HOST_API babe_kv_status babe_kv_breakdown_get(const babe_kv_handle* h,
                                                      babe_kv_breakdown* out, babe_kv_error* err);

/* ------------------------------------------------------------------------
 * decode (board step 2): init_batch, then apply / next per ubatch */

/* Copies and validates the batch (pos, n_seq_id, seq_id and output may be
 * NULL, see babe::kv::batch_view) and splits it (init_batch). Statuses:
 * E_INVALID_BATCH (the batch violates the batch rules), E_INVALID (n_ubatch
 * 0 or too large), E_NO_SLOT (no room or a pending K-shift: failed_prepare;
 * nothing changed, *out stays NULL). On BABE_KV_OK *out is positioned at
 * the first ubatch, which is not yet applied. */
BABE_KV_HOST_API babe_kv_status babe_kv_decode_begin(babe_kv_handle* h, uint32_t n_tokens,
                                                     const babe_kv_pos* pos,
                                                     const int32_t* n_seq_id,
                                                     const babe_kv_seq_id* const* seq_id,
                                                     const int8_t* output, uint32_t n_ubatch,
                                                     babe_kv_decode** out, babe_kv_error* err);
/* Applies the current ubatch (occupies its cells). */
BABE_KV_HOST_API babe_kv_status babe_kv_decode_apply(babe_kv_decode* d, babe_kv_error* err);
/* 1 = moved to the next ubatch, 0 = end, < 0 = error status. */
BABE_KV_HOST_API int32_t babe_kv_decode_next(babe_kv_decode* d);
BABE_KV_HOST_API void babe_kv_decode_end(babe_kv_decode* d);

/* The current ubatch (arrays valid until babe_kv_decode_end). */
BABE_KV_HOST_API babe_kv_status babe_kv_decode_ubatch(const babe_kv_decode* d, babe_kv_ubatch* out);

/* attention views of the current ubatch (as in babe_kv_mctx_vtbl) */
BABE_KV_HOST_API uint32_t babe_kv_decode_has_attn_layer(const babe_kv_decode* d, int32_t il);
BABE_KV_HOST_API uint32_t babe_kv_decode_n_stream(const babe_kv_decode* d);
BABE_KV_HOST_API babe_kv_status babe_kv_decode_stream_tokens(const babe_kv_decode* d, uint32_t s,
                                                             const uint32_t** idx, uint32_t* n);
BABE_KV_HOST_API babe_kv_status babe_kv_decode_slot_indices(const babe_kv_decode* d, uint32_t s,
                                                            const uint32_t** idx, uint32_t* n);
BABE_KV_HOST_API uint32_t babe_kv_decode_get_n_kv(const babe_kv_decode* d, int32_t il);
/* which: BABE_KV_WHICH_K / BABE_KV_WHICH_V */
BABE_KV_HOST_API babe_kv_status babe_kv_decode_cpy_kv(babe_kv_decode* d, int32_t il, uint32_t which,
                                                      const babe_kv_tensor_view* src);
BABE_KV_HOST_API babe_kv_status babe_kv_decode_get_kv(const babe_kv_decode* d, int32_t il,
                                                      uint32_t which, uint32_t s,
                                                      babe_kv_tensor_view* out);
BABE_KV_HOST_API babe_kv_status babe_kv_decode_set_input_kq_mask(const babe_kv_decode* d,
                                                                 int32_t il, uint32_t s, float* dst,
                                                                 uint64_t row_stride,
                                                                 uint32_t flags);
/* recurrent views of the current ubatch (memories with BABE_KV_CAP_RECURRENT) */
BABE_KV_HOST_API uint32_t babe_kv_decode_has_recr_layer(const babe_kv_decode* d, int32_t il);
BABE_KV_HOST_API babe_kv_status babe_kv_decode_recr_cell(const babe_kv_decode* d, uint32_t i_seq,
                                                         int32_t* cell, int32_t* s_copy);
/* which: BABE_KV_WHICH_R / BABE_KV_WHICH_S */
BABE_KV_HOST_API babe_kv_status babe_kv_decode_get_rs(const babe_kv_decode* d, int32_t il,
                                                      uint32_t which, babe_kv_tensor_view* out);

/* ------------------------------------------------------------------------
 * update (K-shift): init_update(shift, optimize) and, unless the status is
 * no_update or a failure, apply(). *status (may be NULL) receives the
 * BABE_KV_MS_* of the update context. shift may be NULL. */
BABE_KV_HOST_API babe_kv_status babe_kv_update(babe_kv_handle* h, const babe_kv_shift_cb* shift,
                                               uint32_t optimize, int32_t* status,
                                               babe_kv_error* err);
BABE_KV_HOST_API uint32_t babe_kv_get_can_shift(const babe_kv_handle* h);
/* babe_kv_update with the built-in RoPE K-shift (babe::kv::rope_shift_fn of
 * the handle's model spec: f32, f16 and q8_0 K; q8_0 rows are dequantized,
 * rotated and requantized like llama.cpp). Same statuses as babe_kv_update;
 * a spec without RoPE needs no rotation (the shift only moves positions). */
BABE_KV_HOST_API babe_kv_status babe_kv_update_rope(babe_kv_handle* h, uint32_t optimize,
                                                    int32_t* status, babe_kv_error* err);

/* ------------------------------------------------------------------------
 * sequences */

BABE_KV_HOST_API babe_kv_status babe_kv_clear(babe_kv_handle* h, uint32_t data, babe_kv_error* err);
/* OK or E_REFUSED (dry run) */
BABE_KV_HOST_API babe_kv_status babe_kv_can_seq_rm(const babe_kv_handle* h, babe_kv_seq_id seq,
                                                   babe_kv_pos p0, babe_kv_pos p1,
                                                   babe_kv_error* err);
/* OK or E_REFUSED (state unchanged) */
BABE_KV_HOST_API babe_kv_status babe_kv_seq_rm(babe_kv_handle* h, babe_kv_seq_id seq,
                                               babe_kv_pos p0, babe_kv_pos p1, babe_kv_error* err);
BABE_KV_HOST_API babe_kv_status babe_kv_seq_cp(babe_kv_handle* h, babe_kv_seq_id src,
                                               babe_kv_seq_id dst, babe_kv_pos p0, babe_kv_pos p1,
                                               babe_kv_error* err);
BABE_KV_HOST_API babe_kv_status babe_kv_seq_keep(babe_kv_handle* h, babe_kv_seq_id seq,
                                                 babe_kv_error* err);
BABE_KV_HOST_API babe_kv_status babe_kv_seq_add(babe_kv_handle* h, babe_kv_seq_id seq,
                                                babe_kv_pos p0, babe_kv_pos p1, babe_kv_pos shift,
                                                babe_kv_error* err);
BABE_KV_HOST_API babe_kv_status babe_kv_seq_div(babe_kv_handle* h, babe_kv_seq_id seq,
                                                babe_kv_pos p0, babe_kv_pos p1, int32_t d,
                                                babe_kv_error* err);
/* -1 / -1 for an empty sequence */
BABE_KV_HOST_API babe_kv_status babe_kv_seq_pos_range(const babe_kv_handle* h, babe_kv_seq_id seq,
                                                      babe_kv_pos* pmin, babe_kv_pos* pmax,
                                                      babe_kv_error* err);

/* ------------------------------------------------------------------------
 * state and diagnostics */

/* A saved state with the host envelope (docs/state-format.md): header,
 * payload, trailer (length, CRC-32). seq -1 = the whole memory, flags
 * BABE_KV_STATE_*; needs BABE_KV_CAP_STATE_IO. state_read may name another
 * sequence than the one written (both >= 0) and is atomic: on an error
 * (E_STATE_MISMATCH: other model, format or K/V layout; E_STATE: truncated or
 * damaged; E_NO_SLOT: no room) the memory is unchanged. state_size is the
 * exact size state_write produces. */
BABE_KV_HOST_API babe_kv_status babe_kv_state_write(const babe_kv_handle* h, const babe_kv_io* io,
                                                    babe_kv_seq_id seq, uint32_t flags,
                                                    babe_kv_error* err);
BABE_KV_HOST_API babe_kv_status babe_kv_state_read(babe_kv_handle* h, const babe_kv_io* io,
                                                   babe_kv_seq_id seq, uint32_t flags,
                                                   babe_kv_error* err);
BABE_KV_HOST_API babe_kv_status babe_kv_state_size(const babe_kv_handle* h, babe_kv_seq_id seq,
                                                   uint32_t flags, uint64_t* out,
                                                   babe_kv_error* err);
/* Hash over metadata and tensor bytes (memory_i::state_digest). */
BABE_KV_HOST_API babe_kv_status babe_kv_state_digest(const babe_kv_handle* h, uint64_t* out,
                                                     babe_kv_error* err);
/* E_INTERNAL with the violated invariant in err. */
BABE_KV_HOST_API babe_kv_status babe_kv_check_invariants(const babe_kv_handle* h,
                                                         babe_kv_error* err);

/* Numerics for tests (ggml-compatible): fp32 <-> fp16 rows and q8_0 rows
 * (n a multiple of 32, y holds n / 32 blocks of 34 bytes). */
BABE_KV_HOST_API void babe_kv_fp32_to_fp16_row(const float* x, uint16_t* y, int64_t n);
BABE_KV_HOST_API void babe_kv_fp16_to_fp32_row(const uint16_t* x, float* y, int64_t n);
BABE_KV_HOST_API babe_kv_status babe_kv_quantize_row_q8_0(const float* x, void* y, int64_t n);
BABE_KV_HOST_API babe_kv_status babe_kv_dequantize_row_q8_0(const void* x, float* y, int64_t n);
/* The built-in K-shift on one stream (babe::kv::rope_shift_rows): rotates
 * row c of k_rows (ne = {n_embd_k_gqa, n_cells, 1, 1}, f32 / f16 / q8_0,
 * dense rows) by delta[c] with the RoPE parameters (mode 0 NORM, 2 NEOX);
 * rows with delta 0 are unchanged. E_INVALID for invalid arguments (nothing
 * changed then). */
BABE_KV_HOST_API babe_kv_status babe_kv_rope_shift_rows(const babe_kv_tensor_view* k_rows,
                                                        uint32_t head_dim, const babe_kv_pos* delta,
                                                        uint32_t n_cells, int32_t n_rot,
                                                        int32_t mode, float freq_base,
                                                        float freq_scale);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BABE_KV_C_HOST_H */
