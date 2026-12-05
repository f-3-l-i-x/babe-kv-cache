/* FROZEN COPY of the babe_kv C ABI 1.0 header (docs/abi.md, "ABI 1.0 freeze
 * and evolution"). Never edit: plugins and hosts built against it must keep
 * working with every 1.x library. tests/abi checks that the live header
 * (include/babe_kv/c/) keeps every layout, constant and signature of this
 * copy, and that this copy is unchanged (AbiFreeze.FrozenFilesAreUnchanged).
 */
/* babe_kv_plugin.h: plugin ABI v1 of babe_kv (C11), docs/abi.md and
 * docs/plan.md 11.2-11.4.
 *
 * A plugin is a shared object that exports exactly one symbol,
 * babe_kv_plugin_entry_v1. The entry returns an array of pointers to plugin
 * descriptors (several memory implementations per library are allowed). Each
 * descriptor carries a vtable for its memory instances (babe_kv_memory) and
 * one for their batch / update contexts (babe_kv_mctx); both mirror
 * babe::kv::memory_i and memory_context_i / attn_context_i / recr_context_i.
 *
 * Pointer groups:
 *   required        never NULL;
 *   tied to caps    non-NULL exactly when the capability bit is set (the
 *                   host checks both directions);
 *   optional        NULL means "not provided", the host falls back.
 *
 * No exception, no C++ type and no bool crosses this interface, in either
 * direction. Unless stated otherwise, input pointers are valid only during
 * the call, and a babe_kv_error* argument may be NULL.
 */
#ifndef BABE_KV_C_PLUGIN_H
#define BABE_KV_C_PLUGIN_H

#include <babe_kv/c/babe_kv_types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Only for the entry point; independent of the host library's export macro. */
#if defined(__GNUC__) || defined(__clang__)
#define BABE_KV_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define BABE_KV_PLUGIN_EXPORT
#endif

typedef struct babe_kv_memory babe_kv_memory; /* opaque, owned by the plugin */
typedef struct babe_kv_mctx babe_kv_mctx;     /* opaque, owned by the plugin */

typedef struct babe_kv_memory_vtbl {
  uint32_t struct_size;
  uint32_t reserved;
  /* --- required */
  void (*destroy)(babe_kv_memory* m);
  /* Splits through the host's splitter and simulates placing every ubatch
   * (nothing changes). BABE_KV_E_NO_SLOT: no room (failed_prepare), *out
   * stays NULL. Otherwise *out is a context (its status may still be a
   * failure). E_INVALID: n_ubatch == 0 or larger than params.n_ubatch. */
  babe_kv_status (*init_batch)(babe_kv_memory* m, const babe_kv_splitter* splitter,
                               uint32_t n_ubatch, uint32_t embd_all, babe_kv_mctx** out,
                               babe_kv_error* err);
  babe_kv_status (*clear)(babe_kv_memory* m, uint32_t data, babe_kv_error* err);
  /* OK or E_REFUSED (dry run of seq_rm); another status for invalid ids */
  babe_kv_status (*can_seq_rm)(const babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0,
                               babe_kv_pos p1);
  /* OK or E_REFUSED (state unchanged) */
  babe_kv_status (*seq_rm)(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0, babe_kv_pos p1,
                           babe_kv_error* err);
  babe_kv_status (*seq_keep)(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_error* err);
  /* -1 / -1 for an empty sequence */
  babe_kv_status (*seq_pos_range)(const babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos* pmin,
                                  babe_kv_pos* pmax);
  babe_kv_status (*get_info)(const babe_kv_memory* m, uint32_t* n_stream, uint64_t* bytes_total,
                             uint32_t* cells_used);
  /* --- tied to caps */
  /* BABE_KV_CAP_COMPOSABLE: like init_batch with ubatches split by the host;
   * ubatch_index of the context refers to this array */
  babe_kv_status (*init_ubatches)(babe_kv_memory* m, const babe_kv_ubatch* ubatches, uint32_t n,
                                  babe_kv_mctx** out, babe_kv_error* err);
  /* BABE_KV_CAP_SEQ_CP */
  babe_kv_status (*seq_cp)(babe_kv_memory* m, babe_kv_seq_id src, babe_kv_seq_id dst,
                           babe_kv_pos p0, babe_kv_pos p1, babe_kv_error* err);
  /* BABE_KV_CAP_SEQ_ADD (both) */
  babe_kv_status (*seq_add)(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0, babe_kv_pos p1,
                            babe_kv_pos shift, babe_kv_error* err);
  babe_kv_status (*seq_div)(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0, babe_kv_pos p1,
                            int32_t d, babe_kv_error* err);
  /* BABE_KV_CAP_SHIFT (both). shift may be NULL; the struct is copied */
  babe_kv_status (*init_update)(babe_kv_memory* m, const babe_kv_shift_cb* shift, uint32_t optimize,
                                babe_kv_mctx** out, babe_kv_error* err);
  uint32_t (*get_can_shift)(const babe_kv_memory* m);
  /* BABE_KV_CAP_STATE_IO (both); seq -1 = all, flags BABE_KV_STATE_*.
   * state_read is atomic: read everything, announce the commit point
   * (io->read(io->user, NULL, 0)), then change the memory. */
  babe_kv_status (*state_write)(const babe_kv_memory* m, const babe_kv_io* io, babe_kv_seq_id seq,
                                uint32_t flags, babe_kv_error* err);
  babe_kv_status (*state_read)(babe_kv_memory* m, const babe_kv_io* io, babe_kv_seq_id seq,
                               uint32_t flags, babe_kv_error* err);
  /* --- optional */
  /* worst-case reservation context (NULL: the host reports unsupported) */
  babe_kv_status (*init_full)(babe_kv_memory* m, babe_kv_mctx** out, babe_kv_error* err);
  /* bytes state_write would write (NULL: the host counts a state_write) */
  babe_kv_status (*state_size)(const babe_kv_memory* m, babe_kv_seq_id seq, uint32_t flags,
                               uint64_t* out);
  /* hash of the whole state (NULL: the host hashes state_write, if present) */
  babe_kv_status (*state_digest)(const babe_kv_memory* m, uint64_t* out);
  /* NULL: no checks */
  babe_kv_status (*check_invariants)(const babe_kv_memory* m, babe_kv_error* err);
} babe_kv_memory_vtbl;
#define BABE_KV_MEMORY_VTBL_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_memory_vtbl, check_invariants)

typedef struct babe_kv_mctx_vtbl {
  uint32_t struct_size;
  uint32_t reserved;
  /* --- required */
  void (*destroy)(babe_kv_mctx* c);
  int32_t (*status)(const babe_kv_mctx* c); /* BABE_KV_MS_* */
  /* applies the current ubatch (or the update) */
  babe_kv_status (*apply)(babe_kv_mctx* c, babe_kv_error* err);
  int32_t (*next)(babe_kv_mctx* c); /* 1 = moved to another ubatch, 0 = end */
  /* index of the current ubatch since the last split_reset (init_batch) or
   * into the init_ubatches array; -1 if the ubatch did not come from the host
   * (init_full, update and failed contexts) */
  int32_t (*ubatch_index)(const babe_kv_mctx* c);
  /* --- attention (non-NULL exactly with BABE_KV_CAP_ATTN_FULL or _SWA) */
  uint32_t (*has_attn_layer)(const babe_kv_mctx* c, int32_t il);
  uint32_t (*n_stream)(const babe_kv_mctx* c);
  /* views valid until the next mutating call (L1) */
  babe_kv_status (*stream_tokens)(const babe_kv_mctx* c, uint32_t s, const uint32_t** idx,
                                  uint32_t* n);
  babe_kv_status (*slot_indices)(const babe_kv_mctx* c, uint32_t s, const uint32_t** idx,
                                 uint32_t* n);
  uint32_t (*get_n_kv)(const babe_kv_mctx* c, int32_t il);
  babe_kv_status (*cpy_kv)(babe_kv_mctx* c, int32_t il, uint32_t which,
                           const babe_kv_tensor_view* src);
  /* out->struct_size is set by the caller */
  babe_kv_status (*get_kv)(const babe_kv_mctx* c, int32_t il, uint32_t which, uint32_t s,
                           babe_kv_tensor_view* out);
  babe_kv_status (*set_input_kq_mask)(const babe_kv_mctx* c, int32_t il, uint32_t s, float* dst,
                                      uint64_t row_stride /* elements */,
                                      uint32_t flags /* BABE_KV_MASK_* */);
  /* --- recurrent (non-NULL exactly with BABE_KV_CAP_RECURRENT) */
  uint32_t (*has_recr_layer)(const babe_kv_mctx* c, int32_t il);
  babe_kv_status (*recr_cell)(const babe_kv_mctx* c, uint32_t i_seq, int32_t* cell,
                              int32_t* s_copy);
  babe_kv_status (*get_rs)(const babe_kv_mctx* c, int32_t il, uint32_t which,
                           babe_kv_tensor_view* out);
} babe_kv_mctx_vtbl;
#define BABE_KV_MCTX_VTBL_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_mctx_vtbl, get_rs)

/* Descriptor of one memory implementation; static lifetime, as are all
 * strings and arrays it points to. */
typedef struct babe_kv_plugin {
  uint32_t struct_size;
  uint32_t abi_major; /* BABE_KV_ABI_MAJOR */
  uint32_t abi_minor; /* BABE_KV_ABI_MINOR the plugin was built with */
  uint32_t reserved;
  const char* name; /* "<vendor>.<name>", unique */
  const char* version;
  const char* description;
  uint64_t caps;                    /* BABE_KV_CAP_* */
  const char* state_format_id;      /* NULL = "<name>/1" */
  const char* const* arch_bindings; /* architectures this plugin is the default for */
  uint32_t n_arch_bindings;
  uint32_t n_layer_kind_bindings;
  const uint32_t* layer_kind_bindings; /* vendor layer kinds (>= BABE_KV_LAYER_VENDOR_BEGIN) */
  /* 1 = yes; 0 = no, with a NUL-terminated reason in why[why_len] (if why != NULL) */
  int32_t (*supports)(const babe_kv_model_spec* spec, const babe_kv_params* params, char* why,
                      uint32_t why_len);
  babe_kv_status (*create)(const babe_kv_model_spec* spec, const babe_kv_params* params,
                           babe_kv_memory** out, babe_kv_error* err);
  const babe_kv_memory_vtbl* memory_vtbl;
  const babe_kv_mctx_vtbl* mctx_vtbl;
  void (*shutdown)(void); /* reserved for allow_unload (v0.2); a v1.0 host never calls it */
} babe_kv_plugin;
#define BABE_KV_PLUGIN_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_plugin, shutdown)

/* The only exported symbol. Returns an array of *n descriptor pointers with
 * static lifetime; called exactly once per library and process. `host` lives
 * until process exit. */
typedef const babe_kv_plugin* const* (*babe_kv_plugin_entry_v1_fn)(const babe_kv_host_api* host,
                                                                   uint32_t* n);
#define BABE_KV_PLUGIN_ENTRY_V1_NAME "babe_kv_plugin_entry_v1"

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BABE_KV_C_PLUGIN_H */
