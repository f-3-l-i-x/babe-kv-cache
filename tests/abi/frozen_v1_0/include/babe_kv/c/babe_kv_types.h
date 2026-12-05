/* FROZEN COPY of the babe_kv C ABI 1.0 header (docs/abi.md, "ABI 1.0 freeze
 * and evolution"). Never edit: plugins and hosts built against it must keep
 * working with every 1.x library. tests/abi checks that the live header
 * (include/babe_kv/c/) keeps every layout, constant and signature of this
 * copy, and that this copy is unchanged (AbiFreeze.FrozenFilesAreUnchanged).
 */
/* babe_kv_types.h: base types of the babe_kv C ABI v1 (C11).
 *
 * Shared by the plugin ABI (babe_kv_plugin.h) and the host C facade. The
 * rules (docs/abi.md, docs/plan.md 11.2):
 *   - fixed-width fields only: no bool, no enum-typed fields, no C++ types;
 *   - every struct starts with uint32_t struct_size; fields are only ever
 *     appended (minor bump); a receiver reads only the fields inside
 *     struct_size and treats missing fields / NULL pointers as "not
 *     supported";
 *   - arrays of structs carry an explicit stride;
 *   - out parameters: the caller sets out->struct_size, the callee writes at
 *     most min(caller, own) bytes and stores that size in out->struct_size;
 *   - padding is explicit (reserved fields, always 0), so the layout is the
 *     same for every compiler of the LP64 Linux ABI (layout freeze PL-14).
 *
 * Status values are negative on error. The V1_0 size macros give the size of
 * each struct as of ABI 1.0: the smallest struct_size a 1.x receiver accepts.
 *
 * ABI 1.0 is frozen (this header, babe_kv_plugin.h and babe_kv_host.h): the
 * frozen copies in tests/abi/frozen_v1_0 and the static_asserts of tests/abi
 * fail the build if a 1.0 layout, constant or signature changes. Evolution
 * rules: docs/abi.md, "ABI 1.0 freeze and evolution".
 */
#ifndef BABE_KV_C_TYPES_H
#define BABE_KV_C_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BABE_KV_ABI_MAJOR 1
#define BABE_KV_ABI_MINOR 0

/* Largest number of sequences (LLAMA_MAX_SEQ); length of babe_kv_ubatch::seq_idx. */
#define BABE_KV_MAX_SEQ 256
/* Size of babe_kv_error::message including the terminating NUL. */
#define BABE_KV_ERROR_MESSAGE_SIZE 256

/* Size of a struct up to and including `field` (V1_0 size macros). */
#ifdef __cplusplus
#define BABE_KV_SIZE_THROUGH(type, field) \
  static_cast<uint32_t>(offsetof(type, field) + sizeof(type::field))
#else
#define BABE_KV_SIZE_THROUGH(type, field) \
  ((uint32_t)(offsetof(type, field) + sizeof(((type*)0)->field)))
#endif

typedef int32_t babe_kv_pos;
typedef int32_t babe_kv_seq_id;
typedef int32_t babe_kv_status;

/* Status codes (babe_kv_status). E_IO, E_INVALID_BATCH and E_STATE_MISMATCH
 * extend the plan sketch so that every babe::kv::errc maps one-to-one. */
enum {
  BABE_KV_OK = 0,
  BABE_KV_E_INVALID = -1,        /* invalid argument */
  BABE_KV_E_NO_SLOT = -2,        /* no room for a batch (failed_prepare) */
  BABE_KV_E_UNSUPPORTED = -3,    /* operation or feature not supported */
  BABE_KV_E_REFUSED = -4,        /* seq_rm / can_seq_rm refused, state unchanged */
  BABE_KV_E_OOM = -5,            /* allocation failed */
  BABE_KV_E_STATE = -6,          /* malformed state data */
  BABE_KV_E_ABI = -7,            /* ABI violation (version, struct size, NULL pointer) */
  BABE_KV_E_INTERNAL = -8,       /* bug or unexpected exception */
  BABE_KV_E_PENDING = -9,        /* a K-shift is pending (contract V5) */
  BABE_KV_E_IO = -10,            /* the byte stream failed */
  BABE_KV_E_INVALID_BATCH = -11, /* malformed batch / ubatch */
  BABE_KV_E_STATE_MISMATCH = -12 /* state does not fit this memory */
};

/* Memory status (babe::kv::memory_status, llama_memory_status). */
enum {
  BABE_KV_MS_SUCCESS = 0,
  BABE_KV_MS_NO_UPDATE = 1,
  BABE_KV_MS_FAILED_PREPARE = 2,
  BABE_KV_MS_FAILED_COMPUTE = 3
};

/* Element types; the values are the ggml type ids. */
enum {
  BABE_KV_DTYPE_F32 = 0,
  BABE_KV_DTYPE_F16 = 1,
  BABE_KV_DTYPE_Q8_0 = 8
};

/* Layer kinds (babe::kv::layer_kind). */
enum {
  BABE_KV_LAYER_NONE = 0,
  BABE_KV_LAYER_ATTN_FULL = 1,
  BABE_KV_LAYER_ATTN_SWA = 2,
  BABE_KV_LAYER_RECURRENT = 3,
  BABE_KV_LAYER_VENDOR_BEGIN = 0x10000
};

/* Sliding-window types (babe::kv::swa_type, llama_swa_type). */
enum {
  BABE_KV_SWA_NONE = 0,
  BABE_KV_SWA_STANDARD = 1,
  BABE_KV_SWA_CHUNKED = 2,
  BABE_KV_SWA_SYMMETRIC = 3
};

/* Capability bits (uint64_t), same values as babe::kv::capability. A host
 * ignores bits it does not know. */
#define BABE_KV_CAP_ATTN_FULL UINT64_C(1)
#define BABE_KV_CAP_ATTN_SWA UINT64_C(2)
#define BABE_KV_CAP_RECURRENT UINT64_C(4)
#define BABE_KV_CAP_SEQ_CP UINT64_C(8)
#define BABE_KV_CAP_SHIFT UINT64_C(16)
#define BABE_KV_CAP_PARTIAL_SEQ_RM UINT64_C(32)
#define BABE_KV_CAP_STATE_IO UINT64_C(64)
#define BABE_KV_CAP_UNIFIED UINT64_C(128)
#define BABE_KV_CAP_MULTI_STREAM UINT64_C(256)
#define BABE_KV_CAP_F16 UINT64_C(512)
#define BABE_KV_CAP_Q8_0 UINT64_C(1024)
#define BABE_KV_CAP_SEQ_ADD UINT64_C(2048)
#define BABE_KV_CAP_COMPOSABLE UINT64_C(4096)
/* All bits defined by ABI 1.0. */
#define BABE_KV_CAP_ALL_V1_0 UINT64_C(8191)

/* babe_kv_params::flags */
#define BABE_KV_PARAM_UNIFIED 1u
#define BABE_KV_PARAM_V_TRANS 2u
#define BABE_KV_PARAM_SWA_FULL 4u
#define BABE_KV_PARAM_REQUIRE_CONTIG 8u

/* babe_kv_model_spec::flags */
#define BABE_KV_MODEL_CAUSAL 1u
#define BABE_KV_MODEL_ALIBI 2u
#define BABE_KV_MODEL_HAS_ROPE 4u

/* flags of set_input_kq_mask (babe::kv::mask_flags) */
#define BABE_KV_MASK_CAUSAL 1u
#define BABE_KV_MASK_ALIBI 2u

/* state flags (babe::kv::state_flags, LLAMA_STATE_SEQ_FLAGS_*) */
#define BABE_KV_STATE_ALL 0u
#define BABE_KV_STATE_PARTIAL_ONLY 1u

/* `which` of cpy_kv / get_kv and get_rs */
#define BABE_KV_WHICH_K 0u
#define BABE_KV_WHICH_V 1u
#define BABE_KV_WHICH_R 0u
#define BABE_KV_WHICH_S 1u

/* log levels of babe_kv_host_api::log (babe::kv::log_level) */
enum {
  BABE_KV_LOG_DEBUG = 0,
  BABE_KV_LOG_INFO = 1,
  BABE_KV_LOG_WARN = 2,
  BABE_KV_LOG_ERROR = 3
};

/* Error details. The callee fills code and a NUL-terminated message (cut to
 * fit) if the pointer is not NULL and struct_size covers the fields. */
typedef struct babe_kv_error {
  uint32_t struct_size;
  int32_t code;
  char message[BABE_KV_ERROR_MESSAGE_SIZE];
} babe_kv_error;
#define BABE_KV_ERROR_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_error, message)

/* Non-owning tensor view with ggml strides: ne[0] innermost, nb[i] in bytes;
 * for q8_0 nb[0] is the block size (34). buffer_kind 0 = host memory; other
 * values are reserved (GPU, v0.2) and rejected by a v1 host. */
typedef struct babe_kv_tensor_view {
  uint32_t struct_size;
  uint32_t dtype;       /* BABE_KV_DTYPE_* */
  uint32_t buffer_kind; /* 0 = host */
  uint32_t reserved;
  void* data; /* NULL = no view (error) */
  int64_t ne[4];
  uint64_t nb[4];
} babe_kv_tensor_view;
#define BABE_KV_TENSOR_VIEW_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_tensor_view, nb)

typedef struct babe_kv_layer_spec {
  uint32_t struct_size;
  uint32_t kind; /* BABE_KV_LAYER_* or a vendor kind >= BABE_KV_LAYER_VENDOR_BEGIN */
  uint32_t n_head_kv;
  uint32_t head_dim_k;
  uint32_t head_dim_v;
  uint32_t n_embd_r;
  uint32_t n_embd_s;
  int32_t kv_reuse_from; /* reserved: -1 */
} babe_kv_layer_spec;
#define BABE_KV_LAYER_SPEC_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_layer_spec, kv_reuse_from)

/* babe::kv::model_memory_spec. layers[i] lies at (const char*)layers + i * layer_spec_size. */
typedef struct babe_kv_model_spec {
  uint32_t struct_size;
  uint32_t reserved0;
  const char* arch; /* UTF-8, never NULL ("" if unknown) */
  uint32_t n_layer;
  uint32_t layer_spec_size; /* stride of layers */
  const babe_kv_layer_spec* layers;
  uint32_t swa_type; /* BABE_KV_SWA_* */
  uint32_t n_swa;
  uint32_t n_pos_per_token;
  uint32_t flags; /* BABE_KV_MODEL_* */
  int32_t rope_n_rot;
  int32_t rope_mode;
  float rope_freq_base;
  float rope_freq_scale;
  uint64_t fingerprint; /* babe::kv::model_memory_spec::fingerprint() */
} babe_kv_model_spec;
#define BABE_KV_MODEL_SPEC_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_model_spec, fingerprint)

typedef struct babe_kv_option {
  uint32_t struct_size;
  uint32_t reserved;
  const char* key;   /* "<prefix>.<name>" */
  const char* value; /* UTF-8 */
} babe_kv_option;
#define BABE_KV_OPTION_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_option, value)

/* babe::kv::memory_params without impl and alloc (the plugin allocates
 * through babe_kv_host_api::alloc). options[i] lies at
 * (const char*)options + i * option_size. */
typedef struct babe_kv_params {
  uint32_t struct_size;
  uint32_t kv_size; /* cells per stream */
  uint32_t n_seq_max;
  uint32_t n_ubatch;
  uint32_t type_k; /* BABE_KV_DTYPE_* */
  uint32_t type_v;
  uint32_t flags; /* BABE_KV_PARAM_* */
  uint32_t n_kv_pad;
  uint32_t rs_size;
  uint32_t n_options;
  uint32_t option_size; /* stride of options */
  uint32_t reserved;
  const babe_kv_option* options;
} babe_kv_params;
#define BABE_KV_PARAMS_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_params, options)

/* Mirror of babe::kv::ubatch. The arrays live in the arena of the host's
 * batch allocator and stay valid until the memory context that was created
 * from them is destroyed (contract L2). */
typedef struct babe_kv_ubatch {
  uint32_t struct_size;
  uint32_t n_tokens;
  uint32_t n_seq_tokens;
  uint32_t n_seqs;
  uint32_t n_seqs_unq;
  uint32_t equal_seqs; /* 0 or 1 */
  uint32_t n_seq_idx;  /* length of seq_idx (BABE_KV_MAX_SEQ) */
  uint32_t reserved;
  const babe_kv_pos* pos;              /* [n_tokens] */
  const int32_t* n_seq_id;             /* [n_tokens] */
  const babe_kv_seq_id* const* seq_id; /* [n_tokens], each n_seq_id[i] entries */
  const babe_kv_seq_id* seq_id_unq;    /* [n_seqs_unq], ascending */
  const int32_t* seq_idx;              /* [n_seq_idx]: seq -> index in seq_id_unq or -1 */
  const int8_t* output;                /* [n_tokens] */
  const uint32_t* batch_idx;           /* [n_tokens] */
} babe_kv_ubatch;
#define BABE_KV_UBATCH_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_ubatch, batch_idx)

/* The host's batch allocator as a callback object (all callbacks are
 * noexcept trampolines). The split functions return 1 for a ubatch (written
 * to *out), 0 when nothing is left and a negative babe_kv_status on error.
 * split_equal takes n_keep_tail like llama_batch_allocr::split_equal (0 =
 * off; hybrid memories keep the trailing tokens of a sequence together). */
typedef struct babe_kv_splitter {
  uint32_t struct_size;
  uint32_t reserved;
  void* self;
  void (*split_reset)(void* self);
  int32_t (*split_simple)(void* self, uint32_t n_ubatch, babe_kv_ubatch* out);
  int32_t (*split_equal)(void* self, uint32_t n_ubatch, uint32_t sequential, uint32_t n_keep_tail,
                         babe_kv_ubatch* out);
  int32_t (*split_seq)(void* self, uint32_t n_ubatch, babe_kv_ubatch* out);
  uint32_t (*n_tokens)(void* self);
  uint32_t (*n_used)(void* self);
} babe_kv_splitter;
#define BABE_KV_SPLITTER_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_splitter, n_used)

/* Byte stream of state_write / state_read. write appends n bytes, read reads
 * exactly n bytes; both return BABE_KV_OK or a negative status. A read of 0
 * bytes with dst == NULL is the commit point of state_read: the plugin has
 * read and checked its whole payload and is about to change the memory; a
 * negative status (e.g. a damaged envelope) means it must not (docs/abi.md
 * "State I/O"). */
typedef struct babe_kv_io {
  uint32_t struct_size;
  uint32_t reserved;
  void* user;
  babe_kv_status (*write)(void* user, const void* src, uint64_t n);
  babe_kv_status (*read)(void* user, void* dst, uint64_t n);
} babe_kv_io;
#define BABE_KV_IO_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_io, read)

/* K-shift callback of init_update: rotates the K rows of one stream of layer
 * il (k_rows covers every cell of the stream) by delta[cell]. The plugin
 * copies the struct; `user` stays valid until the update context is
 * destroyed. */
typedef struct babe_kv_shift_cb {
  uint32_t struct_size;
  uint32_t reserved;
  void* user;
  babe_kv_status (*shift_k)(void* user, int32_t il, uint32_t stream,
                            const babe_kv_tensor_view* k_rows, const babe_kv_pos* delta,
                            uint32_t n_cells);
} babe_kv_shift_cb;
#define BABE_KV_SHIFT_CB_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_shift_cb, shift_k)

/* Services of the host, a static object that lives until process exit. A
 * plugin reads it only up to host->struct_size.
 *   log:   one message (UTF-8, NUL-terminated) at a BABE_KV_LOG_* level;
 *   alloc: `bytes` zero-filled bytes aligned to `align` (a power of two), or
 *          NULL on failure; free releases them (`bytes` as requested). */
typedef struct babe_kv_host_api {
  uint32_t struct_size;
  uint32_t abi_major;
  uint32_t abi_minor;
  uint32_t reserved;
  void (*log)(void* user, int32_t level, const char* msg);
  void* log_user;
  void* (*alloc)(void* user, uint64_t bytes, uint64_t align);
  void (*free)(void* user, void* p, uint64_t bytes);
  void* alloc_user;
} babe_kv_host_api;
#define BABE_KV_HOST_API_V1_0_SIZE BABE_KV_SIZE_THROUGH(babe_kv_host_api, alloc_user)

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BABE_KV_C_TYPES_H */
