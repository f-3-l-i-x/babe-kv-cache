/* ABI test plugin (PL-16): a plugin built for a hypothetical ABI 1.1 running
 * in a 1.0 host. Compared with 1.0 it has
 *   - abi_minor 1 and a capability bit 1.0 does not define (bit 40),
 *   - larger structs: fields appended to the descriptor and both vtables,
 *   - a larger babe_kv_host_api it expects from a 1.1 host.
 * The host must ignore the unknown bit and the appended fields; the plugin
 * must read the host API only up to host->struct_size and fall back to the
 * 1.0 services. It logs which host API it saw (the test checks the line).
 * The memory itself is c_minimal_kv. */
#include "c_minimal_kv_impl.h"

#define FUTURE_CAP_NEW (UINT64_C(1) << 40)

/* The plugin is always one minor version ahead of the headers it is built
 * with (ABI 1.0 frozen in M11: 1.1), so PL-16 keeps testing a future minor
 * after the host's minor grows; the new capability bit is one no 1.x minor
 * has defined yet. */
#define FUTURE_ABI_MINOR (BABE_KV_ABI_MINOR + 1)
_Static_assert(BABE_KV_ABI_MAJOR == 1, "PL-16 tests a future minor of major 1");
_Static_assert((FUTURE_CAP_NEW & BABE_KV_CAP_ALL_V1_0) == 0, "capability bit unknown to 1.0");

/* babe_kv_host_api of ABI 1.1: one appended service */
typedef struct future_host_api {
  babe_kv_host_api v1_0;
  uint64_t (*monotonic_ns)(void* user);
} future_host_api;

typedef struct future_memory_vtbl {
  babe_kv_memory_vtbl v1_0;
  babe_kv_status (*compact)(babe_kv_memory* m); /* new in 1.1 */
} future_memory_vtbl;

typedef struct future_mctx_vtbl {
  babe_kv_mctx_vtbl v1_0;
  uint32_t (*n_outputs)(const babe_kv_mctx* c); /* new in 1.1 */
} future_mctx_vtbl;

typedef struct future_plugin {
  babe_kv_plugin v1_0;
  const char* homepage; /* new in 1.1 */
  uint64_t flags_1_1;
} future_plugin;

/* never called by a 1.0 host; poisoned so that a call would be noticed */
static babe_kv_status future_compact(babe_kv_memory* m) {
  (void)m;
  return BABE_KV_E_INTERNAL;
}

static uint32_t future_n_outputs(const babe_kv_mctx* c) {
  (void)c;
  return UINT32_MAX;
}

static const future_memory_vtbl future_memory = {
    .v1_0 =
        {
            .struct_size = (uint32_t)sizeof(future_memory_vtbl),
            .destroy = cmk_destroy,
            .init_batch = cmk_init_batch,
            .clear = cmk_clear,
            .can_seq_rm = cmk_can_seq_rm,
            .seq_rm = cmk_seq_rm,
            .seq_keep = cmk_seq_keep,
            .seq_pos_range = cmk_seq_pos_range,
            .get_info = cmk_get_info,
            .seq_cp = cmk_seq_cp,
            .state_digest = cmk_state_digest,
            .check_invariants = cmk_check_invariants,
        },
    .compact = future_compact,
};

static const future_mctx_vtbl future_mctx = {
    .v1_0 =
        {
            .struct_size = (uint32_t)sizeof(future_mctx_vtbl),
            .destroy = cmk_mctx_destroy,
            .status = cmk_status,
            .apply = cmk_apply,
            .next = cmk_next,
            .ubatch_index = cmk_ubatch_index,
            .has_attn_layer = cmk_has_attn_layer,
            .n_stream = cmk_n_stream,
            .stream_tokens = cmk_stream_tokens,
            .slot_indices = cmk_slot_indices,
            .get_n_kv = cmk_get_n_kv,
            .cpy_kv = cmk_cpy_kv,
            .get_kv = cmk_get_kv,
            .set_input_kq_mask = cmk_set_input_kq_mask,
        },
    .n_outputs = future_n_outputs,
};

static babe_kv_status future_create(const babe_kv_model_spec* spec, const babe_kv_params* params,
                                    babe_kv_memory** out, babe_kv_error* err);

static const future_plugin future_descriptor = {
    .v1_0 =
        {
            .struct_size = (uint32_t)sizeof(future_plugin),
            .abi_major = BABE_KV_ABI_MAJOR,
            .abi_minor = FUTURE_ABI_MINOR,
            .name = "babe_test.future_v1_1",
            .version = "1.1.0",
            .description = "c_minimal_kv built for a hypothetical ABI 1.1",
            .caps = CMK_CAPS | FUTURE_CAP_NEW,
            .supports = cmk_supports,
            .create = future_create,
            .memory_vtbl = &future_memory.v1_0,
            .mctx_vtbl = &future_mctx.v1_0,
        },
    .homepage = "https://example.invalid/future",
    .flags_1_1 = UINT64_C(0xFFFFFFFFFFFFFFFF),
};

static const babe_kv_plugin* const future_list[] = {&future_descriptor.v1_0};

/* the host API as this plugin sees it */
static uint32_t future_host_size;
static int future_host_has_1_1;

static babe_kv_status future_create(const babe_kv_model_spec* spec, const babe_kv_params* params,
                                    babe_kv_memory** out, babe_kv_error* err) {
  char msg[160];
  snprintf(msg, sizeof(msg),
           "future_v1_1: host API struct_size %u, 1.1 services %s, using the 1.0 services",
           future_host_size, future_host_has_1_1 ? "present" : "absent");
  cmk_log(BABE_KV_LOG_INFO, msg);
  return cmk_create(spec, params, out, err);
}

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  /* read the host API only up to its struct_size: a 1.0 host is smaller
   * than future_host_api, so monotonic_ns must not be touched */
  future_host_size = host != NULL ? host->struct_size : 0U;
  future_host_has_1_1 = future_host_size >= sizeof(future_host_api);
  cmk_set_host(host); /* copies at most min(struct_size, 1.0 size) bytes */
  *n = 1;
  return future_list;
}
