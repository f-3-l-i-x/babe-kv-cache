/* Negative plugin (PL-05), built twice:
 *   BAD_VARIANT 1  capability without function: CAP_SEQ_ADD, seq_add NULL
 *   BAD_VARIANT 2  function without capability: seq_cp set, CAP_SEQ_CP clear
 * The host checks capabilities and pointers in both directions. */
#include "c_minimal_kv_impl.h"

#if BAD_VARIANT == 1
#define BAD_NAME "babe_test.cap_without_fn"
#define BAD_CAPS (CMK_CAPS | BABE_KV_CAP_SEQ_ADD)
#elif BAD_VARIANT == 2
#define BAD_NAME "babe_test.fn_without_cap"
#define BAD_CAPS (CMK_CAPS & ~BABE_KV_CAP_SEQ_CP)
#else
#error "BAD_VARIANT must be 1 or 2"
#endif

static const babe_kv_plugin bad_descriptor = {
    .struct_size = (uint32_t)sizeof(babe_kv_plugin),
    .abi_major = BABE_KV_ABI_MAJOR,
    .abi_minor = BABE_KV_ABI_MINOR,
    .name = BAD_NAME,
    .version = "1.0.0",
    .description = "capabilities do not match the vtable",
    .caps = BAD_CAPS,
    .supports = cmk_supports,
    .create = cmk_create,
    .memory_vtbl = &cmk_memory_vtbl,
    .mctx_vtbl = &cmk_mctx_vtbl,
};

static const babe_kv_plugin* const bad_list[] = {&bad_descriptor};

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  cmk_set_host(host);
  *n = 1;
  return bad_list;
}
