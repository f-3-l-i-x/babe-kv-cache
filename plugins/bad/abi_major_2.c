/* Negative plugin (PL-03): a descriptor of ABI major 2. The host must reject
 * it with "ABI major mismatch" without calling anything else. */
#include "c_minimal_kv_impl.h"

static const babe_kv_plugin bad_descriptor = {
    .struct_size = (uint32_t)sizeof(babe_kv_plugin),
    .abi_major = BABE_KV_ABI_MAJOR + 1, /* the next major (ABI 1.0 frozen: 2) */
    .abi_minor = 0,
    .name = "babe_test.abi_major_2",
    .version = "2.0.0",
    .description = "descriptor of a future ABI major",
    .caps = CMK_CAPS,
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
