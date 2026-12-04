/* c_minimal_kv: minimal KV memory plugin in pure C11 (docs/plan.md 11.4,
 * PL-01). The implementation is in c_minimal_kv_impl.h; this file defines
 * the descriptor and the only exported symbol, babe_kv_plugin_entry_v1.
 *
 * CMK_NAME / CMK_DESCRIPTION let the ABI test plugin frozen_v1_0 (built from
 * this file against the frozen v1.0 headers) register under another name. */
#include "c_minimal_kv_impl.h"

#ifndef CMK_NAME
#define CMK_NAME "babe.c_minimal_kv"
#endif
#ifndef CMK_DESCRIPTION
#define CMK_DESCRIPTION "minimal unified f32 KV cache written in C11 against the ABI header only"
#endif

static const babe_kv_plugin cmk_descriptor = {
    .struct_size = (uint32_t)sizeof(babe_kv_plugin),
    .abi_major = BABE_KV_ABI_MAJOR,
    .abi_minor = BABE_KV_ABI_MINOR,
    .name = CMK_NAME,
    .version = "1.0.0",
    .description = CMK_DESCRIPTION,
    .caps = CMK_CAPS,
    .state_format_id = NULL, /* "<name>/1"; the plugin has no state I/O */
    .arch_bindings = NULL,
    .n_arch_bindings = 0,
    .n_layer_kind_bindings = 0,
    .layer_kind_bindings = NULL,
    .supports = cmk_supports,
    .create = cmk_create,
    .memory_vtbl = &cmk_memory_vtbl,
    .mctx_vtbl = &cmk_mctx_vtbl,
    .shutdown = NULL,
};

static const babe_kv_plugin* const cmk_list[] = {&cmk_descriptor};

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  cmk_set_host(host);
  if (n != NULL) {
    *n = 1;
  }
  return cmk_list;
}
