/* Negative plugin (PL-05): a mandatory pointer is NULL (memory_vtbl.destroy).
 * The host must reject the descriptor and name the missing function. */
#include "c_minimal_kv_impl.h"

static const babe_kv_memory_vtbl bad_memory_vtbl = {
    .struct_size = (uint32_t)sizeof(babe_kv_memory_vtbl),
    .destroy = NULL, /* required */
    .init_batch = cmk_init_batch,
    .clear = cmk_clear,
    .can_seq_rm = cmk_can_seq_rm,
    .seq_rm = cmk_seq_rm,
    .seq_keep = cmk_seq_keep,
    .seq_pos_range = cmk_seq_pos_range,
    .get_info = cmk_get_info,
    .seq_cp = cmk_seq_cp,
};

static const babe_kv_plugin bad_descriptor = {
    .struct_size = (uint32_t)sizeof(babe_kv_plugin),
    .abi_major = BABE_KV_ABI_MAJOR,
    .abi_minor = BABE_KV_ABI_MINOR,
    .name = "babe_test.null_vtbl",
    .version = "1.0.0",
    .description = "memory vtable without destroy",
    .caps = CMK_CAPS,
    .supports = cmk_supports,
    .create = cmk_create,
    .memory_vtbl = &bad_memory_vtbl,
    .mctx_vtbl = &cmk_mctx_vtbl,
};

static const babe_kv_plugin* const bad_list[] = {&bad_descriptor};

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  cmk_set_host(host);
  *n = 1;
  return bad_list;
}
