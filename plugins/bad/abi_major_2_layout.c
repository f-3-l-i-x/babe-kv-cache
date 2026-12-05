/* Negative plugin (PL-03): a descriptor of ABI major 2 that does NOT keep
 * the v1 layout. Only the three leading uint32_t fields (struct_size,
 * abi_major, abi_minor) are common to every major; everything after them is
 * integer data here, so a host that read the v1 `name` (or any other v1
 * field) before checking abi_major would dereference 0x1234. The host must
 * reject it with "ABI major mismatch" without reading past abi_minor. */
#include <babe_kv/c/babe_kv_plugin.h>

#include <stdint.h>

typedef struct v2_descriptor {
  uint32_t struct_size;
  uint32_t abi_major;
  uint32_t abi_minor;
  uint32_t pad;
  uintptr_t words[64]; /* larger than any v1 descriptor */
} v2_descriptor;

#define W 0x1234u
#define W8 W, W, W, W, W, W, W, W

static const v2_descriptor bad_descriptor = {
    .struct_size = (uint32_t)sizeof(v2_descriptor),
    .abi_major = BABE_KV_ABI_MAJOR + 1, /* the next major (ABI 1.0 frozen: 2) */
    .abi_minor = 0,
    .pad = 0,
    .words = {W8, W8, W8, W8, W8, W8, W8, W8},
};

/* The entry signature is the v1 one (the loader finds the plugin by it);
 * the descriptor behind the pointer is not a babe_kv_plugin. */
static const void* const bad_list[] = {&bad_descriptor};

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  (void)host;
  *n = 1;
  return (const babe_kv_plugin* const*)bad_list;
}
