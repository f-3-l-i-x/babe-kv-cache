/* PL-14 in C11: the public C headers are self-contained C11 and have the
 * frozen layout (abi_layout.h). */
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>

#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
#error "C11 required"
#endif

#define BABE_KV_LAYOUT(type, size) _Static_assert(sizeof(type) == (size), "size of " #type);
#define BABE_KV_OFFSET(type, field, off) \
  _Static_assert(offsetof(type, field) == (off), "offset of " #type "." #field);
#include "abi_layout.h"
#undef BABE_KV_LAYOUT
#undef BABE_KV_OFFSET

_Static_assert(BABE_KV_PLUGIN_V1_0_SIZE == sizeof(babe_kv_plugin), "v1.0 = current");
_Static_assert(BABE_KV_MEMORY_VTBL_V1_0_SIZE == sizeof(babe_kv_memory_vtbl), "v1.0 = current");
_Static_assert(BABE_KV_MCTX_VTBL_V1_0_SIZE == sizeof(babe_kv_mctx_vtbl), "v1.0 = current");
_Static_assert(BABE_KV_HOST_API_V1_0_SIZE == sizeof(babe_kv_host_api), "v1.0 = current");

/* sizes as seen by the C compiler, compared with C++ at run time */
size_t babe_kv_layout_c_size(int i);

size_t babe_kv_layout_c_size(int i) {
  static const size_t sizes[] = {
#define BABE_KV_LAYOUT(type, size) sizeof(type),
#define BABE_KV_OFFSET(type, field, off)
#include "abi_layout.h"
#undef BABE_KV_LAYOUT
#undef BABE_KV_OFFSET
  };
  return i >= 0 && (size_t)i < sizeof(sizes) / sizeof(sizes[0]) ? sizes[i] : 0;
}
