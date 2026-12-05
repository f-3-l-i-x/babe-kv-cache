/* PL-14 in C11: the public C headers are self-contained C11 and have the
 * frozen layout of tests/abi/abi_v1_0.def (sizes and offsets; tests/abi
 * checks every row, also against the frozen copies). */
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>

#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
#error "C11 required"
#endif

#define BABE_KV_ABI_TYPEDEF(name, type)
#define BABE_KV_ABI_STRUCT(type, size, align)                                              \
  _Static_assert(BABE_KV_ABI_MINOR == 0 ? sizeof(type) == (size) : sizeof(type) >= (size), \
                 "size of " #type);
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type) \
  _Static_assert(offsetof(type, field) == (off), "offset of " #type "." #field);
#define BABE_KV_ABI_CONST(name, value)
#define BABE_KV_ABI_VERSION(major, minor)
#define BABE_KV_ABI_STRING(name, value)
#define BABE_KV_ABI_FUNC(name, type)
#include "abi_v1_0.def"
#undef BABE_KV_ABI_STRUCT
#undef BABE_KV_ABI_FIELD

/* sizes as seen by the C compiler, compared with C++ at run time */
size_t babe_kv_layout_c_size(int i);

size_t babe_kv_layout_c_size(int i) {
  static const size_t sizes[] = {
#define BABE_KV_ABI_STRUCT(type, size, align) sizeof(type),
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type)
#include "abi_v1_0.def"
  };
  return i >= 0 && (size_t)i < sizeof(sizes) / sizeof(sizes[0]) ? sizes[i] : 0;
}
