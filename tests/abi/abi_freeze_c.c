/* ABI 1.0 freeze in C11 (docs/abi.md "ABI 1.0 freeze and evolution").
 *
 * Compiled twice: BABE_KV_ABI_FROZEN=0 against the live headers
 * (include/babe_kv/c), BABE_KV_ABI_FROZEN=1 against the frozen copies
 * (tests/abi/frozen_v1_0/include, the only babe_kv include path of that
 * object). The _Static_asserts fail the build if a header drifts from the
 * freeze tables; babe_kv_abi_rows_c_* export what this compiler computed. */
#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>

#include <stddef.h>
#include <stdint.h>

#include "abi_freeze.h"

#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
#error "C11 required"
#endif
#ifndef BABE_KV_ABI_FROZEN
#error "define BABE_KV_ABI_FROZEN as 0 (live headers) or 1 (frozen copies)"
#endif

/* A minor version may append fields to a struct (docs/abi.md); while the
 * minor is 0 the sizes are exactly the frozen ones. */
#define BABE_KV_ABI_SIZE_OK(type, size) \
  (BABE_KV_ABI_MINOR == 0 ? sizeof(type) == (size) : sizeof(type) >= (size))

#if defined(__GNUC__) || defined(__clang__)
#define BABE_KV_ABI_SAME_TYPE(a, b) __builtin_types_compatible_p(a, b)
#else
#define BABE_KV_ABI_SAME_TYPE(a, b) 1
#endif

/* --- compile-time checks */
#define BABE_KV_ABI_TYPEDEF(name, type) \
  _Static_assert(BABE_KV_ABI_SAME_TYPE(name, type), "type of typedef " #name);
#define BABE_KV_ABI_STRUCT(type, size, align)                        \
  _Static_assert(BABE_KV_ABI_SIZE_OK(type, size), "size of " #type); \
  _Static_assert(_Alignof(type) == (align), "alignment of " #type);
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type)                       \
  _Static_assert(offsetof(type, field) == (off), "offset of " #type "." #field);    \
  _Static_assert(sizeof(((type*)0)->field) == (size), "size of " #type "." #field); \
  _Static_assert(BABE_KV_ABI_SAME_TYPE(__typeof__(((type*)0)->field), field_type),  \
                 "type of " #type "." #field);
#define BABE_KV_ABI_CONST(name, value) \
  _Static_assert((int64_t)(name) == (int64_t)(value), "value of " #name);
#define BABE_KV_ABI_VERSION(major, minor)                             \
  _Static_assert(BABE_KV_ABI_MAJOR == (major), "ABI major");          \
  _Static_assert(BABE_KV_ABI_MINOR >= (minor), "ABI minor");          \
  _Static_assert(!BABE_KV_ABI_FROZEN || BABE_KV_ABI_MINOR == (minor), \
                 "the frozen headers are ABI 1.0");
#define BABE_KV_ABI_STRING(name, value) \
  _Static_assert(sizeof(name) == sizeof(value), "length of " #name);
#define BABE_KV_ABI_FUNC(name, type) \
  _Static_assert(BABE_KV_ABI_SAME_TYPE(__typeof__(name), type), "signature of " #name);
#include "abi_v1_0.def"
#include "host_v1_0.def"
#undef BABE_KV_ABI_TYPEDEF
#undef BABE_KV_ABI_STRUCT
#undef BABE_KV_ABI_FIELD
#undef BABE_KV_ABI_CONST
#undef BABE_KV_ABI_VERSION
#undef BABE_KV_ABI_STRING
#undef BABE_KV_ABI_FUNC

/* --- what this compiler computed, in table order */
#define BABE_KV_ABI_TYPEDEF(name, type)
#define BABE_KV_ABI_STRUCT(type, size, align)              \
  {BABE_KV_ABI_ROW_SIZE, 0, #type, (int64_t)sizeof(type)}, \
      {BABE_KV_ABI_ROW_ALIGN, 0, #type, (int64_t) _Alignof(type)},
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type)                    \
  {BABE_KV_ABI_ROW_OFFSET, 0, #type "." #field, (int64_t)offsetof(type, field)}, \
      {BABE_KV_ABI_ROW_FIELD_SIZE, 0, #type "." #field, (int64_t)sizeof(((type*)0)->field)},
#define BABE_KV_ABI_CONST(name, value) {BABE_KV_ABI_ROW_CONST, 0, #name, (int64_t)(name)},
#define BABE_KV_ABI_VERSION(major, minor)                                      \
  {BABE_KV_ABI_ROW_MAJOR, 0, "BABE_KV_ABI_MAJOR", (int64_t)BABE_KV_ABI_MAJOR}, \
      {BABE_KV_ABI_ROW_MINOR, 0, "BABE_KV_ABI_MINOR", (int64_t)BABE_KV_ABI_MINOR},
#define BABE_KV_ABI_STRING(name, value) \
  {BABE_KV_ABI_ROW_STRING, 0, #name "=" name, (int64_t)(sizeof(name) - 1)},
#define BABE_KV_ABI_FUNC(name, type)
static const babe_kv_abi_row babe_kv_abi_rows[] = {
#include "abi_v1_0.def"
#include "host_v1_0.def"
};

#if BABE_KV_ABI_FROZEN
#define BABE_KV_ABI_ROWS_C babe_kv_abi_rows_c_frozen
#else
#define BABE_KV_ABI_ROWS_C babe_kv_abi_rows_c_live
#endif
const babe_kv_abi_row* BABE_KV_ABI_ROWS_C(size_t* n) {
  *n = sizeof(babe_kv_abi_rows) / sizeof(babe_kv_abi_rows[0]);
  return babe_kv_abi_rows;
}
