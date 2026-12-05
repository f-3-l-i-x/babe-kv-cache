// ABI 1.0 freeze in C++ (docs/abi.md "ABI 1.0 freeze and evolution").
//
// Compiled twice like abi_freeze_c.c: BABE_KV_ABI_FROZEN=0 against the live
// headers, BABE_KV_ABI_FROZEN=1 against the frozen copies. The frozen
// declarations are put into a namespace of their own, so that the test
// program never has two different definitions of one C++ type (ODR) once a
// minor version extends the live structs. Besides the layout, C++ checks the
// exact type of every field, typedef and function (is_same).
//
// <stddef.h> and <stdint.h> come first: the frozen copies include them again
// inside the namespace, where the include guards make that a no-op.
#include <stddef.h>
#include <stdint.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <type_traits>

#include "abi_freeze.h"

#ifndef BABE_KV_ABI_FROZEN
#error "define BABE_KV_ABI_FROZEN as 0 (live headers) or 1 (frozen copies)"
#endif

#if BABE_KV_ABI_FROZEN
namespace babe_kv_frozen_v1_0 {
// clang-format off
#include <babe_kv/c/babe_kv_types.h>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_host.h>
// clang-format on
}  // namespace babe_kv_frozen_v1_0
using namespace babe_kv_frozen_v1_0;
#define BABE_KV_ABI_ROWS_CPP babe_kv_abi_rows_cpp_frozen
#else
#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>
#define BABE_KV_ABI_ROWS_CPP babe_kv_abi_rows_cpp_live
#endif

// A minor version may append fields to a struct; while the minor is 0 the
// sizes are exactly the frozen ones.
#define BABE_KV_ABI_SIZE_OK(type, size) \
  (BABE_KV_ABI_MINOR == 0 ? sizeof(type) == (size) : sizeof(type) >= (size))

// --- compile-time checks
#define BABE_KV_ABI_TYPEDEF(name, type) \
  static_assert(std::is_same_v<name, type>, "type of typedef " #name);
#define BABE_KV_ABI_STRUCT(type, size, align)                                  \
  static_assert(BABE_KV_ABI_SIZE_OK(type, size), "size of " #type);            \
  static_assert(alignof(type) == (align), "alignment of " #type);              \
  static_assert(std::is_standard_layout_v<type>, #type " is standard layout"); \
  static_assert(std::is_trivially_copyable_v<type>, #type " is trivially copyable");
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type)                   \
  static_assert(offsetof(type, field) == (off), "offset of " #type "." #field); \
  static_assert(sizeof(type::field) == (size), "size of " #type "." #field);    \
  static_assert(std::is_same_v<decltype(type::field), field_type>, "type of " #type "." #field);
#define BABE_KV_ABI_CONST(name, value) \
  static_assert(static_cast<int64_t>(name) == static_cast<int64_t>(value), "value of " #name);
#define BABE_KV_ABI_VERSION(major, minor)                            \
  static_assert(BABE_KV_ABI_MAJOR == (major), "ABI major");          \
  static_assert(BABE_KV_ABI_MINOR >= (minor), "ABI minor");          \
  static_assert(!BABE_KV_ABI_FROZEN || BABE_KV_ABI_MINOR == (minor), \
                "the frozen headers are ABI 1.0");
#define BABE_KV_ABI_STRING(name, value) \
  static_assert(std::string_view(name) == std::string_view(value), "value of " #name);
#define BABE_KV_ABI_FUNC(name, type) \
  static_assert(std::is_same_v<decltype(name), type>, "signature of " #name);
#include "abi_v1_0.def"
#include "host_v1_0.def"
#undef BABE_KV_ABI_TYPEDEF
#undef BABE_KV_ABI_STRUCT
#undef BABE_KV_ABI_FIELD
#undef BABE_KV_ABI_CONST
#undef BABE_KV_ABI_VERSION
#undef BABE_KV_ABI_STRING
#undef BABE_KV_ABI_FUNC

// The entry point type is the function type of the entry.
static_assert(std::is_same_v<babe_kv_plugin_entry_v1_fn, decltype(&babe_kv_plugin_entry_v1)>);

// --- what this compiler computed, in table order
#define BABE_KV_ABI_TYPEDEF(name, type)
#define BABE_KV_ABI_STRUCT(type, size, align)                           \
  {BABE_KV_ABI_ROW_SIZE, 0, #type, static_cast<int64_t>(sizeof(type))}, \
      {BABE_KV_ABI_ROW_ALIGN, 0, #type, static_cast<int64_t>(alignof(type))},
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type)                                 \
  {BABE_KV_ABI_ROW_OFFSET, 0, #type "." #field, static_cast<int64_t>(offsetof(type, field))}, \
      {BABE_KV_ABI_ROW_FIELD_SIZE, 0, #type "." #field,                                       \
       static_cast<int64_t>(sizeof(type::field))},
#define BABE_KV_ABI_CONST(name, value) \
  {BABE_KV_ABI_ROW_CONST, 0, #name, static_cast<int64_t>(name)},
#define BABE_KV_ABI_VERSION(major, minor)                                                   \
  {BABE_KV_ABI_ROW_MAJOR, 0, "BABE_KV_ABI_MAJOR", static_cast<int64_t>(BABE_KV_ABI_MAJOR)}, \
      {BABE_KV_ABI_ROW_MINOR, 0, "BABE_KV_ABI_MINOR", static_cast<int64_t>(BABE_KV_ABI_MINOR)},
#define BABE_KV_ABI_STRING(name, value) \
  {BABE_KV_ABI_ROW_STRING, 0, #name "=" name, static_cast<int64_t>(sizeof(name) - 1)},
#define BABE_KV_ABI_FUNC(name, type)
namespace {
const babe_kv_abi_row babe_kv_abi_rows[] = {
#include "abi_v1_0.def"
#include "host_v1_0.def"
};
}  // namespace

extern "C" const babe_kv_abi_row* BABE_KV_ABI_ROWS_CPP(size_t* n) {
  *n = std::size(babe_kv_abi_rows);
  return babe_kv_abi_rows;
}
