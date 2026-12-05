/* PL-04 / PL-14: the frozen ABI 1.0 headers (tests/abi/frozen_v1_0) have the
 * layout of the freeze table tests/abi/abi_v1_0.def. Compiled into the
 * frozen_v1_0 test plugin, whose include path finds the frozen copy first;
 * tests/abi checks the same table, also in C++ and against the live headers. */
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>

#include <stddef.h>

#ifndef BABE_KV_C_PLUGIN_H
#error "frozen header not found"
#endif

#define BABE_KV_ABI_TYPEDEF(name, type)
#define BABE_KV_ABI_STRUCT(type, size, align)               \
  _Static_assert(sizeof(type) == (size), "size of " #type); \
  _Static_assert(_Alignof(type) == (align), "alignment of " #type);
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type) \
  _Static_assert(offsetof(type, field) == (off), "offset of " #type "." #field);
#define BABE_KV_ABI_CONST(name, value) \
  _Static_assert((long long)(name) == (long long)(value), "value of " #name);
#define BABE_KV_ABI_VERSION(major, minor) \
  _Static_assert(BABE_KV_ABI_MAJOR == (major) && BABE_KV_ABI_MINOR == (minor), "ABI 1.0");
#define BABE_KV_ABI_STRING(name, value)
#define BABE_KV_ABI_FUNC(name, type)
#include "abi_v1_0.def"
