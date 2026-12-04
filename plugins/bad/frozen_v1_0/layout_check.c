/* PL-04 / PL-14: the frozen v1.0 headers (this directory's include/) have
 * the frozen layout of tests/plugin/abi_layout.h. Compiled into the
 * frozen_v1_0 test plugin, whose include path finds the frozen copy first. */
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>

#include <stddef.h>

#ifndef BABE_KV_C_PLUGIN_H
#error "frozen header not found"
#endif

#define BABE_KV_LAYOUT(type, size) _Static_assert(sizeof(type) == (size), "size of " #type);
#define BABE_KV_OFFSET(type, field, off) \
  _Static_assert(offsetof(type, field) == (off), "offset of " #type "." #field);
#include "abi_layout.h"
#undef BABE_KV_LAYOUT
#undef BABE_KV_OFFSET

_Static_assert(BABE_KV_ABI_MAJOR == 1 && BABE_KV_ABI_MINOR == 0, "frozen headers are ABI 1.0");
