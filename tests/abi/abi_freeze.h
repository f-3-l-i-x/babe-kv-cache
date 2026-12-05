/* ABI 1.0 freeze (docs/abi.md "ABI 1.0 freeze and evolution"): the layout
 * as seen by one compiler and one header set, as a run-time table.
 *
 * abi_freeze_c.c and abi_freeze_cpp.cpp are each compiled twice, against the
 * live headers (include/babe_kv/c) and against the frozen copies
 * (tests/abi/frozen_v1_0). Each of the four translation units checks the
 * freeze tables abi_v1_0.def and host_v1_0.def at compile time and exports
 * what its compiler computed for every row; abi_freeze_test.cpp compares the
 * four tables at run time (live == frozen, C == C++). */
#ifndef BABE_KV_TESTS_ABI_FREEZE_H
#define BABE_KV_TESTS_ABI_FREEZE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* kind of a row */
enum {
  BABE_KV_ABI_ROW_SIZE = 1,       /* sizeof(type) */
  BABE_KV_ABI_ROW_ALIGN = 2,      /* alignof(type) */
  BABE_KV_ABI_ROW_OFFSET = 3,     /* offsetof(type, field) */
  BABE_KV_ABI_ROW_FIELD_SIZE = 4, /* sizeof(type::field) */
  BABE_KV_ABI_ROW_CONST = 5,      /* integer constant */
  BABE_KV_ABI_ROW_MAJOR = 6,      /* BABE_KV_ABI_MAJOR */
  BABE_KV_ABI_ROW_MINOR = 7,      /* BABE_KV_ABI_MINOR */
  BABE_KV_ABI_ROW_STRING = 8      /* string constant: value = its length */
};

typedef struct babe_kv_abi_row {
  uint32_t kind;
  uint32_t reserved;
  const char* name; /* "type", "type.field", the constant's name; for a
                       string constant "NAME=value" */
  int64_t value;
} babe_kv_abi_row;

/* The rows of abi_v1_0.def and host_v1_0.def in table order (*n rows). */
const babe_kv_abi_row* babe_kv_abi_rows_c_live(size_t* n);
const babe_kv_abi_row* babe_kv_abi_rows_c_frozen(size_t* n);
const babe_kv_abi_row* babe_kv_abi_rows_cpp_live(size_t* n);
const babe_kv_abi_row* babe_kv_abi_rows_cpp_frozen(size_t* n);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BABE_KV_TESTS_ABI_FREEZE_H */
