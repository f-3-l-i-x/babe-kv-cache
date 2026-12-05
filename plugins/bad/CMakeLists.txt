# Negative and ABI-compatibility test plugins (docs/plan.md 13.6, tests only).
# The paths reach the tests via $<TARGET_FILE:...> (tests/plugin).
#
#   babe_kv_bad_abi_major_2        PL-03  descriptor with abi_major 2
#   babe_kv_bad_abi_major_2_layout PL-03  abi_major 2 with a non-v1 layout
#   babe_kv_bad_no_entry           PL-05  no babe_kv_plugin_entry_v1 (exports a v2 entry)
#   babe_kv_bad_entry_null         PL-05  entry returns NULL
#   babe_kv_bad_entry_zero         PL-05  entry returns 0 descriptors
#   babe_kv_bad_entry_null_desc    PL-05  entry returns a NULL descriptor pointer
#   babe_kv_bad_null_vtbl          PL-05  mandatory pointer NULL (memory_vtbl.destroy)
#   babe_kv_bad_cap_without_fn     PL-05  CAP_SEQ_ADD without seq_add
#   babe_kv_bad_fn_without_cap     PL-05  seq_cp without CAP_SEQ_CP
#   babe_kv_bad_undefined_sym      PL-06  unresolved symbol (dlopen fails)
#   babe_kv_bad_throws             PL-08  SDK plugin whose operations throw
#   babe_kv_bad_raw_throw          PL-08  non-SDK plugin: exception escapes / abort()
#   babe_kv_test_host_cb           PL-15  calls every host callback
#   babe_kv_test_frozen_v1_0       PL-04  c_minimal_kv against the frozen ABI 1.0 headers
#   babe_kv_test_future_v1_1       PL-16  plugin of a hypothetical ABI 1.1
#
# The C plugins include plugins/c_minimal_kv/c_minimal_kv_impl.h. Warnings
# are those of the project; deliberately broken code is not linted
# (clang-tidy in CI skips plugins/bad/).

set(BABE_KV_CMK_DIR "${PROJECT_SOURCE_DIR}/plugins/c_minimal_kv")

# _babe_kv_bad_c_plugin(<target> <source> [defines...])
function(_babe_kv_bad_c_plugin target source)
  babe_kv_add_plugin(${target} C_ONLY SOURCES ${source})
  babe_kv_set_warnings(${target})
  target_include_directories(${target} PRIVATE "${BABE_KV_CMK_DIR}")
  if(ARGN)
    target_compile_definitions(${target} PRIVATE ${ARGN})
  endif()
endfunction()

_babe_kv_bad_c_plugin(babe_kv_bad_abi_major_2 abi_major_2.c)
_babe_kv_bad_c_plugin(babe_kv_bad_abi_major_2_layout abi_major_2_layout.c)
_babe_kv_bad_c_plugin(babe_kv_bad_entry_null entry_error.c BAD_VARIANT=1)
_babe_kv_bad_c_plugin(babe_kv_bad_entry_zero entry_error.c BAD_VARIANT=2)
_babe_kv_bad_c_plugin(babe_kv_bad_entry_null_desc entry_error.c BAD_VARIANT=3)
_babe_kv_bad_c_plugin(babe_kv_bad_null_vtbl null_vtbl.c)
_babe_kv_bad_c_plugin(babe_kv_bad_cap_without_fn caps_mismatch.c BAD_VARIANT=1)
_babe_kv_bad_c_plugin(babe_kv_bad_fn_without_cap caps_mismatch.c BAD_VARIANT=2)

# no version script: the module exports a v2 entry instead of the v1 one
add_library(babe_kv_bad_no_entry MODULE no_entry.c)
set_target_properties(babe_kv_bad_no_entry PROPERTIES PREFIX "" C_VISIBILITY_PRESET hidden)
target_link_libraries(babe_kv_bad_no_entry PRIVATE babe_kv::c_abi)
babe_kv_set_warnings(babe_kv_bad_no_entry)

# no --no-undefined: the unresolved symbol must survive the link
add_library(babe_kv_bad_undefined_sym MODULE undefined_sym.c)
set_target_properties(babe_kv_bad_undefined_sym PROPERTIES PREFIX "" C_VISIBILITY_PRESET hidden)
target_link_libraries(babe_kv_bad_undefined_sym PRIVATE babe_kv::c_abi)
babe_kv_set_warnings(babe_kv_bad_undefined_sym)

babe_kv_add_plugin(babe_kv_bad_throws SOURCES throws.cpp)
babe_kv_set_warnings(babe_kv_bad_throws)

babe_kv_add_plugin(babe_kv_bad_raw_throw C_ONLY SOURCES raw_throw.cpp raw_base.c)
babe_kv_set_warnings(babe_kv_bad_raw_throw)
target_include_directories(babe_kv_bad_raw_throw PRIVATE "${BABE_KV_CMK_DIR}")

babe_kv_add_plugin(babe_kv_test_host_cb SOURCES host_cb.cpp)
babe_kv_set_warnings(babe_kv_test_host_cb)

# PL-04: c_minimal_kv compiled against the frozen copy of the ABI 1.0
# headers (tests/abi/frozen_v1_0, found before the current ones) under
# another name; the freeze table tests/abi/abi_v1_0.def is checked against
# the frozen copy as well (frozen_v1_0/layout_check.c).
babe_kv_add_plugin(babe_kv_test_frozen_v1_0 C_ONLY SOURCES
  "${BABE_KV_CMK_DIR}/c_minimal_kv.c" frozen_v1_0/layout_check.c)
babe_kv_set_warnings(babe_kv_test_frozen_v1_0)
target_include_directories(babe_kv_test_frozen_v1_0 BEFORE PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/abi/frozen_v1_0/include")
target_include_directories(babe_kv_test_frozen_v1_0 PRIVATE
  "${BABE_KV_CMK_DIR}" "${PROJECT_SOURCE_DIR}/tests/abi")
target_compile_definitions(babe_kv_test_frozen_v1_0 PRIVATE
  "CMK_NAME=\"babe_test.frozen_v1_0\""
  "CMK_DESCRIPTION=\"c_minimal_kv built against the frozen ABI 1.0 headers\"")

# PL-16
_babe_kv_bad_c_plugin(babe_kv_test_future_v1_1 future_v1_1/future_v1_1.c)

set(BABE_KV_BAD_PLUGINS
  babe_kv_bad_abi_major_2 babe_kv_bad_abi_major_2_layout babe_kv_bad_no_entry babe_kv_bad_entry_null babe_kv_bad_entry_zero
  babe_kv_bad_entry_null_desc babe_kv_bad_null_vtbl babe_kv_bad_cap_without_fn
  babe_kv_bad_fn_without_cap babe_kv_bad_undefined_sym babe_kv_bad_throws babe_kv_bad_raw_throw
  babe_kv_test_host_cb babe_kv_test_frozen_v1_0 babe_kv_test_future_v1_1
  CACHE INTERNAL "Test plugins of plugins/bad")
