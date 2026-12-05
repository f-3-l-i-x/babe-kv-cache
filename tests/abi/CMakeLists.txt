# ABI 1.0 freeze (docs/abi.md "ABI 1.0 freeze and evolution", plan 15 M11).
#
#   frozen_v1_0/include   frozen copies of babe_kv_types.h, babe_kv_plugin.h
#                         and babe_kv_host.h (never edited)
#   abi_v1_0.def          freeze table of the plugin ABI (layouts, field types,
#   host_v1_0.def         constants, signatures) and of the host facade
#   abi_freeze_c.c        C11 checks, compiled against the live and the frozen
#   abi_freeze_cpp.cpp    headers (C++ checks, likewise)
#   abi_freeze_test.cpp   compares the four views at run time and checks the
#                         exports of libbabe_kv_host.so
#   check_frozen.cmake    the frozen files are byte-identical to the freeze
#
# A drift of the live headers fails the build (static_assert) in every job of
# the CI matrix; the abi job also runs the AbiFreeze tests.

set(BABE_KV_ABI_FROZEN_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/frozen_v1_0/include")

# _babe_kv_abi_view(<target> <source> <frozen 0|1>)
function(_babe_kv_abi_view target source frozen)
  add_library(${target} OBJECT ${source})
  babe_kv_set_warnings(${target})
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_definitions(${target} PRIVATE BABE_KV_ABI_FROZEN=${frozen})
  if(frozen)
    # the frozen copies are the only babe_kv headers of this object
    target_include_directories(${target} PRIVATE "${BABE_KV_ABI_FROZEN_INCLUDE}")
  else()
    target_link_libraries(${target} PRIVATE babe_kv::c_abi)
  endif()
endfunction()

_babe_kv_abi_view(babe_kv_abi_c_live abi_freeze_c.c 0)
_babe_kv_abi_view(babe_kv_abi_c_frozen abi_freeze_c.c 1)
_babe_kv_abi_view(babe_kv_abi_cpp_live abi_freeze_cpp.cpp 0)
_babe_kv_abi_view(babe_kv_abi_cpp_frozen abi_freeze_cpp.cpp 1)

babe_kv_add_test(babe_kv_abi_freeze_tests
  LABEL plugin
  SOURCES
    abi_freeze_test.cpp
    $<TARGET_OBJECTS:babe_kv_abi_c_live>
    $<TARGET_OBJECTS:babe_kv_abi_c_frozen>
    $<TARGET_OBJECTS:babe_kv_abi_cpp_live>
    $<TARGET_OBJECTS:babe_kv_abi_cpp_frozen>
  LINK_LIBRARIES ${CMAKE_DL_LIBS})
target_include_directories(babe_kv_abi_freeze_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
add_dependencies(babe_kv_abi_freeze_tests babe_kv_host)
target_compile_definitions(babe_kv_abi_freeze_tests PRIVATE
  BABE_KV_HOST_LIBRARY="$<TARGET_FILE:babe_kv_host>"
  BABE_KV_HOST_SONAME_FILE="$<TARGET_SONAME_FILE_NAME:babe_kv_host>")

add_test(NAME AbiFreeze.FrozenFilesAreUnchanged
  COMMAND "${CMAKE_COMMAND}" -DDIR=${CMAKE_CURRENT_SOURCE_DIR}
          -P "${CMAKE_CURRENT_SOURCE_DIR}/check_frozen.cmake")
set_tests_properties(AbiFreeze.FrozenFilesAreUnchanged PROPERTIES LABELS plugin)
