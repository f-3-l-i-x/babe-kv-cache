# Unit tests (label "unit").

babe_kv_add_test(babe_kv_smoke_test
  LABEL unit
  SOURCES
    smoke_test.cpp
    smoke_c11.c)
target_compile_definitions(babe_kv_smoke_test PRIVATE
  BABE_KV_TEST_PROJECT_VERSION="${PROJECT_VERSION}")

babe_kv_add_test(babe_kv_unit_core
  LABEL unit
  SOURCES
    allocator_test.cpp
    dtype_test.cpp
    error_test.cpp
    ops_test.cpp
    q8_0_test.cpp
    tensor_test.cpp
  LINK_LIBRARIES babe_kv)

babe_kv_add_test(babe_kv_unit_batch
  LABEL unit
  SOURCES
    batch_allocr_test.cpp
    model_spec_test.cpp
    params_test.cpp
  LINK_LIBRARIES babe_kv)
target_include_directories(babe_kv_unit_batch PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")

babe_kv_add_test(babe_kv_unit_kv
  LABEL unit
  SOURCES
    hybrid_test.cpp
    kv_cache_test.cpp
    kv_cells_test.cpp
    kv_data_test.cpp
    kv_iswa_test.cpp
    recurrent_test.cpp
  LINK_LIBRARIES babe_kv)
target_include_directories(babe_kv_unit_kv PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")

# Out-of-memory injection on the built-in memories. Its own executable: it
# replaces the global operator new and delete. Not built under
# ThreadSanitizer, for the same reason as babe_kv_plugin_oom_tests: the
# statically linked Clang TSan runtime defines them as strong symbols.
if(NOT "thread" IN_LIST BABE_KV_SANITIZE)
  babe_kv_add_test(babe_kv_unit_oom
    LABEL unit
    SOURCES
      oom_test.cpp
      ../support/alloc_failure.cpp
    LINK_LIBRARIES babe_kv)
  target_include_directories(babe_kv_unit_oom PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
endif()

babe_kv_add_test(babe_kv_unit_registry
  LABEL unit
  SOURCES
    abi_test.cpp
    registry_test.cpp
    ../support/sanitizer_options.cpp
  LINK_LIBRARIES babe_kv)
target_include_directories(babe_kv_unit_registry PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")

babe_kv_add_test(babe_kv_unit_testkit
  LABEL unit
  SOURCES
    testkit_test.cpp
  LINK_LIBRARIES babe_kv babe_kv_testkit)

babe_kv_add_test(babe_kv_unit_policies
  LABEL unit
  SOURCES
    policies_iswa_test.cpp
    policies_hybrid_test.cpp
    policies_recurrent_test.cpp
    policies_sizing_test.cpp
    policies_test.cpp
  LINK_LIBRARIES babe_kv babe_kv_policies babe_kv_ref babe_kv_testkit)
target_include_directories(babe_kv_unit_policies PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")

# Every public header must compile on its own (and twice: include guards).
# One generated translation unit per header; a compile error fails the build.
file(GLOB_RECURSE BABE_KV_PUBLIC_HEADERS CONFIGURE_DEPENDS
  RELATIVE "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/include/babe_kv/*.hpp")
file(GLOB_RECURSE BABE_KV_POLICY_HEADERS CONFIGURE_DEPENDS
  RELATIVE "${PROJECT_SOURCE_DIR}/policies/include"
  "${PROJECT_SOURCE_DIR}/policies/include/babe_kv/*.hpp")
set(BABE_KV_HEADER_CHECK_SOURCES "")
# The generated headers (build tree include/babe_kv) are installed too.
foreach(header IN LISTS BABE_KV_PUBLIC_HEADERS BABE_KV_POLICY_HEADERS ITEMS babe_kv/version.hpp)
  string(MAKE_C_IDENTIFIER "${header}" id)
  set(src "${CMAKE_CURRENT_BINARY_DIR}/header_check/${id}.cpp")
  file(CONFIGURE OUTPUT "${src}"
    CONTENT "#include <${header}>\n#include <${header}>\n")
  list(APPEND BABE_KV_HEADER_CHECK_SOURCES "${src}")
endforeach()
# The C headers (C ABI v1 and the host facade) compile on their own as C11
# and as C++.
file(GLOB BABE_KV_C_HEADERS CONFIGURE_DEPENDS
  RELATIVE "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/include/babe_kv/c/*.h")
foreach(header IN LISTS BABE_KV_C_HEADERS)
  string(MAKE_C_IDENTIFIER "${header}" id)
  foreach(ext IN ITEMS c cpp)
    set(src "${CMAKE_CURRENT_BINARY_DIR}/header_check/${id}.${ext}")
    file(CONFIGURE OUTPUT "${src}"
      CONTENT "#include <${header}>\n#include <${header}>\nint babe_kv_check_${id}_${ext};\n")
    list(APPEND BABE_KV_HEADER_CHECK_SOURCES "${src}")
  endforeach()
endforeach()
add_library(babe_kv_header_check OBJECT ${BABE_KV_HEADER_CHECK_SOURCES})
babe_kv_set_warnings(babe_kv_header_check)
target_link_libraries(babe_kv_header_check PRIVATE babe_kv babe_kv_policies)
