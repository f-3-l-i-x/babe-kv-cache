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
