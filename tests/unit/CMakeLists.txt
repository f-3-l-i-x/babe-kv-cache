# Unit tests (label "unit").

babe_kv_add_test(babe_kv_smoke_test
  LABEL unit
  SOURCES
    smoke_test.cpp
    smoke_c11.c)
target_compile_definitions(babe_kv_smoke_test PRIVATE
  BABE_KV_TEST_PROJECT_VERSION="${PROJECT_VERSION}")
