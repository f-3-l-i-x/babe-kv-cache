# Golden tests with board numbers (label "golden", docs/plan.md 13.3).

babe_kv_add_test(babe_kv_golden
  LABEL golden
  SOURCES
    g03_g04_batch_test.cpp
    g05_g13_kv_test.cpp
    g12_attention_test.cpp
  LINK_LIBRARIES babe_kv babe_kv_policies babe_kv_ref)
target_compile_definitions(babe_kv_golden PRIVATE
  BABE_KV_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
target_include_directories(babe_kv_golden PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
