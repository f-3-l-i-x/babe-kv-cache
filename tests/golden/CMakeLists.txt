# Golden tests with board numbers (label "golden", docs/plan.md 13.3).

babe_kv_add_test(babe_kv_golden
  LABEL golden
  SOURCES
    g03_g04_batch_test.cpp
    g05_g13_kv_test.cpp
    g06_g11_data_test.cpp
    g12_attention_test.cpp
    g14_engine_sim_test.cpp
    g15_g17_hybrid_test.cpp
    g16_g17_iswa_test.cpp
    g17_prompt_test.cpp
    g17_recurrent_test.cpp
    g17_state_iswa_test.cpp
    g17_state_test.cpp
  LINK_LIBRARIES babe_kv babe_kv_policies babe_kv_ref babe_kv_testkit)
target_compile_definitions(babe_kv_golden PRIVATE
  BABE_KV_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
target_include_directories(babe_kv_golden PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
