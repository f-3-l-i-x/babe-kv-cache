# State I/O tests (label "state", docs/plan.md 13.4 P-STATE, 10.3): the kv
# payload, the host envelope and their error paths.

babe_kv_add_test(babe_kv_state
  LABEL state
  SOURCES
    envelope_test.cpp
    hybrid_state_test.cpp
    iswa_state_test.cpp
    kv_state_test.cpp
    recurrent_state_test.cpp
  LINK_LIBRARIES babe_kv)
target_include_directories(babe_kv_state PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
