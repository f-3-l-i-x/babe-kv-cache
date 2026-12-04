# Numeric tests (label "numeric"): fp16 exhaustive, q8_0 against the ggml
# reference formula, reference attention and RoPE (docs/plan.md 13.2, 13.7).

babe_kv_add_test(babe_kv_numeric
  LABEL numeric
  SOURCES
    attention_test.cpp
    fp16_test.cpp
    q8_0_ref_test.cpp
    rope_test.cpp
  LINK_LIBRARIES babe_kv babe_kv_ref)
