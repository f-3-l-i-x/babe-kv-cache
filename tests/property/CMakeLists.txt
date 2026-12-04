# Property tests (label "property", docs/plan.md 13.4). Iterations and seed:
# BABE_KV_PROP_ITERS (default 200 cases per test, nightly 20 000) and
# BABE_KV_SEED; a failure prints the case seed and a shrunk C++ reproducer.

babe_kv_add_test(babe_kv_property
  LABEL property
  SOURCES
    prop_atom_test.cpp
    prop_eq_test.cpp
    prop_harness_test.cpp
    prop_hyb_test.cpp
    prop_iso_test.cpp
    prop_mb_test.cpp
    prop_rec_test.cpp
    prop_ring_test.cpp
    prop_shift_test.cpp
    prop_state_test.cpp
    prop_swa_eq_test.cpp
    prop_swa_test.cpp
  LINK_LIBRARIES babe_kv babe_kv_policies babe_kv_ref babe_kv_testkit)
