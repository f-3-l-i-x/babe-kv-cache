# babe-kv-bench (docs/benchmarks.md): micro-benchmarks with a small in-repo
# harness (warm-up, repetitions, median / min, ns per operation, JSON).
# Built only with BABE_KV_BENCHMARKS=ON; measure in a Release build. CI runs
# `babe-kv-bench --smoke` (every case once, no timing gate).

add_executable(babe-kv-bench
  main.cpp
  harness.cpp
  bench_slot.cpp
  bench_mask.cpp
  bench_data.cpp
  bench_seq.cpp
  bench_state.cpp
  bench_iswa.cpp)
target_link_libraries(babe-kv-bench PRIVATE babe_kv)
target_compile_definitions(babe-kv-bench PRIVATE
  BABE_KV_BENCH_BUILD_TYPE="$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,none>"
  BABE_KV_BENCH_VERSION="${PROJECT_VERSION}")
babe_kv_set_warnings(babe-kv-bench)
