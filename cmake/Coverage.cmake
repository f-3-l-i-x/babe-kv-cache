# Coverage.cmake: gcov-compatible instrumentation for gcovr reports
# (docs/plan.md section 14; report only in v0.1, hard thresholds in v0.2).
#
# Works with GCC and Clang (--coverage emits .gcno/.gcda for both). With
# Clang, run gcovr with "--gcov-executable 'llvm-cov gcov'".

include_guard(GLOBAL)

function(babe_kv_enable_coverage)
  if(NOT BABE_KV_COVERAGE)
    return()
  endif()
  if(NOT (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    message(FATAL_ERROR "BABE_KV_COVERAGE requires GCC or Clang")
  endif()
  # Atomic counters: tests that run threads (e.g. PL-12) otherwise race on the
  # gcov counters and produce negative hit counts that gcovr refuses to parse.
  add_compile_options(--coverage -fprofile-update=atomic -O0 -g)
  add_link_options(--coverage)
  message(STATUS "babe_kv: coverage instrumentation enabled")
endfunction()
