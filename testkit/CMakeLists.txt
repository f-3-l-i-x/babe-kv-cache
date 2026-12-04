# babe_kv_testkit: test-only infrastructure (docs/plan.md 13.1): shadow_model,
# op_generator, shrinker, kv_runner, engine_sim, poison_allocator. Built with
# the tests only and never installed.

add_library(babe_kv_testkit STATIC
  src/engine_sim.cpp
  src/env.cpp
  src/hybr_runner.cpp
  src/iswa_runner.cpp
  src/kv_check.cpp
  src/kv_runner.cpp
  src/op.cpp
  src/op_generator.cpp
  src/poison_allocator.cpp
  src/property.cpp
  src/recr_runner.cpp
  src/shadow_hybrid.cpp
  src/shadow_iswa.cpp
  src/shadow_model.cpp
  src/shadow_recurrent.cpp
  src/shrinker.cpp)
add_library(babe_kv::babe_kv_testkit ALIAS babe_kv_testkit)
target_include_directories(babe_kv_testkit PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(babe_kv_testkit PUBLIC babe_kv babe_kv_policies)
target_compile_features(babe_kv_testkit PUBLIC cxx_std_20)
babe_kv_set_warnings(babe_kv_testkit)
