# babe_kv_policies: level-2 helpers for engines (docs/plan.md 10.2).
# Sizing (M2); prompt cache reuse, checkpoints, context shift and rollback
# (M7).

add_library(babe_kv_policies STATIC
  src/checkpoint_store.cpp
  src/context_shift.cpp
  src/prompt_cache.cpp
  src/rollback.cpp
  src/sizing.cpp)
add_library(babe_kv::babe_kv_policies ALIAS babe_kv_policies)
target_include_directories(babe_kv_policies PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(babe_kv_policies PUBLIC babe_kv)
target_compile_features(babe_kv_policies PUBLIC cxx_std_20)
babe_kv_set_warnings(babe_kv_policies)
