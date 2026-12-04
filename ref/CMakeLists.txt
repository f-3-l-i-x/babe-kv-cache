# babe_kv_ref: naive reference math used as test oracle (docs/plan.md 1, 13.1).
# Not part of the core; installed only with BABE_KV_INSTALL_REF.

add_library(babe_kv_ref STATIC
  src/attention.cpp
  src/rope.cpp
  src/toy_hybrid.cpp
  src/toy_recurrent.cpp
  src/toy_transformer.cpp)
add_library(babe_kv::babe_kv_ref ALIAS babe_kv_ref)
target_include_directories(babe_kv_ref PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(babe_kv_ref PUBLIC babe_kv)
target_compile_features(babe_kv_ref PUBLIC cxx_std_20)
babe_kv_set_warnings(babe_kv_ref)
target_compile_options(babe_kv_ref PRIVATE -ffp-contract=off)
