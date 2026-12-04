# Tools (docs/plan.md 14): babe-kv-inspect and babe-kv-conformance, plus the
# conformance suite library they share with tests/conformance.
#
#   babe_kv_conformance  static library: checks C-01..C-15 over memory_i
#                        (depends on babe_kv_ref for the C-08 / C-15 oracle and
#                        on babe_kv_policies for C-15)

add_library(babe_kv_conformance STATIC conformance/src/suite.cpp)
add_library(babe_kv::babe_kv_conformance ALIAS babe_kv_conformance)
target_include_directories(babe_kv_conformance PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/conformance/include>")
target_link_libraries(babe_kv_conformance PUBLIC babe_kv babe_kv_policies babe_kv_ref)
target_compile_features(babe_kv_conformance PUBLIC cxx_std_20)
babe_kv_set_warnings(babe_kv_conformance)

add_executable(babe-kv-inspect babe-kv-inspect/main.cpp)
target_link_libraries(babe-kv-inspect PRIVATE babe_kv)
babe_kv_set_warnings(babe-kv-inspect)

add_executable(babe-kv-conformance babe-kv-conformance/main.cpp)
target_link_libraries(babe-kv-conformance PRIVATE babe_kv_conformance)
babe_kv_set_warnings(babe-kv-conformance)

# installed tools find a shared libbabe_kv (BABE_KV_SHARED) next to them
set_target_properties(babe-kv-inspect babe-kv-conformance PROPERTIES
  INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")

install(TARGETS babe-kv-inspect babe-kv-conformance
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
