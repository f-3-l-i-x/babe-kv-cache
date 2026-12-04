# Plugin tests (label "plugin", docs/plan.md 13.6).
#
# link_smoke: builds one module through babe_kv_add_plugin() under the
# current toolchain and sanitizer flags and loads it with dlopen. This catches
# link problems of the plugin flags early (review M1: --no-undefined with
# Clang sanitizers), before the first real plugin exists. Its entry returns
# NULL, which the loader test uses as a negative plugin (PL-05).

babe_kv_add_plugin(babe_kv_link_smoke_plugin SOURCES link_smoke_plugin.cpp)
babe_kv_set_warnings(babe_kv_link_smoke_plugin)

babe_kv_add_test(babe_kv_plugin_link_smoke
  LABEL plugin
  SOURCES link_smoke_test.cpp
  LINK_LIBRARIES ${CMAKE_DL_LIBS})
add_dependencies(babe_kv_plugin_link_smoke babe_kv_link_smoke_plugin)
target_compile_definitions(babe_kv_plugin_link_smoke PRIVATE
  BABE_KV_LINK_SMOKE_PLUGIN="$<TARGET_FILE:babe_kv_link_smoke_plugin>")

# counter: kv_cache under babe_test.counter.kv; its entry logs every call (PL-11)
babe_kv_add_plugin(babe_kv_test_counter_plugin SOURCES counter_plugin.cpp)
babe_kv_set_warnings(babe_kv_test_counter_plugin)

# Registry, loader, C ABI adapters and the loopback plugin (PL-02..PL-16 of
# part A; c_minimal_kv and the bad/ plugins follow in part B).
babe_kv_add_test(babe_kv_plugin_tests
  LABEL plugin
  SOURCES
    abi_layout_c.c
    abi_layout_test.cpp
    cabi_test.cpp
    loader_test.cpp
    loopback_test.cpp
    ../support/sanitizer_options.cpp
  LINK_LIBRARIES babe_kv babe_kv_testkit ${CMAKE_DL_LIBS})
target_include_directories(babe_kv_plugin_tests PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support"
  "${PROJECT_SOURCE_DIR}/plugins/loopback")
add_dependencies(babe_kv_plugin_tests
  babe_kv_loopback babe_kv_test_counter_plugin babe_kv_link_smoke_plugin)
target_compile_definitions(babe_kv_plugin_tests PRIVATE
  BABE_KV_LOOPBACK_PLUGIN="$<TARGET_FILE:babe_kv_loopback>"
  BABE_KV_COUNTER_PLUGIN="$<TARGET_FILE:babe_kv_test_counter_plugin>"
  BABE_KV_LINK_SMOKE_PLUGIN="$<TARGET_FILE:babe_kv_link_smoke_plugin>")

# PL-14: the C++ plugins export only the entry point (nm -D --defined-only).
foreach(plugin IN ITEMS babe_kv_loopback babe_kv_test_counter_plugin)
  add_test(NAME PluginExports.${plugin}
    COMMAND "${CMAKE_COMMAND}" -DNM=${CMAKE_NM} -DLIB=$<TARGET_FILE:${plugin}>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake")
  set_tests_properties(PluginExports.${plugin} PROPERTIES LABELS plugin)
endforeach()
