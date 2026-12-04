# Plugin tests (label "plugin"). The plugin tests proper (PL-01...PL-16)
# arrive with the loader in M6.
#
# link_smoke: builds one module through babe_kv_add_plugin() under the
# current toolchain and sanitizer flags and loads it with dlopen. This catches
# link problems of the plugin flags early (review M1: --no-undefined with
# Clang sanitizers), before the first real plugin exists.

babe_kv_add_plugin(babe_kv_link_smoke_plugin SOURCES link_smoke_plugin.cpp)
babe_kv_set_warnings(babe_kv_link_smoke_plugin)

babe_kv_add_test(babe_kv_plugin_link_smoke
  LABEL plugin
  SOURCES link_smoke_test.cpp
  LINK_LIBRARIES ${CMAKE_DL_LIBS})
add_dependencies(babe_kv_plugin_link_smoke babe_kv_link_smoke_plugin)
target_compile_definitions(babe_kv_plugin_link_smoke PRIVATE
  BABE_KV_LINK_SMOKE_PLUGIN="$<TARGET_FILE:babe_kv_link_smoke_plugin>")
