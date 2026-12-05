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
  LINK_LIBRARIES babe_kv::c_abi ${CMAKE_DL_LIBS})
add_dependencies(babe_kv_plugin_link_smoke babe_kv_link_smoke_plugin)
target_compile_definitions(babe_kv_plugin_link_smoke PRIVATE
  BABE_KV_LINK_SMOKE_PLUGIN="$<TARGET_FILE:babe_kv_link_smoke_plugin>")

# counter: kv_cache under babe_test.counter.kv; its entry logs every call (PL-11)
babe_kv_add_plugin(babe_kv_test_counter_plugin SOURCES counter_plugin.cpp)
babe_kv_set_warnings(babe_kv_test_counter_plugin)

# Registry, loader, C ABI adapters and the loopback plugin (PL-02..PL-16,
# in-process and with the loopback / counter libraries).
babe_kv_add_test(babe_kv_plugin_tests
  LABEL plugin
  SOURCES
    abi_layout_c.c
    abi_layout_test.cpp
    cabi_test.cpp
    loader_test.cpp
    loopback_test.cpp
    loopback_hybrid_test.cpp
    loopback_recurrent_test.cpp
    ../support/sanitizer_options.cpp
  LINK_LIBRARIES babe_kv babe_kv_testkit ${CMAKE_DL_LIBS})
target_include_directories(babe_kv_plugin_tests PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/abi"
  "${PROJECT_SOURCE_DIR}/tests/support"
  "${PROJECT_SOURCE_DIR}/plugins/loopback")
add_dependencies(babe_kv_plugin_tests
  babe_kv_loopback babe_kv_test_counter_plugin babe_kv_link_smoke_plugin)
target_compile_definitions(babe_kv_plugin_tests PRIVATE
  BABE_KV_LOOPBACK_PLUGIN="$<TARGET_FILE:babe_kv_loopback>"
  BABE_KV_COUNTER_PLUGIN="$<TARGET_FILE:babe_kv_test_counter_plugin>"
  BABE_KV_LINK_SMOKE_PLUGIN="$<TARGET_FILE:babe_kv_link_smoke_plugin>")

# Out-of-memory injection on the host side of the C ABI. Its own executable:
# it replaces the global operator new and delete. Not built under
# ThreadSanitizer: Clang links the TSan runtime statically, and that runtime
# defines the global operator new and delete as strong symbols, so the
# replacement is a duplicate definition at link time. The test is single
# threaded and runs in every other configuration, including asan-ubsan.
if(NOT "thread" IN_LIST BABE_KV_SANITIZE)
  babe_kv_add_test(babe_kv_plugin_oom_tests
    LABEL plugin
    SOURCES cabi_oom_test.cpp ../support/alloc_failure.cpp
    LINK_LIBRARIES babe_kv babe_kv_testkit)
  target_include_directories(babe_kv_plugin_oom_tests PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/support"
    "${PROJECT_SOURCE_DIR}/plugins/loopback")
endif()

# Real shared objects of plugins/bad and c_minimal_kv (PL-01, PL-03..PL-08,
# PL-15, PL-16) and the host C facade (C++ and C11 callers).
babe_kv_add_test(babe_kv_plugin_abi_tests
  LABEL plugin
  SOURCES
    bad_plugin_test.cpp
    host_facade_test.cpp
    host_facade_c.c
    version_test.cpp
    ../support/sanitizer_options.cpp
  LINK_LIBRARIES babe_kv babe_kv_conformance ${CMAKE_DL_LIBS})
target_include_directories(babe_kv_plugin_abi_tests PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
add_dependencies(babe_kv_plugin_abi_tests
  babe_kv_loopback babe_kv_c_minimal_kv ${BABE_KV_BAD_PLUGINS})
target_compile_definitions(babe_kv_plugin_abi_tests PRIVATE
  BABE_KV_LOOPBACK_PLUGIN="$<TARGET_FILE:babe_kv_loopback>"
  BABE_KV_C_MINIMAL_PLUGIN="$<TARGET_FILE:babe_kv_c_minimal_kv>"
  BABE_KV_TEST_PROJECT_VERSION="${PROJECT_VERSION}")
foreach(plugin IN LISTS BABE_KV_BAD_PLUGINS)
  target_compile_definitions(babe_kv_plugin_abi_tests PRIVATE
    BABE_KV_PLUGIN_${plugin}="$<TARGET_FILE:${plugin}>")
endforeach()

# PL-14: every plugin exports only the entry point (nm -D --defined-only),
# C++ (SDK, statically linked core) as well as C. The negative plugins
# no_entry and undefined_sym are built without the version script on purpose.
set(BABE_KV_EXPORT_CHECKED_PLUGINS
  babe_kv_loopback babe_kv_test_counter_plugin babe_kv_c_minimal_kv ${BABE_KV_BAD_PLUGINS})
list(REMOVE_ITEM BABE_KV_EXPORT_CHECKED_PLUGINS babe_kv_bad_no_entry babe_kv_bad_undefined_sym)
foreach(plugin IN LISTS BABE_KV_EXPORT_CHECKED_PLUGINS)
  add_test(NAME PluginExports.${plugin}
    COMMAND "${CMAKE_COMMAND}" -DNM=${CMAKE_NM} -DLIB=$<TARGET_FILE:${plugin}>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake")
  set_tests_properties(PluginExports.${plugin} PROPERTIES LABELS plugin)
endforeach()

# The host facade library exports only the C facade (babe_kv_* symbols, no
# C++ symbols of the statically linked core).
add_test(NAME PluginExports.babe_kv_host
  COMMAND "${CMAKE_COMMAND}" -DNM=${CMAKE_NM} -DLIB=$<TARGET_FILE:babe_kv_host> -DPREFIX=babe_kv_
          -P "${CMAKE_CURRENT_SOURCE_DIR}/check_exports.cmake")
set_tests_properties(PluginExports.babe_kv_host PROPERTIES LABELS plugin)

# PL-13: install, build examples/plugin_example against the installed
# package and load its plugin. Needs the whole build (all targets) and a
# configure + build of the example; not registered for sanitizer and
# coverage builds, whose static libraries need the instrumentation flags
# (the CI install-test job runs it in a plain build).
if(NOT BABE_KV_SANITIZE AND NOT BABE_KV_COVERAGE)
  add_test(NAME PluginInstall.ExternalProjectBuildsAndLoadsAPlugin
    COMMAND "${CMAKE_COMMAND}"
            -DBUILD_DIR=${PROJECT_BINARY_DIR} -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/install_test
            -DGENERATOR=${CMAKE_GENERATOR} -DCC=${CMAKE_C_COMPILER} -DCXX=${CMAKE_CXX_COMPILER}
            -DBUILD_TYPE=${CMAKE_BUILD_TYPE} -DNM=${CMAKE_NM}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/install_test.cmake")
  set_tests_properties(PluginInstall.ExternalProjectBuildsAndLoadsAPlugin PROPERTIES
    LABELS plugin TIMEOUT 600 RUN_SERIAL TRUE)
endif()
