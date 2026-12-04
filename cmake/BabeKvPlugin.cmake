# BabeKvPlugin.cmake: babe_kv_add_plugin() for building dlopen plugins against
# the C ABI v1 (docs/plan.md sections 11.2 rule 10 and 11.4 "SDK").
#
#   babe_kv_add_plugin(<target> [C_ONLY] SOURCES <src>... [LINK_LIBRARIES <lib>...])
#
# Creates a MODULE library that
#   - is compiled with hidden visibility (-fvisibility=hidden,
#     -fvisibility-inlines-hidden),
#   - exports only babe_kv_plugin_entry_v1 (version script plugin.version.map),
#   - is linked with -Wl,--exclude-libs,ALL and, unless disabled (see below),
#     -Wl,--no-undefined,
#   - links babe_kv::plugin_sdk if that target exists. The SDK target (M6)
#     carries babe_kv_static_pic and BABE_KV_STATIC_DEFINE.
#   - with C_ONLY: links only babe_kv::c_abi (the C ABI headers, no C++ core);
#     for plugins written in plain C against babe_kv_plugin.h
#     (plugins/c_minimal_kv).
#
# This file is used in-tree and from an installed package; the version script
# is looked up next to this file.
#
include_guard(GLOBAL)

# -Wl,--no-undefined (plan 11.4) is skipped automatically when Clang builds
# with sanitizers: Clang does not link the sanitizer runtimes into shared
# objects (the __asan_*/__tsan_*/__ubsan_* symbols come from the executable),
# so every plugin would fail to link. GCC links libasan.so/libtsan.so/
# libubsan.so into shared objects and keeps the check. The option is an
# escape hatch for other toolchains (docs/semantics.md S-05).
option(BABE_KV_PLUGIN_NO_UNDEFINED
  "Link babe_kv plugins with -Wl,--no-undefined (skipped for Clang with sanitizers)" ON)

# _babe_kv_plugin_use_no_undefined(<out-var>): TRUE if --no-undefined applies
# in the current directory.
function(_babe_kv_plugin_use_no_undefined out)
  set(result ${BABE_KV_PLUGIN_NO_UNDEFINED})
  if(result AND (CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_C_COMPILER_ID MATCHES "Clang"))
    set(flags "${CMAKE_C_FLAGS} ${CMAKE_CXX_FLAGS} ${CMAKE_MODULE_LINKER_FLAGS}")
    if(CMAKE_BUILD_TYPE)
      string(TOUPPER "${CMAKE_BUILD_TYPE}" bt)
      string(APPEND flags " ${CMAKE_C_FLAGS_${bt}} ${CMAKE_CXX_FLAGS_${bt}}"
                          " ${CMAKE_MODULE_LINKER_FLAGS_${bt}}")
    endif()
    get_directory_property(dir_compile COMPILE_OPTIONS)
    get_directory_property(dir_link LINK_OPTIONS)
    string(APPEND flags " ${dir_compile} ${dir_link}")
    if(BABE_KV_SANITIZE OR flags MATCHES "-fsanitize=")
      set(result OFF)
    endif()
  endif()
  set(${out} ${result} PARENT_SCOPE)
endfunction()

set(BABE_KV_PLUGIN_VERSION_MAP "${CMAKE_CURRENT_LIST_DIR}/plugin.version.map"
  CACHE INTERNAL "Version script for babe_kv plugins")

function(babe_kv_add_plugin target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "C_ONLY" "" "SOURCES;LINK_LIBRARIES")
  if(NOT arg_SOURCES)
    message(FATAL_ERROR "babe_kv_add_plugin(${target}): SOURCES is required")
  endif()
  if(arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "babe_kv_add_plugin(${target}): unknown arguments: ${arg_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT EXISTS "${BABE_KV_PLUGIN_VERSION_MAP}")
    message(FATAL_ERROR "babe_kv_add_plugin: version script not found: ${BABE_KV_PLUGIN_VERSION_MAP}")
  endif()

  add_library(${target} MODULE ${arg_SOURCES})
  set_target_properties(${target} PROPERTIES
    PREFIX ""
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    LINK_DEPENDS "${BABE_KV_PLUGIN_VERSION_MAP}")
  target_compile_features(${target} PRIVATE cxx_std_20 c_std_11)
  target_link_options(${target} PRIVATE
    "LINKER:--version-script=${BABE_KV_PLUGIN_VERSION_MAP}"
    "LINKER:--exclude-libs,ALL")
  _babe_kv_plugin_use_no_undefined(no_undefined)
  if(no_undefined)
    target_link_options(${target} PRIVATE "LINKER:--no-undefined")
  endif()

  if(arg_C_ONLY)
    if(TARGET babe_kv::c_abi)
      target_link_libraries(${target} PRIVATE babe_kv::c_abi)
    endif()
  elseif(TARGET babe_kv::plugin_sdk)
    target_link_libraries(${target} PRIVATE babe_kv::plugin_sdk)
  endif()
  if(arg_LINK_LIBRARIES)
    target_link_libraries(${target} PRIVATE ${arg_LINK_LIBRARIES})
  endif()
endfunction()
