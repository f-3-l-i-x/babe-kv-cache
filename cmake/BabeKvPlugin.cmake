# BabeKvPlugin.cmake: babe_kv_add_plugin() for building dlopen plugins against
# the C ABI v1 (docs/plan.md sections 11.2 rule 10 and 11.4 "SDK").
#
#   babe_kv_add_plugin(<target> SOURCES <src>... [LINK_LIBRARIES <lib>...])
#
# Creates a MODULE library that
#   - is compiled with hidden visibility (-fvisibility=hidden,
#     -fvisibility-inlines-hidden),
#   - exports only babe_kv_plugin_entry_v1 (version script plugin.version.map),
#   - is linked with -Wl,--no-undefined and -Wl,--exclude-libs,ALL,
#   - links babe_kv::plugin_sdk if that target exists. The SDK target (M6)
#     carries babe_kv_static_pic and BABE_KV_STATIC_DEFINE.
#
# This file is used in-tree and from an installed package; the version script
# is looked up next to this file.
#
# Status M0: stub. The function is complete with respect to compile/link
# flags; the SDK target it links against is added in milestone M6.

include_guard(GLOBAL)

set(BABE_KV_PLUGIN_VERSION_MAP "${CMAKE_CURRENT_LIST_DIR}/plugin.version.map"
  CACHE INTERNAL "Version script for babe_kv plugins")

function(babe_kv_add_plugin target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LINK_LIBRARIES")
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
    "LINKER:--no-undefined"
    "LINKER:--exclude-libs,ALL")

  if(TARGET babe_kv::plugin_sdk)
    target_link_libraries(${target} PRIVATE babe_kv::plugin_sdk)
  endif()
  if(arg_LINK_LIBRARIES)
    target_link_libraries(${target} PRIVATE ${arg_LINK_LIBRARIES})
  endif()
endfunction()
