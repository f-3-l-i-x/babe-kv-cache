# Core library babe_kv (docs/plan.md sections 3 and 14).
#
#   babe_kv             static or shared (BABE_KV_SHARED); contains the C facade
#                       (include/babe_kv/c/babe_kv_host.h)
#   babe_kv_static_pic  always static + PIC with BABE_KV_STATIC_DEFINE; for plugins
#   babe_kv_plugin_sdk  INTERFACE (babe_kv::plugin_sdk): header-only SDK + babe_kv_static_pic
#   babe_kv_c_abi       INTERFACE (babe_kv::c_abi): the C ABI headers, for C plugins
#   babe_kv_host        shared library that exports only the C facade (babe_kv_*),
#                       for ctypes (tests/python) and other C hosts

include(GenerateExportHeader)

set(BABE_KV_CORE_SOURCES
  batch/batch_allocr.cpp
  cfacade/host.cpp
  core/allocator.cpp
  core/buffer.cpp
  core/dtype.cpp
  core/error.cpp
  core/io.cpp
  core/log.cpp
  core/memory.cpp
  core/model_spec.cpp
  core/ops.cpp
  core/params.cpp
  core/q8_0.cpp
  core/rope_shift.cpp
  core/state.cpp
  core/tensor.cpp
  kv/composite_memory.cpp
  kv/kv_cache.cpp
  kv/kv_cache_iswa.cpp
  kv/kv_cells.cpp
  kv/memory_hybrid.cpp
  kv/memory_recurrent.cpp
  plugin/abi.cpp
  plugin/cabi_memory.cpp
  plugin/dyn_lib_posix.cpp
  plugin/plugin_loader.cpp
  registry/builtins.cpp
  registry/registry.cpp)

set(BABE_KV_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")

# babe_kv_configure_core(<target>): common settings of both core targets.
function(babe_kv_configure_core target)
  target_sources(${target} PRIVATE ${BABE_KV_CORE_SOURCES})
  target_include_directories(${target} PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${BABE_KV_GENERATED_INCLUDE_DIR}>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
  target_compile_features(${target} PUBLIC cxx_std_20)
  babe_kv_set_warnings(${target})
  # Bit-exact numerics (fp16, q8_0, reference math) must not depend on whether
  # the compiler contracts a*b+c into an FMA.
  target_compile_options(${target} PRIVATE -ffp-contract=off)
  # plugin loader (dlopen); empty on platforms where libc provides it
  target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

if(BABE_KV_SHARED)
  add_library(babe_kv SHARED)
  set_target_properties(babe_kv PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
else()
  add_library(babe_kv STATIC)
  target_compile_definitions(babe_kv PUBLIC BABE_KV_STATIC_DEFINE)
endif()
add_library(babe_kv::babe_kv ALIAS babe_kv)
babe_kv_configure_core(babe_kv)

generate_export_header(babe_kv
  BASE_NAME BABE_KV
  EXPORT_FILE_NAME "${BABE_KV_GENERATED_INCLUDE_DIR}/babe_kv/export.h"
  STATIC_DEFINE BABE_KV_STATIC_DEFINE)

# babe_kv/version.hpp: BABE_KV_VERSION_* from project(VERSION), the single
# source of the version (also babe_kv_version() and memory_info::version).
configure_file("${PROJECT_SOURCE_DIR}/cmake/version.hpp.in"
  "${BABE_KV_GENERATED_INCLUDE_DIR}/babe_kv/version.hpp" @ONLY)

add_library(babe_kv_static_pic STATIC)
add_library(babe_kv::babe_kv_static_pic ALIAS babe_kv_static_pic)
babe_kv_configure_core(babe_kv_static_pic)
target_compile_definitions(babe_kv_static_pic PUBLIC BABE_KV_STATIC_DEFINE)

# Plugin SDK (docs/plan.md 11.4): plugin_sdk.hpp is header-only; plugins link
# the static PIC core (whose export macro is empty) and are built with
# babe_kv_add_plugin() (cmake/BabeKvPlugin.cmake).
add_library(babe_kv_plugin_sdk INTERFACE)
add_library(babe_kv::plugin_sdk ALIAS babe_kv_plugin_sdk)
set_target_properties(babe_kv_plugin_sdk PROPERTIES EXPORT_NAME plugin_sdk)
target_link_libraries(babe_kv_plugin_sdk INTERFACE babe_kv_static_pic)
target_compile_features(babe_kv_plugin_sdk INTERFACE cxx_std_20)

# C ABI headers only (babe_kv::c_abi): for plugins written in C
# (babe_kv_add_plugin(... C_ONLY ...)), no C++ core.
add_library(babe_kv_c_abi INTERFACE)
add_library(babe_kv::c_abi ALIAS babe_kv_c_abi)
set_target_properties(babe_kv_c_abi PROPERTIES EXPORT_NAME c_abi)
target_include_directories(babe_kv_c_abi INTERFACE
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(babe_kv_c_abi INTERFACE c_std_11)

# babe_kv_host (libbabe_kv_host.so): the C facade as a self-contained shared
# library over the static PIC core. Only the facade functions are exported
# (version script cmake/host.version.map); the C++ core stays hidden.
add_library(babe_kv_host SHARED cfacade/host.cpp)
add_library(babe_kv::babe_kv_host ALIAS babe_kv_host)
target_link_libraries(babe_kv_host PRIVATE babe_kv_static_pic ${CMAKE_DL_LIBS})
# Consumers of babe_kv::babe_kv_host get the C headers (babe_kv_host.h and
# the ABI types) and nothing of the C++ core.
target_link_libraries(babe_kv_host PUBLIC babe_kv_c_abi)
babe_kv_set_warnings(babe_kv_host)
set(BABE_KV_HOST_VERSION_MAP "${PROJECT_SOURCE_DIR}/cmake/host.version.map")
# The facade is frozen as C ABI 1.0 (docs/abi.md "ABI 1.0 freeze and
# evolution"), so its SONAME follows the ABI major, not the project version:
# libbabe_kv_host.so.<BABE_KV_ABI_MAJOR>. Every 1.x release keeps the SONAME
# and binaries linked against an older 1.x library keep starting; only a new
# ABI major changes it. The file name still carries the project version.
file(STRINGS "${PROJECT_SOURCE_DIR}/include/babe_kv/c/babe_kv_types.h"
  _babe_kv_abi_major_line REGEX "^#define BABE_KV_ABI_MAJOR [0-9]+$")
string(REGEX REPLACE "^#define BABE_KV_ABI_MAJOR ([0-9]+)$" "\\1"
  BABE_KV_ABI_MAJOR "${_babe_kv_abi_major_line}")
if(NOT BABE_KV_ABI_MAJOR MATCHES "^[0-9]+$")
  message(FATAL_ERROR "BABE_KV_ABI_MAJOR not found in babe_kv_types.h")
endif()
set_target_properties(babe_kv_host PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${BABE_KV_ABI_MAJOR}
  LINK_DEPENDS "${BABE_KV_HOST_VERSION_MAP}")
target_link_options(babe_kv_host PRIVATE
  "LINKER:--version-script=${BABE_KV_HOST_VERSION_MAP}"
  "LINKER:--exclude-libs,ALL")
_babe_kv_plugin_use_no_undefined(babe_kv_host_no_undefined)
if(babe_kv_host_no_undefined)
  target_link_options(babe_kv_host PRIVATE "LINKER:--no-undefined")
endif()
