# Core library babe_kv (docs/plan.md sections 3 and 14).
#
#   babe_kv             static or shared (BABE_KV_SHARED); the C facade joins in M6
#   babe_kv_static_pic  always static + PIC with BABE_KV_STATIC_DEFINE; for plugins

include(GenerateExportHeader)

set(BABE_KV_CORE_SOURCES
  batch/batch_allocr.cpp
  core/allocator.cpp
  core/buffer.cpp
  core/dtype.cpp
  core/error.cpp
  core/io.cpp
  core/memory.cpp
  core/model_spec.cpp
  core/ops.cpp
  core/params.cpp
  core/q8_0.cpp
  core/tensor.cpp
  kv/kv_cache.cpp
  kv/kv_cells.cpp)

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

add_library(babe_kv_static_pic STATIC)
add_library(babe_kv::babe_kv_static_pic ALIAS babe_kv_static_pic)
babe_kv_configure_core(babe_kv_static_pic)
target_compile_definitions(babe_kv_static_pic PUBLIC BABE_KV_STATIC_DEFINE)
