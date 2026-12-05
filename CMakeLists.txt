# babe-kv-cache: standalone C++20 re-implementation of the llama.cpp memory
# subsystem (KV cache, iSWA, recurrent, hybrid) with a plugin architecture.
# See docs/plan.md (section 14) for the build layout.

# 3.25: FetchContent_Declare(... SYSTEM) keeps third-party headers out of our
# warning set; FIND_PACKAGE_ARGS / FETCHCONTENT_TRY_FIND_PACKAGE_MODE need 3.24.
cmake_minimum_required(VERSION 3.25)

project(babe_kv
  VERSION 0.1.0
  DESCRIPTION "Standalone re-implementation of the llama.cpp memory subsystem"
  LANGUAGES C CXX)

# --------------------------------------------------------------------------
# Top-level detection
# --------------------------------------------------------------------------
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(BABE_KV_IS_TOP_LEVEL ON)
else()
  set(BABE_KV_IS_TOP_LEVEL OFF)
endif()

# --------------------------------------------------------------------------
# Options (docs/plan.md section 14)
# --------------------------------------------------------------------------
option(BABE_KV_BUILD_TESTS   "Build the test suite (GoogleTest)"                ${BABE_KV_IS_TOP_LEVEL})
option(BABE_KV_SHARED        "Build babe_kv as a shared library"                OFF)
option(BABE_KV_BUILD_TOOLS   "Build babe-kv-inspect and babe-kv-conformance"    ${BABE_KV_IS_TOP_LEVEL})
option(BABE_KV_BUILD_EXAMPLES "Build (and with the tests, run) examples/"       ${BABE_KV_IS_TOP_LEVEL})
option(BABE_KV_WERROR        "Treat compiler warnings as errors"                OFF)
option(BABE_KV_COVERAGE      "Instrument for coverage (gcov/gcovr)"             OFF)
option(BABE_KV_PYTHON_TESTS  "Register the Python (ctypes) tests with CTest"    OFF)
option(BABE_KV_CROSSCHECK    "Register local crosscheck tests against llama.cpp" OFF)
option(BABE_KV_BENCHMARKS    "Build the babe-kv-bench micro-benchmarks"         OFF)
option(BABE_KV_INSTALL_REF   "Install the babe_kv_ref reference library"        OFF)
set(BABE_KV_SANITIZE "" CACHE STRING
  "Sanitizers to enable: empty, 'address;undefined' or 'thread'")

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# --------------------------------------------------------------------------
# Language standards and global code-generation defaults
# --------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(BABE_KV_IS_TOP_LEVEL)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
  endif()
endif()

# --------------------------------------------------------------------------
# Toolchain minimums (plan: gcc >= 12, clang >= 18)
# --------------------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12)
  message(FATAL_ERROR "babe_kv requires GCC >= 12 (found ${CMAKE_CXX_COMPILER_VERSION})")
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 18)
  message(FATAL_ERROR "babe_kv requires Clang >= 18 (found ${CMAKE_CXX_COMPILER_VERSION})")
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(WARNING "babe_kv v0.1 only targets Linux; other platforms are untested")
endif()

include(Warnings)
include(Sanitizers)
include(Coverage)
include(BabeKvPlugin)

# Sanitizer and coverage flags are global so that every target (including
# GoogleTest, which TSan needs to see) is instrumented consistently.
babe_kv_enable_sanitizers()
babe_kv_enable_coverage()

# --------------------------------------------------------------------------
# Library targets
# --------------------------------------------------------------------------
# babe_kv_policies starts in M2 (sizing) and is completed in M7.
include(GNUInstallDirs)
add_subdirectory(src)
add_subdirectory(plugins)
add_subdirectory(policies)
add_subdirectory(ref)
if(BABE_KV_BUILD_TOOLS)
  add_subdirectory(tools)
endif()
if(BABE_KV_BENCHMARKS)
  add_subdirectory(bench)
endif()

# --------------------------------------------------------------------------
# Installation
# --------------------------------------------------------------------------
set(BABE_KV_INSTALL_TARGETS babe_kv babe_kv_static_pic babe_kv_plugin_sdk babe_kv_policies babe_kv_host
  babe_kv_c_abi)
if(BABE_KV_INSTALL_REF)
  list(APPEND BABE_KV_INSTALL_TARGETS babe_kv_ref)
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/ref/include/babe_kv_ref"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()
install(TARGETS ${BABE_KV_INSTALL_TARGETS}
  EXPORT babe_kvTargets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/babe_kv"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(DIRECTORY "${PROJECT_SOURCE_DIR}/policies/include/babe_kv/policies"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/babe_kv")
# License and attribution: the installed headers and libraries contain code
# ported from llama.cpp / ggml (MIT), see NOTICE.
install(FILES LICENSE NOTICE README.md CHANGELOG.md
  DESTINATION "${CMAKE_INSTALL_DOCDIR}")
install(FILES "${PROJECT_BINARY_DIR}/include/babe_kv/export.h"
  "${PROJECT_BINARY_DIR}/include/babe_kv/version.hpp"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/babe_kv")

# --------------------------------------------------------------------------
# Package config (generated into the build tree to validate the template)
# --------------------------------------------------------------------------
include(CMakePackageConfigHelpers)
set(BABE_KV_INSTALL_CMAKEDIR "lib/cmake/babe_kv")
configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/babe_kvConfig.cmake.in"
  "${PROJECT_BINARY_DIR}/babe_kvConfig.cmake"
  INSTALL_DESTINATION "${BABE_KV_INSTALL_CMAKEDIR}")
write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/babe_kvConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMinorVersion)
# The config includes BabeKvPlugin.cmake from its own directory.
configure_file("${PROJECT_SOURCE_DIR}/cmake/BabeKvPlugin.cmake"
  "${PROJECT_BINARY_DIR}/BabeKvPlugin.cmake" COPYONLY)
configure_file("${PROJECT_SOURCE_DIR}/cmake/plugin.version.map"
  "${PROJECT_BINARY_DIR}/plugin.version.map" COPYONLY)
install(EXPORT babe_kvTargets
  NAMESPACE babe_kv::
  DESTINATION "${BABE_KV_INSTALL_CMAKEDIR}")
install(FILES
  "${PROJECT_BINARY_DIR}/babe_kvConfig.cmake"
  "${PROJECT_BINARY_DIR}/babe_kvConfigVersion.cmake"
  "${PROJECT_SOURCE_DIR}/cmake/BabeKvPlugin.cmake"
  "${PROJECT_SOURCE_DIR}/cmake/plugin.version.map"
  DESTINATION "${BABE_KV_INSTALL_CMAKEDIR}")

# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
if(BABE_KV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(testkit)
  add_subdirectory(tests)
endif()

# Examples (examples/CMakeLists.txt; also a standalone consumer of an
# installed package). After the tests so that CTest sees their runs.
if(BABE_KV_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
if(BABE_KV_IS_TOP_LEVEL)
  message(STATUS "babe_kv ${PROJECT_VERSION}")
  message(STATUS "  compiler        : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
  message(STATUS "  build type      : ${CMAKE_BUILD_TYPE}")
  message(STATUS "  tests           : ${BABE_KV_BUILD_TESTS}")
  message(STATUS "  werror          : ${BABE_KV_WERROR}")
  message(STATUS "  sanitize        : '${BABE_KV_SANITIZE}'")
  message(STATUS "  coverage        : ${BABE_KV_COVERAGE}")
  message(STATUS "  shared          : ${BABE_KV_SHARED}")
  message(STATUS "  tools           : ${BABE_KV_BUILD_TOOLS}")
  message(STATUS "  examples        : ${BABE_KV_BUILD_EXAMPLES}")
  message(STATUS "  python tests    : ${BABE_KV_PYTHON_TESTS}")
  message(STATUS "  crosscheck      : ${BABE_KV_CROSSCHECK}")
  message(STATUS "  benchmarks      : ${BABE_KV_BENCHMARKS}")
  message(STATUS "  install ref     : ${BABE_KV_INSTALL_REF}")
endif()
