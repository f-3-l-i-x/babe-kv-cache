# Examples of babe_kv. Two ways to build them:
#
# 1. As a consumer of an installed package (the minimal consumer of the
#    install check, find_package(babe_kv 0.1 REQUIRED)):
#
#      cmake -S examples -B build/examples -DCMAKE_PREFIX_PATH=<prefix>
#      cmake --build build/examples
#      build/examples/running_example
#      build/examples/c_host_example
#
#    This also compiles every installed public header on its own (C++ and,
#    for the C headers, C11), so a header that is not self-contained in the
#    installed layout fails the build.
#
# 2. Inside the babe_kv build (option BABE_KV_BUILD_EXAMPLES, ON for a
#    top-level build): the same programs against the in-tree targets, run by
#    CTest (label "example").
#
# running_example   the board example of docs/plan.md section 12 (C++ API,
#                   registry, decode with K/V, mask and attention, prompt cache
#                   reuse from babe_kv_policies, state save / load)
# c_host_example    the host C facade from C11 over libbabe_kv_host.so, for
#                   every built-in memory
#
# The plugin example (a plugin built with babe_kv_add_plugin() and a host
# that loads it) is a separate project: examples/plugin_example.
cmake_minimum_required(VERSION 3.25)
project(babe_kv_examples LANGUAGES C CXX)

if(TARGET babe_kv::babe_kv)
  set(BABE_KV_EXAMPLES_IN_TREE ON)
else()
  set(BABE_KV_EXAMPLES_IN_TREE OFF)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_C_STANDARD 11)
  set(CMAKE_C_STANDARD_REQUIRED ON)
  find_package(babe_kv 0.1 REQUIRED)
  message(STATUS "babe_kv ${babe_kv_VERSION} from ${babe_kv_DIR}")
endif()

add_executable(running_example running_example.cpp)
target_link_libraries(running_example PRIVATE babe_kv::babe_kv babe_kv::babe_kv_policies)

add_executable(c_host_example c_host_example.c)
target_link_libraries(c_host_example PRIVATE babe_kv::babe_kv_host)
target_compile_definitions(c_host_example PRIVATE
  BABE_KV_EXAMPLE_EXPECTED_VERSION="${babe_kv_VERSION}")

if(BABE_KV_EXAMPLES_IN_TREE)
  babe_kv_set_warnings(running_example)
  babe_kv_set_warnings(c_host_example)
  # Under sanitizers, link the C example with the C++ driver: libbabe_kv_host
  # is C++, and with Clang the C++ part of the UBSan runtime (the vptr check
  # it references) is linked only by the C++ driver. An installed, unsanitized
  # libbabe_kv_host.so links from plain C as below.
  if(BABE_KV_SANITIZE)
    set_target_properties(c_host_example PROPERTIES LINKER_LANGUAGE CXX)
  endif()
  if(BABE_KV_BUILD_TESTS)
    add_test(NAME Examples.running_example COMMAND running_example)
    add_test(NAME Examples.c_host_example COMMAND c_host_example)
    set_tests_properties(Examples.running_example Examples.c_host_example PROPERTIES
      LABELS example)
  endif()
  return()
endif()

# Installed headers: every header compiles on its own and twice (include
# guards). C++ headers against babe_kv::babe_kv and babe_kv::babe_kv_policies,
# the C headers as C11 against babe_kv::c_abi (no C++ core) and as C++.
get_target_property(babe_kv_include_dirs babe_kv::babe_kv INTERFACE_INCLUDE_DIRECTORIES)
set(header_sources "")
foreach(dir IN LISTS babe_kv_include_dirs)
  file(GLOB_RECURSE cxx_headers RELATIVE "${dir}" "${dir}/babe_kv/*.hpp")
  file(GLOB_RECURSE c_headers RELATIVE "${dir}" "${dir}/babe_kv/*.h")
  foreach(header IN LISTS cxx_headers c_headers)
    string(MAKE_C_IDENTIFIER "${header}" id)
    set(src "${CMAKE_CURRENT_BINARY_DIR}/header_check/${id}.cpp")
    file(CONFIGURE OUTPUT "${src}" CONTENT "#include <${header}>\n#include <${header}>\n")
    list(APPEND header_sources "${src}")
  endforeach()
  set(c_sources "")
  foreach(header IN LISTS c_headers)
    if(NOT header MATCHES "^babe_kv/c/")
      continue()  # export.h belongs to the C++ library
    endif()
    string(MAKE_C_IDENTIFIER "${header}" id)
    set(src "${CMAKE_CURRENT_BINARY_DIR}/header_check/${id}.c")
    file(CONFIGURE OUTPUT "${src}"
      CONTENT "#include <${header}>\n#include <${header}>\nint babe_kv_check_${id};\n")
    list(APPEND c_sources "${src}")
  endforeach()
endforeach()
list(LENGTH header_sources n_headers)
if(n_headers LESS 30)
  message(FATAL_ERROR "found only ${n_headers} installed headers in '${babe_kv_include_dirs}'")
endif()
add_library(installed_header_check OBJECT ${header_sources})
target_link_libraries(installed_header_check PRIVATE babe_kv::babe_kv babe_kv::babe_kv_policies)
add_library(installed_c_header_check OBJECT ${c_sources})
target_link_libraries(installed_c_header_check PRIVATE babe_kv::c_abi)
