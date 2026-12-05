# Test suite (docs/plan.md sections 13 and 14).
#
# GoogleTest resolution order:
#   1. FETCHCONTENT_SOURCE_DIR_GOOGLETEST=<path> (offline, local source tree)
#   2. find_package(GTest) (system / CMAKE_PREFIX_PATH)
#   3. FetchContent download of the pinned tag below
# Set FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER to force the download.

include(FetchContent)

set(BABE_KV_GTEST_TAG "v1.15.2" CACHE STRING "Pinned GoogleTest tag for FetchContent")
mark_as_advanced(BABE_KV_GTEST_TAG)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK ON CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        ${BABE_KV_GTEST_TAG}
  GIT_SHALLOW    TRUE
  SYSTEM
  FIND_PACKAGE_ARGS NAMES GTest)
FetchContent_MakeAvailable(googletest)

if(NOT TARGET GTest::gtest_main)
  message(FATAL_ERROR "GoogleTest: target GTest::gtest_main not available")
endif()
if(googletest_FOUND OR GTest_FOUND)
  message(STATUS "babe_kv: GoogleTest from find_package (${GTest_DIR})")
else()
  message(STATUS "babe_kv: GoogleTest from FetchContent (${googletest_SOURCE_DIR})")
endif()

include(GoogleTest)

# Allowed CTest labels (docs/plan.md section 14).
set(BABE_KV_TEST_LABELS unit golden property conformance plugin state numeric python crosscheck)

# babe_kv_add_test(<name> LABEL <label> SOURCES <src>... [LINK_LIBRARIES <lib>...])
# Builds a GoogleTest executable, applies the project warnings and registers
# every test case with CTest under the given label.
function(babe_kv_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "LABEL" "SOURCES;LINK_LIBRARIES")
  if(NOT arg_LABEL IN_LIST BABE_KV_TEST_LABELS)
    message(FATAL_ERROR "babe_kv_add_test(${name}): LABEL must be one of ${BABE_KV_TEST_LABELS}")
  endif()
  add_executable(${name} ${arg_SOURCES})
  babe_kv_set_warnings(${name})
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${arg_LINK_LIBRARIES})
  gtest_discover_tests(${name}
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS ${arg_LABEL})
endfunction()

# babe_kv_find_pytest(<what>): the Python interpreter (find_package(Python3),
# hint: -DPython3_EXECUTABLE=/path/to/venv/bin/python) with pytest; <what>
# names the option for the error message. A macro, so that the Python3_*
# results are visible to the caller.
macro(babe_kv_find_pytest what)
  find_package(Python3 3.9 COMPONENTS Interpreter REQUIRED)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import pytest"
    RESULT_VARIABLE babe_kv_pytest_missing OUTPUT_QUIET ERROR_QUIET)
  if(babe_kv_pytest_missing)
    message(FATAL_ERROR "${what}: pytest is not installed for ${Python3_EXECUTABLE}")
  endif()
endmacro()

# babe_kv_python_test_env(<out_var>): the ENVIRONMENT of a pytest run over
# the host C facade (tests/python, tests/crosscheck): BABE_KV_HOST_LIB and,
# in sanitizer builds, the sanitizer runtime. The interpreter is not
# instrumented, so the runtime must be loaded first (LD_PRELOAD, docs/abi.md
# "Sanitizers"); leak detection is off for the interpreter (Python does not
# free everything at exit).
function(babe_kv_python_test_env out_var)
  set(env
    "BABE_KV_HOST_LIB=$<TARGET_FILE:babe_kv_host>"
    "BABE_KV_VERSION=${PROJECT_VERSION}"
    "PYTHONDONTWRITEBYTECODE=1")
  set(san_lib "")
  if("address" IN_LIST BABE_KV_SANITIZE)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set(san_lib libasan.so)
    else()
      set(san_lib libclang_rt.asan-${CMAKE_SYSTEM_PROCESSOR}.so)
    endif()
  elseif("thread" IN_LIST BABE_KV_SANITIZE)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set(san_lib libtsan.so)
    else()
      set(san_lib libclang_rt.tsan-${CMAKE_SYSTEM_PROCESSOR}.so)
    endif()
  endif()
  if(san_lib)
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=${san_lib}
      OUTPUT_VARIABLE san_runtime OUTPUT_STRIP_TRAILING_WHITESPACE)
    # libstdc++ first as well: the instrumented library and the interpreter
    # must share one C++ runtime with the sanitizer's interceptors
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libstdc++.so
      OUTPUT_VARIABLE stdcxx OUTPUT_STRIP_TRAILING_WHITESPACE)
    list(APPEND env
      "LD_PRELOAD=${san_runtime} ${stdcxx}"
      "ASAN_OPTIONS=detect_leaks=0:abort_on_error=1"
      "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
  endif()
  set(${out_var} "${env}" PARENT_SCOPE)
endfunction()

add_subdirectory(unit)
add_subdirectory(numeric)
add_subdirectory(golden)
add_subdirectory(property)
add_subdirectory(state)
add_subdirectory(plugin)
add_subdirectory(abi)
add_subdirectory(conformance)
if(BABE_KV_PYTHON_TESTS)
  add_subdirectory(python)
endif()
if(BABE_KV_CROSSCHECK)
  add_subdirectory(crosscheck)
endif()
