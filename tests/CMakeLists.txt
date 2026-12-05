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
