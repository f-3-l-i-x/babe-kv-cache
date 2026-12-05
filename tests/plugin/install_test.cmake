# PL-13 (docs/plan.md 13.6): installs the build tree into a temporary prefix,
# builds examples/plugin_example against it with find_package(babe_kv) and
# babe_kv_add_plugin(), and runs the example host, which loads the example
# plugin from its explicit path. Release check (M11): builds examples/ as a
# minimal consumer (find_package(babe_kv 0.1 REQUIRED)), which compiles every
# installed header on its own, and runs its programs (the C++ API with
# babe_kv_policies, the C facade over libbabe_kv_host.so).
#
#   cmake -DBUILD_DIR=<build> -DSOURCE_DIR=<repo> -DWORK_DIR=<tmp>
#         -DGENERATOR=<gen> -DCC=<c compiler> -DCXX=<c++ compiler>
#         -DBUILD_TYPE=<type> -DNM=<nm> -P install_test.cmake
foreach(v BUILD_DIR SOURCE_DIR WORK_DIR GENERATOR CXX CC NM)
  if(NOT ${v})
    message(FATAL_ERROR "install_test.cmake: ${v} is required")
  endif()
endforeach()

function(run)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "failed (${rc}): ${ARGN}\n${out}\n${err}")
  endif()
  set(last_output "${out}" PARENT_SCOPE)
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
set(prefix "${WORK_DIR}/prefix")
set(build "${WORK_DIR}/build")
run("${CMAKE_COMMAND}" --install "${BUILD_DIR}" --prefix "${prefix}")
foreach(f include/babe_kv/c/babe_kv_host.h include/babe_kv/plugin_sdk.hpp
          lib/cmake/babe_kv/babe_kvConfig.cmake lib/cmake/babe_kv/BabeKvPlugin.cmake
          include/babe_kv/version.hpp include/babe_kv/export.h
          lib/cmake/babe_kv/babe_kvConfigVersion.cmake
          share/doc/babe_kv/LICENSE share/doc/babe_kv/NOTICE share/doc/babe_kv/CHANGELOG.md
          bin/babe-kv-inspect bin/babe-kv-conformance)
  if(NOT EXISTS "${prefix}/${f}")
    message(FATAL_ERROR "not installed: ${f}")
  endif()
endforeach()
run("${CMAKE_COMMAND}" -S "${SOURCE_DIR}/examples/plugin_example" -B "${build}"
    -G "${GENERATOR}" "-DCMAKE_PREFIX_PATH=${prefix}" "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    "-DCMAKE_C_COMPILER=${CC}" "-DCMAKE_CXX_COMPILER=${CXX}")
run("${CMAKE_COMMAND}" --build "${build}")
run("${build}/example_host" "${build}/acme_ring_kv.so")
message(STATUS "${last_output}")
if(NOT last_output MATCHES "acme.ring_kv \\(arch binding\\)")
  message(FATAL_ERROR "the example plugin was not selected through its binding:\n${last_output}")
endif()
run("${CMAKE_COMMAND}" -DNM=${NM} "-DLIB=${build}/acme_ring_kv.so"
    -P "${SOURCE_DIR}/tests/plugin/check_exports.cmake")
# the installed tools work on the example plugin
run("${prefix}/bin/babe-kv-conformance" --quiet --check C-0 "${build}/acme_ring_kv.so")
# examples/ as a consumer of the installed package
run("${CMAKE_COMMAND}" -S "${SOURCE_DIR}/examples" -B "${WORK_DIR}/consumer"
    -G "${GENERATOR}" "-DCMAKE_PREFIX_PATH=${prefix}" "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
    "-DCMAKE_C_COMPILER=${CC}" "-DCMAKE_CXX_COMPILER=${CXX}")
run("${CMAKE_COMMAND}" --build "${WORK_DIR}/consumer")
run("${WORK_DIR}/consumer/running_example")
if(NOT last_output MATCHES "state digest unchanged")
  message(FATAL_ERROR "running_example:\n${last_output}")
endif()
run("${WORK_DIR}/consumer/c_host_example")
if(NOT last_output MATCHES "all memories ok")
  message(FATAL_ERROR "c_host_example:\n${last_output}")
endif()
file(REMOVE_RECURSE "${WORK_DIR}")
