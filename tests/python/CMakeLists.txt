# Python tests (label "python", docs/plan.md 13.8): pytest over the host C
# facade (libbabe_kv_host.so) via ctypes. Registered only with
# BABE_KV_PYTHON_TESTS=ON; the interpreter is found with find_package(Python3)
# (hint: -DPython3_EXECUTABLE=/path/to/venv/bin/python). numpy-based tests
# skip themselves without numpy.
#
# Sanitizer builds: the interpreter is not instrumented, so the sanitizer
# runtime must be loaded first (LD_PRELOAD, docs/abi.md "Sanitizers").
# Leak detection is off for the interpreter (Python does not free everything
# at exit).

find_package(Python3 3.9 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import pytest"
  RESULT_VARIABLE babe_kv_pytest_missing OUTPUT_QUIET ERROR_QUIET)
if(babe_kv_pytest_missing)
  message(FATAL_ERROR "BABE_KV_PYTHON_TESTS: pytest is not installed for ${Python3_EXECUTABLE}")
endif()

set(babe_kv_python_env
  "BABE_KV_HOST_LIB=$<TARGET_FILE:babe_kv_host>"
  "BABE_KV_LOOPBACK_PLUGIN=$<TARGET_FILE:babe_kv_loopback>"
  "BABE_KV_C_MINIMAL_PLUGIN=$<TARGET_FILE:babe_kv_c_minimal_kv>"
  "PYTHONDONTWRITEBYTECODE=1")

if(BABE_KV_SANITIZE)
  set(babe_kv_san_runtime "")
  if("address" IN_LIST BABE_KV_SANITIZE)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set(babe_kv_san_lib libasan.so)
    else()
      set(babe_kv_san_lib libclang_rt.asan-${CMAKE_SYSTEM_PROCESSOR}.so)
    endif()
  elseif("thread" IN_LIST BABE_KV_SANITIZE)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set(babe_kv_san_lib libtsan.so)
    else()
      set(babe_kv_san_lib libclang_rt.tsan-${CMAKE_SYSTEM_PROCESSOR}.so)
    endif()
  endif()
  if(babe_kv_san_lib)
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=${babe_kv_san_lib}
      OUTPUT_VARIABLE babe_kv_san_runtime OUTPUT_STRIP_TRAILING_WHITESPACE)
    # libstdc++ first as well: the instrumented library and the interpreter
    # must share one C++ runtime with the sanitizer's interceptors
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libstdc++.so
      OUTPUT_VARIABLE babe_kv_stdcxx OUTPUT_STRIP_TRAILING_WHITESPACE)
    list(APPEND babe_kv_python_env
      "LD_PRELOAD=${babe_kv_san_runtime} ${babe_kv_stdcxx}"
      "ASAN_OPTIONS=detect_leaks=0:abort_on_error=1"
      "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
  endif()
endif()

foreach(file IN ITEMS test_layout test_fp16 test_q8_0 test_attention test_facade test_state
                     test_shift test_iswa test_recurrent test_hybrid)
  add_test(NAME python.${file}
    COMMAND "${Python3_EXECUTABLE}" -m pytest -q -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/${file}.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(python.${file} PROPERTIES
    LABELS python
    ENVIRONMENT "${babe_kv_python_env}")
endforeach()
