# Crosscheck against llama.cpp, plan 13.8 item 1 (label "crosscheck", local
# only, not in CI): pytest compares babe's fp16 and q8_0 conversions (host C
# facade via ctypes) with libggml-base.so / libggml-cpu.so as shipped by
# llama-cpp-python (a binary build; nothing is built from llama.cpp).
# Registered only with BABE_KV_CROSSCHECK=ON. See README.md.
#
#   BABE_KV_GGML_LIB_DIR  directory with libggml-base.so and libggml-cpu.so;
#                         empty: the lib/ directory of the llama_cpp package
#                         of the interpreter, found at run time
# Without the libraries (or numpy) the tests report "skipped" (exit code 77).

babe_kv_find_pytest(BABE_KV_CROSSCHECK)

set(BABE_KV_GGML_LIB_DIR "" CACHE PATH
  "Crosscheck: directory with libggml-base.so and libggml-cpu.so (empty: llama-cpp-python's)")

babe_kv_python_test_env(babe_kv_xcheck_env)
if(BABE_KV_GGML_LIB_DIR)
  list(APPEND babe_kv_xcheck_env "BABE_KV_GGML_LIB_DIR=${BABE_KV_GGML_LIB_DIR}")
  set(babe_kv_xcheck_where "${BABE_KV_GGML_LIB_DIR}")
else()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -I -B -c
      "import sys; sys.path.insert(0, sys.argv[1]); import xcheck; print(xcheck.ggml_lib_dir() or '')"
      "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE babe_kv_xcheck_where OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(babe_kv_xcheck_where)
  message(STATUS "babe_kv: crosscheck against the ggml libraries in ${babe_kv_xcheck_where}")
else()
  message(WARNING "babe_kv: crosscheck: libggml-base.so / libggml-cpu.so not found "
    "(install llama-cpp-python or set BABE_KV_GGML_LIB_DIR); the tests will be skipped")
endif()

foreach(file IN ITEMS test_xcheck_fp16 test_xcheck_q8_0)
  add_test(NAME crosscheck.${file}
    COMMAND "${Python3_EXECUTABLE}" -m pytest -q -s -rs -p no:cacheprovider
            "${CMAKE_CURRENT_SOURCE_DIR}/${file}.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  set_tests_properties(crosscheck.${file} PROPERTIES
    LABELS crosscheck
    ENVIRONMENT "${babe_kv_xcheck_env}"
    SKIP_RETURN_CODE 77
    TIMEOUT 1800)
endforeach()
