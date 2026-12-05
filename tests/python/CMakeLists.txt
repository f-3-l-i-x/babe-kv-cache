# Python tests (label "python", docs/plan.md 13.8): pytest over the host C
# facade (libbabe_kv_host.so) via ctypes. Registered only with
# BABE_KV_PYTHON_TESTS=ON; the interpreter is found with find_package(Python3)
# (hint: -DPython3_EXECUTABLE=/path/to/venv/bin/python). numpy-based tests
# skip themselves without numpy.
#
# Sanitizer builds: see babe_kv_python_test_env in tests/CMakeLists.txt.

babe_kv_find_pytest(BABE_KV_PYTHON_TESTS)
babe_kv_python_test_env(babe_kv_python_env)
list(APPEND babe_kv_python_env
  "BABE_KV_LOOPBACK_PLUGIN=$<TARGET_FILE:babe_kv_loopback>"
  "BABE_KV_C_MINIMAL_PLUGIN=$<TARGET_FILE:babe_kv_c_minimal_kv>")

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
