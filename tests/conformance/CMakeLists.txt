# Conformance suite (label "conformance", docs/plan.md 13.5): the checks of
# tools/conformance (babe_kv_conformance) for the built-in kv, the in-process
# C ABI, the dlopen loopback and c_minimal_kv.

babe_kv_add_test(babe_kv_conformance_tests
  LABEL conformance
  SOURCES conformance_test.cpp
  LINK_LIBRARIES babe_kv_conformance ${CMAKE_DL_LIBS})
target_include_directories(babe_kv_conformance_tests PRIVATE
  "${PROJECT_SOURCE_DIR}/plugins/loopback")
add_dependencies(babe_kv_conformance_tests babe_kv_loopback babe_kv_c_minimal_kv)
target_compile_definitions(babe_kv_conformance_tests PRIVATE
  BABE_KV_LOOPBACK_PLUGIN="$<TARGET_FILE:babe_kv_loopback>"
  BABE_KV_C_MINIMAL_PLUGIN="$<TARGET_FILE:babe_kv_c_minimal_kv>")

# The tool on the same targets (exit code 0 = no failure).
add_test(NAME ConformanceTool.builtin_and_plugins
  COMMAND babe-kv-conformance --quiet kv kv_iswa recurrent hybrid $<TARGET_FILE:babe_kv_loopback>
          $<TARGET_FILE:babe_kv_c_minimal_kv>)
set_tests_properties(ConformanceTool.builtin_and_plugins PROPERTIES LABELS conformance)
add_test(NAME ConformanceTool.unknown_target_is_an_error
  COMMAND babe-kv-conformance --quiet no_such_memory)
set_tests_properties(ConformanceTool.unknown_target_is_an_error PROPERTIES
  LABELS conformance WILL_FAIL TRUE)

# babe-kv-inspect: plugin metadata and the spec classification / selection
add_test(NAME InspectTool.PluginsAndSelection
  COMMAND babe-kv-inspect --quiet --plugin $<TARGET_FILE:babe_kv_c_minimal_kv>
          --layers 2*attn_full --heads 2 --head-dim 32 --unified --n-seq-max 2
          --type-k f32 --type-v f32)
set_tests_properties(InspectTool.PluginsAndSelection PROPERTIES
  LABELS conformance
  PASS_REGULAR_EXPRESSION "babe.c_minimal_kv: ABI 1.0.*capabilities +attn_full\\|seq_cp\\|unified.*class +attention.*selection +kv \\(builtin default\\).*babe.c_minimal_kv: supported")
add_test(NAME InspectTool.HybridSelection
  COMMAND babe-kv-inspect --quiet --model hybrid)
set_tests_properties(InspectTool.HybridSelection PROPERTIES
  LABELS conformance
  PASS_REGULAR_EXPRESSION "class +hybrid.*selection +hybrid \\(builtin default\\).*recurrent: rejected")
add_test(NAME InspectTool.RejectionReasons
  COMMAND babe-kv-inspect --quiet --plugin $<TARGET_FILE:babe_kv_c_minimal_kv> --model iswa)
set_tests_properties(InspectTool.RejectionReasons PROPERTIES
  LABELS conformance
  PASS_REGULAR_EXPRESSION "class +attention_swa.*babe.c_minimal_kv: rejected: missing capabilities attn_swa")
# babe-kv-inspect --state: the golden state file G-17 (envelope check and header)
add_test(NAME InspectTool.StateFile
  COMMAND babe-kv-inspect --quiet --state "${PROJECT_SOURCE_DIR}/tests/data/state_v1.bin")
set_tests_properties(InspectTool.StateFile PROPERTIES
  LABELS conformance
  PASS_REGULAR_EXPRESSION "payload 316 B, CRC-32 0x[0-9a-f]+ \\(ok\\).*format +babe.kv.1.*K / V +f16 / f32.*content +whole memory")
add_test(NAME InspectTool.DamagedStateFile
  COMMAND babe-kv-inspect --quiet --state "${PROJECT_SOURCE_DIR}/tests/data/g12_attention.bin")
set_tests_properties(InspectTool.DamagedStateFile PROPERTIES
  LABELS conformance WILL_FAIL TRUE)
# the golden state file of the recurrent memory (G-17, "babe.recurrent.1")
add_test(NAME InspectTool.RecurrentStateFile
  COMMAND babe-kv-inspect --quiet --state "${PROJECT_SOURCE_DIR}/tests/data/state_v1_recurrent.bin")
set_tests_properties(InspectTool.RecurrentStateFile PROPERTIES
  LABELS conformance
  PASS_REGULAR_EXPRESSION "payload 200 B, CRC-32 0x[0-9a-f]+ \\(ok\\).*format +babe.recurrent.1.*memory kind +recurrent.*content +whole memory")
# the golden state file of the hybrid memory (G-17, "babe.hybrid.1")
add_test(NAME InspectTool.HybridStateFile
  COMMAND babe-kv-inspect --quiet --state "${PROJECT_SOURCE_DIR}/tests/data/state_v1_hybrid.bin")
set_tests_properties(InspectTool.HybridStateFile PROPERTIES
  LABELS conformance
  PASS_REGULAR_EXPRESSION "payload 792 B, CRC-32 0x[0-9a-f]+ \\(ok\\).*format +babe.hybrid.1.*memory kind +hybrid.*content +whole memory")
