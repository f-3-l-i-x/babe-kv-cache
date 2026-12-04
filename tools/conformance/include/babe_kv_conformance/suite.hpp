// Conformance suite (docs/plan.md 13.5): checks C-01..C-15 that every memory
// implementation must pass, whatever its origin (built-in, in-process
// through the C ABI, a dlopen plugin). The checks use only the public
// memory_i interface and the memory_factory of the target; a check whose
// capability or configuration the target does not support is skipped with
// the reason.
//
// Used by the parameterized GoogleTest suite (tests/conformance, label
// "conformance") and by the tool babe-kv-conformance. The suite itself has
// no test-framework dependency: a check reports pass, fail (with every
// failed expectation) or skip.
//
// Configurations: a small transformer (2 layers, 2 KV heads of 8, RoPE) with
// f32 K/V, tried as one unified stream and as one stream per sequence;
// C-08 uses babe_kv_ref::toy_transformer (2 layers, 2 KV heads of 32), C-15
// the same model with one layer. A target that does not take the
// transformer but an iSWA model (memory class attention_swa, e.g. kv_iswa)
// gets the same models with a standard sliding window on layer 1 (window 4;
// 8 for the toy models, and C-15 keeps two layers); the checks then expect
// the per-variant results of plan 13.5 (C-02 kv_iswa, C-09 failed_compute
// without get_can_shift) and the window rules of plan section 7. A target
// that takes a model of two recurrent layers instead (memory class
// recurrent) runs one configuration with the recurrent expectations of plan
// section 8 (docs/semantics.md S-72): C-08 and C-15 use
// babe_kv_ref::toy_recurrent, C-13 a model of one state per sequence, and
// the probe of a sequence is its sequence state. A target that takes the
// hybrid model instead (memory class hybrid: attention, recurrent,
// attention, recurrent) runs both stream layouts with the hybrid
// expectations of plan section 9 (docs/semantics.md S-84): C-08 and C-15 use
// babe_kv_ref::toy_hybrid, C-13 a model of the attention cells and one state
// per sequence, and the probe of a sequence is its sequence state.
//
//   C-01 fresh memory                 C-08 equivalence oracle (toy model)
//   C-02 positions after n tokens     C-09 seq_add / K-shift capabilities
//   C-03 full seq_rm and clear        C-10 state roundtrip (host envelope)
//   C-04 V1 (digest, state_write)     C-11 breakdown == estimate_bytes
//   C-05 V2 / V3                      C-12 isolation of sequences
//   C-06 invalid sequence ids         C-13 200 model-based operations
//   C-07 seq_keep (stream scope)      C-14 V5 pending shift
//                                     C-15 engine policies (babe_kv_policies)
// C-08 also checks the built-in K-shift (rope_shift_fn) against the oracle;
// C-15 is a babe extension of the plan's list (docs/semantics.md S-50).
#pragma once

#include <babe_kv/registry.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace babe::kv::conformance {

enum class verdict : uint32_t {
  pass,
  fail,
  skip,
};

[[nodiscard]] std::string_view to_string(verdict v) noexcept;

/// An implementation under test.
struct target {
  std::string label;    // e.g. "kv (builtin)", "babe.loopback.kv (dlopen)"
  factory_ptr factory;  // create, supports and caps of the implementation
};

struct check_info {
  std::string id;     // "C-01"
  std::string title;  // "fresh memory"
};

struct check_result {
  std::string id;
  std::string title;
  verdict result = verdict::pass;
  std::vector<std::string> failures;  // failed expectations (result == fail)
  std::string skip_reason;            // result == skip
  std::vector<std::string> notes;     // e.g. parts skipped for a missing capability
};

/// All checks in id order (C-01 .. C-15).
[[nodiscard]] const std::vector<check_info>& checks();

/// Runs one check; an unknown id is a failure. Never throws: an unexpected
/// exception of the implementation is a failure with its message.
[[nodiscard]] check_result run_check(std::string_view id, const target& t);

/// Runs every check whose id starts with `filter` (all for an empty filter).
[[nodiscard]] std::vector<check_result> run_all(const target& t, std::string_view filter = {});

/// Number of model-based operations of C-13 (default 200;
/// BABE_KV_CONFORMANCE_OPS overrides it, e.g. for nightly runs).
[[nodiscard]] uint32_t model_ops();

}  // namespace babe::kv::conformance
