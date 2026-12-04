// Property-test driver (docs/plan.md 13.4): runs many generated cases,
// shrinks the first failure and reports seed, configuration, the minimised
// ops and a C++ reproducer.
//
// Case i of a run uses seed BABE_KV_SEED + i; the configuration and the ops
// are derived from that seed and the property name only, so
// BABE_KV_SEED=<case seed> BABE_KV_PROP_ITERS=1 replays a single case.
#pragma once

#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/op_generator.hpp>
#include <babe_kv_testkit/rng.hpp>
#include <babe_kv_testkit/shrinker.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace babe::kv::testkit {

struct property_spec {
  std::string name;                                 // salt of the seeds, test name
  config_space space;                               // used unless make_config is set
  std::function<kv_case_config(rng&)> make_config;  // optional fixed family
  gen_options gen;
  uint32_t n_cases = 0;  // 0 = env_iters()
  uint64_t seed = 0;     // 0 = env_seed()
  run_options run;
  bool shrink = true;
};

struct property_report {
  bool ok = true;
  uint32_t cases = 0;  // cases run (up to and including the failing one)
  run_stats stats;     // summed over the passing cases
  // first failure
  uint32_t case_index = 0;
  uint64_t case_seed = 0;
  kv_case_config cfg;
  std::vector<op> ops;
  run_result failure;
  shrink_result shrunk;
  std::string reproducer;

  /// Message for a failed property: seed and rerun hint, configuration,
  /// failing check, minimised ops and the reproducer.
  [[nodiscard]] std::string describe() const;
};

/// The configuration and ops of case `index` (exactly what run_kv_property
/// runs).
void make_case(const property_spec& spec, uint64_t case_seed, kv_case_config& cfg,
               std::vector<op>& ops);

[[nodiscard]] property_report run_kv_property(const property_spec& spec);

}  // namespace babe::kv::testkit
