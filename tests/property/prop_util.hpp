// Shared helpers of the property tests.
#pragma once

#include <gtest/gtest.h>

#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/property.hpp>

#include <iostream>
#include <string>

namespace babe::kv::testkit {

/// Runs a property; on failure the message carries the case seed, the
/// minimised ops and the reproducer. Returns the report for coverage checks.
inline property_report check_property(const property_spec& spec) {
  const property_report rep = run_kv_property(spec);
  EXPECT_TRUE(rep.ok) << env_description() << "\n" << rep.describe();
  std::cout << "[ property ] " << spec.name << ": " << rep.cases << " cases, "
            << rep.stats.describe() << '\n';
  return rep;
}

/// Coverage assertions only make sense with enough cases (a single-case
/// rerun via BABE_KV_PROP_ITERS=1 must not fail on them).
inline bool enough_cases(const property_report& rep) {
  return rep.ok && rep.cases >= 100;
}

}  // namespace babe::kv::testkit
