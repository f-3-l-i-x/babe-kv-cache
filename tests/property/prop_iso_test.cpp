// P-ISO (docs/plan.md 13.4): operations on sequence A change neither the
// bytes nor the metadata of what another sequence B can see. The kv_runner
// hashes, per sequence, position, shift and the K/V bytes of every layer of
// each cell the sequence can still see (not SWA-masked for its next token)
// before and after every single-sequence op (decode of A only, seq_rm,
// seq_add, seq_div of A, seq_cp into A) and compares them.
#include <gtest/gtest.h>

#include <babe_kv_testkit/property.hpp>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

property_spec iso_spec(const char* name) {
  property_spec spec;
  spec.name = name;
  spec.gen.n_ops = 80;
  spec.space.seq_max = 4;
  spec.space.kv_min = 12;
  spec.space.pct_types = 30;
  spec.space.pct_v_trans = 30;
  return spec;
}

TEST(PropISO, UnifiedSharedCells) {
  property_spec spec = iso_spec("PropISO_Unified");
  spec.space.pct_unified = 100;
  spec.gen.pct_shared = 50;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.isolation_checks, 0u);
    EXPECT_GT(rep.stats.shared_tokens, 0u);
  }
}

TEST(PropISO, OneStreamPerSequence) {
  property_spec spec = iso_spec("PropISO_Streams");
  spec.space.pct_unified = 0;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.isolation_checks, 0u);
    EXPECT_GT(rep.stats.stream_copies, 0u);
  }
}

}  // namespace
}  // namespace babe::kv::testkit
