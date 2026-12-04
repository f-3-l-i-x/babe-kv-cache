// P-ATOM for kv (docs/plan.md 13.4): every failed_prepare and every throwing
// sequence operation leaves state_digest unchanged; the composite dry run
// check_seq_op predicts the outcome of every seq_cp / seq_keep / seq_add /
// seq_div. The generator is biased towards failures here: full caches, long
// batches, invalid ids and positions, partial copies across streams and
// seq_add on shared cells.
#include <gtest/gtest.h>

#include <babe_kv_testkit/property.hpp>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

TEST(PropAtom, FailuresLeaveTheDigestUnchanged) {
  property_spec spec;
  spec.name = "PropAtom_Kv";
  spec.space.kv_max = 24;
  spec.gen.n_ops = 80;
  spec.gen.pct_invalid = 30;
  spec.gen.w_decode = 50;
  spec.gen.w_rm = 8;
  spec.gen.pct_shared = 60;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.failed_prepare, 0u);
    EXPECT_GT(rep.stats.blocked_by_shift, 0u);
    EXPECT_GT(rep.stats.invalid_batch, 0u);
    EXPECT_GT(rep.stats.invalid_arg, 0u);
    EXPECT_GT(rep.stats.unsupported, 0u);
  }
}

}  // namespace
}  // namespace babe::kv::testkit
