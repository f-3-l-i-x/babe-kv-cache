// P-MB, metadata part (docs/plan.md 13.4): random op sequences against the
// shadow model. After every op (and every applied ubatch) the runner checks
// the invariants (V4), every cell, head, used count and seq_pos_min/max of
// the cache against the model, the visible (seq, pos) sets through the KQ
// mask, V1 (init_batch changes nothing), V2 (a throwing op changes nothing),
// V3 (can_seq_rm == seq_rm) and V5 (a pending shift blocks init_batch and
// state_write).
#include <gtest/gtest.h>

#include <babe_kv_testkit/property.hpp>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

property_spec mb_spec(const char* name) {
  property_spec spec;
  spec.name = name;
  spec.gen.n_ops = 80;
  return spec;
}

TEST(PropMB, UnifiedWithoutSwa) {
  property_spec spec = mb_spec("PropMB_Unified");
  spec.space.pct_unified = 100;
  spec.space.pct_swa = 0;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.shared_tokens, 0u);  // seq_cp prefixes and coupled batches
    EXPECT_GT(rep.stats.multi_ubatch, 0u);
    EXPECT_GT(rep.stats.partial_applies, 0u);
    EXPECT_GT(rep.stats.failed_prepare, 0u);
    EXPECT_GT(rep.stats.blocked_by_shift, 0u);  // V5
    EXPECT_GT(rep.stats.updates_applied, 0u);
    EXPECT_GT(rep.stats.unsupported, 0u);  // seq_add / seq_div on shared cells (S-21)
    EXPECT_GT(rep.stats.invalid_batch, 0u);
    EXPECT_GT(rep.stats.invalid_arg, 0u);
  }
}

TEST(PropMB, MultiStreamWithoutSwa) {
  property_spec spec = mb_spec("PropMB_MultiStream");
  spec.space.pct_unified = 0;
  spec.space.pct_swa = 0;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.multi_ubatch, 0u);
    EXPECT_GT(rep.stats.failed_prepare, 0u);
    EXPECT_GT(rep.stats.unsupported, 0u);  // partial seq_cp across streams (S-20)
    EXPECT_GT(rep.stats.invalid_batch, 0u);
  }
}

TEST(PropMB, SlidingWindow) {
  property_spec spec = mb_spec("PropMB_Swa");
  spec.space.pct_swa = 100;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.swa_evictions, 0u);  // reuse + I7 purge
    EXPECT_GT(rep.stats.shared_tokens, 0u);
  }
}

TEST(PropMB, RequireContiguous) {
  property_spec spec = mb_spec("PropMB_Contiguous");
  spec.space.pct_contiguous = 100;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.failed_prepare, 0u);
  }
}

TEST(PropMB, AnyConfiguration) {
  property_spec spec = mb_spec("PropMB_Any");
  spec.space.kv_min = 1;
  spec.space.kv_max = 64;
  spec.gen.n_ops = 120;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.decode_ok, 0u);
    EXPECT_GT(rep.stats.seq_ops_ok, 0u);
  }
}

}  // namespace
}  // namespace babe::kv::testkit
