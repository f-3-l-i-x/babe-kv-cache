// P-MB (docs/plan.md 13.4): random op sequences against the shadow model.
// After every op (and every applied ubatch) the runner checks the invariants
// (V4), every cell, head, used count and seq_pos_min/max of the cache against
// the model, the visible (seq, pos) sets through the KQ mask, V1 (init_batch
// changes nothing), V2 (a throwing op changes nothing), V3 (can_seq_rm ==
// seq_rm) and V5 (a pending shift blocks init_batch and state_write).
// Data part (M5): every token's K/V rows h(payload) are written through
// cpy_k / cpy_v and the bytes of every cell (also freed ones) are compared
// with the model through the tensors and through get_k / get_v, after every
// ubatch and every op (seq_rm, seq_cp within and across streams, seq_keep,
// seq_add, clear, ...). P-ISO is checked on every single-sequence op.
#include <gtest/gtest.h>

#include <babe_kv_testkit/property.hpp>

#include <cstdint>
#include <vector>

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

TEST(PropMB, DataAllTypesAndLayouts) {
  property_spec spec = mb_spec("PropMB_Data");
  spec.space.pct_types = 100;
  spec.space.pct_v_trans = 40;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.data_checks, 0u);
    EXPECT_GT(rep.stats.stream_copies, 0u);  // immediate copies across streams
    EXPECT_GT(rep.stats.isolation_checks, 0u);
    EXPECT_GT(rep.stats.swa_evictions, 0u);
  }
}

TEST(PropMB, DataMultiStreamCopies) {
  property_spec spec = mb_spec("PropMB_DataStreams");
  spec.space.pct_unified = 0;
  spec.space.seq_max = 3;
  spec.space.pct_types = 50;
  spec.space.pct_v_trans = 30;
  spec.gen.w_cp = 16;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.stream_copies, 0u);
    EXPECT_GT(rep.stats.isolation_checks, 0u);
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

// Regression: once a sequence reached max_pos (seq_add with shift =
// max_pos, S-28), the generator overflowed signed position arithmetic
// (undefined behaviour; the asan-ubsan build aborted). These cases of
// PropMB_Unified reach that state; the generator now saturates at
// max_pos + 1, an invalid position on purpose, and the cases pass.
TEST(PropMB, GeneratorSaturatesPositionsBeyondMaxPos) {
  property_spec spec = mb_spec("PropMB_Unified");  // the same cases as UnifiedWithoutSwa
  spec.space.pct_unified = 100;
  spec.space.pct_swa = 0;
  spec.seed = 0x5eed5f5fULL;
  spec.n_cases = 4;
  bool saturated = false;
  for (uint32_t i = 0; i < spec.n_cases; ++i) {
    kv_case_config cfg;
    std::vector<op> ops;
    make_case(spec, spec.seed + i, cfg, ops);
    for (const op& o : ops) {
      for (const token& t : o.tokens) {
        saturated = saturated || t.pos == max_pos + 1;
      }
    }
  }
  EXPECT_TRUE(saturated) << "the cases no longer reach max_pos; pick other seeds";
  check_property(spec);
}

}  // namespace
}  // namespace babe::kv::testkit
