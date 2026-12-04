// P-STATE (docs/plan.md 13.4) as model-based property: random op sequences
// with state roundtrips (whole memory and single sequences, also into another
// sequence, with state_partial_only, with truncated or damaged blobs) and
// checkpoints (save into slots, restore later into the same or another
// sequence) through the host envelope (save_state / load_state). The runner
// predicts every outcome with the shadow model (exact placement of restored
// cells, the K/V bytes they carry, no_slot, state_mismatch, V5 refusals),
// checks saved_state_size / state_size, that a refused save writes nothing,
// and that every refused load leaves state_digest unchanged (S-44). V1 is
// checked byte-identically through state_write after every failed_prepare.
#include <gtest/gtest.h>

#include <babe_kv_testkit/property.hpp>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

property_spec state_spec(const char* name) {
  property_spec spec;
  spec.name = name;
  spec.gen.n_ops = 80;
  spec.gen.w_state = 6;
  spec.gen.w_ckpt = 6;
  return spec;
}

TEST(PropState, UnifiedAndMultiStream) {
  property_spec spec = state_spec("PropState_Any");
  spec.space.pct_swa = 0;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.state_saves, 0u);
    EXPECT_GT(rep.stats.state_loads, 0u);
    EXPECT_GT(rep.stats.state_load_errors, 0u);  // no_slot, mismatch, corrupt blobs
    EXPECT_GT(rep.stats.blocked_by_shift, 0u);   // V5 also refuses saves
    EXPECT_GT(rep.stats.isolation_checks, 0u);
  }
}

TEST(PropState, AllTypesAndLayouts) {
  property_spec spec = state_spec("PropState_Data");
  spec.space.pct_types = 100;
  spec.space.pct_v_trans = 40;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.state_loads, 0u);
    EXPECT_GT(rep.stats.data_checks, 0u);
  }
}

TEST(PropState, SlidingWindow) {
  // sequence states keep only the window of their last position; restoring
  // can reuse masked cells of other sequences (eviction, I7 purge)
  property_spec spec = state_spec("PropState_Swa");
  spec.space.pct_swa = 100;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.state_loads, 0u);
    EXPECT_GT(rep.stats.swa_evictions, 0u);
  }
}

}  // namespace
}  // namespace babe::kv::testkit
