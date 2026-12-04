// P-RING (docs/plan.md 13.4): small caches (8-32 cells), long conversations
// with periodic removal of the oldest positions and context shifts. The
// runner checks every placement against the reference ring search of the
// shadow model (head, "head > used + 2n -> start at 0", ring order, first
// non-wrapping block with require_contiguous), that no cell is handed out
// twice, and that without SWA and contiguity a batch fails exactly when a
// stream has fewer free cells than tokens for it (full <=> used == kv_size
// for single tokens).
#include <gtest/gtest.h>

#include <babe_kv_testkit/property.hpp>
#include <babe_kv_testkit/rng.hpp>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

property_spec ring_spec(const char* name, bool contiguous, bool swa) {
  property_spec spec;
  spec.name = name;
  spec.gen.ring = true;
  spec.gen.n_ops = 200;
  spec.make_config = [contiguous, swa](rng& r) {
    kv_case_config c;
    c.kv_size = static_cast<uint32_t>(r.range(8, 32));
    c.n_seq_max = 1 + r.below(2);
    c.unified = r.percent(50);
    c.n_ubatch = 1 + r.below(8);
    c.require_contiguous = contiguous;
    c.rope = true;
    if (swa) {
      c.swa = swa_type::standard;
      c.n_swa = 1 + r.below(6);
    }
    return c;
  };
  return spec;
}

// The head jumps back to the lowest freed cell after seq_rm / seq_keep, but
// seq_add sets it to the first cell it freed (or 0), so free cells can lie
// below the head and placements wrap around the end of the ring.
TEST(PropRing, NonContiguous) {
  const property_report rep = check_property(ring_spec("PropRing_NonContiguous", false, false));
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.ring_wraps, 0u);
    EXPECT_GT(rep.stats.cache_full, 0u);
    EXPECT_GT(rep.stats.failed_prepare, 0u);
    EXPECT_GT(rep.stats.decode_ok, 0u);
  }
}

// With require_contiguous a block can skip holes that are too small, so the
// search restarts below the head (in ring order) to find a block.

TEST(PropRing, Contiguous) {
  const property_report rep = check_property(ring_spec("PropRing_Contiguous", true, false));
  if (enough_cases(rep)) {
    EXPECT_EQ(rep.stats.ring_wraps, 0u);  // a block never wraps
    EXPECT_GT(rep.stats.head_restarts, 0u);
    EXPECT_GT(rep.stats.failed_prepare, 0u);
  }
}

// SWA reuse and the I7 purge free cells behind the head without moving it:
// placements wrap around the end of the ring.
TEST(PropRing, SlidingWindow) {
  const property_report rep = check_property(ring_spec("PropRing_Swa", false, true));
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.swa_evictions, 0u);
    EXPECT_GT(rep.stats.ring_wraps, 0u);
  }
}

}  // namespace
}  // namespace babe::kv::testkit
