// Model-based properties of kv_iswa (docs/plan.md 13.4): every op sequence
// runs against a kv_cache_iswa and the shadow_iswa model (run_iswa_case), which
// compares both children cell by cell (positions, sequences, shifts, heads,
// K/V bytes, masks of a full and a sliding-window layer through the
// composite context) after every op and every ubatch.
//
//   P-ATOM (composite)  every failed_prepare and every refused sequence
//                       operation leaves state_digest unchanged, also when
//                       only one child refuses (seq_add / seq_div on a cell
//                       that is shared in the base child but already evicted
//                       from the SWA child); contexts are refused after any
//                       change (L1) or a re-initialised allocator (L2).
//   P-SWA-1             SWA reuse never takes a cell that an owner can still
//                       see, and with an engine's use of the memory (a
//                       sequence is continued only if can_continue_at holds)
//                       the SWA layers see exactly what a full cache with the
//                       window would show.
//   P-SWA-ATOM          init_batch without apply (and partly applied
//                       contexts) leaves state_digest unchanged, also when the
//                       SWA child reuses cells and its slots are scattered.
//   P-STATE (kv_iswa)   state roundtrips and checkpoints through the host
//                       envelope: both sections, state_partial_only (SWA
//                       section only, base truncated behind the restored
//                       position), refused loads change neither child.
#include <gtest/gtest.h>

#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/op_generator.hpp>
#include <babe_kv_testkit/property.hpp>
#include <babe_kv_testkit/shadow_iswa.hpp>
#include <babe_kv_testkit/shrinker.hpp>

#include <cstdint>
#include <string>
#include <vector>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

property_spec iswa_spec(const char* name) {
  property_spec spec;
  spec.name = name;
  spec.space.pct_iswa = 100;
  spec.space.pct_swa_full = 25;
  spec.space.kv_max = 32;
  spec.gen.n_ops = 80;
  return spec;
}

TEST(PropIswa, AtomCompositeFailuresChangeNoChild) {
  property_spec spec = iswa_spec("PropIswa_Atom");
  spec.gen.pct_invalid = 20;
  spec.gen.pct_shared = 60;
  spec.gen.w_rm = 8;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.failed_prepare, 0u);
    EXPECT_GT(rep.stats.blocked_by_shift, 0u);
    EXPECT_GT(rep.stats.invalid_batch, 0u);
    EXPECT_GT(rep.stats.invalid_arg, 0u);
    EXPECT_GT(rep.stats.unsupported, 0u);
    EXPECT_GT(rep.stats.child_only_errors, 0u);  // refused by one child only
    EXPECT_GT(rep.stats.stale_refused, 0u);      // L1 / L2
    EXPECT_GT(rep.stats.updates_applied, 0u);    // swa_full: the children shift
  }
}

TEST(PropIswa, SwaReuseKeepsTheWindow) {
  property_spec spec = iswa_spec("PropIswa_Window");
  spec.gen.swa_engine = true;
  spec.gen.w_add = 0;
  spec.gen.w_div = 0;
  spec.gen.w_update = 0;
  spec.gen.pct_invalid = 2;
  spec.run.check_window = true;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.swa_evictions, 0u);
    EXPECT_GT(rep.stats.window_checks, 0u);
    EXPECT_GT(rep.stats.shared_tokens, 0u);
    EXPECT_GT(rep.stats.multi_ubatch, 0u);
  }
}

TEST(PropIswa, PreparingChangesNothing) {
  // P-SWA-ATOM: many dropped and partly applied contexts in small caches
  property_spec spec = iswa_spec("PropIswa_Prepare");
  spec.space.kv_max = 20;
  spec.space.pct_contiguous = 0;
  spec.gen.w_decode = 60;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.partial_applies, 0u);
    EXPECT_GT(rep.stats.swa_scattered, 0u);
    EXPECT_GT(rep.stats.swa_evictions, 0u);
    EXPECT_GT(rep.stats.stale_refused, 0u);
  }
}

TEST(PropIswa, AllTypesAndLayouts) {
  property_spec spec = iswa_spec("PropIswa_Data");
  spec.space.pct_types = 100;
  spec.space.pct_v_trans = 40;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.data_checks, 0u);
    EXPECT_GT(rep.stats.ubatches_applied, 0u);
  }
}

TEST(PropIswa, StateRoundtripsAndCheckpoints) {
  property_spec spec = iswa_spec("PropIswa_State");
  spec.gen.w_state = 6;
  spec.gen.w_ckpt = 6;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.state_saves, 0u);
    EXPECT_GT(rep.stats.state_loads, 0u);
    EXPECT_GT(rep.stats.state_load_errors, 0u);
    EXPECT_GT(rep.stats.partial_reads, 0u);
    EXPECT_GT(rep.stats.base_truncations, 0u);
  }
}

// --- the harness itself --------------------------------------------------------

// Every iSWA fault of the model must be found (otherwise the checks above
// would be vacuous), and the shrinker must reduce the failing case.
TEST(PropIswaHarness, OracleFaultsAreDetected) {
  struct fault_case {
    shadow_fault fault;
    const char* name;
    uint32_t w_state;
  };
  const std::vector<fault_case> faults{
      {shadow_fault::iswa_base_positions, "iswa_base_positions", 0},
      {shadow_fault::iswa_no_truncate, "iswa_no_truncate", 8},
      {shadow_fault::iswa_no_precheck, "iswa_no_precheck", 0},
      {shadow_fault::no_swa_purge, "no_swa_purge", 0},
  };
  for (const fault_case& f : faults) {
    SCOPED_TRACE(f.name);
    property_spec spec = iswa_spec("PropIswaHarness");
    spec.n_cases = 200;
    spec.seed = 1;
    spec.gen.pct_invalid = 20;
    spec.gen.pct_shared = 60;
    spec.gen.w_ckpt = f.w_state;
    spec.run.fault = f.fault;
    const property_report rep = run_kv_property(spec);
    ASSERT_FALSE(rep.ok) << "the fault was not detected";
    EXPECT_LE(rep.shrunk.ops.size(), rep.ops.size());
    EXPECT_NE(rep.reproducer.find("cfg.iswa = true;"), std::string::npos);
  }
}

// The reproducer of a shrunk iSWA case replays it: the printed configuration
// rebuilds the composite.
TEST(PropIswaHarness, ReproducerConfigRoundtrips) {
  kv_case_config cfg;
  cfg.iswa = true;
  cfg.swa = swa_type::chunked;
  cfg.n_swa = 3;
  cfg.n_layer = 3;
  cfg.swa_full = true;
  const std::string code = cfg.to_cpp("cfg");
  EXPECT_NE(code.find("cfg.iswa = true;"), std::string::npos);
  EXPECT_NE(code.find("cfg.swa_full = true;"), std::string::npos);
  EXPECT_NE(cfg.describe().find("iswa=true"), std::string::npos);
  // children: base without window, swa with the full size
  EXPECT_EQ(cfg.iswa_child(false).swa, swa_type::none);
  EXPECT_EQ(cfg.iswa_child(true).kv_size, cfg.kv_size);
  const std::vector<op> ops{op::decode({{0, {0}, true}, {1, {0}, true}})};
  EXPECT_TRUE(run_kv_case(cfg, ops).ok);
}

}  // namespace
}  // namespace babe::kv::testkit
