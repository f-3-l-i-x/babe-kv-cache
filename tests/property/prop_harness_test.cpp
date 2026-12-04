// Mutation tests of the property harness: with a deliberately wrong oracle
// (shadow_fault) the properties must fail, and the shrinker must reduce the
// failure to a few ops with a reproducer. This guards against vacuous
// checks.
#include <gtest/gtest.h>

#include <babe_kv_testkit/property.hpp>
#include <babe_kv_testkit/rng.hpp>

#include <ostream>
#include <string>

namespace babe::kv::testkit {
namespace {

struct fault_case {
  shadow_fault fault;
  const char* name;
  bool unified;
  bool swa;
  bool state;  // generate state roundtrips and checkpoints
};

// Readable parameter in test listings (gtest would print the raw bytes).
void PrintTo(const fault_case& c, std::ostream* os) {
  *os << c.name;
}

class PropHarness : public ::testing::TestWithParam<fault_case> {};

TEST_P(PropHarness, DetectsOracleFaultAndShrinks) {
  const fault_case fc = GetParam();
  property_spec spec;
  spec.name = std::string("PropHarness_") + fc.name;
  spec.n_cases = 300;          // fixed: independent of BABE_KV_PROP_ITERS
  spec.seed = 0x5EED'0004ULL;  // fixed: independent of BABE_KV_SEED
  spec.gen.n_ops = 60;
  if (fc.state) {
    spec.gen.w_state = 8;
    spec.gen.w_ckpt = 8;
  }
  spec.run.fault = fc.fault;
  spec.make_config = [fc](rng& r) {
    kv_case_config c;
    c.kv_size = static_cast<uint32_t>(r.range(6, 24));
    c.n_seq_max = 2 + r.below(2);
    c.unified = fc.unified;
    c.n_ubatch = 1 + r.below(6);
    if (fc.swa) {
      c.swa = swa_type::standard;
      c.n_swa = 1 + r.below(4);
    }
    return c;
  };
  const property_report rep = run_kv_property(spec);
  ASSERT_FALSE(rep.ok) << "the fault " << fc.name << " was not detected in " << rep.cases
                       << " cases";
  EXPECT_FALSE(rep.shrunk.result.ok);
  EXPECT_EQ(rep.shrunk.result.check, rep.failure.check);
  EXPECT_LE(rep.shrunk.ops.size(), 8u) << rep.describe();
  EXPECT_LE(rep.shrunk.ops.size(), rep.ops.size());
  EXPECT_NE(rep.reproducer.find("TEST(KvPropertyRepro, PropHarness_"), std::string::npos);
  EXPECT_NE(rep.describe().find("BABE_KV_SEED="), std::string::npos);
  // the minimised ops pass with the correct oracle (the fault is the oracle's)
  EXPECT_TRUE(run_kv_case(rep.cfg, rep.shrunk.ops).ok);
}

INSTANTIATE_TEST_SUITE_P(
    Faults, PropHarness,
    ::testing::Values(
        fault_case{shadow_fault::no_head_jump_back, "NoHeadJumpBack", true, false, false},
        fault_case{shadow_fault::keep_all_streams, "KeepAllStreams", false, false, false},
        fault_case{shadow_fault::no_swa_purge, "NoSwaPurge", true, true, false},
        fault_case{shadow_fault::seq_cp_no_rm, "SeqCpNoRm", true, false, false},
        fault_case{shadow_fault::no_stream_data_copy, "NoStreamDataCopy", false, false, false},
        fault_case{shadow_fault::rm_zeroes_data, "RmZeroesData", true, false, false},
        // the oracle's own split (not batch_allocr's) must be
        // compared: split_simple (one stream) and split_equal /
        // split_seq (several streams)
        fault_case{shadow_fault::split_short, "SplitShortUnified", true, false, false},
        fault_case{shadow_fault::split_short, "SplitShortMultiStream", false, false, false},
        // state I/O (M7): the window filter of sequence states and
        // the clearing of the target before a sequence is read
        fault_case{shadow_fault::state_no_window, "StateNoWindow", true, true, true},
        fault_case{shadow_fault::load_keeps_target, "LoadKeepsTarget", false, false, true}),
    [](const ::testing::TestParamInfo<fault_case>& p) { return p.param.name; });

}  // namespace
}  // namespace babe::kv::testkit
