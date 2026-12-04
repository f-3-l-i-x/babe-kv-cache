// P-REC, and P-ATOM / P-STATE on the recurrent memory (docs/plan.md 13.4):
//
//   P-REC     the seq_rm matrix (whole / behind P / partial / seq < 0
//             all-or-nothing / seq >= size) against the rule of plan section
//             8 as verified (S-66, S-69; D3 for negative ids, S-07), every
//             false leaves the state byte-identical; copy-on-write: a change
//             to the copy leaves the original untouched; toy_recurrent equals
//             forward_full, also with several sequences in an equal split,
//             seq_cp branches, shared tokens and whole-sequence removal;
//             rollback_batch reports the sequence in `failed`.
//   model     random op sequences against memory_recurrent and
//             shadow_recurrent (run_recr_case): per sequence its state's
//             presence, position, sharing and data, the block of every
//             ubatch, s_copy, V1-V5, L1 / L2.
//   P-ATOM    every failed_prepare and every refused or throwing operation
//             leaves state_digest (and state_write) unchanged.
//   P-STATE   roundtrips and checkpoints through the host envelope.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/rollback.hpp>
#include <babe_kv_ref/toy_recurrent.hpp>
#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/property.hpp>
#include <babe_kv_testkit/rng.hpp>
#include <babe_kv_testkit/shadow_recurrent.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

property_spec rec_spec(const char* name) {
  property_spec spec;
  spec.name = name;
  spec.space.pct_recurrent = 100;
  spec.space.seq_max = 4;
  spec.gen.n_ops = 80;
  spec.gen.pct_shared = 40;
  return spec;
}

memory_params rec_params(uint32_t n_seq_max, uint32_t rs_size = 0) {
  memory_params p;
  p.n_seq_max = n_seq_max;
  p.rs_size = rs_size;
  p.n_ubatch = 64;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

std::vector<std::byte> payload_of(const memory_i& m, seq_id_t seq = -1) {
  buffer_writer w;
  m.state_write(w, seq);
  return w.take();
}

float max_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return std::numeric_limits<float>::infinity();
  }
  float m = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::fmax(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

constexpr float tol = 1e-5F;  // S-32, f32

// --- model-based properties ---------------------------------------------------

TEST(PropRec, ModelBased) {
  property_spec spec = rec_spec("PropRec_Model");
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.decode_ok, 0U);
    EXPECT_GT(rep.stats.multi_ubatch, 0U);
    EXPECT_GT(rep.stats.partial_applies, 0U);
    EXPECT_GT(rep.stats.shared_tokens, 0U);   // tokens of several sequences (embd_all)
    EXPECT_GT(rep.stats.failed_prepare, 0U);  // ... without embd_all
    EXPECT_GT(rep.stats.rec_zeroed, 0U);
    EXPECT_GT(rep.stats.rec_copies, 0U);  // copy-on-write after seq_cp
    EXPECT_GT(rep.stats.rec_moved, 0U);   // the reorder into one block
    EXPECT_GT(rep.stats.rec_rm_refused, 0U);
    EXPECT_GT(rep.stats.rec_rm_dropped, 0U);
    EXPECT_GT(rep.stats.stale_refused, 0U);  // L1 / L2
    EXPECT_GT(rep.stats.data_checks, 0U);
  }
}

TEST(PropRec, AtomFailuresChangeNothing) {
  property_spec spec = rec_spec("PropRec_Atom");
  spec.gen.pct_invalid = 20;
  spec.gen.w_rm = 24;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.failed_prepare, 0U);
    EXPECT_GT(rep.stats.invalid_batch, 0U);
    EXPECT_GT(rep.stats.invalid_arg, 0U);
    EXPECT_GT(rep.stats.unsupported, 0U);  // seq_add / seq_div on a shared state
    EXPECT_GT(rep.stats.rec_rm_refused, 0U);
  }
}

TEST(PropRec, StateRoundtripsAndCheckpoints) {
  property_spec spec = rec_spec("PropRec_State");
  spec.gen.w_state = 6;
  spec.gen.w_ckpt = 6;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.state_saves, 0U);
    EXPECT_GT(rep.stats.state_loads, 0U);
    EXPECT_GT(rep.stats.state_load_errors, 0U);  // mismatch, bad ids, damaged blobs
    EXPECT_GT(rep.stats.partial_reads, 0U);      // state_partial_only == full state
  }
}

// Every recurrent fault of the model must be found (otherwise the checks
// above would be vacuous), and the shrinker must reduce the failing case.
TEST(PropRecHarness, OracleFaultsAreDetected) {
  struct fault_case {
    shadow_fault fault;
    const char* name;
    uint32_t w_state;
  };
  const std::vector<fault_case> faults{
      {shadow_fault::rec_old_rm_rule, "rec_old_rm_rule", 0},
      {shadow_fault::rec_shared_in_place, "rec_shared_in_place", 0},
      {shadow_fault::rec_neg_id_refused, "rec_neg_id_refused", 0},
      {shadow_fault::load_keeps_target, "load_keeps_target", 8},
  };
  for (const fault_case& f : faults) {
    SCOPED_TRACE(f.name);
    property_spec spec = rec_spec("PropRecHarness");
    spec.n_cases = 200;
    spec.seed = 1;
    spec.gen.w_state = f.w_state;
    spec.gen.w_ckpt = f.w_state;
    spec.gen.w_rm = f.w_state > 0 ? 30 : spec.gen.w_rm;  // empty sequences to save
    spec.run.fault = f.fault;
    const property_report rep = run_kv_property(spec);
    ASSERT_FALSE(rep.ok) << "the fault was not detected";
    EXPECT_LE(rep.shrunk.ops.size(), rep.ops.size());
    EXPECT_LE(rep.shrunk.ops.size(), 12U) << rep.describe();
    EXPECT_NE(rep.reproducer.find("cfg.recurrent = true;"), std::string::npos);
  }
}

TEST(PropRecHarness, ReproducerConfigRoundtrips) {
  kv_case_config cfg;
  cfg.recurrent = true;
  cfg.n_seq_max = 3;
  cfg.rs_size = 5;
  cfg.n_layer = 2;
  const std::string code = cfg.to_cpp("cfg");
  EXPECT_NE(code.find("cfg.recurrent = true;"), std::string::npos);
  EXPECT_NE(code.find("cfg.rs_size = 5;"), std::string::npos);
  EXPECT_NE(cfg.describe().find("recurrent=true rs_size=5"), std::string::npos);
  EXPECT_EQ(cfg.spec().classify(), memory_kind::recurrent);
  EXPECT_EQ(cfg.params().rs_size, 5U);
  const std::vector<op> ops{op::decode({{0, {0}, true}, {1, {0}, true}}), op::rm(0, 1, -1),
                            op::cp(0, 2, -1, -1), op::decode({{2, {2}, true}})};
  const run_result r = run_kv_case(cfg, ops);
  EXPECT_TRUE(r.ok) << r.check << ": " << r.message;
  EXPECT_EQ(r.stats.rec_rm_refused, 1U);
  EXPECT_EQ(r.stats.rec_copies, 1U);
}

// --- P-REC: the seq_rm matrix ---------------------------------------------------

// One state per sequence: seq 0 at P = 9 (unshared), seqs 1 and 2 share a
// state at 5, seq 3 has none; 4 sequences in 6 cells.
class RecMatrix : public ::testing::Test {
 protected:
  void SetUp() override {
    cfg_.recurrent = true;
    cfg_.n_seq_max = 4;
    cfg_.rs_size = 6;
    cfg_.n_ubatch = 16;
  }
  std::unique_ptr<memory_recurrent> make() const {
    auto m = std::make_unique<memory_recurrent>(cfg_.spec(), cfg_.params());
    batch_allocr balloc;
    const auto run = [&](seq_id_t s, uint32_t n) {
      std::vector<pos_t> pos(n);
      std::vector<int32_t> n_seq(n, 1);
      std::vector<const seq_id_t*> ids(n, &s);
      std::vector<int8_t> out(n, 1);
      for (uint32_t i = 0; i < n; ++i) {
        pos[i] = static_cast<pos_t>(i);
      }
      const batch_view v{n, pos.data(), n_seq.data(), ids.data(), out.data()};
      balloc.init(v, m.get(), cfg_.n_seq_max, false);
      memory_context_ptr ctx = m->init_batch(balloc, cfg_.n_ubatch, false);
      ASSERT_EQ(ctx->get_status(), memory_status::success);
      do {
        ASSERT_TRUE(ctx->apply());
      } while (ctx->next());
    };
    run(0, 10);
    run(1, 6);
    m->seq_cp(1, 2, -1, -1);
    return m;
  }
  kv_case_config cfg_;
};

TEST_F(RecMatrix, EveryRangeFollowsTheRule) {
  // the rule, written from S-66 / S-07 (independent of both implementations)
  const auto rule = [](seq_id_t s, pos_t p0, pos_t p1, pos_t state_pos) -> int {
    // -1 refused, 0 no change, 1 state dropped, 2 every state dropped
    const pos_t a = p0 < 0 ? 0 : p0;
    const pos_t b = p1 < 0 ? std::numeric_limits<pos_t>::max() : p1;
    if (s < 0) {
      if (a == b) {
        return 0;
      }
      return a == 0 && b == std::numeric_limits<pos_t>::max() ? 2 : -1;
    }
    if (s >= 4) {
      return -1;
    }
    if (state_pos < 0) {
      return 0;
    }
    if (0 < a && a <= state_pos && state_pos < b) {
      return -1;
    }
    return a <= state_pos && state_pos < b ? 1 : 0;
  };
  const std::vector<seq_id_t> seqs{0, 1, 3, 4, 5, 6, -1, -2};
  const std::vector<pos_t> ends{-1, 0, 1, 4, 5, 6, 8, 9, 10, 11};
  uint32_t n = 0;
  uint32_t refused = 0;
  uint32_t dropped = 0;
  for (const seq_id_t s : seqs) {
    for (const pos_t p0 : ends) {
      for (const pos_t p1 : ends) {
        auto m = make();
        const pos_t state_pos = s == 0 ? 9 : (s == 1 ? 5 : -1);
        const int want = rule(s, p0, p1, state_pos);
        const std::vector<std::byte> before = payload_of(*m);
        const uint64_t d0 = m->state_digest();
        const std::string what = "seq_rm(" + std::to_string(s) + ", " + std::to_string(p0) + ", " +
                                 std::to_string(p1) + ")";
        const bool can = m->can_seq_rm(s, p0, p1);
        const bool did = m->seq_rm(s, p0, p1);
        ASSERT_EQ(can, did) << what << " (V3)";
        ASSERT_EQ(did, want >= 0) << what;
        m->check_invariants();
        ++n;
        if (want < 0) {
          ++refused;
          EXPECT_EQ(m->state_digest(), d0) << what;
          EXPECT_EQ(payload_of(*m), before) << what << ": false must leave the bytes";
        } else if (want == 0) {
          EXPECT_EQ(payload_of(*m), before) << what;
        } else if (want == 1) {
          ++dropped;
          EXPECT_EQ(m->seq_pos_max(s), -1) << what;
          // a shared state stays with the other sequence
          EXPECT_EQ(m->seq_pos_max(2), 5) << what;
          EXPECT_EQ(m->get_used(), s == 1 ? 2U : 1U) << what;
        } else {
          EXPECT_EQ(m->get_used(), 0U) << what;
          for (seq_id_t q = 0; q < 4; ++q) {
            EXPECT_EQ(m->seq_pos_max(q), -1) << what;
          }
        }
      }
    }
  }
  EXPECT_EQ(n, 800U);
  EXPECT_GT(refused, 100U);
  EXPECT_GT(dropped, 10U);
}

TEST_F(RecMatrix, PlanExamples) {
  auto m = make();
  EXPECT_FALSE(m->seq_rm(0, 9, -1));  // plan 8: seq_rm(0, 9, -1) after the state at 9
  EXPECT_FALSE(m->seq_rm(0, 3, -1));  // a suffix cut through the state
  EXPECT_TRUE(m->seq_rm(0, 10, -1));  // behind the state: no change
  EXPECT_EQ(m->seq_pos_max(0), 9);
  EXPECT_TRUE(m->seq_rm(0, 0, 4));  // a prefix before the state: no change (S-69)
  EXPECT_EQ(m->seq_pos_max(0), 9);
  EXPECT_FALSE(m->seq_rm(4, -1, -1));  // seq >= n_seq_max (also inside rs_size)
  EXPECT_FALSE(m->seq_rm(-1, 2, -1));  // seq < 0: all or nothing (D3)
  EXPECT_TRUE(m->seq_rm(0, -1, -1));
  EXPECT_EQ(m->seq_pos_max(0), -1);
  EXPECT_TRUE(m->seq_rm(-1, -1, -1));
  EXPECT_EQ(m->get_used(), 0U);
}

// --- P-REC: copy-on-write ---------------------------------------------------------

TEST(PRec, ChangingTheCopyLeavesTheOriginal) {
  const ref::toy_recurrent toy{ref::toy_recurrent_config{}};
  memory_recurrent mem(toy.spec(), rec_params(3));
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_seq_max = 3;
  opt.n_ubatch = 64;
  std::vector<int32_t> a;
  for (int i = 0; i < 12; ++i) {
    a.push_back((i * 7 + 3) % 64);
  }
  std::vector<ref::toy_rec_token> b;
  for (size_t i = 0; i < a.size(); ++i) {
    b.push_back({a[i], static_cast<pos_t>(i), {0}, true});
  }
  ASSERT_EQ(toy.decode(mem, balloc, b, opt).status, memory_status::success);
  const std::vector<std::byte> orig = payload_of(mem, 0);
  mem.seq_cp(0, 1, -1, -1);
  const int32_t shared = mem.tail(0);
  EXPECT_EQ(mem.tail(1), shared);
  // the copy goes on: copy-on-write into its own cell
  for (int k = 0; k < 5; ++k) {
    const std::vector<ref::toy_rec_token> one{{(k * 11 + 1) % 64, 12 + k, {1}, true}};
    ASSERT_EQ(toy.decode(mem, balloc, one, opt).status, memory_status::success);
    EXPECT_NE(mem.tail(1), mem.tail(0));
    EXPECT_EQ(payload_of(mem, 0), orig) << "the original changed after token " << k;
  }
  // and the original continues as if no copy had been made
  a.push_back(5);
  const std::vector<ref::toy_rec_token> next{{5, 12, {0}, true}};
  const ref::toy_rec_result r = toy.decode(mem, balloc, next, opt);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_LE(max_err(r.out[0], toy.forward_full(a)[12]), tol);
  mem.check_invariants();
}

// --- P-REC: toy_recurrent == forward_full in random sessions -----------------------

// Random sessions of several sequences: interleaved batches (equal split),
// shared prefixes through tokens of several sequences (embd_all) and seq_cp,
// removal of whole sequences, seq_keep; every output equals forward_full of
// the token history of its sequence.
TEST(PRec, ToyRecurrentEqualsForwardFull) {
  const uint32_t n_cases = std::max<uint32_t>(20, env_iters() / 4);
  uint64_t outputs = 0;
  uint64_t shared_batches = 0;
  uint64_t branches = 0;
  for (uint32_t c = 0; c < n_cases; ++c) {
    const uint64_t seed = env_seed() + c;
    rng r(mix64(seed ^ 0x9EC0ULL));
    ref::toy_recurrent_config tc;
    tc.seed = seed;
    tc.n_layer = 1 + r.below(3);
    tc.d_conv = 2 + r.below(3);
    const ref::toy_recurrent toy(tc);
    const uint32_t n_seq = 1 + r.below(4);
    const uint32_t n_ub = 1 + r.below(12);
    memory_recurrent mem(toy.spec(), rec_params(n_seq, r.percent(30) ? n_seq + 2 : 0));
    batch_allocr balloc;
    ref::toy_rec_options opt;
    opt.n_seq_max = n_seq;
    opt.n_ubatch = n_ub;
    std::vector<std::vector<int32_t>> hist(n_seq);
    // the history of every sequence at each of its tokens (h is updated)
    const auto check_out = [&](const ref::toy_rec_result& res,
                               const std::vector<ref::toy_rec_token>& batch,
                               std::vector<std::vector<int32_t>>& h) {
      for (size_t i = 0; i < batch.size(); ++i) {
        const seq_id_t s0 = batch[i].seqs[0];
        std::vector<int32_t> mine = h[static_cast<size_t>(s0)];
        mine.push_back(batch[i].id);
        for (const seq_id_t s : batch[i].seqs) {
          h[static_cast<size_t>(s)] = mine;
        }
        const auto full = toy.forward_full(mine);
        ASSERT_LE(max_err(res.out[i], full.back()), tol)
            << "case seed " << seed << " token " << i << " of seq " << s0;
        ++outputs;
      }
    };
    for (int step = 0; step < 24; ++step) {
      const uint32_t u = r.below(100);
      if (u < 55) {
        // interleaved tokens of some sequences
        std::vector<ref::toy_rec_token> batch;
        std::vector<uint32_t> left(n_seq, 0);
        for (seq_id_t s = 0; s < static_cast<seq_id_t>(n_seq); ++s) {
          left[static_cast<size_t>(s)] = r.percent(60) ? 1 + r.below(6) : 0;
        }
        std::vector<pos_t> next(n_seq);
        for (seq_id_t s = 0; s < static_cast<seq_id_t>(n_seq); ++s) {
          next[static_cast<size_t>(s)] = mem.seq_pos_max(s) + 1;
        }
        while (true) {
          std::vector<seq_id_t> open;
          for (seq_id_t s = 0; s < static_cast<seq_id_t>(n_seq); ++s) {
            if (left[static_cast<size_t>(s)] > 0) {
              open.push_back(s);
            }
          }
          if (open.empty()) {
            break;
          }
          const seq_id_t s = open[r.below(static_cast<uint32_t>(open.size()))];
          --left[static_cast<size_t>(s)];
          batch.push_back(
              {static_cast<int32_t>(r.below(64)), next[static_cast<size_t>(s)]++, {s}, true});
        }
        if (batch.empty()) {
          continue;
        }
        const ref::toy_rec_result res = toy.decode(mem, balloc, batch, opt);
        ASSERT_EQ(res.status, memory_status::success) << "case seed " << seed;
        ASSERT_NO_FATAL_FAILURE(check_out(res, batch, hist));
      } else if (u < 65 && n_seq >= 2) {
        // a shared run: every sequence in sync with s0 takes the same tokens
        const auto s0 = static_cast<seq_id_t>(r.below(n_seq));
        std::vector<seq_id_t> group{s0};
        for (seq_id_t s = 0; s < static_cast<seq_id_t>(n_seq); ++s) {
          if (s != s0 && mem.seq_pos_max(s) == mem.seq_pos_max(s0) &&
              hist[static_cast<size_t>(s)] == hist[static_cast<size_t>(s0)]) {
            group.push_back(s);
          }
        }
        if (group.size() < 2) {
          continue;
        }
        std::vector<ref::toy_rec_token> batch;
        const pos_t p = mem.seq_pos_max(s0) + 1;
        const uint32_t m = 1 + r.below(4);
        for (uint32_t i = 0; i < m; ++i) {
          batch.push_back(
              {static_cast<int32_t>(r.below(64)), p + static_cast<pos_t>(i), group, true});
        }
        opt.embd_all = true;
        const ref::toy_rec_result res = toy.decode(mem, balloc, batch, opt);
        opt.embd_all = false;
        ASSERT_EQ(res.status, memory_status::success) << "case seed " << seed;
        ASSERT_NO_FATAL_FAILURE(check_out(res, batch, hist));
        ++shared_batches;
      } else if (u < 80 && n_seq >= 2) {
        const auto src = static_cast<seq_id_t>(r.below(n_seq));
        const auto dst = static_cast<seq_id_t>(r.below(n_seq));
        mem.seq_cp(src, dst, -1, -1);
        hist[static_cast<size_t>(dst)] = hist[static_cast<size_t>(src)];
        ++branches;
      } else if (u < 92) {
        const auto s = static_cast<seq_id_t>(r.below(n_seq));
        ASSERT_TRUE(mem.seq_rm(s, -1, -1));
        hist[static_cast<size_t>(s)].clear();
      } else {
        const auto s = static_cast<seq_id_t>(r.below(n_seq));
        mem.seq_keep(s);
        for (seq_id_t q = 0; q < static_cast<seq_id_t>(n_seq); ++q) {
          if (q != s) {
            hist[static_cast<size_t>(q)].clear();
          }
        }
      }
      mem.check_invariants();
    }
  }
  EXPECT_GT(outputs, 0U);
  if (n_cases >= 50) {
    EXPECT_GT(shared_batches, 0U);
    EXPECT_GT(branches, 0U);
  }
}

// --- P-REC: rollback_batch ---------------------------------------------------------

TEST(PRec, RollbackBatchReportsTheSequence) {
  const ref::toy_recurrent toy{ref::toy_recurrent_config{}};
  memory_recurrent mem(toy.spec(), rec_params(2));
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_seq_max = 2;
  opt.n_ubatch = 64;
  std::vector<int32_t> a;
  std::vector<ref::toy_rec_token> prompt;
  for (int i = 0; i < 8; ++i) {
    a.push_back((i * 5 + 2) % 64);
    prompt.push_back({a.back(), i, {0}, true});
  }
  ASSERT_EQ(toy.decode(mem, balloc, prompt, opt).status, memory_status::success);
  policies::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 7));
  // a batch that continues seq 0 at 8 and starts seq 1 at 0, then "fails"
  const std::vector<ref::toy_rec_token> batch{
      {1, 8, {0}, true}, {2, 0, {1}, true}, {3, 9, {0}, true}, {4, 1, {1}, true}};
  ASSERT_EQ(toy.decode(mem, balloc, batch, opt).status, memory_status::success);
  const std::vector<std::byte> written = payload_of(mem, 0);
  const std::vector<seq_id_t> failed = policies::rollback_batch(mem, balloc);
  // seq 0: seq_rm(0, 8, -1) is a suffix cut through the state at 9, refused;
  // seq 1: seq_rm(1, 0, -1) removes its whole state
  ASSERT_EQ(failed, std::vector<seq_id_t>{0});
  EXPECT_EQ(mem.seq_pos_max(1), -1);
  EXPECT_EQ(mem.seq_pos_max(0), 9);  // the state was written in place
  EXPECT_EQ(payload_of(mem, 0), written);
  // the engine restores the checkpoint (or removes the sequence)
  EXPECT_EQ(store.restore_at_or_before(mem, 0, 8), std::optional<pos_t>(8));
  EXPECT_EQ(mem.seq_pos_max(0), 7);
  a.push_back(6);
  const std::vector<ref::toy_rec_token> again{{6, 8, {0}, true}};
  const ref::toy_rec_result r = toy.decode(mem, balloc, again, opt);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_LE(max_err(r.out[0], toy.forward_full(a)[8]), tol);
  mem.check_invariants();
}

}  // namespace
}  // namespace babe::kv::testkit
