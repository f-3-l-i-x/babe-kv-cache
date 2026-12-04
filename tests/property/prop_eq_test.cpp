// P-EQ-1..5 (docs/plan.md 13.4): the toy_transformer decoded incrementally
// through a kv_cache (exactly like an engine: apply, cpy_k/cpy_v, mask,
// get_k/get_v, ref::attention) equals the cache-free forward_full.
//
//   P-EQ-1  incremental == forward_full for every cache dtype and V layout;
//           tolerance calibration (f32 1e-5, f16 3e-3, q8_0 7.5e-2: S-32)
//   P-EQ-2  prompt cache (seq_rm(n_past, -1) + remainder) == fresh run
//   P-EQ-3  branching via seq_cp == two fresh runs (unified: used does not grow)
//   P-EQ-4  unified == one stream per sequence; n_ubatch 1 == 3 == 512
//   P-EQ-5  n_kv_pad 1 == 256 (bit-identical, also with dense attention)
// plus random sessions over all of these knobs and a pure-SWA toy model.
#include <gtest/gtest.h>

#include <babe_kv/kv_cache.hpp>
#include <babe_kv_ref/toy_transformer.hpp>
#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/rng.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "eq_session.hpp"

namespace babe::kv::test {
namespace {

ref::toy_transformer toy(uint64_t seed = 1, uint32_t n_layer = 2) {
  ref::toy_config c;
  c.seed = seed;
  c.n_layer = n_layer;
  return ref::toy_transformer(c);
}

const std::vector<eq_layout>& all_layouts() {
  static const std::vector<eq_layout> l{
      {dtype::f32, dtype::f32, false},   {dtype::f32, dtype::f32, true},
      {dtype::f16, dtype::f16, false},   {dtype::f16, dtype::f16, true},
      {dtype::q8_0, dtype::q8_0, false}, {dtype::q8_0, dtype::f16, true},
      {dtype::f16, dtype::q8_0, false}};
  return l;
}

class PEqLayout : public ::testing::TestWithParam<eq_layout> {};

std::string layout_name(const ::testing::TestParamInfo<eq_layout>& i) {
  return i.param.name();
}

// --- P-EQ-1 ------------------------------------------------------------------

// Prompt in one ubatch, then single tokens, then a chunk split into ubatches
// of 3.
float incremental_run(const ref::toy_transformer& m, const eq_layout& l, uint32_t salt) {
  cache_setup cs;
  cs.layout = l;
  eq_session s(m, cs);
  s.decode({{0, tokens(32, salt)}});
  for (uint32_t i = 0; i < 16; ++i) {
    s.decode({{0, tokens(1, salt + 100 + i)}});
  }
  s.decode({{0, tokens(7, salt + 200)}}, 3);
  return s.error();
}

TEST_P(PEqLayout, P1_IncrementalEqualsForwardFull) {
  const eq_layout l = GetParam();
  const float err = incremental_run(toy(), l, 1);
  EXPECT_LE(err, l.tol());
}

// Pure-SWA model (all layers windowed, window 6) in a ring cache that reuses
// cells: two sequences, interleaved decodes. Max error over the session.
float swa_ring_run(uint64_t seed, uint32_t n_layer, swa_type t, const eq_layout& l, uint32_t salt) {
  ref::toy_config c;
  c.seed = seed;
  c.n_layer = n_layer;
  c.swa = t;
  c.n_swa = 6;
  c.swa_layers.assign(n_layer, true);
  const ref::toy_transformer m(c);
  cache_setup cs;
  cs.layout = l;
  cs.unified = true;
  cs.n_seq_max = 2;
  cs.n_ubatch = 8;
  cs.kv_size = 2 * 6 + 8;  // n_swa * n_seq + n_ubatch: the ring wraps
  eq_session s(m, cs);
  float err = 0.0F;
  s.decode({{0, tokens(8, salt)}});
  err = max_err(err, s.error());
  s.decode({{1, tokens(8, salt + 1)}});
  err = max_err(err, s.error());
  for (uint32_t i = 0; i < 6; ++i) {
    s.decode({{0, tokens(5, salt + 10 + i)}, {1, tokens(3, salt + 20 + i)}});
    err = max_err(err, s.error());
  }
  return err;
}

// The measurement behind the tolerances (docs/semantics.md S-32): model seeds
// 1..N with 2, 3 and 4 layers; per seed, layer count and layout the
// incremental_run protocol with two token streams (salt 7 + s, 14 + s)
// and a pure-SWA ring session (standard window, cells reused). N is
// BABE_KV_PEQ_CALIB_SEEDS (default 8, so the test stays fast); S-32 reports
// the run with BABE_KV_PEQ_CALIB_SEEDS=1000. The maxima are printed.
TEST(PEq1, ToleranceCalibration) {
  uint32_t n_seeds = 8;
  if (const char* e = std::getenv("BABE_KV_PEQ_CALIB_SEEDS"); e != nullptr && *e != '\0') {
    n_seeds = static_cast<uint32_t>(std::max(1L, std::strtol(e, nullptr, 10)));
  }
  std::map<std::string, float> worst_inc;
  std::map<std::string, float> worst_swa;
  for (uint64_t seed = 1; seed <= n_seeds; ++seed) {
    for (const uint32_t n_layer : {2U, 3U, 4U}) {
      const ref::toy_transformer m = toy(seed, n_layer);
      for (const eq_layout& l : all_layouts()) {
        float& w = worst_inc[l.name()];
        for (uint32_t salt = 1; salt <= 2; ++salt) {
          w = max_err(w, incremental_run(m, l, salt * 7 + static_cast<uint32_t>(seed)));
        }
        float& ws = worst_swa[l.name()];
        ws = max_err(ws, swa_ring_run(seed, n_layer, swa_type::standard, l,
                                      static_cast<uint32_t>(seed) * 31U));
      }
    }
  }
  for (const eq_layout& l : all_layouts()) {
    const float w = worst_inc[l.name()];
    const float ws = worst_swa[l.name()];
    std::cout << "[ calibration ] " << n_seeds << " seeds, " << l.name()
              << ": max |incremental - forward_full| = " << w << ", SWA ring " << ws
              << " (tolerance " << l.tol() << ")\n";
    EXPECT_LE(w, l.tol()) << l.name();
    EXPECT_LE(ws, l.tol()) << l.name();
  }
}

// Harness self-test: a NaN (or infinite) output must make error() fail the
// tolerance check; std::max-style reductions would drop a NaN.
TEST(PEq1, NanOutputIsNotHiddenByTheErrorMetric) {
  EXPECT_TRUE(std::isnan(max_err(0.0F, std::nanf(""))));
  EXPECT_TRUE(std::isnan(max_err(std::nanf(""), 1.0F)));
  EXPECT_TRUE(std::isnan(max_abs_diff({0.0F, 1.0F}, {0.0F, std::nanf("")})));
  EXPECT_EQ(max_err(0.5F, 0.25F), 0.5F);
  const ref::toy_transformer m = toy();
  for (const float bad : {std::nanf(""), INFINITY}) {
    cache_setup cs;
    eq_session s(m, cs);
    s.decode({{0, tokens(6, 1)}});
    s.decode({{0, tokens(3, 2)}});
    ASSERT_TRUE(s.corrupt_pending_output(0, bad));
    const float err = s.error();
    EXPECT_FALSE(err <= cs.layout.tol()) << "error() = " << err;
    EXPECT_FALSE(std::isfinite(err));
    // the next window starts fresh
    s.decode({{0, tokens(2, 3)}});
    EXPECT_LE(s.error(), cs.layout.tol());
  }
}

TEST(PEq1, F16InputAndThreeDimensionalInputGiveTheSameBytes) {
  // f16 cache: an f16 k_cur/v_cur is stored bit-identically to the f32 one
  // converted by the cache; {head_dim, n_head_kv, n_tokens} equals
  // {n_embd, n_tokens}
  const ref::toy_transformer m = toy();
  cache_setup cs;
  cs.layout = {dtype::f16, dtype::f16, true};
  std::vector<std::vector<std::vector<float>>> outs;
  std::vector<uint64_t> digests;
  for (int variant = 0; variant < 3; ++variant) {
    eq_session s(m, cs);
    ref::toy_run_options opt;
    opt.cur_type = variant == 1 ? dtype::f16 : dtype::f32;
    opt.heads_3d = variant == 2;
    s.decode({{0, tokens(20, 3)}}, 0, true, opt);
    s.decode({{0, tokens(5, 4)}}, 2, true, opt);
    EXPECT_LE(s.error(), cs.layout.tol());
    outs.push_back(s.outputs());
    digests.push_back(s.kv().state_digest());
  }
  EXPECT_EQ(outs[1], outs[0]);
  EXPECT_EQ(outs[2], outs[0]);
  EXPECT_EQ(digests[1], digests[0]);
  EXPECT_EQ(digests[2], digests[0]);
}

// --- P-EQ-2: prompt cache ---------------------------------------------------------

TEST_P(PEqLayout, P2_PromptCacheEqualsFreshRun) {
  const eq_layout l = GetParam();
  const ref::toy_transformer m = toy();
  const std::vector<int32_t> slot = tokens(30, 11);  // what the slot holds
  std::vector<int32_t> prompt(slot.begin(), slot.begin() + 9);
  const std::vector<int32_t> rest = tokens(12, 12);
  prompt.insert(prompt.end(), rest.begin(), rest.end());  // shares 9 tokens

  cache_setup cs;
  cs.layout = l;
  eq_session cached(m, cs);
  cached.decode({{0, slot}});
  EXPECT_LE(cached.error(), l.tol());
  cached.rm_tail(0, 9);  // n_past = 9 (board flow)
  EXPECT_EQ(cached.kv().head(0), 9U);
  cached.decode({{0, rest}});
  EXPECT_LE(cached.error(), l.tol());  // == forward_full(prompt)

  eq_session fresh(m, cs);
  fresh.decode({{0, prompt}});
  EXPECT_LE(fresh.error(), l.tol());
  // same cells, same bytes, same order: bit-identical outputs for 9..20
  const auto& a = cached.outputs();
  const auto& b = fresh.outputs();
  ASSERT_EQ(a.size(), 12U);
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i], b[9 + i]) << "token " << 9 + i;
  }
  // and the following decode step agrees as well
  cached.decode({{0, tokens(1, 13)}});
  EXPECT_LE(cached.error(), l.tol());
  fresh.decode({{0, tokens(1, 13)}});
  EXPECT_LE(fresh.error(), l.tol());
  EXPECT_EQ(cached.outputs(), fresh.outputs());
}

// --- P-EQ-3: branching via seq_cp -------------------------------------------------

TEST_P(PEqLayout, P3_BranchingViaSeqCpEqualsTwoFreshRuns) {
  const eq_layout l = GetParam();
  const ref::toy_transformer m = toy();
  for (const bool unified : {true, false}) {
    SCOPED_TRACE(unified ? "unified" : "one stream per sequence");
    cache_setup cs;
    cs.layout = l;
    cs.unified = unified;
    cs.n_seq_max = 3;
    cs.kv_size = 64;
    eq_session s(m, cs);
    s.decode({{0, tokens(12, 21)}});
    EXPECT_LE(s.error(), l.tol());
    if (unified) {
      // a prompt that belongs to two sequences at once (coupled tokens)
      s.cp(0, 1);
      s.decode_shared({0, 1}, tokens(3, 20));
      EXPECT_LE(s.error(), l.tol());
    }
    const uint32_t used = s.kv().get_breakdown().cells_used;
    s.cp(0, 1);
    // unified: the prefix is shared, not copied; otherwise stream 1 holds a copy
    EXPECT_EQ(s.kv().get_breakdown().cells_used, unified ? used : 2 * used);
    // the two branches in one batch: == forward_full(prefix + A), (prefix + B)
    s.decode({{0, tokens(6, 22)}, {1, tokens(6, 23)}});
    EXPECT_LE(s.error(), l.tol());
    // a branch from the middle: seq 2 = first 8 tokens of seq 0
    s.cp(0, 2);
    s.rm_tail(2, 8);
    s.decode({{2, tokens(5, 24)}, {0, tokens(2, 25)}, {1, tokens(3, 26)}});
    EXPECT_LE(s.error(), l.tol());
    for (uint32_t i = 0; i < 4; ++i) {
      s.decode({{0, tokens(1, 30 + i)}, {1, tokens(1, 40 + i)}, {2, tokens(1, 50 + i)}});
      EXPECT_LE(s.error(), l.tol());
    }
  }
}

// --- P-EQ-4: unified == per stream; n_ubatch ------------------------------------

std::vector<std::vector<float>> multi_seq_run(const ref::toy_transformer& m, const eq_layout& l,
                                              bool unified, uint32_t n_ubatch, float& err) {
  cache_setup cs;
  cs.layout = l;
  cs.unified = unified;
  cs.n_seq_max = 3;
  cs.kv_size = 96;
  eq_session s(m, cs);
  std::vector<std::vector<float>> all;
  auto step = [&](const std::vector<part>& parts) {
    s.decode(parts, n_ubatch);
    all.insert(all.end(), s.outputs().begin(), s.outputs().end());
  };
  step({{0, tokens(10, 61)}, {1, tokens(7, 62)}, {2, tokens(13, 63)}});
  for (uint32_t i = 0; i < 3; ++i) {
    step({{0, tokens(1, 70 + i)}, {1, tokens(2, 80 + i)}, {2, tokens(1, 90 + i)}});
  }
  s.rm_tail(1, 4);
  step({{1, tokens(4, 99)}, {2, tokens(3, 98)}});
  err = s.error();
  return all;
}

TEST_P(PEqLayout, P4_UnifiedEqualsPerStreamForEveryUbatchSize) {
  const eq_layout l = GetParam();
  const ref::toy_transformer m = toy();
  std::vector<std::vector<float>> first;
  for (const bool unified : {true, false}) {
    for (const uint32_t n_ubatch : {1U, 3U, 512U}) {
      SCOPED_TRACE(std::string(unified ? "unified" : "per stream") + ", n_ubatch " +
                   std::to_string(n_ubatch));
      float err = 0.0F;
      const auto out = multi_seq_run(m, l, unified, n_ubatch, err);
      EXPECT_LE(err, l.tol());
      if (first.empty()) {
        first = out;
        continue;
      }
      ASSERT_EQ(out.size(), first.size());
      float d = 0.0F;
      for (size_t i = 0; i < out.size(); ++i) {
        d = max_err(d, max_abs_diff(out[i], first[i]));
      }
      EXPECT_LE(d, l.tol());
    }
  }
}

// --- P-EQ-5: n_kv_pad -----------------------------------------------------------

TEST_P(PEqLayout, P5_PaddingDoesNotChangeTheResult) {
  const eq_layout l = GetParam();
  const ref::toy_transformer m = toy();
  std::vector<std::vector<float>> ref_out;
  for (const auto mode : {ref::attention_mode::skipping, ref::attention_mode::dense}) {
    for (const uint32_t pad : {1U, 256U}) {
      SCOPED_TRACE("n_kv_pad " + std::to_string(pad));
      cache_setup cs;
      cs.layout = l;
      cs.unified = false;
      cs.n_seq_max = 2;
      cs.kv_size = 300;
      cs.n_kv_pad = pad;
      eq_session s(m, cs);
      ref::toy_run_options opt;
      opt.mode = mode;
      std::vector<std::vector<float>> out;
      s.decode({{0, tokens(9, 5)}, {1, tokens(4, 6)}}, 0, true, opt);
      EXPECT_LE(s.error(), l.tol());
      out.insert(out.end(), s.outputs().begin(), s.outputs().end());
      s.rm_tail(0, 3);  // stale but finite data stays in cells 3..8
      s.decode({{0, tokens(2, 7)}, {1, tokens(2, 8)}}, 0, true, opt);
      EXPECT_LE(s.error(), l.tol());
      out.insert(out.end(), s.outputs().begin(), s.outputs().end());
      if (ref_out.empty()) {
        ref_out = out;
      } else {
        // masked cells add exactly nothing (zeroed or finite data, weight 0)
        EXPECT_EQ(out, ref_out);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Layouts, PEqLayout, ::testing::ValuesIn(all_layouts()), layout_name);

// --- pure SWA model (one kv_cache with the window, plan 4.3 rule 5) ------------

TEST(PEqSwa, PureSwaModelEqualsForwardFullWithWindow) {
  for (const swa_type t : {swa_type::standard, swa_type::chunked}) {
    SCOPED_TRACE(std::string(to_string(t)));
    ref::toy_config c;
    c.swa = t;
    c.n_swa = 6;
    c.swa_layers = {true, true};
    const ref::toy_transformer m(c);
    cache_setup cs;
    cs.unified = true;
    cs.n_seq_max = 2;
    cs.n_ubatch = 8;
    cs.kv_size = 2 * 6 + 8;  // n_swa * n_seq + n_ubatch: cells are reused
    eq_session s(m, cs);
    s.decode({{0, tokens(8, 1)}});
    EXPECT_LE(s.error(), cs.layout.tol());
    s.decode({{1, tokens(8, 2)}});
    EXPECT_LE(s.error(), cs.layout.tol());
    for (uint32_t i = 0; i < 6; ++i) {
      s.decode({{0, tokens(5, 10 + i)}, {1, tokens(3, 20 + i)}});
      EXPECT_LE(s.error(), cs.layout.tol());
    }
    EXPECT_GT(s.history(0).size(), static_cast<size_t>(cs.kv_size));  // the ring was reused
  }
}

// --- random sessions ----------------------------------------------------------------

TEST(PEqRandom, SessionsEqualForwardFull) {
  const uint32_t n_cases = std::max<uint32_t>(1, testkit::env_iters() / 8);
  const uint64_t base = testkit::env_seed();
  const ref::toy_transformer m = toy(7);
  uint64_t decodes = 0;
  for (uint32_t ci = 0; ci < n_cases; ++ci) {
    const uint64_t seed = base + ci;
    testkit::rng r(seed ^ 0x9E3779B97F4A7C15ULL);
    cache_setup cs;
    cs.layout = all_layouts()[r.below(static_cast<uint32_t>(all_layouts().size()))];
    cs.unified = r.percent(50);
    cs.n_seq_max = 1 + r.below(3);
    constexpr uint32_t max_hist = 36;
    cs.kv_size = (cs.unified ? max_hist * cs.n_seq_max : max_hist) + r.below(8);
    cs.n_kv_pad = r.percent(25) ? 256 : 1;
    const std::vector<uint32_t> ubs{1, 2, 3, 5, 8, 512};
    cs.n_ubatch = 512;
    SCOPED_TRACE(testkit::env_description() + " case seed " + testkit::hex(seed) + ": " +
                 cs.layout.name() + (cs.unified ? " unified" : " streams") + " n_seq " +
                 std::to_string(cs.n_seq_max) + " kv " + std::to_string(cs.kv_size) + " pad " +
                 std::to_string(cs.n_kv_pad));
    eq_session s(m, cs);
    const auto n = static_cast<seq_id_t>(cs.n_seq_max);
    for (uint32_t step = 0; step < 14; ++step) {
      const uint32_t what = r.below(10);
      const auto a = static_cast<seq_id_t>(r.below(cs.n_seq_max));
      const auto b = static_cast<seq_id_t>(r.below(cs.n_seq_max));
      if (what < 6) {
        std::vector<part> parts;
        for (seq_id_t q = 0; q < n; ++q) {
          const auto room = static_cast<uint32_t>(max_hist - s.history(q).size());
          if (room > 0 && (q == a || r.percent(40))) {
            parts.push_back({q, tokens(1 + r.below(std::min<uint32_t>(room, 8)),
                                       static_cast<uint32_t>(r.next()))});
          }
        }
        if (parts.empty()) {
          s.rm_tail(a, 0);
          continue;
        }
        s.decode(parts, ubs[r.below(static_cast<uint32_t>(ubs.size()))], r.percent(70));
        ++decodes;
      } else if (what < 8) {
        const auto len = static_cast<uint32_t>(s.history(a).size());
        s.rm_tail(a, static_cast<pos_t>(r.below(len + 1)));
      } else if (what < 9) {
        if (a != b) {
          s.cp(a, b);
        }
      } else {
        s.keep(a);
      }
      ASSERT_LE(s.error(), cs.layout.tol()) << "step " << step;
    }
  }
  std::cout << "[ property ] PEqRandom: " << n_cases << " cases, " << decodes
            << " compared decodes\n";
}

}  // namespace
}  // namespace babe::kv::test
