// P-SWA-2 (docs/plan.md 13.4): a toy_transformer with mixed full and
// sliding-window layers, decoded incrementally through a kv_cache_iswa like
// an engine, equals forward_full with the window applied to the SWA layers
// (tolerances of S-32). Along the way: the SWA child never holds more cells
// of a sequence than it has, its invariants (I7) hold after every decode,
// and the SWA child really reuses cells (its size is far below the history).
//
// Random sessions also give two sequences a common history (seq_cp, then
// tokens that belong to both) in unified caches, so that the SWA child reuses
// cells that several sequences share; the test counts such reuses.
//
// Sessions continue a sequence only while policies::can_reuse_prefix holds;
// otherwise the window lost what the next token needs and the sequence is
// re-processed from the start (what prompt_cache_reuse does without a
// checkpoint).
#include <gtest/gtest.h>

#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_ref/toy_transformer.hpp>
#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/rng.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "eq_session.hpp"

namespace babe::kv::test {
namespace {

ref::toy_transformer iswa_toy(swa_type t, uint32_t n_swa, uint32_t n_layer, uint64_t seed) {
  ref::toy_config c;
  c.seed = seed;
  c.n_layer = n_layer;
  c.swa = t;
  c.n_swa = n_swa;
  c.swa_layers.assign(n_layer, false);
  for (uint32_t il = 1; il < n_layer; il += 2) {
    c.swa_layers[il] = true;  // full, swa, full, swa
  }
  return ref::toy_transformer(c);
}

const std::vector<eq_layout>& layouts() {
  static const std::vector<eq_layout> l{{dtype::f32, dtype::f32, false},
                                        {dtype::f16, dtype::f16, true},
                                        {dtype::q8_0, dtype::q8_0, false},
                                        {dtype::q8_0, dtype::f16, true}};
  return l;
}

// SWA child: per sequence at most its size, I7 through check_invariants
void check_swa_child(eq_session& s, const cache_setup& cs) {
  auto& iswa = dynamic_cast<kv_cache_iswa&>(s.mem());
  const kv_cache& w = *iswa.get_swa();
  for (seq_id_t q = 0; q < static_cast<seq_id_t>(cs.n_seq_max); ++q) {
    const uint32_t st = w.seq_to_stream(q);
    uint32_t n = 0;
    for (uint32_t i = 0; i < w.get_size(); ++i) {
      n += !w.cells(st).is_empty(i) && w.cells(st).seq_has(i, q) ? 1U : 0U;
    }
    EXPECT_LE(n, w.get_size());
    const pos_t lo = w.seq_pos_min(q);
    const pos_t hi = w.seq_pos_max(q);
    if (lo >= 0) {
      // I7: the positions of a sequence in the SWA child have no hole
      EXPECT_EQ(static_cast<uint32_t>(hi - lo + 1), n) << "seq " << q;
    }
  }
  w.check_invariants();
}

TEST(PSwa2, IswaEqualsForwardFullWithWindow) {
  for (const swa_type t : {swa_type::standard, swa_type::chunked, swa_type::symmetric}) {
    for (const eq_layout& l : layouts()) {
      SCOPED_TRACE(std::string(to_string(t)) + " " + l.name());
      const ref::toy_transformer m = iswa_toy(t, 6, 4, 3);
      cache_setup cs;
      cs.layout = l;
      cs.unified = true;
      cs.n_seq_max = 2;
      cs.n_ubatch = 8;
      cs.kv_size = 96;  // the base child holds every position; swa: 2 * 6 + 8 = 20
      eq_session s(m, cs);
      ASSERT_EQ(dynamic_cast<kv_cache_iswa&>(s.mem()).get_swa()->get_size(), 20U);
      s.decode({{0, tokens(8, 1)}});
      s.decode({{1, tokens(8, 2)}});
      EXPECT_LE(s.error(), l.tol());
      for (uint32_t i = 0; i < 8; ++i) {
        s.decode({{0, tokens(5, 10 + i)}, {1, tokens(3, 20 + i)}});
        EXPECT_LE(s.error(), l.tol());
        check_swa_child(s, cs);
      }
      EXPECT_GT(s.history(0).size(), 20U);  // the SWA child reused its cells
      EXPECT_TRUE(s.continuable(0));
      EXPECT_TRUE(s.continuable(1));
    }
  }
}

// Prompt cache on an iSWA memory: a tail removal keeps the window only if the
// SWA child still holds what the next token needs; otherwise re-processing
// gives the same result as a fresh run.
TEST(PSwa2, PromptCacheReusesOrReprocesses) {
  const ref::toy_transformer m = iswa_toy(swa_type::standard, 4, 2, 5);
  for (const bool swa_full : {false, true}) {
    SCOPED_TRACE(swa_full ? "swa_full" : "small swa");
    cache_setup cs;
    cs.n_ubatch = 8;
    cs.kv_size = 64;
    cs.swa_full = swa_full;
    eq_session s(m, cs);
    s.decode({{0, tokens(60, 7)}});
    EXPECT_LE(s.error(), cs.layout.tol());
    s.rm_tail(0, 9);
    // without swa_full the SWA child (size 12) lost positions 5..8 (G-16)
    EXPECT_EQ(s.continuable(0), swa_full);
    if (!s.continuable(0)) {
      // re-process the shared prefix (prompt_cache_reuse without a checkpoint)
      const std::vector<int32_t> prompt = tokens(60, 7);
      s.rm_tail(0, 0);
      s.decode({{0, {prompt.begin(), prompt.begin() + 9}}});
      EXPECT_TRUE(s.continuable(0));
    }
    s.decode({{0, tokens(12, 8)}});
    EXPECT_LE(s.error(), cs.layout.tol());
  }
}

/// (cell, position) of every SWA cell of stream 0 that both a and b hold.
std::vector<std::pair<uint32_t, pos_t>> shared_swa_cells(eq_session& s, seq_id_t a, seq_id_t b) {
  const kv_cache& w = *dynamic_cast<kv_cache_iswa&>(s.mem()).get_swa();
  const kv_cells& c = w.cells(0);
  std::vector<std::pair<uint32_t, pos_t>> out;
  for (uint32_t i = 0; i < c.size(); ++i) {
    if (!c.is_empty(i) && c.seq_has(i, a) && c.seq_has(i, b)) {
      out.emplace_back(i, c.pos_get(i));
    }
  }
  return out;
}

TEST(PSwa2, RandomSessionsEqualForwardFull) {
  const uint32_t n_cases = std::max<uint32_t>(1, testkit::env_iters() / 8);
  const uint64_t base = testkit::env_seed();
  uint64_t decodes = 0;
  uint64_t reprocessed = 0;
  uint64_t shared_decodes = 0;
  uint64_t shared_swa_reuse = 0;  // shared SWA cells that took a new token
  for (uint32_t ci = 0; ci < n_cases; ++ci) {
    const uint64_t seed = base + ci;
    testkit::rng r(seed ^ 0x51DE5A5A51DE5A5AULL);
    const std::vector<swa_type> types{swa_type::standard, swa_type::chunked, swa_type::symmetric};
    const swa_type t = types[r.below(3)];
    const uint32_t n_swa = 2 + r.below(6);
    const ref::toy_transformer m = iswa_toy(t, n_swa, 2 + r.below(3), 11 + r.below(4));
    cache_setup cs;
    cs.layout = layouts()[r.below(static_cast<uint32_t>(layouts().size()))];
    cs.unified = r.percent(50);
    cs.n_seq_max = 1 + r.below(3);
    constexpr uint32_t max_hist = 40;
    cs.kv_size = (cs.unified ? max_hist * cs.n_seq_max : max_hist) + r.below(8);
    cs.n_kv_pad = r.percent(25) ? 256 : 1;
    cs.n_ubatch = 1 + r.below(9);
    cs.swa_full = r.percent(20);
    SCOPED_TRACE(testkit::env_description() + " case seed " + testkit::hex(seed) + ": " +
                 std::string(to_string(t)) + " n_swa " + std::to_string(n_swa) + " " +
                 cs.layout.name() + (cs.unified ? " unified" : " streams") + " n_seq " +
                 std::to_string(cs.n_seq_max) + " kv " + std::to_string(cs.kv_size) + " n_ubatch " +
                 std::to_string(cs.n_ubatch) + (cs.swa_full ? " swa_full" : ""));
    eq_session s(m, cs);
    const auto n = static_cast<seq_id_t>(cs.n_seq_max);
    for (uint32_t step = 0; step < 16; ++step) {
      const uint32_t what = r.below(14);
      const auto a = static_cast<seq_id_t>(r.below(cs.n_seq_max));
      const auto b = static_cast<seq_id_t>(r.below(cs.n_seq_max));
      if (what < 6) {
        std::vector<part> parts;
        for (seq_id_t q = 0; q < n; ++q) {
          if (!s.continuable(q)) {
            s.rm_tail(q, 0);  // an engine re-processes the sequence
            ++reprocessed;
          }
          const auto room = static_cast<uint32_t>(max_hist - s.history(q).size());
          if (room > 0 && (q == a || r.percent(40))) {
            parts.push_back({q, tokens(1 + r.below(std::min<uint32_t>(room, 10)),
                                       static_cast<uint32_t>(r.next()))});
          }
        }
        if (parts.empty()) {
          s.rm_tail(a, 0);
          continue;
        }
        s.decode(parts, 1 + r.below(cs.n_ubatch), r.percent(70));
        ++decodes;
        check_swa_child(s, cs);
      } else if (what < 8) {
        const auto len = static_cast<uint32_t>(s.history(a).size());
        s.rm_tail(a, static_cast<pos_t>(r.below(len + 1)));
      } else if (what < 9) {
        if (a != b) {
          s.cp(a, b);
        }
      } else if (what < 10) {
        s.keep(a);
      } else if (cs.unified && n >= 2) {
        // a common history: c becomes a copy of a, then tokens of both
        const auto c = static_cast<seq_id_t>(
            (static_cast<uint32_t>(a) + 1 + r.below(cs.n_seq_max - 1)) % cs.n_seq_max);
        if (!s.continuable(a)) {
          s.rm_tail(a, 0);
          ++reprocessed;
        }
        const auto room = static_cast<uint32_t>(max_hist - s.history(a).size());
        if (room == 0) {
          s.rm_tail(a, 0);
          continue;
        }
        s.cp(a, c);
        const std::vector<std::pair<uint32_t, pos_t>> before = shared_swa_cells(s, a, c);
        s.decode_shared(
            {a, c},
            tokens(1 + r.below(std::min<uint32_t>(room, 12)), static_cast<uint32_t>(r.next())),
            1 + r.below(cs.n_ubatch));
        ++shared_decodes;
        const kv_cells& cells = dynamic_cast<kv_cache_iswa&>(s.mem()).get_swa()->cells(0);
        for (const auto& [i, p] : before) {
          shared_swa_reuse += !cells.is_empty(i) && cells.pos_get(i) != p ? 1U : 0U;
        }
        check_swa_child(s, cs);
      }
      ASSERT_LE(s.error(), cs.layout.tol()) << "step " << step;
    }
  }
  std::cout << "[ property ] PSwa2: " << n_cases << " cases, " << decodes << " compared decodes, "
            << shared_decodes << " shared decodes, " << shared_swa_reuse
            << " shared SWA cells reused, " << reprocessed << " sequences re-processed\n";
  if (n_cases >= 20) {
    EXPECT_GT(reprocessed, 0U);
    EXPECT_GT(shared_swa_reuse, 0U);  // the equivalence covers reused shared SWA cells
  }
}

}  // namespace
}  // namespace babe::kv::test
