// P-SHIFT (docs/plan.md 13.4): after seq_add / seq_div / a context shift and
// the K-shift (init_update with the default shift_fn, babe::kv::rope_shift_fn),
// the toy_transformer decoding on the cache equals the cache-free oracle at
// the shifted positions, within the tolerances of docs/semantics.md S-32;
// without the update, init_batch returns failed_prepare (V5); a shift of
// cells shared by several sequences is rejected (S-21).
//
// Oracles (docs/semantics.md S-49):
//   - a shift of a whole sequence keeps every relative position, so a model
//     with several layers equals forward_full of the same tokens at the new
//     positions;
//   - a shift that changes relative positions (part of a sequence, seq_div,
//     the context shift that drops tokens) changes what the later layers of
//     the cached tokens would have computed; there the oracle is a one-layer
//     model, whose K and V depend only on the token and its position, and
//     ref::toy_transformer::forward_at (positions may repeat);
//   - "K = K at the new position": the stored K rows of layer 0 (which
//     depend only on token and position) are compared with the K row a fresh
//     cache stores for the same token decoded at the new position.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/ops.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/context_shift.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv_ref/toy_transformer.hpp>
#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/rng.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "eq_session.hpp"

namespace babe::kv::test {
namespace {

// Tolerance of the stored K rows against a fresh run at the new position
// (max abs difference of the dequantized K elements, which are of order 1).
// Calibrated with PShift.ToleranceCalibration (BABE_KV_PSHIFT_CALIB_SEEDS=
// 1000), see docs/semantics.md S-49.
constexpr float k_tolerance(dtype t) noexcept {
  switch (t) {
    case dtype::f32:
      return 1e-5F;
    case dtype::f16:
      return 8e-3F;
    case dtype::q8_0:
      return 6e-2F;
  }
  return 0.0F;
}

ref::toy_config toy(uint32_t n_layer, uint64_t seed, int32_t rope_mode = ref::rope_mode_norm) {
  ref::toy_config c;
  c.n_layer = n_layer;
  c.seed = seed;
  c.rope.mode = rope_mode;
  return c;
}

memory_params cache_params(dtype type_k, dtype type_v, uint32_t kv_size = 96) {
  memory_params p;
  p.kv_size = kv_size;
  p.type_k = type_k;
  p.type_v = type_v;
  return p;
}

std::vector<int32_t> token_ids(uint64_t seed, size_t n, uint32_t n_vocab) {
  testkit::rng r(seed);
  std::vector<int32_t> v(n);
  for (auto& t : v) {
    t = static_cast<int32_t>(r.below(n_vocab));
  }
  return v;
}

std::vector<pos_t> iota_pos(pos_t first, size_t n) {
  std::vector<pos_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = first + static_cast<pos_t>(i);
  }
  return v;
}

// Decodes tokens at the given positions into sequence 0, every token an
// output. Without `status` a refused batch fails the test.
std::vector<std::vector<float>> decode(const ref::toy_transformer& m, memory_i& mem,
                                       batch_allocr& balloc, const std::vector<int32_t>& ids,
                                       const std::vector<pos_t>& pos,
                                       memory_status* status = nullptr) {
  std::vector<ref::toy_token> batch;
  for (size_t i = 0; i < ids.size(); ++i) {
    batch.push_back({ids[i], pos[i], {0}, true});
  }
  ref::toy_run_options opt;
  opt.n_ubatch = 7;
  const ref::toy_decode_result r = m.decode(mem, balloc, batch, opt);
  if (status != nullptr) {
    *status = r.status;
  } else {
    EXPECT_EQ(r.status, memory_status::success);
  }
  return r.out;
}

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

bool update(memory_i& mem, const shift_fn& fn) {
  const memory_context_ptr u = mem.init_update(&fn, false);
  return u->get_status() == memory_status::success && u->apply();
}

float out_diff(const std::vector<std::vector<float>>& got,
               const std::vector<std::vector<float>>& want, size_t want_first) {
  float err = 0.0F;
  for (size_t i = 0; i < got.size(); ++i) {
    err = max_err(err, max_abs_diff(got[i], want[want_first + i]));
  }
  return err;
}

std::vector<float> k_row(const kv_cache& kv, uint32_t cell) {
  tensor_view k = kv.k_tensor(0);
  k.ne[2] = 1;
  std::vector<float> row(static_cast<size_t>(k.ne[0]));
  EXPECT_TRUE(ops::get_rows_f32(k, std::span<const uint32_t>(&cell, 1), row.data()));
  return row;
}

// Layer 0 of every occupied cell of `kv` (stream 0) against a fresh cache
// that decodes the same token alone at the cell's position; cell i holds
// cell_token[i] (cells never move).
float k_vs_fresh(const ref::toy_transformer& m, const kv_cache& kv,
                 const std::vector<int32_t>& cell_token) {
  kv_cache fresh(m.spec(), cache_params(kv.params().type_k, kv.params().type_v, 4));
  batch_allocr balloc;
  float err = 0.0F;
  for (uint32_t i = 0; i < kv.get_size() && i < cell_token.size(); ++i) {
    if (kv.cells(0).is_empty(i)) {
      continue;
    }
    (void)fresh.seq_rm(0, -1, -1);
    (void)decode(m, fresh, balloc, {cell_token[i]}, {kv.cells(0).pos_get(i)});
    uint32_t cell = 0;
    while (fresh.cells(0).is_empty(cell)) {
      ++cell;
    }
    err = max_err(err, max_abs_diff(k_row(kv, i), k_row(fresh, cell)));
  }
  return err;
}

struct shift_errors {
  float out = 0.0F;  // outputs against the oracle
  float k = 0.0F;    // stored K (layer 0) against a fresh run at the new position
};

// Whole-sequence seq_add on a model with n_layer layers: 24 tokens at
// p_first.., seq_add(0, -1, -1, d), update, 8 more tokens; compared with
// forward_full at the shifted positions.
shift_errors whole_sequence_shift(uint64_t seed, uint32_t n_layer, dtype type_k, dtype type_v,
                                  pos_t p_first, pos_t d, int32_t mode = ref::rope_mode_norm) {
  const ref::toy_transformer m(toy(n_layer, seed, mode));
  kv_cache kv(m.spec(), cache_params(type_k, type_v));
  batch_allocr balloc;
  constexpr pos_t n_prompt = 24;
  constexpr size_t n_more = 8;
  const std::vector<int32_t> ids =
      token_ids(seed * 7 + 1, static_cast<size_t>(n_prompt) + n_more, m.config().n_vocab);
  const std::vector<int32_t> prompt(ids.begin(), ids.begin() + n_prompt);
  const std::vector<int32_t> more(ids.begin() + n_prompt, ids.end());
  (void)decode(m, kv, balloc, prompt, iota_pos(p_first, prompt.size()));
  kv.seq_add(0, -1, -1, d);
  const pos_t p_new = p_first + d;
  EXPECT_EQ(kv.seq_pos_min(0), p_new);
  // V5: the pending shift blocks init_batch until init_update().apply()
  memory_status st = memory_status::success;
  (void)decode(m, kv, balloc, more, iota_pos(p_new + n_prompt, n_more), &st);
  EXPECT_EQ(st, memory_status::failed_prepare);
  EXPECT_TRUE(update(kv, rope_shift_fn(m.spec())));
  EXPECT_FALSE(kv.has_pending_shift());
  shift_errors e;
  e.k = k_vs_fresh(m, kv, prompt);
  const auto got = decode(m, kv, balloc, more, iota_pos(p_new + n_prompt, n_more));
  e.out = out_diff(got, m.forward_full(ids, iota_pos(p_new, ids.size())), prompt.size());
  kv.check_invariants();
  return e;
}

// The logical content of sequence 0: token and current position per cell.
struct logical_seq {
  std::vector<int32_t> cell_token;  // token of cell i (cells never move)
  std::vector<pos_t> pos;           // position of cell i, -1 = removed
};

// One-layer model: 40 tokens at 0.., then `op` moves positions (and updates
// the logical sequence), 6 more tokens are decoded and checked with
// forward_at of the logical sequence.
shift_errors one_layer_after(uint64_t seed, dtype type_k, dtype type_v,
                             const std::function<void(kv_cache&, logical_seq&)>& op) {
  const ref::toy_transformer m(toy(1, seed));
  kv_cache kv(m.spec(), cache_params(type_k, type_v));
  batch_allocr balloc;
  constexpr size_t n_prompt = 40;
  constexpr size_t n_more = 6;
  logical_seq ls;
  ls.cell_token = token_ids(seed * 13 + 5, n_prompt, m.config().n_vocab);
  ls.pos = iota_pos(0, n_prompt);
  (void)decode(m, kv, balloc, ls.cell_token, ls.pos);
  op(kv, ls);
  EXPECT_FALSE(kv.has_pending_shift());
  for (uint32_t i = 0; i < n_prompt; ++i) {
    EXPECT_EQ(kv.cells(0).is_empty(i) ? -1 : kv.cells(0).pos_get(i), ls.pos[i]) << "cell " << i;
  }
  shift_errors e;
  e.k = k_vs_fresh(m, kv, ls.cell_token);
  const pos_t next = kv.seq_pos_max(0) + 1;
  const std::vector<int32_t> more = token_ids(seed * 13 + 6, n_more, m.config().n_vocab);
  const auto got = decode(m, kv, balloc, more, iota_pos(next, n_more));
  std::vector<int32_t> all;
  std::vector<pos_t> all_pos;
  for (size_t i = 0; i < n_prompt; ++i) {
    if (ls.pos[i] >= 0) {
      all.push_back(ls.cell_token[i]);
      all_pos.push_back(ls.pos[i]);
    }
  }
  const size_t n_old = all.size();
  all.insert(all.end(), more.begin(), more.end());
  const std::vector<pos_t> more_pos = iota_pos(next, n_more);
  all_pos.insert(all_pos.end(), more_pos.begin(), more_pos.end());
  e.out = out_diff(got, m.forward_at(all, all_pos), n_old);
  kv.check_invariants();
  return e;
}

// The context shift of the server with n_keep / n_discard.
shift_errors context_shift_case(uint64_t seed, dtype type_k, dtype type_v, pos_t n_keep,
                                pos_t n_discard) {
  return one_layer_after(seed, type_k, type_v, [&](kv_cache& kv, logical_seq& ls) {
    const auto n_tokens = static_cast<pos_t>(ls.pos.size());
    const pos_t nd = policies::context_shift_discard(n_tokens, n_keep, n_discard);
    ASSERT_GT(nd, 0);
    ASSERT_TRUE(policies::context_shift(kv, 0, n_keep, n_discard, rope_shift_fn(kv.spec())));
    for (auto& p : ls.pos) {
      if (p >= n_keep && p < n_keep + nd) {
        p = -1;
      } else if (p >= n_keep + nd) {
        p -= nd;
      }
    }
  });
}

// seq_div(0, p0, p1, d) on a one-layer model.
shift_errors seq_div_case(uint64_t seed, dtype type_k, dtype type_v, pos_t p0, pos_t p1, int d) {
  return one_layer_after(seed, type_k, type_v, [&](kv_cache& kv, logical_seq& ls) {
    kv.seq_div(0, p0, p1, d);
    EXPECT_TRUE(kv.has_pending_shift());
    ASSERT_TRUE(update(kv, rope_shift_fn(kv.spec())));
    const pos_t lo = p0 < 0 ? 0 : p0;
    const pos_t hi = p1 < 0 ? std::numeric_limits<pos_t>::max() : p1;
    for (auto& p : ls.pos) {
      if (p >= lo && p < hi) {
        p /= d;
      }
    }
  });
}

// seq_add of a part of the sequence (a gap or an overlap of positions).
shift_errors partial_add_case(uint64_t seed, dtype type_k, dtype type_v, pos_t p0, pos_t p1,
                              pos_t delta) {
  return one_layer_after(seed, type_k, type_v, [&](kv_cache& kv, logical_seq& ls) {
    kv.seq_add(0, p0, p1, delta);
    ASSERT_TRUE(update(kv, rope_shift_fn(kv.spec())));
    for (auto& p : ls.pos) {
      if (p >= p0 && p < p1) {
        p += delta;
        if (p < 0) {
          p = -1;
        }
      }
    }
  });
}

struct dtype_case {
  dtype type_k;
  dtype type_v;
};

std::string name_of(const dtype_case& c) {
  return std::string("K_") + std::string(traits(c.type_k).name) + "_V_" +
         std::string(traits(c.type_v).name);
}

float out_tol(const dtype_case& c) {
  return std::max(tolerance(c.type_k), tolerance(c.type_v));
}

class PShift : public ::testing::TestWithParam<dtype_case> {};

TEST_P(PShift, WholeSequenceShiftEqualsForwardFullAtTheNewPositions) {
  const dtype_case c = GetParam();
  for (const uint32_t n_layer : {1U, 3U}) {
    for (const int32_t mode : {ref::rope_mode_norm, ref::rope_mode_neox}) {
      for (const auto& [p_first, d] : {std::pair<pos_t, pos_t>{0, 37}, {50, -50}, {9, -4}}) {
        const shift_errors e =
            whole_sequence_shift(17 + n_layer, n_layer, c.type_k, c.type_v, p_first, d, mode);
        EXPECT_LE(e.out, out_tol(c)) << n_layer << " layers, mode " << mode << ", d " << d;
        EXPECT_LE(e.k, k_tolerance(c.type_k)) << n_layer << " layers, mode " << mode;
      }
    }
  }
}

TEST_P(PShift, ContextShiftEqualsForwardAtTheNewPositions) {
  const dtype_case c = GetParam();
  for (const auto& [n_keep, n_discard] :
       {std::pair<pos_t, pos_t>{4, 0}, {0, 0}, {1, 10}, {10, 29}}) {
    const shift_errors e = context_shift_case(3, c.type_k, c.type_v, n_keep, n_discard);
    EXPECT_LE(e.out, out_tol(c)) << n_keep << " / " << n_discard;
    EXPECT_LE(e.k, k_tolerance(c.type_k)) << n_keep << " / " << n_discard;
  }
}

TEST_P(PShift, SeqDivEqualsForwardAtTheNewPositions) {
  const dtype_case c = GetParam();
  for (const auto& [p0, p1, d] :
       {std::tuple<pos_t, pos_t, int>{8, 24, 3}, {-1, -1, 2}, {30, -1, 4}}) {
    const shift_errors e = seq_div_case(5, c.type_k, c.type_v, p0, p1, d);
    EXPECT_LE(e.out, out_tol(c)) << p0 << " " << p1 << " / " << d;
    EXPECT_LE(e.k, k_tolerance(c.type_k)) << p0 << " " << p1 << " / " << d;
  }
}

TEST_P(PShift, PartialSeqAddEqualsForwardAtTheNewPositions) {
  const dtype_case c = GetParam();
  // a gap after position 20; an overlap (merged positions); negative
  // positions clear the cells
  for (const auto& [p0, p1, delta] :
       {std::tuple<pos_t, pos_t, pos_t>{20, 40, 11}, {25, 40, -5}, {0, 10, -6}}) {
    const shift_errors e = partial_add_case(7, c.type_k, c.type_v, p0, p1, delta);
    EXPECT_LE(e.out, out_tol(c)) << p0 << " " << p1 << " + " << delta;
    EXPECT_LE(e.k, k_tolerance(c.type_k)) << p0 << " " << p1 << " + " << delta;
  }
}

INSTANTIATE_TEST_SUITE_P(AllTypes, PShift,
                         ::testing::Values(dtype_case{dtype::f32, dtype::f32},
                                           dtype_case{dtype::f16, dtype::f16},
                                           dtype_case{dtype::q8_0, dtype::q8_0},
                                           dtype_case{dtype::q8_0, dtype::f16}),
                         [](const auto& tp) { return name_of(tp.param); });

// Random sequences of decodes, seq_add, seq_div, context shifts and tail
// removals on a one-layer model; every decode is compared with forward_at of
// the logical sequence, and a decode while a shift is pending must fail (V5).
TEST(PShiftRandom, OpsOnOneLayerEqualForwardAt) {
  const uint64_t base = testkit::mix64(testkit::env_seed() ^ testkit::hash_name("PShiftRandom"));
  const uint32_t n_cases = std::max<uint32_t>(1, testkit::env_iters() / 10);
  const std::array<dtype, 3> types{dtype::f32, dtype::f16, dtype::q8_0};
  float worst = 0.0F;
  for (uint32_t cs = 0; cs < n_cases; ++cs) {
    const uint64_t seed = testkit::mix64(base + cs);
    testkit::rng r(seed);
    const dtype t = types[r.below(3)];
    const ref::toy_transformer m(
        toy(1, seed, r.percent(50) ? ref::rope_mode_norm : ref::rope_mode_neox));
    kv_cache kv(m.spec(), cache_params(t, t, 64));
    const shift_fn fn = rope_shift_fn(m.spec());
    batch_allocr balloc;
    std::vector<int32_t> tok;  // logical sequence
    std::vector<pos_t> pos;
    const std::string where = "case seed " + testkit::hex(seed) + ", " + testkit::env_description();
    for (int step = 0; step < 24; ++step) {
      const uint32_t what = r.below(100);
      const pos_t pmax = kv.seq_pos_max(0);
      if (what < 40 || pmax < 0) {
        // decode 1..6 tokens after the last position, unless the cache is full
        const auto n = static_cast<size_t>(r.range(1, 6));
        if (kv.cells(0).get_used() + n > kv.get_size()) {
          (void)kv.seq_rm(0, -1, -1);
          tok.clear();
          pos.clear();
          continue;
        }
        const std::vector<int32_t> ids = token_ids(r.next(), n, m.config().n_vocab);
        const std::vector<pos_t> p = iota_pos(pmax + 1, n);
        const bool pending = kv.has_pending_shift();
        memory_status st = memory_status::success;
        const auto got = decode(m, kv, balloc, ids, p, &st);
        if (pending) {
          ASSERT_EQ(st, memory_status::failed_prepare) << where;  // V5
          ASSERT_TRUE(update(kv, fn)) << where;
          continue;
        }
        ASSERT_EQ(st, memory_status::success) << where;
        const size_t n_old = tok.size();
        tok.insert(tok.end(), ids.begin(), ids.end());
        pos.insert(pos.end(), p.begin(), p.end());
        const float err = out_diff(got, m.forward_at(tok, pos), n_old);
        worst = max_err(worst, err);
        ASSERT_LE(err, tolerance(t)) << where << ", step " << step;
      } else if (what < 60) {
        const pos_t p0 = r.range(-1, pmax);
        const pos_t p1 = r.percent(30) ? -1 : r.range(p0 < 0 ? 0 : p0, pmax + 1);
        const pos_t delta = r.range(-8, 8);
        kv.seq_add(0, p0, p1, delta);
        const pos_t lo = std::max<pos_t>(p0, 0);
        const pos_t hi = p1 < 0 ? std::numeric_limits<pos_t>::max() : p1;
        if (delta != 0 && lo < hi) {
          std::vector<int32_t> t2;
          std::vector<pos_t> p2;
          for (size_t i = 0; i < tok.size(); ++i) {
            pos_t q = pos[i];
            if (q >= lo && q < hi) {
              q += delta;
            }
            if (q >= 0) {
              t2.push_back(tok[i]);
              p2.push_back(q);
            }
          }
          tok = t2;
          pos = p2;
        }
      } else if (what < 70) {
        const pos_t p0 = r.range(-1, pmax);
        const pos_t p1 = r.percent(30) ? -1 : r.range(p0 < 0 ? 0 : p0, pmax + 1);
        const int d = r.range(1, 4);
        kv.seq_div(0, p0, p1, d);
        const pos_t lo = std::max<pos_t>(p0, 0);
        const pos_t hi = p1 < 0 ? std::numeric_limits<pos_t>::max() : p1;
        if (d != 1 && lo < hi) {
          for (auto& q : pos) {
            if (q >= lo && q < hi) {
              q /= d;
            }
          }
        }
      } else if (what < 80) {
        // the context shift (it also applies a pending shift)
        const pos_t n_keep = r.range(0, 6);
        const pos_t n_discard = r.range(0, 5);
        const pos_t n_tokens = pmax + 1;
        const pos_t nd = policies::context_shift_discard(n_tokens, n_keep, n_discard);
        ASSERT_TRUE(policies::context_shift(kv, 0, n_keep, n_discard, fn)) << where;
        std::vector<int32_t> t2;
        std::vector<pos_t> p2;
        for (size_t i = 0; i < tok.size(); ++i) {
          pos_t q = pos[i];
          if (q >= n_keep && q < n_keep + nd) {
            continue;
          }
          if (q >= n_keep + nd && q < n_tokens) {
            q -= nd;
          }
          t2.push_back(tok[i]);
          p2.push_back(q);
        }
        tok = t2;
        pos = p2;
        EXPECT_FALSE(kv.has_pending_shift()) << where;
      } else if (what < 90) {
        if (!kv.has_pending_shift()) {
          EXPECT_EQ(kv.init_update(&fn, false)->get_status(), memory_status::no_update);
        } else {
          ASSERT_TRUE(update(kv, fn)) << where;
        }
      } else {
        const pos_t p0 = r.range(0, pmax + 1);
        ASSERT_TRUE(kv.seq_rm(0, p0, -1));
        std::vector<int32_t> t2;
        std::vector<pos_t> p2;
        for (size_t i = 0; i < tok.size(); ++i) {
          if (pos[i] < p0) {
            t2.push_back(tok[i]);
            p2.push_back(pos[i]);
          }
        }
        tok = t2;
        pos = p2;
      }
      kv.check_invariants();
      ASSERT_EQ(kv.cells(0).get_used(), tok.size()) << where << ", step " << step;
    }
  }
  std::cout << "[ p-shift  ] " << n_cases << " random cases, largest output error " << worst
            << '\n';
}

// S-21: a shift of a cell that several sequences share is rejected before
// anything changes; the context shift reports false and changes nothing.
TEST(PShiftShared, ShiftOfSharedCellsIsRejected) {
  const ref::toy_transformer m(toy(2, 11));
  memory_params p = cache_params(dtype::f16, dtype::f16, 64);
  p.unified = true;
  p.n_seq_max = 2;
  kv_cache kv(m.spec(), p);
  batch_allocr balloc;
  (void)decode(m, kv, balloc, token_ids(1, 20, 64), iota_pos(0, 20));
  kv.seq_cp(0, 1, 0, 10);  // cells 0..9 shared by 0 and 1
  buffer_writer before;
  kv.state_write(before);
  const uint64_t digest = kv.state_digest();
  try {
    kv.seq_add(0, 5, -1, -3);
    ADD_FAILURE() << "seq_add on shared cells did not throw";
  } catch (const error& e) {
    EXPECT_EQ(e.code(), errc::unsupported);
  }
  EXPECT_EQ(code_of([&] { kv.seq_div(1, -1, -1, 2); }), errc::unsupported);
  EXPECT_FALSE(policies::context_shift(kv, 0, 2, 4, rope_shift_fn(m.spec())));
  EXPECT_EQ(kv.state_digest(), digest);
  EXPECT_FALSE(kv.has_pending_shift());
  buffer_writer after;
  kv.state_write(after);
  EXPECT_EQ(before.data(), after.data());
  // the unshared tail can be shifted
  kv.seq_add(0, 10, -1, 5);
  EXPECT_TRUE(update(kv, rope_shift_fn(m.spec())));
  EXPECT_EQ(kv.seq_pos_max(0), 24);
  kv.check_invariants();
}

// The measurement behind k_tolerance and the check of the output tolerances
// (docs/semantics.md S-49): BABE_KV_PSHIFT_CALIB_SEEDS model seeds (default
// 4), each with every case of the tests above.
TEST(PShift, ToleranceCalibration) {
  uint32_t n_seeds = 4;
  if (const char* e = std::getenv("BABE_KV_PSHIFT_CALIB_SEEDS"); e != nullptr) {
    n_seeds = static_cast<uint32_t>(std::max(1L, std::strtol(e, nullptr, 10)));
  }
  for (const dtype t : {dtype::f32, dtype::f16, dtype::q8_0}) {
    shift_errors worst;
    auto acc = [&](const shift_errors& e) {
      worst.out = max_err(worst.out, e.out);
      worst.k = max_err(worst.k, e.k);
    };
    for (uint32_t s = 1; s <= n_seeds; ++s) {
      for (const int32_t mode : {ref::rope_mode_norm, ref::rope_mode_neox}) {
        acc(whole_sequence_shift(s, 3, t, t, 0, 37, mode));
        acc(whole_sequence_shift(s, 2, t, t, 50, -50, mode));
      }
      acc(context_shift_case(s, t, t, 4, 0));
      acc(context_shift_case(s, t, t, 0, 17));
      acc(seq_div_case(s, t, t, -1, -1, 2));
      acc(seq_div_case(s, t, t, 8, 24, 3));
      acc(partial_add_case(s, t, t, 25, 40, -5));
    }
    std::cout << "[ p-shift  ] " << traits(t).name << ": " << n_seeds
              << " seeds, largest output error " << worst.out << " (tolerance " << tolerance(t)
              << "), largest K error " << worst.k << " (tolerance " << k_tolerance(t) << ")\n";
    EXPECT_LE(worst.out, tolerance(t)) << traits(t).name;
    EXPECT_LE(worst.k, k_tolerance(t)) << traits(t).name;
  }
}

// --- kv_iswa (M8) ----------------------------------------------------------

// iSWA toy model: layers alternate sliding-window (even il, window n_swa) and
// full attention, so layer 0 is a SWA layer whose K depends only on token and
// position.
ref::toy_config iswa_toy(uint32_t n_layer, uint64_t seed, uint32_t n_swa) {
  ref::toy_config c = toy(n_layer, seed);
  c.swa = swa_type::standard;
  c.n_swa = n_swa;
  c.swa_layers.assign(n_layer, false);
  for (uint32_t il = 0; il < n_layer; il += 2) {
    c.swa_layers[il] = true;
  }
  return c;
}

memory_params iswa_params(dtype t, bool swa_full) {
  memory_params p = cache_params(t, t, 96);
  p.n_ubatch = 8;
  p.swa_full = swa_full;
  return p;
}

// K of layer 0 (the SWA child) of every occupied SWA cell against a fresh
// kv_iswa that decodes the cell's token alone at the cell's position.
// token_at[p - pos_offset] is the token at position p.
float swa_k_vs_fresh(const ref::toy_transformer& m, const kv_cache_iswa& mem,
                     const std::vector<int32_t>& token_at, pos_t pos_offset) {
  const kv_cache& w = *mem.get_swa();
  float err = 0.0F;
  batch_allocr balloc;
  for (uint32_t i = 0; i < w.get_size(); ++i) {
    if (w.cells(0).is_empty(i)) {
      continue;
    }
    const pos_t p = w.cells(0).pos_get(i);
    kv_cache_iswa fresh(m.spec(), iswa_params(w.params().type_k, false));
    (void)decode(m, fresh, balloc, {token_at.at(static_cast<size_t>(p - pos_offset))}, {p});
    uint32_t cell = 0;
    while (fresh.get_swa()->cells(0).is_empty(cell)) {
      ++cell;
    }
    err = max_err(err, max_abs_diff(k_row(w, i), k_row(*fresh.get_swa(), cell)));
  }
  return err;
}

class PShiftIswa : public ::testing::TestWithParam<dtype_case> {};

// With swa_full the children have equal sizes and the composite can shift: a
// whole-sequence shift keeps every relative position (also inside the
// window), so the outputs equal forward_full at the new positions, and the
// SWA layer's K equals a fresh run at the new position.
TEST_P(PShiftIswa, WholeSequenceShiftWithSwaFull) {
  const dtype t = GetParam().type_k;
  for (const auto& [p_first, d] : {std::pair<pos_t, pos_t>{0, 37}, {50, -50}}) {
    const ref::toy_transformer m(iswa_toy(3, 23, 6));
    kv_cache_iswa mem(m.spec(), iswa_params(t, true));
    ASSERT_TRUE(mem.get_can_shift());
    batch_allocr balloc;
    const std::vector<int32_t> ids = token_ids(91, 32, m.config().n_vocab);
    const std::vector<int32_t> prompt(ids.begin(), ids.begin() + 24);
    const std::vector<int32_t> more(ids.begin() + 24, ids.end());
    (void)decode(m, mem, balloc, prompt, iota_pos(p_first, prompt.size()));
    mem.seq_add(0, -1, -1, d);
    const pos_t p_new = p_first + d;
    EXPECT_EQ(mem.seq_pos_max(0), p_new + 23);
    memory_status st = memory_status::success;
    (void)decode(m, mem, balloc, more, iota_pos(p_new + 24, more.size()), &st);
    EXPECT_EQ(st, memory_status::failed_prepare);  // V5
    ASSERT_TRUE(update(mem, rope_shift_fn(m.spec())));
    EXPECT_LE(swa_k_vs_fresh(m, mem, prompt, p_new), k_tolerance(t));
    const auto got = decode(m, mem, balloc, more, iota_pos(p_new + 24, more.size()));
    EXPECT_LE(out_diff(got, m.forward_full(ids, iota_pos(p_new, ids.size())), prompt.size()),
              tolerance(t))
        << "shift " << d;
    mem.check_invariants();
  }
}

// The server's context shift on kv_iswa: with swa_full it moves both children
// (the SWA layer's K equals a fresh run at the new position); without
// swa_full get_can_shift() is false and context_shift refuses, unchanged.
TEST_P(PShiftIswa, ContextShiftNeedsSwaFull) {
  const dtype t = GetParam().type_k;
  const ref::toy_transformer m(iswa_toy(2, 29, 8));
  const std::vector<int32_t> ids = token_ids(93, 40, m.config().n_vocab);
  for (const bool swa_full : {false, true}) {
    SCOPED_TRACE(swa_full ? "swa_full" : "small swa");
    kv_cache_iswa mem(m.spec(), iswa_params(t, swa_full));
    batch_allocr balloc;
    (void)decode(m, mem, balloc, ids, iota_pos(0, ids.size()));
    const uint64_t digest = mem.state_digest();
    const bool ok = policies::context_shift(mem, 0, 4, 10, rope_shift_fn(m.spec()));
    EXPECT_EQ(ok, swa_full);
    if (!ok) {
      EXPECT_EQ(mem.state_digest(), digest);
      continue;
    }
    EXPECT_FALSE(mem.get_base()->has_pending_shift());
    EXPECT_FALSE(mem.get_swa()->has_pending_shift());
    EXPECT_EQ(mem.seq_pos_max(0), 29);
    EXPECT_EQ(mem.get_base()->seq_pos_min(0), 0);  // n_keep 4 kept in the base child
    // position p now holds token p (p < 4) or token p + 10 (moved)
    std::vector<int32_t> now(ids.begin(), ids.begin() + 4);
    now.insert(now.end(), ids.begin() + 14, ids.end());
    EXPECT_LE(swa_k_vs_fresh(m, mem, now, 0), k_tolerance(t));
    // decoding continues at the shifted position
    const auto more = token_ids(94, 3, m.config().n_vocab);
    memory_status st = memory_status::failed_prepare;
    (void)decode(m, mem, balloc, more, iota_pos(30, 3), &st);
    EXPECT_EQ(st, memory_status::success);
    mem.check_invariants();
  }
}

INSTANTIATE_TEST_SUITE_P(AllTypes, PShiftIswa,
                         ::testing::Values(dtype_case{dtype::f32, dtype::f32},
                                           dtype_case{dtype::f16, dtype::f16},
                                           dtype_case{dtype::q8_0, dtype::q8_0}),
                         [](const auto& tp) { return name_of(tp.param); });

}  // namespace
}  // namespace babe::kv::test
