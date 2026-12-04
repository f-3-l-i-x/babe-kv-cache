// toy_recurrent (babe_kv_ref, docs/plan.md 13.1): determinism, causality of
// forward_full, the spec it describes, and the engine-like decode path on a
// memory_recurrent (one sequence in several ubatch sizes, several sequences
// in one equal split, seq_cp branching with copy-on-write, seq_rm of whole
// sequences). The randomised equivalence property is P-REC
// (tests/property/prop_rec_test.cpp).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv_ref/toy_recurrent.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace babe::kv::test {
namespace {

std::vector<int32_t> ids(uint32_t n, int32_t salt = 0) {
  std::vector<int32_t> t(n);
  for (uint32_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>((i * 13 + static_cast<uint32_t>(salt) * 5 + 1) % 64);
  }
  return t;
}

memory_params rec_params(uint32_t n_seq_max, uint32_t n_ubatch = 512) {
  memory_params p;
  p.n_seq_max = n_seq_max;
  p.n_ubatch = n_ubatch;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

std::vector<ref::toy_rec_token> run(const std::vector<int32_t>& t, size_t from, size_t to,
                                    seq_id_t seq) {
  std::vector<ref::toy_rec_token> b;
  for (size_t i = from; i < to; ++i) {
    b.push_back({t[i], static_cast<pos_t>(i), {seq}, true});
  }
  return b;
}

float max_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }
  float m = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::fmax(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

constexpr float tol = 1e-5F;  // S-32, f32

TEST(ToyRecurrent, DeterministicAndCausal) {
  ref::toy_recurrent_config c;
  const ref::toy_recurrent a(c);
  const ref::toy_recurrent b(c);
  c.seed = 2;
  const ref::toy_recurrent other(c);
  const auto x = ids(20);
  const auto out = a.forward_full(x);
  ASSERT_EQ(out.size(), 20U);
  ASSERT_EQ(out[0].size(), 16U);
  EXPECT_EQ(b.forward_full(x), out);
  EXPECT_NE(other.forward_full(x), out);
  const auto prefix = a.forward_full(std::vector<int32_t>(x.begin(), x.begin() + 7));
  for (size_t i = 0; i < prefix.size(); ++i) {
    EXPECT_EQ(prefix[i], out[i]) << i;
  }
  // the state matters: the same token after another history differs
  std::vector<int32_t> y = x;
  y[2] = (y[2] + 1) % 64;
  EXPECT_NE(a.forward_full(y)[10], out[10]);
  for (const auto& o : out) {
    for (const float v : o) {
      ASSERT_TRUE(std::isfinite(v));
    }
  }
}

TEST(ToyRecurrent, SpecAndInvalidConfig) {
  ref::toy_recurrent_config c;
  c.n_layer = 3;
  c.d_inner = 6;
  c.d_conv = 3;
  c.d_state = 5;
  const ref::toy_recurrent m(c);
  const model_memory_spec s = m.spec();
  ASSERT_EQ(s.layers.size(), 3U);
  EXPECT_EQ(s.classify(), memory_kind::recurrent);
  for (const layer_spec& l : s.layers) {
    EXPECT_EQ(l.kind, layer_kind::recurrent);
    EXPECT_EQ(l.n_embd_r, 12U);  // (d_conv - 1) * d_inner
    EXPECT_EQ(l.n_embd_s, 30U);  // d_inner * d_state
  }
  c.d_conv = 1;
  EXPECT_THROW(ref::toy_recurrent{c}, error);
  EXPECT_THROW(static_cast<void>(m.forward_full(std::vector<int32_t>{64})), error);
}

TEST(ToyRecurrent, DecodeEqualsForwardFullForEveryUbatchSize) {
  const ref::toy_recurrent m{ref::toy_recurrent_config{}};
  const auto x = ids(23);
  const auto full = m.forward_full(x);
  for (const uint32_t n_ub : {1U, 3U, 16U}) {
    memory_recurrent mem(m.spec(), rec_params(1));
    batch_allocr balloc;
    ref::toy_rec_options opt;
    opt.n_ubatch = n_ub;
    // a prompt of 15, then single tokens
    const auto r = m.decode(mem, balloc, run(x, 0, 15, 0), opt);
    ASSERT_EQ(r.status, memory_status::success);
    EXPECT_EQ(r.n_ubatches, (15 + n_ub - 1) / n_ub);
    for (size_t i = 0; i < 15; ++i) {
      EXPECT_LE(max_err(r.out[i], full[i]), tol) << "n_ubatch " << n_ub << " token " << i;
    }
    for (size_t i = 15; i < x.size(); ++i) {
      const auto one = m.decode(mem, balloc, run(x, i, i + 1, 0), opt);
      ASSERT_EQ(one.status, memory_status::success);
      EXPECT_LE(max_err(one.out[0], full[i]), tol) << "n_ubatch " << n_ub << " token " << i;
    }
    EXPECT_EQ(mem.seq_pos_max(0), 22);
  }
}

TEST(ToyRecurrent, SeveralSequencesInOneEqualSplit) {
  const ref::toy_recurrent m{ref::toy_recurrent_config{}};
  const std::vector<std::vector<int32_t>> x{ids(9, 1), ids(9, 2), ids(9, 3)};
  memory_recurrent mem(m.spec(), rec_params(3));
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_seq_max = 3;
  opt.n_ubatch = 6;
  // interleaved: token i of sequence 0, 1, 2, ... (equal split: 3 sets of 2)
  std::vector<ref::toy_rec_token> b;
  for (size_t i = 0; i < 6; ++i) {
    for (seq_id_t s = 0; s < 3; ++s) {
      b.push_back({x[static_cast<size_t>(s)][i], static_cast<pos_t>(i), {s}, true});
    }
  }
  const auto r = m.decode(mem, balloc, b, opt);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.n_ubatches, 3U);
  for (seq_id_t s = 0; s < 3; ++s) {
    const auto full = m.forward_full(x[static_cast<size_t>(s)]);
    for (size_t i = 0; i < 6; ++i) {
      EXPECT_LE(max_err(r.out[i * 3 + static_cast<size_t>(s)], full[i]), tol)
          << "seq " << s << " token " << i;
    }
  }
  // continue every sequence by itself
  for (seq_id_t s = 0; s < 3; ++s) {
    const auto& xs = x[static_cast<size_t>(s)];
    const auto one = m.decode(mem, balloc, run(xs, 6, 9, s), opt);
    ASSERT_EQ(one.status, memory_status::success);
    const auto full = m.forward_full(xs);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_LE(max_err(one.out[i], full[6 + i]), tol) << "seq " << s;
    }
  }
  mem.check_invariants();
}

TEST(ToyRecurrent, SeqCpBranchesWithCopyOnWrite) {
  const ref::toy_recurrent m{ref::toy_recurrent_config{}};
  const auto common = ids(10, 4);
  memory_recurrent mem(m.spec(), rec_params(3));
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_seq_max = 3;
  ASSERT_EQ(m.decode(mem, balloc, run(common, 0, 10, 0), opt).status, memory_status::success);
  mem.seq_cp(0, 1, -1, -1);
  mem.seq_cp(0, 2, -1, -1);
  EXPECT_EQ(mem.get_used(), 1U);  // one shared state
  // three continuations of the same prefix
  for (seq_id_t s : {1, 0, 2}) {
    std::vector<int32_t> branch = common;
    for (int i = 0; i < 4; ++i) {
      branch.push_back((s * 17 + i * 3 + 2) % 64);
    }
    const auto r = m.decode(mem, balloc, run(branch, 10, 14, s), opt);
    ASSERT_EQ(r.status, memory_status::success);
    const auto full = m.forward_full(branch);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_LE(max_err(r.out[i], full[10 + i]), tol) << "branch " << s << " token " << i;
    }
  }
  EXPECT_EQ(mem.get_used(), 3U);
  mem.check_invariants();
}

TEST(ToyRecurrent, SeqRmOfAWholeSequenceStartsOver) {
  const ref::toy_recurrent m{ref::toy_recurrent_config{}};
  const auto a = ids(12, 5);
  const auto b = ids(8, 6);
  memory_recurrent mem(m.spec(), rec_params(2));
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_seq_max = 2;
  ASSERT_EQ(m.decode(mem, balloc, run(a, 0, 12, 0), opt).status, memory_status::success);
  ASSERT_EQ(m.decode(mem, balloc, run(b, 0, 8, 1), opt).status, memory_status::success);
  // a suffix cannot be removed from a recurrent state
  EXPECT_FALSE(mem.seq_rm(0, 6, -1));
  ASSERT_TRUE(mem.seq_rm(0, -1, -1));
  EXPECT_EQ(mem.seq_pos_max(0), -1);
  // a fresh state: equals forward_full of the new tokens alone
  const auto c = ids(7, 7);
  const auto r = m.decode(mem, balloc, run(c, 0, 7, 0), opt);
  ASSERT_EQ(r.status, memory_status::success);
  const auto full = m.forward_full(c);
  for (size_t i = 0; i < c.size(); ++i) {
    EXPECT_LE(max_err(r.out[i], full[i]), tol) << i;
  }
  // sequence 1 was not touched
  std::vector<int32_t> b2 = b;
  b2.push_back(9);
  const auto r1 = m.decode(mem, balloc, run(b2, 8, 9, 1), opt);
  ASSERT_EQ(r1.status, memory_status::success);
  EXPECT_LE(max_err(r1.out[0], m.forward_full(b2)[8]), tol);
}

TEST(ToyRecurrent, SharedTokensNeedEmbdAll) {
  // a token of two sequences: one state for both (they share its cell);
  // the sequential equal split cannot take it (failed_prepare), split_seq can
  const ref::toy_recurrent m{ref::toy_recurrent_config{}};
  const auto x = ids(6, 8);
  memory_recurrent mem(m.spec(), rec_params(2));
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_seq_max = 2;
  std::vector<ref::toy_rec_token> b;
  for (size_t i = 0; i < 4; ++i) {
    b.push_back({x[i], static_cast<pos_t>(i), {0, 1}, true});
  }
  EXPECT_EQ(m.decode(mem, balloc, b, opt).status, memory_status::failed_prepare);
  EXPECT_EQ(mem.get_used(), 0U);
  opt.embd_all = true;
  const auto r = m.decode(mem, balloc, b, opt);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(mem.get_used(), 1U);
  EXPECT_EQ(mem.tail(0), mem.tail(1));
  const auto full = m.forward_full(x);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_LE(max_err(r.out[i], full[i]), tol) << i;
  }
  opt.embd_all = false;
  for (seq_id_t s : {0, 1}) {
    const auto one = m.decode(mem, balloc, run(x, 4, 6, s), opt);
    ASSERT_EQ(one.status, memory_status::success);
    EXPECT_LE(max_err(one.out[1], full[5]), tol) << "seq " << s;
  }
  EXPECT_EQ(mem.get_used(), 2U);
}

}  // namespace
}  // namespace babe::kv::test
