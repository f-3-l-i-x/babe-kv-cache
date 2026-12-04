// toy_transformer (babe_kv_ref, docs/plan.md 13.1): determinism, causality of
// forward_full, the spec it describes, and the engine-like decode path
// (statuses, outputs, refusals). Equivalence with the cache: P-EQ
// (tests/property/prop_eq_test.cpp).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv_ref/toy_transformer.hpp>

#include <cmath>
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

errc code_of(const auto& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

TEST(ToyTransformer, DeterministicFromTheSeed) {
  ref::toy_config c;
  const ref::toy_transformer a(c);
  const ref::toy_transformer b(c);
  c.seed = 2;
  const ref::toy_transformer other(c);
  const auto x = ids(12);
  const auto out = a.forward_full(x);
  ASSERT_EQ(out.size(), 12u);
  ASSERT_EQ(out[0].size(), 64u);
  EXPECT_EQ(b.forward_full(x), out);
  EXPECT_NE(other.forward_full(x), out);
  // outputs are RMS-normalised
  for (const auto& o : out) {
    float ss = 0.0f;
    for (const float v : o) {
      ASSERT_TRUE(std::isfinite(v));
      ss += v * v;
    }
    EXPECT_NEAR(ss / 64.0f, 1.0f, 1e-3f);
  }
}

TEST(ToyTransformer, ForwardFullIsCausal) {
  const ref::toy_transformer m{ref::toy_config{}};
  const auto x = ids(20);
  const auto full = m.forward_full(x);
  const auto prefix = m.forward_full(std::vector<int32_t>(x.begin(), x.begin() + 7));
  for (size_t i = 0; i < prefix.size(); ++i) {
    EXPECT_EQ(prefix[i], full[i]) << i;
  }
  // the position matters (RoPE): the same tokens later in the sequence differ
  std::vector<pos_t> shifted(20);
  for (size_t i = 0; i < 20; ++i) {
    shifted[i] = static_cast<pos_t>(i + 5);
  }
  EXPECT_NE(m.forward_full(x, shifted)[3], full[3]);
}

TEST(ToyTransformer, SpecAndInvalidInput) {
  ref::toy_config c;
  c.n_layer = 3;
  c.swa = swa_type::standard;
  c.n_swa = 4;
  c.swa_layers = {false, true, false};
  const ref::toy_transformer m(c);
  const model_memory_spec s = m.spec();
  ASSERT_EQ(s.layers.size(), 3u);
  EXPECT_EQ(s.layers[0].kind, layer_kind::attn_full);
  EXPECT_EQ(s.layers[1].kind, layer_kind::attn_swa);
  EXPECT_EQ(s.n_embd_k_gqa(0), 64u);
  EXPECT_EQ(s.swa, swa_type::standard);
  EXPECT_EQ(s.n_swa, 4u);
  ASSERT_TRUE(s.rope.has_value());
  EXPECT_EQ(s.rope.value_or(rope_spec{}).n_rot, 32);
  EXPECT_EQ(s.classify(), memory_kind::attention_swa);

  EXPECT_EQ(code_of([&] { (void)m.forward_full(std::vector<int32_t>{64}); }), errc::invalid_arg);
  const std::vector<int32_t> two{1, 2};
  EXPECT_EQ(code_of([&] { (void)m.forward_full(two, std::vector<pos_t>{3, 3}); }),
            errc::invalid_arg);
  ref::toy_config bad;
  bad.n_head = 3;  // not a multiple of n_head_kv
  EXPECT_EQ(code_of([&] { ref::toy_transformer t(bad); }), errc::invalid_arg);
}

TEST(ToyTransformer, DecodeReturnsOutputsOfOutputTokensOnly) {
  const ref::toy_transformer m{ref::toy_config{}};
  memory_params p;
  p.kv_size = 32;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  kv_cache kv(m.spec(), p);
  batch_allocr balloc;
  std::vector<ref::toy_token> batch;
  const auto x = ids(6);
  for (uint32_t i = 0; i < 6; ++i) {
    batch.push_back({x[i], static_cast<pos_t>(i), {0}, i % 2 == 1});
  }
  ref::toy_run_options opt;
  opt.n_ubatch = 4;
  const auto r = m.decode(kv, balloc, batch, opt);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.n_ubatches, 2u);
  const auto full = m.forward_full(x);
  for (uint32_t i = 0; i < 6; ++i) {
    if (i % 2 == 1) {
      EXPECT_EQ(r.out[i], full[i]) << i;  // f32 cache, cells in position order
    } else {
      EXPECT_TRUE(r.out[i].empty());
    }
  }
}

TEST(ToyTransformer, DecodeReportsFailedPrepareAndRefusals) {
  const ref::toy_transformer m{ref::toy_config{}};
  memory_params p;
  p.kv_size = 4;
  kv_cache small(m.spec(), p);
  batch_allocr balloc;
  std::vector<ref::toy_token> batch;
  for (uint32_t i = 0; i < 5; ++i) {
    batch.push_back({1, static_cast<pos_t>(i), {0}, true});
  }
  EXPECT_EQ(m.decode(small, balloc, batch).status, memory_status::failed_prepare);
  // a memory without layer 1: the engine cannot write its K/V
  kv_cache half(m.spec(), p, [](int32_t il) { return il == 0; });
  batch.resize(2);
  EXPECT_EQ(code_of([&] { (void)m.decode(half, balloc, batch); }), errc::internal);
}

}  // namespace
}  // namespace babe::kv::test
