// Reference attention sanity (docs/plan.md 13.1, 13.7): softmax rows sum to 1,
// masked keys get weight 0, GQA mapping, scale, dense == skipping on clean
// data, NaN poison (skipping stays finite, dense turns NaN, zeroed buffers keep
// dense finite), every K/V dtype and the transposed V layout.
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/ops.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/attention.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace bk = babe::kv;
namespace ref = babe::kv::ref;

namespace {

constexpr float neg_inf = -std::numeric_limits<float>::infinity();

struct setup {
  uint32_t n_head = 8, n_head_kv = 2, head_dim = 64, n_tokens = 4, n_kv = 10;
  bk::dtype type = bk::dtype::f32;
  std::vector<float> q;
  std::vector<float> mask;
  bk::buffer buf{1 << 20, bk::default_allocator()};
  bk::tensor_view k, v;

  explicit setup(bk::dtype t = bk::dtype::f32, uint32_t n_kv_cells = 10)
      : n_kv(n_kv_cells), type(t) {
    q.resize(static_cast<size_t>(n_tokens) * n_head * head_dim);
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = static_cast<float>(static_cast<int>(i * 37 % 41) - 20) / 32.0f;
    }
    const int64_t n_embd = static_cast<int64_t>(n_head_kv) * head_dim;
    const size_t rb = bk::row_bytes(t, n_embd);
    k = bk::tensor_view::contiguous(buf.data(), t,
                                    {head_dim, n_head_kv, static_cast<int64_t>(n_kv), 1});
    v = bk::tensor_view::contiguous(buf.data() + rb * n_kv, t,
                                    {head_dim, n_head_kv, static_cast<int64_t>(n_kv), 1});
    std::vector<float> row(static_cast<size_t>(n_embd));
    for (uint32_t c = 0; c < n_kv; ++c) {
      for (int64_t j = 0; j < n_embd; ++j) {
        row[static_cast<size_t>(j)] =
            static_cast<float>((int64_t{c} * 13 + j * 7) % 29) / 16.0f - 0.9f;
      }
      bk::from_f32(t, row.data(), k.row(0, c), n_embd);
      for (int64_t j = 0; j < n_embd; ++j) {
        row[static_cast<size_t>(j)] =
            static_cast<float>((int64_t{c} * 5 + j * 3) % 23) / 8.0f - 1.4f;
      }
      bk::from_f32(t, row.data(), v.row(0, c), n_embd);
    }
    // causal: token t sees cells 0 .. n_kv - n_tokens + t
    mask.assign(static_cast<size_t>(n_tokens) * n_kv, 0.0f);
    for (uint32_t tk = 0; tk < n_tokens; ++tk) {
      for (uint32_t c = 0; c < n_kv; ++c) {
        if (c > n_kv - n_tokens + tk) {
          mask[tk * n_kv + c] = neg_inf;
        }
      }
    }
  }

  [[nodiscard]] ref::attention_args args() const {
    ref::attention_args a;
    a.q = q.data();
    a.n_tokens = n_tokens;
    a.n_head = n_head;
    a.k = k;
    a.v = v;
    a.mask = mask.data();
    a.mask_row_stride = n_kv;
    a.scale = ref::default_scale(head_dim);
    return a;
  }
};

TEST(RefAttention, ScaleAndGqaMapping) {
  EXPECT_NEAR(ref::default_scale(128), 0.08838834764831845, 1e-8);
  EXPECT_EQ(ref::default_scale(128), 1.0f / std::sqrt(128.0f));
  EXPECT_EQ(ref::default_scale(64), 0.125f);
  // board: 32 query heads, 8 KV heads
  for (uint32_t h = 0; h < 4; ++h) {
    EXPECT_EQ(ref::gqa_kv_head(h, 32, 8), 0u);
  }
  for (uint32_t h = 28; h < 32; ++h) {
    EXPECT_EQ(ref::gqa_kv_head(h, 32, 8), 7u);
  }
  EXPECT_EQ(ref::gqa_kv_head(5, 8, 8), 5u);  // MHA
  EXPECT_EQ(ref::gqa_kv_head(7, 8, 1), 0u);  // MQA
}

TEST(RefAttention, SoftmaxRowsSumToOneAndMaskedWeightsAreZero) {
  const setup s;
  for (const auto mode : {ref::attention_mode::dense, ref::attention_mode::skipping}) {
    const auto r = ref::attention(s.args(), mode);
    ASSERT_EQ(r.probs.size(), size_t{s.n_head} * s.n_tokens * s.n_kv);
    ASSERT_EQ(r.out.size(), size_t{s.n_tokens} * s.n_head * s.head_dim);
    for (uint32_t h = 0; h < s.n_head; ++h) {
      for (uint32_t t = 0; t < s.n_tokens; ++t) {
        double sum = 0;
        for (uint32_t c = 0; c < s.n_kv; ++c) {
          const float p = r.probs[(h * s.n_tokens + t) * s.n_kv + c];
          if (s.mask[t * s.n_kv + c] == neg_inf) {
            EXPECT_EQ(p, 0.0f);
          } else {
            EXPECT_GT(p, 0.0f);
          }
          sum += p;
        }
        EXPECT_NEAR(sum, 1.0, 1e-6);
      }
    }
  }
}

TEST(RefAttention, MatchesDoublePrecisionComputation) {
  const setup s;
  const auto r = ref::attention(s.args(), ref::attention_mode::skipping);
  const uint32_t group = s.n_head / s.n_head_kv;
  const double scale = 1.0 / std::sqrt(static_cast<double>(s.head_dim));
  std::vector<float> kf(s.head_dim), vf(s.head_dim);
  for (uint32_t t = 0; t < s.n_tokens; ++t) {
    for (uint32_t h = 0; h < s.n_head; ++h) {
      const uint32_t hk = h / group;
      std::vector<double> sc(s.n_kv);
      double mx = -1e300;
      for (uint32_t c = 0; c < s.n_kv; ++c) {
        std::memcpy(kf.data(), s.k.row(hk, c), s.head_dim * sizeof(float));
        double dot = 0;
        for (uint32_t j = 0; j < s.head_dim; ++j) {
          dot += static_cast<double>(s.q[(t * s.n_head + h) * s.head_dim + j]) * kf[j];
        }
        sc[c] = dot * scale + s.mask[t * s.n_kv + c];
        mx = std::max(mx, sc[c]);
      }
      double z = 0;
      for (double& x : sc) {
        x = std::exp(x - mx);
        z += x;
      }
      for (uint32_t j = 0; j < s.head_dim; ++j) {
        double o = 0;
        for (uint32_t c = 0; c < s.n_kv; ++c) {
          std::memcpy(vf.data(), s.v.row(hk, c), s.head_dim * sizeof(float));
          o += sc[c] / z * vf[j];
        }
        EXPECT_NEAR(r.out[(t * s.n_head + h) * s.head_dim + j], o, 1e-5);
      }
    }
  }
}

TEST(RefAttention, DenseEqualsSkippingOnCleanData) {
  for (const auto t : {bk::dtype::f32, bk::dtype::f16, bk::dtype::q8_0}) {
    const setup s(t);
    const auto d = ref::attention(s.args(), ref::attention_mode::dense);
    const auto k = ref::attention(s.args(), ref::attention_mode::skipping);
    EXPECT_EQ(d.out, k.out) << bk::traits(t).name;
    EXPECT_EQ(d.probs, k.probs) << bk::traits(t).name;
  }
}

TEST(RefAttention, QuantizedTypesAreClose) {
  const setup s32(bk::dtype::f32);
  const auto r32 = ref::attention(s32.args(), ref::attention_mode::skipping);
  for (const auto& [t, tol] :
       {std::pair{bk::dtype::f16, 2e-3f}, std::pair{bk::dtype::q8_0, 3e-2f}}) {
    const setup s(t);
    const auto r = ref::attention(s.args(), ref::attention_mode::skipping);
    for (size_t i = 0; i < r.out.size(); ++i) {
      ASSERT_NEAR(r.out[i], r32.out[i], tol) << bk::traits(t).name << " i " << i;
    }
  }
}

TEST(RefAttention, NaNPoisonInMaskedCells) {
  // Cells beyond the visible range (n_kv padding, never written) hold NaN.
  setup s(bk::dtype::f32, 16);
  const int64_t n_embd = int64_t{s.n_head_kv} * s.head_dim;
  // re-mask: token t sees cells 0 .. 6 + t; cells >= 10 are "padding"
  for (uint32_t t = 0; t < s.n_tokens; ++t) {
    for (uint32_t c = 0; c < s.n_kv; ++c) {
      s.mask[t * s.n_kv + c] = c <= 6 + t ? 0.0f : neg_inf;
    }
  }
  const auto clean_dense = ref::attention(s.args(), ref::attention_mode::dense);
  for (const float x : clean_dense.out) {
    ASSERT_TRUE(std::isfinite(x));  // zeroed / clean buffers: dense stays finite
  }
  const auto clean_skip = ref::attention(s.args(), ref::attention_mode::skipping);

  for (uint32_t c = 10; c < s.n_kv; ++c) {
    for (int64_t j = 0; j < n_embd; ++j) {
      const float nan = std::numeric_limits<float>::quiet_NaN();
      std::memcpy(s.k.row(0, c) + j * 4, &nan, 4);
      std::memcpy(s.v.row(0, c) + j * 4, &nan, 4);
    }
  }
  const auto skip = ref::attention(s.args(), ref::attention_mode::skipping);
  EXPECT_EQ(skip.out, clean_skip.out);  // never touched the poison
  const auto dense = ref::attention(s.args(), ref::attention_mode::dense);
  bool any_nan = false;
  for (const float x : dense.out) {
    any_nan = any_nan || std::isnan(x);
  }
  EXPECT_TRUE(any_nan) << "dense attention must propagate 0 * NaN = NaN";
}

TEST(RefAttention, ZeroedPaddingKeepsDenseFinite) {
  // Like n_kv_pad = 256: masked cells exist but were zeroed at allocation.
  bk::buffer buf(1 << 16, bk::lazy_mmap_allocator());
  const auto k = bk::tensor_view::contiguous(buf.data(), bk::dtype::f16, {32, 1, 256, 1});
  const auto v = bk::tensor_view::contiguous(buf.data() + size_t{32} * 2 * 256, bk::dtype::f16,
                                             {32, 1, 256, 1});
  std::vector<float> q(32, 0.25f);
  std::vector<float> mask(256, neg_inf);
  mask[0] = mask[1] = 0.0f;
  std::vector<float> row(32, 1.0f);
  bk::from_f32(bk::dtype::f16, row.data(), k.row(0, 0), 32);
  bk::from_f32(bk::dtype::f16, row.data(), v.row(0, 1), 32);
  ref::attention_args a;
  a.q = q.data();
  a.n_tokens = 1;
  a.n_head = 1;
  a.k = k;
  a.v = v;
  a.mask = mask.data();
  a.mask_row_stride = 256;
  a.scale = ref::default_scale(32);
  const auto r = ref::attention(a, ref::attention_mode::dense);
  for (const float x : r.out) {
    EXPECT_TRUE(std::isfinite(x));
  }
  EXPECT_EQ(r.out, ref::attention(a, ref::attention_mode::skipping).out);
}

TEST(RefAttention, TransposedVMatchesRowLayout) {
  const setup s(bk::dtype::f16);
  // build the v_trans layout [n_kv, n_embd_v] from the row layout
  const int64_t n_embd = int64_t{s.n_head_kv} * s.head_dim;
  bk::buffer tb(1 << 16, bk::default_allocator());
  const auto vt = bk::tensor_view::contiguous(tb.data(), bk::dtype::f16,
                                              {static_cast<int64_t>(s.n_kv), n_embd, 1, 1});
  const auto src = bk::tensor_view::contiguous(s.v.data, bk::dtype::f16,
                                               {n_embd, static_cast<int64_t>(s.n_kv), 1, 1});
  std::vector<uint32_t> cells(s.n_kv);
  for (uint32_t c = 0; c < s.n_kv; ++c) {
    cells[c] = c;
  }
  ASSERT_TRUE(bk::ops::set_cols(vt, src, cells));
  // strided view: element (j, h, c) at c*2 + (h*head_dim + j)*n_kv*2
  bk::tensor_view v = s.v;
  v.data = tb.data();
  v.nb = {vt.nb[1], vt.nb[1] * s.head_dim, vt.nb[0], vt.nb[1] * static_cast<size_t>(n_embd)};
  ref::attention_args a = s.args();
  const auto rows = ref::attention(a, ref::attention_mode::dense);
  a.v = v;
  const auto trans = ref::attention(a, ref::attention_mode::dense);
  EXPECT_EQ(rows.out, trans.out);
}

TEST(RefAttention, FullyMaskedRow) {
  setup s;
  for (uint32_t c = 0; c < s.n_kv; ++c) {
    s.mask[c] = neg_inf;  // token 0 sees nothing
  }
  const auto skip = ref::attention(s.args(), ref::attention_mode::skipping);
  for (uint32_t j = 0; j < s.n_head * s.head_dim; ++j) {
    EXPECT_EQ(skip.out[j], 0.0f);
  }
  const auto dense = ref::attention(s.args(), ref::attention_mode::dense);
  EXPECT_TRUE(std::isnan(dense.out[0]));
}

TEST(RefAttention, AlibiBiasIsAdded) {
  setup s;
  ref::attention_args a = s.args();
  std::vector<float> biased = s.mask;
  for (uint32_t t = 0; t < s.n_tokens; ++t) {
    for (uint32_t c = 0; c < s.n_kv; ++c) {
      if (biased[t * s.n_kv + c] == 0.0f) {
        biased[t * s.n_kv + c] = -0.5f * static_cast<float>(s.n_kv - c);
      }
    }
  }
  a.mask = biased.data();
  const auto r0 = ref::attention(s.args(), ref::attention_mode::skipping);
  const auto r1 = ref::attention(a, ref::attention_mode::skipping);
  EXPECT_NE(r0.probs, r1.probs);
  EXPECT_EQ(r1.out, ref::attention(a, ref::attention_mode::dense).out);
}

TEST(RefAttention, RejectsInconsistentShapes) {
  const setup s;
  ref::attention_args a = s.args();
  a.n_head = 7;  // not a multiple of n_head_kv = 2
  EXPECT_THROW((void)ref::attention(a, ref::attention_mode::dense), bk::error);
  a = s.args();
  a.mask_row_stride = 3;
  EXPECT_THROW((void)ref::attention(a, ref::attention_mode::dense), bk::error);
  a = s.args();
  a.v.ne[2] = 3;
  EXPECT_THROW((void)ref::attention(a, ref::attention_mode::dense), bk::error);
  a = s.args();
  a.k.data = nullptr;
  EXPECT_THROW((void)ref::attention(a, ref::attention_mode::dense), bk::error);
}

}  // namespace
