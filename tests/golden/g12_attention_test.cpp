// G-12 (docs/plan.md 13.3): board attention with ref::attention against numpy.
//
// Board setup: 32 query heads, 8 KV heads x 128, slot with positions 0..8 in
// the cache plus a prefill of positions 9..20 (G-07), i.e. 12 query tokens and
// n_kv = 21 cells under the causal mask of G-08 (186 visible, 66 masked).
// Expected: scale 0.08838834764831845, 12 x 21 scores per head, query heads
// 0..3 -> KV head 0, 28..31 -> KV head 7. The numbers are compared with
// tests/data/g12_attention.bin, produced by tests/data/gen_g12_attention.py
// (numpy, float64).
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/ops.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/attention.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace bk = babe::kv;
namespace ref = babe::kv::ref;

namespace {

constexpr uint32_t n_head = 32;
constexpr uint32_t n_head_kv = 8;
constexpr uint32_t head_dim = 128;
constexpr uint32_t n_tokens = 12;
constexpr uint32_t n_kv = 21;
constexpr int32_t pos0 = 9;
constexpr int64_t n_embd = int64_t{n_head_kv} * head_dim;

struct golden {
  std::vector<float> probs;  // [n_head][n_tokens][n_kv]
  std::vector<float> out;    // [n_tokens][n_head][head_dim]
};

golden load_golden() {
  const std::string path = std::string(BABE_KV_TEST_DATA_DIR) + "/g12_attention.bin";
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    ADD_FAILURE() << "cannot open " << path;
    return {};
  }
  std::array<char, 8> magic{};
  f.read(magic.data(), magic.size());
  EXPECT_EQ(std::memcmp(magic.data(), "BKVG12\0\1", 8), 0);
  std::array<uint32_t, 6> hdr{};
  f.read(reinterpret_cast<char*>(hdr.data()), sizeof hdr);
  EXPECT_EQ(hdr, (std::array<uint32_t, 6>{n_head, n_head_kv, head_dim, n_tokens, n_kv, pos0}));
  golden g;
  g.probs.resize(size_t{n_head} * n_tokens * n_kv);
  g.out.resize(size_t{n_tokens} * n_head * head_dim);
  f.read(reinterpret_cast<char*>(g.probs.data()),
         static_cast<std::streamsize>(g.probs.size() * sizeof(float)));
  f.read(reinterpret_cast<char*>(g.out.data()),
         static_cast<std::streamsize>(g.out.size() * sizeof(float)));
  EXPECT_TRUE(f.good());
  f.peek();
  EXPECT_TRUE(f.eof()) << "trailing bytes in " << path;
  return g;
}

float qval(uint32_t t, uint32_t h, uint32_t d) {
  return static_cast<float>(static_cast<int>((t * 31 + h * 17 + d * 7) % 29) - 14) / 16.0f;
}
float kval(uint32_t c, uint32_t hk, uint32_t d) {
  return static_cast<float>(static_cast<int>((c * 13 + hk * 5 + d * 11) % 23) - 11) / 16.0f;
}
float vval(uint32_t c, uint32_t hk, uint32_t d) {
  return static_cast<float>(static_cast<int>((c * 7 + hk * 3 + d * 5) % 19) - 9) / 8.0f;
}

class G12 : public ::testing::TestWithParam<bk::dtype> {
 protected:
  // K/V of one layer and stream as the cache stores them: [n_embd, n_kv],
  // written with ops::set_rows from f32 rows (like cpy_k / cpy_v).
  void build(bk::dtype t) {
    k_tensor_ =
        std::make_unique<bk::tensor>("k", t, std::array<int64_t, 4>{n_embd, n_kv, 1, 1}, buf_, 0);
    const size_t off = (k_tensor_->bytes() + 63) / 64 * 64;
    v_tensor_ =
        std::make_unique<bk::tensor>("v", t, std::array<int64_t, 4>{n_embd, n_kv, 1, 1}, buf_, off);
    std::vector<float> ks(static_cast<size_t>(n_embd) * n_kv);
    std::vector<float> vs(ks.size());
    for (uint32_t c = 0; c < n_kv; ++c) {
      for (uint32_t hk = 0; hk < n_head_kv; ++hk) {
        for (uint32_t d = 0; d < head_dim; ++d) {
          ks[(c * n_head_kv + hk) * head_dim + d] = kval(c, hk, d);
          vs[(c * n_head_kv + hk) * head_dim + d] = vval(c, hk, d);
        }
      }
    }
    std::vector<uint32_t> cells(n_kv);
    for (uint32_t c = 0; c < n_kv; ++c) {
      cells[c] = c;
    }
    const auto ksrc = bk::tensor_view::contiguous(ks.data(), bk::dtype::f32, {n_embd, n_kv, 1, 1});
    const auto vsrc = bk::tensor_view::contiguous(vs.data(), bk::dtype::f32, {n_embd, n_kv, 1, 1});
    ASSERT_TRUE(bk::ops::set_rows(k_tensor_->view(), ksrc, cells));
    ASSERT_TRUE(bk::ops::set_rows(v_tensor_->view(), vsrc, cells));

    q_.resize(size_t{n_tokens} * n_head * head_dim);
    for (uint32_t t2 = 0; t2 < n_tokens; ++t2) {
      for (uint32_t h = 0; h < n_head; ++h) {
        for (uint32_t d = 0; d < head_dim; ++d) {
          q_[(t2 * n_head + h) * head_dim + d] = qval(t2, h, d);
        }
      }
    }
    // causal mask (G-08): token r at position 9 + r sees cells 0 .. 9 + r
    mask_.assign(size_t{n_tokens} * n_kv, 0.0f);
    for (uint32_t r = 0; r < n_tokens; ++r) {
      for (uint32_t c = 0; c < n_kv; ++c) {
        if (static_cast<int32_t>(c) > pos0 + static_cast<int32_t>(r)) {
          mask_[r * n_kv + c] = -std::numeric_limits<float>::infinity();
        }
      }
    }
  }

  [[nodiscard]] ref::attention_args args() const {
    // get_k layout: ne = {head_dim, n_head_kv, n_kv, 1}
    auto view4 = [](const bk::tensor& t) {
      bk::tensor_view v = t.view();
      const size_t row = v.nb[1];
      v.ne = {head_dim, n_head_kv, n_kv, 1};
      v.nb[1] = bk::row_bytes(v.type, head_dim);
      v.nb[2] = row;
      v.nb[3] = row * n_kv;
      return v;
    };
    ref::attention_args a;
    a.q = q_.data();
    a.n_tokens = n_tokens;
    a.n_head = n_head;
    a.k = view4(*k_tensor_);
    a.v = view4(*v_tensor_);
    a.mask = mask_.data();
    a.mask_row_stride = n_kv;
    a.scale = ref::default_scale(head_dim);
    return a;
  }

  bk::buffer buf_{1 << 20, bk::default_allocator()};
  std::unique_ptr<bk::tensor> k_tensor_, v_tensor_;
  std::vector<float> q_;
  std::vector<float> mask_;
};

TEST(G12Constants, ScaleAndHeadMapping) {
  EXPECT_NEAR(static_cast<double>(ref::default_scale(head_dim)), 0.08838834764831845, 1e-8);
  EXPECT_EQ(ref::default_scale(head_dim), static_cast<float>(0.08838834764831845));
  for (uint32_t h = 0; h <= 3; ++h) {
    EXPECT_EQ(ref::gqa_kv_head(h, n_head, n_head_kv), 0u) << h;
  }
  for (uint32_t h = 28; h <= 31; ++h) {
    EXPECT_EQ(ref::gqa_kv_head(h, n_head, n_head_kv), 7u) << h;
  }
}

TEST_P(G12, MatchesNumpy) {
  const bk::dtype t = GetParam();
  build(t);
  const golden g = load_golden();
  ASSERT_FALSE(g.out.empty());

  for (const auto mode : {ref::attention_mode::dense, ref::attention_mode::skipping}) {
    const auto r = ref::attention(args(), mode);
    ASSERT_EQ(r.probs.size(), size_t{n_head} * n_tokens * n_kv);  // 12 x 21 per head
    ASSERT_EQ(r.out.size(), g.out.size());

    // numpy used exact f32 inputs; f16 holds them exactly, q8_0 does not
    const float tol_p = t == bk::dtype::q8_0 ? 2e-2f : 2e-6f;
    const float tol_o = t == bk::dtype::q8_0 ? 3e-2f : 1e-5f;
    for (uint32_t h = 0; h < n_head; ++h) {
      size_t visible = 0;
      for (uint32_t r2 = 0; r2 < n_tokens; ++r2) {
        double sum = 0;
        for (uint32_t c = 0; c < n_kv; ++c) {
          const size_t i = (h * n_tokens + r2) * n_kv + c;
          ASSERT_NEAR(r.probs[i], g.probs[i], tol_p)
              << "head " << h << " row " << r2 << " cell " << c;
          if (static_cast<int32_t>(c) > pos0 + static_cast<int32_t>(r2)) {
            ASSERT_EQ(r.probs[i], 0.0f);
          } else {
            ASSERT_GT(r.probs[i], 0.0f);
            ++visible;
          }
          sum += r.probs[i];
        }
        ASSERT_NEAR(sum, 1.0, 1e-5);
      }
      EXPECT_EQ(visible, 186u) << "head " << h;  // G-08: 186 visible, 66 masked
    }
    for (size_t i = 0; i < r.out.size(); ++i) {
      ASSERT_NEAR(r.out[i], g.out[i], tol_o) << "out index " << i;
    }
  }
}

TEST_P(G12, HeadsOfOneGroupShareKv) {
  // Query heads 0..3 read KV head 0; with identical queries they would match.
  // Check the mapping through the data: replacing KV head 7 only changes the
  // outputs of query heads 28..31.
  build(GetParam());
  const auto r0 = ref::attention(args(), ref::attention_mode::skipping);
  ref::attention_args a = args();
  for (uint32_t c = 0; c < n_kv; ++c) {
    std::vector<float> row(head_dim, 0.5f);
    bk::from_f32(a.v.type, row.data(), a.v.row(7, c), head_dim);
  }
  const auto r1 = ref::attention(a, ref::attention_mode::skipping);
  for (uint32_t t2 = 0; t2 < n_tokens; ++t2) {
    for (uint32_t h = 0; h < n_head; ++h) {
      const auto first = static_cast<std::ptrdiff_t>((size_t{t2} * n_head + h) * head_dim);
      const bool same = std::equal(r0.out.begin() + first, r0.out.begin() + first + head_dim,
                                   r1.out.begin() + first);
      EXPECT_EQ(same, h < 28) << "token " << t2 << " head " << h;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Dtypes, G12,
                         ::testing::Values(bk::dtype::f32, bk::dtype::f16, bk::dtype::q8_0),
                         [](const auto& pinfo) {
                           return std::string(bk::traits(pinfo.param).name);
                         });

}  // namespace
