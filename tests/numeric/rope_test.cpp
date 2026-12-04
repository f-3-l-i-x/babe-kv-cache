// Reference RoPE and K-shift (docs/plan.md 13.1; llama-verification part 3,
// items 6/7): NORM vs NEOX pairing, norm preservation, composition (shift by
// delta == rope at the new position), untouched dims, f16/q8_0 requantization.
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv_ref/rope.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace bk = babe::kv;
namespace ref = babe::kv::ref;

namespace {

std::vector<float> make_head(int64_t n, int seed) {
  std::vector<float> x(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i * 3 + seed)) * 0.75f;
  }
  return x;
}

double norm_of(const std::vector<float>& x, int64_t a, int64_t b) {
  double s = 0;
  for (int64_t i = a; i < b; ++i) {
    s += static_cast<double>(x[static_cast<size_t>(i)]) * x[static_cast<size_t>(i)];
  }
  return std::sqrt(s);
}

TEST(RefRope, PositionZeroIsIdentity) {
  for (const int32_t mode : {ref::rope_mode_norm, ref::rope_mode_neox}) {
    auto x = make_head(64, 1);
    const auto x0 = x;
    ref::rope_f32(x.data(), 64, 0, {64, mode, 10000.0f, 1.0f});
    EXPECT_EQ(x, x0);
  }
}

TEST(RefRope, NormPairsAdjacentNeoxPairsHalves) {
  // Only pair 0 (angle index 0, theta = p) rotates noticeably with base 1e30.
  const ref::rope_params norm{8, ref::rope_mode_norm, 1e30f, 1.0f};
  const ref::rope_params neox{8, ref::rope_mode_neox, 1e30f, 1.0f};
  std::vector<float> x{1, 0, 0, 0, 0, 0, 0, 0};
  ref::rope_f32(x.data(), 8, 1, norm);
  EXPECT_NEAR(x[0], std::cos(1.0f), 1e-6);
  EXPECT_NEAR(x[1], std::sin(1.0f), 1e-6);  // partner of 0 is 1
  EXPECT_EQ(x[4], 0.0f);
  std::vector<float> y{1, 0, 0, 0, 0, 0, 0, 0};
  ref::rope_f32(y.data(), 8, 1, neox);
  EXPECT_NEAR(y[0], std::cos(1.0f), 1e-6);
  EXPECT_NEAR(y[4], std::sin(1.0f), 1e-6);  // partner of 0 is 0 + n_rot/2
  EXPECT_EQ(y[1], 0.0f);
}

TEST(RefRope, ThetaSchedule) {
  // theta_k = p * base^(-2k/n_rot) * freq_scale on pair k
  const ref::rope_params rp{16, ref::rope_mode_norm, 100.0f, 0.5f};
  for (int k = 0; k < 8; ++k) {
    std::vector<float> x(16, 0.0f);
    x[2 * static_cast<size_t>(k)] = 1.0f;
    ref::rope_f32(x.data(), 16, 7, rp);
    const double theta = 7.0 * std::pow(100.0, -2.0 * k / 16.0) * 0.5;
    EXPECT_NEAR(x[2 * static_cast<size_t>(k)], std::cos(theta), 1e-5) << k;
    EXPECT_NEAR(x[2 * static_cast<size_t>(k) + 1], std::sin(theta), 1e-5) << k;
  }
}

TEST(RefRope, PreservesNormAndLeavesTailDims) {
  for (const int32_t mode : {ref::rope_mode_norm, ref::rope_mode_neox}) {
    auto x = make_head(128, 3);
    const auto x0 = x;
    ref::rope_f32(x.data(), 128, 1234, {64, mode, 10000.0f, 1.0f});
    EXPECT_NEAR(norm_of(x, 0, 64), norm_of(x0, 0, 64), 1e-5);
    for (size_t i = 64; i < 128; ++i) {
      EXPECT_EQ(x[i], x0[i]);  // dims >= n_rot untouched
    }
    EXPECT_NE(x, x0);
  }
}

TEST(RefRope, ShiftComposesWithPosition) {
  // rope(p) then shift by d == rope(p + d), up to f32 rounding
  for (const int32_t mode : {ref::rope_mode_norm, ref::rope_mode_neox}) {
    const ref::rope_params rp{64, mode, 10000.0f, 1.0f};
    auto a = make_head(64, 5);
    auto b = a;
    ref::rope_f32(a.data(), 64, 100, rp);
    ref::rope_f32(a.data(), 64, -37, rp);
    ref::rope_f32(b.data(), 64, 63, rp);
    for (size_t i = 0; i < 64; ++i) {
      EXPECT_NEAR(a[i], b[i], 1e-4) << i;
    }
  }
}

class ShiftRowsTest : public ::testing::TestWithParam<bk::dtype> {};

TEST_P(ShiftRowsTest, ShiftsOnlyRowsWithDelta) {
  const bk::dtype t = GetParam();
  constexpr int64_t head_dim = 64;
  constexpr int64_t n_embd = 2 * head_dim;  // 2 KV heads
  constexpr int64_t n_cells = 6;
  const ref::rope_params rp{32, ref::rope_mode_neox, 10000.0f, 1.0f};
  bk::buffer buf(1 << 14, bk::default_allocator());
  const auto k = bk::tensor_view::contiguous(buf.data(), t, {n_embd, n_cells, 1, 1});

  // cell c holds head vectors rotated to position 10 + c
  std::vector<std::vector<float>> orig(n_cells);
  for (int64_t c = 0; c < n_cells; ++c) {
    auto row = make_head(n_embd, static_cast<int>(c));
    orig[static_cast<size_t>(c)] = row;
    for (int64_t h = 0; h < 2; ++h) {
      ref::rope_f32(row.data() + h * head_dim, head_dim, static_cast<bk::pos_t>(10 + c), rp);
    }
    bk::from_f32(t, row.data(), k.row(c), n_embd);
  }
  std::vector<std::byte> before(buf.data(), buf.data() + buf.size());

  const std::vector<bk::pos_t> delta{0, -3, 5, 0, -16, 2};
  ref::rope_shift_rows(k, head_dim, delta, rp);

  const float tol = t == bk::dtype::f32 ? 1e-5f : (t == bk::dtype::f16 ? 4e-3f : 2e-2f);
  const size_t rb = bk::row_bytes(t, n_embd);
  for (int64_t c = 0; c < n_cells; ++c) {
    const auto d = delta[static_cast<size_t>(c)];
    if (d == 0) {
      EXPECT_EQ(std::memcmp(k.row(c), before.data() + static_cast<size_t>(c) * rb, rb), 0);
      continue;
    }
    auto expect = orig[static_cast<size_t>(c)];
    for (int64_t h = 0; h < 2; ++h) {
      ref::rope_f32(expect.data() + h * head_dim, head_dim, static_cast<bk::pos_t>(10 + c + d), rp);
    }
    std::vector<float> got(n_embd);
    bk::to_f32(t, k.row(c), got.data(), n_embd);
    for (int64_t j = 0; j < n_embd; ++j) {
      EXPECT_NEAR(got[static_cast<size_t>(j)], expect[static_cast<size_t>(j)], tol)
          << bk::traits(t).name << " cell " << c << " dim " << j;
    }
    if (t == bk::dtype::f16) {
      // dims >= n_rot of each head keep their exact bits
      for (int64_t h = 0; h < 2; ++h) {
        for (int64_t j = 32; j < head_dim; ++j) {
          const size_t off =
              static_cast<size_t>(c) * rb + static_cast<size_t>(h * head_dim + j) * 2;
          EXPECT_EQ(std::memcmp(buf.data() + off, before.data() + off, 2), 0);
        }
      }
    }
  }
}

TEST_P(ShiftRowsTest, RejectsBadInput) {
  const bk::dtype t = GetParam();
  bk::buffer buf(1 << 12, bk::default_allocator());
  const auto k = bk::tensor_view::contiguous(buf.data(), t, {64, 4, 1, 1});
  const std::vector<bk::pos_t> delta3{1, 2, 3};
  const std::vector<bk::pos_t> delta4{1, 2, 3, 4};
  const ref::rope_params rp{32, ref::rope_mode_norm, 10000.0f, 1.0f};
  EXPECT_THROW(ref::rope_shift_rows(k, 64, delta3, rp), bk::error);
  EXPECT_THROW(ref::rope_shift_rows(k, 48, delta4, rp), bk::error);  // 64 % 48 != 0
  EXPECT_THROW(ref::rope_shift_rows(k, 64, delta4, {33, 0, 10000.0f, 1.0f}), bk::error);
  EXPECT_THROW(ref::rope_shift_rows(k, 64, delta4, {32, 1, 10000.0f, 1.0f}), bk::error);
  EXPECT_THROW(ref::rope_shift_rows(k, 16, delta4, rp), bk::error);  // n_rot > head_dim
}

INSTANTIATE_TEST_SUITE_P(AllTypes, ShiftRowsTest,
                         ::testing::Values(bk::dtype::f32, bk::dtype::f16, bk::dtype::q8_0),
                         [](const auto& pinfo) {
                           return std::string(bk::traits(pinfo.param).name);
                         });

// semantics.md S-04: rows with delta 0 keep their exact bits, including -0
// next to a negative partner and finite values next to inf/NaN, where a
// rotation by 0 (as llama.cpp does it) would give +0 resp. NaN.
TEST(RefRope, ZeroDeltaRowsKeepSpecialValuesBitExact) {
  constexpr int64_t head_dim = 4;
  const ref::rope_params rp{4, ref::rope_mode_norm, 10000.0f, 1.0f};
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> row{-0.0f, -1.0f, 1.0f, inf};
  bk::buffer buf(64, bk::default_allocator());
  const auto k = bk::tensor_view::contiguous(buf.data(), bk::dtype::f32, {head_dim, 2, 1, 1});
  std::vector<std::byte> bytes(16);
  std::memcpy(bytes.data(), row.data(), bytes.size());
  std::memcpy(k.row(0), bytes.data(), bytes.size());
  std::memcpy(k.row(1), bytes.data(), bytes.size());
  const std::vector<bk::pos_t> delta{0, 0};
  ref::rope_shift_rows(k, head_dim, delta, rp);
  EXPECT_EQ(std::memcmp(k.row(0), bytes.data(), bytes.size()), 0);
  EXPECT_EQ(std::memcmp(k.row(1), bytes.data(), bytes.size()), 0);
  // what a rotation by 0 computes for the first pair: -0*1 - (-1)*0 = +0
  const float c = 1.0f;
  const float sn = 0.0f;
  EXPECT_FALSE(std::signbit(row[0] * c - row[1] * sn));
  EXPECT_TRUE(std::isnan(row[2] * c - row[3] * sn));
}

}  // namespace
