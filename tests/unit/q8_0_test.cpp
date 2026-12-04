// q8_0 unit tests (docs/plan.md 13.2): exact formula, known vectors, error
// bound, clamp, block geometry, NaN/inf/subnormal edge cases.
#include <gtest/gtest.h>

#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace bk = babe::kv;

namespace {

using block = bk::block_q8_0;

block quantize(const std::array<float, 32>& x) {
  block b{};
  bk::quantize_row_q8_0(x.data(), &b, 32);
  return b;
}

std::array<int, 32> qs_of(const block& b) {
  std::array<int, 32> r{};
  for (size_t j = 0; j < 32; ++j) {
    r[j] = b.qs[j];  // NOLINT(bugprone-signed-char-misuse): quants are signed by design
  }
  return r;
}

TEST(Q8_0, Layout) {
  static_assert(sizeof(block) == 34);
  static_assert(offsetof(block, d) == 0);
  static_assert(offsetof(block, qs) == 2);
  static_assert(bk::qk8_0 == 32);
  SUCCEED();
}

TEST(Q8_0, ZeroBlockHasZeroScaleAndNoNaN) {
  std::array<float, 32> x{};
  const block b = quantize(x);
  EXPECT_EQ(b.d, 0u);
  for (const int8_t q : b.qs) {
    EXPECT_EQ(q, 0);
  }
  std::array<float, 32> y{};
  y.fill(1.0f);
  bk::dequantize_row_q8_0(&b, y.data(), 32);
  for (const float v : y) {
    EXPECT_EQ(v, 0.0f);
    EXPECT_FALSE(std::isnan(v));
  }
}

// Known vectors computed with numpy float32 following quantize_row_q8_0_ref.
TEST(Q8_0, KnownVectorRamp) {
  std::array<float, 32> x{};
  for (size_t j = 0; j < 32; ++j) {
    x[j] = static_cast<float>(j);
  }
  const block b = quantize(x);
  EXPECT_EQ(b.d, 0x33d0u);
  const std::array<int, 32> expected{0,  4,  8,  12,  16,  20,  25,  29,  33,  37, 41,
                                     45, 49, 53, 57,  61,  66,  70,  74,  78,  82, 86,
                                     90, 94, 98, 102, 107, 111, 115, 119, 123, 127};
  EXPECT_EQ(qs_of(b), expected);
}

TEST(Q8_0, KnownVectorNegativeAmax) {
  std::array<float, 32> x{};
  for (size_t j = 0; j < 32; ++j) {
    x[j] = (static_cast<float>(j) - 20.0f) * 0.25f;
  }
  const block b = quantize(x);
  EXPECT_EQ(b.d, 0x290au);
  const std::array<int, 32> expected{-127, -121, -114, -108, -102, -95, -89, -83, -76, -70, -64,
                                     -57,  -51,  -44,  -38,  -32,  -25, -19, -13, -6,  0,   6,
                                     13,   19,   25,   32,   38,   44,  51,  57,  64,  70};
  EXPECT_EQ(qs_of(b), expected);
}

TEST(Q8_0, KnownVectorSmallValues) {
  std::array<float, 32> x{};
  for (size_t j = 0; j < 32; ++j) {
    x[j] = static_cast<float>((static_cast<double>(j) - 16.0) * 1e-3);
  }
  const block b = quantize(x);
  EXPECT_EQ(b.d, 0x0821u);
  const std::array<int, 32> expected{-127, -119, -111, -103, -95, -87, -79, -71, -64, -56, -48,
                                     -40,  -32,  -24,  -16,  -8,  0,   8,   16,  24,  32,  40,
                                     48,   56,   64,   71,   79,  87,  95,  103, 111, 119};
  EXPECT_EQ(qs_of(b), expected);
}

TEST(Q8_0, HalfwayValuesRoundAwayFromZero) {
  // amax = 127 -> d = 1, id = 1: x*id is exactly the input.
  std::array<float, 32> x{};
  x[0] = 127.0f;
  x[1] = 0.5f;
  x[2] = 1.5f;
  x[3] = 2.5f;
  x[4] = -0.5f;
  x[5] = -2.5f;
  x[6] = 126.5f;
  x[7] = -126.5f;
  x[8] = 0.49999997f;  // just below the tie: rounds to 0
  const block b = quantize(x);
  EXPECT_EQ(b.d, 0x3C00u);  // fp16(1.0)
  EXPECT_EQ(b.qs[0], 127);
  EXPECT_EQ(b.qs[1], 1);  // round-half-even would give 0
  EXPECT_EQ(b.qs[2], 2);
  EXPECT_EQ(b.qs[3], 3);  // round-half-even would give 2
  EXPECT_EQ(b.qs[4], -1);
  EXPECT_EQ(b.qs[5], -3);
  EXPECT_EQ(b.qs[6], 127);
  EXPECT_EQ(b.qs[7], -127);
  EXPECT_EQ(b.qs[8], 0);
}

TEST(Q8_0, ExactFormulaIdFromUnroundedScale) {
  // d is stored rounded to f16, but id = 1/d uses the f32 d.
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  for (int iter = 0; iter < 200; ++iter) {
    std::array<float, 32> x{};
    for (float& v : x) {
      v = dist(rng);
    }
    const block b = quantize(x);
    float amax = 0.0f;
    for (const float v : x) {
      amax = std::max(amax, std::fabs(v));
    }
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    ASSERT_EQ(b.d, bk::fp32_to_fp16(d));
    for (size_t j = 0; j < 32; ++j) {
      ASSERT_EQ(b.qs[j], static_cast<int8_t>(std::round(x[j] * id)));
    }
  }
}

TEST(Q8_0, ErrorBoundAndClamp) {
  std::mt19937 rng(7);
  for (const float scale : {1e-3f, 0.1f, 1.0f, 37.0f, 1000.0f}) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (int iter = 0; iter < 100; ++iter) {
      std::array<float, 32> x{};
      for (float& v : x) {
        v = dist(rng);
      }
      const block b = quantize(x);
      std::array<float, 32> y{};
      bk::dequantize_row_q8_0(&b, y.data(), 32);
      float amax = 0.0f;
      for (const float v : x) {
        amax = std::max(amax, std::fabs(v));
      }
      const float d = amax / 127.0f;
      const float d16 = bk::fp16_to_fp32(b.d);
      // |x - x^| <= d/2 + eps_f16, where eps_f16 covers the f16 rounding of d
      // (|qs| <= 127) plus f32 rounding.
      const float eps = 127.0f * std::fabs(d - d16) + 1e-6f * amax;
      for (size_t j = 0; j < 32; ++j) {
        ASSERT_LE(std::abs(static_cast<int>(b.qs[j])), 127);
        ASSERT_LE(std::fabs(x[j] - y[j]), d / 2 + eps) << "scale " << scale << " j " << j;
      }
    }
  }
}

TEST(Q8_0, DequantizeUsesRoundedScale) {
  std::array<float, 32> x{};
  for (size_t j = 0; j < 32; ++j) {
    x[j] = 0.01f * static_cast<float>(j) - 0.1f;
  }
  const block b = quantize(x);
  std::array<float, 32> y{};
  bk::dequantize_row_q8_0(&b, y.data(), 32);
  for (size_t j = 0; j < 32; ++j) {
    EXPECT_EQ(y[j], static_cast<float>(b.qs[j]) * bk::fp16_to_fp32(b.d));
  }
}

TEST(Q8_0, MultipleBlocks1024Values) {
  std::vector<float> x(1024);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = std::sin(static_cast<float>(i) * 0.1f) * static_cast<float>(1 + i % 7);
  }
  std::vector<block> b(32);
  bk::quantize_row_q8_0(x.data(), b.data(), 1024);
  EXPECT_EQ(b.size() * sizeof(block), 1088u);
  EXPECT_EQ(bk::row_bytes(bk::dtype::q8_0, 1024), 1088u);
  for (size_t i = 0; i < 32; ++i) {
    std::array<float, 32> xs{};
    std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(i * 32), 32, xs.begin());
    const block single = quantize(xs);
    EXPECT_EQ(single.d, b[i].d);
    EXPECT_EQ(qs_of(single), qs_of(b[i]));
  }
}

TEST(Q8_0, PartialBlockIsAnErrorInCheckedApi) {
  std::vector<float> x(40, 1.0f);
  std::vector<block> b(2);
  try {
    bk::from_f32(bk::dtype::q8_0, x.data(), b.data(), 40);
    FAIL() << "expected error";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::invalid_arg);
  }
}

TEST(Q8_0, NaNFollowsGgmlMaxSemantics) {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  // NaN at the end: MAX(amax, NaN) = NaN -> d = NaN, all quants 0 (defined).
  std::array<float, 32> x{};
  for (size_t j = 0; j < 32; ++j) {
    x[j] = static_cast<float>(j);
  }
  x[31] = nan;
  block b = quantize(x);
  EXPECT_EQ(b.d, 0x7E00u);
  for (const int8_t q : b.qs) {
    EXPECT_EQ(q, 0);
  }
  // NaN at the front: amax restarts after it, i.e. max over the rest.
  x[31] = 31.0f;
  x[0] = nan;
  x[5] = 100.0f;
  b = quantize(x);
  EXPECT_EQ(b.d, bk::fp32_to_fp16(100.0f / 127.0f));
  EXPECT_EQ(b.qs[0], 0);  // NaN element
  EXPECT_EQ(b.qs[5], 127);
  // NaN in the middle: elements before it are forgotten by MAX.
  x[0] = 50.0f;
  x[5] = 5.0f;
  x[10] = nan;
  b = quantize(x);
  EXPECT_EQ(b.d, bk::fp32_to_fp16(31.0f / 127.0f));
  EXPECT_EQ(b.qs[10], 0);
  EXPECT_EQ(b.qs[31], 127);
  // x[0] = 50 was forgotten by MAX: 50 * 127/31 = 204.8 -> 205 does not fit
  // int8_t. Defined like x86-64 runs the reference: low byte of int32 205.
  EXPECT_EQ(b.qs[0], static_cast<int8_t>(205 - 256));
}

TEST(Q8_0, InfinityGivesInfScaleAndZeroQuants) {
  std::array<float, 32> x{};
  x[3] = std::numeric_limits<float>::infinity();
  x[4] = 2.0f;
  const block b = quantize(x);
  EXPECT_EQ(b.d, 0x7C00u);
  for (const int8_t q : b.qs) {
    EXPECT_EQ(q, 0);
  }
}

TEST(Q8_0, TinySubnormalAmaxIsDefined) {
  std::array<float, 32> x{};
  x[0] = 1e-39f;  // d = amax/127 is a nonzero subnormal, 1/d overflows to inf
  x[1] = -5e-40f;
  const block b = quantize(x);
  EXPECT_EQ(b.d, 0u);  // f16 cannot represent d
  for (const int8_t q : b.qs) {
    EXPECT_EQ(q, 0);
  }
  x[0] = std::numeric_limits<float>::denorm_min();  // d underflows to 0
  const block b2 = quantize(x);
  EXPECT_EQ(b2.d, 0u);
}

}  // namespace
