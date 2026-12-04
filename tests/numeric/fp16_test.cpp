// fp16 conversion (docs/plan.md 13.2): exhaustive over all 65536 half values,
// f32 -> f16 rounding against two independent oracles:
//   - the compiler's _Float16 conversion (hardware F16C or libgcc soft-fp),
//   - a transcription of ggml_compute_fp32_to_fp16 / ggml_compute_fp16_to_fp32
//     (ggml/src/ggml-impl.h:439-486, llama.cpp 32da68d), the float-trick
//     algorithm, which also defines the NaN encoding we must match.
#include <gtest/gtest.h>

#include <babe_kv/fp16.hpp>

#include "ggml_oracle.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

namespace bk = babe::kv;

namespace {

// --- oracle 2: _Float16 ---------------------------------------------------------
uint16_t native_fp32_to_fp16(float f) {
  const volatile float vf = f;  // keep the conversion at run time
  return std::bit_cast<uint16_t>(static_cast<_Float16>(vf));
}

float native_fp16_to_fp32(uint16_t h) {
  const volatile uint16_t vh = h;
  return static_cast<float>(std::bit_cast<_Float16>(static_cast<uint16_t>(vh)));
}

bool is_nan16(uint16_t h) { return (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0; }

uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }

// Check f32 -> f16 for one input against both oracles. Cheap on success (the
// sweeps run millions of inputs); reports through gtest only on a mismatch.
bool check_f32(float f) {
  const uint16_t got = bk::fp32_to_fp16(f);
  const uint16_t ggml = oracle::ggml_fp32_to_fp16(f);
  const uint16_t native = native_fp32_to_fp16(f);
  const bool nan = std::isnan(f);
  const bool ok = got == ggml && (nan ? is_nan16(native) && got == static_cast<uint16_t>(
                                                                  ((bits(f) >> 16) & 0x8000u) | 0x7E00u)
                                      : got == native);
  if (!ok) {
    ADD_FAILURE() << std::hex << "f32 bits 0x" << bits(f) << ": babe 0x" << got << ", ggml 0x"
                  << ggml << ", _Float16 0x" << native;
  }
  return ok;
}

TEST(Fp16, ExhaustiveHalfToFloat) {
  for (uint32_t i = 0; i <= 0xFFFFu; ++i) {
    const auto h = static_cast<uint16_t>(i);
    const float f = bk::fp16_to_fp32(h);
    if (is_nan16(h)) {
      ASSERT_TRUE(std::isnan(f)) << std::hex << i;
      ASSERT_EQ(std::signbit(f), (h & 0x8000u) != 0) << std::hex << i;
      ASSERT_TRUE(std::isnan(oracle::ggml_fp16_to_fp32(h)));
      ASSERT_TRUE(std::isnan(native_fp16_to_fp32(h)));
      // payload is kept in the top mantissa bits, quiet bit set
      ASSERT_EQ((bits(f) >> 13) & 0x1FFu, i & 0x1FFu) << std::hex << i;
      ASSERT_NE(bits(f) & 0x00400000u, 0u);
    } else {
      ASSERT_EQ(bits(f), bits(oracle::ggml_fp16_to_fp32(h))) << std::hex << i;
      ASSERT_EQ(bits(f), bits(native_fp16_to_fp32(h))) << std::hex << i;
    }
  }
}

TEST(Fp16, ExhaustiveRoundTripHalfFloatHalf) {
  int nan_count = 0;
  for (uint32_t i = 0; i <= 0xFFFFu; ++i) {
    const auto h = static_cast<uint16_t>(i);
    const uint16_t back = bk::fp32_to_fp16(bk::fp16_to_fp32(h));
    if (is_nan16(h)) {
      ++nan_count;
      // the NaN class is kept (with sign); the payload becomes canonical
      ASSERT_TRUE(is_nan16(back)) << std::hex << i;
      ASSERT_EQ(back, static_cast<uint16_t>((h & 0x8000u) | 0x7E00u)) << std::hex << i;
    } else {
      ASSERT_EQ(back, h) << std::hex << i;  // includes +-0, subnormals, +-inf
    }
  }
  EXPECT_EQ(nan_count, 2 * 1023);
}

TEST(Fp16, AllTiesAndNeighboursBetweenHalfValues) {
  // For every pair of adjacent non-negative halves (a, a+1) test the exact f32
  // midpoint (a tie) and its f32 neighbours, with both signs.
  for (uint32_t i = 0; i < 0x7C00u; ++i) {
    const double lo = bk::fp16_to_fp32(static_cast<uint16_t>(i));
    const double hi = i + 1 == 0x7C00u ? 65536.0 : bk::fp16_to_fp32(static_cast<uint16_t>(i + 1));
    const auto mid = static_cast<float>((lo + hi) / 2);  // exact: f16 has 11 bits
    ASSERT_EQ(static_cast<double>(mid), (lo + hi) / 2);
    for (const float f : {mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1e30f),
                          static_cast<float>(lo)}) {
      ASSERT_TRUE(check_f32(f));
      ASSERT_TRUE(check_f32(-f));
    }
    if (i + 1 < 0x7C00u) {
      // ties go to the even neighbour
      const uint16_t expected = (i & 1u) == 0 ? static_cast<uint16_t>(i) : static_cast<uint16_t>(i + 1);
      ASSERT_EQ(bk::fp32_to_fp16(mid), expected) << std::hex << i;
    }
  }
}

TEST(Fp16, StridedSweepOverAllFloatBitPatterns) {
  // ~8.4 million patterns, every exponent and many mantissas, incl. NaNs.
  for (uint64_t u = 0; u <= 0xFFFFFFFFull; u += 509) {
    ASSERT_TRUE(check_f32(std::bit_cast<float>(static_cast<uint32_t>(u))));
  }
}

TEST(Fp16, RandomFloats) {
  std::mt19937 rng(1234);
  std::uniform_int_distribution<uint32_t> any;
  std::uniform_real_distribution<float> near(-70000.0f, 70000.0f);
  for (int i = 0; i < 1000000; ++i) {
    ASSERT_TRUE(check_f32(std::bit_cast<float>(any(rng))));
    ASSERT_TRUE(check_f32(near(rng)));
  }
}

TEST(Fp16, SelectedEdgeCases) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  // zeros keep their sign
  EXPECT_EQ(bk::fp32_to_fp16(0.0f), 0x0000u);
  EXPECT_EQ(bk::fp32_to_fp16(-0.0f), 0x8000u);
  // largest finite and overflow
  EXPECT_EQ(bk::fp32_to_fp16(65504.0f), 0x7BFFu);
  EXPECT_EQ(bk::fp32_to_fp16(std::nextafter(65520.0f, 0.0f)), 0x7BFFu);
  EXPECT_EQ(bk::fp32_to_fp16(65520.0f), 0x7C00u);  // tie at the top rounds to inf
  EXPECT_EQ(bk::fp32_to_fp16(-65520.0f), 0xFC00u);
  EXPECT_EQ(bk::fp32_to_fp16(1e10f), 0x7C00u);
  EXPECT_EQ(bk::fp32_to_fp16(std::numeric_limits<float>::max()), 0x7C00u);
  EXPECT_EQ(bk::fp32_to_fp16(inf), 0x7C00u);
  EXPECT_EQ(bk::fp32_to_fp16(-inf), 0xFC00u);
  // RNE in the normal range: 1 + 2^-11 is halfway between 1 and 1 + 2^-10
  EXPECT_EQ(bk::fp32_to_fp16(1.0f + 0x1p-11f), 0x3C00u);
  EXPECT_EQ(bk::fp32_to_fp16(1.0f + 3 * 0x1p-11f), 0x3C02u);
  EXPECT_EQ(bk::fp32_to_fp16(std::nextafter(1.0f + 0x1p-11f, 2.0f)), 0x3C01u);
  // subnormals: smallest 2^-24, ties to even at 2^-25 and 3 * 2^-25
  EXPECT_EQ(bk::fp32_to_fp16(0x1p-24f), 0x0001u);
  EXPECT_EQ(bk::fp32_to_fp16(0x1p-25f), 0x0000u);
  EXPECT_EQ(bk::fp32_to_fp16(std::nextafter(0x1p-25f, 1.0f)), 0x0001u);
  EXPECT_EQ(bk::fp32_to_fp16(3 * 0x1p-25f), 0x0002u);
  EXPECT_EQ(bk::fp32_to_fp16(-0x1p-24f), 0x8001u);
  EXPECT_EQ(bk::fp32_to_fp16(1023 * 0x1p-24f), 0x03FFu);  // largest subnormal
  EXPECT_EQ(bk::fp32_to_fp16(0x1p-14f), 0x0400u);         // smallest normal
  EXPECT_EQ(bk::fp32_to_fp16(1023.5f * 0x1p-24f), 0x0400u);  // rounds up into normal
  EXPECT_EQ(bk::fp32_to_fp16(std::numeric_limits<float>::denorm_min()), 0x0000u);
  // NaN: canonical quiet NaN, sign kept, payload dropped (ggml software path)
  EXPECT_EQ(bk::fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()), 0x7E00u);
  EXPECT_EQ(bk::fp32_to_fp16(-std::numeric_limits<float>::quiet_NaN()), 0xFE00u);
  EXPECT_EQ(bk::fp32_to_fp16(std::bit_cast<float>(0x7F800001u)), 0x7E00u);  // signalling
  EXPECT_EQ(bk::fp32_to_fp16(std::bit_cast<float>(0x7FFFFFFFu)), 0x7E00u);
  // back conversion
  EXPECT_EQ(bk::fp16_to_fp32(0x3C00u), 1.0f);
  EXPECT_EQ(bk::fp16_to_fp32(0x7BFFu), 65504.0f);
  EXPECT_EQ(bk::fp16_to_fp32(0x0001u), 0x1p-24f);
  EXPECT_EQ(bk::fp16_to_fp32(0x7C00u), inf);
  EXPECT_EQ(bk::fp16_to_fp32(0xFC00u), -inf);
  EXPECT_TRUE(std::signbit(bk::fp16_to_fp32(0x8000u)));
  EXPECT_TRUE(std::isnan(bk::fp16_to_fp32(0x7E00u)));
  static_assert(bk::fp32_to_fp16(1.0f) == 0x3C00u);  // usable in constant expressions
  static_assert(bk::fp16_to_fp32(0xC000u) == -2.0f);
}

TEST(Fp16, RowHelpers) {
  float x[5] = {0.5f, -1.25f, 65504.0f, 1e-8f, 3.0f};
  uint16_t h[5];
  float y[5];
  bk::fp32_to_fp16_row(x, h, 5);
  bk::fp16_to_fp32_row(h, y, 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(h[i], bk::fp32_to_fp16(x[i]));
    EXPECT_EQ(y[i], bk::fp16_to_fp32(h[i]));
  }
}

}  // namespace
