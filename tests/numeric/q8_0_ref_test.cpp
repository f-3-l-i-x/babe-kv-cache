// q8_0 bit-exact against a transcription of quantize_row_q8_0_ref
// (docs/plan.md 13.2 / 13.8): many random blocks over a wide range of scales,
// integer-valued blocks (exact .5 ties), sparse and degenerate blocks.
#include <gtest/gtest.h>

#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>
#include <babe_kv_testkit/ggml_oracle.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace bk = babe::kv;

namespace {

static_assert(sizeof(oracle::block_q8_0) == sizeof(bk::block_q8_0));

// Returns the index of the first differing block or -1.
int64_t compare_with_oracle(const std::vector<float>& x) {
  const auto n = static_cast<int64_t>(x.size());
  std::vector<bk::block_q8_0> got(x.size() / 32);
  std::vector<oracle::block_q8_0> ref(x.size() / 32);
  bk::quantize_row_q8_0(x.data(), got.data(), n);
  oracle::quantize_row_q8_0_ref(x.data(), ref.data(), n);
  for (size_t b = 0; b < got.size(); ++b) {
    if (std::memcmp(&got[b], &ref[b], sizeof(bk::block_q8_0)) != 0) {
      return static_cast<int64_t>(b);
    }
  }
  std::vector<float> y_got(x.size());
  std::vector<float> y_ref(x.size());
  bk::dequantize_row_q8_0(got.data(), y_got.data(), n);
  oracle::dequantize_row_q8_0(ref.data(), y_ref.data(), n);
  for (size_t i = 0; i < x.size(); ++i) {
    if (std::bit_cast<uint32_t>(y_got[i]) != std::bit_cast<uint32_t>(y_ref[i])) {
      return static_cast<int64_t>(i / 32);
    }
  }
  return -1;
}

TEST(Q8_0Ref, RandomBlocksAcrossScales) {
  std::mt19937 rng(2024);
  std::vector<float> x(size_t{32} * 256);
  for (int e = -30; e <= 30; e += 3) {
    const float scale = std::ldexp(1.0f, e);
    std::normal_distribution<float> dist(0.0f, scale);
    for (int rep = 0; rep < 4; ++rep) {
      for (float& v : x) {
        v = dist(rng);
      }
      ASSERT_EQ(compare_with_oracle(x), -1) << "scale 2^" << e;
    }
  }
}

TEST(Q8_0Ref, IntegerBlocksWithExactTies) {
  // amax = 127 gives d = 1 and id = 1, so x*id hits .5 exactly.
  std::mt19937 rng(99);
  std::uniform_int_distribution<int> q(-254, 254);
  std::vector<float> x(size_t{32} * 512);
  for (size_t b = 0; b < x.size() / 32; ++b) {
    for (size_t j = 0; j < 32; ++j) {
      x[b * 32 + j] = static_cast<float>(q(rng)) * 0.5f;
    }
    x[b * 32 + b % 32] = (b % 2 == 0) ? 127.0f : -127.0f;
  }
  ASSERT_EQ(compare_with_oracle(x), -1);
}

TEST(Q8_0Ref, RandomBitPatterns) {
  // Arbitrary finite and non-finite floats, including NaN, inf and subnormals.
  std::mt19937 rng(5);
  std::uniform_int_distribution<uint32_t> any;
  std::vector<float> x(size_t{32} * 1024);
  for (int rep = 0; rep < 4; ++rep) {
    for (float& v : x) {
      uint32_t u = any(rng);
      // keep most values in a sane exponent range, some fully random
      if ((u & 7u) != 0) {
        u = (u & 0x807FFFFFu) | ((100u + (u >> 24) % 60u) << 23);
      }
      std::memcpy(&v, &u, sizeof v);
    }
    ASSERT_EQ(compare_with_oracle(x), -1) << "rep " << rep;
  }
}

TEST(Q8_0Ref, DegenerateBlocks) {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<std::vector<float>> blocks;
  blocks.emplace_back(32, 0.0f);
  blocks.emplace_back(32, -0.0f);
  blocks.emplace_back(32, 1.0f);
  blocks.emplace_back(32, -65504.0f);
  blocks.emplace_back(32, std::numeric_limits<float>::denorm_min());
  blocks.emplace_back(32, std::numeric_limits<float>::max());
  std::vector<float> one_hot(32, 0.0f);
  one_hot[17] = 3.0f;
  blocks.push_back(one_hot);
  for (const float special : {nan, inf, -inf}) {
    for (const size_t pos : {size_t{0}, size_t{13}, size_t{31}}) {
      std::vector<float> b(32);
      for (size_t j = 0; j < 32; ++j) {
        b[j] = static_cast<float>(j) - 10.0f;
      }
      b[pos] = special;
      blocks.push_back(b);
    }
  }
  for (size_t i = 0; i < blocks.size(); ++i) {
    ASSERT_EQ(compare_with_oracle(blocks[i]), -1) << "block " << i;
  }
}

}  // namespace
