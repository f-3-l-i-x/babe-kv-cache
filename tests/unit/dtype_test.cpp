#include <gtest/gtest.h>

#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>

#include <cstdint>
#include <cstring>
#include <vector>

namespace bk = babe::kv;

namespace {

TEST(Dtype, IdsMatchGgmlType) {
  EXPECT_EQ(static_cast<uint32_t>(bk::dtype::f32), 0u);   // GGML_TYPE_F32
  EXPECT_EQ(static_cast<uint32_t>(bk::dtype::f16), 1u);   // GGML_TYPE_F16
  EXPECT_EQ(static_cast<uint32_t>(bk::dtype::q8_0), 8u);  // GGML_TYPE_Q8_0
}

TEST(Dtype, Traits) {
  const auto& f32 = bk::traits(bk::dtype::f32);
  EXPECT_STREQ(f32.name, "f32");
  EXPECT_EQ(f32.block_elems, 1u);
  EXPECT_EQ(f32.block_bytes, 4u);
  EXPECT_FALSE(f32.quantized);
  const auto& f16 = bk::traits(bk::dtype::f16);
  EXPECT_STREQ(f16.name, "f16");
  EXPECT_EQ(f16.block_elems, 1u);
  EXPECT_EQ(f16.block_bytes, 2u);
  EXPECT_FALSE(f16.quantized);
  const auto& q8 = bk::traits(bk::dtype::q8_0);
  EXPECT_STREQ(q8.name, "q8_0");
  EXPECT_EQ(q8.block_elems, 32u);
  EXPECT_EQ(q8.block_bytes, 34u);
  EXPECT_TRUE(q8.quantized);
}

TEST(Dtype, UnknownIdIsRejected) {
  const auto bad = static_cast<bk::dtype>(2);
  EXPECT_FALSE(bk::is_valid(bad));
  EXPECT_EQ(bk::find_traits(bad), nullptr);
  try {
    (void)bk::traits(bad);
    FAIL() << "expected error";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::invalid_arg);
  }
  EXPECT_THROW((void)bk::row_bytes(bad, 32), bk::error);
}

TEST(Dtype, RowBytes) {
  EXPECT_EQ(bk::row_bytes(bk::dtype::f32, 0), 0u);
  EXPECT_EQ(bk::row_bytes(bk::dtype::f32, 1024), 4096u);
  EXPECT_EQ(bk::row_bytes(bk::dtype::f16, 1024), 2048u);
  EXPECT_EQ(bk::row_bytes(bk::dtype::f16, 7), 14u);
  // plan 13.2: 1024 values = 32 blocks = 1088 bytes
  EXPECT_EQ(bk::row_bytes(bk::dtype::q8_0, 1024), 1088u);
  EXPECT_EQ(bk::row_bytes(bk::dtype::q8_0, 32), 34u);
  // board: 8 KV heads x 128 = 1024 per layer and token
  EXPECT_EQ(bk::row_bytes(bk::dtype::f16, int64_t{8} * 128) * 2 * 32, 131072u);
  EXPECT_EQ(bk::row_bytes(bk::dtype::q8_0, int64_t{8} * 128) * 2 * 32, 69632u);
}

TEST(Dtype, RowBytesRejectsPartialBlocksAndNegative) {
  for (const int64_t n : {1, 31, 33, 1000}) {
    try {
      (void)bk::row_bytes(bk::dtype::q8_0, n);
      FAIL() << "expected error for n = " << n;
    } catch (const bk::error& e) {
      EXPECT_EQ(e.code(), bk::errc::invalid_arg);
    }
    EXPECT_FALSE(bk::try_row_bytes(bk::dtype::q8_0, n).has_value());
  }
  EXPECT_THROW((void)bk::row_bytes(bk::dtype::f32, -1), bk::error);
  EXPECT_FALSE(bk::try_row_bytes(bk::dtype::f16, -2).has_value());
  static_assert(*bk::try_row_bytes(bk::dtype::q8_0, 64) == 68);
}

// Review M1: sizes used to wrap around in size_t (row_bytes(f32, 2^62) == 0).
TEST(Dtype, RowBytesRejectsSizesAbovePtrdiffMax) {
  constexpr int64_t big = int64_t{1} << 62;
  try {
    (void)bk::row_bytes(bk::dtype::f32, big);
    FAIL() << "expected error";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::invalid_arg);
  }
  EXPECT_FALSE(bk::try_row_bytes(bk::dtype::f32, big).has_value());
  EXPECT_FALSE(bk::try_row_bytes(bk::dtype::f16, INT64_MAX).has_value());
  EXPECT_FALSE(bk::try_row_bytes(bk::dtype::q8_0, INT64_MAX / 32 * 32).has_value());
  static_assert(!bk::try_row_bytes(bk::dtype::f32, big).has_value());
  // the largest representable f32 row: (PTRDIFF_MAX / 4) elements
  constexpr int64_t max_f32 = PTRDIFF_MAX / 4;
  EXPECT_EQ(bk::row_bytes(bk::dtype::f32, max_f32), static_cast<size_t>(max_f32) * 4);
  EXPECT_FALSE(bk::try_row_bytes(bk::dtype::f32, max_f32 + 1).has_value());
  // f16: every int64 count up to 2^62 - 1 fits
  EXPECT_EQ(bk::row_bytes(bk::dtype::f16, big - 1), static_cast<size_t>(big - 1) * 2);
  EXPECT_FALSE(bk::try_row_bytes(bk::dtype::f16, big).has_value());
}

TEST(Dtype, CheckedMul) {
  size_t out = 7;
  EXPECT_TRUE(bk::detail::checked_mul(0, SIZE_MAX, out));
  EXPECT_EQ(out, 0u);
  EXPECT_TRUE(bk::detail::checked_mul(3, 5, out));
  EXPECT_EQ(out, 15u);
  out = 7;
  EXPECT_FALSE(bk::detail::checked_mul(size_t{1} << 32, size_t{1} << 32, out));
  EXPECT_EQ(out, 7u);  // untouched on overflow
  EXPECT_FALSE(bk::detail::checked_mul(2, bk::detail::max_object_bytes / 2 + 1, out));
  EXPECT_TRUE(bk::detail::checked_mul(1, bk::detail::max_object_bytes, out));
  EXPECT_FALSE(bk::detail::checked_mul(size_t{1} << 32, size_t{1} << 32, out, SIZE_MAX));
  EXPECT_TRUE(bk::detail::checked_mul(size_t{1} << 31, size_t{1} << 32, out, SIZE_MAX));
  EXPECT_EQ(out, size_t{1} << 63);
}

TEST(Dtype, FromToF32) {
  std::vector<float> x(64);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(i) * 0.125f - 3.0f;
  }
  // f32: plain copy
  std::vector<float> y32(64);
  bk::from_f32(bk::dtype::f32, x.data(), y32.data(), 64);
  EXPECT_EQ(y32, x);
  std::vector<float> back(64);
  bk::to_f32(bk::dtype::f32, y32.data(), back.data(), 64);
  EXPECT_EQ(back, x);

  // f16: these values are exact in f16
  std::vector<uint16_t> y16(64);
  bk::from_f32(bk::dtype::f16, x.data(), y16.data(), 64);
  for (size_t i = 0; i < x.size(); ++i) {
    EXPECT_EQ(y16[i], bk::fp32_to_fp16(x[i]));
  }
  bk::to_f32(bk::dtype::f16, y16.data(), back.data(), 64);
  EXPECT_EQ(back, x);

  // q8_0: same bytes as quantize_row_q8_0
  std::vector<bk::block_q8_0> yq(2);
  std::vector<bk::block_q8_0> ref(2);
  bk::from_f32(bk::dtype::q8_0, x.data(), yq.data(), 64);
  bk::quantize_row_q8_0(x.data(), ref.data(), 64);
  EXPECT_EQ(std::memcmp(yq.data(), ref.data(), 2 * sizeof(bk::block_q8_0)), 0);
  bk::to_f32(bk::dtype::q8_0, yq.data(), back.data(), 64);
  std::vector<float> deq(64);
  bk::dequantize_row_q8_0(ref.data(), deq.data(), 64);
  EXPECT_EQ(back, deq);

  EXPECT_THROW(bk::from_f32(bk::dtype::q8_0, x.data(), yq.data(), 40), bk::error);
  EXPECT_THROW(bk::to_f32(bk::dtype::q8_0, yq.data(), back.data(), 40), bk::error);
  EXPECT_THROW(bk::from_f32(static_cast<bk::dtype>(5), x.data(), y32.data(), 4), bk::error);
}

}  // namespace
