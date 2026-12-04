// tensor_view / tensor: ggml strides, stream views, bounds (docs/plan.md 4.2).
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/tensor.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace bk = babe::kv;

namespace {

using ne_t = std::array<int64_t, 4>;
using nb_t = std::array<size_t, 4>;

TEST(TensorView, ContiguousStridesFollowGgml) {
  std::byte dummy[1];
  auto v = bk::tensor_view::contiguous(dummy, bk::dtype::f32, {1024, 16, 2, 1});
  EXPECT_EQ(v.nb, (nb_t{4, 4096, 65536, 131072}));
  EXPECT_TRUE(v.is_contiguous());
  EXPECT_TRUE(v.has_dense_rows());
  EXPECT_EQ(v.nelements(), 1024 * 16 * 2);
  EXPECT_EQ(v.nrows(), 32);

  v = bk::tensor_view::contiguous(dummy, bk::dtype::f16, {1024, 16, 2, 1});
  EXPECT_EQ(v.nb, (nb_t{2, 2048, 32768, 65536}));

  v = bk::tensor_view::contiguous(dummy, bk::dtype::q8_0, {1024, 16, 2, 1});
  EXPECT_EQ(v.nb, (nb_t{34, 1088, 17408, 34816}));
  EXPECT_TRUE(v.is_contiguous());
}

TEST(TensorView, InvalidShapesGiveNullData) {
  std::byte dummy[1];
  EXPECT_EQ(bk::tensor_view::contiguous(dummy, bk::dtype::q8_0, {33, 1, 1, 1}).data, nullptr);
  EXPECT_EQ(bk::tensor_view::contiguous(dummy, bk::dtype::f32, {4, -1, 1, 1}).data, nullptr);
  EXPECT_EQ(bk::tensor_view::contiguous(dummy, static_cast<bk::dtype>(3), {4, 1, 1, 1}).data,
            nullptr);
}

TEST(TensorView, NonContiguousViews) {
  std::byte dummy[1];
  auto v = bk::tensor_view::contiguous(dummy, bk::dtype::f32, {8, 4, 1, 1});
  v.nb[1] = 64;  // padded rows
  EXPECT_FALSE(v.is_contiguous());
  EXPECT_TRUE(v.has_dense_rows());
  // transposed view: elements of a row are strided
  bk::tensor_view t = v;
  t.nb[0] = 16;
  t.nb[1] = 4;
  EXPECT_FALSE(t.is_contiguous());
  EXPECT_FALSE(t.has_dense_rows());
  // dims of size 1 ignore their stride, like ggml_is_contiguous
  auto s = bk::tensor_view::contiguous(dummy, bk::dtype::f32, {8, 4, 1, 1});
  s.nb[2] = 12345;
  s.nb[3] = 999;
  EXPECT_TRUE(s.is_contiguous());
}

TEST(TensorView, RowAddressing) {
  std::array<std::byte, 96> storage{};  // 4 x 3 x 2 x 2 f16 elements
  std::byte* base = storage.data();
  const auto v = bk::tensor_view::contiguous(base, bk::dtype::f16, {4, 3, 2, 2});
  EXPECT_EQ(v.row(0), base);
  EXPECT_EQ(v.row(2, 1, 1), base + size_t{2} * 8 + 24 + 48);
  for (int64_t r = 0; r < v.nrows(); ++r) {
    EXPECT_EQ(v.flat_row(r), v.row(r % 3, (r / 3) % 2, r / 6));
  }
}

TEST(Tensor, PlacedInBufferWithStreams) {
  bk::buffer buf(1 << 16, bk::default_allocator());
  // K of one layer: [n_embd_k_gqa = 64, kv_size = 16, n_stream = 2]
  const bk::tensor k("k_l0", bk::dtype::f16, {64, 16, 2, 1}, buf, 0);
  EXPECT_EQ(k.name(), "k_l0");
  EXPECT_EQ(k.bytes(), 64u * 2 * 16 * 2);
  EXPECT_EQ(k.type(), bk::dtype::f16);
  EXPECT_EQ(k.ne(), (ne_t{64, 16, 2, 1}));
  EXPECT_EQ(k.view().data, buf.data());
  EXPECT_TRUE(k.view().is_contiguous());

  const bk::tensor_view s0 = k.stream(0);
  const bk::tensor_view s1 = k.stream(1);
  EXPECT_EQ(s0.data, buf.data());
  EXPECT_EQ(s1.data, buf.data() + size_t{64} * 2 * 16);
  EXPECT_EQ(s1.ne, (ne_t{64, 16, 1, 1}));
  EXPECT_EQ(s1.nb, k.view().nb);
  EXPECT_TRUE(s1.is_contiguous());
  EXPECT_EQ(k.stream(2).data, nullptr);

  // second tensor at a 64-aligned offset after the first one
  const size_t off = (k.bytes() + 63) / 64 * 64;
  const bk::tensor v("v_l0", bk::dtype::q8_0, {64, 16, 2, 1}, buf, off);
  EXPECT_EQ(v.offset(), off);
  EXPECT_EQ(v.bytes(), 68u * 16 * 2);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(v.view().data) % 64, 0u);
  EXPECT_EQ(v.stream(1).data, buf.data() + off + size_t{68} * 16);
}

TEST(Tensor, TransposedVLayout) {
  bk::buffer buf(1 << 12, bk::default_allocator());
  // V with v_trans: [kv_size = 16, n_embd_v_gqa = 8, n_stream = 2]
  const bk::tensor vt("v_l0", bk::dtype::f32, {16, 8, 2, 1}, buf, 0);
  EXPECT_EQ(vt.stream(1).data, buf.data() + size_t{16} * 8 * 4);
  EXPECT_EQ(vt.view().nb[1], 64u);
}

TEST(Tensor, RejectsInvalidPlacement) {
  bk::buffer buf(1000, bk::default_allocator());
  auto expect_invalid = [&](auto&& make) {
    try {
      make();
      FAIL() << "expected error";
    } catch (const bk::error& e) {
      EXPECT_EQ(e.code(), bk::errc::invalid_arg);
    }
  };
  expect_invalid([&] { bk::tensor t("a", bk::dtype::f32, {251, 1, 1, 1}, buf, 0); });
  expect_invalid([&] { bk::tensor t("b", bk::dtype::f32, {10, 1, 1, 1}, buf, 980); });
  expect_invalid([&] { bk::tensor t("c", bk::dtype::f32, {1, 1, 1, 1}, buf, 2000); });
  expect_invalid([&] { bk::tensor t("d", bk::dtype::q8_0, {40, 1, 1, 1}, buf, 0); });
  expect_invalid([&] { bk::tensor t("e", bk::dtype::f16, {4, -2, 1, 1}, buf, 0); });
  expect_invalid([&] { bk::tensor t("f", static_cast<bk::dtype>(7), {4, 1, 1, 1}, buf, 0); });
  // exactly fitting is fine
  const bk::tensor t("g", bk::dtype::f32, {250, 1, 1, 1}, buf, 0);
  EXPECT_EQ(t.bytes(), 1000u);
}

}  // namespace
