// tensor_view / tensor: ggml strides, stream views, bounds (docs/plan.md 4.2).
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/tensor.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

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

// Review M1: strides used to wrap around in size_t, giving a view with
// nb = {4, 2^33, 0, 0} for {2^31, 2^31, 4, 1}.
TEST(TensorView, OverflowingShapesGiveNullData) {
  std::byte dummy[1];
  constexpr int64_t p31 = int64_t{1} << 31;
  constexpr int64_t p40 = int64_t{1} << 40;
  const std::array<std::pair<bk::dtype, ne_t>, 6> cases{{
      {bk::dtype::f32, {p31, p31, 4, 1}},             // total 2^66
      {bk::dtype::f32, {int64_t{1} << 62, 1, 1, 1}},  // nb[1] = 2^64
      {bk::dtype::f16, {p40, int64_t{1} << 30, 1, 1}},
      {bk::dtype::f32, {16, int64_t{1} << 60, 2, 1}},
      {bk::dtype::q8_0, {32 * p40, p40, 1, 1}},
      {bk::dtype::f32, {0, p40, p40, 1}},  // zero bytes, but nrows() overflows int64
  }};
  for (const auto& [t, ne] : cases) {
    const auto v = bk::tensor_view::contiguous(dummy, t, ne);
    EXPECT_EQ(v.data, nullptr) << ne[0] << " " << ne[1] << " " << ne[2];
    EXPECT_EQ(v.nb, (nb_t{0, 0, 0, 0}));
    bk::tensor_view w;
    w.data = dummy;
    w.type = t;
    w.ne = ne;
    w.nb = {4, 4, 4, 4};
    EXPECT_FALSE(w.is_contiguous());
  }
  EXPECT_FALSE(bk::detail::element_counts_fit({0, p40, p40, 1}));
  EXPECT_FALSE(bk::detail::element_counts_fit({1, 1, -1, 1}));
  EXPECT_TRUE(bk::detail::element_counts_fit({p40, 0, p40, p40}));
  // 2^61 f32 elements = 2^63 bytes > PTRDIFF_MAX; one row less fits
  EXPECT_EQ(bk::tensor_view::contiguous(dummy, bk::dtype::f32, {p31, int64_t{1} << 30, 1, 1}).data,
            nullptr);
  const auto ok =
      bk::tensor_view::contiguous(dummy, bk::dtype::f32, {p31, (int64_t{1} << 30) - 1, 1, 1});
  EXPECT_EQ(ok.data, dummy);
  EXPECT_EQ(ok.nb[3], size_t{4} * static_cast<size_t>(p31) * ((size_t{1} << 30) - 1));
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

// ggml_is_contiguous_m_n ignores nb[0] if ne[0] is exactly one block.
TEST(TensorView, Nb0IrrelevantForSingleBlockRows) {
  std::byte dummy[1];
  bk::tensor_view v;
  v.data = dummy;
  v.type = bk::dtype::f32;
  v.ne = {1, 4, 1, 1};
  v.nb = {8, 4, 16, 16};
  EXPECT_TRUE(v.is_contiguous());
  EXPECT_FALSE(v.has_dense_rows());  // the ops still require nb[0] == 4
  v.ne = {2, 4, 1, 1};
  v.nb = {8, 8, 32, 32};
  EXPECT_FALSE(v.is_contiguous());

  auto q = bk::tensor_view::contiguous(dummy, bk::dtype::q8_0, {32, 4, 1, 1});
  q.nb[0] = 99;
  EXPECT_TRUE(q.is_contiguous());
  q = bk::tensor_view::contiguous(dummy, bk::dtype::q8_0, {64, 4, 1, 1});
  q.nb[0] = 99;
  EXPECT_FALSE(q.is_contiguous());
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

// Review M1: these shapes used to wrap to a small byte count (often 0), were
// accepted on a 64-byte buffer, and ops then read far past the allocation.
TEST(Tensor, RejectsShapesWhoseSizeOverflows) {
  bk::buffer buf(64, bk::default_allocator());
  constexpr int64_t p31 = int64_t{1} << 31;
  const std::array<std::pair<bk::dtype, ne_t>, 6> cases{{
      {bk::dtype::f32, {p31, p31, 4, 1}},
      {bk::dtype::f32, {int64_t{1} << 62, 1, 1, 1}},
      {bk::dtype::f32, {16, int64_t{1} << 60, 2, 1}},
      {bk::dtype::f16, {int64_t{1} << 40, int64_t{1} << 30, 1, 1}},
      {bk::dtype::q8_0, {32, int64_t{1} << 59, 1, 2}},
      {bk::dtype::f32, {0, int64_t{1} << 40, int64_t{1} << 40, 1}},
  }};
  for (const auto& [t, ne] : cases) {
    try {
      const bk::tensor k("k", t, ne, buf, 0);
      FAIL() << "accepted with bytes = " << k.bytes();
    } catch (const bk::error& e) {
      EXPECT_EQ(e.code(), bk::errc::invalid_arg);
    }
  }
  // zero-sized but well-formed shapes are still accepted
  const bk::tensor z("z", bk::dtype::f32, {0, int64_t{1} << 40, 1, 1}, buf, 64);
  EXPECT_EQ(z.bytes(), 0u);
}

}  // namespace
