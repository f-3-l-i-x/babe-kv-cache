// ops::set_rows / set_cols / get_rows_f32 / copy_stream on every dtype
// combination (docs/plan.md 4.2, 13.2 "tensor/ops").
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/ops.hpp>
#include <babe_kv/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

namespace bk = babe::kv;

namespace {

// Exactly representable in f16 (multiples of 1/8 in [-2.25, 2.25]).
float value(int64_t token, int64_t dim) {
  return static_cast<float>((token * 7 + dim * 3) % 37 - 18) / 8.0f;
}

// A source tensor [n_embd, n_tokens] of type t holding value(i, j).
struct src_tensor {
  std::vector<std::byte> bytes;
  bk::tensor_view view;

  src_tensor(bk::dtype t, int64_t n_embd, int64_t n_tokens, size_t row_pad = 0) {
    const size_t rb = bk::row_bytes(t, n_embd) + row_pad;
    bytes.resize(rb * static_cast<size_t>(n_tokens));
    view = bk::tensor_view::contiguous(bytes.data(), t, {n_embd, n_tokens, 1, 1});
    view.nb[1] = rb;
    view.nb[2] = view.nb[3] = rb * static_cast<size_t>(n_tokens);
    std::vector<float> row(static_cast<size_t>(n_embd));
    for (int64_t i = 0; i < n_tokens; ++i) {
      for (int64_t j = 0; j < n_embd; ++j) {
        row[static_cast<size_t>(j)] = value(i, j);
      }
      bk::from_f32(t, row.data(), view.row(i), n_embd);
    }
  }
};

std::vector<std::byte> snapshot(const bk::buffer& b) {
  return {b.data(), b.data() + b.size()};
}

std::string type_name(bk::dtype t) {
  return bk::traits(t).name;
}

class SetRowsTest : public ::testing::TestWithParam<std::tuple<bk::dtype, bk::dtype>> {};

TEST_P(SetRowsTest, ConvertsAndPlacesRows) {
  const auto [st, dt] = GetParam();
  constexpr int64_t n_embd = 64;
  constexpr int64_t kv_size = 8;
  bk::buffer buf(1 << 14, bk::default_allocator());
  const bk::tensor k("k", dt, {n_embd, kv_size, 2, 1}, buf, 0);

  for (const size_t pad : {size_t{0}, size_t{6}}) {  // dense and padded source rows
    buf.zero();
    const src_tensor src(st, n_embd, 3, pad);
    const std::vector<uint32_t> rows{5, 1, 12};  // 12 = stream 1, cell 4
    ASSERT_TRUE(bk::ops::set_rows(k.view(), src.view, rows));

    const size_t rb = bk::row_bytes(dt, n_embd);
    std::vector<float> f(n_embd);
    std::vector<std::byte> expect(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int64_t j = 0; j < n_embd; ++j) {
        f[static_cast<size_t>(j)] = value(static_cast<int64_t>(i), j);
      }
      bk::from_f32(dt, f.data(), expect.data(), n_embd);
      EXPECT_EQ(std::memcmp(k.view().flat_row(rows[i]), expect.data(), rb), 0) << "row " << rows[i];
    }
    // untouched rows stay zero
    for (int64_t r = 0; r < 2 * kv_size; ++r) {
      if (r == 5 || r == 1 || r == 12) {
        continue;
      }
      const std::byte* p = k.view().flat_row(r);
      for (size_t b = 0; b < rb; ++b) {
        ASSERT_EQ(p[b], std::byte{0}) << "row " << r;
      }
    }
    // stream view addresses the same row
    EXPECT_EQ(k.stream(1).row(4), k.view().flat_row(12));

    // get_rows_f32 reads back the (dequantized) values
    std::vector<float> got(3 * n_embd);
    ASSERT_TRUE(bk::ops::get_rows_f32(k.view(), rows, got.data()));
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int64_t j = 0; j < n_embd; ++j) {
        f[static_cast<size_t>(j)] = value(static_cast<int64_t>(i), j);
      }
      bk::from_f32(dt, f.data(), expect.data(), n_embd);
      std::vector<float> back(n_embd);
      bk::to_f32(dt, expect.data(), back.data(), n_embd);
      for (int64_t j = 0; j < n_embd; ++j) {
        EXPECT_EQ(got[i * n_embd + static_cast<size_t>(j)], back[static_cast<size_t>(j)]);
        if (dt != bk::dtype::q8_0) {
          EXPECT_EQ(back[static_cast<size_t>(j)], value(static_cast<int64_t>(i), j));
        }
      }
    }
  }
}

TEST_P(SetRowsTest, RejectsInvalidInputWithoutWriting) {
  const auto [st, dt] = GetParam();
  bk::buffer buf(1 << 14, bk::default_allocator());
  const bk::tensor k("k", dt, {64, 8, 2, 1}, buf, 0);
  const src_tensor src(st, 64, 3);
  const auto before = snapshot(buf);

  const std::vector<uint32_t> out_of_range{0, 16, 1};  // 16 rows exist
  EXPECT_FALSE(bk::ops::set_rows(k.view(), src.view, out_of_range));
  const std::vector<uint32_t> too_few{0, 1};
  EXPECT_FALSE(bk::ops::set_rows(k.view(), src.view, too_few));
  const src_tensor narrow(st, 32, 3);
  const std::vector<uint32_t> ok_rows{0, 1, 2};
  EXPECT_FALSE(bk::ops::set_rows(k.view(), narrow.view, ok_rows));
  bk::tensor_view strided = src.view;
  strided.nb[0] *= 2;  // elements not dense
  EXPECT_FALSE(bk::ops::set_rows(k.view(), strided, ok_rows));
  bk::tensor_view null_dst = k.view();
  null_dst.data = nullptr;
  EXPECT_FALSE(bk::ops::set_rows(null_dst, src.view, ok_rows));
  EXPECT_EQ(snapshot(buf), before);

  std::vector<float> got(64);
  const std::vector<uint32_t> bad_row{99};
  EXPECT_FALSE(bk::ops::get_rows_f32(k.view(), bad_row, got.data()));
  const std::vector<uint32_t> row0{0};
  EXPECT_FALSE(bk::ops::get_rows_f32(k.view(), row0, nullptr));
}

INSTANTIATE_TEST_SUITE_P(AllCombos, SetRowsTest,
                         ::testing::Combine(::testing::Values(bk::dtype::f32, bk::dtype::f16),
                                            ::testing::Values(bk::dtype::f32, bk::dtype::f16,
                                                              bk::dtype::q8_0)),
                         [](const auto& pinfo) {
                           return type_name(std::get<0>(pinfo.param)) + "_to_" +
                                  type_name(std::get<1>(pinfo.param));
                         });

TEST(SetRows, QuantizedSourceIsRejected) {
  bk::buffer buf(1 << 12, bk::default_allocator());
  const bk::tensor k("k", bk::dtype::q8_0, {32, 4, 1, 1}, buf, 0);
  const src_tensor src(bk::dtype::q8_0, 32, 1);
  const std::vector<uint32_t> rows{0};
  EXPECT_FALSE(bk::ops::set_rows(k.view(), src.view, rows));
}

TEST(SetRows, DuplicateTargetLastWriteWins) {
  bk::buffer buf(1 << 12, bk::default_allocator());
  const bk::tensor k("k", bk::dtype::f32, {4, 4, 1, 1}, buf, 0);
  const src_tensor src(bk::dtype::f32, 4, 2);
  const std::vector<uint32_t> rows{2, 2};
  ASSERT_TRUE(bk::ops::set_rows(k.view(), src.view, rows));
  float got[4];
  const std::vector<uint32_t> r2{2};
  ASSERT_TRUE(bk::ops::get_rows_f32(k.view(), r2, got));
  for (int j = 0; j < 4; ++j) {
    EXPECT_EQ(got[j], value(1, j));
  }
}

TEST(SetRows, EmptySourceIsANoOp) {
  bk::buffer buf(1 << 12, bk::default_allocator());
  const bk::tensor k("k", bk::dtype::f16, {4, 4, 1, 1}, buf, 0);
  std::byte dummy[1];
  const auto src = bk::tensor_view::contiguous(dummy, bk::dtype::f32, {4, 0, 1, 1});
  EXPECT_TRUE(bk::ops::set_rows(k.view(), src, {}));
}

class SetColsTest : public ::testing::TestWithParam<std::tuple<bk::dtype, bk::dtype>> {};

TEST_P(SetColsTest, WritesTransposedV) {
  const auto [st, dt] = GetParam();
  constexpr int64_t kv_size = 8;
  constexpr int64_t n_embd = 16;
  bk::buffer buf(1 << 12, bk::default_allocator());
  // v_trans layout [kv_size, n_embd_v_gqa, n_stream]
  const bk::tensor vt("v", dt, {kv_size, n_embd, 2, 1}, buf, 0);
  const src_tensor src(st, n_embd, 3);
  const std::vector<uint32_t> cells{2, 7, 9};  // 9 = stream 1, cell 1
  ASSERT_TRUE(bk::ops::set_cols(vt.view(), src.view, cells));

  const bk::tensor_view v = vt.view();
  auto read = [&](int64_t c, int64_t j, int64_t s) {
    const std::byte* p = static_cast<const std::byte*>(v.data) + static_cast<size_t>(c) * v.nb[0] +
                         static_cast<size_t>(j) * v.nb[1] + static_cast<size_t>(s) * v.nb[2];
    if (dt == bk::dtype::f32) {
      float f = 0;
      std::memcpy(&f, p, 4);
      return f;
    }
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return bk::fp16_to_fp32(h);
  };
  for (int64_t j = 0; j < n_embd; ++j) {
    EXPECT_EQ(read(2, j, 0), value(0, j));
    EXPECT_EQ(read(7, j, 0), value(1, j));
    EXPECT_EQ(read(1, j, 1), value(2, j));
    EXPECT_EQ(read(0, j, 0), 0.0f);
    EXPECT_EQ(read(1, j, 0), 0.0f);
    EXPECT_EQ(read(2, j, 1), 0.0f);
  }

  const auto before = snapshot(buf);
  const std::vector<uint32_t> bad{0, 1, 16};
  EXPECT_FALSE(bk::ops::set_cols(vt.view(), src.view, bad));
  const src_tensor wrong(st, 8, 3);
  EXPECT_FALSE(bk::ops::set_cols(vt.view(), wrong.view, cells));
  EXPECT_EQ(snapshot(buf), before);
}

// set_cols writes blocks of 64 tokens dimension by dimension (M11,
// docs/benchmarks.md): more than two blocks, cells out of order and in both
// streams, a padded source row stride; every element of every cell is
// checked, the untouched cells stay zero.
TEST_P(SetColsTest, ManyTokensInBlocksAndAnyCellOrder) {
  const auto [st, dt] = GetParam();
  constexpr int64_t kv_size = 100;
  constexpr int64_t n_embd = 8;
  constexpr int64_t n_tok = 150;
  const size_t es = dt == bk::dtype::f32 ? 4 : 2;
  bk::buffer buf(static_cast<size_t>(kv_size * n_embd * 2) * es, bk::default_allocator());
  const bk::tensor vt("v", dt, {kv_size, n_embd, 2, 1}, buf, 0);
  const src_tensor src(st, n_embd, n_tok, 6);
  std::vector<uint32_t> cells;
  for (int64_t i = 0; i < n_tok; ++i) {
    cells.push_back(static_cast<uint32_t>((i * 37 + 11) % (2 * kv_size)));  // a permutation
  }
  ASSERT_TRUE(bk::ops::set_cols(vt.view(), src.view, cells));
  const bk::tensor_view v = vt.view();
  std::vector<int64_t> token_of(2 * kv_size, -1);
  for (int64_t i = 0; i < n_tok; ++i) {
    token_of[cells[static_cast<size_t>(i)]] = i;
  }
  for (int64_t g = 0; g < 2 * kv_size; ++g) {
    for (int64_t j = 0; j < n_embd; ++j) {
      const std::byte* p =
          static_cast<const std::byte*>(v.data) + static_cast<size_t>(g % kv_size) * v.nb[0] +
          static_cast<size_t>(j) * v.nb[1] + static_cast<size_t>(g / kv_size) * v.nb[2];
      float got = 0.0f;
      if (dt == bk::dtype::f32) {
        std::memcpy(&got, p, 4);
      } else {
        uint16_t h = 0;
        std::memcpy(&h, p, 2);
        got = bk::fp16_to_fp32(h);
      }
      const int64_t i = token_of[static_cast<size_t>(g)];
      ASSERT_EQ(got, i < 0 ? 0.0f : value(i, j)) << "cell " << g << " dim " << j;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(FloatCombos, SetColsTest,
                         ::testing::Combine(::testing::Values(bk::dtype::f32, bk::dtype::f16),
                                            ::testing::Values(bk::dtype::f32, bk::dtype::f16)),
                         [](const auto& pinfo) {
                           return type_name(std::get<0>(pinfo.param)) + "_to_" +
                                  type_name(std::get<1>(pinfo.param));
                         });

TEST(SetCols, Q8_0CannotBeTransposed) {
  bk::buffer buf(1 << 12, bk::default_allocator());
  const bk::tensor vt("v", bk::dtype::q8_0, {32, 4, 1, 1}, buf, 0);
  const src_tensor src(bk::dtype::f32, 4, 1);
  const std::vector<uint32_t> cells{0};
  EXPECT_FALSE(bk::ops::set_cols(vt.view(), src.view, cells));
}

class CopyStreamTest : public ::testing::TestWithParam<bk::dtype> {};

TEST_P(CopyStreamTest, CopiesOneStreamIntoAnother) {
  const bk::dtype t = GetParam();
  bk::buffer buf(1 << 14, bk::default_allocator());
  const bk::tensor k("k", t, {64, 8, 3, 1}, buf, 0);
  const src_tensor src(bk::dtype::f32, 64, 8);
  std::vector<uint32_t> rows(8);
  for (uint32_t i = 0; i < 8; ++i) {
    rows[i] = i;  // fill stream 0
  }
  ASSERT_TRUE(bk::ops::set_rows(k.stream(0), src.view, rows));
  ASSERT_TRUE(bk::ops::copy_stream(k.stream(2), k.stream(0)));
  const size_t sb = k.view().nb[2];
  EXPECT_EQ(std::memcmp(k.stream(2).data, k.stream(0).data, sb), 0);
  const auto* s1 = static_cast<const std::byte*>(k.stream(1).data);
  for (size_t b = 0; b < sb; ++b) {
    ASSERT_EQ(s1[b], std::byte{0});
  }

  // row-wise path with padded rows
  bk::buffer buf2(1 << 14, bk::default_allocator());
  bk::tensor_view padded = bk::tensor_view::contiguous(buf2.data(), t, {64, 8, 1, 1});
  padded.nb[1] += 64;
  padded.nb[2] = padded.nb[3] = padded.nb[1] * 8;
  ASSERT_TRUE(bk::ops::copy_stream(padded, k.stream(0)));
  for (int64_t r = 0; r < 8; ++r) {
    EXPECT_EQ(std::memcmp(padded.row(r), k.stream(0).row(r), bk::row_bytes(t, 64)), 0);
  }

  const auto before = snapshot(buf);
  bk::tensor_view other = k.stream(1);
  other.ne[1] = 4;
  EXPECT_FALSE(bk::ops::copy_stream(other, k.stream(0)));
  other = k.stream(1);
  other.type = t == bk::dtype::f32 ? bk::dtype::f16 : bk::dtype::f32;
  EXPECT_FALSE(bk::ops::copy_stream(other, k.stream(0)));
  EXPECT_FALSE(bk::ops::copy_stream(k.stream(1), k.stream(3)));  // null source view
  EXPECT_EQ(snapshot(buf), before);
}

INSTANTIATE_TEST_SUITE_P(AllTypes, CopyStreamTest,
                         ::testing::Values(bk::dtype::f32, bk::dtype::f16, bk::dtype::q8_0),
                         [](const auto& pinfo) { return type_name(pinfo.param); });

// Review M1: hand-built views whose row/cell counts overflow int64 are
// rejected instead of evaluating nrows()/nelements() (signed overflow).
TEST(Ops, ViewsWithOverflowingCountsAreRejected) {
  constexpr int64_t p40 = int64_t{1} << 40;
  std::vector<float> storage(64, 1.0f);
  bk::tensor_view huge;
  huge.data = storage.data();
  huge.type = bk::dtype::f32;
  huge.ne = {1, p40, p40, 1};  // nrows() = 2^80
  huge.nb = {4, 4, 4, 4};
  const std::vector<uint32_t> rows{0};
  std::vector<float> out(4, 0.0f);
  EXPECT_FALSE(bk::ops::get_rows_f32(huge, rows, out.data()));
  const src_tensor src(bk::dtype::f32, 1, 1);
  EXPECT_FALSE(bk::ops::set_rows(huge, src.view, rows));
  EXPECT_FALSE(bk::ops::copy_stream(huge, huge));

  // set_cols: ne[1] == 0 hides kv_size * ne[2] * ne[3] = 2^80 from the
  // element count; the cell count is checked separately.
  bk::tensor_view vt;
  vt.data = storage.data();
  vt.type = bk::dtype::f32;
  vt.ne = {p40, 0, p40, 1};
  vt.nb = {4, 4, 4, 4};
  bk::tensor_view empty_rows;
  empty_rows.data = storage.data();
  empty_rows.type = bk::dtype::f32;
  empty_rows.ne = {0, 1, 1, 1};
  empty_rows.nb = {4, 0, 0, 0};
  EXPECT_FALSE(bk::ops::set_cols(vt, empty_rows, rows));
  EXPECT_EQ(storage[0], 1.0f);
}

}  // namespace
