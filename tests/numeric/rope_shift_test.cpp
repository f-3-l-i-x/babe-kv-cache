// The built-in K-shift (babe::kv::rope_shift_rows, rope_shift_fn and the C
// facade's babe_kv_rope_shift_rows / babe_kv_update_rope) against the test
// oracle ref::rope_shift_rows: bit-identical for f32, f16 and q8_0, NORM
// and NEOX, random rows and deltas (docs/semantics.md S-04, S-50).
#include <gtest/gtest.h>

#include <babe_kv/abi.hpp>
#include <babe_kv/allocator.hpp>
#include <babe_kv/buffer.hpp>
#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/rope.hpp>
#include <babe_kv_testkit/rng.hpp>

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

struct rows {
  bk::buffer buf;
  bk::tensor_view k;
  rows(bk::dtype t, int64_t n_embd, int64_t n_cells)
      : buf(bk::row_bytes(t, n_embd) * static_cast<size_t>(n_cells), bk::default_allocator()),
        k(bk::tensor_view::contiguous(buf.data(), t, {n_embd, n_cells, 1, 1})) {}
};

// Fills the rows with values in [-scale, scale) (converted to the dtype).
void fill(rows& r, uint64_t seed, float scale) {
  bk::testkit::rng g(seed);
  std::vector<float> x(static_cast<size_t>(r.k.ne[0]));
  for (int64_t c = 0; c < r.k.ne[1]; ++c) {
    for (auto& v : x) {
      v = scale * (static_cast<float>(g.below(1U << 20)) / static_cast<float>(1U << 19) - 1.0f);
    }
    bk::from_f32(r.k.type, x.data(), r.k.row(c), r.k.ne[0]);
  }
}

class RopeShiftTest : public ::testing::TestWithParam<bk::dtype> {};

TEST_P(RopeShiftTest, BitIdenticalToTheReference) {
  const bk::dtype t = GetParam();
  for (uint64_t seed = 1; seed <= 40; ++seed) {
    bk::testkit::rng g(seed * 977);
    const int64_t head_dim = static_cast<int64_t>(g.below(3) + 1) * 32;  // 32, 64, 96 (q8_0 blocks)
    const int64_t n_head = g.below(3) + 1;
    const int64_t n_cells = g.below(12) + 1;
    const int32_t n_rot =
        2 * static_cast<int32_t>(g.below(static_cast<uint32_t>(head_dim / 2)) + 1);
    const int32_t mode = g.percent(50) ? 0 : 2;
    const float base = g.percent(50) ? 10000.0f : 500000.0f;
    const float fscale = g.percent(70) ? 1.0f : 0.25f;
    std::vector<bk::pos_t> delta(static_cast<size_t>(n_cells));
    for (auto& d : delta) {
      d = g.percent(20) ? 0 : g.range(-5000, 5000);
    }
    rows a(t, head_dim * n_head, n_cells);
    rows b(t, head_dim * n_head, n_cells);
    fill(a, seed, g.percent(50) ? 1.0f : 40.0f);
    std::memcpy(b.buf.data(), a.buf.data(), a.buf.size());
    bk::rope_shift_rows(a.k, static_cast<uint32_t>(head_dim), delta,
                        bk::rope_spec{n_rot, mode, base, fscale});
    ref::rope_shift_rows(b.k, static_cast<uint32_t>(head_dim), delta,
                         ref::rope_params{n_rot, mode, base, fscale});
    ASSERT_EQ(std::memcmp(a.buf.data(), b.buf.data(), a.buf.size()), 0)
        << bk::traits(t).name << " seed " << seed << " head_dim " << head_dim << " n_rot " << n_rot
        << " mode " << mode;
  }
}

TEST_P(RopeShiftTest, ShiftFnUsesTheHeadSizeOfTheLayer) {
  const bk::dtype t = GetParam();
  bk::model_memory_spec spec = bk::model_memory_spec::transformer(3, 2, 64);
  spec.layers[1].kind = bk::layer_kind::recurrent;  // not an attention layer
  spec.layers[1].n_embd_r = 8;
  spec.layers[2].head_dim_k = 32;
  const bk::rope_spec rope{32, 2, 10000.0f, 1.0f};
  const bk::shift_fn fn = bk::rope_shift_fn(spec);
  const std::vector<bk::pos_t> delta{3, 0, -7, 11};
  for (const int32_t il : {0, 2}) {
    const auto hd = static_cast<int64_t>(spec.layers[static_cast<size_t>(il)].head_dim_k);
    rows a(t, 2 * hd, 4);
    rows b(t, 2 * hd, 4);
    fill(a, 5 + static_cast<uint64_t>(il), 2.0f);
    std::memcpy(b.buf.data(), a.buf.data(), a.buf.size());
    fn(il, 0, a.k, delta, rope);
    ref::rope_shift_rows(b.k, static_cast<uint32_t>(hd), delta,
                         ref::rope_params{rope.n_rot, rope.mode, rope.freq_base, rope.freq_scale});
    EXPECT_EQ(std::memcmp(a.buf.data(), b.buf.data(), a.buf.size()), 0) << "layer " << il;
  }
  rows c(t, 128, 4);
  try {
    fn(1, 0, c.k, delta, rope);
    ADD_FAILURE() << "layer 1 is recurrent";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::invalid_arg);
  }
  EXPECT_THROW(fn(3, 0, c.k, delta, rope), bk::error);
  EXPECT_THROW(fn(-1, 0, c.k, delta, rope), bk::error);
}

TEST_P(RopeShiftTest, RejectsBadInputWithoutChangingTheRows) {
  const bk::dtype t = GetParam();
  rows r(t, 64, 4);
  fill(r, 3, 1.0f);
  const std::vector<std::byte> before(r.buf.data(), r.buf.data() + r.buf.size());
  const std::vector<bk::pos_t> delta3{1, 2, 3};
  const std::vector<bk::pos_t> delta4{1, 2, 3, 4};
  const bk::rope_spec ok{32, 0, 10000.0f, 1.0f};
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto code = [&](uint32_t head_dim, const std::vector<bk::pos_t>& d, const bk::rope_spec& rp,
                  bk::tensor_view v) {
    try {
      bk::rope_shift_rows(v, head_dim, d, rp);
    } catch (const bk::error& e) {
      return e.code();
    }
    return bk::errc::ok;
  };
  EXPECT_EQ(code(64, delta3, ok, r.k), bk::errc::invalid_arg);  // delta size
  EXPECT_EQ(code(48, delta4, ok, r.k), bk::errc::invalid_arg);  // 64 % 48 != 0
  EXPECT_EQ(code(16, delta4, ok, r.k), bk::errc::invalid_arg);  // n_rot > head_dim
  EXPECT_EQ(code(64, delta4, {33, 0, 10000.0f, 1.0f}, r.k), bk::errc::invalid_arg);
  EXPECT_EQ(code(64, delta4, {0, 0, 10000.0f, 1.0f}, r.k), bk::errc::invalid_arg);
  EXPECT_EQ(code(64, delta4, {32, 1, 10000.0f, 1.0f}, r.k), bk::errc::invalid_arg);
  EXPECT_EQ(code(64, delta4, {32, 0, nan, 1.0f}, r.k), bk::errc::invalid_arg);
  EXPECT_EQ(code(64, delta4, {32, 0, 10000.0f, 0.0f}, r.k), bk::errc::invalid_arg);
  bk::tensor_view null_view = r.k;
  null_view.data = nullptr;
  EXPECT_EQ(code(64, delta4, ok, null_view), bk::errc::invalid_arg);
  bk::tensor_view strided = r.k;
  strided.ne[2] = 2;  // not one stream
  EXPECT_EQ(code(64, delta4, ok, strided), bk::errc::invalid_arg);
  EXPECT_EQ(std::memcmp(r.buf.data(), before.data(), before.size()), 0);
}

TEST_P(RopeShiftTest, CFacadeRotatesLikeTheCore) {
  const bk::dtype t = GetParam();
  rows a(t, 128, 5);
  rows b(t, 128, 5);
  fill(a, 21, 3.0f);
  std::memcpy(b.buf.data(), a.buf.data(), a.buf.size());
  const std::vector<bk::pos_t> delta{0, 4, -9, 100, 1};
  bk::rope_shift_rows(a.k, 64, delta, bk::rope_spec{64, 2, 10000.0f, 1.0f});
  const babe_kv_tensor_view cv = bk::cabi::to_c(b.k);
  ASSERT_EQ(babe_kv_rope_shift_rows(&cv, 64, delta.data(), 5, 64, 2, 10000.0f, 1.0f), BABE_KV_OK);
  EXPECT_EQ(std::memcmp(a.buf.data(), b.buf.data(), a.buf.size()), 0);
  EXPECT_EQ(babe_kv_rope_shift_rows(&cv, 64, delta.data(), 4, 64, 2, 10000.0f, 1.0f),
            BABE_KV_E_INVALID);
  EXPECT_EQ(babe_kv_rope_shift_rows(&cv, 64, delta.data(), 5, 65, 2, 10000.0f, 1.0f),
            BABE_KV_E_INVALID);
  EXPECT_EQ(babe_kv_rope_shift_rows(nullptr, 64, delta.data(), 5, 64, 2, 10000.0f, 1.0f),
            BABE_KV_E_INVALID);
  EXPECT_EQ(babe_kv_rope_shift_rows(&cv, 64, nullptr, 5, 64, 2, 10000.0f, 1.0f), BABE_KV_E_INVALID);
}

INSTANTIATE_TEST_SUITE_P(AllTypes, RopeShiftTest,
                         ::testing::Values(bk::dtype::f32, bk::dtype::f16, bk::dtype::q8_0),
                         [](const auto& pinfo) {
                           return std::string(bk::traits(pinfo.param).name);
                         });

}  // namespace
