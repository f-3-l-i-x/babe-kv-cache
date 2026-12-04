// Golden tests with board numbers for the KV data (docs/plan.md 13.3, M5):
//   G-06  seq_rm(0, 9, -1) leaves the K/V bytes of cells 9..59 unchanged
//         (only metadata changes; the data of freed cells stays in place)
//   G-11  stream views: the views of stream 0 contain no data of seq 1; in
//         unified mode the seq-1 cells are -inf in the seq-0 rows, so even
//         NaN in those cells does not reach the attention of seq 0
//
// Base setup (board): 32 layers, 8 KV heads x 128, 2 slots, F16, n_kv_pad 1,
// non-unified, kv_size 4096 per stream; lazy mmap buffers. The engine writes
// the K/V rows value(seq, pos, layer, d) of every token through cpy_k/cpy_v.
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv_ref/attention.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

constexpr uint32_t n_layer = 32;
constexpr uint32_t n_embd = 1024;  // 8 x 128

// An integer below 2048: exact in f16, different for neighbouring tokens,
// layers and sequences.
float value(seq_id_t seq, pos_t pos, int32_t il, uint32_t d, bool v) {
  const auto x = static_cast<uint32_t>(seq) * 1031U + static_cast<uint32_t>(pos) * 7U +
                 static_cast<uint32_t>(il) * 3U + d + (v ? 500U : 0U);
  return static_cast<float>(x % 2039U);
}

memory_params board_params(bool unified) {
  memory_params p;
  p.kv_size = 4096;
  p.n_seq_max = 2;
  p.unified = unified;
  p.type_k = dtype::f16;
  p.type_v = dtype::f16;
  p.n_kv_pad = 1;
  p.alloc = &lazy_mmap_allocator();
  return p;
}

// Engine side of one ubatch: K/V rows of every layer through cpy_k / cpy_v.
void write_ubatch(attn_context_i& a, const ubatch& ub) {
  std::vector<float> k(static_cast<size_t>(ub.n_tokens) * n_embd);
  std::vector<float> v(k.size());
  for (int32_t il = 0; il < static_cast<int32_t>(n_layer); ++il) {
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
      for (uint32_t d = 0; d < n_embd; ++d) {
        k[i * n_embd + d] = value(ub.seq_id[i][0], ub.pos[i], il, d, false);
        v[i * n_embd + d] = value(ub.seq_id[i][0], ub.pos[i], il, d, true);
      }
    }
    const std::array<int64_t, 4> ne{n_embd, ub.n_tokens, 1, 1};
    ASSERT_TRUE(a.cpy_k(il, tensor_view::contiguous(k.data(), dtype::f32, ne)));
    ASSERT_TRUE(a.cpy_v(il, tensor_view::contiguous(v.data(), dtype::f32, ne)));
  }
}

void decode_with_data(kv_cache& kv, batch_allocr& balloc, batch_builder& b) {
  balloc.init(b.view(), &kv, 2, false);
  auto ctx = kv.init_batch(balloc, 512, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
    write_ubatch(*ctx->attn(), ctx->get_ubatch());
  } while (ctx->next());
}

// G-05 with data: 60 tokens of slot 0, 30 tokens of slot 1
void initial_state(kv_cache& kv, batch_allocr& balloc) {
  batch_builder b;
  b.add_run(0, 0, 60, true).add_run(1, 0, 30, true);
  decode_with_data(kv, balloc, b);
}

// Raw bytes of cells [c0, c1) of stream s, K and V of every layer.
std::vector<std::byte> cell_bytes(const kv_cache& kv, uint32_t s, uint32_t c0, uint32_t c1) {
  std::vector<std::byte> out;
  for (int32_t il = 0; il < static_cast<int32_t>(n_layer); ++il) {
    for (const tensor_view& t : {kv.k_tensor(il), kv.v_tensor(il)}) {
      const auto* p = static_cast<const std::byte*>(t.data) + s * t.nb[2] + c0 * t.nb[1];
      out.insert(out.end(), p, p + (c1 - c0) * t.nb[1]);
    }
  }
  return out;
}

// Every cell c < n of a view holds the rows of (seq, pos_of(c)).
template <class PosOf>
void expect_view_holds(const tensor_view& view, int32_t il, bool is_v, seq_id_t seq, uint32_t n,
                       PosOf pos_of) {
  ASSERT_NE(view.data, nullptr);
  ASSERT_EQ(view.ne, (std::array<int64_t, 4>{128, 8, view.ne[2], 1}));
  for (uint32_t c = 0; c < n; ++c) {
    for (uint32_t h = 0; h < 8; ++h) {
      const std::byte* row = view.row(h, c);
      for (uint32_t j = 0; j < 128; ++j) {
        uint16_t x = 0;
        std::memcpy(&x, row + j * view.nb[0], 2);
        const float want = value(seq, pos_of(c), il, h * 128 + j, is_v);
        if (fp16_to_fp32(x) != want) {
          FAIL() << (is_v ? "V" : "K") << " layer " << il << " cell " << c << " head " << h
                 << " dim " << j << ": " << fp16_to_fp32(x) << ", want " << want << " (seq " << seq
                 << ")";
        }
      }
    }
  }
}

TEST(GoldenKvData, G06_SeqRmKeepsTheBytesOfTheFreedCells) {
  kv_cache kv(model_memory_spec::transformer(n_layer, 8, 128), board_params(false));
  batch_allocr balloc;
  initial_state(kv, balloc);
  const std::vector<std::byte> prefix = cell_bytes(kv, 0, 0, 9);
  const std::vector<std::byte> freed = cell_bytes(kv, 0, 9, 60);
  const std::vector<std::byte> slot1 = cell_bytes(kv, 1, 0, 30);
  ASSERT_TRUE(kv.seq_rm(0, 9, -1));
  EXPECT_EQ(kv.head(0), 9u);
  EXPECT_EQ(kv.cells(0).get_used(), 9u);
  EXPECT_TRUE(cell_bytes(kv, 0, 9, 60) == freed);  // K/V bytes of cells 9..59 unchanged
  EXPECT_TRUE(cell_bytes(kv, 0, 0, 9) == prefix);
  EXPECT_TRUE(cell_bytes(kv, 1, 0, 30) == slot1);
  // G-07 prefill (pos 9..20) overwrites cells 9..20 only; 21..59 keep their bytes
  batch_builder b;
  b.add_run(0, 9, 12, true);
  decode_with_data(kv, balloc, b);
  EXPECT_TRUE(cell_bytes(kv, 0, 0, 9) == prefix);
  // cells 21..59 of every tensor: compare against the saved bytes of 9..59
  const std::vector<std::byte> now = cell_bytes(kv, 0, 21, 60);
  std::vector<std::byte> want;
  const size_t per_cell = size_t{2} * n_embd;  // f16 row
  for (uint32_t t = 0; t < 2 * n_layer; ++t) {
    const auto* base = freed.data() + size_t{t} * 51 * per_cell;
    want.insert(want.end(), base + 12 * per_cell, base + 51 * per_cell);
  }
  EXPECT_TRUE(now == want);
}

TEST(GoldenKvData, G11_StreamViewsHoldOnlyTheirSequence) {
  kv_cache kv(model_memory_spec::transformer(n_layer, 8, 128), board_params(false));
  batch_allocr balloc;
  initial_state(kv, balloc);
  // decode pos 60 of slot 0: the context views of both streams
  batch_builder b;
  b.add(60, {0}, true);
  balloc.init(b.view(), &kv, 2, false);
  auto ctx = kv.init_batch(balloc, 512, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  write_ubatch(*a, ctx->get_ubatch());
  ASSERT_EQ(a->get_n_kv(0), 61u);
  ASSERT_TRUE(a->stream_tokens(1).empty());
  for (const int32_t il : {0, 17, 31}) {
    for (const bool is_v : {false, true}) {
      // stream 0: cells 0..60 = slot 0 at pos 0..60, nothing of slot 1
      const tensor_view s0 = is_v ? a->get_v(il, 0) : a->get_k(il, 0);
      expect_view_holds(s0, il, is_v, 0, 61, [](uint32_t c) { return static_cast<pos_t>(c); });
      // stream 1 (not part of the ubatch, same n_kv): slot 1 at cells 0..29, zero beyond
      const tensor_view s1 = is_v ? a->get_v(il, 1) : a->get_k(il, 1);
      expect_view_holds(s1, il, is_v, 1, 30, [](uint32_t c) { return static_cast<pos_t>(c); });
      for (uint32_t c = 30; c < 61; ++c) {
        uint16_t x = 1;
        std::memcpy(&x, s1.row(0, c), 2);
        EXPECT_EQ(x, 0u) << "stream 1 cell " << c;
      }
    }
  }
}

TEST(GoldenKvData, G11_UnifiedSeq1CellsNeverReachSeq0) {
  kv_cache kv(model_memory_spec::transformer(n_layer, 8, 128), board_params(true));
  batch_allocr balloc;
  initial_state(kv, balloc);  // split_simple: cells 0..59 slot 0, 60..89 slot 1
  ASSERT_EQ(kv.cells(0).seq_get(60), 1);
  batch_builder b;
  b.add(60, {0}, true);
  balloc.init(b.view(), &kv, 2, false);
  auto ctx = kv.init_batch(balloc, 512, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  write_ubatch(*a, ctx->get_ubatch());
  ASSERT_EQ(a->slot_indices(0)[0], 90u);
  const uint32_t n_kv = a->get_n_kv(0);
  ASSERT_EQ(n_kv, 91u);
  std::vector<float> mask(n_kv);
  ASSERT_TRUE(a->set_input_kq_mask(0, 0, mask.data(), n_kv, {}));
  for (uint32_t c = 0; c < n_kv; ++c) {
    const bool seq1 = c >= 60 && c < 90;
    EXPECT_EQ(std::isinf(mask[c]) && mask[c] < 0, seq1) << "cell " << c;
  }
  // attention of the seq-0 token (32 query heads) with and without NaN in
  // the seq-1 cells of layer 0
  std::vector<float> q(size_t{128} * 32);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = static_cast<float>(i % 13) * 0.01f - 0.06f;
  }
  ref::attention_args args;
  args.q = q.data();
  args.n_tokens = 1;
  args.n_head = 32;
  args.k = a->get_k(0, 0);
  args.v = a->get_v(0, 0);
  args.mask = mask.data();
  args.mask_row_stride = n_kv;
  args.scale = ref::default_scale(128);
  const ref::attention_result clean = ref::attention(args, ref::attention_mode::skipping);
  for (const tensor_view& t : {kv.k_tensor(0), kv.v_tensor(0)}) {
    auto* p = static_cast<std::byte*>(t.data) + 60 * t.nb[1];
    std::memset(p, 0xFF, 30 * t.nb[1]);  // f16 NaN
  }
  const ref::attention_result poisoned = ref::attention(args, ref::attention_mode::skipping);
  EXPECT_EQ(poisoned.out, clean.out);
  for (const float x : clean.out) {
    ASSERT_TRUE(std::isfinite(x));
  }
}

}  // namespace
}  // namespace babe::kv::test
