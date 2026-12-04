// Golden tests with board numbers for the KV cache metadata (docs/plan.md
// 13.3): G-05 .. G-10 (board sections 5-8), G-13 (cache full) and the size
// rows G-01a/b/c and G-02.
//
// Base setup: 32 layers, 8 KV heads x 128, 2 slots, F16, n_kv_pad 1,
// non-unified, kv_size 4096 per stream (board cell example). The buffers come
// from the lazy mmap allocator: only touched pages cost memory.
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/sizing.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

using vec = std::vector<uint32_t>;

model_memory_spec board_spec() {
  return model_memory_spec::transformer(32, 8, 128);
}

memory_params board_params(uint32_t n_kv_pad = 1) {
  memory_params p;
  p.kv_size = 4096;
  p.n_seq_max = 2;
  p.unified = false;
  p.type_k = dtype::f16;
  p.type_v = dtype::f16;
  p.n_kv_pad = n_kv_pad;
  p.alloc = &lazy_mmap_allocator();
  return p;
}

vec iota(uint32_t a, uint32_t n) {
  vec v(n);
  for (uint32_t i = 0; i < n; ++i) {
    v[i] = a + i;
  }
  return v;
}

// Applies every ubatch of a context; returns the number of ubatches.
int apply_all(memory_context_i& ctx) {
  int n = 0;
  do {
    EXPECT_TRUE(ctx.apply());
    ++n;
  } while (ctx.next());
  return n;
}

// Board flow with n_kv_pad as parameter (1 = board, 256 = llama.cpp).
class BoardFlow : public ::testing::TestWithParam<uint32_t> {
 protected:
  void SetUp() override {
    kv_ = std::make_unique<kv_cache>(board_spec(), board_params(GetParam()));
  }

  // G-05: 60 tokens of slot 0 and 30 tokens of slot 1 in one batch
  void initial_state() {
    batch_builder b;
    b.add_run(0, 0, 60, true).add_run(1, 0, 30, true);
    balloc_.init(b.view(), kv_.get(), 2, false);
    auto ctx = kv_->init_batch(balloc_, 512, false);
    ASSERT_EQ(ctx->get_status(), memory_status::success);
    apply_all(*ctx);
    kv_->check_invariants();
  }

  // G-07: prefill of positions 9..20, output only the last token
  memory_context_ptr prefill() {
    batch_builder b;
    b.add_run(0, 9, 12, true);
    balloc_.init(b.view(), kv_.get(), 2, false);
    auto ctx = kv_->init_batch(balloc_, 512, false);
    EXPECT_EQ(ctx->get_status(), memory_status::success);
    EXPECT_TRUE(ctx->apply());
    return ctx;
  }

  std::unique_ptr<kv_cache> kv_;
  batch_allocr balloc_;
};

TEST_P(BoardFlow, G05_InitialState) {
  initial_state();
  const kv_cells& s0 = kv_->cells(0);
  for (uint32_t i = 0; i < 60; ++i) {
    ASSERT_EQ(s0.pos_get(i), static_cast<pos_t>(i));
    ASSERT_EQ(s0.seq_count(i), 1);
    ASSERT_EQ(s0.seq_get(i), 0);
  }
  EXPECT_TRUE(s0.is_empty(60));
  EXPECT_EQ(kv_->head(0), 60u);
  EXPECT_EQ(s0.get_used(), 60u);
  EXPECT_EQ(kv_->seq_pos_min(0), 0);
  EXPECT_EQ(kv_->seq_pos_max(0), 59);
  // stream 1 holds slot 1 only, nothing of slot 0
  const kv_cells& s1 = kv_->cells(1);
  EXPECT_EQ(s1.get_used(), 30u);
  EXPECT_EQ(s1.seq_n_cells(0), 0u);
  EXPECT_EQ(s1.seq_n_cells(1), 30u);
  EXPECT_EQ(kv_->head(1), 30u);
  EXPECT_EQ(kv_->seq_pos_max(1), 29);
}

TEST_P(BoardFlow, G06_SeqRmKeepsThePrefix) {
  initial_state();
  const uint64_t stream1 = kv_->cells(1).digest();
  EXPECT_TRUE(kv_->can_seq_rm(0, 9, -1));
  EXPECT_TRUE(kv_->seq_rm(0, 9, -1));
  kv_->check_invariants();
  const kv_cells& s0 = kv_->cells(0);
  for (uint32_t i = 0; i < 9; ++i) {
    EXPECT_EQ(s0.pos_get(i), static_cast<pos_t>(i));
  }
  for (uint32_t i = 9; i < 4096; ++i) {
    ASSERT_TRUE(s0.is_empty(i)) << i;
  }
  EXPECT_EQ(kv_->head(0), 9u);
  EXPECT_EQ(s0.get_used(), 9u);
  EXPECT_EQ(kv_->seq_pos_max(0), 8);
  EXPECT_EQ(kv_->cells(1).digest(), stream1);
}

TEST_P(BoardFlow, G07_Prefill) {
  initial_state();
  ASSERT_TRUE(kv_->seq_rm(0, 9, -1));
  batch_builder b;
  b.add_run(0, 9, 12, true);
  balloc_.init(b.view(), kv_.get(), 2, false);
  EXPECT_EQ(balloc_.n_outputs(), 1u);
  auto ctx = kv_->init_batch(balloc_, 512, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  ASSERT_NE(a, nullptr);
  const auto slots = a->slot_indices(0);
  EXPECT_EQ(vec(slots.begin(), slots.end()), iota(9, 12));
  EXPECT_TRUE(a->slot_indices(1).empty());
  EXPECT_EQ(kv_->head(0), 21u);
  EXPECT_EQ(a->get_n_kv(0), GetParam() == 1 ? 21u : 256u);
  EXPECT_FALSE(ctx->next());  // exactly one ubatch
  kv_->check_invariants();
}

TEST_P(BoardFlow, G08_Mask12x21) {
  initial_state();
  ASSERT_TRUE(kv_->seq_rm(0, 9, -1));
  auto ctx = prefill();
  attn_context_i* a = ctx->attn();
  const uint32_t n_kv = a->get_n_kv(0);
  ASSERT_EQ(a->stream_tokens(0).size(), 12u);
  std::vector<float> m(size_t{12} * n_kv);
  ASSERT_TRUE(a->set_input_kq_mask(0, 0, m.data(), n_kv, {}));
  size_t visible = 0;
  size_t masked_in_21 = 0;
  for (uint32_t r = 0; r < 12; ++r) {
    for (uint32_t j = 0; j < n_kv; ++j) {
      const float v = m[r * n_kv + j];
      const bool vis = j <= 9 + r;  // row r (pos 9 + r) sees cells 0..9+r
      EXPECT_EQ(v == 0.0f, vis) << "row " << r << " cell " << j;
      EXPECT_TRUE(v == 0.0f || (std::isinf(v) && v < 0.0f));
      visible += v == 0.0f ? 1 : 0;
      masked_in_21 += (j < 21 && v != 0.0f) ? 1 : 0;
    }
  }
  EXPECT_EQ(visible, 186u);
  EXPECT_EQ(masked_in_21, 66u);
  // every layer gives the same mask
  std::vector<float> m31(size_t{12} * n_kv);
  ASSERT_TRUE(a->set_input_kq_mask(31, 0, m31.data(), n_kv, {}));
  EXPECT_EQ(m31, m);
}

TEST_P(BoardFlow, G09_Decode) {
  initial_state();
  ASSERT_TRUE(kv_->seq_rm(0, 9, -1));
  { auto ctx = prefill(); }
  batch_builder b;
  b.add(21, {0}, true);
  balloc_.init(b.view(), kv_.get(), 2, false);
  auto ctx = kv_->init_batch(balloc_, 512, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  EXPECT_EQ(a->slot_indices(0)[0], 21u);
  EXPECT_EQ(kv_->head(0), 22u);
  const uint32_t n_kv = a->get_n_kv(0);
  EXPECT_EQ(n_kv, GetParam() == 1 ? 22u : 256u);
  std::vector<float> m(n_kv);
  ASSERT_TRUE(a->set_input_kq_mask(0, 0, m.data(), n_kv, {}));
  size_t visible = 0;
  for (const float v : m) {
    visible += v == 0.0f ? 1 : 0;
  }
  EXPECT_EQ(visible, 22u);
  kv_->check_invariants();
}

TEST_P(BoardFlow, G10_BoardSection8) {
  // cache holds pos 0..8 of slot 0, the batch brings pos 9, 10, 11
  initial_state();
  ASSERT_TRUE(kv_->seq_rm(0, 9, -1));
  batch_builder b;
  b.add_run(0, 9, 3, true);
  balloc_.init(b.view(), kv_.get(), 2, false);
  auto ctx = kv_->init_batch(balloc_, 512, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  const uint32_t n_kv = a->get_n_kv(0);
  std::vector<float> m(size_t{3} * n_kv);
  ASSERT_TRUE(a->set_input_kq_mask(0, 0, m.data(), n_kv, {}));
  for (uint32_t r = 0; r < 3; ++r) {
    for (uint32_t j = 0; j < n_kv; ++j) {
      EXPECT_EQ(m[r * n_kv + j] == 0.0f, j <= 9 + r) << "row " << r << " cell " << j;
    }
  }
  // the stream of slot 1 never appears in slot 0's ubatch
  EXPECT_TRUE(a->stream_tokens(1).empty());
  EXPECT_TRUE(a->slot_indices(1).empty());
}

INSTANTIATE_TEST_SUITE_P(Pad, BoardFlow, ::testing::Values(1u, 256u),
                         [](const ::testing::TestParamInfo<uint32_t>& i) {
                           return "n_kv_pad_" + std::to_string(i.param);
                         });

// G-13: kv_size 16 fully occupied, one more token -> failed_prepare, digest
// unchanged and (from M7) state_write byte-identical
TEST(GoldenKv, G13_CacheFull) {
  memory_params p;
  p.kv_size = 16;
  p.n_seq_max = 1;
  p.type_k = dtype::f16;
  p.type_v = dtype::f16;
  kv_cache kv(model_memory_spec::transformer(2, 8, 128), p);
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 16, true);
  balloc.init(b.view(), &kv, 1, false);
  auto ctx = kv.init_batch(balloc, 512, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  apply_all(*ctx);
  EXPECT_EQ(kv.cells(0).get_used(), 16u);
  const uint64_t digest = kv.state_digest();
  buffer_writer before;
  kv.state_write(before);
  batch_builder one;
  one.add(16, {0}, true);
  balloc.init(one.view(), &kv, 1, false);
  auto full = kv.init_batch(balloc, 512, false);
  EXPECT_EQ(full->get_status(), memory_status::failed_prepare);
  EXPECT_FALSE(full->apply());
  EXPECT_EQ(kv.state_digest(), digest);
  buffer_writer after;
  kv.state_write(after);
  EXPECT_EQ(after.data(), before.data());
  EXPECT_EQ(after.n_bytes(), kv.state_size());
  kv.check_invariants();
}

// --- sizes (G-01a/b/c, G-02): breakdown == estimate_bytes == board value

uint64_t breakdown_bytes(const kv_cache& kv) {
  const memory_breakdown b = kv.get_breakdown();
  return b.k_bytes + b.v_bytes;
}

TEST(GoldenKv, G01a_SizeUnified) {
  memory_params p = board_params();
  p.unified = true;
  kv_cache kv(board_spec(), p);
  EXPECT_EQ(kv.n_stream(), 1u);
  EXPECT_EQ(breakdown_bytes(kv) / 4096, 131072u);  // 128 KiB per token
  EXPECT_EQ(breakdown_bytes(kv), 536870912u);      // "512 MiB"
  EXPECT_EQ(board_spec().estimate_bytes(p), breakdown_bytes(kv));
  EXPECT_EQ(kv.get_breakdown().per_layer.size(), 32u);
  EXPECT_EQ(kv.get_breakdown().per_layer[0], 2u * 1024 * 2 * 4096);
}

TEST(GoldenKv, G01b_SizeNonUnified) {
  memory_params p = board_params();
  p.kv_size = policies::kv_size_from_n_ctx(4096, 2, false);
  ASSERT_EQ(p.kv_size, 2048u);
  kv_cache kv(board_spec(), p);
  EXPECT_EQ(kv.n_stream(), 2u);
  EXPECT_EQ(breakdown_bytes(kv), 2u * 268435456u);
  EXPECT_EQ(board_spec().estimate_bytes(p), breakdown_bytes(kv));
}

TEST(GoldenKv, G01c_BoardCellExample) {
  kv_cache kv(board_spec(), board_params());  // 2 streams x 4096 cells (n_ctx 8192)
  EXPECT_EQ(breakdown_bytes(kv), 1073741824u);
  EXPECT_EQ(breakdown_bytes(kv) / kv.n_stream(), 536870912u);
  EXPECT_EQ(kv.get_breakdown().cells_total, 8192u);
  EXPECT_EQ(board_spec().estimate_bytes(board_params()), breakdown_bytes(kv));
}

TEST(GoldenKv, G02_SizeQ8_0AndF32) {
  memory_params q = board_params();
  q.unified = true;
  q.type_k = dtype::q8_0;
  q.type_v = dtype::q8_0;
  kv_cache kq(board_spec(), q);
  EXPECT_EQ(breakdown_bytes(kq) / 4096, 69632u);
  EXPECT_EQ(breakdown_bytes(kq), 285212672u);
  memory_params f = board_params();
  f.unified = true;
  f.type_k = dtype::f32;
  f.type_v = dtype::f32;
  kv_cache kf(board_spec(), f);
  EXPECT_EQ(breakdown_bytes(kf), 1073741824u);
}

}  // namespace
}  // namespace babe::kv::test
