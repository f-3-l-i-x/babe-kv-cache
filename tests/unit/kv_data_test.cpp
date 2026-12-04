// kv_cache tensor data (docs/plan.md 6.2, board 5.3/5.4; M5): cpy_k/cpy_v
// into the slot cells with conversion to the cache dtype, get_k/get_v views
// of the cells [0, n_kv) in ggml's stride convention (rows and transposed V),
// the lifetime rules L1/L2 for views and writes, init_full, multi-stream
// ubatches, immediate copies between streams, clear and the K-shift view.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/q8_0.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "batch_builder.hpp"
#include "kv_test_util.hpp"

namespace babe::kv::test {
namespace {

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

// value of element d of the K (v = false) or V row of token (seq, pos) in layer il
float val(seq_id_t seq, pos_t pos, int32_t il, uint32_t d, bool v = false) {
  return static_cast<float>(seq * 1000 + pos * 10 + il) + static_cast<float>(d) * 0.125f +
         (v ? 0.5f : 0.0f);
}

// f32 rows {n_embd, n_tokens} of the given (seq, pos) tokens
std::vector<float> rows(const std::vector<std::pair<seq_id_t, pos_t>>& toks, uint32_t n_embd,
                        int32_t il, bool v = false) {
  std::vector<float> r;
  for (const auto& [s, p] : toks) {
    for (uint32_t d = 0; d < n_embd; ++d) {
      r.push_back(val(s, p, il, d, v));
    }
  }
  return r;
}

// x as stored in a float cache of dtype t
float stored(dtype t, float x) {
  return t == dtype::f16 ? fp16_to_fp32(fp32_to_fp16(x)) : x;
}

tensor_view view2d(std::vector<float>& r, uint32_t n_embd) {
  return tensor_view::contiguous(r.data(), dtype::f32,
                                 {n_embd, static_cast<int64_t>(r.size() / n_embd), 1, 1});
}

// element (j, h, c) of a get_k/get_v view as f32 (f32/f16; q8_0 via its block)
float at(const tensor_view& v, int64_t j, int64_t h, int64_t c) {
  const std::byte* row = v.row(h, c);
  if (v.type == dtype::q8_0) {
    block_q8_0 blk{};
    std::memcpy(&blk, row + static_cast<size_t>(j / qk8_0) * sizeof(block_q8_0), sizeof blk);
    float out[qk8_0];
    dequantize_row_q8_0(&blk, out, qk8_0);
    return out[j % qk8_0];
  }
  const std::byte* p = row + static_cast<size_t>(j) * v.nb[0];
  if (v.type == dtype::f32) {
    float f = 0;
    std::memcpy(&f, p, 4);
    return f;
  }
  uint16_t h16 = 0;
  std::memcpy(&h16, p, 2);
  return fp16_to_fp32(h16);
}

struct ctx_fixture {
  explicit ctx_fixture(kv_cache& kv_) : kv(&kv_) {}
  kv_cache* kv;
  batch_allocr balloc;
  memory_context_ptr ctx;

  attn_context_i* start(const batch_view& v, bool apply = true) {
    balloc.init(v, kv, kv->n_seq_max(), false);
    ctx = kv->init_batch(balloc, kv->params().n_ubatch, false);
    EXPECT_EQ(ctx->get_status(), memory_status::success);
    if (apply) {
      EXPECT_TRUE(ctx->apply());
    }
    return ctx->attn();
  }
};

memory_params params_of(uint32_t kv_size, dtype tk, dtype tv, bool v_trans = false,
                        uint32_t n_seq_max = 1, bool unified = false) {
  memory_params p = small_params(kv_size, n_seq_max, unified);
  p.type_k = tk;
  p.type_v = tv;
  p.v_trans = v_trans;
  return p;
}

// --- cpy + get, row layout --------------------------------------------------------

TEST(KvData, CpyThenGetRoundTripsF32Rows) {
  kv_cache kv(small_spec(), small_params(16));  // 2 layers, 2 KV heads x 4
  ctx_fixture f(kv);
  batch_builder b;
  b.add_run(0, 0, 3, true);
  attn_context_i* a = f.start(b.view());
  for (int32_t il = 0; il < 2; ++il) {
    auto k = rows({{0, 0}, {0, 1}, {0, 2}}, 8, il);
    auto v = rows({{0, 0}, {0, 1}, {0, 2}}, 8, il, true);
    ASSERT_TRUE(a->cpy_k(il, view2d(k, 8)));
    ASSERT_TRUE(a->cpy_v(il, view2d(v, 8)));
  }
  ASSERT_EQ(a->get_n_kv(1), 3u);
  const tensor_view k = a->get_k(1, 0);
  const tensor_view v = a->get_v(1, 0);
  ASSERT_NE(k.data, nullptr);
  EXPECT_EQ(k.type, dtype::f32);
  EXPECT_EQ(k.ne, (std::array<int64_t, 4>{4, 2, 3, 1}));
  // ggml strides: element, head (4 elements), cell (n_embd = 8), stream (16 cells)
  EXPECT_EQ(k.nb, (std::array<size_t, 4>{4, 16, 32, 512}));
  EXPECT_EQ(v.nb, k.nb);
  EXPECT_EQ(k.data, kv.k_tensor(1).data);  // stream 0 starts the tensor
  for (int64_t c = 0; c < 3; ++c) {
    for (int64_t h = 0; h < 2; ++h) {
      for (int64_t j = 0; j < 4; ++j) {
        const auto d = static_cast<uint32_t>(h * 4 + j);
        EXPECT_EQ(at(k, j, h, c), val(0, static_cast<pos_t>(c), 1, d));
        EXPECT_EQ(at(v, j, h, c), val(0, static_cast<pos_t>(c), 1, d, true));
      }
    }
  }
}

TEST(KvData, ThreeDimensionalAndStridedInputs) {
  kv_cache kv(small_spec(1), small_params(16));
  ctx_fixture f(kv);
  batch_builder b;
  b.add_run(0, 0, 2, true);
  attn_context_i* a = f.start(b.view());
  // {head_dim, n_head_kv, n_tokens} with packed heads (llama.cpp's k_cur)
  auto k = rows({{0, 0}, {0, 1}}, 8, 0);
  ASSERT_TRUE(a->cpy_k(0, tensor_view::contiguous(k.data(), dtype::f32, {4, 2, 2, 1})));
  // token stride larger than a row (e.g. a view into a wider QKV tensor)
  std::vector<float> wide(size_t{2} * 12, -1.0f);
  for (uint32_t t = 0; t < 2; ++t) {
    for (uint32_t d = 0; d < 8; ++d) {
      wide[t * 12 + d] = val(0, static_cast<pos_t>(t), 0, d, true);
    }
  }
  tensor_view vs = tensor_view::contiguous(wide.data(), dtype::f32, {8, 2, 1, 1});
  vs.nb[1] = 12 * sizeof(float);
  vs.nb[2] = vs.nb[3] = 24 * sizeof(float);
  ASSERT_TRUE(a->cpy_v(0, vs));
  const tensor_view gk = a->get_k(0, 0);
  const tensor_view gv = a->get_v(0, 0);
  for (int64_t c = 0; c < 2; ++c) {
    for (uint32_t d = 0; d < 8; ++d) {
      EXPECT_EQ(at(gk, d % 4, d / 4, c), val(0, static_cast<pos_t>(c), 0, d));
      EXPECT_EQ(at(gv, d % 4, d / 4, c), val(0, static_cast<pos_t>(c), 0, d, true));
    }
  }
}

TEST(KvData, RefusalsWriteNothing) {
  kv_cache kv(small_spec(), small_params(16));
  ctx_fixture f(kv);
  batch_builder b;
  b.add_run(0, 0, 2, true);
  attn_context_i* a = f.start(b.view(), /*apply*/ false);
  ASSERT_NE(a, nullptr);
  auto r = rows({{0, 0}, {0, 1}}, 8, 0);
  const tensor_view good = view2d(r, 8);
  const uint64_t d0 = kv.state_digest();
  // before apply(): the slot cells are not occupied yet
  EXPECT_FALSE(a->cpy_k(0, good));
  EXPECT_FALSE(a->cpy_v(0, good));
  EXPECT_EQ(a->get_k(0, 0).data, nullptr);
  EXPECT_EQ(a->get_v(0, 0).data, nullptr);
  EXPECT_EQ(kv.state_digest(), d0);
  ASSERT_TRUE(f.ctx->apply());
  const uint64_t d1 = kv.state_digest();
  EXPECT_FALSE(a->cpy_k(7, good));  // unknown layer
  auto wrong_embd = rows({{0, 0}, {0, 1}}, 4, 0);
  EXPECT_FALSE(a->cpy_k(0, view2d(wrong_embd, 4)));
  auto three = rows({{0, 0}, {0, 1}, {0, 2}}, 8, 0);
  EXPECT_FALSE(a->cpy_k(0, view2d(three, 8)));  // 3 rows for 2 tokens
  tensor_view q8 = good;
  q8.type = dtype::q8_0;  // sources are f32 or f16
  EXPECT_FALSE(a->cpy_k(0, q8));
  tensor_view null_data = good;
  null_data.data = nullptr;
  EXPECT_FALSE(a->cpy_v(0, null_data));
  tensor_view overlap = good;
  overlap.nb[1] = 4;  // rows would overlap
  EXPECT_FALSE(a->cpy_v(0, overlap));
  tensor_view unpacked = tensor_view::contiguous(r.data(), dtype::f32, {4, 2, 2, 1});
  unpacked.nb[1] = 20;  // heads not packed
  EXPECT_FALSE(a->cpy_k(0, unpacked));
  EXPECT_EQ(kv.state_digest(), d1);
  EXPECT_EQ(a->get_k(0, 2).data, nullptr);  // no such stream
  EXPECT_EQ(a->get_v(5, 0).data, nullptr);  // no such layer
  EXPECT_TRUE(a->cpy_k(0, good));
  EXPECT_NE(kv.state_digest(), d1);
}

// --- conversion -------------------------------------------------------------------

TEST(KvData, ConversionIsBitIdenticalToFromF32) {
  // f16: RNE like ggml's fp32_to_fp16; q8_0: quantize_row_q8_0_ref (S-02)
  for (const dtype t : {dtype::f16, dtype::q8_0}) {
    SCOPED_TRACE(traits(t).name);
    kv_cache kv(model_memory_spec::transformer(1, 2, 32), params_of(8, t, t));
    ctx_fixture f(kv);
    batch_builder b;
    b.add_run(0, 0, 2, true);
    attn_context_i* a = f.start(b.view());
    std::vector<float> x(size_t{2} * 64);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(i % 37) * 0.371f - 6.5f + 1e-4f * static_cast<float>(i);
    }
    ASSERT_TRUE(a->cpy_k(0, view2d(x, 64)));
    ASSERT_TRUE(a->cpy_v(0, view2d(x, 64)));
    const size_t rb = row_bytes(t, 64);
    std::vector<std::byte> want(2 * rb);
    from_f32(t, x.data(), want.data(), 64);
    from_f32(t, x.data() + 64, want.data() + rb, 64);
    EXPECT_EQ(std::memcmp(kv.k_tensor(0).data, want.data(), want.size()), 0);
    EXPECT_EQ(std::memcmp(kv.v_tensor(0).data, want.data(), want.size()), 0);
    // the view of a q8_0 cache: nb[0] is the block size, a head is one block
    const tensor_view k = a->get_k(0, 0);
    EXPECT_EQ(k.nb[0], traits(t).block_bytes);
    EXPECT_EQ(k.nb[1], row_bytes(t, 32));
    EXPECT_EQ(k.nb[2], rb);
  }
}

TEST(KvData, F16InputIsStoredExactly) {
  for (const dtype t : {dtype::f32, dtype::f16}) {
    kv_cache kv(small_spec(1), params_of(8, t, t));
    ctx_fixture f(kv);
    batch_builder b;
    b.add_run(0, 0, 1, true);
    attn_context_i* a = f.start(b.view());
    std::vector<uint16_t> h(8);
    for (uint32_t d = 0; d < 8; ++d) {
      h[d] = fp32_to_fp16(val(0, 0, 0, d) / 3.0f);
    }
    ASSERT_TRUE(a->cpy_k(0, tensor_view::contiguous(h.data(), dtype::f16, {8, 1, 1, 1})));
    const tensor_view k = a->get_k(0, 0);
    for (uint32_t d = 0; d < 8; ++d) {
      EXPECT_EQ(at(k, d % 4, d / 4, 0), fp16_to_fp32(h[d]));
    }
  }
}

// --- transposed V -----------------------------------------------------------------

TEST(KvData, TransposedVLayoutAndView) {
  for (const dtype t : {dtype::f32, dtype::f16}) {
    SCOPED_TRACE(traits(t).name);
    kv_cache kv(small_spec(1), params_of(16, t, t, /*v_trans*/ true, 2, false));
    ctx_fixture f(kv);
    batch_builder b;
    b.add_run(1, 0, 3, true);  // stream 1
    attn_context_i* a = f.start(b.view());
    auto v = rows({{1, 0}, {1, 1}, {1, 2}}, 8, 0, true);
    ASSERT_TRUE(a->cpy_v(0, view2d(v, 8)));
    const size_t es = traits(t).block_bytes;
    // memory: [kv_size, n_embd_v_gqa, n_stream]; element (j, c) of stream s at
    // s * kv_size * n_embd + j * kv_size + c (llama.cpp v_trans, verified 3.7)
    const auto* base = static_cast<const std::byte*>(kv.v_tensor(0).data);
    for (uint32_t c = 0; c < 3; ++c) {
      for (uint32_t j = 0; j < 8; ++j) {
        const std::byte* p = base + (16 * 8 + j * 16 + c) * es;
        float got = 0;
        if (t == dtype::f32) {
          std::memcpy(&got, p, 4);
        } else {
          uint16_t h16 = 0;
          std::memcpy(&h16, p, 2);
          got = fp16_to_fp32(h16);
        }
        EXPECT_EQ(got, stored(t, val(1, static_cast<pos_t>(c), 0, j, true)));
      }
    }
    const tensor_view gv = a->get_v(0, 1);
    EXPECT_EQ(gv.ne, (std::array<int64_t, 4>{4, 2, 3, 1}));
    EXPECT_EQ(gv.nb, (std::array<size_t, 4>{es * 16, es * 16 * 4, es, es * 16 * 8}));
    EXPECT_EQ(gv.data, base + es * 16 * 8);
    for (int64_t c = 0; c < 3; ++c) {
      for (uint32_t d = 0; d < 8; ++d) {
        EXPECT_EQ(at(gv, d % 4, d / 4, c), stored(t, val(1, static_cast<pos_t>(c), 0, d, true)));
      }
    }
    // K keeps the row layout
    EXPECT_EQ(a->get_k(0, 1).nb[0], es);
  }
}

TEST(KvData, TransposedVOfHeterogeneousLayersUsesTheWidestLayerLikeLlama) {
  // layer 0: 2 KV heads x 4 (n_embd_v_gqa 8), layer 1: 8 KV heads x 4 (32).
  // llama.cpp allocates every transposed V with n_embd_v_gqa_max() rows
  // (llama-kv-cache.cpp:208-210) and pads v_cur (S-35); rows layout keeps the
  // per-layer width.
  model_memory_spec spec = model_memory_spec::transformer(2, 2, 4);
  spec.layers[1].n_head_kv = 8;
  ASSERT_EQ(spec.n_embd_v_gqa_max(), 32u);
  for (const bool trans : {false, true}) {
    SCOPED_TRACE(trans ? "v_trans" : "rows");
    const memory_params p = params_of(16, dtype::f16, dtype::f16, trans, 2, false);
    kv_cache kv(spec, p);
    const tensor_view v0 = kv.v_tensor(0);
    const int64_t ev0 = trans ? 32 : 8;
    EXPECT_EQ(v0.ne, (trans ? std::array<int64_t, 4>{16, ev0, 2, 1}
                            : std::array<int64_t, 4>{ev0, 16, 2, 1}));
    // llama.cpp sizes: K 2 * 16 * (8 + 32) halves, V the same without v_trans,
    // 2 * 16 * (32 + 32) halves with it
    const memory_breakdown b = kv.get_breakdown();
    EXPECT_EQ(b.k_bytes, 2u * 16 * (8 + 32) * 2);
    EXPECT_EQ(b.v_bytes, 2u * 16 * (trans ? 32 + 32 : 8 + 32) * 2);
    EXPECT_EQ(spec.estimate_bytes(p), b.k_bytes + b.v_bytes);

    ctx_fixture f(kv);
    batch_builder bb;
    bb.add_run(1, 0, 3, true);  // stream 1
    attn_context_i* a = f.start(bb.view());
    auto v = rows({{1, 0}, {1, 1}, {1, 2}}, 8, 0, true);
    ASSERT_TRUE(a->cpy_v(0, view2d(v, 8)));
    auto v1 = rows({{1, 0}, {1, 1}, {1, 2}}, 32, 1, true);
    ASSERT_TRUE(a->cpy_v(1, view2d(v1, 32)));
    const tensor_view gv = a->get_v(0, 1);
    EXPECT_EQ(gv.ne, (std::array<int64_t, 4>{4, 2, 3, 1}));
    const auto* base = static_cast<const std::byte*>(v0.data);
    if (trans) {
      // element (j, c) of stream s at s * kv_size * n_embd_v_gqa_max + j * kv_size + c
      constexpr size_t es = 2;  // f16
      EXPECT_EQ(gv.nb, (std::array<size_t, 4>{es * 16, es * 16 * 4, es, es * 16 * 32}));
      EXPECT_EQ(gv.data, base + es * 16 * 32);
      for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t j = 0; j < 32; ++j) {
          uint16_t h16 = 0;
          std::memcpy(&h16, base + (size_t{16} * 32 + size_t{j} * 16 + c) * es, es);
          // rows 8..31 of layer 0 are padding and stay zero
          const float want =
              j < 8 ? stored(dtype::f16, val(1, static_cast<pos_t>(c), 0, j, true)) : 0.0f;
          EXPECT_EQ(fp16_to_fp32(h16), want) << "c " << c << " j " << j;
        }
      }
    }
    for (int64_t c = 0; c < 3; ++c) {
      for (uint32_t d = 0; d < 8; ++d) {
        EXPECT_EQ(at(gv, d % 4, d / 4, c),
                  stored(dtype::f16, val(1, static_cast<pos_t>(c), 0, d, true)));
      }
    }
    const tensor_view gv1 = a->get_v(1, 1);
    EXPECT_EQ(gv1.ne, (std::array<int64_t, 4>{4, 8, 3, 1}));
    for (int64_t c = 0; c < 3; ++c) {
      for (uint32_t d = 0; d < 32; ++d) {
        EXPECT_EQ(at(gv1, d % 4, d / 4, c),
                  stored(dtype::f16, val(1, static_cast<pos_t>(c), 1, d, true)));
      }
    }
  }
}

// --- lifetime (L1, L2), init_full -------------------------------------------------

TEST(KvData, ViewsAndWritesEndWithTheNextMutation) {
  kv_cache kv(small_spec(1), small_params(16));
  ctx_fixture f(kv);
  batch_builder b;
  b.add_run(0, 0, 2, true);
  attn_context_i* a = f.start(b.view());
  auto r = rows({{0, 0}, {0, 1}}, 8, 0);
  ASSERT_NE(a->get_k(0, 0).data, nullptr);
  ASSERT_TRUE(kv.seq_rm(0, 1, -1));  // L1: a mutating call
  EXPECT_EQ(a->get_k(0, 0).data, nullptr);
  EXPECT_EQ(a->get_v(0, 0).data, nullptr);
  EXPECT_FALSE(a->cpy_k(0, view2d(r, 8)));

  ctx_fixture g(kv);
  batch_builder b2;
  b2.add_run(0, 1, 2, true);
  attn_context_i* a2 = g.start(b2.view());
  ASSERT_NE(a2->get_k(0, 0).data, nullptr);
  batch_builder other;
  other.add_run(0, 5, 1, true);
  g.balloc.init(other.view(), nullptr, 1, false);  // L2: the ubatches are gone
  EXPECT_EQ(a2->get_k(0, 0).data, nullptr);
  EXPECT_FALSE(a2->cpy_v(0, view2d(r, 8)));
}

TEST(KvData, InitFullViewsEveryCellAndRefusesWrites) {
  kv_cache kv(small_spec(), small_params(16, 2, false));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 3).status, memory_status::success);
  memory_context_ptr full = kv.init_full();
  attn_context_i* a = full->attn();
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->get_n_kv(0), 16u);
  for (uint32_t s = 0; s < 2; ++s) {
    const tensor_view k = a->get_k(1, s);
    ASSERT_NE(k.data, nullptr);
    EXPECT_EQ(k.ne[2], 16);
    EXPECT_EQ(k.data, static_cast<std::byte*>(kv.k_tensor(1).data) + size_t{s} * 16 * 32);
  }
  std::vector<float> r(size_t{8} * 8, 1.0f);
  EXPECT_FALSE(a->cpy_k(0, view2d(r, 8)));  // a reservation, nothing is placed
  ASSERT_TRUE(kv.seq_rm(1, -1, -1));
  EXPECT_EQ(a->get_k(0, 0).data, nullptr);  // stale
}

// --- streams ----------------------------------------------------------------------

TEST(KvData, MultiStreamUbatchWritesEveryGroupIntoItsStream) {
  kv_cache kv(small_spec(1), small_params(16, 2, false));
  ctx_fixture f(kv);
  batch_builder b;
  b.add_run(0, 0, 2, false).add_run(1, 0, 2, true);
  attn_context_i* a = f.start(b.view());
  ASSERT_EQ(f.ctx->get_ubatch().n_tokens, 4u);  // one equal-split ubatch, two groups
  ASSERT_EQ(a->stream_tokens(1).size(), 2u);
  // ubatch order: the group of seq 0, then the group of seq 1
  std::vector<std::pair<seq_id_t, pos_t>> order;
  const ubatch& ub = f.ctx->get_ubatch();
  for (uint32_t i = 0; i < ub.n_tokens; ++i) {
    order.emplace_back(ub.seq_id[i][0], ub.pos[i]);
  }
  auto k = rows(order, 8, 0);
  ASSERT_TRUE(a->cpy_k(0, view2d(k, 8)));
  for (uint32_t s = 0; s < 2; ++s) {
    const tensor_view gk = a->get_k(0, s);
    for (uint32_t q = 0; q < 2; ++q) {
      const uint32_t c = a->slot_indices(s)[q];
      for (uint32_t d = 0; d < 8; ++d) {
        EXPECT_EQ(at(gk, d % 4, d / 4, c),
                  val(static_cast<seq_id_t>(s), static_cast<pos_t>(q), 0, d));
      }
    }
  }
}

TEST(KvData, CrossStreamSeqCpCopiesEveryLayerImmediately) {
  for (const bool v_trans : {false, true}) {
    SCOPED_TRACE(v_trans ? "v_trans" : "rows");
    kv_cache kv(small_spec(), params_of(8, dtype::f16, dtype::f16, v_trans, 2, false));
    {
      ctx_fixture f(kv);
      batch_builder b;
      b.add_run(0, 0, 4, true);
      attn_context_i* a = f.start(b.view());
      for (int32_t il = 0; il < 2; ++il) {
        auto k = rows({{0, 0}, {0, 1}, {0, 2}, {0, 3}}, 8, il);
        auto v = rows({{0, 0}, {0, 1}, {0, 2}, {0, 3}}, 8, il, true);
        ASSERT_TRUE(a->cpy_k(il, view2d(k, 8)));
        ASSERT_TRUE(a->cpy_v(il, view2d(v, 8)));
      }
    }
    ASSERT_TRUE(kv.seq_rm(0, 2, -1));  // cells 2, 3 free, their bytes stay
    {
      ctx_fixture f(kv);
      batch_builder b;
      b.add_run(1, 0, 5, true);  // something in stream 1 that the copy replaces
      attn_context_i* a = f.start(b.view());
      auto k = rows({{1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}}, 8, 0);
      ASSERT_TRUE(a->cpy_k(0, view2d(k, 8)));
    }
    const size_t stream_k = kv.k_tensor(0).nb[2];
    const size_t stream_v = kv.v_tensor(0).nb[2];
    std::vector<std::byte> src_k(stream_k);
    std::memcpy(src_k.data(), kv.k_tensor(1).data, stream_k);
    kv.seq_cp(0, 1, -1, -1);
    for (int32_t il = 0; il < 2; ++il) {
      for (const bool is_v : {false, true}) {
        const tensor_view t = is_v ? kv.v_tensor(il) : kv.k_tensor(il);
        const auto* p = static_cast<const std::byte*>(t.data);
        const size_t n = t.nb[2];
        ASSERT_EQ(n, is_v ? stream_v : stream_k);
        // the whole stream, freed cells included, at once
        EXPECT_EQ(std::memcmp(p, p + n, n), 0) << "layer " << il << (is_v ? " V" : " K");
      }
    }
    // the source is untouched
    EXPECT_EQ(std::memcmp(kv.k_tensor(1).data, src_k.data(), stream_k), 0);
    EXPECT_EQ(kv.seq_pos_max(1), 1);
    kv.check_invariants();
  }
}

// --- clear, seq_rm, K-shift -------------------------------------------------------

TEST(KvData, ClearWithDataZeroesClearWithoutKeeps) {
  kv_cache kv(small_spec(1), small_params(8));
  auto write = [&] {
    ctx_fixture f(kv);
    batch_builder b;
    b.add_run(0, 0, 2, true);
    attn_context_i* a = f.start(b.view());
    auto k = rows({{0, 0}, {0, 1}}, 8, 0);
    ASSERT_TRUE(a->cpy_k(0, view2d(k, 8)));
  };
  write();
  const auto* k = static_cast<const float*>(kv.k_tensor(0).data);
  kv.clear(false);
  EXPECT_EQ(k[3], val(0, 0, 0, 3));  // metadata only
  write();
  kv.clear(true);
  const auto* bytes = static_cast<const unsigned char*>(kv.k_tensor(0).data);
  for (size_t i = 0; i < kv.k_tensor(0).nb[3]; ++i) {
    ASSERT_EQ(bytes[i], 0);
  }
}

TEST(KvData, ShiftFnGetsTheStreamData) {
  model_memory_spec spec = small_spec(1);
  spec.rope = rope_spec{4, 0, 10000.0f, 1.0f};
  kv_cache kv(spec, small_params(8, 2, false));
  {
    ctx_fixture f(kv);
    batch_builder b;
    b.add_run(1, 0, 2, true);
    attn_context_i* a = f.start(b.view());
    auto k = rows({{1, 0}, {1, 1}}, 8, 0);
    ASSERT_TRUE(a->cpy_k(0, view2d(k, 8)));
  }
  kv.seq_add(1, 0, -1, 3);
  std::vector<const void*> seen;
  const shift_fn fn = [&](int32_t, uint32_t s, tensor_view k_rows, std::span<const pos_t> delta,
                          const rope_spec&) {
    EXPECT_EQ(s, 1u);
    EXPECT_EQ(k_rows.ne, (std::array<int64_t, 4>{8, 8, 1, 1}));
    EXPECT_EQ(delta[1], 3);
    const auto* row1 = reinterpret_cast<const float*>(k_rows.flat_row(1));
    EXPECT_EQ(row1[2], val(1, 1, 0, 2));
    seen.push_back(k_rows.data);
  };
  memory_context_ptr u = kv.init_update(&fn, false);
  ASSERT_TRUE(u->apply());
  ASSERT_EQ(seen.size(), 1u);
  EXPECT_EQ(seen[0], static_cast<const std::byte*>(kv.k_tensor(0).data) + kv.k_tensor(0).nb[2]);
}

// S-47: a shift_fn that throws is undone for its layer; the layers already
// rotated are remembered, the next update completes the shift without
// rotating any layer twice, and until then the operations that would mix
// rotated and unrotated layers are refused.
TEST(KvData, FailedShiftIsResumedWithoutRotatingALayerTwice) {
  model_memory_spec spec = small_spec(3);
  spec.rope = rope_spec{4, 0, 10000.0f, 1.0f};
  kv_cache kv(spec, small_params(8, 2, false));
  {
    ctx_fixture f(kv);
    batch_builder b;
    b.add_run(0, 0, 3, true);
    attn_context_i* a = f.start(b.view());
    for (int32_t il = 0; il < 3; ++il) {
      auto k = rows({{0, 0}, {0, 1}, {0, 2}}, 8, il);
      ASSERT_TRUE(a->cpy_k(il, view2d(k, 8)));
    }
  }
  kv.seq_add(0, 1, -1, 5);  // cells 1, 2: positions 6, 7, shift 5
  // adds delta to every element of a shifted row; throws in layer 1 after
  // writing (the write must be undone) as long as `fail` is set
  bool fail = true;
  std::array<int, 3> calls{};
  const shift_fn fn = [&](int32_t il, uint32_t, tensor_view k, std::span<const pos_t> delta,
                          const rope_spec&) {
    ++calls[static_cast<size_t>(il)];
    for (size_t c = 0; c < delta.size(); ++c) {
      auto* row = reinterpret_cast<float*>(k.flat_row(static_cast<int64_t>(c)));
      for (int j = 0; j < 8; ++j) {
        row[j] += static_cast<float>(delta[c]);
      }
    }
    if (il == 1 && fail) {
      throw std::runtime_error("shift failed");
    }
  };
  const uint64_t gen = kv.generation();
  EXPECT_FALSE(kv.init_update(&fn, false)->apply());
  EXPECT_NE(kv.generation(), gen);
  EXPECT_TRUE(kv.has_pending_shift());
  EXPECT_TRUE(kv.shift_partial());
  const auto* k0 = static_cast<const float*>(kv.k_tensor(0).data);
  const auto* k1 = static_cast<const float*>(kv.k_tensor(1).data);
  EXPECT_EQ(k0[8 + 2], val(0, 1, 0, 2) + 5.0f);  // layer 0 rotated
  EXPECT_EQ(k1[8 + 2], val(0, 1, 1, 2));         // layer 1 restored
  // refused while the shift is partial; seq_rm and seq_keep are fine
  EXPECT_EQ(code_of([&] { kv.seq_add(0, 0, -1, 1); }), errc::pending_update);
  EXPECT_EQ(code_of([&] { kv.seq_div(0, 0, -1, 2); }), errc::pending_update);
  EXPECT_EQ(code_of([&] { kv.seq_cp(0, 1, -1, -1); }), errc::pending_update);  // other stream
  detail::seq_op add_op;
  add_op.kind = detail::seq_op::add;
  add_op.arg = 1;
  EXPECT_EQ(kv.check_seq_op(add_op), errc::pending_update);
  {
    batch_allocr balloc;
    EXPECT_EQ(decode_run(kv, balloc, 0, 8, 1).status, memory_status::failed_prepare);  // V5
  }
  std::vector<std::byte> blob(64, std::byte{0});
  buffer_reader r(blob);
  EXPECT_EQ(code_of([&] { kv.state_read(r, 1); }), errc::pending_update);
  kv.seq_keep(0);
  kv.check_invariants();
  // the retry rotates layers 1 and 2 only
  fail = false;
  EXPECT_TRUE(kv.init_update(&fn, false)->apply());
  EXPECT_FALSE(kv.has_pending_shift());
  EXPECT_FALSE(kv.shift_partial());
  EXPECT_EQ(calls, (std::array<int, 3>{1, 2, 1}));
  const auto* k2 = static_cast<const float*>(kv.k_tensor(2).data);
  for (int32_t il = 0; il < 3; ++il) {
    const auto* k = static_cast<const float*>(kv.k_tensor(il).data);
    EXPECT_EQ(k[2], val(0, 0, il, 2)) << il;              // cell 0: not shifted
    EXPECT_EQ(k[16 + 2], val(0, 2, il, 2) + 5.0f) << il;  // cell 2: once
  }
  EXPECT_EQ(k2[8 + 2], val(0, 1, 2, 2) + 5.0f);
  kv.seq_add(0, 0, -1, 1);  // allowed again
  EXPECT_TRUE(kv.init_update(&fn, false)->apply());
  // clear() also ends a partial shift
  kv.seq_add(0, 0, -1, 2);
  fail = true;
  EXPECT_FALSE(kv.init_update(&fn, false)->apply());
  EXPECT_TRUE(kv.shift_partial());
  kv.clear(true);
  EXPECT_FALSE(kv.shift_partial());
  EXPECT_FALSE(kv.has_pending_shift());
}

}  // namespace
}  // namespace babe::kv::test
