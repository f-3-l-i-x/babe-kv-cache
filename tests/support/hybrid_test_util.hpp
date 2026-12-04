// Helpers of the memory_hybrid tests: a small hybrid model and a toy engine
// that writes K/V rows into the attention layers and folds every ubatch into
// the state rows of the recurrent layers.
#pragma once

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {

/// attn_full (2 x 4), recurrent (r 3, s 5), a layer without memory, attn_full
/// (2 x 4), recurrent (r 2, s 4): attention layers 0 and 3, recurrent
/// layers 1 and 4. With `window`, both attention layers are attn_swa with a
/// standard window of `window` positions.
inline model_memory_spec hyb_spec(uint32_t window = 0) {
  model_memory_spec s;
  s.arch = "hybrid-test";
  layer_spec attn;
  attn.kind = window != 0 ? layer_kind::attn_swa : layer_kind::attn_full;
  attn.n_head_kv = 2;
  attn.head_dim_k = 4;
  attn.head_dim_v = 4;
  layer_spec r1;
  r1.kind = layer_kind::recurrent;
  r1.n_embd_r = 3;
  r1.n_embd_s = 5;
  layer_spec none;
  none.kind = layer_kind::none;
  layer_spec r2 = r1;
  r2.n_embd_r = 2;
  r2.n_embd_s = 4;
  s.layers = {attn, r1, none, attn, r2};
  s.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  if (window != 0) {
    s.swa = swa_type::standard;
    s.n_swa = window;
  }
  return s;
}

inline memory_params hyb_params(uint32_t kv_size = 64, uint32_t n_seq_max = 1,
                                bool unified = false) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = 16;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

/// Toy engine: after apply(), every attention layer gets K = V = pos + 0.01 *
/// element + layer for every token, and every recurrent row of the ubatch's
/// cells is folded: row = row * 0.5 + f(first sequence, last position).
class hyb_engine {
 public:
  explicit hyb_engine(memory_hybrid& mem) : hyb_engine(mem, mem.spec(), mem.params()) {}
  /// Any memory of the model (e.g. a hybrid memory through the C ABI).
  hyb_engine(memory_i& mem, model_memory_spec spec, memory_params params)
      : mem_(mem), spec_(std::move(spec)), params_(std::move(params)) {}

  /// init_batch + apply + writes of every ubatch; the status of init_batch.
  memory_status decode(batch_builder& b, bool embd_all = false) {
    batch_allocr balloc;
    balloc.init(b.view(), &mem_, params_.n_seq_max, false);
    memory_context_ptr ctx = mem_.init_batch(balloc, params_.n_ubatch, embd_all);
    if (ctx->get_status() != memory_status::success) {
      return ctx->get_status();
    }
    do {
      EXPECT_TRUE(ctx->apply());
      write(*ctx);
      mem_.check_invariants();
    } while (ctx->next());
    return memory_status::success;
  }

  /// n tokens of sequence s at p0, p0 + 1, ...
  memory_status run(seq_id_t s, pos_t p0, uint32_t n) {
    batch_builder b;
    b.add_run(s, p0, n, true);
    return decode(b);
  }

  /// The writes of the engine for the current (applied) ubatch of ctx.
  void write(memory_context_i& ctx) {
    const ubatch& ub = ctx.get_ubatch();
    const model_memory_spec& spec = spec_;
    attn_context_i* a = ctx.attn();
    ASSERT_NE(a, nullptr);
    for (int32_t il = 0; il < static_cast<int32_t>(spec.layers.size()); ++il) {
      if (!a->has_layer(il)) {
        continue;
      }
      const uint32_t n_embd = spec.n_embd_k_gqa(il);
      std::vector<float> rows(static_cast<size_t>(n_embd) * ub.n_tokens);
      for (uint32_t t = 0; t < ub.n_tokens; ++t) {
        for (uint32_t e = 0; e < n_embd; ++e) {
          rows[t * n_embd + e] = static_cast<float>(ub.pos[t]) + 0.01F * static_cast<float>(e) +
                                 static_cast<float>(il);
        }
      }
      const tensor_view cur =
          tensor_view::contiguous(rows.data(), dtype::f32, {n_embd, ub.n_tokens, 1, 1});
      EXPECT_TRUE(a->cpy_k(il, cur));
      EXPECT_TRUE(a->cpy_v(il, cur));
    }
    recr_context_i* r = ctx.recr();
    ASSERT_NE(r, nullptr);
    for (uint32_t k = 0; k < r->n_seqs(); ++k) {
      const seq_id_t q = ub.seq_id_unq[k];
      const int32_t c = r->cell(k);
      ASSERT_GE(c, 0);
      pos_t last = -1;
      for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        if (ub.seq_id[i][0] == q) {
          last = ub.pos[i];
        }
      }
      for (int32_t il = 0; il < static_cast<int32_t>(spec.layers.size()); ++il) {
        if (!r->has_layer(il)) {
          continue;
        }
        for (const bool is_s : {false, true}) {
          const tensor_view t = is_s ? r->get_s(il) : r->get_r(il);
          ASSERT_NE(t.data, nullptr);
          auto* row = reinterpret_cast<float*>(t.row(c));
          for (int64_t d = 0; d < t.ne[0]; ++d) {
            row[d] = row[d] * 0.5F +
                     static_cast<float>((q * 31 + last * 7 + il * 3) % 89) * 0.125F +
                     static_cast<float>(d) * (is_s ? 0.5F : 0.25F);
          }
        }
      }
    }
  }

 private:
  memory_i& mem_;
  model_memory_spec spec_;
  memory_params params_;
};

/// The state_write payload of a memory (or child).
inline std::vector<std::byte> hyb_bytes(const memory_i& mem, seq_id_t seq = -1,
                                        uint32_t flags = state_all) {
  buffer_writer w;
  mem.state_write(w, seq, flags);
  return w.data();
}

/// Everything observable of both children (whole states and digests).
struct hyb_snapshot {
  std::vector<std::byte> attn;
  std::vector<std::byte> recr;
  uint64_t digest = 0;

  explicit hyb_snapshot(const memory_hybrid& m)
      : attn(hyb_bytes(*m.get_mem_attn())),
        recr(hyb_bytes(*m.get_mem_recr())),
        digest(m.state_digest()) {}
  friend bool operator==(const hyb_snapshot&, const hyb_snapshot&) = default;
};

}  // namespace babe::kv::test
