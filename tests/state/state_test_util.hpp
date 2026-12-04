// Helpers of the state tests: caches with K/V data and an index-free view of
// their content (cells by sequence set and position, with their K/V bytes).
#pragma once

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <tuple>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {

/// 2 attention layers with 2 KV heads of 32 (q8_0 works), RoPE; layer 1
/// can have a single KV head (heterogeneous V widths, S-35).
inline model_memory_spec state_spec(bool hetero = false, uint32_t n_layer = 2) {
  model_memory_spec s = model_memory_spec::transformer(n_layer, 2, 32);
  s.arch = "state-test";
  s.rope = rope_spec{32, 0, 10000.0F, 1.0F};
  if (hetero && n_layer > 1) {
    s.layers[1].n_head_kv = 1;
  }
  return s;
}

inline memory_params state_params(uint32_t kv_size, uint32_t n_seq_max = 1, bool unified = false,
                                  dtype tk = dtype::f32, dtype tv = dtype::f32,
                                  bool v_trans = false) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = 16;
  p.type_k = tk;
  p.type_v = tv;
  p.v_trans = v_trans;
  return p;
}

/// Value of element d of the K (or V) row of a token of `seq` at `pos`.
inline float state_val(seq_id_t seq, pos_t pos, int32_t il, uint32_t d, bool v) {
  return static_cast<float>((seq * 37 + pos * 11 + il * 5) % 97) * 0.0625F +
         static_cast<float>(d % 13) * 0.25F - (v ? 3.0F : 1.5F);
}

/// init_batch + apply of every ubatch; every token's K/V rows are written
/// (values from its first sequence and position).
inline void decode_data(kv_cache& kv, batch_builder& b) {
  batch_allocr balloc;
  balloc.init(b.view(), &kv, kv.n_seq_max(), false);
  memory_context_ptr ctx = kv.init_batch(balloc, kv.params().n_ubatch, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
    const ubatch& ub = ctx->get_ubatch();
    attn_context_i* a = ctx->attn();
    ASSERT_NE(a, nullptr);
    for (const int32_t il : kv.layer_ids()) {
      for (const bool is_v : {false, true}) {
        const uint32_t n_embd =
            is_v ? kv.spec().n_embd_v_gqa(il) : kv.spec().n_embd_k_gqa(il);
        std::vector<float> rows;
        for (uint32_t t = 0; t < ub.n_tokens; ++t) {
          for (uint32_t d = 0; d < n_embd; ++d) {
            rows.push_back(state_val(ub.seq_id[t][0], ub.pos[t], il, d, is_v));
          }
        }
        const tensor_view cur =
            tensor_view::contiguous(rows.data(), dtype::f32, {n_embd, ub.n_tokens, 1, 1});
        ASSERT_TRUE(is_v ? a->cpy_v(il, cur) : a->cpy_k(il, cur));
      }
    }
  } while (ctx->next());
  kv.check_invariants();
}

/// Decodes n tokens of sequence s at p0, p0+1, ... with data.
inline void decode_run_data(kv_cache& kv, seq_id_t s, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(s, p0, n, true);
  decode_data(kv, b);
}

/// One occupied cell: its sequences, position and the K/V bytes of every layer.
using cell_content = std::tuple<std::vector<seq_id_t>, pos_t, std::vector<std::byte>>;

/// K bytes, then V bytes (rows, or the transposed elements) of cell i of stream s.
inline std::vector<std::byte> cell_bytes(const kv_cache& kv, uint32_t s, uint32_t i) {
  std::vector<std::byte> out;
  for (const int32_t il : kv.layer_ids()) {
    const tensor_view k = kv.k_tensor(il);
    const auto* kp = static_cast<const std::byte*>(k.data) + s * k.nb[2] + i * k.nb[1];
    out.insert(out.end(), kp, kp + k.nb[1]);
    const tensor_view v = kv.v_tensor(il);
    const auto* vs = static_cast<const std::byte*>(v.data) + s * v.nb[2];
    if (!kv.params().v_trans) {
      out.insert(out.end(), vs + i * v.nb[1], vs + (i + 1) * v.nb[1]);
    } else {
      for (uint32_t j = 0; j < kv.spec().n_embd_v_gqa(il); ++j) {
        const std::byte* e = vs + j * v.nb[1] + i * v.nb[0];
        out.insert(out.end(), e, e + v.nb[0]);
      }
    }
  }
  return out;
}

/// The occupied cells (all, or those of `seq` relabelled as `as`), sorted:
/// independent of cell indices and streams.
inline std::vector<cell_content> content(const kv_cache& kv, seq_id_t seq = -1,
                                         seq_id_t as = -1) {
  std::vector<cell_content> out;
  for (uint32_t s = 0; s < kv.n_stream(); ++s) {
    const kv_cells& c = kv.cells(s);
    for (uint32_t i = 0; i < c.size(); ++i) {
      if (c.is_empty(i) || (seq >= 0 && !c.seq_has(i, seq))) {
        continue;
      }
      std::vector<seq_id_t> ids;
      if (seq >= 0) {
        ids.push_back(as >= 0 ? as : seq);
      } else {
        c.seq_get_all(i).for_each([&](seq_id_t q) { ids.push_back(q); });
      }
      out.emplace_back(ids, c.pos_get(i), cell_bytes(kv, s, i));
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

inline std::vector<std::byte> write_payload(const memory_i& m, seq_id_t seq = -1,
                                            uint32_t flags = state_all) {
  buffer_writer w;
  m.state_write(w, seq, flags);
  return w.take();
}

}  // namespace babe::kv::test
