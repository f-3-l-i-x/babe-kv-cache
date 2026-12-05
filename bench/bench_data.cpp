// Suite "cpy": cpy_k / cpy_v throughput (plan 15, M11: cpy_k throughput)
// for f32, f16 and q8_0 caches, f32 input of a Llama-3-8B-like layer (8 KV
// heads of dim 128), a 512-token ubatch and a single token; GB/s of f32
// input. Transposed V (v_trans, f16) is the strided scatter of
// llama.cpp's non-flash-attention layout.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "common.hpp"
#include "harness.hpp"

namespace babe::kv::bench {

void suite_data(runner& r) {
  constexpr uint32_t kv_size = 4096;
  constexpr int64_t n_embd = int64_t{8} * 128;  // 8 KV heads of dim 128
  struct variant {
    const char* name;
    dtype type;
    bool v;        // cpy_v instead of cpy_k
    bool v_trans;  // transposed V
  };
  const variant variants[] = {
      {"k_f32", dtype::f32, false, false},     {"k_f16", dtype::f16, false, false},
      {"k_q8_0", dtype::q8_0, false, false},   {"v_f16", dtype::f16, true, false},
      {"v_trans_f16", dtype::f16, true, true}, {"v_trans_f32", dtype::f32, true, true},
  };
  std::vector<float> input;  // filled on first use
  for (const variant& v : variants) {
    for (const uint32_t n : {512U, 1U}) {
      const std::string name = std::string("cpy/") + v.name + "_ub" + std::to_string(n);
      if (!r.selected(name)) {
        continue;
      }
      if (input.empty()) {
        input.resize(static_cast<size_t>(n_embd) * 512);
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0F, 1.0F);
        for (float& x : input) {
          x = dist(rng);
        }
      }
      memory_params p = make_params(kv_size, v.type);
      p.v_trans = v.v_trans;
      kv_cache kv(data_spec(1), p);
      batch_allocr balloc;
      prefill(kv, balloc, 0, 1024, 1);  // the slot is not at cell 0
      token_batch tb(1024, n);
      memory_context_ptr ctx = init_batch(kv, balloc, tb.view(), 1, 512);
      if (!ctx->apply()) {
        fail("apply failed");
      }
      attn_context_i* attn = ctx->attn();
      const tensor_view cur = tensor_view::contiguous(input.data(), dtype::f32, {n_embd, n, 1, 1});
      r.measure(name,
                [&] {
                  const bool ok = v.v ? attn->cpy_v(0, cur) : attn->cpy_k(0, cur);
                  if (!ok) {
                    fail("cpy failed");
                  }
                },
                {n, "token", static_cast<uint64_t>(n_embd) * n * sizeof(float),
                 std::string("f32 input [1024, ") + std::to_string(n) + "] into " +
                     std::string(traits(v.type).name) + (v.v_trans ? " (v_trans)" : "")});
    }
  }
}

}  // namespace babe::kv::bench
