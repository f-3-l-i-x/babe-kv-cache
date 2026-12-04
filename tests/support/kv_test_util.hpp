// Test helpers for kv_cache: small specs and a decode loop.
#pragma once

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>

#include <cstdint>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {

/// Small transformer (2 layers, 2 KV heads of dim 4).
inline model_memory_spec small_spec(uint32_t n_layer = 2) {
  return model_memory_spec::transformer(n_layer, 2, 4);
}

inline memory_params small_params(uint32_t kv_size, uint32_t n_seq_max = 1, bool unified = false) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = 64;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

/// Result of one decode: status and the slot of every applied ubatch.
struct decode_result {
  memory_status status = memory_status::failed_prepare;
  std::vector<kv_cache::slot_info> slots;
  std::vector<uint32_t> n_kv;
};

/// init_batch + apply of every ubatch (as llama_context::decode does).
/// Checks the invariants after every apply.
inline decode_result decode(kv_cache& kv, batch_allocr& balloc, const batch_view& view,
                            uint32_t n_ubatch = 0, bool embd_all = false) {
  decode_result r;
  balloc.init(view, &kv, kv.n_seq_max(), false);
  auto ctx = kv.init_batch(balloc, n_ubatch == 0 ? kv.params().n_ubatch : n_ubatch, embd_all);
  r.status = ctx->get_status();
  if (r.status != memory_status::success) {
    return r;
  }
  auto* kctx = dynamic_cast<kv_cache_context*>(ctx.get());
  EXPECT_NE(kctx, nullptr);
  do {
    EXPECT_TRUE(ctx->apply());
    r.slots.push_back(kctx->slot());
    r.n_kv.push_back(kctx->get_n_kv(kv.layer_ids().front()));
    kv.check_invariants();
  } while (ctx->next());
  return r;
}

/// Decode n tokens of sequence s at positions p0, p0+1, ...
inline decode_result decode_run(kv_cache& kv, batch_allocr& balloc, seq_id_t s, pos_t p0,
                                uint32_t n, uint32_t n_ubatch = 0) {
  batch_builder b;
  b.add_run(s, p0, n, true);
  return decode(kv, balloc, b.view(), n_ubatch);
}

}  // namespace babe::kv::test
