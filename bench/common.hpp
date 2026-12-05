// Shared helpers of the babe-kv-bench suites: model specs, params, token
// batches of one sequence and the decode loop of llama_context::decode.
#pragma once

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "harness.hpp"

namespace babe::kv::bench {

// --- suites (one function per source file)
void suite_slot(runner& r);
void suite_mask(runner& r);
void suite_data(runner& r);
void suite_seq(runner& r);
void suite_state(runner& r);
void suite_iswa(runner& r);

/// Metadata-heavy cases: 2 layers with one KV head of dim 32 (the tensors
/// stay small, the cell count is what matters).
inline model_memory_spec small_spec(layer_kind kind = layer_kind::attn_full, uint32_t n_swa = 0) {
  model_memory_spec spec = model_memory_spec::transformer(2, 1, 32);
  spec.arch = "bench";
  spec.rope = rope_spec{32, 0, 10000.0F, 1.0F};
  if (kind == layer_kind::attn_swa) {
    for (auto& l : spec.layers) {
      l.kind = layer_kind::attn_swa;
    }
    spec.swa = swa_type::standard;
    spec.n_swa = n_swa;
  }
  return spec;
}

/// Data-heavy cases: n_layer layers with 8 KV heads of dim 128 (n_embd_gqa
/// 1024, a Llama-3-8B-like layer).
inline model_memory_spec data_spec(uint32_t n_layer) {
  model_memory_spec spec = model_memory_spec::transformer(n_layer, 8, 128);
  spec.arch = "bench";
  spec.rope = rope_spec{128, 0, 10000.0F, 1.0F};
  return spec;
}

inline memory_params make_params(uint32_t kv_size, dtype type = dtype::f16, uint32_t n_seq_max = 1,
                                 bool unified = false, uint32_t n_ubatch = 512) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = n_ubatch;
  p.type_k = type;
  p.type_v = type;
  return p;
}

/// Positions p0, p0 + 1, ... of one sequence (sequence 0 unless set).
class token_batch {
 public:
  token_batch(pos_t p0, uint32_t n, seq_id_t seq = 0) : seq_(seq) { set(p0, n); }
  void set(pos_t p0, uint32_t n) {
    pos_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      pos_[i] = p0 + static_cast<pos_t>(i);
    }
    seq_ptr_.assign(n, &seq_);
  }
  [[nodiscard]] batch_view view() const noexcept {
    batch_view v;
    v.n_tokens = static_cast<uint32_t>(pos_.size());
    v.pos = pos_.data();
    v.seq_id = seq_ptr_.data();
    return v;
  }

 private:
  seq_id_t seq_ = 0;
  std::vector<pos_t> pos_;
  std::vector<const seq_id_t*> seq_ptr_;
};

[[noreturn]] inline void fail(const std::string& what) {
  throw std::runtime_error("babe-kv-bench: " + what);
}

/// init_batch for the batch; throws unless the status is success.
inline memory_context_ptr init_batch(memory_i& mem, batch_allocr& balloc, const batch_view& b,
                                     uint32_t n_seq_max, uint32_t n_ubatch) {
  balloc.init(b, &mem, n_seq_max, false);
  memory_context_ptr ctx = mem.init_batch(balloc, n_ubatch, false);
  if (ctx->get_status() != memory_status::success) {
    fail("init_batch failed: " + std::string(to_string(ctx->get_status())));
  }
  return ctx;
}

/// Applies every ubatch of a batch context.
inline void apply_all(memory_context_i& ctx) {
  do {
    if (!ctx.apply()) {
      fail("apply failed");
    }
  } while (ctx.next());
}

/// init_batch + apply of every ubatch (llama_context::decode without the
/// graph).
inline void decode(memory_i& mem, batch_allocr& balloc, const batch_view& b, uint32_t n_seq_max,
                   uint32_t n_ubatch) {
  memory_context_ptr ctx = init_batch(mem, balloc, b, n_seq_max, n_ubatch);
  apply_all(*ctx);
}

/// Prefills positions [p0, p0 + n) of sequence `seq` in batches of n_batch
/// tokens (n_ubatch per ubatch).
inline void prefill(memory_i& mem, batch_allocr& balloc, pos_t p0, uint32_t n, uint32_t n_seq_max,
                    uint32_t n_batch = 2048, uint32_t n_ubatch = 512, seq_id_t seq = 0) {
  token_batch tb(p0, 0, seq);
  for (uint32_t done = 0; done < n;) {
    const uint32_t m = n - done < n_batch ? n - done : n_batch;
    tb.set(p0 + static_cast<pos_t>(done), m);
    decode(mem, balloc, tb.view(), n_seq_max, n_ubatch);
    done += m;
  }
}

}  // namespace babe::kv::bench
