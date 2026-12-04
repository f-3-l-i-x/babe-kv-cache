// toy_transformer: a tiny deterministic multi-layer attention model with
// RoPE (docs/plan.md 13.1 "toy models", 13.4 P-EQ-1..5).
//
// Two ways to run it:
//   - forward_full(): the cache-free oracle. One sequence, every layer
//     computed for all tokens at once with full causal (and, for SWA
//     layers, sliding-window) attention in f32.
//   - decode(): drives a babe::kv::memory_i exactly like an engine
//     (llama_context::decode): batch_allocr::init, init_batch, then per
//     ubatch apply() and per layer Q/K/V, cpy_k/cpy_v, and per stream
//     set_input_kq_mask, get_k/get_v and ref::attention.
// With an f32 cache both give the same result up to the summation order of
// the attention (cells are visited in cache order); f16 and q8_0 caches add
// their rounding error (tolerances: docs/semantics.md S-32).
//
// Per layer (pre-norm residual block, all f32):
//   h = rmsnorm(x); q = Wq h; k = Wk h; v = Wv h; rope(q), rope(k) at pos
//   x = x + Wo attention(q, K, V)
//   x = x + W2 tanh(W1 rmsnorm(x))
// The output of a token is rmsnorm(x) after the last layer (n_embd floats).
// Weights are uniform in [-sqrt(3/fan_in), sqrt(3/fan_in)) from a
// splitmix64 stream seeded with config.seed, embeddings uniform in [-1, 1).
#pragma once

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_ref/attention.hpp>
#include <babe_kv_ref/rope.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace babe::kv::ref {

struct toy_config {
  uint32_t n_layer = 2;
  uint32_t n_embd = 64;    // residual width
  uint32_t n_head = 4;     // query heads
  uint32_t n_head_kv = 2;  // KV heads (GQA: n_head % n_head_kv == 0)
  uint32_t head_dim = 32;  // K and V head size (q8_0 needs a multiple of 32)
  uint32_t n_ff = 64;      // hidden size of the MLP
  uint32_t n_vocab = 64;
  rope_params rope{32, rope_mode_norm, 10000.0f, 1.0f};
  // Sliding window of the layers flagged in swa_layers (empty: no SWA layer).
  swa_type swa = swa_type::none;
  uint32_t n_swa = 0;
  std::vector<bool> swa_layers;
  uint64_t seed = 1;
};

/// One token of a decode batch.
struct toy_token {
  int32_t id = 0;
  pos_t pos = 0;
  std::vector<seq_id_t> seqs{0};  // the first one decides the mask row
  bool output = true;
};

struct toy_run_options {
  uint32_t n_seq_max = 1;  // passed to batch_allocr::init
  uint32_t n_ubatch = 512;
  bool embd_all = false;
  attention_mode mode = attention_mode::skipping;
  dtype cur_type = dtype::f32;  // dtype of k_cur / v_cur handed to cpy_k / cpy_v
  bool heads_3d = false;        // pass k_cur / v_cur as {head_dim, n_head_kv, n_tokens}
};

struct toy_decode_result {
  memory_status status = memory_status::failed_prepare;
  /// Per batch token: the output (n_embd floats) if the token is an output,
  /// otherwise empty.
  std::vector<std::vector<float>> out;
  uint32_t n_ubatches = 0;
};

class toy_transformer {
 public:
  /// Throws babe::kv::error(invalid_arg) for an inconsistent configuration.
  explicit toy_transformer(toy_config cfg);

  [[nodiscard]] const toy_config& config() const noexcept { return cfg_; }
  /// transformer(n_layer, n_head_kv, head_dim) with the RoPE of the model;
  /// layers flagged in swa_layers are attn_swa with the model's window.
  [[nodiscard]] model_memory_spec spec() const;
  [[nodiscard]] uint32_t n_embd_kv() const noexcept { return cfg_.n_head_kv * cfg_.head_dim; }

  /// Cache-free oracle for one sequence: tokens[i] at pos[i] (strictly
  /// increasing). Returns the output of every token.
  [[nodiscard]] std::vector<std::vector<float>> forward_full(std::span<const int32_t> tokens,
                                                             std::span<const pos_t> pos) const;
  /// Like forward_full, but the positions may repeat and need not increase
  /// (as after seq_div or a context shift merges or moves positions): token
  /// t attends to every token j with pos[j] <= pos[t] (and inside the window
  /// of SWA layers), exactly the mask the cache builds from cell positions.
  /// For a one-layer model, the output of a token decoded on a cache whose
  /// positions were moved (K-shift) equals forward_at of the cached tokens
  /// at their new positions, because K and V of layer 0 depend only on the
  /// token and its position. Throws error(invalid_arg) for a negative
  /// position or sizes that differ.
  [[nodiscard]] std::vector<std::vector<float>> forward_at(std::span<const int32_t> tokens,
                                                           std::span<const pos_t> pos) const;
  /// forward_full with positions 0, 1, 2, ...
  [[nodiscard]] std::vector<std::vector<float>> forward_full(std::span<const int32_t> tokens) const;

  /// Runs a batch through mem like an engine. Returns the status of
  /// init_batch; on success every ubatch was applied and computed. A refused
  /// cache call (apply, cpy_k/cpy_v, mask, get_k/get_v) throws
  /// babe::kv::error(internal). balloc is re-initialised with the batch; the
  /// memory context lives only during the call.
  toy_decode_result decode(memory_i& mem, batch_allocr& balloc, std::span<const toy_token> batch,
                           const toy_run_options& opt = {}) const;

 private:
  // toy_hybrid runs the attention layers of this model (its per-token pieces)
  friend class toy_hybrid;

  struct layer_weights {
    std::vector<float> wq, wk, wv, wo, w1, w2;
  };

  [[nodiscard]] bool is_swa_layer(uint32_t il) const noexcept;
  [[nodiscard]] bool swa_masked(pos_t p_cell, pos_t p_tok) const noexcept;
  // per token pieces shared by both paths
  void embed(int32_t id, float* x) const;
  void qkv(uint32_t il, const float* x, pos_t pos, float* q, float* k, float* v) const;
  void finish_layer(uint32_t il, const float* attn, float* x) const;
  void output(const float* x, float* out) const;

  toy_config cfg_;
  std::vector<float> embd_;
  std::vector<layer_weights> layers_;
};

}  // namespace babe::kv::ref
