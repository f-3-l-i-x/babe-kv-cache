// toy_recurrent: a tiny deterministic recurrent model with the state shapes
// of Mamba (docs/plan.md 13.1 "toy models", 13.4 P-REC).
//
// Per layer (pre-norm residual block, all f32), for the token at time t of a
// sequence:
//   h   = rmsnorm(x);  u = W_in h                       (d_inner)
//   c   = tanh(sum_k w_conv[k] * window[k] + b_conv)    window = the last
//         d_conv - 1 inputs u (the conv state r) followed by u
//   r   = the last d_conv - 1 inputs u                  (n_embd_r = (d_conv - 1) * d_inner)
//   s   = a * s + B * c        (per channel i and state j; s_t = a (.) s_{t-1} + B x_t)
//   y_i = sum_j C_ij s_ij + D_i c_i                    (n_embd_s = d_inner * d_state)
//   x   = x + W_out y
// The output of a token is rmsnorm(x) after the last layer (n_embd floats).
// Weights are uniform from a splitmix64 stream seeded with config.seed; the
// decay a lies in [0.5, 0.95), embeddings in [-1, 1).
//
// Two ways to run it:
//   - forward_full(): the cache-free oracle. One sequence, every state starts
//     at zero, tokens in order.
//   - decode(): drives a babe::kv::memory_i like an engine drives a Mamba
//     model (llama_context::decode): batch_allocr::init, init_batch, then per
//     ubatch apply() and, per layer and sequence set, the state rows of
//     cell(i) through get_r / get_s, updated in place token by token.
// Both paths run the same float operations in the same order, so with the f32
// states of the recurrent memory they agree bit for bit (tolerance of
// docs/semantics.md S-32: 1e-5).
#pragma once

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace babe::kv::ref {

struct toy_recurrent_config {
  uint32_t n_layer = 2;
  uint32_t n_embd = 16;  // residual width
  uint32_t d_inner = 8;  // channels of the recurrence
  uint32_t d_conv = 4;   // conv kernel width (the conv state holds d_conv - 1 inputs)
  uint32_t d_state = 4;  // SSM state per channel
  uint32_t n_vocab = 64;
  uint64_t seed = 1;
};

/// One token of a decode batch.
struct toy_rec_token {
  int32_t id = 0;
  pos_t pos = 0;
  std::vector<seq_id_t> seqs{0};  // the first one decides the state the token continues
  bool output = true;
};

struct toy_rec_options {
  uint32_t n_seq_max = 1;  // passed to batch_allocr::init
  uint32_t n_ubatch = 512;
  bool embd_all = false;
};

struct toy_rec_result {
  memory_status status = memory_status::failed_prepare;
  /// Per batch token: the output (n_embd floats) if the token is an output,
  /// otherwise empty.
  std::vector<std::vector<float>> out;
  uint32_t n_ubatches = 0;
};

class toy_recurrent {
 public:
  /// Throws babe::kv::error(invalid_arg) for an inconsistent configuration.
  explicit toy_recurrent(toy_recurrent_config cfg);

  [[nodiscard]] const toy_recurrent_config& config() const noexcept { return cfg_; }
  /// n_layer recurrent layers with n_embd_r = (d_conv - 1) * d_inner and
  /// n_embd_s = d_inner * d_state (memory class recurrent).
  [[nodiscard]] model_memory_spec spec() const;
  [[nodiscard]] uint32_t n_embd_r() const noexcept { return (cfg_.d_conv - 1) * cfg_.d_inner; }
  [[nodiscard]] uint32_t n_embd_s() const noexcept { return cfg_.d_inner * cfg_.d_state; }

  /// Cache-free oracle for one sequence: the output of every token (the
  /// states start at zero; positions do not enter the computation).
  [[nodiscard]] std::vector<std::vector<float>> forward_full(std::span<const int32_t> tokens) const;

  /// Runs a batch through mem like an engine. Returns the status of
  /// init_batch; on success every ubatch was applied and computed. A refused
  /// memory call (apply, no recurrent view, a missing layer or cell) throws
  /// babe::kv::error(internal). balloc is re-initialised with the batch; the
  /// memory context lives only during the call.
  toy_rec_result decode(memory_i& mem, batch_allocr& balloc, std::span<const toy_rec_token> batch,
                        const toy_rec_options& opt = {}) const;

 private:
  // toy_hybrid runs the recurrent layers of this model (embed / step)
  friend class toy_hybrid;

  struct layer_weights {
    std::vector<float> w_in;    // [d_inner][n_embd]
    std::vector<float> w_conv;  // [d_conv][d_inner]
    std::vector<float> b_conv;  // [d_inner]
    std::vector<float> a;       // [d_inner][d_state], decay in [0.5, 0.95)
    std::vector<float> b;       // [d_inner][d_state]
    std::vector<float> c;       // [d_inner][d_state]
    std::vector<float> d;       // [d_inner]
    std::vector<float> w_out;   // [n_embd][d_inner]
  };

  void embed(int32_t id, float* x) const;
  /// One token through layer il: x is updated in place, r (n_embd_r floats)
  /// and s (n_embd_s floats) are the layer's states of the token's sequence.
  void step(uint32_t il, float* x, float* r, float* s) const;
  void output(const float* x, float* out) const;

  toy_recurrent_config cfg_;
  std::vector<float> embd_;
  std::vector<layer_weights> layers_;
};

}  // namespace babe::kv::ref
