// toy_hybrid: a tiny deterministic model that mixes attention and recurrent
// layers (docs/plan.md 13.1 "toy models": toy_hybrid, 13.4 P-HYB, 13.3 G-15).
//
// The layers come from the two other toy models: every attention layer is a
// layer of a toy_transformer (pre-norm attention block with RoPE and an MLP,
// optionally a sliding window), every recurrent layer a layer of a
// toy_recurrent (conv state of the last d_conv - 1 inputs, SSM state
// s = a (.) s + B c). They share the residual stream x of width n_embd; the
// embedding and the final rmsnorm are those of the toy_transformer. Layer il
// is recurrent if config.recurrent[il] is true (default: attention,
// recurrent, attention, recurrent).
//
// Three ways to run it:
//   - forward_full(): the cache-free oracle for one sequence, layer by layer
//     over all tokens (causal attention with the window, recurrent states
//     from zero);
//   - forward_shifted(): an independent token-by-token reference of
//     llama-server's context shift (the attention layers forget
//     [n_keep, n_keep + n_discard) and rotate the keys behind it by
//     -n_discard; the recurrent states keep every token they have seen);
//   - decode(): drives a babe::kv::memory_i (memory_hybrid) like an engine:
//     batch_allocr::init, init_batch, then per ubatch apply(), and per layer
//     either cpy_k / cpy_v, set_input_kq_mask, get_k / get_v and
//     ref::attention (attention layers, through attn()) or the state rows of
//     the sequence sets' cells through get_r / get_s (recurrent layers,
//     through recr()).
// With f32 K/V the decode equals forward_full up to the summation order of
// the attention (tolerance of docs/semantics.md S-32: 1e-5); the recurrent
// layers run the same float operations on both paths.
#pragma once

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_ref/attention.hpp>
#include <babe_kv_ref/rope.hpp>
#include <babe_kv_ref/toy_recurrent.hpp>
#include <babe_kv_ref/toy_transformer.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace babe::kv::ref {

struct toy_hybrid_config {
  /// Per layer: true = recurrent, false = attention. Needs at least one of
  /// each (memory class hybrid).
  std::vector<bool> recurrent{false, true, false, true};
  uint32_t n_embd = 64;  // residual width
  // attention layers (toy_transformer)
  uint32_t n_head = 4;
  uint32_t n_head_kv = 2;
  uint32_t head_dim = 32;
  uint32_t n_ff = 64;
  rope_params rope{32, rope_mode_norm, 10000.0f, 1.0f};
  /// A sliding window on every attention layer (swa_type::none: none). The
  /// hybrid memory of v0.1 takes either full or windowed attention layers.
  swa_type swa = swa_type::none;
  uint32_t n_swa = 0;
  // recurrent layers (toy_recurrent)
  uint32_t d_inner = 8;
  uint32_t d_conv = 4;
  uint32_t d_state = 4;
  uint32_t n_vocab = 64;
  uint64_t seed = 1;
};

/// One token of a decode batch.
struct toy_hybrid_token {
  int32_t id = 0;
  pos_t pos = 0;
  std::vector<seq_id_t> seqs{0};  // the first one decides the mask row and the state
  bool output = true;
};

struct toy_hybrid_options {
  uint32_t n_seq_max = 1;  // passed to batch_allocr::init
  uint32_t n_ubatch = 512;
  bool embd_all = false;
  attention_mode mode = attention_mode::skipping;
};

struct toy_hybrid_result {
  memory_status status = memory_status::failed_prepare;
  /// Per batch token: the output (n_embd floats) if the token is an output,
  /// otherwise empty.
  std::vector<std::vector<float>> out;
  uint32_t n_ubatches = 0;
};

class toy_hybrid {
 public:
  /// Throws babe::kv::error(invalid_arg) for an inconsistent configuration.
  explicit toy_hybrid(toy_hybrid_config cfg);

  [[nodiscard]] const toy_hybrid_config& config() const noexcept { return cfg_; }
  /// The layers in order: attn_full (attn_swa with a window; n_head_kv heads
  /// of head_dim) and recurrent (n_embd_r = (d_conv - 1) d_inner, n_embd_s =
  /// d_inner d_state), the RoPE of the model (memory class hybrid).
  [[nodiscard]] model_memory_spec spec() const;
  [[nodiscard]] uint32_t n_layer() const noexcept {
    return static_cast<uint32_t>(cfg_.recurrent.size());
  }

  /// Cache-free oracle for one sequence: tokens[i] at pos[i] (strictly
  /// increasing). Returns the output of every token.
  [[nodiscard]] std::vector<std::vector<float>> forward_full(std::span<const int32_t> tokens,
                                                             std::span<const pos_t> pos) const;
  /// forward_full with positions 0, 1, 2, ...
  [[nodiscard]] std::vector<std::vector<float>> forward_full(std::span<const int32_t> tokens) const;

  /// Reference of a context shift for one sequence: `history` at positions
  /// 0..n-1, then the attention layers drop the tokens at [n_keep, n_keep +
  /// n_discard) and move the later ones down by n_discard (their keys
  /// rotated by -n_discard, as ref::rope_shift_rows does), the recurrent
  /// states keep everything; then `after` at positions n - n_discard, ...
  /// Returns the outputs of `after`. Without a shift (n_discard == 0) it
  /// equals forward_full of history + after. Throws error(invalid_arg) for
  /// a range outside the history.
  [[nodiscard]] std::vector<std::vector<float>> forward_shifted(
      std::span<const int32_t> history, pos_t n_keep, pos_t n_discard,
      std::span<const int32_t> after) const;

  /// Runs a batch through mem like an engine. Returns the status of
  /// init_batch; on success every ubatch was applied and computed. A refused
  /// memory call (apply, cpy_k / cpy_v, mask, get_k / get_v, a missing view,
  /// layer or cell, a ubatch that is not an equal split) throws
  /// babe::kv::error(internal). balloc is re-initialised with the batch; the
  /// memory context lives only during the call.
  toy_hybrid_result decode(memory_i& mem, batch_allocr& balloc,
                           std::span<const toy_hybrid_token> batch,
                           const toy_hybrid_options& opt = {}) const;

 private:
  /// Index of layer il in its sub-model (attention or recurrent layers).
  [[nodiscard]] uint32_t local(uint32_t il) const noexcept { return local_[il]; }
  [[nodiscard]] bool is_recr(uint32_t il) const noexcept { return cfg_.recurrent[il]; }
  [[nodiscard]] uint32_t n_q() const noexcept { return cfg_.n_head * cfg_.head_dim; }
  [[nodiscard]] uint32_t n_kv() const noexcept { return cfg_.n_head_kv * cfg_.head_dim; }

  toy_hybrid_config cfg_;
  toy_transformer attn_;  // the attention layers (and embedding / output)
  toy_recurrent recr_;    // the recurrent layers
  std::vector<uint32_t> local_;
};

}  // namespace babe::kv::ref
