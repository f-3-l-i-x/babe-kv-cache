// Naive f32 reference attention with GQA (docs/plan.md sections 1 and 13.1).
//
// Not part of the core library: babe_kv_ref is the oracle that checks that the
// cache yields the same result as a full recomputation. Every dtype is
// dequantized to f32 first.
//
// Shapes (ggml convention, ne[0] innermost):
//   q    : [head_dim_k, n_head, n_tokens] f32, contiguous
//   k    : tensor_view ne = {head_dim_k, n_head_kv, n_kv, 1}, any dtype
//          (layout of attn_context_i::get_k)
//   v    : tensor_view ne = {head_dim_v, n_head_kv, n_kv, 1}, any dtype; the
//          strides may describe the transposed (v_trans) layout for f32/f16
//   mask : n_tokens rows of n_kv floats, row stride mask_row_stride elements;
//          0 = visible, -INFINITY = masked, other finite values are added as a
//          bias (ALiBi)
//   out  : [head_dim_v, n_head, n_tokens]
// Query head h uses KV head h / (n_head / n_head_kv).
#pragma once

#include <babe_kv/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace babe::kv::ref {

enum class attention_mode {
  dense,     // reads every K/V entry and multiplies masked ones by weight 0
             // (like a graph without sparsity): NaN in masked cells poisons the output
  skipping,  // never touches K/V entries whose mask value is -INFINITY
};

struct attention_args {
  const float* q = nullptr;
  uint32_t n_tokens = 0;
  uint32_t n_head = 0;
  tensor_view k;
  tensor_view v;
  const float* mask = nullptr;
  size_t mask_row_stride = 0;  // in elements, >= n_kv
  float scale = 0.0f;          // usually default_scale(head_dim_k)
};

struct attention_result {
  std::vector<float> out;    // [n_tokens][n_head][head_dim_v]
  std::vector<float> probs;  // [n_head][n_tokens][n_kv], softmax weights
};

/// KV head used by query head q_head: q_head / (n_head / n_head_kv).
constexpr uint32_t gqa_kv_head(uint32_t q_head, uint32_t n_head, uint32_t n_head_kv) noexcept {
  return q_head / (n_head / n_head_kv);
}

/// 1 / sqrt(head_dim), e.g. 0.08838834764831845 for 128.
float default_scale(uint32_t head_dim) noexcept;

/// Computes softmax(scale * q.k + mask) . v per query head. Throws
/// babe::kv::error(invalid_arg) on inconsistent shapes (n_head not a multiple
/// of n_head_kv, head dims, missing data, quantized V with non-dense rows).
/// A row whose mask is -INFINITY everywhere yields NaN in dense mode and 0
/// (all weights 0) in skipping mode.
attention_result attention(const attention_args& args, attention_mode mode);

}  // namespace babe::kv::ref
