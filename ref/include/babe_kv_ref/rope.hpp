// Reference RoPE (NORM and NEOX) and the K-shift on cache rows
// (docs/plan.md 13.1; docs/llama-verification.md part 3, items 6 and 7).
//
// Follows ggml's CPU rope (ggml/src/ggml-cpu/ops.cpp) for ext_factor = 0,
// attn_factor = 1 and no freq_factors:
//   theta_scale = powf(freq_base, -2/n_rot)
//   theta_k     = p * theta_scale^k   (iterated float multiplication)
//   angle_k     = freq_scale * theta_k; cos/sin via cosf/sinf
//   NORM: pairs (2k, 2k+1); NEOX: pairs (k, k + n_rot/2); k < n_rot/2
//   dims in [n_rot, head_dim) are left unchanged.
// A K-shift rotates by the accumulated delta (rotations compose).
//
// This is the test oracle. The library's default shift_fn,
// babe::kv::rope_shift_fn (include/babe_kv/rope_shift.hpp), is implemented
// separately and checked bit for bit against it (docs/semantics.md S-50).
#pragma once

#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <span>

namespace babe::kv::ref {

inline constexpr int32_t rope_mode_norm = 0;  // GGML_ROPE_TYPE_NORMAL
inline constexpr int32_t rope_mode_neox = 2;  // GGML_ROPE_TYPE_NEOX

struct rope_params {
  int32_t n_rot = 0;  // rotated dims per head (even, <= head_dim)
  int32_t mode = rope_mode_norm;
  float freq_base = 10000.0f;
  float freq_scale = 1.0f;
};

/// Rotate one head vector x[0, head_dim) in place to position p.
/// Throws babe::kv::error(invalid_arg) for invalid parameters.
void rope_f32(float* x, int64_t head_dim, pos_t p, const rope_params& rp);

/// K-shift: k_rows has ne = {n_embd_k_gqa, n_cells, 1, 1} (one stream of a K
/// cache, dense rows) of dtype f32, f16 or q8_0, with n_embd_k_gqa a multiple
/// of head_dim. Each row c with delta[c] != 0 is rotated by delta[c]:
///   f32  : in place on the n_rot dims of every head;
///   f16  : per element f16 -> f32 -> rotate -> f16 (RNE); other dims keep their bits;
///   q8_0 : dequantize the row -> rotate -> requantize the whole row.
/// Rows with delta[c] == 0 keep their exact bits (shift_fn contract). llama.cpp
/// rotates them by 0, which can turn -0 into +0 or a value next to inf/NaN
/// into NaN; see docs/semantics.md S-04.
/// Throws babe::kv::error(invalid_arg) if delta.size() != n_cells or the
/// shapes/parameters are invalid.
void rope_shift_rows(tensor_view k_rows, uint32_t head_dim, std::span<const pos_t> delta,
                     const rope_params& rp);

}  // namespace babe::kv::ref
