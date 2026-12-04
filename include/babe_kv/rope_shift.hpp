// Built-in K-shift: the default shift_fn (docs/plan.md 5 "shift_fn", 6.2
// "K-shift"; docs/llama-verification.md part 1, 3.13 and part 3, items 6-7).
//
// llama_kv_cache::update rotates the K rows of every cell by its accumulated
// shift with ggml_rope_ext (build_rope_shift). This is the same rotation on
// the CPU, computed like ggml's CPU rope for ext_factor = 0, attn_factor = 1
// and no freq_factors (docs/semantics.md S-04):
//   theta_scale = powf(freq_base, -2 / n_rot)
//   theta_k     = delta * theta_scale^k   (iterated float multiplication)
//   angle_k     = freq_scale * theta_k; cos/sin via cosf/sinf
//   NORM: pairs (2k, 2k + 1); NEOX: pairs (k, k + n_rot / 2); k < n_rot / 2
//   dims in [n_rot, head_dim) of every head are left unchanged.
// Per K dtype:
//   f32  : in place on the n_rot dims of every head;
//   f16  : per rotated element f16 -> f32 -> rotate -> f16 (RNE), the other
//          dims keep their bits (ggml_rope_ext_inplace on an n_rot view);
//   q8_0 : the whole row is dequantized, rotated and requantized (ggml_cast
//          to f32, rope, ggml_cpy back), so unrotated dims of a block may
//          change with the new block scale.
// Rows with delta == 0 keep their exact bits (the shift_fn contract; llama.cpp
// rotates them by 0, see S-04). The result is bit-identical to the test
// oracle ref::rope_shift_rows (babe_kv_ref), which is implemented separately.
#pragma once

#include <babe_kv/export.h>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <span>

namespace babe::kv {

/// Rotates the rows of one stream of a K cache by delta[row].
/// k_rows: ne = {n_embd_k_gqa, n_cells, 1, 1} with dense rows (the view a
/// shift_fn receives), dtype f32, f16 or q8_0; n_embd_k_gqa is a multiple of
/// head_dim. Throws error(invalid_arg) if delta.size() != n_cells, the view
/// or the RoPE parameters are invalid (n_rot even, 0 < n_rot <= head_dim,
/// mode NORM = 0 or NEOX = 2, freq_base and freq_scale finite and > 0);
/// nothing is changed then.
BABE_KV_EXPORT void rope_shift_rows(tensor_view k_rows, uint32_t head_dim,
                                    std::span<const pos_t> delta, const rope_spec& rope);

/// The default shift_fn for a memory built from `spec`: rotates the K rows of
/// layer il with rope_shift_rows, using the head size head_dim_k of that
/// layer and the RoPE parameters the memory passes (those of the spec). The
/// spec is copied. Throws error(invalid_arg) for a layer index that is not an
/// attention layer of the spec.
[[nodiscard]] BABE_KV_EXPORT shift_fn rope_shift_fn(const model_memory_spec& spec);

}  // namespace babe::kv
