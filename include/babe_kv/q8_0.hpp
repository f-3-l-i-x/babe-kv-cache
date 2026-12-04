// q8_0 block quantization, bit-exact with ggml's quantize_row_q8_0_ref
// (ggml/src/ggml-quants.c:273-296; docs/plan.md 4.1 and
// docs/llama-verification.md part 3, items 2-4):
//
//   amax = running MAX(amax, fabsf(x[j])) with ggml's macro semantics
//          ((a) > (b) ? (a) : (b)), i.e. order dependent for NaN inputs;
//   d    = amax / 127                       (f32)
//   id   = d ? 1/d : 0                      (from the unrounded f32 d)
//   qs[j]= roundf(x[j] * id)                (ties away from zero)
//   y.d  = fp32_to_fp16(d)
//
// Dequantization: y = qs[j] * fp16_to_fp32(d) (uses the rounded d).
//
// The reference relies on an implicit float -> int8_t conversion of
// roundf(x[j]*id). That is exact whenever the block is finite and NaN-free
// (|x[j]*id| <= 127.5). Otherwise (NaN or inf inputs, a tiny subnormal amax
// with 1/d == inf, or elements before a NaN that MAX forgot) C leaves it
// undefined. babe_kv defines the result itself, modelled on gcc's scalar x86-64
// code (cvttss2si): truncate to int32 (NaN/inf/out of range -> INT32_MIN),
// keep the low byte. This is not a property of the reference: other compilers
// or vectorized code (e.g. clang -O3, saturating packs) store -128/127
// instead. See docs/semantics.md S-01.
#pragma once

#include <babe_kv/export.h>

#include <cstdint>

namespace babe::kv {

/// Elements per q8_0 block (QK8_0, ggml/src/ggml-common.h:251).
inline constexpr int64_t qk8_0 = 32;

struct block_q8_0 {
  uint16_t d;        // scale, IEEE binary16 bits
  int8_t qs[qk8_0];  // quants
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must match ggml's layout");

/// Quantize n floats (n % 32 == 0) into n/32 blocks. Precondition violations
/// (n % 32 != 0, n < 0) quantize only the complete blocks.
BABE_KV_EXPORT void quantize_row_q8_0(const float* x, block_q8_0* y, int64_t n) noexcept;
/// Dequantize n values (n % 32 == 0) from n/32 blocks.
BABE_KV_EXPORT void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t n) noexcept;

}  // namespace babe::kv
