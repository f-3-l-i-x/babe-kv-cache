// Test oracles (shared by the numeric tests and the kv_runner data checks):
// transcriptions of ggml's reference code (llama.cpp 32da68d),
// written in the style of the C original and independent of the babe_kv
// implementation (which uses integer arithmetic for fp16).
//   ggml_fp16_to_fp32 / ggml_fp32_to_fp16: ggml/src/ggml-impl.h:439-486
//   quantize_row_q8_0_ref / dequantize_row_q8_0: ggml/src/ggml-quants.c:273-296, 556-570
#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace oracle {

inline float ggml_fp16_to_fp32(uint16_t h) {
  const uint32_t w = static_cast<uint32_t>(h) << 16;
  const uint32_t sign = w & 0x80000000u;
  const uint32_t two_w = w + w;
  const uint32_t exp_offset = 0xE0u << 23;
  const float exp_scale = 0x1.0p-112f;
  const float normalized_value = std::bit_cast<float>((two_w >> 4) + exp_offset) * exp_scale;
  const uint32_t magic_mask = 126u << 23;
  const float magic_bias = 0.5f;
  const float denormalized_value = std::bit_cast<float>((two_w >> 17) | magic_mask) - magic_bias;
  const uint32_t denormalized_cutoff = 1u << 27;
  const uint32_t result =
      sign | (two_w < denormalized_cutoff ? std::bit_cast<uint32_t>(denormalized_value)
                                          : std::bit_cast<uint32_t>(normalized_value));
  return std::bit_cast<float>(result);
}

inline uint16_t ggml_fp32_to_fp16(float f) {
  const float scale_to_inf = 0x1.0p+112f;
  const float scale_to_zero = 0x1.0p-110f;
  float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;
  const uint32_t w = std::bit_cast<uint32_t>(f);
  const uint32_t shl1_w = w + w;
  const uint32_t sign = w & 0x80000000u;
  uint32_t bias = shl1_w & 0xFF000000u;
  if (bias < 0x71000000u) {
    bias = 0x71000000u;
  }
  base = std::bit_cast<float>((bias >> 1) + 0x07800000u) + base;
  const uint32_t bits = std::bit_cast<uint32_t>(base);
  const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
  const uint32_t mantissa_bits = bits & 0x00000FFFu;
  const uint32_t nonsign = exp_bits + mantissa_bits;
  return static_cast<uint16_t>((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

struct block_q8_0 {
  uint16_t d;
  int8_t qs[32];
};

#define ORACLE_MAX(a, b) ((a) > (b) ? (a) : (b))

// quantize_row_q8_0_ref. The final float -> int8_t conversion is undefined in
// C for non-finite or out-of-range values; it is spelled out here the way
// babe_kv defines it, modelled on gcc's scalar x86-64 code (cvttss2si, low
// byte). Not every compiler produces this (clang -O3 saturates), see q8_0.hpp
// and docs/semantics.md S-01.
inline int8_t x86_float_to_int8(float r) {
  const int32_t i =
      (r >= -2147483648.0f && r < 2147483648.0f) ? static_cast<int32_t>(r) : INT32_MIN;
  return static_cast<int8_t>(i);
}

inline void quantize_row_q8_0_ref(const float* x, block_q8_0* y, int64_t k) {
  const int nb = static_cast<int>(k / 32);
  for (int i = 0; i < nb; i++) {
    float amax = 0.0f;  // absolute max
    for (int j = 0; j < 32; j++) {
      const float v = x[i * 32 + j];
      amax = ORACLE_MAX(amax, std::fabs(v));
    }
    const float d = amax / ((1 << 7) - 1);
    const float id = d != 0.0f ? 1.0f / d : 0.0f;  // C: `d ? 1.0f/d : 0.0f` (same for NaN)
    y[i].d = ggml_fp32_to_fp16(d);
    for (int j = 0; j < 32; ++j) {
      const float x0 = x[i * 32 + j] * id;
      y[i].qs[j] = x86_float_to_int8(std::round(x0));
    }
  }
}

#undef ORACLE_MAX

inline void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / 32);
  for (int i = 0; i < nb; i++) {
    const float d = ggml_fp16_to_fp32(x[i].d);
    for (int j = 0; j < 32; ++j) {
      y[i * 32 + j] = static_cast<float>(x[i].qs[j]) * d;
    }
  }
}

}  // namespace oracle
