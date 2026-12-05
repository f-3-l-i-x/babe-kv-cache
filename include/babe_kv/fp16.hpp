// IEEE binary16 conversion (docs/plan.md 4.1).
//
// Bit-exact with ggml's reference conversion GGML_FP32_TO_FP16 /
// GGML_FP16_TO_FP32 (ggml/src/ggml-impl.h:439-486, see
// docs/llama-verification.md part 3, item 5):
//   - f32 -> f16 rounds to nearest, ties to even, including f16 subnormals;
//   - |x| >= 65520 (and +-inf) becomes +-inf;
//   - every NaN becomes the canonical quiet NaN sign | 0x7E00 (payload dropped,
//     sign kept), exactly like ggml's software converter;
//   - f16 -> f32 is exact; a NaN keeps sign and payload and is quieted
//     (as the float multiply in ggml_compute_fp16_to_fp32 does).
//
// The implementation is pure integer arithmetic, so it does not depend on the
// floating-point environment (rounding mode, FTZ/DAZ).
#pragma once

#include <bit>
#include <cstdint>

namespace babe::kv {

constexpr uint16_t fp32_to_fp16(float f) noexcept {
  const uint32_t x = std::bit_cast<uint32_t>(f);
  const auto sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const uint32_t ax = x & 0x7FFFFFFFu;

  if (ax > 0x7F800000u) {  // NaN
    return static_cast<uint16_t>(sign | 0x7E00u);
  }
  if (ax >= 0x477FF000u) {  // >= 65520 (incl. inf): rounds to inf
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (ax < 0x38800000u) {  // below 2^-14: f16 subnormal or zero
    if (ax <= 0x33000000u) {
      // <= 2^-25: half of the smallest subnormal or less; the tie rounds to
      // the even value 0.
      return sign;
    }
    const uint32_t e = ax >> 23;  // 102 < e <= 112
    const uint32_t m = (ax & 0x007FFFFFu) | 0x00800000u;
    const uint32_t shift = 126u - e;  // value = m * 2^(e-150) = (m >> shift) * 2^-24
    uint32_t q = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
      ++q;  // may carry into the smallest normal (0x0400), which is correct
    }
    return static_cast<uint16_t>(sign | q);
  }
  // Normal range: rebias the exponent (127 -> 15) and round the 13 dropped
  // bits to nearest even without a branch: adding 0xFFF plus the lowest kept
  // bit carries into the kept bits exactly when the dropped bits exceed half,
  // or equal half with an odd lowest kept bit (0x38000000 has no bit below
  // 2^13, so the lowest kept bit of ax and of ax - 0x38000000 agree). A
  // mantissa carry correctly increments the exponent.
  const uint32_t lsb = (ax >> 13) & 1u;
  return static_cast<uint16_t>(sign | ((ax - 0x38000000u + 0x0FFFu + lsb) >> 13));
}

constexpr float fp16_to_fp32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1Fu;
  const uint32_t m = h & 0x03FFu;

  if (e == 0x1Fu) {
    if (m == 0u) {
      return std::bit_cast<float>(sign | 0x7F800000u);
    }
    return std::bit_cast<float>(sign | 0x7FC00000u | (m << 13));  // quiet NaN
  }
  if (e == 0u) {
    // zero or subnormal: m * 2^-24 is exactly representable in f32
    const float v = static_cast<float>(m) * 0x1p-24f;
    return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(v));
  }
  return std::bit_cast<float>(sign | ((e + 112u) << 23) | (m << 13));
}

inline void fp32_to_fp16_row(const float* x, uint16_t* y, int64_t n) noexcept {
  for (int64_t i = 0; i < n; ++i) {
    y[i] = fp32_to_fp16(x[i]);
  }
}

inline void fp16_to_fp32_row(const uint16_t* x, float* y, int64_t n) noexcept {
  for (int64_t i = 0; i < n; ++i) {
    y[i] = fp16_to_fp32(x[i]);
  }
}

}  // namespace babe::kv
