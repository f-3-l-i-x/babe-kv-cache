// Port of quantize_row_q8_0_ref / dequantize_row_q8_0 (ggml-quants.c, llama.cpp
// 32da68d); see include/babe_kv/q8_0.hpp for the exact contract.
#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>

#include <cmath>
#include <cstdint>

namespace babe::kv {

namespace {

// The reference stores roundf(x0) through an implicit float -> int8_t
// conversion. For |x0| <= 127.5 (every finite block without NaN) this is exact.
// Outside that range C leaves it undefined; reachable only through a NaN in
// the block (ggml's MAX forgets the elements before it) or a non-finite id.
// babe_kv defines it, modelled on gcc's scalar x86-64 code generation:
// cvttss2si to int32 (NaN, inf and out-of-range give INT32_MIN), then keep the
// low byte. Other compilers/vectorization may saturate instead (S-01).
//
// round_to_int8_like_x86(x) == that conversion of roundf(x) (halves away
// from zero), without the libm call: for x in [-2^31, 2^31) the truncation
// t = (int32) x is exact, and so is the fraction x - t (|x| < 1: t = 0;
// 1 <= |x| < 2^24: Sterbenz; |x| >= 2^24: x is an integer), so rounding adds
// the sign of x when |x - t| >= 0.5. x < -2^31 rounds below -2^31 as well,
// x >= 2^31 and NaN stay out of range: INT32_MIN like roundf + cvttss2si.
int8_t round_to_int8_like_x86(float x) noexcept {
  if (!(x >= -2147483648.0f && x < 2147483648.0f)) {
    return static_cast<int8_t>(INT32_MIN);  // modular since C++20: 0
  }
  int32_t i = static_cast<int32_t>(x);
  const float frac = x - static_cast<float>(i);
  i += static_cast<int32_t>(frac >= 0.5f) - static_cast<int32_t>(frac <= -0.5f);
  return static_cast<int8_t>(i);  // modular since C++20
}

}  // namespace

void quantize_row_q8_0(const float* x, block_q8_0* y, int64_t n) noexcept {
  const int64_t nb = n > 0 ? n / qk8_0 : 0;
  for (int64_t i = 0; i < nb; ++i) {
    const float* xb = x + i * qk8_0;

    float amax = 0.0f;
    for (int64_t j = 0; j < qk8_0; ++j) {
      const float av = std::fabs(xb[j]);
      amax = amax > av ? amax : av;  // ggml MAX(amax, fabsf(v)), NaN order included
    }

    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;  // NaN d is "true" in C, as here

    y[i].d = fp32_to_fp16(d);
    for (int64_t j = 0; j < qk8_0; ++j) {
      const float x0 = xb[j] * id;
      y[i].qs[j] = round_to_int8_like_x86(x0);
    }
  }
}

void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t n) noexcept {
  const int64_t nb = n > 0 ? n / qk8_0 : 0;
  for (int64_t i = 0; i < nb; ++i) {
    const float d = fp16_to_fp32(x[i].d);
    for (int64_t j = 0; j < qk8_0; ++j) {
      y[i * qk8_0 + j] = static_cast<float>(x[i].qs[j]) * d;
    }
  }
}

}  // namespace babe::kv
