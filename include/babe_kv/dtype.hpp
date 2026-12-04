// Element types of cache tensors (docs/plan.md 4.1).
//
// The numeric ids equal ggml_type (GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1,
// GGML_TYPE_Q8_0 = 8; ggml/include/ggml.h:219-227, verified in
// docs/llama-verification.md part 3, item 1).
#pragma once

#include <babe_kv/export.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace babe::kv {

enum class dtype : uint32_t {
  f32 = 0,
  f16 = 1,
  q8_0 = 8
};

struct dtype_traits {
  const char* name;
  uint32_t block_elems;  // elements per block (1 for f32/f16, 32 for q8_0)
  uint32_t block_bytes;  // bytes per block (4, 2, 34)
  bool quantized;
};

namespace detail {
inline constexpr dtype_traits traits_f32{"f32", 1, 4, false};
inline constexpr dtype_traits traits_f16{"f16", 1, 2, false};
inline constexpr dtype_traits traits_q8_0{"q8_0", 32, 34, true};

// By-value lookup: usable in constant expressions even where comparing an
// address with nullptr is not (gcc with -fsanitize=undefined).
constexpr std::optional<dtype_traits> traits_value(dtype t) noexcept {
  switch (t) {
    case dtype::f32:
      return traits_f32;
    case dtype::f16:
      return traits_f16;
    case dtype::q8_0:
      return traits_q8_0;
  }
  return std::nullopt;
}
}  // namespace detail

/// Traits of a dtype, or nullptr for a value outside the enumeration.
constexpr const dtype_traits* find_traits(dtype t) noexcept {
  switch (t) {
    case dtype::f32:
      return &detail::traits_f32;
    case dtype::f16:
      return &detail::traits_f16;
    case dtype::q8_0:
      return &detail::traits_q8_0;
  }
  return nullptr;
}

constexpr bool is_valid(dtype t) noexcept {
  return detail::traits_value(t).has_value();
}

/// Traits of a dtype; throws error(invalid_arg) for unknown values.
BABE_KV_EXPORT const dtype_traits& traits(dtype t);

/// Bytes of one row of n_elems elements, or nullopt if the dtype is unknown,
/// n_elems is negative or not a multiple of the block size.
constexpr std::optional<size_t> try_row_bytes(dtype t, int64_t n_elems) noexcept {
  const std::optional<dtype_traits> tr = detail::traits_value(t);
  if (!tr || n_elems < 0 || n_elems % tr->block_elems != 0) {
    return std::nullopt;
  }
  return static_cast<size_t>(n_elems / tr->block_elems) * tr->block_bytes;
}

/// Bytes of one row (ggml_row_size). q8_0 requires n_elems % 32 == 0;
/// violations throw error(invalid_arg).
BABE_KV_EXPORT size_t row_bytes(dtype t, int64_t n_elems);

/// Convert n f32 values into the representation of dtype t (f32 copy, f16 RNE,
/// q8_0 like quantize_row_q8_0_ref). Throws error(invalid_arg) for an unknown
/// dtype, negative n or (q8_0) n % 32 != 0.
BABE_KV_EXPORT void from_f32(dtype t, const float* src, void* dst, int64_t n);
/// Convert n values of dtype t into f32. Same preconditions as from_f32.
BABE_KV_EXPORT void to_f32(dtype t, const void* src, float* dst, int64_t n);

}  // namespace babe::kv
