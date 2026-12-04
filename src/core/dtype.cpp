#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>

#include <cstring>
#include <string>

namespace babe::kv {

namespace {

std::string dtype_str(dtype t) {
  return std::to_string(static_cast<uint32_t>(t));
}

}  // namespace

const dtype_traits& traits(dtype t) {
  const dtype_traits* tr = find_traits(t);
  if (tr == nullptr) {
    throw error(errc::invalid_arg, "unknown dtype id " + dtype_str(t));
  }
  return *tr;
}

size_t row_bytes(dtype t, int64_t n_elems) {
  const dtype_traits& tr = traits(t);
  if (n_elems < 0) {
    throw error(errc::invalid_arg, "row_bytes: negative element count");
  }
  if (n_elems % tr.block_elems != 0) {
    throw error(errc::invalid_arg, std::string("row_bytes: ") + tr.name + " needs a multiple of " +
                                       std::to_string(tr.block_elems) + " elements, got " +
                                       std::to_string(n_elems));
  }
  size_t bytes = 0;
  if (!detail::checked_mul(static_cast<size_t>(n_elems / tr.block_elems), tr.block_bytes, bytes)) {
    throw error(errc::invalid_arg, std::string("row_bytes: ") + std::to_string(n_elems) + " " +
                                       tr.name + " elements exceed the maximum object size");
  }
  return bytes;
}

void from_f32(dtype t, const float* src, void* dst, int64_t n) {
  (void)row_bytes(t, n);  // validates dtype, sign and block multiple
  switch (t) {
    case dtype::f32:
      std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
      return;
    case dtype::f16:
      fp32_to_fp16_row(src, static_cast<uint16_t*>(dst), n);
      return;
    case dtype::q8_0:
      quantize_row_q8_0(src, static_cast<block_q8_0*>(dst), n);
      return;
  }
}

void to_f32(dtype t, const void* src, float* dst, int64_t n) {
  (void)row_bytes(t, n);
  switch (t) {
    case dtype::f32:
      std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
      return;
    case dtype::f16:
      fp16_to_fp32_row(static_cast<const uint16_t*>(src), dst, n);
      return;
    case dtype::q8_0:
      dequantize_row_q8_0(static_cast<const block_q8_0*>(src), dst, n);
      return;
  }
}

}  // namespace babe::kv
