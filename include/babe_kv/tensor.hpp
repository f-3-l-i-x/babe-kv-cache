// Tensor views and named tensors inside a buffer (docs/plan.md 4.2).
//
// ggml convention: ne[0] is the innermost dimension, nb[i] are byte strides.
// For a quantized type nb[0] is the block size in bytes and ne[0] must be a
// multiple of the block length. Cache layouts per layer:
//   K:              [n_embd_k_gqa, kv_size, n_stream]
//   V (rows):       [n_embd_v_gqa, kv_size, n_stream]
//   V (v_trans):    [kv_size, n_embd_v_gqa, n_stream]
// The stream index is always ne[2].
#pragma once

#include <babe_kv/buffer.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/export.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace babe::kv {

namespace detail {
/// True if all ne are >= 0 and the element and row counts (ne0*ne1*ne2*ne3
/// and ne1*ne2*ne3, every partial product evaluated left to right) fit into
/// int64_t, i.e. tensor_view::nelements() and nrows() are well defined.
constexpr bool element_counts_fit(const std::array<int64_t, 4>& ne) noexcept {
  constexpr auto lim = static_cast<size_t>(std::numeric_limits<int64_t>::max());
  for (const int64_t n : ne) {
    if (n < 0) {
      return false;
    }
  }
  size_t elems = static_cast<size_t>(ne[0]);
  size_t rows = 1;
  for (size_t i = 1; i < 4; ++i) {
    const auto n = static_cast<size_t>(ne[i]);
    if (!checked_mul(elems, n, elems, lim) || !checked_mul(rows, n, rows, lim)) {
      return false;
    }
  }
  return true;
}
}  // namespace detail

struct BABE_KV_EXPORT tensor_view {  // non-owning
  void* data = nullptr;
  dtype type = dtype::f32;
  std::array<int64_t, 4> ne{0, 1, 1, 1};
  std::array<size_t, 4> nb{0, 0, 0, 0};

  /// View with ggml's contiguous strides (ggml_new_tensor). Returns a view with
  /// data == nullptr if the dtype is unknown, a dimension is negative, ne[0]
  /// is not a multiple of the block length, a stride or the total size
  /// nb[3]*ne[3] exceeds PTRDIFF_MAX, or the element count does not fit into
  /// int64_t (detail::element_counts_fit).
  static tensor_view contiguous(void* data, dtype type, std::array<int64_t, 4> ne) noexcept;

  /// ggml_is_contiguous (ggml_is_contiguous_m_n(t, 0, 4)): strides equal those
  /// of contiguous(); the stride of a dimension of size 1 does not matter, and
  /// nb[0] does not matter if ne[0] is exactly one block. False if the
  /// contiguous strides would overflow.
  [[nodiscard]] bool is_contiguous() const noexcept;
  /// Rows are dense in memory: nb[0] equals the block size (ne[0] elements
  /// back to back); the outer strides may be arbitrary.
  [[nodiscard]] bool has_dense_rows() const noexcept;
  /// Number of elements. Precondition: detail::element_counts_fit(ne); this
  /// holds for every view from contiguous() with data != nullptr and for
  /// tensor::view(). The ops check it before calling.
  [[nodiscard]] int64_t nelements() const noexcept { return ne[0] * ne[1] * ne[2] * ne[3]; }
  /// Number of rows, ne[1] * ne[2] * ne[3]. Same precondition as nelements().
  [[nodiscard]] int64_t nrows() const noexcept { return ne[1] * ne[2] * ne[3]; }
  /// Address of row (i1, i2, i3); no bounds check.
  [[nodiscard]] std::byte* row(int64_t i1, int64_t i2 = 0, int64_t i3 = 0) const noexcept;
  /// Address of the flattened row r (r = i1 + ne1*(i2 + ne2*i3)); no bounds check.
  [[nodiscard]] std::byte* flat_row(int64_t r) const noexcept;
};

/// A named tensor placed at a fixed offset inside a buffer. The buffer must
/// outlive the tensor.
class BABE_KV_EXPORT tensor {
 public:
  /// Throws error(invalid_arg) for an unknown dtype, a negative dimension,
  /// ne[0] not a multiple of the block length, a shape whose strides or size
  /// overflow (see tensor_view::contiguous), or if the tensor does not fit
  /// into [offset, buf.size()).
  tensor(std::string name, dtype type, std::array<int64_t, 4> ne, buffer& buf, size_t offset);

  [[nodiscard]] tensor_view view() const noexcept { return view_; }
  /// View of stream s (slice s of ne[2], so ne[2] == 1 in the result). For
  /// s >= ne[2] the result has data == nullptr.
  [[nodiscard]] tensor_view stream(uint32_t s) const noexcept;
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] size_t offset() const noexcept { return offset_; }
  [[nodiscard]] dtype type() const noexcept { return view_.type; }
  [[nodiscard]] const std::array<int64_t, 4>& ne() const noexcept { return view_.ne; }

 private:
  std::string name_;
  tensor_view view_;
  size_t offset_;
  size_t bytes_;
};

}  // namespace babe::kv
