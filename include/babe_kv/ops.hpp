// Pure data movement plus type conversion on tensor views (docs/plan.md 4.2).
// No allocation, no exceptions. Every op validates all shapes and indices
// first; on a violation it returns false and leaves dst untouched.
//
// Rows are addressed flattened over ne[1..3]: row r is (i1, i2, i3) with
// r = i1 + ne1*(i2 + ne2*i3), using the view's byte strides. Source rows must
// be dense (nb[0] = element size); see tensor_view::has_dense_rows().
//
// Conversions: f32|f16 sources into f32, f16 (RNE) or q8_0 (exactly like
// quantize_row_q8_0_ref) destinations.
#pragma once

#include <babe_kv/export.h>
#include <babe_kv/tensor.hpp>

#include <cstdint>
#include <span>

namespace babe::kv::ops {

/// ggml_set_rows: dst row dst_rows[i] = convert(src row i) for every src row.
/// src.ne[0] == dst.ne[0]; src.nrows() == dst_rows.size(); dst_rows[i] <
/// dst.nrows(). Duplicate targets are allowed (last write wins).
[[nodiscard]] BABE_KV_EXPORT bool set_rows(tensor_view dst, const tensor_view& src,
                                           std::span<const uint32_t> dst_rows) noexcept;

/// Transposed V write: dst_vtrans has ne = {kv_size, n_embd, n_stream, 1};
/// element (dst_cells[i] % kv_size, j, dst_cells[i] / kv_size) = src(j, i).
/// src.ne[0] == dst.ne[1]; dst type f32|f16 (q8_0 cannot be transposed).
/// Duplicate targets are allowed (last write wins). src must not overlap dst,
/// and no two elements of dst may share memory; otherwise the result is
/// unspecified (the write order is not part of the contract).
[[nodiscard]] BABE_KV_EXPORT bool set_cols(tensor_view dst_vtrans, const tensor_view& src,
                                           std::span<const uint32_t> dst_cells) noexcept;

/// Gather rows of any dtype as f32: dst[i*ne0 + j] = src(j, rows[i]).
/// dst must hold rows.size() * src.ne[0] floats.
[[nodiscard]] BABE_KV_EXPORT bool get_rows_f32(const tensor_view& src,
                                               std::span<const uint32_t> rows, float* dst) noexcept;

/// Byte copy between two views of the same dtype and shape (e.g. one stream
/// into another). Both must have dense rows; the views must not overlap.
[[nodiscard]] BABE_KV_EXPORT bool copy_stream(tensor_view dst, const tensor_view& src) noexcept;

}  // namespace babe::kv::ops
