// Data movement ops (docs/plan.md 4.2). Every op validates first and writes
// afterwards, so a false return leaves dst untouched. Element loads and stores
// go through memcpy: user views need not be naturally aligned.
#include <babe_kv/fp16.hpp>
#include <babe_kv/ops.hpp>
#include <babe_kv/q8_0.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>

namespace babe::kv::ops {

namespace {

bool valid_shape(const tensor_view& v) noexcept {
  const dtype_traits* tr = find_traits(v.type);
  // element_counts_fit also rejects negative dimensions and makes nrows()
  // and nelements() well defined.
  return tr != nullptr && v.data != nullptr && detail::element_counts_fit(v.ne) &&
         v.ne[0] % tr->block_elems == 0;
}

bool is_float_type(dtype t) noexcept {
  return t == dtype::f32 || t == dtype::f16;
}

float load_elem(const std::byte* p, dtype t) noexcept {
  if (t == dtype::f32) {
    float f = 0.0f;
    std::memcpy(&f, p, sizeof f);
    return f;
  }
  uint16_t h = 0;
  std::memcpy(&h, p, sizeof h);
  return fp16_to_fp32(h);
}

void store_elem(std::byte* p, dtype t, float f) noexcept {
  if (t == dtype::f32) {
    std::memcpy(p, &f, sizeof f);
    return;
  }
  const uint16_t h = fp32_to_fp16(f);
  std::memcpy(p, &h, sizeof h);
}

// Load n (dense) elements of a f32|f16 row into floats.
void load_float_row(const std::byte* src, dtype st, float* dst, int64_t n) noexcept {
  if (st == dtype::f32) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    dst[i] = load_elem(src + static_cast<size_t>(i) * sizeof(uint16_t), dtype::f16);
  }
}

// Convert one dense row of n elements from st (f32|f16) to dt (f32|f16|q8_0).
void convert_row(const std::byte* src, dtype st, std::byte* dst, dtype dt, int64_t n) noexcept {
  if (st == dt) {
    std::memcpy(dst, src, try_row_bytes(st, n).value_or(0));
    return;
  }
  const size_t ss = st == dtype::f32 ? sizeof(float) : sizeof(uint16_t);
  if (dt == dtype::f32 || dt == dtype::f16) {
    const size_t ds = dt == dtype::f32 ? sizeof(float) : sizeof(uint16_t);
    for (int64_t i = 0; i < n; ++i) {
      const auto k = static_cast<size_t>(i);
      store_elem(dst + k * ds, dt, load_elem(src + k * ss, st));
    }
    return;
  }
  // q8_0: one block at a time through a local, aligned block.
  float tmp[qk8_0];
  block_q8_0 blk{};
  for (int64_t b = 0; b < n / qk8_0; ++b) {
    load_float_row(src + static_cast<size_t>(b * qk8_0) * ss, st, tmp, qk8_0);
    quantize_row_q8_0(tmp, &blk, qk8_0);
    std::memcpy(dst + static_cast<size_t>(b) * sizeof(block_q8_0), &blk, sizeof(block_q8_0));
  }
}

// Dequantize/convert one dense row of n elements of any dtype into floats.
void row_to_f32(const std::byte* src, dtype st, float* dst, int64_t n) noexcept {
  if (st != dtype::q8_0) {
    load_float_row(src, st, dst, n);
    return;
  }
  block_q8_0 blk{};
  for (int64_t b = 0; b < n / qk8_0; ++b) {
    std::memcpy(&blk, src + static_cast<size_t>(b) * sizeof(block_q8_0), sizeof(block_q8_0));
    dequantize_row_q8_0(&blk, dst + b * qk8_0, qk8_0);
  }
}

}  // namespace

bool set_rows(tensor_view dst, const tensor_view& src,
              std::span<const uint32_t> dst_rows) noexcept {
  if (!valid_shape(dst) || !valid_shape(src) || !is_float_type(src.type) || !src.has_dense_rows() ||
      !dst.has_dense_rows() || src.ne[0] != dst.ne[0] ||
      static_cast<uint64_t>(src.nrows()) != dst_rows.size()) {
    return false;
  }
  const int64_t n_dst_rows = dst.nrows();
  for (const uint32_t r : dst_rows) {
    if (static_cast<int64_t>(r) >= n_dst_rows) {
      return false;
    }
  }
  for (size_t i = 0; i < dst_rows.size(); ++i) {
    convert_row(src.flat_row(static_cast<int64_t>(i)), src.type, dst.flat_row(dst_rows[i]),
                dst.type, src.ne[0]);
  }
  return true;
}

bool set_cols(tensor_view dst_vtrans, const tensor_view& src,
              std::span<const uint32_t> dst_cells) noexcept {
  const tensor_view& d = dst_vtrans;
  if (!valid_shape(d) || !valid_shape(src) || !is_float_type(src.type) || !is_float_type(d.type) ||
      !src.has_dense_rows() || src.ne[0] != d.ne[1] ||
      static_cast<uint64_t>(src.nrows()) != dst_cells.size()) {
    return false;
  }
  const int64_t kv_size = d.ne[0];
  // kv_size * ne2 * ne3 need not be covered by element_counts_fit if ne[1] == 0.
  constexpr auto lim = static_cast<size_t>(std::numeric_limits<int64_t>::max());
  size_t n_cells_u = 0;
  if (!detail::checked_mul(static_cast<size_t>(kv_size), static_cast<size_t>(d.ne[2]), n_cells_u,
                           lim) ||
      !detail::checked_mul(n_cells_u, static_cast<size_t>(d.ne[3]), n_cells_u, lim)) {
    return false;
  }
  const auto n_cells = static_cast<int64_t>(n_cells_u);
  for (const uint32_t c : dst_cells) {
    if (static_cast<int64_t>(c) >= n_cells) {
      return false;
    }
  }
  const size_t ss = src.type == dtype::f32 ? sizeof(float) : sizeof(uint16_t);
  // Element j of the cells of a block of tokens lies in one dst row (stride
  // nb[1] between rows): write dimension by dimension over a block of
  // tokens, so that consecutive slot cells give consecutive stores, instead
  // of one row-strided store per element. The block keeps its source rows
  // in the cache.
  constexpr size_t block = 64;
  std::array<std::byte*, block> base{};
  std::array<const std::byte*, block> srow{};
  for (size_t i0 = 0; i0 < dst_cells.size(); i0 += block) {
    const size_t nb = std::min(block, dst_cells.size() - i0);
    for (size_t k = 0; k < nb; ++k) {
      const int64_t g = dst_cells[i0 + k];
      const int64_t c = g % kv_size;
      const int64_t s = g / kv_size;
      base[k] = static_cast<std::byte*>(d.data) + static_cast<size_t>(c) * d.nb[0] +
                static_cast<size_t>(s % d.ne[2]) * d.nb[2] +
                static_cast<size_t>(s / d.ne[2]) * d.nb[3];
      srow[k] = src.flat_row(static_cast<int64_t>(i0 + k));
    }
    for (int64_t j = 0; j < src.ne[0]; ++j) {
      const size_t dof = static_cast<size_t>(j) * d.nb[1];
      const size_t sof = static_cast<size_t>(j) * ss;
      for (size_t k = 0; k < nb; ++k) {
        store_elem(base[k] + dof, d.type, load_elem(srow[k] + sof, src.type));
      }
    }
  }
  return true;
}

bool get_rows_f32(const tensor_view& src, std::span<const uint32_t> rows, float* dst) noexcept {
  if (!valid_shape(src) || !src.has_dense_rows() || (dst == nullptr && !rows.empty())) {
    return false;
  }
  const int64_t n_rows = src.nrows();
  for (const uint32_t r : rows) {
    if (static_cast<int64_t>(r) >= n_rows) {
      return false;
    }
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    row_to_f32(src.flat_row(rows[i]), src.type, dst + static_cast<int64_t>(i) * src.ne[0],
               src.ne[0]);
  }
  return true;
}

bool copy_stream(tensor_view dst, const tensor_view& src) noexcept {
  if (!valid_shape(dst) || !valid_shape(src) || dst.type != src.type || dst.ne != src.ne ||
      !dst.has_dense_rows() || !src.has_dense_rows()) {
    return false;
  }
  if (dst.is_contiguous() && src.is_contiguous()) {
    const size_t n =
        try_row_bytes(src.type, src.ne[0]).value_or(0) * static_cast<size_t>(src.nrows());
    std::memmove(dst.data, src.data, n);
    return true;
  }
  const size_t rb = try_row_bytes(src.type, src.ne[0]).value_or(0);
  for (int64_t r = 0; r < src.nrows(); ++r) {
    std::memmove(dst.flat_row(r), src.flat_row(r), rb);
  }
  return true;
}

}  // namespace babe::kv::ops
