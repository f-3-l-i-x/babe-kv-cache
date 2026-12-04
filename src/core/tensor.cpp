#include <babe_kv/error.hpp>
#include <babe_kv/tensor.hpp>

#include <string>
#include <utility>

namespace babe::kv {

namespace {

// ggml's contiguous strides of ne (ne[0] a multiple of the block length,
// all ne >= 0) and the total size nb[3]*ne[3]. Returns false if a stride or
// the total exceeds PTRDIFF_MAX.
bool contiguous_layout(const dtype_traits& tr, const std::array<int64_t, 4>& ne,
                       std::array<size_t, 4>& nb, size_t& total) noexcept {
  nb[0] = tr.block_bytes;
  return detail::checked_mul(nb[0], static_cast<size_t>(ne[0] / tr.block_elems), nb[1]) &&
         detail::checked_mul(nb[1], static_cast<size_t>(ne[1]), nb[2]) &&
         detail::checked_mul(nb[2], static_cast<size_t>(ne[2]), nb[3]) &&
         detail::checked_mul(nb[3], static_cast<size_t>(ne[3]), total);
}

}  // namespace

tensor_view tensor_view::contiguous(void* data, dtype type, std::array<int64_t, 4> ne) noexcept {
  tensor_view v;
  v.type = type;
  v.ne = ne;
  const dtype_traits* tr = find_traits(type);
  if (tr == nullptr || !detail::element_counts_fit(ne) || ne[0] % tr->block_elems != 0) {
    return v;  // data == nullptr
  }
  std::array<size_t, 4> nb{};
  size_t total = 0;
  if (!contiguous_layout(*tr, ne, nb, total)) {
    return v;  // data == nullptr, nb all zero
  }
  v.data = data;
  v.nb = nb;
  return v;
}

bool tensor_view::is_contiguous() const noexcept {
  const dtype_traits* tr = find_traits(type);
  if (tr == nullptr || !detail::element_counts_fit(ne) || ne[0] % tr->block_elems != 0) {
    return false;
  }
  std::array<size_t, 4> n{};
  size_t total = 0;
  if (!contiguous_layout(*tr, ne, n, total)) {
    return false;
  }
  // Like ggml_is_contiguous_m_n(t, 0, 4) (ggml/src/ggml.c:1506-1524): nb[0]
  // is irrelevant for a row of exactly one block, and strides of dimensions
  // of size 1 do not matter.
  return (ne[0] == static_cast<int64_t>(tr->block_elems) || nb[0] == n[0]) &&
         (ne[1] == 1 || nb[1] == n[1]) && (ne[2] == 1 || nb[2] == n[2]) &&
         (ne[3] == 1 || nb[3] == n[3]);
}

bool tensor_view::has_dense_rows() const noexcept {
  const dtype_traits* tr = find_traits(type);
  return tr != nullptr && ne[0] % tr->block_elems == 0 && nb[0] == tr->block_bytes;
}

std::byte* tensor_view::row(int64_t i1, int64_t i2, int64_t i3) const noexcept {
  return static_cast<std::byte*>(data) + static_cast<size_t>(i1) * nb[1] +
         static_cast<size_t>(i2) * nb[2] + static_cast<size_t>(i3) * nb[3];
}

std::byte* tensor_view::flat_row(int64_t r) const noexcept {
  const int64_t i1 = r % ne[1];
  const int64_t i23 = r / ne[1];
  return row(i1, i23 % ne[2], i23 / ne[2]);
}

tensor::tensor(std::string name, dtype type, std::array<int64_t, 4> ne, buffer& buf, size_t offset)
    : name_(std::move(name)), offset_(offset), bytes_(0) {
  const dtype_traits& tr = traits(type);
  for (const int64_t n : ne) {
    if (n < 0) {
      throw error(errc::invalid_arg, "tensor '" + name_ + "': negative dimension");
    }
  }
  if (ne[0] % tr.block_elems != 0) {
    throw error(errc::invalid_arg, "tensor '" + name_ + "': ne[0] = " + std::to_string(ne[0]) +
                                       " is not a multiple of the " + tr.name + " block size " +
                                       std::to_string(tr.block_elems));
  }
  if (!detail::element_counts_fit(ne)) {
    throw error(errc::invalid_arg, "tensor '" + name_ + "': element count overflows int64");
  }
  view_.type = type;
  view_.ne = ne;
  if (!contiguous_layout(tr, ne, view_.nb, bytes_)) {
    throw error(errc::invalid_arg,
                "tensor '" + name_ + "': size exceeds the maximum object size (PTRDIFF_MAX)");
  }
  if (offset > buf.size() || bytes_ > buf.size() - offset) {
    throw error(errc::invalid_arg, "tensor '" + name_ + "' (" + std::to_string(bytes_) +
                                       " bytes at offset " + std::to_string(offset) +
                                       ") does not fit into a buffer of " +
                                       std::to_string(buf.size()) + " bytes");
  }
  view_.data = buf.data() + offset;
}

tensor_view tensor::stream(uint32_t s) const noexcept {
  tensor_view v = view_;
  if (static_cast<int64_t>(s) >= view_.ne[2] || view_.ne[3] != 1) {
    v.data = nullptr;
    return v;
  }
  v.data = static_cast<std::byte*>(view_.data) + static_cast<size_t>(s) * view_.nb[2];
  v.ne[2] = 1;
  return v;
}

}  // namespace babe::kv
