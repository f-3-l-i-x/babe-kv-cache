#include <babe_kv/buffer.hpp>

#include <cstring>
#include <utility>

namespace babe::kv {

buffer::buffer(size_t bytes, allocator_i& alloc, buffer_init init)
    : data_(static_cast<std::byte*>(alloc.allocate(bytes, buffer_alignment))),
      size_(bytes),
      alloc_(&alloc) {
  if (init == buffer_init::zero && !alloc.returns_zeroed() && size_ != 0) {
    std::memset(data_, 0, size_);
  }
}

buffer::~buffer() {
  reset();
}

buffer::buffer(buffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      alloc_(std::exchange(other.alloc_, nullptr)) {}

buffer& buffer::operator=(buffer&& other) noexcept {
  if (this != &other) {
    reset();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    alloc_ = std::exchange(other.alloc_, nullptr);
  }
  return *this;
}

void buffer::zero() noexcept {
  if (data_ != nullptr && size_ != 0) {
    alloc_->discard(data_, size_);
  }
}

void buffer::reset() noexcept {
  if (data_ != nullptr) {
    alloc_->release(data_, size_);
  }
  data_ = nullptr;
  size_ = 0;
  alloc_ = nullptr;
}

}  // namespace babe::kv
