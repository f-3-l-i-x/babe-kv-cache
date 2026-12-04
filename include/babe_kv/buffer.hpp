// Owning byte buffer on top of an allocator_i (docs/plan.md 4.2).
#pragma once

#include <babe_kv/allocator.hpp>
#include <babe_kv/export.h>

#include <cstddef>

namespace babe::kv {

/// How a new buffer is initialised.
enum class buffer_init {
  zero,          // guaranteed zero (memset unless the allocator returns zeroed memory)
  as_allocated,  // keep whatever the allocator returned (poison tests, M4)
};

class BABE_KV_EXPORT buffer {
 public:
  /// Allocates `bytes` bytes, 64-byte aligned. The allocator must outlive the
  /// buffer. Throws error(oom) on allocation failure.
  buffer(size_t bytes, allocator_i& alloc, buffer_init init = buffer_init::zero);
  ~buffer();

  buffer(const buffer&) = delete;
  buffer& operator=(const buffer&) = delete;
  buffer(buffer&& other) noexcept;
  buffer& operator=(buffer&& other) noexcept;

  [[nodiscard]] std::byte* data() noexcept { return data_; }
  [[nodiscard]] const std::byte* data() const noexcept { return data_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] allocator_i& allocator() const noexcept { return *alloc_; }

  /// Zero all bytes through allocator_i::discard (clear(true)).
  void zero() noexcept;

 private:
  void reset() noexcept;

  std::byte* data_ = nullptr;
  size_t size_ = 0;
  allocator_i* alloc_ = nullptr;
};

}  // namespace babe::kv
