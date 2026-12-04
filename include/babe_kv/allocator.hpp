// Host memory allocators for cache buffers (docs/plan.md 4.2).
//
// Cache buffers must be zero when created: masked cells get weight 0 in the
// attention and 0 * NaN = NaN, so stale or uninitialised bytes would leak into
// results. An allocator that hands out zeroed memory reports returns_zeroed()
// and saves the buffer its memset.
#pragma once

#include <babe_kv/export.h>

#include <cstddef>

namespace babe::kv {

class BABE_KV_EXPORT allocator_i {
 public:
  allocator_i() = default;
  allocator_i(const allocator_i&) = delete;
  allocator_i& operator=(const allocator_i&) = delete;
  virtual ~allocator_i();

  /// Allocate `bytes` bytes aligned to `align` (a power of two, at most
  /// max_alignment). Never returns nullptr: failure throws error(oom), a bad
  /// alignment error(invalid_arg).
  /// A zero-byte request returns a valid, unique pointer.
  virtual void* allocate(size_t bytes, size_t align) = 0;
  /// Release memory from allocate(); `bytes` must be the requested size.
  virtual void release(void* p, size_t bytes) noexcept = 0;
  /// true if allocate() always returns zero-filled memory.
  [[nodiscard]] virtual bool returns_zeroed() const noexcept = 0;
  /// Make [p, p+bytes) read as zero again. The default is a memset; the mmap
  /// allocator returns whole pages to the OS (madvise MADV_DONTNEED).
  virtual void discard(void* p, size_t bytes) noexcept;
};

/// Process-wide heap allocator: at least 64-byte aligned, zero-filled
/// (calloc-like), returns_zeroed() == true. Thread-safe.
BABE_KV_EXPORT allocator_i& default_allocator() noexcept;

/// Process-wide anonymous-mmap allocator (MAP_PRIVATE | MAP_ANONYMOUS |
/// MAP_NORESERVE): pages are only backed on first write, so large caches cost
/// no RSS until used. returns_zeroed() == true; discard() uses
/// madvise(MADV_DONTNEED) for whole pages. Thread-safe.
BABE_KV_EXPORT allocator_i& lazy_mmap_allocator() noexcept;

/// Minimum alignment of every babe_kv buffer.
inline constexpr size_t buffer_alignment = 64;

/// Largest alignment allocate() accepts (1 GiB). Larger powers of two are
/// rejected with error(invalid_arg) before any size arithmetic, which keeps
/// the over-allocation of the aligned allocators free of wrap-around.
inline constexpr size_t max_alignment = size_t{1} << 30;

}  // namespace babe::kv
