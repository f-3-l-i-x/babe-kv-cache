#include <babe_kv/allocator.hpp>
#include <babe_kv/error.hpp>

#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>

namespace babe::kv {

namespace {

bool is_pow2(size_t v) noexcept {
  return v != 0 && (v & (v - 1)) == 0;
}

size_t round_up(size_t v, size_t a) noexcept {
  return (v + a - 1) / a * a;
}

void check_align(size_t align) {
  if (!is_pow2(align)) {
    throw error(errc::invalid_arg,
                "allocator: alignment " + std::to_string(align) + " is not a power of two");
  }
  if (align > max_alignment) {
    throw error(errc::invalid_arg, "allocator: alignment " + std::to_string(align) +
                                       " exceeds the maximum " + std::to_string(max_alignment));
  }
}

// ---------------------------------------------------------------------------
// Heap allocator: aligned operator new + memset (calloc-like).
//
// The alignment is not passed to release(), but aligned operator delete must
// receive the same alignment (ASan checks it). Each block therefore carries a
// prefix of `align` bytes whose last size_t stores the alignment.
// ---------------------------------------------------------------------------
class heap_allocator final : public allocator_i {
 public:
  void* allocate(size_t bytes, size_t align) override {
    check_align(align);
    const size_t a = align < buffer_alignment ? buffer_alignment : align;
    // No object may exceed PTRDIFF_MAX; reject before rounding can overflow
    // (a <= max_alignment, so 2 * a cannot wrap).
    if (a > static_cast<size_t>(PTRDIFF_MAX) / 4 ||
        bytes > static_cast<size_t>(PTRDIFF_MAX) - 2 * a) {
      throw error(errc::oom,
                  "allocator: request of " + std::to_string(bytes) + " bytes is too large");
    }
    const size_t n = round_up(bytes, a);
    void* p = ::operator new(n + a, std::align_val_t{a}, std::nothrow);
    if (p == nullptr) {
      throw error(errc::oom,
                  "allocator: out of memory allocating " + std::to_string(bytes) + " bytes");
    }
    auto* user = static_cast<std::byte*>(p) + a;
    std::memcpy(user - sizeof(size_t), &a, sizeof(size_t));
    std::memset(user, 0, n);
    return user;
  }

  void release(void* p, size_t bytes) noexcept override {
    (void)bytes;
    if (p == nullptr) {
      return;
    }
    auto* user = static_cast<std::byte*>(p);
    size_t a = 0;
    std::memcpy(&a, user - sizeof(size_t), sizeof(size_t));
    ::operator delete(user - a, std::align_val_t{a});
  }

  [[nodiscard]] bool returns_zeroed() const noexcept override { return true; }
};

// ---------------------------------------------------------------------------
// Lazy anonymous mmap allocator.
// ---------------------------------------------------------------------------
size_t page_size() noexcept {
  static const size_t ps = [] {
    const long v = ::sysconf(_SC_PAGESIZE);
    return v > 0 ? static_cast<size_t>(v) : size_t{4096};
  }();
  return ps;
}

class mmap_allocator final : public allocator_i {
 public:
  void* allocate(size_t bytes, size_t align) override {
    check_align(align);
    const size_t ps = page_size();
    // Over-allocate if the alignment exceeds the page size, then trim.
    const size_t extra = align > ps ? align : 0;
    if (bytes > static_cast<size_t>(PTRDIFF_MAX) - extra - ps) {
      throw error(errc::oom, "lazy_mmap_allocator: request of " + std::to_string(bytes) +
                                 " bytes is too large");
    }
    const size_t len = bytes == 0 ? ps : round_up(bytes, ps);
    void* p = ::mmap(nullptr, len + extra, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {  // NOLINT(performance-no-int-to-ptr)
      throw error(errc::oom, "lazy_mmap_allocator: mmap of " + std::to_string(len) +
                                 " bytes failed: " + std::strerror(errno));
    }
    if (extra == 0) {
      return p;
    }
    auto* base = static_cast<std::byte*>(p);
    const auto addr = reinterpret_cast<uintptr_t>(base);
    const size_t head = round_up(addr, align) - addr;
    if (head > 0) {
      ::munmap(base, head);
    }
    const size_t tail = extra - head;
    if (tail > 0) {
      ::munmap(base + head + len, tail);
    }
    return base + head;
  }

  void release(void* p, size_t bytes) noexcept override {
    if (p == nullptr) {
      return;
    }
    const size_t ps = page_size();
    ::munmap(p, bytes == 0 ? ps : round_up(bytes, ps));
  }

  [[nodiscard]] bool returns_zeroed() const noexcept override { return true; }

  void discard(void* p, size_t bytes) noexcept override {
    if (p == nullptr || bytes == 0) {
      return;
    }
    // Whole pages go back to the OS (they read as zero afterwards); partial
    // pages at the edges are cleared explicitly.
    const size_t ps = page_size();
    auto* b = static_cast<std::byte*>(p);
    const auto addr = reinterpret_cast<uintptr_t>(b);
    const uintptr_t first = round_up(addr, ps);
    const uintptr_t last = (addr + bytes) / ps * ps;
    if (first >= last) {
      std::memset(b, 0, bytes);
      return;
    }
    std::memset(b, 0, first - addr);
    if (::madvise(b + (first - addr), last - first, MADV_DONTNEED) != 0) {
      std::memset(b + (first - addr), 0, last - first);
    }
    std::memset(b + (last - addr), 0, addr + bytes - last);
  }
};

}  // namespace

allocator_i::~allocator_i() = default;

void allocator_i::discard(void* p, size_t bytes) noexcept {
  if (p != nullptr && bytes != 0) {
    std::memset(p, 0, bytes);
  }
}

allocator_i& default_allocator() noexcept {
  static heap_allocator instance;
  return instance;
}

allocator_i& lazy_mmap_allocator() noexcept {
  static mmap_allocator instance;
  return instance;
}

}  // namespace babe::kv
