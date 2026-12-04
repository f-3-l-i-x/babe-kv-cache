// Replaceable global operator new / delete with allocation failure injection
// (alloc_failure.hpp).
#include "alloc_failure.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace {

std::atomic<int64_t> g_fail_in{-1};  // -1: off; n: the n-th next allocation fails
std::atomic<int64_t> g_failed{0};

bool should_fail() noexcept {
  int64_t v = g_fail_in.load();
  while (v >= 0) {
    if (g_fail_in.compare_exchange_weak(v, v - 1)) {
      if (v == 0) {
        ++g_failed;
        return true;
      }
      return false;
    }
  }
  return false;
}

void* plain_alloc(std::size_t n) {
  if (should_fail()) {
    throw std::bad_alloc();
  }
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc): the replaceable operator new
  void* p = std::malloc(n == 0 ? 1 : n);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void* aligned_alloc_or_throw(std::size_t n, std::align_val_t a) {
  if (should_fail()) {
    throw std::bad_alloc();
  }
  const auto al = static_cast<std::size_t>(a);
  const std::size_t size = n == 0 ? al : (n + al - 1) / al * al;
  void* p = std::aligned_alloc(al, size);
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

}  // namespace

namespace babe::kv::test {

void fail_allocation_in(int64_t n) noexcept {
  g_fail_in = n < 0 ? -1 : n;
}

int64_t failed_allocations() noexcept {
  return g_failed.load();
}

}  // namespace babe::kv::test

// NOLINTBEGIN(cppcoreguidelines-no-malloc,misc-new-delete-overloads)
void* operator new(std::size_t n) {
  return plain_alloc(n);
}
void* operator new[](std::size_t n) {
  return plain_alloc(n);
}
void* operator new(std::size_t n, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return plain_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return plain_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new(std::size_t n, std::align_val_t a) {
  return aligned_alloc_or_throw(n, a);
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return aligned_alloc_or_throw(n, a);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return aligned_alloc_or_throw(n, a);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t& /*tag*/) noexcept {
  try {
    return aligned_alloc_or_throw(n, a);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept {
  std::free(p);
}
void operator delete[](void* p) noexcept {
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t /*n*/) noexcept {
  std::free(p);
}
void operator delete(void* p, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete(void* p, std::size_t /*n*/, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t /*n*/, std::align_val_t /*a*/) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t /*a*/, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t /*a*/, const std::nothrow_t& /*tag*/) noexcept {
  std::free(p);
}
// NOLINTEND(cppcoreguidelines-no-malloc,misc-new-delete-overloads)
