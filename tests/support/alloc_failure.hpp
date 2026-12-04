// Allocation failure injection for the out-of-memory tests. An executable
// that compiles alloc_failure.cpp replaces the global operator new: on
// request, the n-th next allocation (of the executable and of the libraries
// it loads) throws std::bad_alloc. Only one such executable per test binary;
// it must not be linked into a library.
#pragma once

#include <cstdint>

namespace babe::kv::test {

/// Arms the injection: the n-th next allocation fails (n = 0: the next one);
/// n < 0 disarms it.
void fail_allocation_in(int64_t n) noexcept;
/// Number of allocations failed by the injection since the program started.
[[nodiscard]] int64_t failed_allocations() noexcept;

/// Arms the injection for its lifetime and tells whether it fired.
class alloc_failure_scope {
 public:
  explicit alloc_failure_scope(int64_t n) noexcept : before_(failed_allocations()) {
    fail_allocation_in(n);
  }
  ~alloc_failure_scope() { fail_allocation_in(-1); }
  alloc_failure_scope(const alloc_failure_scope&) = delete;
  alloc_failure_scope& operator=(const alloc_failure_scope&) = delete;
  alloc_failure_scope(alloc_failure_scope&&) = delete;
  alloc_failure_scope& operator=(alloc_failure_scope&&) = delete;

  /// true once an allocation failed in this scope.
  [[nodiscard]] bool fired() const noexcept { return failed_allocations() != before_; }

 private:
  int64_t before_;
};

}  // namespace babe::kv::test
