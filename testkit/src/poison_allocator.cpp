#include <babe_kv/error.hpp>
#include <babe_kv_testkit/poison_allocator.hpp>

#include <cmath>
#include <cstring>
#include <string>

namespace babe::kv::testkit {

poison_allocator::poison_allocator(uint8_t fill, allocator_i& upstream) noexcept
    : fill_(fill), upstream_(&upstream) {}

void* poison_allocator::allocate(size_t bytes, size_t align) {
  {
    const std::lock_guard<std::mutex> lock(mu_);
    if (remaining_ok_ == 0 || bytes > max_request_) {
      ++n_failed_;
      throw error(errc::oom, "poison_allocator: injected out-of-memory for " +
                                 std::to_string(bytes) + " bytes");
    }
    if (remaining_ok_ != std::numeric_limits<size_t>::max()) {
      --remaining_ok_;
    }
  }
  void* p = upstream_->allocate(bytes, align);
  if (bytes != 0) {
    std::memset(p, fill_, bytes);
  }
  const std::lock_guard<std::mutex> lock(mu_);
  ++n_alloc_;
  live_ += bytes;
  peak_ = live_ > peak_ ? live_ : peak_;
  return p;
}

void poison_allocator::release(void* p, size_t bytes) noexcept {
  if (p == nullptr) {
    return;
  }
  upstream_->release(p, bytes);
  const std::lock_guard<std::mutex> lock(mu_);
  ++n_release_;
  live_ -= bytes;
}

void poison_allocator::discard(void* p, size_t bytes) noexcept {
  allocator_i::discard(p, bytes);  // must read as zero afterwards
  const std::lock_guard<std::mutex> lock(mu_);
  ++n_discard_;
}

void poison_allocator::fail_after(size_t n) noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  remaining_ok_ = n;
}

void poison_allocator::fail_above(size_t bytes) noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  max_request_ = bytes;
}

void poison_allocator::reset_failures() noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  remaining_ok_ = std::numeric_limits<size_t>::max();
  max_request_ = std::numeric_limits<size_t>::max();
}

size_t poison_allocator::n_allocations() const noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  return n_alloc_;
}

size_t poison_allocator::n_releases() const noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  return n_release_;
}

size_t poison_allocator::n_failed() const noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  return n_failed_;
}

size_t poison_allocator::n_discards() const noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  return n_discard_;
}

size_t poison_allocator::live_bytes() const noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  return live_;
}

size_t poison_allocator::peak_bytes() const noexcept {
  const std::lock_guard<std::mutex> lock(mu_);
  return peak_;
}

size_t poison_allocator::count_fill(const void* p, size_t bytes, uint8_t fill) noexcept {
  const auto* b = static_cast<const uint8_t*>(p);
  size_t n = 0;
  for (size_t i = 0; i < bytes; ++i) {
    n += b[i] == fill ? 1U : 0U;
  }
  return n;
}

size_t poison_allocator::count_nan_f32(const float* p, size_t n) noexcept {
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) {
    c += std::isnan(p[i]) ? 1U : 0U;
  }
  return c;
}

}  // namespace babe::kv::testkit
