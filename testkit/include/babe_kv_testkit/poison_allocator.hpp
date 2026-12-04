// poison_allocator: an allocator_i that hands out poisoned memory and can
// inject out-of-memory failures (docs/plan.md 13.1, 13.7).
//
// Fresh memory is filled with a byte pattern; the default 0xFF reads as NaN
// in f32 (0xFFFFFFFF), f16 (0xFFFF) and as the f16 scale of a q8_0 block, so
// any read of a never-written cell turns an unmasked attention result into
// NaN. returns_zeroed() is false, so a buffer created with
// buffer_init::zero (every cache buffer) must memset it: a cache built on a
// poison_allocator that still shows poison bytes did not honour
// returns_zeroed. buffer_init::as_allocated keeps the poison (NaN tests).
// discard() zeroes like the default (clear(true) must read as zero).
//
// OOM injection: fail_after(n) lets the next n allocations succeed and makes
// the following ones throw error(oom); fail_above(bytes) rejects single
// requests larger than `bytes`. Counters track live allocations, so tests can
// assert that a failed construction leaked nothing.
#pragma once

#include <babe_kv/allocator.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>

namespace babe::kv::testkit {

class poison_allocator final : public allocator_i {
 public:
  static constexpr uint8_t nan_fill = 0xFF;

  explicit poison_allocator(uint8_t fill = nan_fill,
                            allocator_i& upstream = default_allocator()) noexcept;

  void* allocate(size_t bytes, size_t align) override;
  void release(void* p, size_t bytes) noexcept override;
  [[nodiscard]] bool returns_zeroed() const noexcept override { return false; }
  void discard(void* p, size_t bytes) noexcept override;

  /// The next n allocations succeed, then every allocation throws error(oom).
  void fail_after(size_t n) noexcept;
  /// Single requests larger than `bytes` throw error(oom).
  void fail_above(size_t bytes) noexcept;
  /// No injected failures.
  void reset_failures() noexcept;

  [[nodiscard]] uint8_t fill() const noexcept { return fill_; }
  [[nodiscard]] size_t n_allocations() const noexcept;
  [[nodiscard]] size_t n_releases() const noexcept;
  [[nodiscard]] size_t n_failed() const noexcept;
  [[nodiscard]] size_t n_discards() const noexcept;
  [[nodiscard]] size_t live_bytes() const noexcept;
  [[nodiscard]] size_t peak_bytes() const noexcept;

  /// Number of bytes in [p, p + bytes) that still hold the fill pattern.
  [[nodiscard]] static size_t count_fill(const void* p, size_t bytes, uint8_t fill) noexcept;
  /// Number of f32 NaNs in n floats.
  [[nodiscard]] static size_t count_nan_f32(const float* p, size_t n) noexcept;

 private:
  uint8_t fill_;
  allocator_i* upstream_;
  mutable std::mutex mu_;
  size_t remaining_ok_ = std::numeric_limits<size_t>::max();
  size_t max_request_ = std::numeric_limits<size_t>::max();
  size_t n_alloc_ = 0;
  size_t n_release_ = 0;
  size_t n_failed_ = 0;
  size_t n_discard_ = 0;
  size_t live_ = 0;
  size_t peak_ = 0;
};

}  // namespace babe::kv::testkit
