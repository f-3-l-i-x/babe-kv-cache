// Internal: 64-bit hash for state_digest (not a stable format; only compared
// within one process).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace babe::kv::detail {

class digest_hasher {
 public:
  void u64(uint64_t v) noexcept { h_ = mix(h_ ^ v); }
  void u32(uint32_t v) noexcept { u64(v); }
  void i32(int32_t v) noexcept { u64(static_cast<uint64_t>(static_cast<uint32_t>(v))); }
  /// Bytes in 8-byte words (tail zero-padded), length included.
  void bytes(const void* p, size_t n) noexcept {
    const auto* b = static_cast<const unsigned char*>(p);
    u64(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w = 0;
      std::memcpy(&w, b + i, 8);
      h_ = (h_ ^ w) * k_prime;  // cheap inner loop, mixed at the end
    }
    if (i < n) {
      uint64_t w = 0;
      std::memcpy(&w, b + i, n - i);
      h_ = (h_ ^ w) * k_prime;
    }
    h_ = mix(h_);
  }
  [[nodiscard]] uint64_t value() const noexcept { return mix(h_); }

 private:
  static constexpr uint64_t k_prime = 0x100000001b3ULL;
  // splitmix64 finalizer
  static uint64_t mix(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
  }
  uint64_t h_ = 0xcbf29ce484222325ULL;
};

}  // namespace babe::kv::detail
