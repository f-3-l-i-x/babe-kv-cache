// Deterministic random numbers for the testkit (docs/plan.md 13.1).
//
// The standard distributions are implementation-defined, so a seed would give
// different op sequences with libstdc++ and libc++. rng uses splitmix64 and
// integer-only helpers: the same seed gives the same sequence everywhere.
#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace babe::kv::testkit {

/// splitmix64 step (also used to derive independent seeds).
constexpr uint64_t mix64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

/// FNV-1a of a string (seed salt per property test).
constexpr uint64_t hash_name(std::string_view s) noexcept {
  uint64_t h = 0xCBF29CE484222325ULL;
  for (const char c : s) {
    h ^= static_cast<uint8_t>(c);
    h *= 0x100000001B3ULL;
  }
  return h;
}

class rng {
 public:
  explicit rng(uint64_t seed) noexcept : state_(seed) {}

  uint64_t next() noexcept {
    state_ += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  /// Uniform in [0, n); 0 for n == 0.
  uint32_t below(uint32_t n) noexcept { return n == 0 ? 0 : static_cast<uint32_t>(next() % n); }
  /// Uniform in [lo, hi] (inclusive); lo for hi <= lo.
  int32_t range(int32_t lo, int32_t hi) noexcept {
    if (hi <= lo) {
      return lo;
    }
    const auto span = static_cast<uint64_t>(static_cast<int64_t>(hi) - lo + 1);
    return static_cast<int32_t>(lo + static_cast<int64_t>(next() % span));
  }
  /// true with probability pct / 100.
  bool percent(uint32_t pct) noexcept { return below(100) < pct; }
  /// Index drawn with the given weights (all zero -> 0).
  size_t weighted(std::span<const uint32_t> weights) noexcept {
    uint64_t total = 0;
    for (const uint32_t w : weights) {
      total += w;
    }
    if (total == 0) {
      return 0;
    }
    uint64_t r = next() % total;
    for (size_t i = 0; i < weights.size(); ++i) {
      if (r < weights[i]) {
        return i;
      }
      r -= weights[i];
    }
    return weights.size() - 1;
  }

 private:
  uint64_t state_;
};

}  // namespace babe::kv::testkit
