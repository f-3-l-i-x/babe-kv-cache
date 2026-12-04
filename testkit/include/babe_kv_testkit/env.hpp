// Environment knobs of the property tests (docs/plan.md 13.1).
//
//   BABE_KV_PROP_ITERS  cases per property test (CI 200, nightly 20 000)
//   BABE_KV_SEED        base seed (decimal or 0x hex); case i uses seed + i
//
// A failing case prints its seed; BABE_KV_SEED=<case seed>
// BABE_KV_PROP_ITERS=1 reruns exactly that case.
#pragma once

#include <cstdint>
#include <string>

namespace babe::kv::testkit {

/// Default base seed when BABE_KV_SEED is not set (fixed: runs are
/// reproducible by default).
inline constexpr uint64_t default_seed = 0xBABE'0004'2024'0001ULL;

/// Default number of cases when BABE_KV_PROP_ITERS is not set.
inline constexpr uint32_t default_iters = 200;

/// BABE_KV_SEED, or default_seed. A malformed value is ignored (default).
[[nodiscard]] uint64_t env_seed();

/// BABE_KV_PROP_ITERS (clamped to >= 1), or `def`.
[[nodiscard]] uint32_t env_iters(uint32_t def = default_iters);

/// "BABE_KV_SEED=0x... BABE_KV_PROP_ITERS=..." for messages.
[[nodiscard]] std::string env_description();

/// Formats a seed as 0x-prefixed hex.
[[nodiscard]] std::string hex(uint64_t v);

}  // namespace babe::kv::testkit
