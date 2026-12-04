// Minimal module built with babe_kv_add_plugin() (tests/plugin/CMakeLists.txt).
// It is not a real v1 plugin: the entry point only has the exported name and
// returns no plugins. The body uses enough C++ (std::vector, integer
// arithmetic) that sanitizer builds instrument it, so linking the module
// exercises the sanitizer runtime symbols.
#include <cstdint>
#include <numeric>
#include <vector>

namespace {

// Not exported (hidden visibility + version script).
std::uint32_t smoke_count(std::uint32_t seed) {
  std::vector<std::uint32_t> v(8);
  std::iota(v.begin(), v.end(), seed);
  std::uint32_t acc = 0;
  for (const std::uint32_t x : v) {
    acc += x * 3U;
  }
  return acc;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) const void* const* babe_kv_plugin_entry_v1(
    const void* /*host*/, std::uint32_t* n) {
  if (n != nullptr) {
    *n = smoke_count(1) == 108U ? 0U : 1U;  // 3 * (1 + ... + 8) = 108
  }
  return nullptr;
}
