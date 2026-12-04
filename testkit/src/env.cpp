#include <babe_kv_testkit/env.hpp>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace babe::kv::testkit {

namespace {

bool parse_u64(const char* s, uint64_t& out) {
  if (s == nullptr || *s == '\0') {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 0);  // decimal, 0x hex or 0 octal
  if (errno != 0 || end == s || *end != '\0') {
    return false;
  }
  out = static_cast<uint64_t>(v);
  return true;
}

}  // namespace

uint64_t env_seed() {
  uint64_t v = 0;
  return parse_u64(std::getenv("BABE_KV_SEED"), v) ? v : default_seed;
}

uint32_t env_iters(uint32_t def) {
  uint64_t v = 0;
  if (!parse_u64(std::getenv("BABE_KV_PROP_ITERS"), v)) {
    return def;
  }
  if (v < 1) {
    return 1;
  }
  return v > 100'000'000ULL ? 100'000'000U : static_cast<uint32_t>(v);
}

std::string hex(uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
  return buf;
}

std::string env_description() {
  return "BABE_KV_SEED=" + hex(env_seed()) + " BABE_KV_PROP_ITERS=" + std::to_string(env_iters());
}

}  // namespace babe::kv::testkit
