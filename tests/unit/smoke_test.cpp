// M0 smoke test: proves that the build, GoogleTest and CTest are wired up and
// that both the C++20 and the C11 toolchain work. Replaced by real unit tests
// from M1 on (docs/plan.md section 15).

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

static_assert(__cplusplus >= 202002L, "babe_kv requires C++20");

extern "C" int babe_kv_smoke_c11_version(void);

namespace {

constexpr int sum(std::span<const int> values) noexcept {
  int total = 0;
  for (const int v : values) {
    total += v;
  }
  return total;
}

TEST(Smoke, CxxStandardIsAtLeast20) {
  constexpr std::array<int, 4> values{1, 2, 3, 4};
  static_assert(sum(values) == 10);
  EXPECT_EQ(sum(values), 10);
}

TEST(Smoke, C11TranslationUnitLinks) {
  EXPECT_GE(babe_kv_smoke_c11_version(), 2011);
}

TEST(Smoke, ProjectVersionIsPassedThrough) {
  constexpr std::string_view version{BABE_KV_TEST_PROJECT_VERSION};
  EXPECT_FALSE(version.empty());
  EXPECT_NE(version.find('.'), std::string_view::npos);
}

}  // namespace
