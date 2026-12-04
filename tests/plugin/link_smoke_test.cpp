// Loads the module built by babe_kv_add_plugin() (see CMakeLists.txt).
#include <gtest/gtest.h>

#include <dlfcn.h>

#include <bit>
#include <cstdint>

namespace {

using entry_fn = const void* const* (*)(const void*, std::uint32_t*);

TEST(PluginLinkSmoke, ModuleLinksLoadsAndRuns) {
  void* h = dlopen(BABE_KV_LINK_SMOKE_PLUGIN, RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(h, nullptr) << dlerror();
  void* sym = dlsym(h, "babe_kv_plugin_entry_v1");
  ASSERT_NE(sym, nullptr) << dlerror();
  static_assert(sizeof(entry_fn) == sizeof sym);
  const auto entry = std::bit_cast<entry_fn>(sym);
  std::uint32_t n = 99;
  EXPECT_EQ(entry(nullptr, &n), nullptr);
  EXPECT_EQ(n, 0u);
  EXPECT_EQ(dlclose(h), 0);
}

}  // namespace
