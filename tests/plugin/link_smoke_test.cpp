// Loads the module built by babe_kv_add_plugin() (see CMakeLists.txt).
#include <gtest/gtest.h>

#include <babe_kv/c/babe_kv_plugin.h>

#include <dlfcn.h>

#include <bit>
#include <cstdint>

namespace {

// The exact entry type from the ABI header: clang's -fsanitize=function
// checks it against the type of the function in the module.
using entry_fn = babe_kv_plugin_entry_v1_fn;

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
