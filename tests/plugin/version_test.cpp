// Release versioning (M11): the version is defined once, by
// project(babe_kv VERSION ...) in the top-level CMakeLists.txt. The test gets
// that CMake value as BABE_KV_TEST_PROJECT_VERSION and checks that the
// generated header, the run-time version of the linked library (C facade),
// every built-in implementation and every implementation of the loopback
// plugin report exactly it.
#include <gtest/gtest.h>

#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/version.hpp>

#include <string>
#include <string_view>

namespace {

constexpr std::string_view cmake_version{BABE_KV_TEST_PROJECT_VERSION};

TEST(Version, RuntimeVersionEqualsTheCMakeProjectVersion) {
  ASSERT_NE(babe_kv_version(), nullptr);
  EXPECT_EQ(std::string_view{babe_kv_version()}, cmake_version);
}

TEST(Version, HeaderVersionEqualsTheCMakeProjectVersion) {
  EXPECT_EQ(std::string_view{BABE_KV_VERSION_STRING}, cmake_version);
  EXPECT_EQ(std::string_view{babe::kv::version_string}, cmake_version);
  const std::string composed = std::to_string(babe::kv::version_major) + "." +
                               std::to_string(babe::kv::version_minor) + "." +
                               std::to_string(babe::kv::version_patch);
  EXPECT_EQ(composed, cmake_version);
  static_assert(babe::kv::version_major == BABE_KV_VERSION_MAJOR);
  static_assert(babe::kv::version_minor == BABE_KV_VERSION_MINOR);
  static_assert(babe::kv::version_patch == BABE_KV_VERSION_PATCH);
}

TEST(Version, ReleaseIs010) {
  // v0.1.0 (plan 15, M11); a release bump changes this line together with
  // project(VERSION) and CHANGELOG.md. It is the only test that pins the
  // release literal: every other version check compares with
  // BABE_KV_VERSION_STRING (C++) or BABE_KV_VERSION (Python, from CTest).
  EXPECT_EQ(cmake_version, "0.1.0");
}

TEST(Version, EveryBuiltinAndLoopbackImplementationReportsTheLibraryVersion) {
  const auto reg = babe::kv::memory_registry::with_builtins();
  const auto names = reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN);
  ASSERT_EQ(names.size(), 4U);
  const auto factories = reg->list();
  ASSERT_EQ(factories.size(), 8U);  // kv, kv_iswa, recurrent, hybrid, 4 x loopback
  for (const auto& f : factories) {
    EXPECT_EQ(f->version, cmake_version) << f->name;
  }
  // memory_info::version of the instances
  babe::kv::memory_params params;
  params.kv_size = 16;
  const auto spec = babe::kv::model_memory_spec::transformer(1, 1, 4);
  EXPECT_EQ(babe::kv::kv_cache(spec, params).info().version, cmake_version);
  params.impl = "babe.loopback.kv";
  EXPECT_EQ(reg->create(spec, params)->info().version, cmake_version);
}

}  // namespace
