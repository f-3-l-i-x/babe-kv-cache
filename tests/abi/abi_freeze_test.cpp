// ABI 1.0 freeze (docs/abi.md "ABI 1.0 freeze and evolution", plan 15 M11):
// the live C headers keep every layout, constant and signature of the frozen
// copies in tests/abi/frozen_v1_0, as seen by the C11 and the C++ compiler,
// and libbabe_kv_host.so exports every function of the frozen host facade.
//
// The compile-time half lives in abi_freeze_c.c / abi_freeze_cpp.cpp (each
// built against the live and against the frozen headers); a drift fails the
// build there. This file compares what the four translation units computed.
#include "abi_freeze.h"

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace {

using rows_fn = const babe_kv_abi_row* (*)(size_t*);

std::span<const babe_kv_abi_row> rows_of(rows_fn fn) {
  size_t n = 0;
  const babe_kv_abi_row* rows = fn(&n);
  return {rows, n};
}

int64_t value_of(std::span<const babe_kv_abi_row> rows, uint32_t kind) {
  for (const babe_kv_abi_row& r : rows) {
    if (r.kind == kind) {
      return r.value;
    }
  }
  return -1;
}

// Two views of one header set must agree row by row.
void expect_identical(std::span<const babe_kv_abi_row> a, std::span<const babe_kv_abi_row> b) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].kind, b[i].kind) << "row " << i;
    EXPECT_STREQ(a[i].name, b[i].name) << "row " << i;
    EXPECT_EQ(a[i].value, b[i].value) << "row " << i << " " << a[i].name;
  }
}

// The live headers against the frozen ones: everything equal, except that a
// later minor version may have appended fields (larger structs) and raised
// the minor.
void expect_compatible(std::span<const babe_kv_abi_row> live,
                       std::span<const babe_kv_abi_row> frozen) {
  ASSERT_EQ(live.size(), frozen.size());
  const int64_t live_minor = value_of(live, BABE_KV_ABI_ROW_MINOR);
  for (size_t i = 0; i < live.size(); ++i) {
    const babe_kv_abi_row& l = live[i];
    const babe_kv_abi_row& f = frozen[i];
    ASSERT_EQ(l.kind, f.kind) << "row " << i;
    ASSERT_STREQ(l.name, f.name) << "row " << i;
    if (l.kind == BABE_KV_ABI_ROW_SIZE && live_minor > 0) {
      EXPECT_GE(l.value, f.value) << l.name << ": a struct never shrinks";
    } else if (l.kind == BABE_KV_ABI_ROW_MINOR) {
      EXPECT_GE(l.value, f.value) << "the minor never decreases";
    } else {
      EXPECT_EQ(l.value, f.value) << l.name;
    }
  }
}

TEST(AbiFreeze, FrozenHeadersAreAbi10) {
  const auto c = rows_of(&babe_kv_abi_rows_c_frozen);
  EXPECT_EQ(value_of(c, BABE_KV_ABI_ROW_MAJOR), 1);
  EXPECT_EQ(value_of(c, BABE_KV_ABI_ROW_MINOR), 0);
  // 17 structs (14 of the plugin ABI, 3 of the host facade)
  size_t n_structs = 0;
  for (const babe_kv_abi_row& r : c) {
    n_structs += r.kind == BABE_KV_ABI_ROW_SIZE ? 1 : 0;
  }
  EXPECT_EQ(n_structs, 17u);
}

TEST(AbiFreeze, CAndCppAgreeOnTheFrozenHeaders) {
  expect_identical(rows_of(&babe_kv_abi_rows_c_frozen), rows_of(&babe_kv_abi_rows_cpp_frozen));
}

TEST(AbiFreeze, CAndCppAgreeOnTheLiveHeaders) {
  expect_identical(rows_of(&babe_kv_abi_rows_c_live), rows_of(&babe_kv_abi_rows_cpp_live));
}

TEST(AbiFreeze, LiveHeadersKeepEveryFrozenRow) {
  expect_compatible(rows_of(&babe_kv_abi_rows_c_live), rows_of(&babe_kv_abi_rows_c_frozen));
  expect_compatible(rows_of(&babe_kv_abi_rows_cpp_live), rows_of(&babe_kv_abi_rows_cpp_frozen));
}

TEST(AbiFreeze, LiveHeadersAreLayoutIdenticalWhileTheMinorIsZero) {
  const auto live = rows_of(&babe_kv_abi_rows_c_live);
  if (value_of(live, BABE_KV_ABI_ROW_MINOR) != 0) {
    GTEST_SKIP() << "ABI 1." << value_of(live, BABE_KV_ABI_ROW_MINOR)
                 << ": appended fields are allowed";
  }
  expect_identical(live, rows_of(&babe_kv_abi_rows_c_frozen));
  expect_identical(rows_of(&babe_kv_abi_rows_cpp_live), rows_of(&babe_kv_abi_rows_cpp_frozen));
}

// Every function of the frozen host facade is exported by the facade library
// (removing or renaming one breaks ctypes / cgo hosts at load time), and the
// library reports the ABI version of the live headers.
TEST(AbiFreeze, HostFacadeExportsEveryV10Function) {
  void* lib = dlopen(BABE_KV_HOST_LIBRARY, RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(lib, nullptr) << dlerror();
  const std::vector<std::string> functions = {
#define BABE_KV_ABI_TYPEDEF(name, type)
#define BABE_KV_ABI_STRUCT(type, size, align)
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type)
#define BABE_KV_ABI_CONST(name, value)
#define BABE_KV_ABI_VERSION(major, minor)
#define BABE_KV_ABI_STRING(name, value)
#define BABE_KV_ABI_FUNC(name, type) #name,
#include "host_v1_0.def"
#undef BABE_KV_ABI_TYPEDEF
#undef BABE_KV_ABI_STRUCT
#undef BABE_KV_ABI_FIELD
#undef BABE_KV_ABI_CONST
#undef BABE_KV_ABI_VERSION
#undef BABE_KV_ABI_STRING
#undef BABE_KV_ABI_FUNC
  };
  EXPECT_EQ(functions.size(), 55u);
  for (const std::string& name : functions) {
    EXPECT_NE(dlsym(lib, name.c_str()), nullptr) << name;
  }
  using abi_version_fn = uint32_t (*)();
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): dlsym returns void*
  const auto abi_version = reinterpret_cast<abi_version_fn>(dlsym(lib, "babe_kv_abi_version"));
  ASSERT_NE(abi_version, nullptr);
  const auto live = rows_of(&babe_kv_abi_rows_c_live);
  EXPECT_EQ(abi_version(), (static_cast<uint32_t>(value_of(live, BABE_KV_ABI_ROW_MAJOR)) << 16U) |
                               static_cast<uint32_t>(value_of(live, BABE_KV_ABI_ROW_MINOR)));
  // never unloaded: the facade library keeps process-wide state (log sink)
}

}  // namespace
