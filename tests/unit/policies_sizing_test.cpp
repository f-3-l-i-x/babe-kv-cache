// Unit tests of policies::kv_size_from_n_ctx (docs/plan.md 10.2, 13.2).
#include <gtest/gtest.h>

#include <babe_kv/error.hpp>
#include <babe_kv/policies/sizing.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <limits>

namespace babe::kv {
namespace {

using policies::kv_size_from_n_ctx;

template <class F>
errc thrown(const F& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

TEST(KvSizeFromNCtx, PlanValues) {
  EXPECT_EQ(kv_size_from_n_ctx(4096, 2, false), 2048U);  // G-01b
  EXPECT_EQ(kv_size_from_n_ctx(4096, 2, true), 4096U);   // G-01a
  EXPECT_EQ(kv_size_from_n_ctx(8192, 2, false), 4096U);  // G-01c / board cell example
  for (const uint32_t pad : {1U, 256U}) {
    EXPECT_EQ(kv_size_from_n_ctx(4096, 2, false, pad), 2048U);
    EXPECT_EQ(kv_size_from_n_ctx(4096, 2, true, pad), 4096U);
    EXPECT_EQ(kv_size_from_n_ctx(8192, 2, false, pad), 4096U);
  }
}

TEST(KvSizeFromNCtx, LlamaPaddingByDefault) {
  EXPECT_EQ(policies::llama_n_ctx_pad, 256U);
  // llama-verification part 1, 3.8: 4096 / 3 = 1365 -> 1536 cells per stream
  EXPECT_EQ(kv_size_from_n_ctx(4096, 3, false), 1536U);
  EXPECT_EQ(kv_size_from_n_ctx(4096, 3, false, 1), 1365U);
  // n_ctx itself is rounded up first
  EXPECT_EQ(kv_size_from_n_ctx(1000, 1, true), 1024U);
  EXPECT_EQ(kv_size_from_n_ctx(1000, 1, true, 1), 1000U);
  EXPECT_EQ(kv_size_from_n_ctx(1000, 4, false), 256U);  // 1024 / 4 = 256
  EXPECT_EQ(kv_size_from_n_ctx(1, 4, false), 256U);     // 256 / 4 = 64 -> 256
  EXPECT_EQ(kv_size_from_n_ctx(100, 3, false, 1), 33U);
  // unified ignores n_seq_max
  EXPECT_EQ(kv_size_from_n_ctx(4096, 4, true), 4096U);
}

TEST(KvSizeFromNCtx, Errors) {
  EXPECT_EQ(thrown([] { (void)kv_size_from_n_ctx(4096, 0, false); }), errc::invalid_arg);
  EXPECT_EQ(thrown([] { (void)kv_size_from_n_ctx(4096, max_seq + 1, false); }), errc::invalid_arg);
  EXPECT_EQ(thrown([] { (void)kv_size_from_n_ctx(4096, 2, false, 0); }), errc::invalid_arg);
  EXPECT_EQ(thrown([] { (void)kv_size_from_n_ctx(0, 1, true); }), errc::invalid_arg);
  EXPECT_EQ(thrown([] { (void)kv_size_from_n_ctx(3, 4, false, 1); }), errc::invalid_arg);
  EXPECT_EQ(thrown([] { (void)kv_size_from_n_ctx(std::numeric_limits<uint32_t>::max(), 1, true); }),
            errc::invalid_arg);
  EXPECT_EQ(kv_size_from_n_ctx(std::numeric_limits<uint32_t>::max(), 1, true, 1),
            std::numeric_limits<uint32_t>::max());
}

}  // namespace
}  // namespace babe::kv
