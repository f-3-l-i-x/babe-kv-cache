#include <gtest/gtest.h>

#include <babe_kv/error.hpp>
#include <babe_kv/types.hpp>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace bk = babe::kv;

namespace {

TEST(Types, ScalarTypesAndMaxSeq) {
  static_assert(std::is_same_v<bk::pos_t, int32_t>);
  static_assert(std::is_same_v<bk::seq_id_t, int32_t>);
  static_assert(bk::max_seq == 256);  // LLAMA_MAX_SEQ
  SUCCEED();
}

TEST(Error, CarriesCodeAndMessage) {
  const bk::error e(bk::errc::no_slot, "cache full");
  EXPECT_EQ(e.code(), bk::errc::no_slot);
  EXPECT_STREQ(e.what(), "cache full");
  const std::runtime_error& base = e;  // is-a runtime_error
  EXPECT_STREQ(base.what(), "cache full");
}

TEST(Error, ThrowAndCatchAsRuntimeError) {
  try {
    throw bk::error(bk::errc::pending_update, "shift pending");
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "shift pending");
    const auto* be = dynamic_cast<const bk::error*>(&e);
    ASSERT_NE(be, nullptr);
    EXPECT_EQ(be->code(), bk::errc::pending_update);
  }
}

TEST(Error, CodeNamesAreStableAndDistinct) {
  const bk::errc all[] = {bk::errc::ok,
                          bk::errc::invalid_arg,
                          bk::errc::invalid_batch,
                          bk::errc::no_slot,
                          bk::errc::unsupported,
                          bk::errc::refused,
                          bk::errc::pending_update,
                          bk::errc::state_format,
                          bk::errc::state_mismatch,
                          bk::errc::io,
                          bk::errc::oom,
                          bk::errc::abi,
                          bk::errc::internal};
  for (size_t i = 0; i < std::size(all); ++i) {
    EXPECT_EQ(static_cast<int32_t>(all[i]), static_cast<int32_t>(i));
    EXPECT_NE(bk::to_string(all[i]), "unknown");
    for (size_t j = 0; j < i; ++j) {
      EXPECT_NE(bk::to_string(all[i]), bk::to_string(all[j]));
    }
  }
  EXPECT_EQ(bk::to_string(bk::errc::invalid_arg), "invalid_arg");
  EXPECT_EQ(bk::to_string(static_cast<bk::errc>(999)), "unknown");
}

}  // namespace
