// PL-14 in C++: the frozen layout of the C ABI v1 (tests/abi/abi_v1_0.def:
// sizes, offsets, standard layout) as static_asserts, and the C compiler's
// view (abi_layout_c.c) compared at run time. tests/abi checks every row of
// the freeze, also against the frozen copies of the headers.
#include <gtest/gtest.h>

#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>
#include <babe_kv/memory.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#define BABE_KV_ABI_TYPEDEF(name, type)
#define BABE_KV_ABI_STRUCT(type, size, align)                                             \
  static_assert(BABE_KV_ABI_MINOR == 0 ? sizeof(type) == (size) : sizeof(type) >= (size), \
                "size of " #type);                                                        \
  static_assert(std::is_standard_layout_v<type>, #type " layout");                        \
  static_assert(std::is_trivially_copyable_v<type>, #type " copy");
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type) \
  static_assert(offsetof(type, field) == (off), "offset of " #type "." #field);
#define BABE_KV_ABI_CONST(name, value)
#define BABE_KV_ABI_VERSION(major, minor)
#define BABE_KV_ABI_STRING(name, value)
#define BABE_KV_ABI_FUNC(name, type)
#include "abi_v1_0.def"
#undef BABE_KV_ABI_STRUCT
#undef BABE_KV_ABI_FIELD

extern "C" size_t babe_kv_layout_c_size(int i);

namespace babe::kv::test {
namespace {

// The capability and status values of the C header equal the C++ ones.
static_assert(BABE_KV_CAP_ATTN_FULL == cap_attn_full);
static_assert(BABE_KV_CAP_ATTN_SWA == cap_attn_swa);
static_assert(BABE_KV_CAP_RECURRENT == cap_recurrent);
static_assert(BABE_KV_CAP_SEQ_CP == cap_seq_cp);
static_assert(BABE_KV_CAP_SHIFT == cap_shift);
static_assert(BABE_KV_CAP_PARTIAL_SEQ_RM == cap_partial_seq_rm);
static_assert(BABE_KV_CAP_STATE_IO == cap_state_io);
static_assert(BABE_KV_CAP_UNIFIED == cap_unified);
static_assert(BABE_KV_CAP_MULTI_STREAM == cap_multi_stream);
static_assert(BABE_KV_CAP_F16 == cap_f16);
static_assert(BABE_KV_CAP_Q8_0 == cap_q8_0);
static_assert(BABE_KV_CAP_SEQ_ADD == cap_seq_add);
static_assert(BABE_KV_CAP_COMPOSABLE == cap_composable);
static_assert(BABE_KV_CAP_ALL_V1_0 == 8191);
static_assert(BABE_KV_MS_FAILED_PREPARE == static_cast<int>(memory_status::failed_prepare));
static_assert(BABE_KV_LAYER_VENDOR_BEGIN == static_cast<uint32_t>(layer_kind::vendor_begin));
static_assert(BABE_KV_SWA_SYMMETRIC == static_cast<uint32_t>(swa_type::symmetric));
static_assert(BABE_KV_DTYPE_Q8_0 == static_cast<uint32_t>(dtype::q8_0));
static_assert(BABE_KV_MAX_SEQ == max_seq);

TEST(AbiLayout, CAndCppAgree) {
  const std::vector<size_t> cpp = {
#define BABE_KV_ABI_STRUCT(type, size, align) sizeof(type),
#define BABE_KV_ABI_FIELD(type, field, off, size, field_type)
#include "abi_v1_0.def"
#undef BABE_KV_ABI_STRUCT
#undef BABE_KV_ABI_FIELD
  };
  for (size_t i = 0; i < cpp.size(); ++i) {
    EXPECT_EQ(babe_kv_layout_c_size(static_cast<int>(i)), cpp[i]) << "struct #" << i;
  }
  EXPECT_EQ(babe_kv_layout_c_size(static_cast<int>(cpp.size())), 0u);
}

}  // namespace
}  // namespace babe::kv::test
