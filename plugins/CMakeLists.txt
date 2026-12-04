# Plugins built with babe_kv_add_plugin() (docs/plan.md 3 and 11.4).
#   loopback       babe's built-in memories through the C ABI v1 (babe.loopback.*)
#   c_minimal_kv   minimal unified f32 KV cache in pure C11 (babe.c_minimal_kv)
#   bad/           negative and ABI-compatibility test plugins (tests only)

babe_kv_add_plugin(babe_kv_loopback SOURCES loopback/loopback.cpp)
babe_kv_set_warnings(babe_kv_loopback)

babe_kv_add_plugin(babe_kv_c_minimal_kv C_ONLY SOURCES c_minimal_kv/c_minimal_kv.c)
babe_kv_set_warnings(babe_kv_c_minimal_kv)

if(BABE_KV_BUILD_TESTS)
  add_subdirectory(bad)
endif()
