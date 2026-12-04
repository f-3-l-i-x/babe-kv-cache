# Plugins built with babe_kv_add_plugin() (docs/plan.md 3 and 11.4).
#   loopback   babe's built-in memories through the C ABI v1 (babe.loopback.*)
# c_minimal_kv (pure C11) and the negative plugins (bad/) follow in M6 part B.

babe_kv_add_plugin(babe_kv_loopback SOURCES loopback/loopback.cpp)
babe_kv_set_warnings(babe_kv_loopback)
