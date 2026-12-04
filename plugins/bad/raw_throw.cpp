// Negative plugin (PL-08, "as far as testable"): a C++ plugin that does NOT
// use the SDK and breaks the ABI rules on purpose. The memory is
// c_minimal_kv (raw_base.c) with two operations replaced:
//   seq_keep  lets a std::runtime_error escape through the C ABI: the host
//             must not let it unwind into its caller; it logs the violation
//             and terminates the process (plugin_call, docs/abi.md);
//   clear     calls std::abort(): a plugin runs in the host process, a crash
//             takes the process down (no isolation in v0.1);
//   stream_tokens (mctx) lets an exception escape as well: the host's
//             attention view must route it through plugin_call too.
// Both are tested as death tests.
#include <babe_kv/c/babe_kv_plugin.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

extern "C" {
const babe_kv_memory_vtbl* raw_base_memory_vtbl(void);
const babe_kv_mctx_vtbl* raw_base_mctx_vtbl(void);
void raw_base_set_host(const babe_kv_host_api* host);
int32_t raw_base_supports(const babe_kv_model_spec* spec, const babe_kv_params* params, char* why,
                          uint32_t why_len);
babe_kv_status raw_base_create(const babe_kv_model_spec* spec, const babe_kv_params* params,
                               babe_kv_memory** out, babe_kv_error* err);
}

namespace {

babe_kv_status raw_seq_keep(babe_kv_memory* /*m*/, babe_kv_seq_id /*seq*/, babe_kv_error* /*err*/) {
  throw std::runtime_error("raw_throw.cpp: exception escaping through the C ABI");
}

babe_kv_status raw_clear(babe_kv_memory* /*m*/, uint32_t /*data*/, babe_kv_error* /*err*/) {
  std::abort();
}

babe_kv_status raw_stream_tokens(const babe_kv_mctx* /*c*/, uint32_t /*s*/,
                                 const uint32_t** /*idx*/, uint32_t* /*n*/) {
  throw std::runtime_error("raw_throw.cpp: exception escaping from stream_tokens");
}

babe_kv_memory_vtbl g_memory{};
babe_kv_mctx_vtbl g_mctx{};
babe_kv_plugin g_desc{};
const babe_kv_plugin* g_list[1] = {nullptr};

}  // namespace

extern "C" BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  raw_base_set_host(host);
  g_memory = *raw_base_memory_vtbl();
  g_memory.seq_keep = &raw_seq_keep;
  g_memory.clear = &raw_clear;
  g_mctx = *raw_base_mctx_vtbl();
  g_mctx.stream_tokens = &raw_stream_tokens;
  g_desc.struct_size = sizeof(g_desc);
  g_desc.abi_major = BABE_KV_ABI_MAJOR;
  g_desc.abi_minor = BABE_KV_ABI_MINOR;
  g_desc.name = "babe_test.raw_throw";
  g_desc.version = "1.0.0";
  g_desc.description = "c_minimal_kv whose seq_keep throws and whose clear aborts";
  g_desc.caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_SEQ_CP;
  g_desc.supports = &raw_base_supports;
  g_desc.create = &raw_base_create;
  g_desc.memory_vtbl = &g_memory;
  g_desc.mctx_vtbl = &g_mctx;
  g_list[0] = &g_desc;
  *n = 1;
  return g_list;
}
