// Test plugin for PL-11: the built-in kv_cache under the name
// babe_test.counter.kv; its entry point logs one line through the host, so a
// test can count how often the entry runs.
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/plugin_sdk.hpp>

#include <cstdint>
#include <memory>

namespace {

std::unique_ptr<babe::kv::memory_i> create(const babe::kv::model_memory_spec& spec,
                                           const babe::kv::memory_params& params) {
  return std::make_unique<babe::kv::kv_cache>(spec, params);
}

constexpr babe::kv::sdk::plugin_def counter_def{
    .name = "babe_test.counter.kv",
    .version = "1",
    .description = "kv_cache; the entry point logs every call",
    .caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_MULTI_STREAM |
            BABE_KV_CAP_SEQ_CP | BABE_KV_CAP_F16 | BABE_KV_CAP_Q8_0,
    .create = &create,
};

}  // namespace

extern "C" BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  static const babe_kv_plugin* const list[] = {babe::kv::sdk::descriptor<counter_def>()};
  const babe_kv_plugin* const* r = babe::kv::sdk::detail::entry(host, n, list, 1);
  babe::kv::sdk::log(babe::kv::log_level::info, "babe_test.counter: entry called");
  return r;
}
