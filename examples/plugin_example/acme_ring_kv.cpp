// A vendor plugin built against an installed babe_kv with the SDK: the
// built-in kv_cache exported as "acme.ring_kv", bound to the architecture
// "acme-arch" (the registry selects it for that architecture by default).
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/plugin_sdk.hpp>

#include <memory>

namespace {

std::unique_ptr<babe::kv::memory_i> create(const babe::kv::model_memory_spec& spec,
                                           const babe::kv::memory_params& params) {
  return std::make_unique<babe::kv::kv_cache>(spec, params);
}

constexpr const char* arch[] = {"acme-arch"};

constexpr babe::kv::sdk::plugin_def ring_def{
    .name = "acme.ring_kv",
    .version = "1.0.0",
    .description = "example plugin built against the installed babe_kv",
    .caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_MULTI_STREAM |
            BABE_KV_CAP_SEQ_CP | BABE_KV_CAP_F16,
    .arch_bindings = arch,
    .create = &create,
};

}  // namespace

BABE_KV_DEFINE_PLUGINS(babe::kv::sdk::descriptor<ring_def>())
