// Built-in factories of the registry (docs/plan.md 11.1, register_builtins).
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/registry.hpp>

#include <memory>
#include <string>
#include <utility>

namespace babe::kv {

namespace {

// kv: a single kv_cache for models whose attention layers are all full or
// all sliding-window (memory class attention, incl. pure SWA models, S-13).
bool kv_supports(const model_memory_spec& spec, const memory_params& /*params*/, std::string* why) {
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::attention) {
    if (why != nullptr) {
      *why = "kv holds models of memory class attention only (this model is " +
             std::string(to_string(kind)) + ")";
    }
    return false;
  }
  return true;
}

// kv_iswa: base + SWA kv_cache for models that mix full and sliding-window
// attention layers (memory class attention_swa, plan section 7).
bool kv_iswa_supports(const model_memory_spec& spec, const memory_params& /*params*/,
                      std::string* why) {
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::attention_swa) {
    if (why != nullptr) {
      *why = "kv_iswa holds models of memory class attention_swa only (this model is " +
             std::string(to_string(kind)) + ")";
    }
    return false;
  }
  return true;
}

}  // namespace

void register_builtins(memory_registry& reg) {
  memory_factory kv;
  kv.name = "kv";
  kv.version = "0.1.0";
  kv.description = "standard KV cache (llama_kv_cache)";
  // static capabilities of the implementation; an instance reports the
  // subset for its configuration (attn_full or attn_swa) in memory_info
  kv.caps = cap_attn_full | cap_attn_swa | cap_seq_cp | cap_shift | cap_partial_seq_rm |
            cap_state_io | cap_unified | cap_multi_stream | cap_f16 | cap_q8_0 | cap_seq_add |
            cap_composable;
  kv.origin = "builtin";
  kv.state_format_id = "babe.kv.1";
  kv.supports = &kv_supports;
  kv.create = [](const model_memory_spec& spec,
                 const memory_params& params) -> std::unique_ptr<memory_i> {
    return std::make_unique<kv_cache>(spec, params);
  };
  reg.add(std::move(kv));

  memory_factory iswa;
  iswa.name = "kv_iswa";
  iswa.version = "0.1.0";
  iswa.description = "sliding-window KV cache: base + SWA kv_cache (llama_kv_cache_iswa)";
  iswa.caps = cap_attn_full | cap_attn_swa | cap_seq_cp | cap_shift | cap_partial_seq_rm |
              cap_state_io | cap_unified | cap_multi_stream | cap_f16 | cap_q8_0 | cap_seq_add |
              cap_composable;
  iswa.origin = "builtin";
  iswa.state_format_id = "babe.kv_iswa.1";
  iswa.supports = &kv_iswa_supports;
  iswa.create = [](const model_memory_spec& spec,
                   const memory_params& params) -> std::unique_ptr<memory_i> {
    return std::make_unique<kv_cache_iswa>(spec, params);
  };
  reg.add(std::move(iswa));
}

}  // namespace babe::kv
