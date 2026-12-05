// Loopback plugin definitions (docs/plan.md 11.4 "Loopback"): babe's own
// built-in memories exported through the C ABI v1 with the plugin SDK, under
// the names babe.loopback.* and with the built-ins' state_format_id.
//
// Used twice: plugins/loopback/loopback.cpp builds the .so (dlopen path) and
// the tests register the same descriptors in-process (ABI path without
// dlopen, plan 13.5). M6 exports "kv", M8 "kv_iswa", M9 "recurrent", M10
// "hybrid".
#pragma once

#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/plugin_sdk.hpp>
#include <babe_kv/version.hpp>

#include <memory>
#include <string>

namespace babe::kv::loopback {

inline bool kv_supports(const model_memory_spec& spec, const memory_params& /*params*/,
                        std::string* why) {
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::attention) {
    if (why != nullptr) {
      *why = "babe.loopback.kv holds models of memory class attention only (this model is " +
             std::string(to_string(kind)) + ")";
    }
    return false;
  }
  return true;
}

inline std::unique_ptr<memory_i> kv_create(const model_memory_spec& spec,
                                           const memory_params& params) {
  return std::make_unique<kv_cache>(spec, params);
}

/// Same capabilities as the built-in "kv" factory (register_builtins).
inline constexpr uint64_t kv_caps =
    BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_ATTN_SWA | BABE_KV_CAP_SEQ_CP | BABE_KV_CAP_SHIFT |
    BABE_KV_CAP_PARTIAL_SEQ_RM | BABE_KV_CAP_STATE_IO | BABE_KV_CAP_UNIFIED |
    BABE_KV_CAP_MULTI_STREAM | BABE_KV_CAP_F16 | BABE_KV_CAP_Q8_0 | BABE_KV_CAP_SEQ_ADD |
    BABE_KV_CAP_COMPOSABLE;

inline constexpr sdk::plugin_def kv_def{
    .name = "babe.loopback.kv",
    .version = BABE_KV_VERSION_STRING,
    .description = "built-in kv_cache through the C ABI v1 (loopback)",
    .caps = kv_caps,
    .state_format_id = "babe.kv.1",
    .supports = &kv_supports,
    .create = &kv_create,
};

inline bool kv_iswa_supports(const model_memory_spec& spec, const memory_params& /*params*/,
                             std::string* why) {
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::attention_swa) {
    if (why != nullptr) {
      *why =
          "babe.loopback.kv_iswa holds models of memory class attention_swa only (this model "
          "is " +
          std::string(to_string(kind)) + ")";
    }
    return false;
  }
  return true;
}

inline std::unique_ptr<memory_i> kv_iswa_create(const model_memory_spec& spec,
                                                const memory_params& params) {
  return std::make_unique<kv_cache_iswa>(spec, params);
}

/// Same capabilities as the built-in "kv_iswa" factory (register_builtins).
inline constexpr sdk::plugin_def kv_iswa_def{
    .name = "babe.loopback.kv_iswa",
    .version = BABE_KV_VERSION_STRING,
    .description = "built-in kv_cache_iswa through the C ABI v1 (loopback)",
    .caps = kv_caps,
    .state_format_id = "babe.kv_iswa.1",
    .supports = &kv_iswa_supports,
    .create = &kv_iswa_create,
};

inline bool recurrent_supports(const model_memory_spec& spec, const memory_params& /*params*/,
                               std::string* why) {
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::recurrent) {
    if (why != nullptr) {
      *why = "babe.loopback.recurrent holds models of memory class recurrent only (this model is " +
             std::string(to_string(kind)) + ")";
    }
    return false;
  }
  return true;
}

inline std::unique_ptr<memory_i> recurrent_create(const model_memory_spec& spec,
                                                  const memory_params& params) {
  return std::make_unique<memory_recurrent>(spec, params);
}

/// Same capabilities as the built-in "recurrent" factory (register_builtins).
inline constexpr uint64_t recurrent_caps = BABE_KV_CAP_RECURRENT | BABE_KV_CAP_SEQ_CP |
                                           BABE_KV_CAP_SHIFT | BABE_KV_CAP_STATE_IO |
                                           BABE_KV_CAP_SEQ_ADD | BABE_KV_CAP_COMPOSABLE;

inline constexpr sdk::plugin_def recurrent_def{
    .name = "babe.loopback.recurrent",
    .version = BABE_KV_VERSION_STRING,
    .description = "built-in memory_recurrent through the C ABI v1 (loopback)",
    .caps = recurrent_caps,
    .state_format_id = "babe.recurrent.1",
    .supports = &recurrent_supports,
    .create = &recurrent_create,
};

inline bool hybrid_supports(const model_memory_spec& spec, const memory_params& /*params*/,
                            std::string* why) {
  const memory_kind kind = spec.classify();
  if (kind != memory_kind::hybrid) {
    if (why != nullptr) {
      *why = "babe.loopback.hybrid holds models of memory class hybrid only (this model is " +
             std::string(to_string(kind)) + ")";
    }
    return false;
  }
  bool full = false;
  bool swa = false;
  for (const layer_spec& l : spec.layers) {
    full = full || l.kind == layer_kind::attn_full;
    swa = swa || l.kind == layer_kind::attn_swa;
  }
  if (full && swa) {
    if (why != nullptr) {
      *why =
          "babe.loopback.hybrid: attention layers that mix attn_full and attn_swa are not "
          "supported in v0.1";
    }
    return false;
  }
  return true;
}

inline std::unique_ptr<memory_i> hybrid_create(const model_memory_spec& spec,
                                               const memory_params& params) {
  return std::make_unique<memory_hybrid>(spec, params);
}

/// Same capabilities as the built-in "hybrid" factory (register_builtins).
inline constexpr uint64_t hybrid_caps =
    BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_ATTN_SWA | BABE_KV_CAP_RECURRENT | BABE_KV_CAP_SEQ_CP |
    BABE_KV_CAP_SHIFT | BABE_KV_CAP_STATE_IO | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_MULTI_STREAM |
    BABE_KV_CAP_F16 | BABE_KV_CAP_Q8_0 | BABE_KV_CAP_SEQ_ADD | BABE_KV_CAP_COMPOSABLE;

inline constexpr sdk::plugin_def hybrid_def{
    .name = "babe.loopback.hybrid",
    .version = BABE_KV_VERSION_STRING,
    .description = "built-in memory_hybrid through the C ABI v1 (loopback)",
    .caps = hybrid_caps,
    .state_format_id = "babe.hybrid.1",
    .supports = &hybrid_supports,
    .create = &hybrid_create,
};

}  // namespace babe::kv::loopback
