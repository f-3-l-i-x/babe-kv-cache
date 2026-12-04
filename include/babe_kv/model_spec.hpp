// Layer description of the model architecture, level 1 (docs/plan.md 4.3).
//
// A model_memory_spec says which layers need which kind of memory (full
// attention, sliding-window attention, recurrent state, or a vendor kind that
// only a plugin understands) and the shapes of that memory. It is the
// counterpart of the memory-related part of llama_hparams. classify() picks
// the memory class, fingerprint() identifies the spec in saved states and
// estimate_bytes() predicts the cache size without allocating anything.
#pragma once

#include <babe_kv/export.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace babe::kv {

struct memory_params;

/// Memory kind of one layer. Values >= vendor_begin are reserved for plugins
/// (selected only through a plugin binding); values between recurrent and
/// vendor_begin are invalid.
enum class layer_kind : uint32_t {
  none = 0,  // layer without memory
  attn_full = 1,
  attn_swa = 2,
  recurrent = 3,
  vendor_begin = 0x10000
};

/// Sliding-window type, same values as llama_swa_type (src/llama-hparams.h).
enum class swa_type : uint32_t {
  none = 0,
  standard = 1,
  chunked = 2,
  symmetric = 3
};

/// Memory class of a whole model, the result of model_memory_spec::classify().
enum class memory_kind : uint32_t {
  attention,
  attention_swa,
  recurrent,
  hybrid,
  custom
};

constexpr bool is_vendor(layer_kind k) noexcept {
  return static_cast<uint32_t>(k) >= static_cast<uint32_t>(layer_kind::vendor_begin);
}
constexpr bool is_attention(layer_kind k) noexcept {
  return k == layer_kind::attn_full || k == layer_kind::attn_swa;
}
/// true for none, attn_full, attn_swa, recurrent and every vendor kind.
constexpr bool is_valid(layer_kind k) noexcept {
  return static_cast<uint32_t>(k) <= static_cast<uint32_t>(layer_kind::recurrent) || is_vendor(k);
}
constexpr bool is_valid(swa_type t) noexcept {
  return static_cast<uint32_t>(t) <= static_cast<uint32_t>(swa_type::symmetric);
}

/// Stable lower-case names ("attn_full", "standard", "attention_swa", ...);
/// vendor layer kinds are "vendor", invalid values "unknown".
BABE_KV_EXPORT std::string_view to_string(layer_kind k) noexcept;
BABE_KV_EXPORT std::string_view to_string(swa_type t) noexcept;
BABE_KV_EXPORT std::string_view to_string(memory_kind k) noexcept;

/// RoPE parameters needed for the K-shift. mode: 0 = NORM, 2 = NEOX (ggml).
struct rope_spec {
  int32_t n_rot = 0;
  int32_t mode = 0;
  float freq_base = 10000.0f;
  float freq_scale = 1.0f;
};

struct layer_spec {
  layer_kind kind = layer_kind::attn_full;
  uint32_t n_head_kv = 0;      // attention: KV heads
  uint32_t head_dim_k = 0;     // n_embd_k_gqa = n_head_kv * head_dim_k
  uint32_t head_dim_v = 0;     // n_embd_v_gqa = n_head_kv * head_dim_v
  uint32_t n_embd_r = 0;       // recurrent: conv state per sequence (flat, f32 elements)
  uint32_t n_embd_s = 0;       // recurrent: SSM state per sequence (flat, f32 elements)
  int32_t kv_reuse_from = -1;  // reserved (layer sharing, Gemma3n); v0.1: != -1 -> unsupported
};

struct BABE_KV_EXPORT model_memory_spec {
  std::string arch;  // informational; key for plugin architecture bindings
  std::vector<layer_spec> layers;
  swa_type swa = swa_type::none;  // global, like llama_hparams::swa_type
  uint32_t n_swa = 0;             // window size, like llama_hparams::n_swa
  uint32_t n_pos_per_token = 1;   // v0.1: only 1 (M-RoPE reserved)
  bool causal = true;
  bool alibi = false;
  std::optional<rope_spec> rope;  // required for the K-shift

  /// Memory class, rules applied from top to bottom (plan 4.3):
  ///   1. any vendor layer kind                     -> custom
  ///   2. attention and recurrent layers mixed      -> hybrid
  ///   3. only recurrent layers                     -> recurrent
  ///   4. attn_full and attn_swa layers mixed       -> attention_swa
  ///   5. otherwise (also: all attention is SWA)    -> attention
  /// Layers of kind none are ignored. Throws error(invalid_arg) for a layer
  /// kind that is neither a known kind nor a vendor kind.
  [[nodiscard]] memory_kind classify() const;

  /// n_head_kv * head_dim_{k,v} of layer il. Throws error(invalid_arg) if il
  /// is out of range or the product does not fit in uint32_t.
  [[nodiscard]] uint32_t n_embd_k_gqa(int32_t il) const;
  [[nodiscard]] uint32_t n_embd_v_gqa(int32_t il) const;
  /// Largest n_embd_v_gqa over all attention layers (0 without one), like
  /// llama_hparams::n_embd_v_gqa_max(): the row count of every transposed V
  /// tensor (v_trans), so that all layers share one V stride (S-35).
  [[nodiscard]] uint32_t n_embd_v_gqa_max() const;

  /// 64-bit FNV-1a over a canonical little-endian encoding of every field
  /// (docs/state-format.md, "Model fingerprint"). Independent of the host,
  /// compiler and struct layout; any change of a field changes the input.
  [[nodiscard]] uint64_t fingerprint() const noexcept;

  /// Bytes of all cache tensors that a built-in memory for this spec and
  /// these params allocates (K/V per attention layer and stream, r/s per
  /// recurrent layer), without allocating. Calls params.validate(*this)
  /// first. Throws error(unsupported) for memory_kind::custom (the size is
  /// up to the plugin) and error(invalid_arg) on overflow.
  [[nodiscard]] uint64_t estimate_bytes(const memory_params& params) const;

  /// Plain transformer: n_layer attn_full layers with n_head_kv heads of
  /// head_dim for K and V, arch "transformer", no SWA, causal, no RoPE.
  static model_memory_spec transformer(uint32_t n_layer, uint32_t n_head_kv, uint32_t head_dim);
};

}  // namespace babe::kv
