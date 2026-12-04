#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/types.hpp>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace babe::kv {

namespace {

[[noreturn]] void fail(errc code, const std::string& msg) {
  throw error(code, "memory_params::validate: " + msg);
}

// q8_0 blocks must not straddle heads: get_k/get_v view a layer as
// {head_dim, n_head_kv, n_kv}, so the head dimension must be a multiple of
// the block length (llama.cpp requires the same with flash attention,
// src/llama-context.cpp:4585-4592; S-14).
void check_block_alignment(dtype t, uint32_t head_dim, size_t il, const char* what) {
  const uint32_t blk = traits(t).block_elems;
  if (head_dim % blk != 0) {
    fail(errc::invalid_arg, std::string(what) + " = " + std::to_string(head_dim) + " of layer " +
                                std::to_string(il) + " is not a multiple of " +
                                std::to_string(blk) + " (required by " +
                                std::string(traits(t).name) + ")");
  }
}

}  // namespace

void memory_params::validate(const model_memory_spec& spec) const {
  // --- scalar limits
  if (n_seq_max < 1 || n_seq_max > static_cast<uint32_t>(max_seq)) {
    fail(errc::invalid_arg, "n_seq_max = " + std::to_string(n_seq_max) + " is outside [1, " +
                                std::to_string(max_seq) + "]");
  }
  if (kv_size < 1) {
    fail(errc::invalid_arg, "kv_size must be >= 1");
  }
  if (n_ubatch < 1) {
    fail(errc::invalid_arg, "n_ubatch must be >= 1");
  }
  if (n_kv_pad < 1) {
    fail(errc::invalid_arg, "n_kv_pad must be >= 1");
  }
  if (rs_size != 0 && rs_size < n_seq_max) {
    fail(errc::invalid_arg, "rs_size = " + std::to_string(rs_size) +
                                " is smaller than n_seq_max = " + std::to_string(n_seq_max));
  }

  // --- dtypes
  if (!is_valid(type_k) || !is_valid(type_v)) {
    fail(errc::invalid_arg, "type_k/type_v must be f32, f16 or q8_0");
  }
  if (v_trans && traits(type_v).quantized) {
    // llama.cpp: a quantized V cache requires flash attention, i.e. v_trans = false
    fail(errc::invalid_arg, "a quantized type_v cannot be combined with v_trans");
  }

  // --- spec
  if (spec.n_pos_per_token != 1) {
    fail(spec.n_pos_per_token == 0 ? errc::invalid_arg : errc::unsupported,
         "n_pos_per_token = " + std::to_string(spec.n_pos_per_token) +
             " (v0.1 supports only 1; M-RoPE is reserved)");
  }
  if (spec.layers.empty()) {
    fail(errc::invalid_arg, "the model spec has no layers");
  }
  if (!is_valid(spec.swa)) {
    fail(errc::invalid_arg, "invalid swa_type " + std::to_string(static_cast<uint32_t>(spec.swa)));
  }
  (void)spec.classify();  // throws error(invalid_arg) for an invalid layer kind

  // --- RoPE (needed for the K-shift; v0.1 knows NORM = 0 and NEOX = 2)
  if (spec.rope) {
    const rope_spec& r = *spec.rope;
    if (r.n_rot <= 0 || r.n_rot % 2 != 0) {
      fail(errc::invalid_arg,
           "rope.n_rot = " + std::to_string(r.n_rot) + " must be positive and even");
    }
    if (r.mode != 0 && r.mode != 2) {
      fail(errc::unsupported,
           "rope.mode = " + std::to_string(r.mode) + " (v0.1 supports NORM = 0 and NEOX = 2)");
    }
    if (!std::isfinite(r.freq_base) || r.freq_base <= 0.0f || !std::isfinite(r.freq_scale) ||
        r.freq_scale <= 0.0f) {
      fail(errc::invalid_arg, "rope.freq_base and rope.freq_scale must be finite and > 0");
    }
  }

  bool any_swa = false;
  for (size_t il = 0; il < spec.layers.size(); ++il) {
    const layer_spec& l = spec.layers[il];
    if (l.kv_reuse_from != -1) {
      fail(errc::unsupported,
           "layer " + std::to_string(il) + ": kv_reuse_from (layer sharing) is reserved in v0.1");
    }
    if (!is_attention(l.kind)) {
      continue;
    }
    any_swa = any_swa || l.kind == layer_kind::attn_swa;
    if (l.n_head_kv == 0 || l.head_dim_k == 0 || l.head_dim_v == 0) {
      fail(errc::invalid_arg, "attention layer " + std::to_string(il) +
                                  " needs n_head_kv, head_dim_k and head_dim_v >= 1");
    }
    (void)spec.n_embd_k_gqa(static_cast<int32_t>(il));  // overflow -> invalid_arg
    (void)spec.n_embd_v_gqa(static_cast<int32_t>(il));
    check_block_alignment(type_k, l.head_dim_k, il, "head_dim_k");
    check_block_alignment(type_v, l.head_dim_v, il, "head_dim_v");
    if (spec.rope && static_cast<uint32_t>(spec.rope->n_rot) > l.head_dim_k) {
      fail(errc::invalid_arg, "rope.n_rot = " + std::to_string(spec.rope->n_rot) +
                                  " exceeds head_dim_k of layer " + std::to_string(il));
    }
  }
  if (any_swa && (spec.swa == swa_type::none || spec.n_swa == 0)) {
    fail(errc::invalid_arg, "attn_swa layers need swa != none and n_swa >= 1");
  }

  // --- options: only "<prefix>.<name>" keys
  for (const auto& [key, value] : options) {
    const size_t dot = key.find('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 == key.size()) {
      fail(errc::invalid_arg, "option key '" + key +
                                  "' must have the form <prefix>.<name>; unprefixed keys are "
                                  "reserved");
    }
  }
}

void check_known_options(const option_bag& options, std::string_view prefix,
                         std::initializer_list<std::string_view> known) {
  for (const auto& [key, value] : options) {
    const std::string_view k = key;
    if (k.size() <= prefix.size() + 1 || k.substr(0, prefix.size()) != prefix ||
        k[prefix.size()] != '.') {
      continue;  // other prefix
    }
    const std::string_view name = k.substr(prefix.size() + 1);
    bool found = false;
    for (const std::string_view n : known) {
      found = found || n == name;
    }
    if (!found) {
      throw error(errc::invalid_arg, "unknown option '" + key + "'");
    }
  }
}

}  // namespace babe::kv
