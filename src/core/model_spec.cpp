#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace babe::kv {

std::string_view to_string(layer_kind k) noexcept {
  switch (k) {
    case layer_kind::none:
      return "none";
    case layer_kind::attn_full:
      return "attn_full";
    case layer_kind::attn_swa:
      return "attn_swa";
    case layer_kind::recurrent:
      return "recurrent";
    default:
      return is_vendor(k) ? "vendor" : "unknown";
  }
}

std::string_view to_string(swa_type t) noexcept {
  switch (t) {
    case swa_type::none:
      return "none";
    case swa_type::standard:
      return "standard";
    case swa_type::chunked:
      return "chunked";
    case swa_type::symmetric:
      return "symmetric";
  }
  return "unknown";
}

std::string_view to_string(memory_kind k) noexcept {
  switch (k) {
    case memory_kind::attention:
      return "attention";
    case memory_kind::attention_swa:
      return "attention_swa";
    case memory_kind::recurrent:
      return "recurrent";
    case memory_kind::hybrid:
      return "hybrid";
    case memory_kind::custom:
      return "custom";
  }
  return "unknown";
}

memory_kind model_memory_spec::classify() const {
  bool vendor = false;
  bool full = false;
  bool swa_layer = false;
  bool recr = false;
  for (size_t il = 0; il < layers.size(); ++il) {
    const layer_kind k = layers[il].kind;
    if (!is_valid(k)) {
      throw error(errc::invalid_arg, "model_memory_spec: layer " + std::to_string(il) +
                                         " has invalid kind " +
                                         std::to_string(static_cast<uint32_t>(k)));
    }
    vendor = vendor || is_vendor(k);
    full = full || k == layer_kind::attn_full;
    swa_layer = swa_layer || k == layer_kind::attn_swa;
    recr = recr || k == layer_kind::recurrent;
  }
  if (vendor) {
    return memory_kind::custom;  // rule 1
  }
  if ((full || swa_layer) && recr) {
    return memory_kind::hybrid;  // rule 2
  }
  if (recr) {
    return memory_kind::recurrent;  // rule 3
  }
  if (full && swa_layer) {
    return memory_kind::attention_swa;  // rule 4
  }
  return memory_kind::attention;  // rule 5, including pure-SWA models (S-13)
}

namespace {

const layer_spec& layer_at(const model_memory_spec& spec, int32_t il) {
  if (il < 0 || static_cast<size_t>(il) >= spec.layers.size()) {
    throw error(errc::invalid_arg, "model_memory_spec: layer index " + std::to_string(il) +
                                       " out of range [0, " + std::to_string(spec.layers.size()) +
                                       ")");
  }
  return spec.layers[static_cast<size_t>(il)];
}

uint32_t checked_embd(uint32_t n_head, uint32_t head_dim, int32_t il) {
  const uint64_t n = static_cast<uint64_t>(n_head) * head_dim;
  if (n > std::numeric_limits<uint32_t>::max()) {
    throw error(errc::invalid_arg, "model_memory_spec: n_head_kv * head_dim of layer " +
                                       std::to_string(il) + " does not fit in uint32_t");
  }
  return static_cast<uint32_t>(n);
}

// --- fingerprint: FNV-1a 64 over the canonical encoding (docs/state-format.md)
class fnv1a {
 public:
  void bytes(const void* p, size_t n) noexcept {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
      h_ ^= b[i];
      h_ *= k_prime;
    }
  }
  void u8(uint8_t v) noexcept { bytes(&v, 1); }
  void u32(uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) {
      u8(static_cast<uint8_t>(v >> (8 * i)));  // little endian, host independent
    }
  }
  void u64(uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
      u8(static_cast<uint8_t>(v >> (8 * i)));
    }
  }
  void i32(int32_t v) noexcept { u32(static_cast<uint32_t>(v)); }
  void f32(float v) noexcept { u32(std::bit_cast<uint32_t>(v)); }
  void str(std::string_view s) noexcept {
    u64(s.size());
    bytes(s.data(), s.size());
  }
  [[nodiscard]] uint64_t value() const noexcept { return h_; }

 private:
  static constexpr uint64_t k_offset = 0xcbf29ce484222325ULL;
  static constexpr uint64_t k_prime = 0x00000100000001b3ULL;
  uint64_t h_ = k_offset;
};

constexpr std::string_view k_fingerprint_tag = "babe_kv.model_memory_spec.v1";

// checked uint64 arithmetic; overflow -> error(invalid_arg)
uint64_t mul_checked(uint64_t a, uint64_t b) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
    throw error(errc::invalid_arg, "model_memory_spec::estimate_bytes: size overflows");
  }
  return a * b;
}
uint64_t add_checked(uint64_t a, uint64_t b) {
  if (b > std::numeric_limits<uint64_t>::max() - a) {
    throw error(errc::invalid_arg, "model_memory_spec::estimate_bytes: size overflows");
  }
  return a + b;
}

}  // namespace

uint32_t model_memory_spec::n_embd_k_gqa(int32_t il) const {
  const layer_spec& l = layer_at(*this, il);
  return checked_embd(l.n_head_kv, l.head_dim_k, il);
}

uint32_t model_memory_spec::n_embd_v_gqa(int32_t il) const {
  const layer_spec& l = layer_at(*this, il);
  return checked_embd(l.n_head_kv, l.head_dim_v, il);
}

uint32_t model_memory_spec::n_embd_v_gqa_max() const {
  uint32_t m = 0;
  for (size_t i = 0; i < layers.size(); ++i) {
    if (is_attention(layers[i].kind)) {
      m = std::max(m, n_embd_v_gqa(static_cast<int32_t>(i)));
    }
  }
  return m;
}

uint64_t model_memory_spec::fingerprint() const noexcept {
  fnv1a h;
  h.bytes(k_fingerprint_tag.data(), k_fingerprint_tag.size());
  h.str(arch);
  h.u64(layers.size());
  for (const layer_spec& l : layers) {
    h.u32(static_cast<uint32_t>(l.kind));
    h.u32(l.n_head_kv);
    h.u32(l.head_dim_k);
    h.u32(l.head_dim_v);
    h.u32(l.n_embd_r);
    h.u32(l.n_embd_s);
    h.i32(l.kv_reuse_from);
  }
  h.u32(static_cast<uint32_t>(swa));
  h.u32(n_swa);
  h.u32(n_pos_per_token);
  h.u8(causal ? 1 : 0);
  h.u8(alibi ? 1 : 0);
  h.u8(rope.has_value() ? 1 : 0);
  if (rope) {
    h.i32(rope->n_rot);
    h.i32(rope->mode);
    h.f32(rope->freq_base);
    h.f32(rope->freq_scale);
  }
  return h.value();
}

uint64_t model_memory_spec::estimate_bytes(const memory_params& params) const {
  params.validate(*this);
  const memory_kind kind = classify();
  if (kind == memory_kind::custom) {
    throw error(errc::unsupported,
                "model_memory_spec::estimate_bytes: the size of a custom memory is defined by "
                "its plugin");
  }

  // cells per stream of an SWA layer in an iSWA memory (plan section 7)
  uint64_t swa_cells = params.kv_size;
  if (kind == memory_kind::attention_swa && !params.swa_full) {
    const uint64_t want =
        static_cast<uint64_t>(n_swa) * (params.unified ? params.n_seq_max : 1) + params.n_ubatch;
    const uint64_t pad = params.n_kv_pad;
    swa_cells = std::min<uint64_t>(params.kv_size, (want + pad - 1) / pad * pad);
  }

  uint64_t total = 0;
  for (size_t i = 0; i < layers.size(); ++i) {
    const layer_spec& l = layers[i];
    const auto il = static_cast<int32_t>(i);
    if (is_attention(l.kind)) {
      const uint64_t cells = (kind == memory_kind::attention_swa && l.kind == layer_kind::attn_swa)
                                 ? swa_cells
                                 : params.kv_size;
      // a transposed V has n_embd_v_gqa_max rows in every layer (S-35)
      const uint32_t ev = params.v_trans ? n_embd_v_gqa_max() : n_embd_v_gqa(il);
      const uint64_t row =
          add_checked(row_bytes(params.type_k, n_embd_k_gqa(il)), row_bytes(params.type_v, ev));
      total = add_checked(total, mul_checked(mul_checked(row, cells), params.n_stream()));
    } else if (l.kind == layer_kind::recurrent) {
      const uint64_t row = mul_checked(static_cast<uint64_t>(l.n_embd_r) + l.n_embd_s,
                                       sizeof(float));  // r/s are always f32
      total = add_checked(total, mul_checked(row, params.rs_cells()));
    }
  }
  return total;
}

model_memory_spec model_memory_spec::transformer(uint32_t n_layer, uint32_t n_head_kv,
                                                 uint32_t head_dim) {
  model_memory_spec spec;
  spec.arch = "transformer";
  layer_spec l;
  l.kind = layer_kind::attn_full;
  l.n_head_kv = n_head_kv;
  l.head_dim_k = head_dim;
  l.head_dim_v = head_dim;
  spec.layers.assign(n_layer, l);
  return spec;
}

}  // namespace babe::kv
