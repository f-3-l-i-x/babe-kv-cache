#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>
#include <babe_kv/rope_shift.hpp>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace babe::kv {

namespace {

constexpr int32_t mode_norm = 0;  // GGML_ROPE_TYPE_NORMAL
constexpr int32_t mode_neox = 2;  // GGML_ROPE_TYPE_NEOX

void check_rope(int64_t head_dim, const rope_spec& r) {
  if (r.n_rot <= 0 || r.n_rot % 2 != 0 || r.n_rot > head_dim ||
      (r.mode != mode_norm && r.mode != mode_neox) || !std::isfinite(r.freq_base) ||
      !(r.freq_base > 0.0f) || !std::isfinite(r.freq_scale) || !(r.freq_scale > 0.0f)) {
    throw error(errc::invalid_arg,
                "rope_shift_rows: invalid RoPE parameters (n_rot even, 0 < n_rot <= head_dim, "
                "mode NORM = 0 or NEOX = 2, freq_base and freq_scale > 0)");
  }
}

// cos/sin cache like ggml_rope_cache_init: cache[2k] = cos, cache[2k + 1] = sin
// of freq_scale * p * theta_scale^k (theta_scale^k by iterated multiplication).
void rope_cache(pos_t p, const rope_spec& r, std::vector<float>& cache) {
  cache.resize(static_cast<size_t>(r.n_rot));
  const float theta_scale = std::pow(r.freq_base, -2.0f / static_cast<float>(r.n_rot));
  float theta = static_cast<float>(p);
  for (int32_t i0 = 0; i0 < r.n_rot; i0 += 2) {
    const float angle = r.freq_scale * theta;
    cache[static_cast<size_t>(i0)] = std::cos(angle);
    cache[static_cast<size_t>(i0) + 1] = std::sin(angle);
    theta *= theta_scale;
  }
}

// Element indices (a, b) of rotation k within a head and its cache slot.
struct rot_pair {
  int64_t a;
  int64_t b;
  size_t slot;
};

rot_pair pair_of(int32_t k32, const rope_spec& r) noexcept {
  const int64_t k = k32;
  const auto slot = static_cast<size_t>(2 * k);
  if (r.mode == mode_norm) {
    return {2 * k, 2 * k + 1, slot};
  }
  return {k, k + r.n_rot / 2, slot};
}

// ggml rotate_pairs in f32: dst0 = x0 cos - x1 sin, dst1 = x0 sin + x1 cos.
void rotate_head(float* x, const std::vector<float>& cache, const rope_spec& r) noexcept {
  for (int32_t k = 0; k < r.n_rot / 2; ++k) {
    const rot_pair rp = pair_of(k, r);
    const float c = cache[rp.slot];
    const float s = cache[rp.slot + 1];
    const float x0 = x[rp.a];
    const float x1 = x[rp.b];
    x[rp.a] = x0 * c - x1 * s;
    x[rp.b] = x0 * s + x1 * c;
  }
}

uint16_t load_f16(const std::byte* p) noexcept {
  uint16_t h = 0;
  std::memcpy(&h, p, sizeof h);
  return h;
}

void store_f16(std::byte* p, uint16_t h) noexcept {
  std::memcpy(p, &h, sizeof h);
}

void shift_row(std::byte* r, dtype type, int64_t n_embd, int64_t hd,
               const std::vector<float>& cache, const rope_spec& rope, std::vector<float>& row,
               std::vector<block_q8_0>& blocks) noexcept {
  const int64_t n_head = n_embd / hd;
  switch (type) {
    case dtype::f32:
      std::memcpy(row.data(), r, row.size() * sizeof(float));
      for (int64_t h = 0; h < n_head; ++h) {
        rotate_head(row.data() + h * hd, cache, rope);
      }
      std::memcpy(r, row.data(), row.size() * sizeof(float));
      break;
    case dtype::f16:
      // only the rotated elements are converted; the other dims keep their bits
      for (int64_t h = 0; h < n_head; ++h) {
        std::byte* head = r + static_cast<size_t>(h * hd) * sizeof(uint16_t);
        for (int32_t k = 0; k < rope.n_rot / 2; ++k) {
          const rot_pair rp = pair_of(k, rope);
          std::byte* pa = head + static_cast<size_t>(rp.a) * sizeof(uint16_t);
          std::byte* pb = head + static_cast<size_t>(rp.b) * sizeof(uint16_t);
          const float c = cache[rp.slot];
          const float s = cache[rp.slot + 1];
          const float x0 = fp16_to_fp32(load_f16(pa));
          const float x1 = fp16_to_fp32(load_f16(pb));
          store_f16(pa, fp32_to_fp16(x0 * c - x1 * s));
          store_f16(pb, fp32_to_fp16(x0 * s + x1 * c));
        }
      }
      break;
    case dtype::q8_0: {
      // dequantize -> rotate -> requantize the whole row (llama.cpp: ggml_cast
      // to F32, ggml_rope_ext, ggml_cpy back into the quantized K)
      const size_t nbytes = blocks.size() * sizeof(block_q8_0);
      std::memcpy(blocks.data(), r, nbytes);
      dequantize_row_q8_0(blocks.data(), row.data(), n_embd);
      for (int64_t h = 0; h < n_head; ++h) {
        rotate_head(row.data() + h * hd, cache, rope);
      }
      quantize_row_q8_0(row.data(), blocks.data(), n_embd);
      std::memcpy(r, blocks.data(), nbytes);
      break;
    }
  }
}

}  // namespace

void rope_shift_rows(tensor_view k_rows, uint32_t head_dim, std::span<const pos_t> delta,
                     const rope_spec& rope) {
  const auto hd = static_cast<int64_t>(head_dim);
  check_rope(hd, rope);
  const int64_t n_embd = k_rows.ne[0];
  const bool type_ok =
      k_rows.type == dtype::f32 || k_rows.type == dtype::f16 || k_rows.type == dtype::q8_0;
  if (k_rows.data == nullptr || !type_ok || !k_rows.has_dense_rows() || n_embd <= 0 ||
      n_embd % hd != 0 || (k_rows.type == dtype::q8_0 && n_embd % qk8_0 != 0) || k_rows.ne[1] < 0 ||
      k_rows.ne[2] != 1 || k_rows.ne[3] != 1 ||
      static_cast<uint64_t>(k_rows.ne[1]) != delta.size()) {
    throw error(errc::invalid_arg,
                "rope_shift_rows: invalid K view (ne = {n_embd_k_gqa, n_cells, 1, 1}, dense rows, "
                "f32/f16/q8_0, n_embd_k_gqa a multiple of head_dim) or delta size");
  }
  std::vector<float> cache;
  std::vector<float> row(static_cast<size_t>(n_embd));
  std::vector<block_q8_0> blocks(k_rows.type == dtype::q8_0 ? static_cast<size_t>(n_embd / qk8_0)
                                                            : 0);
  for (int64_t c = 0; c < k_rows.ne[1]; ++c) {
    const pos_t d = delta[static_cast<size_t>(c)];
    if (d == 0) {
      continue;  // the shift_fn contract: unchanged (semantics.md S-04)
    }
    rope_cache(d, rope, cache);
    shift_row(k_rows.row(c), k_rows.type, n_embd, hd, cache, rope, row, blocks);
  }
}

shift_fn rope_shift_fn(const model_memory_spec& spec) {
  std::vector<uint32_t> head_dim(spec.layers.size(), 0);
  for (size_t il = 0; il < spec.layers.size(); ++il) {
    if (is_attention(spec.layers[il].kind)) {
      head_dim[il] = spec.layers[il].head_dim_k;
    }
  }
  return [head_dim = std::move(head_dim)](int32_t il, uint32_t /*stream*/, tensor_view k_rows,
                                          std::span<const pos_t> delta, const rope_spec& rope) {
    if (il < 0 || static_cast<size_t>(il) >= head_dim.size() ||
        head_dim[static_cast<size_t>(il)] == 0) {
      throw error(errc::invalid_arg,
                  "rope_shift_fn: layer " + std::to_string(il) + " is not an attention layer");
    }
    rope_shift_rows(k_rows, head_dim[static_cast<size_t>(il)], delta, rope);
  };
}

}  // namespace babe::kv
