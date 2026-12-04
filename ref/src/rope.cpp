#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>
#include <babe_kv_ref/rope.hpp>

#include <cmath>
#include <cstring>
#include <vector>

namespace babe::kv::ref {

namespace {

void check_params(int64_t head_dim, const rope_params& rp) {
  if (rp.n_rot <= 0 || rp.n_rot % 2 != 0 || rp.n_rot > head_dim ||
      (rp.mode != rope_mode_norm && rp.mode != rope_mode_neox)) {
    throw error(errc::invalid_arg,
                "ref::rope: invalid parameters (n_rot even, <= head_dim; "
                "mode NORM=0 or NEOX=2)");
  }
}

// cos/sin cache like ggml_rope_cache_init: cache[2k] = cos, cache[2k+1] = sin.
void rope_cache(pos_t p, const rope_params& rp, std::vector<float>& cache) {
  cache.resize(static_cast<size_t>(rp.n_rot));
  const float theta_scale = std::pow(rp.freq_base, -2.0f / static_cast<float>(rp.n_rot));
  float theta = static_cast<float>(p);
  for (int32_t i0 = 0; i0 < rp.n_rot; i0 += 2) {
    const float angle = rp.freq_scale * theta;
    cache[static_cast<size_t>(i0)] = std::cos(angle);
    cache[static_cast<size_t>(i0) + 1] = std::sin(angle);
    theta *= theta_scale;
  }
}

// Index pair (a, b) and cache slot of rotation k.
struct pair_idx {
  int64_t a, b, slot;
};

pair_idx pair_of(int32_t k32, const rope_params& rp) noexcept {
  const int64_t k = k32;
  if (rp.mode == rope_mode_norm) {
    return {2 * k, 2 * k + 1, 2 * k};
  }
  return {k, k + rp.n_rot / 2, 2 * k};
}

void rotate_f32(float* x, const std::vector<float>& cache, const rope_params& rp) noexcept {
  for (int32_t k = 0; k < rp.n_rot / 2; ++k) {
    const pair_idx pi = pair_of(k, rp);
    const float c = cache[static_cast<size_t>(pi.slot)];
    const float s = cache[static_cast<size_t>(pi.slot) + 1];
    const float x0 = x[pi.a];
    const float x1 = x[pi.b];
    x[pi.a] = x0 * c - x1 * s;
    x[pi.b] = x0 * s + x1 * c;
  }
}

uint16_t load_h(const std::byte* p) noexcept {
  uint16_t h = 0;
  std::memcpy(&h, p, sizeof h);
  return h;
}

void store_h(std::byte* p, uint16_t h) noexcept {
  std::memcpy(p, &h, sizeof h);
}

}  // namespace

void rope_f32(float* x, int64_t head_dim, pos_t p, const rope_params& rp) {
  check_params(head_dim, rp);
  std::vector<float> cache;
  rope_cache(p, rp, cache);
  rotate_f32(x, cache, rp);
}

void rope_shift_rows(tensor_view k_rows, uint32_t head_dim, std::span<const pos_t> delta,
                     const rope_params& rp) {
  const auto hd = static_cast<int64_t>(head_dim);
  check_params(hd, rp);
  const int64_t n_embd = k_rows.ne[0];
  if (k_rows.data == nullptr || !k_rows.has_dense_rows() || hd == 0 || n_embd % hd != 0 ||
      k_rows.ne[2] != 1 || k_rows.ne[3] != 1 ||
      static_cast<uint64_t>(k_rows.ne[1]) != delta.size()) {
    throw error(errc::invalid_arg, "ref::rope_shift_rows: invalid K view or delta size");
  }
  const int64_t n_head = n_embd / hd;
  std::vector<float> cache;
  std::vector<float> row(static_cast<size_t>(n_embd));

  for (int64_t c = 0; c < k_rows.ne[1]; ++c) {
    const pos_t d = delta[static_cast<size_t>(c)];
    if (d == 0) {
      continue;  // deliberate: not rotated by 0 like llama.cpp (semantics.md S-04)
    }
    rope_cache(d, rp, cache);
    std::byte* r = k_rows.row(c);
    switch (k_rows.type) {
      case dtype::f32: {
        std::memcpy(row.data(), r, row.size() * sizeof(float));
        for (int64_t h = 0; h < n_head; ++h) {
          rotate_f32(row.data() + h * hd, cache, rp);
        }
        std::memcpy(r, row.data(), row.size() * sizeof(float));
        break;
      }
      case dtype::f16: {
        // Only the rotated elements are converted, so the other dims keep
        // their exact bits (like the in-place rope on the n_rot view).
        for (int64_t h = 0; h < n_head; ++h) {
          std::byte* head = r + static_cast<size_t>(h * hd) * sizeof(uint16_t);
          for (int32_t k = 0; k < rp.n_rot / 2; ++k) {
            const pair_idx pi = pair_of(k, rp);
            std::byte* pa = head + static_cast<size_t>(pi.a) * sizeof(uint16_t);
            std::byte* pb = head + static_cast<size_t>(pi.b) * sizeof(uint16_t);
            const float cs = cache[static_cast<size_t>(pi.slot)];
            const float sn = cache[static_cast<size_t>(pi.slot) + 1];
            const float x0 = fp16_to_fp32(load_h(pa));
            const float x1 = fp16_to_fp32(load_h(pb));
            store_h(pa, fp32_to_fp16(x0 * cs - x1 * sn));
            store_h(pb, fp32_to_fp16(x0 * sn + x1 * cs));
          }
        }
        break;
      }
      case dtype::q8_0: {
        const int64_t nb = n_embd / qk8_0;
        std::vector<block_q8_0> blocks(static_cast<size_t>(nb));
        std::memcpy(blocks.data(), r, blocks.size() * sizeof(block_q8_0));
        dequantize_row_q8_0(blocks.data(), row.data(), n_embd);
        for (int64_t h = 0; h < n_head; ++h) {
          rotate_f32(row.data() + h * hd, cache, rp);
        }
        quantize_row_q8_0(row.data(), blocks.data(), n_embd);
        std::memcpy(r, blocks.data(), blocks.size() * sizeof(block_q8_0));
        break;
      }
    }
  }
}

}  // namespace babe::kv::ref
