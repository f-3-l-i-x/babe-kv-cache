#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/q8_0.hpp>
#include <babe_kv_ref/attention.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace babe::kv::ref {

namespace {

// Load the ne[0] elements of (i1, i2) of a view as floats.
void load_vec(const tensor_view& t, int64_t i1, int64_t i2, float* out) {
  const std::byte* base = t.row(i1, i2);
  if (t.type == dtype::q8_0) {
    block_q8_0 blk{};
    for (int64_t b = 0; b < t.ne[0] / qk8_0; ++b) {
      std::memcpy(&blk, base + static_cast<size_t>(b) * sizeof(block_q8_0), sizeof blk);
      dequantize_row_q8_0(&blk, out + b * qk8_0, qk8_0);
    }
    return;
  }
  for (int64_t j = 0; j < t.ne[0]; ++j) {
    const std::byte* p = base + static_cast<size_t>(j) * t.nb[0];
    if (t.type == dtype::f32) {
      std::memcpy(&out[j], p, sizeof(float));
    } else {
      uint16_t h = 0;
      std::memcpy(&h, p, sizeof h);
      out[j] = fp16_to_fp32(h);
    }
  }
}

void check_kv_view(const tensor_view& t, const char* what) {
  if (t.data == nullptr || !is_valid(t.type) || t.ne[3] != 1) {
    throw error(errc::invalid_arg, std::string("ref::attention: invalid ") + what + " view");
  }
  if (t.type == dtype::q8_0 && !t.has_dense_rows()) {
    throw error(errc::invalid_arg,
                std::string("ref::attention: quantized ") + what + " needs dense rows");
  }
}

}  // namespace

float default_scale(uint32_t head_dim) noexcept {
  return 1.0f / std::sqrt(static_cast<float>(head_dim));
}

attention_result attention(const attention_args& a, attention_mode mode) {
  check_kv_view(a.k, "K");
  check_kv_view(a.v, "V");
  const int64_t head_dim_k = a.k.ne[0];
  const int64_t head_dim_v = a.v.ne[0];
  const int64_t n_head_kv = a.k.ne[1];
  const int64_t n_kv = a.k.ne[2];
  if (a.q == nullptr || a.n_head == 0 || n_head_kv <= 0 || a.n_head % n_head_kv != 0 ||
      a.v.ne[1] != n_head_kv || a.v.ne[2] != n_kv ||
      (a.mask == nullptr && a.n_tokens > 0 && n_kv > 0) ||
      a.mask_row_stride < static_cast<size_t>(n_kv)) {
    throw error(errc::invalid_arg, "ref::attention: inconsistent shapes");
  }
  const auto n_head = static_cast<int64_t>(a.n_head);
  const auto n_tokens = static_cast<int64_t>(a.n_tokens);
  const int64_t group = n_head / n_head_kv;

  attention_result res;
  res.out.assign(static_cast<size_t>(n_tokens * n_head * head_dim_v), 0.0f);
  res.probs.assign(static_cast<size_t>(n_head * n_tokens * n_kv), 0.0f);

  std::vector<float> kvec(static_cast<size_t>(head_dim_k));
  std::vector<float> vvec(static_cast<size_t>(head_dim_v));
  std::vector<float> scores(static_cast<size_t>(n_kv));
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();

  for (int64_t t = 0; t < n_tokens; ++t) {
    const float* mrow = a.mask + static_cast<size_t>(t) * a.mask_row_stride;
    for (int64_t h = 0; h < n_head; ++h) {
      const int64_t hk = h / group;
      const float* qv = a.q + (t * n_head + h) * head_dim_k;
      auto visit = [&](int64_t c) { return mode == attention_mode::dense || mrow[c] != neg_inf; };

      // scores = scale * q.k + mask
      float smax = neg_inf;
      for (int64_t c = 0; c < n_kv; ++c) {
        if (!visit(c)) {
          scores[static_cast<size_t>(c)] = neg_inf;
          continue;
        }
        load_vec(a.k, hk, c, kvec.data());
        float dot = 0.0f;
        for (int64_t j = 0; j < head_dim_k; ++j) {
          dot += qv[j] * kvec[static_cast<size_t>(j)];
        }
        const float s = dot * a.scale + mrow[c];
        scores[static_cast<size_t>(c)] = s;
        smax = (s > smax || std::isnan(s)) ? s : smax;
      }

      // softmax
      float* p = res.probs.data() + (h * n_tokens + t) * n_kv;
      if (mode == attention_mode::skipping && smax == neg_inf) {
        continue;  // nothing visible: all weights stay 0, output stays 0
      }
      float sum = 0.0f;
      for (int64_t c = 0; c < n_kv; ++c) {
        const float e = visit(c) ? std::exp(scores[static_cast<size_t>(c)] - smax) : 0.0f;
        p[c] = e;
        sum += e;
      }
      for (int64_t c = 0; c < n_kv; ++c) {
        p[c] /= sum;
      }

      // out = sum_c p[c] * v[c]
      float* o = res.out.data() + (t * n_head + h) * head_dim_v;
      for (int64_t c = 0; c < n_kv; ++c) {
        if (!visit(c)) {
          continue;
        }
        load_vec(a.v, hk, c, vvec.data());
        for (int64_t j = 0; j < head_dim_v; ++j) {
          o[j] += p[c] * vvec[static_cast<size_t>(j)];
        }
      }
    }
  }
  return res;
}

}  // namespace babe::kv::ref
