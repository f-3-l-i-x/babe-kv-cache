#include <babe_kv/error.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/toy_transformer.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

namespace babe::kv::ref {

namespace {

// splitmix64: a fixed, platform-independent stream of weights.
class weight_stream {
 public:
  explicit weight_stream(uint64_t seed) noexcept : state_(seed) {}

  uint64_t next() noexcept {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }
  // uniform in [-a, a)
  float uniform(float a) noexcept {
    const auto u = static_cast<float>(next() >> 40U) * 0x1p-24F;  // [0, 1)
    return (2.0F * u - 1.0F) * a;
  }

 private:
  uint64_t state_;
};

std::vector<float> make_matrix(weight_stream& ws, uint32_t rows, uint32_t cols) {
  std::vector<float> m(static_cast<size_t>(rows) * cols);
  const float a = std::sqrt(3.0F / static_cast<float>(cols));
  for (float& w : m) {
    w = ws.uniform(a);
  }
  return m;
}

// y[r] = sum_c m[r * cols + c] * x[c]
void matvec(const std::vector<float>& m, uint32_t rows, uint32_t cols, const float* x, float* y) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* w = m.data() + static_cast<size_t>(r) * cols;
    float acc = 0.0F;
    for (uint32_t c = 0; c < cols; ++c) {
      acc += w[c] * x[c];
    }
    y[r] = acc;
  }
}

void rmsnorm(const float* x, uint32_t n, float* y) {
  float ss = 0.0F;
  for (uint32_t i = 0; i < n; ++i) {
    ss += x[i] * x[i];
  }
  const float inv = 1.0F / std::sqrt(ss / static_cast<float>(n) + 1e-5F);
  for (uint32_t i = 0; i < n; ++i) {
    y[i] = x[i] * inv;
  }
}

void fail(const std::string& msg) {
  throw error(errc::internal, "toy_transformer::decode: " + msg);
}

}  // namespace

toy_transformer::toy_transformer(toy_config cfg) : cfg_(std::move(cfg)) {
  const toy_config& c = cfg_;
  if (c.n_layer == 0 || c.n_embd == 0 || c.n_head == 0 || c.n_head_kv == 0 || c.head_dim == 0 ||
      c.n_ff == 0 || c.n_vocab == 0 || c.n_head % c.n_head_kv != 0 || c.head_dim % 2 != 0 ||
      c.rope.n_rot <= 0 || static_cast<uint32_t>(c.rope.n_rot) > c.head_dim ||
      (!c.swa_layers.empty() && c.swa_layers.size() != c.n_layer) ||
      (c.swa != swa_type::none && c.n_swa == 0)) {
    throw error(errc::invalid_arg, "toy_transformer: inconsistent configuration");
  }
  weight_stream ws(c.seed);
  embd_.resize(static_cast<size_t>(c.n_vocab) * c.n_embd);
  for (float& e : embd_) {
    e = ws.uniform(1.0F);
  }
  const uint32_t n_q = c.n_head * c.head_dim;
  const uint32_t n_kv = c.n_head_kv * c.head_dim;
  layers_.resize(c.n_layer);
  for (layer_weights& l : layers_) {
    l.wq = make_matrix(ws, n_q, c.n_embd);
    l.wk = make_matrix(ws, n_kv, c.n_embd);
    l.wv = make_matrix(ws, n_kv, c.n_embd);
    l.wo = make_matrix(ws, c.n_embd, n_q);
    l.w1 = make_matrix(ws, c.n_ff, c.n_embd);
    l.w2 = make_matrix(ws, c.n_embd, c.n_ff);
  }
}

model_memory_spec toy_transformer::spec() const {
  model_memory_spec s = model_memory_spec::transformer(cfg_.n_layer, cfg_.n_head_kv, cfg_.head_dim);
  s.arch = "toy_transformer";
  s.rope = rope_spec{cfg_.rope.n_rot, cfg_.rope.mode, cfg_.rope.freq_base, cfg_.rope.freq_scale};
  bool any_swa = false;
  for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
    if (is_swa_layer(il)) {
      s.layers[il].kind = layer_kind::attn_swa;
      any_swa = true;
    }
  }
  if (any_swa) {
    s.swa = cfg_.swa;
    s.n_swa = cfg_.n_swa;
  }
  return s;
}

bool toy_transformer::is_swa_layer(uint32_t il) const noexcept {
  return cfg_.swa != swa_type::none && il < cfg_.swa_layers.size() && cfg_.swa_layers[il];
}

// Written from the definition (llama_hparams::is_masked_swa, plan 6.2).
bool toy_transformer::swa_masked(pos_t p_cell, pos_t p_tok) const noexcept {
  const int64_t d = static_cast<int64_t>(p_tok) - p_cell;
  const auto n = static_cast<int64_t>(cfg_.n_swa);
  switch (cfg_.swa) {
    case swa_type::none:
      return false;
    case swa_type::standard:
      return d >= n;
    case swa_type::chunked:
      return p_cell < (p_tok / n) * n;
    case swa_type::symmetric:
      return d < -(n / 2) || d > n / 2;
  }
  return false;
}

void toy_transformer::embed(int32_t id, float* x) const {
  if (id < 0 || static_cast<uint32_t>(id) >= cfg_.n_vocab) {
    throw error(errc::invalid_arg,
                "toy_transformer: token id " + std::to_string(id) + " outside the vocabulary");
  }
  const float* e = embd_.data() + static_cast<size_t>(id) * cfg_.n_embd;
  for (uint32_t i = 0; i < cfg_.n_embd; ++i) {
    x[i] = e[i];
  }
}

void toy_transformer::qkv(uint32_t il, const float* x, pos_t pos, float* q, float* k,
                          float* v) const {
  const layer_weights& l = layers_[il];
  std::vector<float> h(cfg_.n_embd);
  rmsnorm(x, cfg_.n_embd, h.data());
  matvec(l.wq, cfg_.n_head * cfg_.head_dim, cfg_.n_embd, h.data(), q);
  matvec(l.wk, n_embd_kv(), cfg_.n_embd, h.data(), k);
  matvec(l.wv, n_embd_kv(), cfg_.n_embd, h.data(), v);
  for (uint32_t hd = 0; hd < cfg_.n_head; ++hd) {
    rope_f32(q + static_cast<size_t>(hd) * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope);
  }
  for (uint32_t hd = 0; hd < cfg_.n_head_kv; ++hd) {
    rope_f32(k + static_cast<size_t>(hd) * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope);
  }
}

void toy_transformer::finish_layer(uint32_t il, const float* attn, float* x) const {
  const layer_weights& l = layers_[il];
  const uint32_t n = cfg_.n_embd;
  std::vector<float> tmp(n);
  matvec(l.wo, n, cfg_.n_head * cfg_.head_dim, attn, tmp.data());
  for (uint32_t i = 0; i < n; ++i) {
    x[i] += tmp[i];
  }
  std::vector<float> h(n);
  std::vector<float> f(cfg_.n_ff);
  rmsnorm(x, n, h.data());
  matvec(l.w1, cfg_.n_ff, n, h.data(), f.data());
  for (float& a : f) {
    a = std::tanh(a);
  }
  matvec(l.w2, n, cfg_.n_ff, f.data(), tmp.data());
  for (uint32_t i = 0; i < n; ++i) {
    x[i] += tmp[i];
  }
}

void toy_transformer::output(const float* x, float* out) const {
  rmsnorm(x, cfg_.n_embd, out);
}

std::vector<std::vector<float>> toy_transformer::forward_full(std::span<const int32_t> tokens,
                                                              std::span<const pos_t> pos) const {
  if (tokens.size() != pos.size()) {
    throw error(errc::invalid_arg, "toy_transformer::forward_full: tokens and positions differ");
  }
  for (size_t i = 1; i < pos.size(); ++i) {
    if (pos[i] <= pos[i - 1]) {
      throw error(errc::invalid_arg,
                  "toy_transformer::forward_full: positions must increase strictly");
    }
  }
  return forward_at(tokens, pos);
}

std::vector<std::vector<float>> toy_transformer::forward_at(std::span<const int32_t> tokens,
                                                            std::span<const pos_t> pos) const {
  if (tokens.size() != pos.size()) {
    throw error(errc::invalid_arg, "toy_transformer::forward_at: tokens and positions differ");
  }
  for (const pos_t p : pos) {
    if (p < 0) {
      throw error(errc::invalid_arg, "toy_transformer::forward_at: negative position");
    }
  }
  const auto n = static_cast<uint32_t>(tokens.size());
  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t n_q = cfg_.n_head * cfg_.head_dim;
  const uint32_t n_kv = n_embd_kv();
  std::vector<float> x(static_cast<size_t>(n) * n_embd);
  for (uint32_t t = 0; t < n; ++t) {
    embed(tokens[t], x.data() + static_cast<size_t>(t) * n_embd);
  }
  std::vector<float> q(static_cast<size_t>(n) * n_q);
  std::vector<float> k(static_cast<size_t>(n) * n_kv);
  std::vector<float> v(static_cast<size_t>(n) * n_kv);
  std::vector<float> mask(static_cast<size_t>(n) * n);
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
    for (uint32_t t = 0; t < n; ++t) {
      qkv(il, x.data() + static_cast<size_t>(t) * n_embd, pos[t],
          q.data() + static_cast<size_t>(t) * n_q, k.data() + static_cast<size_t>(t) * n_kv,
          v.data() + static_cast<size_t>(t) * n_kv);
    }
    const bool swa = is_swa_layer(il);
    for (uint32_t t = 0; t < n; ++t) {
      for (uint32_t j = 0; j < n; ++j) {
        const bool visible = pos[j] <= pos[t] && !(swa && swa_masked(pos[j], pos[t]));
        mask[static_cast<size_t>(t) * n + j] = visible ? 0.0F : neg_inf;
      }
    }
    const std::array<int64_t, 4> ne{cfg_.head_dim, cfg_.n_head_kv, n, 1};
    attention_args a;
    a.q = q.data();
    a.n_tokens = n;
    a.n_head = cfg_.n_head;
    a.k = tensor_view::contiguous(k.data(), dtype::f32, ne);
    a.v = tensor_view::contiguous(v.data(), dtype::f32, ne);
    a.mask = mask.data();
    a.mask_row_stride = n;
    a.scale = default_scale(cfg_.head_dim);
    const attention_result r = attention(a, attention_mode::skipping);
    for (uint32_t t = 0; t < n; ++t) {
      finish_layer(il, r.out.data() + static_cast<size_t>(t) * n_q,
                   x.data() + static_cast<size_t>(t) * n_embd);
    }
  }
  std::vector<std::vector<float>> out(n, std::vector<float>(n_embd));
  for (uint32_t t = 0; t < n; ++t) {
    output(x.data() + static_cast<size_t>(t) * n_embd, out[t].data());
  }
  return out;
}

std::vector<std::vector<float>> toy_transformer::forward_full(
    std::span<const int32_t> tokens) const {
  std::vector<pos_t> pos(tokens.size());
  for (size_t i = 0; i < pos.size(); ++i) {
    pos[i] = static_cast<pos_t>(i);
  }
  return forward_full(tokens, pos);
}

toy_decode_result toy_transformer::decode(memory_i& mem, batch_allocr& balloc,
                                          std::span<const toy_token> batch,
                                          const toy_run_options& opt) const {
  const auto n_batch = static_cast<uint32_t>(batch.size());
  std::vector<pos_t> pos(n_batch);
  std::vector<int32_t> n_seq_id(n_batch);
  std::vector<const seq_id_t*> seq_ptr(n_batch);
  std::vector<int8_t> outputs(n_batch);
  for (uint32_t i = 0; i < n_batch; ++i) {
    pos[i] = batch[i].pos;
    n_seq_id[i] = static_cast<int32_t>(batch[i].seqs.size());
    seq_ptr[i] = batch[i].seqs.data();
    outputs[i] = batch[i].output ? 1 : 0;
  }
  const batch_view view{n_batch, pos.data(), n_seq_id.data(), seq_ptr.data(), outputs.data()};
  balloc.init(view, &mem, opt.n_seq_max, false);

  toy_decode_result res;
  res.out.resize(n_batch);
  memory_context_ptr ctx = mem.init_batch(balloc, opt.n_ubatch, opt.embd_all);
  res.status = ctx->get_status();
  if (res.status != memory_status::success) {
    return res;
  }

  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t n_q = cfg_.n_head * cfg_.head_dim;
  const uint32_t n_kv = n_embd_kv();
  do {
    if (!ctx->apply()) {
      fail("apply() refused");
    }
    ++res.n_ubatches;
    const ubatch& ub = ctx->get_ubatch();
    attn_context_i* a = ctx->attn();
    if (a == nullptr) {
      fail("the context has no attention view");
    }
    const uint32_t n = ub.n_tokens;
    std::vector<float> x(static_cast<size_t>(n) * n_embd);
    for (uint32_t i = 0; i < n; ++i) {
      embed(batch[ub.batch_idx[i]].id, x.data() + static_cast<size_t>(i) * n_embd);
    }
    std::vector<float> q(static_cast<size_t>(n) * n_q);
    std::vector<float> k(static_cast<size_t>(n) * n_kv);
    std::vector<float> v(static_cast<size_t>(n) * n_kv);
    std::vector<uint16_t> k16;
    std::vector<uint16_t> v16;
    std::vector<float> attn(static_cast<size_t>(n) * n_q);
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
      const auto layer = static_cast<int32_t>(il);
      if (!a->has_layer(layer)) {
        fail("layer " + std::to_string(il) + " is not in the memory");
      }
      for (uint32_t i = 0; i < n; ++i) {
        qkv(il, x.data() + static_cast<size_t>(i) * n_embd, ub.pos[i],
            q.data() + static_cast<size_t>(i) * n_q, k.data() + static_cast<size_t>(i) * n_kv,
            v.data() + static_cast<size_t>(i) * n_kv);
      }
      // K/V of the ubatch into the cache
      const std::array<int64_t, 4> ne =
          opt.heads_3d ? std::array<int64_t, 4>{cfg_.head_dim, cfg_.n_head_kv, n, 1}
                       : std::array<int64_t, 4>{n_kv, n, 1, 1};
      tensor_view k_cur;
      tensor_view v_cur;
      if (opt.cur_type == dtype::f16) {
        k16.resize(k.size());
        v16.resize(v.size());
        for (size_t e = 0; e < k.size(); ++e) {
          k16[e] = fp32_to_fp16(k[e]);
          v16[e] = fp32_to_fp16(v[e]);
        }
        k_cur = tensor_view::contiguous(k16.data(), dtype::f16, ne);
        v_cur = tensor_view::contiguous(v16.data(), dtype::f16, ne);
      } else {
        k_cur = tensor_view::contiguous(k.data(), dtype::f32, ne);
        v_cur = tensor_view::contiguous(v.data(), dtype::f32, ne);
      }
      if (!a->cpy_k(layer, k_cur) || !a->cpy_v(layer, v_cur)) {
        fail("cpy_k / cpy_v refused (layer " + std::to_string(il) + ")");
      }
      // attention per stream
      const uint32_t n_kv_cells = a->get_n_kv(layer);
      for (uint32_t s = 0; s < a->n_stream(); ++s) {
        const auto toks = a->stream_tokens(s);
        if (toks.empty()) {
          continue;
        }
        const auto nt = static_cast<uint32_t>(toks.size());
        std::vector<float> mask(static_cast<size_t>(nt) * n_kv_cells);
        if (!a->set_input_kq_mask(layer, s, mask.data(), n_kv_cells, mask_flags{})) {
          fail("set_input_kq_mask refused");
        }
        std::vector<float> qs(static_cast<size_t>(nt) * n_q);
        for (uint32_t r = 0; r < nt; ++r) {
          const float* src = q.data() + static_cast<size_t>(toks[r]) * n_q;
          std::copy(src, src + n_q, qs.data() + static_cast<size_t>(r) * n_q);
        }
        attention_args args;
        args.q = qs.data();
        args.n_tokens = nt;
        args.n_head = cfg_.n_head;
        args.k = a->get_k(layer, s);
        args.v = a->get_v(layer, s);
        if (args.k.data == nullptr || args.v.data == nullptr) {
          fail("get_k / get_v returned no view");
        }
        args.mask = mask.data();
        args.mask_row_stride = n_kv_cells;
        args.scale = default_scale(cfg_.head_dim);
        const attention_result r = attention(args, opt.mode);
        for (uint32_t t = 0; t < nt; ++t) {
          const float* src = r.out.data() + static_cast<size_t>(t) * n_q;
          std::copy(src, src + n_q, attn.data() + static_cast<size_t>(toks[t]) * n_q);
        }
      }
      for (uint32_t i = 0; i < n; ++i) {
        finish_layer(il, attn.data() + static_cast<size_t>(i) * n_q,
                     x.data() + static_cast<size_t>(i) * n_embd);
      }
    }
    for (uint32_t i = 0; i < n; ++i) {
      if (ub.output[i] != 0) {
        std::vector<float>& o = res.out[ub.batch_idx[i]];
        o.resize(n_embd);
        output(x.data() + static_cast<size_t>(i) * n_embd, o.data());
      }
    }
  } while (ctx->next());
  return res;
}

}  // namespace babe::kv::ref
