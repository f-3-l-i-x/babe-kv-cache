#include <babe_kv/error.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/toy_recurrent.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

namespace babe::kv::ref {

namespace {

// splitmix64: a fixed, platform-independent stream of weights (the same
// generator as toy_transformer).
class weight_stream {
 public:
  explicit weight_stream(uint64_t seed) noexcept : state_(seed) {}

  uint64_t next() noexcept {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }
  // uniform in [0, 1)
  float unit() noexcept { return static_cast<float>(next() >> 40U) * 0x1p-24F; }
  // uniform in [-a, a)
  float uniform(float a) noexcept { return (2.0F * unit() - 1.0F) * a; }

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

std::vector<float> make_uniform(weight_stream& ws, size_t n, float a) {
  std::vector<float> v(n);
  for (float& w : v) {
    w = ws.uniform(a);
  }
  return v;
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

[[noreturn]] void fail(const std::string& msg) {
  throw error(errc::internal, "toy_recurrent::decode: " + msg);
}

}  // namespace

toy_recurrent::toy_recurrent(toy_recurrent_config cfg) : cfg_(cfg) {
  const toy_recurrent_config& c = cfg_;
  if (c.n_layer == 0 || c.n_embd == 0 || c.d_inner == 0 || c.d_conv < 2 || c.d_state == 0 ||
      c.n_vocab == 0) {
    throw error(errc::invalid_arg, "toy_recurrent: inconsistent configuration");
  }
  weight_stream ws(c.seed);
  embd_ = make_uniform(ws, static_cast<size_t>(c.n_vocab) * c.n_embd, 1.0F);
  const size_t n_s = static_cast<size_t>(c.d_inner) * c.d_state;
  layers_.resize(c.n_layer);
  for (layer_weights& l : layers_) {
    l.w_in = make_matrix(ws, c.d_inner, c.n_embd);
    l.w_conv = make_uniform(ws, static_cast<size_t>(c.d_conv) * c.d_inner,
                            std::sqrt(3.0F / static_cast<float>(c.d_conv)));
    l.b_conv = make_uniform(ws, c.d_inner, 0.1F);
    l.a.resize(n_s);
    for (float& a : l.a) {
      a = 0.5F + 0.45F * ws.unit();
    }
    l.b = make_uniform(ws, n_s, 1.0F);
    l.c = make_uniform(ws, n_s, std::sqrt(3.0F / static_cast<float>(c.d_state)));
    l.d = make_uniform(ws, c.d_inner, 1.0F);
    l.w_out = make_matrix(ws, c.n_embd, c.d_inner);
  }
}

model_memory_spec toy_recurrent::spec() const {
  model_memory_spec s;
  s.arch = "toy_recurrent";
  layer_spec l;
  l.kind = layer_kind::recurrent;
  l.n_embd_r = n_embd_r();
  l.n_embd_s = n_embd_s();
  s.layers.assign(cfg_.n_layer, l);
  return s;
}

void toy_recurrent::embed(int32_t id, float* x) const {
  if (id < 0 || static_cast<uint32_t>(id) >= cfg_.n_vocab) {
    throw error(errc::invalid_arg,
                "toy_recurrent: token id " + std::to_string(id) + " outside the vocabulary");
  }
  const float* e = embd_.data() + static_cast<size_t>(id) * cfg_.n_embd;
  for (uint32_t i = 0; i < cfg_.n_embd; ++i) {
    x[i] = e[i];
  }
}

void toy_recurrent::step(uint32_t il, float* x, float* r, float* s) const {
  const layer_weights& l = layers_[il];
  const uint32_t n_in = cfg_.d_inner;
  const uint32_t n_st = cfg_.d_state;
  const uint32_t n_hist = cfg_.d_conv - 1;
  std::vector<float> h(cfg_.n_embd);
  std::vector<float> u(n_in);
  std::vector<float> c(n_in);
  std::vector<float> y(n_in);
  rmsnorm(x, cfg_.n_embd, h.data());
  matvec(l.w_in, n_in, cfg_.n_embd, h.data(), u.data());
  // conv over the window [r (oldest first), u]
  for (uint32_t i = 0; i < n_in; ++i) {
    float acc = l.b_conv[i];
    for (uint32_t k = 0; k < n_hist; ++k) {
      acc += l.w_conv[static_cast<size_t>(k) * n_in + i] * r[static_cast<size_t>(k) * n_in + i];
    }
    acc += l.w_conv[static_cast<size_t>(n_hist) * n_in + i] * u[i];
    c[i] = std::tanh(acc);
  }
  // the conv state keeps the last d_conv - 1 inputs
  for (uint32_t k = 0; k + 1 < n_hist; ++k) {
    for (uint32_t i = 0; i < n_in; ++i) {
      r[static_cast<size_t>(k) * n_in + i] = r[static_cast<size_t>(k + 1) * n_in + i];
    }
  }
  for (uint32_t i = 0; i < n_in; ++i) {
    r[static_cast<size_t>(n_hist - 1) * n_in + i] = u[i];
  }
  // SSM: s = a * s + B * c, y = C s + D c
  for (uint32_t i = 0; i < n_in; ++i) {
    float acc = l.d[i] * c[i];
    for (uint32_t j = 0; j < n_st; ++j) {
      const size_t e = static_cast<size_t>(i) * n_st + j;
      s[e] = l.a[e] * s[e] + l.b[e] * c[i];
      acc += l.c[e] * s[e];
    }
    y[i] = acc;
  }
  std::vector<float> o(cfg_.n_embd);
  matvec(l.w_out, cfg_.n_embd, n_in, y.data(), o.data());
  for (uint32_t i = 0; i < cfg_.n_embd; ++i) {
    x[i] += o[i];
  }
}

void toy_recurrent::output(const float* x, float* out) const {
  rmsnorm(x, cfg_.n_embd, out);
}

std::vector<std::vector<float>> toy_recurrent::forward_full(std::span<const int32_t> tokens) const {
  const size_t n = tokens.size();
  std::vector<std::vector<float>> r(cfg_.n_layer, std::vector<float>(n_embd_r(), 0.0F));
  std::vector<std::vector<float>> s(cfg_.n_layer, std::vector<float>(n_embd_s(), 0.0F));
  std::vector<std::vector<float>> out(n, std::vector<float>(cfg_.n_embd));
  std::vector<float> x(cfg_.n_embd);
  for (size_t t = 0; t < n; ++t) {
    embed(tokens[t], x.data());
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
      step(il, x.data(), r[il].data(), s[il].data());
    }
    output(x.data(), out[t].data());
  }
  return out;
}

toy_rec_result toy_recurrent::decode(memory_i& mem, batch_allocr& balloc,
                                     std::span<const toy_rec_token> batch,
                                     const toy_rec_options& opt) const {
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

  toy_rec_result res;
  res.out.resize(n_batch);
  memory_context_ptr ctx = mem.init_batch(balloc, opt.n_ubatch, opt.embd_all);
  res.status = ctx->get_status();
  if (res.status != memory_status::success) {
    return res;
  }
  const uint32_t n_embd = cfg_.n_embd;
  do {
    if (!ctx->apply()) {
      fail("apply() refused");
    }
    ++res.n_ubatches;
    const ubatch& ub = ctx->get_ubatch();
    recr_context_i* rc = ctx->recr();
    if (rc == nullptr) {
      fail("the context has no recurrent view");
    }
    if (ub.n_seqs == 0 || ub.n_seq_tokens * ub.n_seqs != ub.n_tokens) {
      fail("the ubatch is not an equal split");
    }
    const uint32_t n = ub.n_tokens;
    std::vector<float> x(static_cast<size_t>(n) * n_embd);
    for (uint32_t i = 0; i < n; ++i) {
      embed(batch[ub.batch_idx[i]].id, x.data() + static_cast<size_t>(i) * n_embd);
    }
    // the cell of every sequence set (its first sequence)
    std::vector<int32_t> cells(ub.n_seqs);
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      const seq_id_t q = ub.seq_id[static_cast<size_t>(s) * ub.n_seq_tokens][0];
      const int32_t k = ub.seq_idx[static_cast<size_t>(q)];
      cells[s] = k < 0 ? -1 : rc->cell(static_cast<uint32_t>(k));
      if (cells[s] < 0) {
        fail("no cell for sequence " + std::to_string(q));
      }
    }
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
      const auto layer = static_cast<int32_t>(il);
      if (!rc->has_layer(layer)) {
        fail("layer " + std::to_string(il) + " is not in the memory");
      }
      const tensor_view rv = rc->get_r(layer);
      const tensor_view sv = rc->get_s(layer);
      if (rv.data == nullptr || sv.data == nullptr || rv.type != dtype::f32 ||
          sv.type != dtype::f32 || rv.ne[0] != n_embd_r() || sv.ne[0] != n_embd_s()) {
        fail("get_r / get_s returned no f32 view of the layer's states");
      }
      for (uint32_t s = 0; s < ub.n_seqs; ++s) {
        if (cells[s] >= rv.ne[1] || cells[s] >= sv.ne[1]) {
          fail("cell " + std::to_string(cells[s]) + " outside the state tensors");
        }
        auto* r = reinterpret_cast<float*>(rv.row(cells[s]));
        auto* st = reinterpret_cast<float*>(sv.row(cells[s]));
        for (uint32_t k = 0; k < ub.n_seq_tokens; ++k) {
          const uint32_t i = s * ub.n_seq_tokens + k;
          step(il, x.data() + static_cast<size_t>(i) * n_embd, r, st);
        }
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
