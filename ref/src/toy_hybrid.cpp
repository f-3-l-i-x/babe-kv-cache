#include <babe_kv/error.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/toy_hybrid.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

namespace babe::kv::ref {

namespace {

[[noreturn]] void fail(const std::string& msg) {
  throw error(errc::internal, "toy_hybrid::decode: " + msg);
}

uint32_t count(const std::vector<bool>& v, bool value) {
  return static_cast<uint32_t>(std::count(v.begin(), v.end(), value));
}

toy_config attn_config(const toy_hybrid_config& c) {
  if (count(c.recurrent, false) == 0 || count(c.recurrent, true) == 0) {
    throw error(errc::invalid_arg,
                "toy_hybrid: the model needs at least one attention and one recurrent layer");
  }
  toy_config t;
  t.n_layer = count(c.recurrent, false);
  t.n_embd = c.n_embd;
  t.n_head = c.n_head;
  t.n_head_kv = c.n_head_kv;
  t.head_dim = c.head_dim;
  t.n_ff = c.n_ff;
  t.n_vocab = c.n_vocab;
  t.rope = c.rope;
  t.swa = c.swa;
  t.n_swa = c.n_swa;
  if (c.swa != swa_type::none) {
    t.swa_layers.assign(t.n_layer, true);
  }
  t.seed = c.seed;
  return t;
}

toy_recurrent_config recr_config(const toy_hybrid_config& c) {
  toy_recurrent_config r;
  r.n_layer = count(c.recurrent, true);
  r.n_embd = c.n_embd;
  r.d_inner = c.d_inner;
  r.d_conv = c.d_conv;
  r.d_state = c.d_state;
  r.n_vocab = c.n_vocab;
  r.seed = c.seed ^ 0x5DEECE66DULL;  // other weights than the attention layers
  return r;
}

}  // namespace

toy_hybrid::toy_hybrid(toy_hybrid_config cfg)
    : cfg_(std::move(cfg)), attn_(attn_config(cfg_)), recr_(recr_config(cfg_)) {
  uint32_t na = 0;
  uint32_t nr = 0;
  for (const bool r : cfg_.recurrent) {
    local_.push_back(r ? nr++ : na++);
  }
}

model_memory_spec toy_hybrid::spec() const {
  model_memory_spec s;
  s.arch = "toy_hybrid";
  for (uint32_t il = 0; il < n_layer(); ++il) {
    layer_spec l;
    if (is_recr(il)) {
      l.kind = layer_kind::recurrent;
      l.n_embd_r = recr_.n_embd_r();
      l.n_embd_s = recr_.n_embd_s();
    } else {
      l.kind = cfg_.swa != swa_type::none ? layer_kind::attn_swa : layer_kind::attn_full;
      l.n_head_kv = cfg_.n_head_kv;
      l.head_dim_k = cfg_.head_dim;
      l.head_dim_v = cfg_.head_dim;
    }
    s.layers.push_back(l);
  }
  s.rope = rope_spec{cfg_.rope.n_rot, cfg_.rope.mode, cfg_.rope.freq_base, cfg_.rope.freq_scale};
  if (cfg_.swa != swa_type::none) {
    s.swa = cfg_.swa;
    s.n_swa = cfg_.n_swa;
  }
  return s;
}

// ---------------------------------------------------------------------------
// oracles

std::vector<std::vector<float>> toy_hybrid::forward_full(std::span<const int32_t> tokens,
                                                         std::span<const pos_t> pos) const {
  if (tokens.size() != pos.size()) {
    throw error(errc::invalid_arg, "toy_hybrid::forward_full: tokens and positions differ");
  }
  for (size_t i = 0; i < pos.size(); ++i) {
    if (pos[i] < 0 || (i > 0 && pos[i] <= pos[i - 1])) {
      throw error(errc::invalid_arg,
                  "toy_hybrid::forward_full: positions must be >= 0 and increase strictly");
    }
  }
  const auto n = static_cast<uint32_t>(tokens.size());
  const uint32_t n_embd = cfg_.n_embd;
  std::vector<float> x(static_cast<size_t>(n) * n_embd);
  for (uint32_t t = 0; t < n; ++t) {
    attn_.embed(tokens[t], x.data() + static_cast<size_t>(t) * n_embd);
  }
  std::vector<float> q(static_cast<size_t>(n) * n_q());
  std::vector<float> k(static_cast<size_t>(n) * n_kv());
  std::vector<float> v(static_cast<size_t>(n) * n_kv());
  std::vector<float> mask(static_cast<size_t>(n) * n);
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  for (uint32_t il = 0; il < n_layer(); ++il) {
    const uint32_t l = local(il);
    if (is_recr(il)) {
      // every state starts at zero; the tokens in order
      std::vector<float> r(recr_.n_embd_r(), 0.0F);
      std::vector<float> s(recr_.n_embd_s(), 0.0F);
      for (uint32_t t = 0; t < n; ++t) {
        recr_.step(l, x.data() + static_cast<size_t>(t) * n_embd, r.data(), s.data());
      }
      continue;
    }
    for (uint32_t t = 0; t < n; ++t) {
      attn_.qkv(l, x.data() + static_cast<size_t>(t) * n_embd, pos[t],
                q.data() + static_cast<size_t>(t) * n_q(),
                k.data() + static_cast<size_t>(t) * n_kv(),
                v.data() + static_cast<size_t>(t) * n_kv());
    }
    for (uint32_t t = 0; t < n; ++t) {
      for (uint32_t j = 0; j < n; ++j) {
        const bool visible = pos[j] <= pos[t] && !attn_.swa_masked(pos[j], pos[t]);
        mask[static_cast<size_t>(t) * n + j] = visible ? 0.0F : neg_inf;
      }
    }
    attention_args a;
    a.q = q.data();
    a.n_tokens = n;
    a.n_head = cfg_.n_head;
    const std::array<int64_t, 4> ne{cfg_.head_dim, cfg_.n_head_kv, n, 1};
    a.k = tensor_view::contiguous(k.data(), dtype::f32, ne);
    a.v = tensor_view::contiguous(v.data(), dtype::f32, ne);
    a.mask = mask.data();
    a.mask_row_stride = n;
    a.scale = default_scale(cfg_.head_dim);
    const attention_result r = attention(a, attention_mode::skipping);
    for (uint32_t t = 0; t < n; ++t) {
      attn_.finish_layer(l, r.out.data() + static_cast<size_t>(t) * n_q(),
                         x.data() + static_cast<size_t>(t) * n_embd);
    }
  }
  std::vector<std::vector<float>> out(n, std::vector<float>(n_embd));
  for (uint32_t t = 0; t < n; ++t) {
    attn_.output(x.data() + static_cast<size_t>(t) * n_embd, out[t].data());
  }
  return out;
}

std::vector<std::vector<float>> toy_hybrid::forward_full(std::span<const int32_t> tokens) const {
  std::vector<pos_t> pos(tokens.size());
  for (size_t i = 0; i < pos.size(); ++i) {
    pos[i] = static_cast<pos_t>(i);
  }
  return forward_full(tokens, pos);
}

std::vector<std::vector<float>> toy_hybrid::forward_shifted(std::span<const int32_t> history,
                                                            pos_t n_keep, pos_t n_discard,
                                                            std::span<const int32_t> after) const {
  const auto n_hist = static_cast<pos_t>(history.size());
  if (n_keep < 0 || n_discard < 0 || static_cast<int64_t>(n_keep) + n_discard > n_hist) {
    throw error(errc::invalid_arg, "toy_hybrid::forward_shifted: range outside the history");
  }
  // the memory of one sequence, written without cells: per attention layer
  // the (position, k, v) of every token it still holds, per recurrent layer
  // the states
  struct entry {
    pos_t pos;
    std::vector<float> k;
    std::vector<float> v;
  };
  std::vector<std::vector<entry>> kv(n_layer());
  std::vector<std::vector<float>> r(n_layer());
  std::vector<std::vector<float>> s(n_layer());
  for (uint32_t il = 0; il < n_layer(); ++il) {
    if (is_recr(il)) {
      r[il].assign(recr_.n_embd_r(), 0.0F);
      s[il].assign(recr_.n_embd_s(), 0.0F);
    }
  }
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  const uint32_t n_embd = cfg_.n_embd;
  // one token through every layer; returns its output
  const auto token = [&](int32_t id, pos_t p) {
    std::vector<float> x(n_embd);
    attn_.embed(id, x.data());
    for (uint32_t il = 0; il < n_layer(); ++il) {
      const uint32_t l = local(il);
      if (is_recr(il)) {
        recr_.step(l, x.data(), r[il].data(), s[il].data());
        continue;
      }
      std::vector<float> q(n_q());
      entry e{p, std::vector<float>(n_kv()), std::vector<float>(n_kv())};
      attn_.qkv(l, x.data(), p, q.data(), e.k.data(), e.v.data());
      kv[il].push_back(std::move(e));
      const auto n = static_cast<uint32_t>(kv[il].size());
      std::vector<float> k(static_cast<size_t>(n) * n_kv());
      std::vector<float> v(static_cast<size_t>(n) * n_kv());
      std::vector<float> mask(n);
      for (uint32_t j = 0; j < n; ++j) {
        const entry& o = kv[il][j];
        std::copy(o.k.begin(), o.k.end(), k.begin() + static_cast<ptrdiff_t>(j) * n_kv());
        std::copy(o.v.begin(), o.v.end(), v.begin() + static_cast<ptrdiff_t>(j) * n_kv());
        mask[j] = o.pos <= p && !attn_.swa_masked(o.pos, p) ? 0.0F : neg_inf;
      }
      attention_args a;
      a.q = q.data();
      a.n_tokens = 1;
      a.n_head = cfg_.n_head;
      const std::array<int64_t, 4> ne{cfg_.head_dim, cfg_.n_head_kv, n, 1};
      a.k = tensor_view::contiguous(k.data(), dtype::f32, ne);
      a.v = tensor_view::contiguous(v.data(), dtype::f32, ne);
      a.mask = mask.data();
      a.mask_row_stride = n;
      a.scale = default_scale(cfg_.head_dim);
      const attention_result res = attention(a, attention_mode::skipping);
      attn_.finish_layer(l, res.out.data(), x.data());
    }
    std::vector<float> out(n_embd);
    attn_.output(x.data(), out.data());
    return out;
  };
  for (pos_t p = 0; p < n_hist; ++p) {
    static_cast<void>(token(history[static_cast<size_t>(p)], p));
  }
  if (n_discard > 0) {
    // the context shift of the attention layers: drop, move, rotate
    for (uint32_t il = 0; il < n_layer(); ++il) {
      std::vector<entry>& list = kv[il];
      std::erase_if(list,
                    [&](const entry& e) { return e.pos >= n_keep && e.pos < n_keep + n_discard; });
      for (entry& e : list) {
        if (e.pos >= n_keep + n_discard) {
          e.pos -= n_discard;
          for (uint32_t h = 0; h < cfg_.n_head_kv; ++h) {
            rope_f32(e.k.data() + static_cast<size_t>(h) * cfg_.head_dim, cfg_.head_dim, -n_discard,
                     cfg_.rope);
          }
        }
      }
    }
  }
  std::vector<std::vector<float>> out;
  for (size_t i = 0; i < after.size(); ++i) {
    out.push_back(token(after[i], n_hist - n_discard + static_cast<pos_t>(i)));
  }
  return out;
}

// ---------------------------------------------------------------------------
// decode through a memory

toy_hybrid_result toy_hybrid::decode(memory_i& mem, batch_allocr& balloc,
                                     std::span<const toy_hybrid_token> batch,
                                     const toy_hybrid_options& opt) const {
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

  toy_hybrid_result res;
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
    attn_context_i* a = ctx->attn();
    recr_context_i* rc = ctx->recr();
    if (a == nullptr || rc == nullptr) {
      fail("the context lacks the attention or the recurrent view");
    }
    if (ub.n_seqs == 0 || ub.n_seq_tokens * ub.n_seqs != ub.n_tokens) {
      fail("the ubatch is not an equal split");
    }
    const uint32_t n = ub.n_tokens;
    std::vector<float> x(static_cast<size_t>(n) * n_embd);
    for (uint32_t i = 0; i < n; ++i) {
      attn_.embed(batch[ub.batch_idx[i]].id, x.data() + static_cast<size_t>(i) * n_embd);
    }
    // the state cell of every sequence set (its first sequence)
    std::vector<int32_t> cells(ub.n_seqs);
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      const seq_id_t q = ub.seq_id[static_cast<size_t>(s) * ub.n_seq_tokens][0];
      const int32_t k = ub.seq_idx[static_cast<size_t>(q)];
      cells[s] = k < 0 ? -1 : rc->cell(static_cast<uint32_t>(k));
      if (cells[s] < 0) {
        fail("no cell for sequence " + std::to_string(q));
      }
    }
    std::vector<float> q(static_cast<size_t>(n) * n_q());
    std::vector<float> k(static_cast<size_t>(n) * n_kv());
    std::vector<float> v(static_cast<size_t>(n) * n_kv());
    std::vector<float> att(static_cast<size_t>(n) * n_q());
    for (uint32_t il = 0; il < n_layer(); ++il) {
      const auto layer = static_cast<int32_t>(il);
      const uint32_t l = local(il);
      if (is_recr(il)) {
        if (!rc->has_layer(layer)) {
          fail("recurrent layer " + std::to_string(il) + " is not in the memory");
        }
        const tensor_view rv = rc->get_r(layer);
        const tensor_view sv = rc->get_s(layer);
        if (rv.data == nullptr || sv.data == nullptr || rv.type != dtype::f32 ||
            sv.type != dtype::f32 || rv.ne[0] != recr_.n_embd_r() || sv.ne[0] != recr_.n_embd_s()) {
          fail("get_r / get_s returned no f32 view of the layer's states");
        }
        for (uint32_t s = 0; s < ub.n_seqs; ++s) {
          if (cells[s] >= rv.ne[1] || cells[s] >= sv.ne[1]) {
            fail("cell " + std::to_string(cells[s]) + " outside the state tensors");
          }
          auto* rr = reinterpret_cast<float*>(rv.row(cells[s]));
          auto* ss = reinterpret_cast<float*>(sv.row(cells[s]));
          for (uint32_t t = 0; t < ub.n_seq_tokens; ++t) {
            const uint32_t i = s * ub.n_seq_tokens + t;
            recr_.step(l, x.data() + static_cast<size_t>(i) * n_embd, rr, ss);
          }
        }
        continue;
      }
      if (!a->has_layer(layer)) {
        fail("attention layer " + std::to_string(il) + " is not in the memory");
      }
      for (uint32_t i = 0; i < n; ++i) {
        attn_.qkv(l, x.data() + static_cast<size_t>(i) * n_embd, ub.pos[i],
                  q.data() + static_cast<size_t>(i) * n_q(),
                  k.data() + static_cast<size_t>(i) * n_kv(),
                  v.data() + static_cast<size_t>(i) * n_kv());
      }
      const std::array<int64_t, 4> ne{n_kv(), n, 1, 1};
      if (!a->cpy_k(layer, tensor_view::contiguous(k.data(), dtype::f32, ne)) ||
          !a->cpy_v(layer, tensor_view::contiguous(v.data(), dtype::f32, ne))) {
        fail("cpy_k / cpy_v refused (layer " + std::to_string(il) + ")");
      }
      const uint32_t n_kv_cells = a->get_n_kv(layer);
      for (uint32_t st = 0; st < a->n_stream(); ++st) {
        const auto toks = a->stream_tokens(st);
        if (toks.empty()) {
          continue;
        }
        const auto nt = static_cast<uint32_t>(toks.size());
        std::vector<float> mask(static_cast<size_t>(nt) * n_kv_cells);
        if (!a->set_input_kq_mask(layer, st, mask.data(), n_kv_cells, mask_flags{})) {
          fail("set_input_kq_mask refused");
        }
        std::vector<float> qs(static_cast<size_t>(nt) * n_q());
        for (uint32_t t = 0; t < nt; ++t) {
          const float* src = q.data() + static_cast<size_t>(toks[t]) * n_q();
          std::copy(src, src + n_q(), qs.data() + static_cast<size_t>(t) * n_q());
        }
        attention_args args;
        args.q = qs.data();
        args.n_tokens = nt;
        args.n_head = cfg_.n_head;
        args.k = a->get_k(layer, st);
        args.v = a->get_v(layer, st);
        if (args.k.data == nullptr || args.v.data == nullptr) {
          fail("get_k / get_v returned no view");
        }
        args.mask = mask.data();
        args.mask_row_stride = n_kv_cells;
        args.scale = default_scale(cfg_.head_dim);
        const attention_result r = attention(args, opt.mode);
        for (uint32_t t = 0; t < nt; ++t) {
          const float* src = r.out.data() + static_cast<size_t>(t) * n_q();
          std::copy(src, src + n_q(), att.data() + static_cast<size_t>(toks[t]) * n_q());
        }
      }
      for (uint32_t i = 0; i < n; ++i) {
        attn_.finish_layer(l, att.data() + static_cast<size_t>(i) * n_q(),
                           x.data() + static_cast<size_t>(i) * n_embd);
      }
    }
    for (uint32_t i = 0; i < n; ++i) {
      if (ub.output[i] != 0) {
        std::vector<float>& o = res.out[ub.batch_idx[i]];
        o.resize(n_embd);
        attn_.output(x.data() + static_cast<size_t>(i) * n_embd, o.data());
      }
    }
  } while (ctx->next());
  return res;
}

}  // namespace babe::kv::ref
