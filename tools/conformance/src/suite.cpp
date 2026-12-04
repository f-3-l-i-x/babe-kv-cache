// Conformance suite C-01..C-15 (see suite.hpp and docs/plan.md 13.5).
#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/c/babe_kv_types.h>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/context_shift.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv/policies/rollback.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>
#include <babe_kv_ref/toy_hybrid.hpp>
#include <babe_kv_ref/toy_recurrent.hpp>
#include <babe_kv_ref/toy_transformer.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <babe_kv_conformance/suite.hpp>

namespace babe::kv::conformance {

std::string_view to_string(verdict v) noexcept {
  switch (v) {
    case verdict::pass:
      return "PASS";
    case verdict::fail:
      return "FAIL";
    case verdict::skip:
      return "SKIP";
  }
  return "?";
}

uint32_t model_ops() {
  const char* env = std::getenv("BABE_KV_CONFORMANCE_OPS");
  if (env != nullptr && *env != '\0') {
    const unsigned long v = std::strtoul(env, nullptr, 10);
    if (v > 0 && v < 10'000'000UL) {
      return static_cast<uint32_t>(v);
    }
  }
  return 200;
}

namespace {

// ---------------------------------------------------------------------------
// reporting

struct skip_signal {
  std::string why;
};
struct abort_signal {};

class ctx {
 public:
  void expect(bool ok, const std::string& what) {
    if (!ok) {
      failures.push_back(prefix + what);
    }
  }
  /// Like expect, but ends the check on failure.
  void require(bool ok, const std::string& what) {
    if (!ok) {
      failures.push_back(prefix + what);
      throw abort_signal{};
    }
  }
  [[noreturn]] void skip(const std::string& why) { throw skip_signal{why}; }
  void note(const std::string& n) { notes.push_back(prefix + n); }

  std::string prefix;
  std::vector<std::string> failures;
  std::vector<std::string> notes;
};

template <class F>
void expect_throws(ctx& c, errc code, const std::string& what, F&& f) {
  try {
    std::forward<F>(f)();
    c.expect(false, what + ": no error (expected " + std::string(to_string(code)) + ")");
  } catch (const error& e) {
    c.expect(e.code() == code, what + ": error " + std::string(to_string(e.code())) +
                                   " (expected " + std::string(to_string(code)) + "): " + e.what());
  }
}

void check_inv(ctx& c, const memory_i& m, const std::string& when) {
  try {
    m.check_invariants();
  } catch (const std::exception& e) {
    c.expect(false, "invariants after " + when + ": " + e.what());
  }
}

std::string range_str(seq_id_t s, pos_t p0, pos_t p1) {
  return "(" + std::to_string(s) + ", " + std::to_string(p0) + ", " + std::to_string(p1) + ")";
}

std::string pos_str(const memory_i& m, seq_id_t s) {
  return std::to_string(m.seq_pos_min(s)) + ".." + std::to_string(m.seq_pos_max(s));
}

bool has(const target& t, uint64_t cap) {
  return (t.factory->caps & cap) != 0;
}

// ---------------------------------------------------------------------------
// configurations

struct config {
  model_memory_spec spec;
  memory_params params;
  std::string name;
};

/// Window of the sliding-window layers of the attention_swa configuration.
constexpr uint32_t conformance_n_swa = 4;

/// cls attention: a transformer with two attn_full layers; attention_swa:
/// layer 0 attn_full, layer 1 attn_swa with a standard window of
/// conformance_n_swa (the iSWA model); recurrent: two recurrent layers with
/// r / s widths 3 / 5 and 2 / 4 (kv_size and unified do not apply); hybrid:
/// attn_full (2 KV heads of 8), recurrent (3 / 5), attn_full, recurrent
/// (2 / 4), the attention layers with RoPE.
config make_config(memory_kind cls, uint32_t n_seq_max, bool unified, uint32_t kv_size) {
  config cfg;
  if (cls == memory_kind::hybrid) {
    cfg.spec = model_memory_spec::transformer(4, 2, 8);
    cfg.spec.arch = "conformance-hybrid";
    for (const size_t il : {size_t{1}, size_t{3}}) {
      layer_spec r;
      r.kind = layer_kind::recurrent;
      r.n_embd_r = il == 1 ? 3 : 2;
      r.n_embd_s = il == 1 ? 5 : 4;
      cfg.spec.layers[il] = r;
    }
    cfg.spec.rope = rope_spec{8, 0, 10000.0F, 1.0F};
    cfg.params.kv_size = kv_size;
    cfg.params.n_seq_max = n_seq_max;
    cfg.params.n_ubatch = 8;
    cfg.params.type_k = dtype::f32;
    cfg.params.type_v = dtype::f32;
    cfg.params.unified = unified;
    cfg.name = unified ? "unified" : (n_seq_max > 1 ? "multi-stream" : "single stream");
    return cfg;
  }
  if (cls == memory_kind::recurrent) {
    cfg.spec.arch = "conformance-recurrent";
    layer_spec a;
    a.kind = layer_kind::recurrent;
    a.n_embd_r = 3;
    a.n_embd_s = 5;
    layer_spec b = a;
    b.n_embd_r = 2;
    b.n_embd_s = 4;
    cfg.spec.layers = {a, b};
    cfg.params.kv_size = kv_size;
    cfg.params.n_seq_max = n_seq_max;
    cfg.params.n_ubatch = 8;
    cfg.params.type_k = dtype::f32;
    cfg.params.type_v = dtype::f32;
    cfg.params.unified = unified;
    cfg.name = "recurrent";
    return cfg;
  }
  cfg.spec = model_memory_spec::transformer(2, 2, 8);
  cfg.spec.arch = "conformance";
  if (cls == memory_kind::attention_swa) {
    cfg.spec.layers[1].kind = layer_kind::attn_swa;
    cfg.spec.swa = swa_type::standard;
    cfg.spec.n_swa = conformance_n_swa;
  }
  cfg.spec.rope = rope_spec{8, 0, 10000.0F, 1.0F};
  cfg.params.kv_size = kv_size;
  cfg.params.n_seq_max = n_seq_max;
  cfg.params.n_ubatch = 8;
  cfg.params.type_k = dtype::f32;
  cfg.params.type_v = dtype::f32;
  cfg.params.unified = unified;
  cfg.name = unified ? "unified" : (n_seq_max > 1 ? "multi-stream" : "single stream");
  return cfg;
}

/// nullptr (with the reason) if the target does not take the configuration:
/// the host checks the capabilities before supports() (plan 11.1).
std::unique_ptr<memory_i> create(const target& t, const config& cfg, std::string* why) {
  const memory_factory& f = *t.factory;
  const uint64_t miss = memory_registry::required_caps(cfg.spec, cfg.params) & ~f.caps;
  if (miss != 0) {
    *why = cfg.name + ": missing capabilities " + caps_to_string(miss);
    return nullptr;
  }
  std::string reason;
  if (f.supports && !f.supports(cfg.spec, cfg.params, &reason)) {
    *why = cfg.name + ": not supported: " + reason;
    return nullptr;
  }
  return f.create(cfg.spec, cfg.params);
}

/// The memory class a target is tested with: attention if it takes the
/// transformer, otherwise attention_swa if it takes the iSWA model,
/// otherwise recurrent if it takes the recurrent model, otherwise hybrid if
/// it takes the hybrid model (else attention, whose refusal the checks then
/// report as their skip reason).
memory_kind target_class(const target& t) {
  std::string why;
  for (const memory_kind k : {memory_kind::attention, memory_kind::attention_swa,
                              memory_kind::recurrent, memory_kind::hybrid}) {
    if (create(t, make_config(k, 1, false, 32), &why)) {
      return k;
    }
  }
  return memory_kind::attention;
}

bool is_recurrent(const memory_i& m) {
  return m.info().kind == memory_kind::recurrent;
}

bool is_hybrid(const memory_i& m) {
  return m.info().kind == memory_kind::hybrid;
}

/// A memory whose sequences hold a recurrent state (recurrent, hybrid): its
/// seq_rm follows the recurrent rule (S-66, D3) and its pos_min is the
/// state's position.
bool has_state(const memory_i& m) {
  return is_recurrent(m) || is_hybrid(m);
}

/// Cells a decoded token occupies: one in every child that holds attention
/// layers (two for an iSWA memory, as long as its SWA child evicts nothing,
/// which the checks that use this ensure).
uint32_t cells_per_token(const memory_i& m) {
  return m.info().kind == memory_kind::attention_swa ? 2U : 1U;
}

/// Cells used by n_seqs sequences of n_tokens tokens in all (unshared): one
/// state per sequence in a recurrent memory, one attention cell per token
/// and one state per sequence in a hybrid memory, cells_per_token per token
/// otherwise.
uint32_t cells_of(const memory_i& m, uint32_t n_tokens, uint32_t n_seqs) {
  if (is_hybrid(m)) {
    return n_tokens + n_seqs;
  }
  return is_recurrent(m) ? n_seqs : n_tokens * cells_per_token(m);
}

std::unique_ptr<memory_i> create_or_fail(ctx& c, const target& t, const config& cfg) {
  std::string why;
  auto m = create(t, cfg, &why);
  c.require(m != nullptr, "cannot create a second instance: " + why);
  return m;
}

/// Runs fn(memory, config) for every stream layout the target supports:
/// one unified stream and one stream per sequence (with n_seq_max == 1 only
/// the single stream). Skips the check if no layout is supported.
template <class F>
void for_each_layout(ctx& c, const target& t, uint32_t n_seq_max, uint32_t kv_size, const F& fn) {
  std::vector<std::string> why;
  int ran = 0;
  const memory_kind cls = target_class(t);
  for (const bool unified : {true, false}) {
    if (unified && (n_seq_max == 1 || cls == memory_kind::recurrent)) {
      // n_seq_max == 1: one non-unified stream; otherwise both layouts; a
      // recurrent memory has no streams (one configuration)
      continue;
    }
    const config cfg = make_config(cls, n_seq_max, unified, kv_size);
    std::string reason;
    auto mem = create(t, cfg, &reason);
    if (!mem) {
      why.push_back(reason);
      continue;
    }
    ++ran;
    c.prefix = "[" + cfg.name + "] ";
    fn(*mem, cfg);
    c.prefix.clear();
  }
  if (ran == 0) {
    std::string all;
    for (const std::string& w : why) {
      all += (all.empty() ? "" : "; ") + w;
    }
    c.skip("no supported layout (" + all + ")");
  }
  for (const std::string& w : why) {
    c.note("layout skipped: " + w);
  }
}

// ---------------------------------------------------------------------------
// engine: batches through init_batch / apply with K/V writes

struct tok {
  pos_t pos = 0;
  std::vector<seq_id_t> seqs{0};
};

std::vector<tok> run_of(seq_id_t s, pos_t p0, uint32_t n) {
  std::vector<tok> v;
  for (uint32_t i = 0; i < n; ++i) {
    v.push_back(tok{p0 + static_cast<pos_t>(i), {s}});
  }
  return v;
}

/// K/V value of element d of a token (first sequence s, position p) in
/// layer il: unique per (s, p, il, d), so rows identify their token.
float kv_value(seq_id_t s, pos_t p, int32_t il, uint32_t d, bool is_v) {
  return static_cast<float>(s) * 100.0F + static_cast<float>(p) * 0.25F + static_cast<float>(il) +
         static_cast<float>(d) * (is_v ? -0.125F : 0.0625F);
}

/// Deterministic K-shift: adds delta to the first element of each shifted
/// f32 row (other dtypes: metadata only).
void test_shift(int32_t /*il*/, uint32_t /*stream*/, tensor_view k, std::span<const pos_t> delta,
                const rope_spec& /*rope*/) {
  if (k.type != dtype::f32) {
    return;
  }
  for (size_t cell = 0; cell < delta.size(); ++cell) {
    if (delta[cell] != 0) {
      float x = 0.0F;
      std::byte* row = k.row(static_cast<int64_t>(cell));
      std::memcpy(&x, row, sizeof(x));
      x += static_cast<float>(delta[cell]);
      std::memcpy(row, &x, sizeof(x));
    }
  }
}

float read_f32(const tensor_view& v, int64_t i0, int64_t i1, int64_t i2) {
  float x = 0.0F;
  const auto* p = static_cast<const std::byte*>(v.data) + static_cast<size_t>(i0) * v.nb[0] +
                  static_cast<size_t>(i1) * v.nb[1] + static_cast<size_t>(i2) * v.nb[2];
  std::memcpy(&x, p, sizeof(x));
  return x;
}

class engine {
 public:
  engine(memory_i& m, const config& cfg) : m_(m), cfg_(cfg) {}

  /// llama_context::decode without the model: init, init_batch, then per
  /// ubatch apply() and the K/V writes. Returns the init_batch status.
  memory_status decode(ctx& c, const std::vector<tok>& toks, uint32_t n_ubatch = 0) {
    std::vector<pos_t> pos;
    std::vector<int32_t> n_seq;
    std::vector<const seq_id_t*> seq_ptr;
    std::vector<int8_t> out;
    for (const tok& t : toks) {
      pos.push_back(t.pos);
      n_seq.push_back(static_cast<int32_t>(t.seqs.size()));
      seq_ptr.push_back(t.seqs.data());
      out.push_back(1);
    }
    batch_view v;
    v.n_tokens = static_cast<uint32_t>(toks.size());
    v.pos = pos.data();
    v.n_seq_id = n_seq.data();
    v.seq_id = seq_ptr.data();
    v.output = out.data();
    balloc_.init(v, &m_, cfg_.params.n_seq_max, false);
    auto mctx = m_.init_batch(balloc_, n_ubatch == 0 ? cfg_.params.n_ubatch : n_ubatch, false);
    const memory_status st = mctx->get_status();
    if (st != memory_status::success) {
      return st;
    }
    do {
      c.require(mctx->apply(), "apply() of a ubatch failed");
      c.require(write_kv(*mctx), "cpy_k / cpy_v failed");
      c.require(write_states(*mctx), "the recurrent states of a ubatch could not be written");
    } while (mctx->next());
    return st;
  }

  memory_status decode_run(ctx& c, seq_id_t s, pos_t p0, uint32_t n, uint32_t n_ubatch = 0) {
    return decode(c, run_of(s, p0, n), n_ubatch);
  }

  /// Requires a successful decode.
  void must_decode(ctx& c, seq_id_t s, pos_t p0, uint32_t n, uint32_t n_ubatch = 0) {
    const memory_status st = decode_run(c, s, p0, n, n_ubatch);
    c.require(st == memory_status::success, "decode of seq " + std::to_string(s) + " at " +
                                                std::to_string(p0) + " (+" + std::to_string(n) +
                                                ") returned " + std::string(to_string(st)));
  }

  struct probe_result {
    bool ok = false;
    uint32_t visible = 0;  // visible cells of the probe token in layer 0 (incl. its own)
    uint64_t hash = 0;     // sorted K/V rows of every visible cell in every layer
  };

  /// Decodes one token of s at seq_pos_max(s) + 1, reads what it can see
  /// (mask row, K/V rows of the visible cells) and removes it again. A
  /// recurrent or hybrid memory cannot remove a decoded token (the state
  /// refuses the cut): its probe is the sequence state itself (state_write(s):
  /// the attention cells with their K/V rows, the state's position and r / s
  /// rows; visible = 1 with a state, 0 without), read without a change.
  probe_result probe(ctx& c, seq_id_t s) {
    probe_result r;
    if (has_state(m_)) {
      buffer_writer w;
      try {
        m_.state_write(w, s, state_all);
      } catch (const error& e) {
        c.require(false, std::string("probe: state_write of a sequence state: ") + e.what());
      }
      r.hash = 0xCBF29CE484222325ULL;
      for (const std::byte b : w.data()) {
        r.hash = (r.hash ^ static_cast<uint8_t>(b)) * 0x100000001B3ULL;
      }
      r.visible = m_.seq_pos_max(s) >= 0 ? 1U : 0U;
      r.ok = true;
      return r;
    }
    const pos_t p = m_.seq_pos_max(s) + 1;
    {
      const std::vector<tok> toks = run_of(s, p, 1);
      const pos_t pos = p;
      const int32_t n_seq = 1;
      const seq_id_t* seq_ptr = toks[0].seqs.data();
      const int8_t out = 1;
      batch_view v;
      v.n_tokens = 1;
      v.pos = &pos;
      v.n_seq_id = &n_seq;
      v.seq_id = &seq_ptr;
      v.output = &out;
      balloc_.init(v, &m_, cfg_.params.n_seq_max, false);
      auto mctx = m_.init_batch(balloc_, cfg_.params.n_ubatch, false);
      if (mctx->get_status() != memory_status::success) {
        return r;
      }
      c.require(mctx->apply(), "probe: apply() failed");
      c.require(write_kv(*mctx), "probe: cpy_k / cpy_v failed");
      attn_context_i* a = mctx->attn();
      c.require(a != nullptr, "probe: no attention view");
      uint32_t strm = a->n_stream();
      for (uint32_t s2 = 0; s2 < a->n_stream(); ++s2) {
        if (!a->stream_tokens(s2).empty()) {
          strm = s2;
        }
      }
      c.require(strm < a->n_stream(), "probe: the token is in no stream");
      std::vector<std::vector<float>> rows;
      for (int32_t il = 0; il < static_cast<int32_t>(cfg_.spec.layers.size()); ++il) {
        if (!a->has_layer(il)) {
          continue;
        }
        const uint32_t n_kv = a->get_n_kv(il);
        std::vector<float> mask(n_kv);
        c.require(a->set_input_kq_mask(il, strm, mask.data(), n_kv, mask_flags{true, false}),
                  "probe: set_input_kq_mask failed");
        const tensor_view k = a->get_k(il, strm);
        const tensor_view vv = a->get_v(il, strm);
        c.require(k.data != nullptr && vv.data != nullptr && k.type == dtype::f32 &&
                      vv.type == dtype::f32 && k.ne[2] >= n_kv && vv.ne[2] >= n_kv,
                  "probe: get_k / get_v returned no f32 view of n_kv cells");
        for (uint32_t j = 0; j < n_kv; ++j) {
          if (mask[j] != 0.0F) {
            continue;
          }
          if (il == 0) {
            ++r.visible;
          }
          std::vector<float> row;
          row.push_back(static_cast<float>(il));
          for (const tensor_view* t : {&k, &vv}) {
            for (int64_t h = 0; h < t->ne[1]; ++h) {
              for (int64_t d = 0; d < t->ne[0]; ++d) {
                row.push_back(read_f32(*t, d, h, j));
              }
            }
          }
          rows.push_back(std::move(row));
        }
      }
      std::sort(rows.begin(), rows.end());
      uint64_t h = 0xCBF29CE484222325ULL;
      for (const auto& row : rows) {
        for (const float x : row) {
          uint32_t bits = 0;
          std::memcpy(&bits, &x, sizeof(bits));
          for (int b = 0; b < 4; ++b) {
            h = (h ^ ((bits >> (8 * b)) & 0xFFU)) * 0x100000001B3ULL;
          }
        }
      }
      r.hash = h;
      r.ok = true;
    }
    c.require(m_.seq_rm(s, p, -1), "probe: seq_rm of the probe token was refused");
    return r;
  }

  /// init_update(test_shift) and apply(); returns the update status.
  memory_status update(ctx& c) {
    const shift_fn fn = &test_shift;
    auto u = m_.init_update(&fn, false);
    const memory_status st = u->get_status();
    if (st == memory_status::success) {
      c.require(u->apply(), "init_update: apply() failed");
    }
    return st;
  }

  batch_allocr& balloc() { return balloc_; }

 private:
  bool write_kv(memory_context_i& mctx) {
    attn_context_i* a = mctx.attn();
    if (a == nullptr) {
      return true;  // no attention layers (recurrent)
    }
    const ubatch& ub = mctx.get_ubatch();
    for (int32_t il = 0; il < static_cast<int32_t>(cfg_.spec.layers.size()); ++il) {
      if (!a->has_layer(il)) {
        continue;
      }
      for (const bool is_v : {false, true}) {
        const uint32_t n_embd = is_v ? cfg_.spec.n_embd_v_gqa(il) : cfg_.spec.n_embd_k_gqa(il);
        std::vector<float> rows(static_cast<size_t>(n_embd) * ub.n_tokens);
        for (uint32_t t = 0; t < ub.n_tokens; ++t) {
          for (uint32_t d = 0; d < n_embd; ++d) {
            rows[static_cast<size_t>(t) * n_embd + d] =
                kv_value(ub.seq_id[t][0], ub.pos[t], il, d, is_v);
          }
        }
        const tensor_view v = tensor_view::contiguous(
            rows.data(), dtype::f32, {static_cast<int64_t>(n_embd), ub.n_tokens, 1, 1});
        if (!(is_v ? a->cpy_v(il, v) : a->cpy_k(il, v))) {
          return false;
        }
      }
    }
    return true;
  }

  // the recurrent states of the ubatch's sequence sets: every token folds
  // into the rows of its set's cell, x = x * 0.5 + kv_value(first sequence,
  // position, il, d, s rows)
  bool write_states(memory_context_i& mctx) {
    recr_context_i* r = mctx.recr();
    if (r == nullptr) {
      return true;  // no recurrent layers
    }
    const ubatch& ub = mctx.get_ubatch();
    const uint32_t nst = ub.n_seq_tokens;
    if (ub.n_seqs == 0 || nst * ub.n_seqs != ub.n_tokens) {
      return false;
    }
    for (uint32_t set = 0; set < ub.n_seqs; ++set) {
      const uint32_t i0 = set * nst;
      const seq_id_t q = ub.seq_id[i0][0];
      const int32_t u = ub.seq_idx[static_cast<size_t>(q)];
      const int32_t cell = u < 0 ? -1 : r->cell(static_cast<uint32_t>(u));
      if (cell < 0) {
        return false;
      }
      for (int32_t il = 0; il < static_cast<int32_t>(cfg_.spec.layers.size()); ++il) {
        if (!r->has_layer(il)) {
          continue;
        }
        for (const bool is_s : {false, true}) {
          const tensor_view v = is_s ? r->get_s(il) : r->get_r(il);
          if (v.data == nullptr || v.type != dtype::f32 || cell >= v.ne[1]) {
            return false;
          }
          for (uint32_t k = 0; k < nst; ++k) {
            for (int64_t d = 0; d < v.ne[0]; ++d) {
              float x = read_f32(v, d, cell, 0);
              x = x * 0.5F + kv_value(ub.seq_id[i0 + k][0], ub.pos[i0 + k], il,
                                      static_cast<uint32_t>(d), is_s);
              std::memcpy(static_cast<std::byte*>(v.data) + static_cast<size_t>(d) * v.nb[0] +
                              static_cast<size_t>(cell) * v.nb[1],
                          &x, sizeof(x));
            }
          }
        }
      }
    }
    return true;
  }

  memory_i& m_;
  const config& cfg_;
  batch_allocr balloc_;
};

/// state_digest, or a skip if the target provides none.
uint64_t digest_or_skip(ctx& c, const memory_i& m) {
  try {
    return m.state_digest();
  } catch (const error& e) {
    if (e.code() == errc::unsupported) {
      c.skip(std::string("state_digest is not available: ") + e.what());
    }
    throw;
  }
}

/// state_digest, or nullopt-like 0/false if the target provides none.
bool try_digest(const memory_i& m, uint64_t* out) {
  try {
    *out = m.state_digest();
    return true;
  } catch (const error& e) {
    if (e.code() == errc::unsupported) {
      return false;
    }
    throw;
  }
}

/// The payload of state_write (needs CAP_STATE_IO).
std::vector<std::byte> payload_of(const memory_i& m, seq_id_t seq = -1) {
  buffer_writer w;
  m.state_write(w, seq, state_all);
  return w.take();
}

std::vector<std::byte> saved(const memory_i& m, const config& cfg, seq_id_t seq) {
  buffer_writer w;
  save_state(m, cfg.spec, cfg.params, w, seq, state_all);
  return w.take();
}

// ---------------------------------------------------------------------------
// C-01 fresh memory

void c01(ctx& c, const target& t) {
  for_each_layout(c, t, 2, 32, [&](memory_i& m, const config& cfg) {
    for (seq_id_t s = 0; s < static_cast<seq_id_t>(cfg.params.n_seq_max); ++s) {
      c.expect(m.seq_pos_min(s) == -1 && m.seq_pos_max(s) == -1,
               "seq " + std::to_string(s) + " of a fresh memory is " + pos_str(m, s));
    }
    c.expect(m.get_breakdown().cells_used == 0, "a fresh memory has used cells");
    c.expect(m.info().name == t.factory->name,
             "info().name '" + m.info().name + "' != factory '" + t.factory->name + "'");
    c.expect(m.info().kind == cfg.spec.classify(), "info().kind differs from the spec's class");
    c.expect(m.can_seq_rm(-1, -1, -1), "can_seq_rm(-1, -1, -1) of a fresh memory is false");
    check_inv(c, m, "creation");
  });
}

// ---------------------------------------------------------------------------
// C-02 positions after n tokens, per memory class

void c02(ctx& c, const target& t) {
  for_each_layout(c, t, 1, 32, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 10, 4);  // three ubatches
    e.must_decode(c, 0, 10, 1);
    e.must_decode(c, 0, 11, 3);
    const pos_t n = 14;
    const memory_info& info = m.info();
    if (info.kind == memory_kind::recurrent || info.kind == memory_kind::hybrid) {
      c.expect(m.seq_pos_min(0) == n - 1 && m.seq_pos_max(0) == n - 1,
               "recurrent / hybrid after 14 tokens: " + pos_str(m, 0) + " (expected 13..13)");
    } else {
      c.expect(m.seq_pos_max(0) == n - 1, "pos_max after 14 tokens: " + pos_str(m, 0));
      if (info.swa == swa_type::none) {
        c.expect(m.seq_pos_min(0) == 0, "pos_min after 14 tokens: " + pos_str(m, 0));
      } else {
        // the window of the next token is kept (pos_min <= n - n_swa); an
        // iSWA memory holds at most its SWA cache size of positions
        const pos_t lo = info.kind == memory_kind::attention_swa
                             ? n - static_cast<pos_t>(kv_cache_iswa::swa_size(cfg.spec, cfg.params))
                             : 0;
        const pos_t hi = n - static_cast<pos_t>(info.n_swa);
        c.expect(m.seq_pos_min(0) >= std::max<pos_t>(lo, 0) && m.seq_pos_min(0) <= hi,
                 "SWA pos_min after 14 tokens: " + pos_str(m, 0) + " (expected " +
                     std::to_string(std::max<pos_t>(lo, 0)) + ".." + std::to_string(hi) + ")");
      }
    }
    check_inv(c, m, "decode");
  });
}

// ---------------------------------------------------------------------------
// C-03 full seq_rm and clear

void c03(ctx& c, const target& t) {
  for_each_layout(c, t, 2, 32, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 6);
    e.must_decode(c, 1, 0, 4);
    c.expect(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
    c.expect(m.seq_pos_max(0) == -1, "seq 0 not empty after seq_rm(0, -1, -1): " + pos_str(m, 0));
    c.expect(m.seq_pos_max(1) == 3, "seq_rm(0, -1, -1) changed seq 1: " + pos_str(m, 1));
    check_inv(c, m, "seq_rm(0, -1, -1)");
    e.must_decode(c, 0, 0, 2);
    c.expect(m.seq_rm(-1, -1, -1), "seq_rm(-1, -1, -1) refused");
    c.expect(m.seq_pos_max(0) == -1 && m.seq_pos_max(1) == -1,
             "not empty after seq_rm(-1, -1, -1)");
    c.expect(m.get_breakdown().cells_used == 0, "cells used after seq_rm(-1, -1, -1)");
    check_inv(c, m, "seq_rm(-1, -1, -1)");
    e.must_decode(c, 0, 0, 5);
    e.must_decode(c, 1, 0, 5);
    m.clear(false);
    c.expect(m.seq_pos_max(0) == -1 && m.seq_pos_max(1) == -1, "not empty after clear(false)");
    c.expect(m.get_breakdown().cells_used == 0, "cells used after clear(false)");
    check_inv(c, m, "clear(false)");
    e.must_decode(c, 1, 7, 3);  // an empty sequence may start anywhere
    m.clear(true);
    c.expect(m.seq_pos_max(1) == -1, "not empty after clear(true)");
    check_inv(c, m, "clear(true)");
    e.must_decode(c, 0, 0, 3);
    c.expect(m.seq_pos_max(0) == 2, "decode after clear: " + pos_str(m, 0));
  });
}

// ---------------------------------------------------------------------------
// C-04 V1: init_batch changes nothing (state_digest)

void c04(ctx& c, const target& t) {
  for_each_layout(c, t, 2, 16, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    const bool rec = is_recurrent(m);
    e.must_decode(c, 0, 0, 5);
    e.must_decode(c, 1, 0, rec ? 5 : 3);  // recurrent: both sequences in sync
    const uint64_t d0 = digest_or_skip(c, m);
    {
      std::vector<pos_t> pos{5, 6, 7, 8};
      batch_view v;
      v.n_tokens = 4;
      v.pos = pos.data();
      e.balloc().init(v, &m, cfg.params.n_seq_max, false);
      auto mctx = m.init_batch(e.balloc(), cfg.params.n_ubatch, false);
      c.expect(mctx->get_status() == memory_status::success, "init_batch of 4 tokens failed");
      c.expect(m.state_digest() == d0, "init_batch without apply changed the state (V1)");
    }
    c.expect(m.state_digest() == d0, "destroying an unapplied context changed the state (V1)");
    // no room: 12 more tokens do not fit into 16 cells
    std::vector<std::byte> p0;
    if (has(t, BABE_KV_CAP_STATE_IO)) {
      p0 = payload_of(m);
    }
    // (a recurrent memory always has room: a token of both sequences without
    // embd_all has no equal split, plan 8 / S-69)
    const memory_status st =
        rec ? e.decode(c, std::vector<tok>{tok{5, {0, 1}}}) : e.decode_run(c, 0, 5, 12);
    c.expect(st == memory_status::failed_prepare,
             std::string(rec ? "a token of two sequences without embd_all"
                             : "12 tokens into a full cache") +
                 ": " + std::string(to_string(st)) + " (expected failed_prepare)");
    c.expect(m.state_digest() == d0, "failed_prepare changed the state (V1)");
    if (has(t, BABE_KV_CAP_STATE_IO)) {
      c.expect(payload_of(m) == p0, "state_write after failed_prepare is not byte-identical (V1)");
    }
    // invalid n_ubatch
    expect_throws(c, errc::invalid_arg, "init_batch with n_ubatch > params.n_ubatch", [&] {
      std::vector<pos_t> pos{5};
      batch_view v;
      v.n_tokens = 1;
      v.pos = pos.data();
      e.balloc().init(v, &m, cfg.params.n_seq_max, false);
      static_cast<void>(m.init_batch(e.balloc(), cfg.params.n_ubatch + 1, false));
    });
    expect_throws(c, errc::invalid_arg, "init_batch with n_ubatch 0",
                  [&] { static_cast<void>(m.init_batch(e.balloc(), 0, false)); });
    c.expect(m.state_digest() == d0, "a refused init_batch changed the state (V1)");
    check_inv(c, m, "V1 checks");
  });
}

// ---------------------------------------------------------------------------
// C-05 V2 / V3: seq_rm == can_seq_rm; refused or throwing ops change nothing

std::set<pos_t> after_rm(const std::set<pos_t>& in, pos_t p0, pos_t p1) {
  if (p0 < 0) {
    p0 = 0;
  }
  if (p1 < 0) {
    p1 = INT32_MAX;
  }
  std::set<pos_t> out;
  for (const pos_t p : in) {
    if (p < p0 || p >= p1) {
      out.insert(p);
    }
  }
  return out;
}

void c05(ctx& c, const target& t) {
  struct rm_case {
    seq_id_t s;
    pos_t p0;
    pos_t p1;
  };
  const std::vector<rm_case> cases = {{0, 3, -1}, {0, -1, 2},   {0, 2, 4}, {0, -1, -1},
                                      {0, 7, 9},  {0, 12, 20},  {0, 5, 5}, {0, 6, 2},
                                      {-1, 2, 6}, {-1, -1, -1}, {1, 0, 3}, {1, 4, -1}};
  for_each_layout(c, t, 2, 32, [&](memory_i& /*unused*/, const config& cfg) {
    bool digest = false;
    for (const rm_case& rc : cases) {
      auto mem = create_or_fail(c, t, cfg);
      memory_i& m = *mem;
      engine e(m, cfg);
      e.must_decode(c, 0, 0, 8);
      e.must_decode(c, 1, 0, 6);
      uint64_t d0 = 0;
      digest = try_digest(m, &d0);
      const std::string what = "seq_rm" + range_str(rc.s, rc.p0, rc.p1);
      const bool can = m.can_seq_rm(rc.s, rc.p0, rc.p1);
      const bool did = m.seq_rm(rc.s, rc.p0, rc.p1);
      c.expect(can == did, what + ": can_seq_rm " + std::to_string(can) + " != seq_rm " +
                               std::to_string(did) + " (V3)");
      uint64_t d1 = 0;
      if (!did && digest && try_digest(m, &d1)) {
        c.expect(d1 == d0, what + " returned false but changed the state (V2)");
      }
      if (did) {
        std::set<pos_t> s0;
        std::set<pos_t> s1;
        for (pos_t p = 0; p < 8; ++p) {
          s0.insert(p);
        }
        for (pos_t p = 0; p < 6; ++p) {
          s1.insert(p);
        }
        if (rc.s == 0 || rc.s == -1) {
          s0 = after_rm(s0, rc.p0, rc.p1);
        }
        if (rc.s == 1 || rc.s == -1) {
          s1 = after_rm(s1, rc.p0, rc.p1);
        }
        const auto lo = [](const std::set<pos_t>& s) { return s.empty() ? -1 : *s.begin(); };
        const auto hi = [](const std::set<pos_t>& s) { return s.empty() ? -1 : *s.rbegin(); };
        if (m.info().kind == memory_kind::attention && m.info().swa == swa_type::none) {
          c.expect(m.seq_pos_min(0) == lo(s0) && m.seq_pos_max(0) == hi(s0),
                   what + ": seq 0 is " + pos_str(m, 0));
          c.expect(m.seq_pos_min(1) == lo(s1) && m.seq_pos_max(1) == hi(s1),
                   what + ": seq 1 is " + pos_str(m, 1));
        }
      }
      if (has_state(m)) {
        // the seq_rm rule of plan 8 as verified (S-66 / S-69; D3, S-07): the
        // states are at 7 (seq 0) and 5 (seq 1); a hybrid memory follows its
        // recurrent part (C3, S-76) and its pos_min is the state's position
        const pos_t a = rc.p0 < 0 ? 0 : rc.p0;
        const pos_t b = rc.p1 < 0 ? INT32_MAX : rc.p1;
        bool want = true;
        pos_t want0 = 7;
        pos_t want1 = 5;
        if (rc.s < 0) {
          want = a == b || (a == 0 && b == INT32_MAX);
          if (want && a != b) {
            want0 = want1 = -1;
          }
        } else {
          pos_t& w = rc.s == 0 ? want0 : want1;
          if (0 < a && a <= w && w < b) {
            want = false;  // a suffix cut through the state
          } else if (a <= w && w < b) {
            w = -1;
          }
        }
        c.expect(did == want, what + ": recurrent returned " + std::to_string(did) +
                                  " (rule: " + std::to_string(want) + ")");
        c.expect(
            m.seq_pos_max(0) == want0 && m.seq_pos_min(0) == want0 && m.seq_pos_max(1) == want1,
            what + ": recurrent states " + pos_str(m, 0) + ", " + pos_str(m, 1));
      }
      check_inv(c, m, what);
    }
    // operations that throw leave the state unchanged (V2)
    auto mem = create_or_fail(c, t, cfg);
    memory_i& m = *mem;
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 8);
    e.must_decode(c, 1, 0, 6);
    uint64_t d0 = 0;
    if (!try_digest(m, &d0)) {
      c.note("V2 for throwing operations not checked: no state_digest");
      return;
    }
    const auto unchanged = [&](const std::string& what, const std::function<void()>& op) {
      try {
        op();
      } catch (const error& /*e*/) {
        c.expect(m.state_digest() == d0, what + " threw but changed the state (V2)");
        check_inv(c, m, what);
        return;
      }
      d0 = m.state_digest();  // the operation succeeded: new reference
    };
    unchanged("seq_keep(99)", [&] { m.seq_keep(99); });
    unchanged("seq_rm(-2, 0, 1)", [&] { static_cast<void>(m.seq_rm(-2, 0, 1)); });
    if (has(t, BABE_KV_CAP_SEQ_CP)) {
      unchanged("seq_cp(0, 99)", [&] { m.seq_cp(0, 99, -1, -1); });
      unchanged("seq_cp(0, 1, 2, 4)", [&] { m.seq_cp(0, 1, 2, 4); });
    }
    if (has(t, BABE_KV_CAP_SEQ_ADD)) {
      unchanged("seq_add(99, ...)", [&] { m.seq_add(99, 0, -1, 2); });
      unchanged("seq_div(0, 0, -1, 0)", [&] { m.seq_div(0, 0, -1, 0); });
    } else {
      unchanged("seq_add without CAP_SEQ_ADD", [&] { m.seq_add(0, 0, -1, 2); });
    }
  });
}

// ---------------------------------------------------------------------------
// C-06 invalid sequence ids: an error, no crash

void c06(ctx& c, const target& t) {
  for_each_layout(c, t, 2, 32, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 4);
    const auto n = static_cast<seq_id_t>(cfg.params.n_seq_max);
    const bool rec = has_state(m);  // hybrid: the recurrent part decides (C3)
    for (const seq_id_t s : {n, n + 5, seq_id_t{-2}, seq_id_t{BABE_KV_MAX_SEQ}}) {
      const std::string id = "(" + std::to_string(s) + ")";
      if (!rec) {
        expect_throws(c, errc::invalid_arg, "seq_rm" + id,
                      [&] { static_cast<void>(m.seq_rm(s, 0, -1)); });
        expect_throws(c, errc::invalid_arg, "can_seq_rm" + id,
                      [&] { static_cast<void>(m.can_seq_rm(s, 0, -1)); });
      } else if (s >= 0) {
        // plan 8: seq_rm of a recurrent memory returns false for seq >= size
        // (llama.cpp: >= n_seq_max) and changes nothing; a negative id means
        // every sequence (D3, checked in C-05)
        c.expect(!m.can_seq_rm(s, 0, -1) && !m.seq_rm(s, 0, -1),
                 "recurrent seq_rm" + id + " is not false");
      }
      expect_throws(c, errc::invalid_arg, "seq_keep" + id, [&] { m.seq_keep(s); });
      expect_throws(c, errc::invalid_arg, "seq_pos_min" + id,
                    [&] { static_cast<void>(m.seq_pos_min(s)); });
      expect_throws(c, errc::invalid_arg, "seq_pos_max" + id,
                    [&] { static_cast<void>(m.seq_pos_max(s)); });
      if (has(t, BABE_KV_CAP_SEQ_CP)) {
        expect_throws(c, errc::invalid_arg, "seq_cp(0, " + std::to_string(s) + ")",
                      [&] { m.seq_cp(0, s, -1, -1); });
        expect_throws(c, errc::invalid_arg, "seq_cp(" + std::to_string(s) + ", 0)",
                      [&] { m.seq_cp(s, 0, -1, -1); });
      }
      if (has(t, BABE_KV_CAP_SEQ_ADD)) {
        expect_throws(c, errc::invalid_arg, "seq_add" + id, [&] { m.seq_add(s, 0, -1, 1); });
        expect_throws(c, errc::invalid_arg, "seq_div" + id, [&] { m.seq_div(s, 0, -1, 2); });
      }
      expect_throws(c, errc::invalid_batch, "batch with seq " + std::to_string(s),
                    [&] { static_cast<void>(e.decode_run(c, s, 0, 1)); });
    }
    expect_throws(c, errc::invalid_arg, "seq_pos_min(-1)",
                  [&] { static_cast<void>(m.seq_pos_min(-1)); });
    check_inv(c, m, "invalid ids");
    c.expect(m.seq_pos_max(0) == 3, "invalid ids changed seq 0: " + pos_str(m, 0));
    e.must_decode(c, 0, 4, 2);
  });
}

// ---------------------------------------------------------------------------
// C-07 seq_keep: unified and per stream

void c07(ctx& c, const target& t) {
  for_each_layout(c, t, 3, 32, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 4);
    e.must_decode(c, 1, 0, 3);
    e.must_decode(c, 2, 0, 2);
    m.seq_keep(0);
    check_inv(c, m, "seq_keep(0)");
    c.expect(m.seq_pos_min(0) == (has_state(m) ? 3 : 0) && m.seq_pos_max(0) == 3,
             "seq_keep(0) changed seq 0");
    // a recurrent memory drops every other state (B7), like a unified
    // stream; a hybrid memory drops the other sequences from every stream of
    // its attention part too (H1, S-77)
    if (cfg.params.unified || has_state(m)) {
      c.expect(m.seq_pos_max(1) == -1 && m.seq_pos_max(2) == -1,
               "unified: seq_keep(0) kept other sequences: seq 1 " + pos_str(m, 1) + ", seq 2 " +
                   pos_str(m, 2));
      c.expect(m.get_breakdown().cells_used == cells_of(m, 4, 1),
               "unified: cells used after seq_keep(0)");
      if (has(t, BABE_KV_CAP_SEQ_CP)) {
        m.seq_cp(0, 1, -1, -1);
        m.seq_keep(1);
        check_inv(c, m, "seq_cp(0, 1) + seq_keep(1)");
        c.expect(m.seq_pos_max(0) == -1, "seq_keep(1) kept seq 0 of shared cells");
        c.expect(m.seq_pos_min(1) == (has_state(m) ? 3 : 0) && m.seq_pos_max(1) == 3,
                 "seq_keep(1) lost shared cells: " + pos_str(m, 1));
        c.expect(m.get_breakdown().cells_used == cells_of(m, 4, 1),
                 "seq_keep(1) freed shared cells");
      }
    } else {
      // stream scope (llama.cpp): only the stream of seq 0 is affected
      c.expect(m.seq_pos_max(1) == 2 && m.seq_pos_max(2) == 1,
               "multi-stream: seq_keep(0) changed other streams: seq 1 " + pos_str(m, 1) +
                   ", seq 2 " + pos_str(m, 2));
      c.expect(m.get_breakdown().cells_used == 9 * cells_per_token(m),
               "multi-stream: cells used after seq_keep(0)");
    }
    e.must_decode(c, 0, 4, 1);
  });
}

// ---------------------------------------------------------------------------
// C-08 equivalence oracle (shortened P-EQ-1): toy transformer

float max_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }
  float m = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    m = std::isnan(d) ? INFINITY : std::max(m, d);
  }
  return m;
}

/// The toy model of C-08 / C-15 for the target's memory class: attention_swa
/// gets a sliding window of 8 on layer 1.
void toy_for(const target& t, ref::toy_config& tc) {
  if (target_class(t) == memory_kind::attention_swa) {
    tc.swa = swa_type::standard;
    tc.n_swa = 8;
    tc.swa_layers.assign(tc.n_layer, false);
    tc.swa_layers.back() = true;
  }
}

/// C-08 for a recurrent target: toy_recurrent (2 layers) against forward_full,
/// with two sequences in one equal split, single-token decodes, a seq_cp
/// branch (copy-on-write), and the re-processing of a prompt cache that the
/// state cannot keep (plan 8: a recurrence cannot be cut back).
void c08_recurrent(ctx& c, const target& t) {
  ref::toy_recurrent_config tc;
  tc.seed = 7;
  const ref::toy_recurrent toy(tc);
  config cfg;
  cfg.spec = toy.spec();
  cfg.params.n_seq_max = 2;
  cfg.params.n_ubatch = 8;
  cfg.params.type_k = dtype::f32;
  cfg.params.type_v = dtype::f32;
  cfg.name = "toy recurrent";
  std::string why;
  auto mem = create(t, cfg, &why);
  if (!mem) {
    c.skip(why);
  }
  memory_i& m = *mem;
  constexpr int n = 24;
  std::vector<int32_t> a;
  std::vector<int32_t> b;
  for (int i = 0; i < n; ++i) {
    a.push_back((i * 7 + 3) % static_cast<int32_t>(tc.n_vocab));
    b.push_back((i * 5 + 11) % static_cast<int32_t>(tc.n_vocab));
  }
  const float tol = 1e-5F;
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_seq_max = 2;
  opt.n_ubatch = 8;
  const auto check = [&](const ref::toy_rec_result& r, const std::vector<ref::toy_rec_token>& batch,
                         const std::vector<std::vector<int32_t>>& hist, const std::string& what) {
    c.require(r.status == memory_status::success,
              what + ": decode returned " + std::string(to_string(r.status)));
    for (size_t i = 0; i < batch.size(); ++i) {
      const auto& h = hist[static_cast<size_t>(batch[i].seqs[0])];
      const auto full = toy.forward_full(
          std::span<const int32_t>(h.data(), static_cast<size_t>(batch[i].pos) + 1));
      const float err = max_err(r.out[i], full.back());
      c.expect(err <= tol, what + ": token " + std::to_string(i) +
                               " differs from forward_full by " + std::to_string(err));
    }
  };
  // 1. a prompt of both sequences, interleaved: one equal split per ubatch
  std::vector<ref::toy_rec_token> batch;
  for (int i = 0; i < 10; ++i) {
    batch.push_back({a[static_cast<size_t>(i)], i, {0}, true});
    batch.push_back({b[static_cast<size_t>(i)], i, {1}, true});
  }
  for (int i = 10; i < 16; ++i) {
    batch.push_back({a[static_cast<size_t>(i)], i, {0}, true});
  }
  check(toy.decode(m, balloc, batch, opt), batch, {a, b}, "two sequences in an equal split");
  // 2. single tokens
  for (int i = 16; i < n; ++i) {
    const std::vector<ref::toy_rec_token> one{{a[static_cast<size_t>(i)], i, {0}, true}};
    check(toy.decode(m, balloc, one, opt), one, {a, b}, "single-token decode");
  }
  // 3. a branch of sequence 0 replaces sequence 1 (copy-on-write)
  m.seq_cp(0, 1, -1, -1);
  std::vector<int32_t> br = a;
  for (int i = 0; i < 4; ++i) {
    br.push_back((i * 3 + 1) % static_cast<int32_t>(tc.n_vocab));
  }
  std::vector<ref::toy_rec_token> branch;
  for (int i = n; i < n + 4; ++i) {
    branch.push_back({br[static_cast<size_t>(i)], i, {1}, true});
  }
  check(toy.decode(m, balloc, branch, opt), branch, {a, br}, "a seq_cp branch");
  std::vector<int32_t> a2 = a;
  a2.push_back(5);
  const std::vector<ref::toy_rec_token> cont{{5, n, {0}, true}};
  check(toy.decode(m, balloc, cont, opt), cont, {a2, br}, "the original after the branch");
  // 4. the prompt cache: the state cannot go back to 12, the prompt is re-processed
  c.expect(!policies::can_reuse_prefix(m, 0, 12),
           "can_reuse_prefix(12) of a recurrent state at " + pos_str(m, 0));
  c.expect(!m.seq_rm(0, 12, -1), "seq_rm(0, 12, -1) through a recurrent state was accepted");
  c.require(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
  batch.clear();
  for (int i = 0; i < n; ++i) {
    batch.push_back({a[static_cast<size_t>(i)], i, {0}, true});
  }
  check(toy.decode(m, balloc, batch, opt), batch, {a, br}, "full re-processing");
  check_inv(c, m, "toy decode");
  c.note("K-shift part not applicable: a recurrent memory has nothing to rotate (B9)");
}

/// The toy hybrid model of C-08 / C-15 (attention, recurrent, attention,
/// recurrent).
ref::toy_hybrid_config toy_hybrid_for(uint64_t seed) {
  ref::toy_hybrid_config tc;
  tc.n_embd = 32;
  tc.n_head = 2;
  tc.n_head_kv = 2;
  tc.head_dim = 16;
  tc.rope.n_rot = 16;
  tc.n_ff = 32;
  tc.seed = seed;
  return tc;
}

/// C-08 for a hybrid target: toy_hybrid against forward_full, with two
/// sequences in one equal split, single-token decodes, a seq_cp branch (the
/// attention part copied, the state copied on write), a checkpoint restore
/// that truncates the attention part (CAP_STATE_IO), the re-processing of a
/// prompt cache that the state cannot keep, and the built-in K-shift of the
/// attention part (rope_shift_fn).
void c08_hybrid(ctx& c, const target& t) {
  const ref::toy_hybrid_config tc = toy_hybrid_for(7);
  const ref::toy_hybrid toy(tc);
  config cfg;
  cfg.spec = toy.spec();
  cfg.params.kv_size = 64;
  cfg.params.n_seq_max = 2;
  cfg.params.n_ubatch = 8;
  cfg.params.type_k = dtype::f32;
  cfg.params.type_v = dtype::f32;
  cfg.name = "toy hybrid";
  std::string why;
  auto mem = create(t, cfg, &why);
  if (!mem) {
    c.skip(why);
  }
  memory_i& m = *mem;
  constexpr int n = 24;
  std::vector<int32_t> a;
  std::vector<int32_t> b;
  for (int i = 0; i < n; ++i) {
    a.push_back((i * 7 + 3) % static_cast<int32_t>(tc.n_vocab));
    b.push_back((i * 5 + 11) % static_cast<int32_t>(tc.n_vocab));
  }
  const float tol = 1e-5F;
  batch_allocr balloc;
  ref::toy_hybrid_options opt;
  opt.n_seq_max = 2;
  opt.n_ubatch = 8;
  // the outputs of a decoded batch against forward_full of each token's
  // history (hist[seq]); offset != 0: decoded at shifted positions, not compared
  const auto check = [&](const std::vector<ref::toy_hybrid_token>& batch,
                         const std::vector<std::vector<int32_t>>& hist, const std::string& what,
                         pos_t offset = 0) {
    const ref::toy_hybrid_result r = toy.decode(m, balloc, batch, opt);
    c.require(r.status == memory_status::success,
              what + ": decode returned " + std::string(to_string(r.status)));
    for (size_t i = 0; i < batch.size() && offset == 0; ++i) {
      const auto& h = hist[static_cast<size_t>(batch[i].seqs[0])];
      const auto full = toy.forward_full(
          std::span<const int32_t>(h.data(), static_cast<size_t>(batch[i].pos) + 1));
      const float err = max_err(r.out[i], full.back());
      c.expect(err <= tol, what + ": token " + std::to_string(i) +
                               " differs from forward_full by " + std::to_string(err));
    }
  };
  const auto run = [&](seq_id_t s, const std::vector<int32_t>& h, int from, int to) {
    std::vector<ref::toy_hybrid_token> batch;
    for (int i = from; i < to; ++i) {
      batch.push_back({h[static_cast<size_t>(i)], i, {s}, true});
    }
    return batch;
  };
  // 1. a prompt of both sequences, interleaved: equal splits of two sets
  std::vector<ref::toy_hybrid_token> batch;
  for (int i = 0; i < 10; ++i) {
    batch.push_back({a[static_cast<size_t>(i)], i, {0}, true});
    batch.push_back({b[static_cast<size_t>(i)], i, {1}, true});
  }
  for (int i = 10; i < 16; ++i) {
    batch.push_back({a[static_cast<size_t>(i)], i, {0}, true});
  }
  check(batch, {a, b}, "two sequences in an equal split");
  const bool state_io = has(t, BABE_KV_CAP_STATE_IO);
  std::vector<std::byte> ckpt;
  if (state_io) {
    buffer_writer w;
    m.state_write(w, 0, state_partial_only);  // a checkpoint of sequence 0 at 15
    ckpt = w.take();
  }
  // 2. single tokens
  for (int i = 16; i < n; ++i) {
    check(run(0, a, i, i + 1), {a, b}, "single-token decode");
  }
  // 3. a branch of sequence 0 replaces sequence 1
  m.seq_cp(0, 1, -1, -1);
  std::vector<int32_t> br = a;
  for (int i = 0; i < 4; ++i) {
    br.push_back((i * 3 + 1) % static_cast<int32_t>(tc.n_vocab));
  }
  check(run(1, br, n, n + 4), {a, br}, "a seq_cp branch");
  std::vector<int32_t> a2 = a;
  a2.push_back(5);
  check(run(0, a2, n, n + 1), {a2, br}, "the original after the branch");
  check_inv(c, m, "toy decode");
  // 4. the prompt cache: the state cannot go back to 12
  c.expect(!policies::can_reuse_prefix(m, 0, 12),
           "can_reuse_prefix(12) of a hybrid state at " + pos_str(m, 0));
  c.expect(!m.seq_rm(0, 12, -1), "seq_rm(0, 12, -1) through the recurrent part was accepted");
  if (state_io) {
    // the checkpoint at 15: the state comes back, the attention part is
    // truncated behind 15 in the same call (H1)
    buffer_reader r(ckpt);
    m.state_read(r, 0, state_partial_only);
    c.expect(m.seq_pos_min(0) == 15 && m.seq_pos_max(0) == 15,
             "after the checkpoint restore: " + pos_str(m, 0));
    check_inv(c, m, "checkpoint restore");
    check(run(0, a2, 16, n + 1), {a2, br}, "after the checkpoint restore");
  } else {
    c.note("checkpoint part not checked: no CAP_STATE_IO");
  }
  c.require(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
  check(run(0, a, 0, n), {a, br}, "full re-processing");
  check_inv(c, m, "toy decode");
  // 5. K-shift with the built-in RoPE rotation: a prompt decoded at
  // positions 10.. and moved to 0.. by seq_add (the state moves with it)
  // equals forward_full at the new positions
  if (!has(t, BABE_KV_CAP_SEQ_ADD) || !has(t, BABE_KV_CAP_SHIFT) || !m.get_can_shift()) {
    c.note("K-shift part not checked: needs CAP_SEQ_ADD, CAP_SHIFT and get_can_shift()");
    return;
  }
  c.require(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
  std::vector<ref::toy_hybrid_token> shifted;
  for (int i = 0; i < 16; ++i) {
    shifted.push_back({a[static_cast<size_t>(i)], i + 10, {0}, true});
  }
  check(shifted, {a, br}, "prompt at positions 10..25", 10);
  m.seq_add(0, -1, -1, -10);
  c.expect(m.seq_pos_max(0) == 15, "seq_add(0, -1, -1, -10) of 10..25: " + pos_str(m, 0));
  check_inv(c, m, "seq_add of the whole sequence");
  const shift_fn fn = rope_shift_fn(cfg.spec);
  const memory_context_ptr u = m.init_update(&fn, false);
  c.require(u->get_status() == memory_status::success,
            "init_update(rope_shift_fn): " + std::string(to_string(u->get_status())));
  c.require(u->apply(), "init_update(rope_shift_fn): apply() failed");
  check(run(0, a, 16, n), {a, br}, "decode after the K-shift");
  check_inv(c, m, "K-shift");
}

void c08(ctx& c, const target& t) {
  if (target_class(t) == memory_kind::recurrent) {
    c08_recurrent(c, t);
    return;
  }
  if (target_class(t) == memory_kind::hybrid) {
    c08_hybrid(c, t);
    return;
  }
  ref::toy_config tc;
  tc.seed = 7;
  toy_for(t, tc);
  const ref::toy_transformer toy(tc);
  config cfg;
  cfg.spec = toy.spec();
  cfg.params.kv_size = 64;
  cfg.params.n_seq_max = 1;
  cfg.params.n_ubatch = 8;
  cfg.params.type_k = dtype::f32;
  cfg.params.type_v = dtype::f32;
  cfg.name = "toy transformer";
  std::string why;
  auto mem = create(t, cfg, &why);
  if (!mem) {
    c.skip(why);
  }
  memory_i& m = *mem;
  constexpr int n = 24;
  std::vector<int32_t> ids;
  for (int i = 0; i < n; ++i) {
    ids.push_back((i * 7 + 3) % static_cast<int32_t>(tc.n_vocab));
  }
  const auto full = toy.forward_full(ids);
  const float tol = 1e-5F;
  batch_allocr balloc;
  ref::toy_run_options opt;
  opt.n_ubatch = 8;
  // decodes ids[from, to) at positions i + offset; with offset 0 the outputs
  // are compared with forward_full
  const auto run = [&](int from, int to, const char* what, int offset = 0) {
    std::vector<ref::toy_token> batch;
    for (int i = from; i < to; ++i) {
      batch.push_back(ref::toy_token{ids[static_cast<size_t>(i)], i + offset, {0}, true});
    }
    const ref::toy_decode_result r = toy.decode(m, balloc, batch, opt);
    c.require(r.status == memory_status::success,
              std::string(what) + ": decode returned " + std::string(to_string(r.status)));
    for (int i = from; i < to && offset == 0; ++i) {
      const float err = max_err(r.out[static_cast<size_t>(i - from)], full[static_cast<size_t>(i)]);
      c.expect(err <= tol, std::string(what) + ": token " + std::to_string(i) + " differs from " +
                               "forward_full by " + std::to_string(err));
    }
  };
  run(0, 16, "prompt of 16 tokens");
  for (int i = 16; i < n; ++i) {
    run(i, i + 1, "single-token decode");
  }
  if (policies::can_reuse_prefix(m, 0, 12)) {
    c.require(m.seq_rm(0, 12, -1), "seq_rm(0, 12, -1) refused");
    run(12, n, "prompt cache: recompute from 12");
  } else {
    // a sliding window that no longer holds what position 12 attends to:
    // the engine re-processes the prompt (plan section 7)
    c.expect(m.info().swa != swa_type::none,
             "can_reuse_prefix(12) is false for a memory without a window: " + pos_str(m, 0));
    c.require(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
    run(0, n, "prompt cache: full re-processing");
  }
  check_inv(c, m, "toy decode");

  // K-shift with the built-in RoPE rotation (rope_shift_fn, also through the
  // C ABI's shift callback): a prompt decoded at positions 10.. and moved to
  // 0.. by seq_add equals forward_full at the new positions (P-SHIFT)
  if (!has(t, BABE_KV_CAP_SEQ_ADD) || !has(t, BABE_KV_CAP_SHIFT) || !m.get_can_shift()) {
    c.note("K-shift part not checked: needs CAP_SEQ_ADD, CAP_SHIFT and get_can_shift()");
    return;
  }
  c.require(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
  run(0, 16, "prompt at positions 10..25", 10);
  m.seq_add(0, -1, -1, -10);
  c.expect(m.seq_pos_min(0) == 0 && m.seq_pos_max(0) == 15,
           "seq_add(0, -1, -1, -10) of 10..25: " + pos_str(m, 0));
  const shift_fn fn = rope_shift_fn(cfg.spec);
  const memory_context_ptr u = m.init_update(&fn, false);
  c.require(u->get_status() == memory_status::success,
            "init_update(rope_shift_fn): " + std::string(to_string(u->get_status())));
  c.require(u->apply(), "init_update(rope_shift_fn): apply() failed");
  run(16, n, "decode after the K-shift");
  check_inv(c, m, "K-shift");
}

// ---------------------------------------------------------------------------
// C-09 seq_add / K-shift capabilities

void c09(ctx& c, const target& t) {
  for_each_layout(c, t, 1, 32, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 8);
    if (!has(t, BABE_KV_CAP_SEQ_ADD)) {
      expect_throws(c, errc::unsupported, "seq_add without CAP_SEQ_ADD",
                    [&] { m.seq_add(0, 4, -1, 3); });
      expect_throws(c, errc::unsupported, "seq_div without CAP_SEQ_ADD",
                    [&] { m.seq_div(0, 0, -1, 2); });
      if (!has(t, BABE_KV_CAP_SHIFT)) {
        c.expect(e.update(c) == memory_status::no_update,
                 "init_update without CAP_SHIFT is not no_update");
      }
      c.note("seq_add / seq_div not supported (no CAP_SEQ_ADD)");
      return;
    }
    const bool can = m.get_can_shift();
    m.seq_add(0, 4, -1, 3);
    // a recurrent memory moves its state's position only (B8); the pos_min
    // of a hybrid memory is its state's position (C4)
    c.expect(m.seq_pos_min(0) == (has_state(m) ? 10 : 0) && m.seq_pos_max(0) == 10,
             "seq_add(0, 4, -1, 3) of 0..7: " + pos_str(m, 0));
    check_inv(c, m, "seq_add");
    const memory_status st = e.update(c);
    if (m.info().kind == memory_kind::recurrent) {
      c.expect(st == memory_status::no_update,
               "recurrent: init_update is " + std::string(to_string(st)));
      c.expect(can, "recurrent: get_can_shift() is false (B9)");
      e.must_decode(c, 0, 11, 1);  // nothing is pending
      m.seq_div(0, 0, -1, 2);
      c.expect(m.seq_pos_max(0) == 5, "recurrent seq_div(0, 0, -1, 2) of 11: " + pos_str(m, 0));
      m.seq_add(0, 0, 5, 4);  // the state at 5 lies outside [0, 5): no change
      c.expect(m.seq_pos_max(0) == 5, "recurrent seq_add(0, 0, 5, 4) of 5: " + pos_str(m, 0));
      c.expect(e.update(c) == memory_status::no_update, "recurrent: init_update after seq_div");
      check_inv(c, m, "recurrent seq_add / seq_div");
      return;
    }
    if (!can) {
      c.expect(st == memory_status::failed_compute, "get_can_shift() == false: init_update is " +
                                                        std::string(to_string(st)) +
                                                        " (expected failed_compute)");
      return;
    }
    c.expect(st == memory_status::success,
             "init_update after seq_add: " + std::string(to_string(st)) + " (expected success)");
    c.expect(e.update(c) == memory_status::no_update, "second init_update is not no_update");
    e.must_decode(c, 0, 11, 1);
    m.seq_div(0, 0, -1, 2);
    c.expect(m.seq_pos_max(0) == 5, "seq_div(0, 0, -1, 2) of 0..11: " + pos_str(m, 0));
    c.expect(e.update(c) == memory_status::success, "init_update after seq_div");
    check_inv(c, m, "seq_div");

    // bounded ranges and a divisor other than 2: p0, p1 and d of seq_add /
    // seq_div must reach the implementation unchanged
    m.clear(true);
    e.must_decode(c, 0, 0, 8);
    c.require(m.seq_rm(0, 2, 4), "seq_rm(0, 2, 4) of 0..7 refused");
    m.seq_add(0, 4, 6, -2);  // 0 1 4 5 6 7 -> 0 1 2 3 6 7
    // a hybrid memory: the attention part as above, its state stays at 7
    const pos_t lo = is_hybrid(m) ? 7 : 0;
    c.expect(m.seq_pos_min(0) == lo && m.seq_pos_max(0) == 7,
             "seq_add(0, 4, 6, -2) of 0 1 4..7: " + pos_str(m, 0) + " (expected " +
                 std::to_string(lo) + "..7)");
    c.expect(e.update(c) == memory_status::success, "init_update after the bounded seq_add");
    c.expect(m.seq_rm(0, 4, 6), "seq_rm(0, 4, 6) refused");
    const uint32_t want_used = is_hybrid(m) ? 7U : 6U;  // + the hybrid's state
    c.expect(m.get_breakdown().cells_used == want_used,
             "after seq_add(0, 4, 6, -2) of 0 1 4..7 a cell was left at 4 or 5 (" +
                 std::to_string(m.get_breakdown().cells_used) +
                 " cells used after seq_rm(0, 4, 6), "
                 "expected " +
                 std::to_string(want_used) + ")");
    m.clear(true);
    e.must_decode(c, 0, 0, 12);
    c.require(m.seq_rm(0, 0, 9), "seq_rm(0, 0, 9) of 0..11 refused");
    m.seq_div(0, 9, 11, 3);  // 9 10 11 -> 3 3 11
    const pos_t lo_div = is_hybrid(m) ? 11 : 3;
    c.expect(m.seq_pos_min(0) == lo_div && m.seq_pos_max(0) == 11,
             "seq_div(0, 9, 11, 3) of 9..11: " + pos_str(m, 0) + " (expected " +
                 std::to_string(lo_div) + "..11)");
    c.expect(e.update(c) == memory_status::success, "init_update after the bounded seq_div");
    check_inv(c, m, "bounded seq_add / seq_div");
  });
}

// ---------------------------------------------------------------------------
// C-11 breakdown == estimate_bytes

void c11(ctx& c, const target& t) {
  for_each_layout(c, t, 2, 32, [&](memory_i& m, const config& cfg) {
    const memory_breakdown b = m.get_breakdown();
    const uint64_t total = b.k_bytes + b.v_bytes + b.r_bytes + b.s_bytes;
    const uint64_t est = cfg.spec.estimate_bytes(cfg.params);
    c.expect(total == est, "breakdown " + std::to_string(total) + " bytes != estimate_bytes " +
                               std::to_string(est));
    c.expect(b.cells_used == 0, "cells used in a fresh memory");
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 5);
    e.must_decode(c, 1, 0, 2);
    c.expect(m.get_breakdown().cells_used == cells_of(m, 7, 2),
             "cells used after 7 tokens: " + std::to_string(m.get_breakdown().cells_used));
    const memory_breakdown b2 = m.get_breakdown();
    c.expect(b2.k_bytes + b2.v_bytes + b2.r_bytes + b2.s_bytes == total,
             "the byte count changed after a decode");
  });
}

// ---------------------------------------------------------------------------
// C-12 isolation: operations on A change nothing B can see

void c12(ctx& c, const target& t) {
  for_each_layout(c, t, 3, 48, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    const seq_id_t a = 0;
    const seq_id_t b = 1;
    e.must_decode(c, a, 0, 6);
    e.must_decode(c, b, 0, 6);
    const bool rec = is_recurrent(m);
    const bool state = has_state(m);  // the probe is the sequence state
    const auto ref = e.probe(c, b);
    c.require(ref.ok, "probe of B failed");
    c.expect(ref.visible == (state ? 1U : 7U),
             "probe of B sees " + std::to_string(ref.visible) +
                 " cells (expected 6 + itself, recurrent / hybrid: its state)");
    const auto same = [&](const std::string& after) {
      const auto p = e.probe(c, b);
      c.expect(p.ok && p.visible == ref.visible && p.hash == ref.hash,
               "after " + after + " B sees other cells or bytes (visible " +
                   std::to_string(p.visible) + ")");
      // a window may drop B's cells that B can no longer see; B can continue
      const bool min_ok = state                            ? m.seq_pos_min(b) == 5
                          : m.info().swa == swa_type::none ? m.seq_pos_min(b) == 0
                                                           : policies::can_reuse_prefix(m, b, 6);
      c.expect(min_ok && m.seq_pos_max(b) == 5, "after " + after + " B is " + pos_str(m, b));
      check_inv(c, m, after);
    };
    c.expect(m.seq_rm(a, 2, 4), "seq_rm(A, 2, 4) refused");
    same("seq_rm(A, 2, 4)");
    e.must_decode(c, a, 6, 4);
    same("decode of A");
    if (has(t, BABE_KV_CAP_SEQ_CP)) {
      m.seq_cp(a, 2, -1, -1);
      same("seq_cp(A, C)");
      e.must_decode(c, 2, m.seq_pos_max(2) + 1, 2);
      same("decode of the copy C");
    }
    if (has(t, BABE_KV_CAP_SEQ_ADD) && m.get_can_shift()) {
      if (has(t, BABE_KV_CAP_SEQ_CP)) {
        c.expect(m.seq_rm(2, -1, -1), "seq_rm(C) refused");  // A's cells unshared
      }
      m.seq_add(a, 0, -1, 5);
      c.expect(e.update(c) == (rec ? memory_status::no_update : memory_status::success),
               "init_update after seq_add(A)");
      same("seq_add(A) + K-shift");
    }
    m.seq_keep(b);
    c.expect(m.seq_pos_max(b) == 5, "seq_keep(B) changed B");
    same("seq_keep(B)");
    c.expect(m.seq_rm(a, -1, -1), "seq_rm(A, -1, -1) refused");
    same("seq_rm(A, -1, -1)");
  });
}

// ---------------------------------------------------------------------------
// C-13 model-based operations

class splitmix {
 public:
  explicit splitmix(uint64_t seed) : s_(seed) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }
  uint32_t below(uint32_t n) { return n == 0 ? 0 : static_cast<uint32_t>(next() % n); }

 private:
  uint64_t s_;
};

/// Cells of a KV memory without SWA, modelled without their placement: a
/// list of (position, owners) per stream.
class kv_model {
 public:
  kv_model(bool unified, uint32_t n_seq_max, uint32_t kv_size)
      : unified_(unified), kv_size_(kv_size), streams_(unified ? 1 : n_seq_max) {}

  struct cell {
    pos_t pos;
    std::set<seq_id_t> seqs;
  };

  [[nodiscard]] uint32_t stream_of(seq_id_t s) const {
    return unified_ ? 0U : static_cast<uint32_t>(s);
  }
  [[nodiscard]] uint32_t free_in(seq_id_t s) const {
    return kv_size_ - static_cast<uint32_t>(streams_[stream_of(s)].size());
  }
  [[nodiscard]] std::vector<pos_t> positions(seq_id_t s) const {
    std::vector<pos_t> v;
    for (const cell& c : streams_[stream_of(s)]) {
      if (c.seqs.contains(s)) {
        v.push_back(c.pos);
      }
    }
    std::sort(v.begin(), v.end());
    return v;
  }
  [[nodiscard]] pos_t pmin(seq_id_t s) const {
    const auto v = positions(s);
    return v.empty() ? -1 : v.front();
  }
  [[nodiscard]] pos_t pmax(seq_id_t s) const {
    const auto v = positions(s);
    return v.empty() ? -1 : v.back();
  }
  [[nodiscard]] uint32_t used() const {
    size_t n = 0;
    for (const auto& st : streams_) {
      n += st.size();
    }
    return static_cast<uint32_t>(n);
  }

  void add(seq_id_t s, pos_t p0, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
      streams_[stream_of(s)].push_back(cell{p0 + static_cast<pos_t>(i), {s}});
    }
  }
  void rm(seq_id_t s, pos_t p0, pos_t p1) {
    norm(p0, p1);
    for (uint32_t st = 0; st < streams_.size(); ++st) {
      if (s >= 0 && st != stream_of(s)) {
        continue;
      }
      auto& cells = streams_[st];
      for (cell& c : cells) {
        if (c.pos >= p0 && c.pos < p1) {
          if (s < 0) {
            c.seqs.clear();
          } else {
            c.seqs.erase(s);
          }
        }
      }
      prune(cells);
    }
  }
  void cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
    if (src == dst) {
      return;
    }
    if (stream_of(src) == stream_of(dst)) {
      rm(dst, p0, p1);
      norm(p0, p1);
      for (cell& c : streams_[stream_of(src)]) {
        if (c.pos >= p0 && c.pos < p1 && c.seqs.contains(src)) {
          c.seqs.insert(dst);
        }
      }
      return;
    }
    std::vector<cell> copy;
    for (const cell& c : streams_[stream_of(src)]) {
      if (c.seqs.contains(src)) {
        copy.push_back(cell{c.pos, {dst}});
      }
    }
    streams_[stream_of(dst)] = std::move(copy);
  }
  void keep(seq_id_t s) {
    auto& cells = streams_[stream_of(s)];
    for (cell& c : cells) {
      if (c.seqs.contains(s)) {
        c.seqs = {s};
      } else {
        c.seqs.clear();
      }
    }
    prune(cells);
  }
  /// true if a cell of s with a position in [p0, p1) has another owner
  [[nodiscard]] bool shared(seq_id_t s, pos_t p0, pos_t p1) const {
    norm(p0, p1);
    for (const cell& c : streams_[stream_of(s)]) {
      if (c.pos >= p0 && c.pos < p1 && c.seqs.contains(s) && c.seqs.size() > 1) {
        return true;
      }
    }
    return false;
  }
  void shift(seq_id_t s, pos_t p0, pos_t p1, pos_t d) {
    norm(p0, p1);
    auto& cells = streams_[stream_of(s)];
    for (cell& c : cells) {
      if (c.pos >= p0 && c.pos < p1 && c.seqs.contains(s)) {
        c.pos += d;
        if (c.pos < 0) {
          c.seqs.clear();
        }
      }
    }
    prune(cells);
  }
  void div(seq_id_t s, pos_t p0, pos_t p1, int d) {
    norm(p0, p1);
    for (cell& c : streams_[stream_of(s)]) {
      if (c.pos >= p0 && c.pos < p1 && c.seqs.contains(s)) {
        c.pos /= d;
      }
    }
  }
  void clear() {
    for (auto& st : streams_) {
      st.clear();
    }
  }

 private:
  static void norm(pos_t& p0, pos_t& p1) {
    if (p0 < 0) {
      p0 = 0;
    }
    if (p1 < 0) {
      p1 = INT32_MAX;
    }
  }
  static void prune(std::vector<cell>& cells) {
    std::erase_if(cells, [](const cell& c) { return c.seqs.empty(); });
  }

  bool unified_;
  uint32_t kv_size_;
  std::vector<std::vector<cell>> streams_;
};

/// C-13 for a recurrent memory: the model is one state per sequence
/// (position and the group of sequences that share it, plan 8); decode,
/// seq_rm (the rule of S-66 / S-07), seq_cp, seq_keep, seq_add / seq_div
/// (moves of the state's position, unsupported on a shared state), clear,
/// and a probe that sharers have identical states.
void c13_recurrent(ctx& c, const target& t, memory_i& m, const config& cfg) {
  const uint32_t n_ops = model_ops();
  engine e(m, cfg);
  const auto n_seq = static_cast<seq_id_t>(cfg.params.n_seq_max);
  std::vector<int> grp(cfg.params.n_seq_max, -1);
  std::map<int, pos_t> gpos;
  int next_gid = 0;
  const auto pos_of = [&](seq_id_t q) {
    return grp[static_cast<size_t>(q)] < 0 ? -1 : gpos[grp[static_cast<size_t>(q)]];
  };
  const auto sharers = [&](seq_id_t q) {
    int k = 0;
    for (const int g : grp) {
      k += g >= 0 && g == grp[static_cast<size_t>(q)] ? 1 : 0;
    }
    return k;
  };
  const auto drop = [&](seq_id_t q) {
    const int g = grp[static_cast<size_t>(q)];
    grp[static_cast<size_t>(q)] = -1;
    if (g >= 0 && std::find(grp.begin(), grp.end(), g) == grp.end()) {
      gpos.erase(g);
    }
  };
  splitmix rng(0xC013ULL + 7U);
  const bool can_cp = has(t, BABE_KV_CAP_SEQ_CP);
  const bool can_add = has(t, BABE_KV_CAP_SEQ_ADD);
  uint64_t ok_decodes = 0;
  uint64_t refused = 0;
  for (uint32_t i = 0; i < n_ops; ++i) {
    const std::string at = "op #" + std::to_string(i) + " ";
    const uint32_t w = rng.below(100);
    const auto s = static_cast<seq_id_t>(rng.below(static_cast<uint32_t>(n_seq)));
    std::string what;
    if (w < 40) {
      const uint32_t n = 1 + rng.below(6);
      const pos_t p0 = pos_of(s) + 1;
      what = "decode seq " + std::to_string(s) + " at " + std::to_string(p0) + " +" +
             std::to_string(n);
      e.must_decode(c, s, p0, n);
      if (grp[static_cast<size_t>(s)] < 0 || sharers(s) > 1) {
        drop(s);  // a new state (zeroed) or a copy of a shared one
        grp[static_cast<size_t>(s)] = next_gid++;
      }
      gpos[grp[static_cast<size_t>(s)]] = p0 + static_cast<pos_t>(n) - 1;
      ++ok_decodes;
    } else if (w < 45) {
      // a token of two sequences in sync needs embd_all: failed_prepare
      const auto q = static_cast<seq_id_t>((s + 1) % n_seq);
      if (q == s || pos_of(q) != pos_of(s)) {
        continue;
      }
      what = "a token of seqs " + std::to_string(s) + " and " + std::to_string(q);
      const memory_status st = e.decode(c, std::vector<tok>{tok{pos_of(s) + 1, {s, q}}});
      c.require(st == memory_status::failed_prepare,
                at + what + " without embd_all: " + std::string(to_string(st)));
    } else if (w < 65) {
      const seq_id_t rs = rng.below(8) == 0 ? -1 : s;
      const pos_t top = std::max<pos_t>(pos_of(std::max<seq_id_t>(rs, 0)), 0) + 2;
      const pos_t p0 =
          rng.below(4) == 0 ? -1 : static_cast<pos_t>(rng.below(static_cast<uint32_t>(top)));
      const pos_t p1 =
          rng.below(3) == 0 ? -1 : static_cast<pos_t>(rng.below(static_cast<uint32_t>(top)));
      what = "seq_rm" + range_str(rs, p0, p1);
      const pos_t a = p0 < 0 ? 0 : p0;
      const pos_t b = p1 < 0 ? INT32_MAX : p1;
      bool want = true;
      if (rs < 0) {
        want = a == b || (a == 0 && b == INT32_MAX);
      } else {
        const pos_t p = pos_of(rs);
        want = !(p >= 0 && 0 < a && a <= p && p < b);
      }
      const bool can = m.can_seq_rm(rs, p0, p1);
      const bool did = m.seq_rm(rs, p0, p1);
      c.require(can == did && did == want, at + what + ": can " + std::to_string(can) + ", did " +
                                               std::to_string(did) + ", rule " +
                                               std::to_string(want));
      if (!did) {
        ++refused;
      } else if (rs < 0 && a != b) {
        for (seq_id_t q = 0; q < n_seq; ++q) {
          drop(q);
        }
      } else if (rs >= 0 && pos_of(rs) >= 0 && a <= pos_of(rs) && pos_of(rs) < b) {
        drop(rs);
      }
    } else if (w < 75 && can_cp) {
      const auto dst = static_cast<seq_id_t>(rng.below(static_cast<uint32_t>(n_seq)));
      const pos_t p0 = rng.below(2) == 0 ? -1 : static_cast<pos_t>(rng.below(8));
      what = "seq_cp(" + std::to_string(s) + ", " + std::to_string(dst) + ", " +
             std::to_string(p0) + ", -1)";
      m.seq_cp(s, dst, p0, -1);  // the range is ignored (B6)
      if (s != dst) {
        drop(dst);
        grp[static_cast<size_t>(dst)] = grp[static_cast<size_t>(s)];
      }
    } else if (w < 79) {
      what = "seq_keep(" + std::to_string(s) + ")";
      m.seq_keep(s);
      for (seq_id_t q = 0; q < n_seq; ++q) {
        if (q != s) {
          drop(q);
        }
      }
    } else if (w < 90 && can_add && pos_of(s) >= 0) {
      const pos_t p = pos_of(s);
      const bool is_add = w < 86;
      const pos_t p0 = static_cast<pos_t>(rng.below(static_cast<uint32_t>(p) + 2));
      const pos_t p1 = rng.below(3) == 0 ? -1 : p0 + static_cast<pos_t>(rng.below(4));
      const pos_t d = is_add ? static_cast<pos_t>(rng.below(7)) - 3 - (rng.below(6) == 0 ? p : 0)
                             : 2 + static_cast<pos_t>(rng.below(3));
      what = std::string(is_add ? "seq_add" : "seq_div") + range_str(s, p0, p1) + " by " +
             std::to_string(d);
      const bool in = p >= p0 && (p1 < 0 || p < p1) && (is_add ? d != 0 : d != 1);
      if (in && sharers(s) > 1) {
        expect_throws(c, errc::unsupported, at + what + " on a shared state", [&] {
          if (is_add) {
            m.seq_add(s, p0, p1, d);
          } else {
            m.seq_div(s, p0, p1, d);
          }
        });
      } else {
        if (is_add) {
          m.seq_add(s, p0, p1, d);
        } else {
          m.seq_div(s, p0, p1, d);
        }
        if (in) {
          const pos_t np = is_add ? p + d : p / d;
          if (np < 0) {
            drop(s);  // moved below 0: the state is dropped
          } else {
            gpos[grp[static_cast<size_t>(s)]] = np;
          }
        }
        c.require(e.update(c) == memory_status::no_update,
                  at + what + ": init_update is not no_update");
      }
    } else if (w < 92) {
      what = "clear";
      m.clear(rng.below(2) == 0);
      for (seq_id_t q = 0; q < n_seq; ++q) {
        drop(q);
      }
    } else if (has(t, BABE_KV_CAP_STATE_IO)) {
      what = "probe";
      for (seq_id_t q = 0; q < n_seq; ++q) {
        for (seq_id_t r = q + 1; r < n_seq; ++r) {
          if (grp[static_cast<size_t>(q)] >= 0 &&
              grp[static_cast<size_t>(q)] == grp[static_cast<size_t>(r)]) {
            c.require(e.probe(c, q).hash == e.probe(c, r).hash,
                      at + "sequences " + std::to_string(q) + " and " + std::to_string(r) +
                          " share a state but write different states");
          }
        }
      }
    }
    for (seq_id_t q = 0; q < n_seq; ++q) {
      c.require(m.seq_pos_min(q) == pos_of(q) && m.seq_pos_max(q) == pos_of(q),
                at + "after " + what + ": seq " + std::to_string(q) + " is " + pos_str(m, q) +
                    ", model " + std::to_string(pos_of(q)));
    }
    const uint32_t used = m.get_breakdown().cells_used;
    c.require(used == gpos.size(), at + "after " + what + ": " + std::to_string(used) +
                                       " cells used, model " + std::to_string(gpos.size()) +
                                       " states");
    try {
      m.check_invariants();
    } catch (const std::exception& ex) {
      c.require(false, at + "after " + what + ": invariants: " + ex.what());
    }
  }
  c.expect(ok_decodes > n_ops / 10,
           "too few successful decodes (" + std::to_string(ok_decodes) + "): the run did no work");
  c.expect(refused > 0 || n_ops < 50, "no seq_rm was refused: the rule was not exercised");
}

/// C-13 for a hybrid memory: the model is the attention part's cells
/// (kv_model, without placement) and one recurrent state per sequence
/// (position and the group of sharers), with the hybrid rules of plan
/// section 9 as verified (S-76, S-77): seq_rm follows the recurrent rule
/// (C3) and removes the same range from the attention part when accepted;
/// seq_cp needs a range that covers both sequences' attention positions;
/// seq_keep drops the other sequences from both parts (every stream);
/// seq_add / seq_div are refused on shared cells or a shared state and when
/// the parts would end the sequence at different positions (H1).
void c13_hybrid(ctx& c, const target& t, memory_i& m, const config& cfg) {
  const uint32_t n_ops = model_ops();
  engine e(m, cfg);
  const auto n_seq = static_cast<seq_id_t>(cfg.params.n_seq_max);
  kv_model attn(cfg.params.unified, cfg.params.n_seq_max, cfg.params.kv_size);
  std::vector<int> grp(cfg.params.n_seq_max, -1);
  std::map<int, pos_t> gpos;
  int next_gid = 0;
  const auto pos_of = [&](seq_id_t q) {
    return grp[static_cast<size_t>(q)] < 0 ? -1 : gpos[grp[static_cast<size_t>(q)]];
  };
  const auto sharers = [&](seq_id_t q) {
    int k = 0;
    for (const int g : grp) {
      k += g >= 0 && g == grp[static_cast<size_t>(q)] ? 1 : 0;
    }
    return k;
  };
  const auto drop = [&](seq_id_t q) {
    const int g = grp[static_cast<size_t>(q)];
    grp[static_cast<size_t>(q)] = -1;
    if (g >= 0 && std::find(grp.begin(), grp.end(), g) == grp.end()) {
      gpos.erase(g);
    }
  };
  const auto norm = [](pos_t& p0, pos_t& p1) {
    p0 = p0 < 0 ? 0 : p0;
    p1 = p1 < 0 ? INT32_MAX : p1;
  };
  splitmix rng(0xC013ULL + 11U + (cfg.params.unified ? 1U : 0U));
  const bool can_cp = has(t, BABE_KV_CAP_SEQ_CP);
  const bool can_add = has(t, BABE_KV_CAP_SEQ_ADD) && m.get_can_shift();
  uint64_t ok_decodes = 0;
  uint64_t refused = 0;
  uint64_t h1_refused = 0;
  for (uint32_t i = 0; i < n_ops; ++i) {
    const std::string at = "op #" + std::to_string(i) + " ";
    const uint32_t w = rng.below(100);
    const auto s = static_cast<seq_id_t>(rng.below(static_cast<uint32_t>(n_seq)));
    std::string what;
    if (w < 40) {
      uint32_t n = 1 + rng.below(6);
      const uint32_t free = attn.free_in(s);
      if (free < 8 && rng.below(3) == 0) {
        n = std::max(free + rng.below(2), 1U);  // the capacity boundary: fits / one too many
      }
      const pos_t p0 = pos_of(s) + 1;
      what = "decode seq " + std::to_string(s) + " at " + std::to_string(p0) + " +" +
             std::to_string(n);
      const bool fits = attn.free_in(s) >= n;
      const memory_status st = e.decode_run(c, s, p0, n);
      c.require(st == (fits ? memory_status::success : memory_status::failed_prepare),
                at + what + ": " + std::string(to_string(st)) + " with " +
                    std::to_string(attn.free_in(s)) + " free attention cells");
      if (fits) {
        attn.add(s, p0, n);
        if (grp[static_cast<size_t>(s)] < 0 || sharers(s) > 1) {
          drop(s);  // a new state (zeroed) or a copy of a shared one
          grp[static_cast<size_t>(s)] = next_gid++;
        }
        gpos[grp[static_cast<size_t>(s)]] = p0 + static_cast<pos_t>(n) - 1;
        ++ok_decodes;
      }
    } else if (w < 62) {
      const seq_id_t rs = rng.below(8) == 0 ? -1 : s;
      const pos_t top = std::max<pos_t>(pos_of(std::max<seq_id_t>(rs, 0)), 0) + 2;
      const pos_t p0 =
          rng.below(4) == 0 ? -1 : static_cast<pos_t>(rng.below(static_cast<uint32_t>(top)));
      const pos_t p1 =
          rng.below(3) == 0 ? -1 : static_cast<pos_t>(rng.below(static_cast<uint32_t>(top)));
      what = "seq_rm" + range_str(rs, p0, p1);
      pos_t a = p0;
      pos_t b = p1;
      norm(a, b);
      bool want = true;
      if (rs < 0) {
        want = a == b || (a == 0 && b == INT32_MAX);
      } else {
        const pos_t p = pos_of(rs);
        want = !(p >= 0 && 0 < a && a <= p && p < b);
      }
      const bool can = m.can_seq_rm(rs, p0, p1);
      const bool did = m.seq_rm(rs, p0, p1);
      c.require(can == did && did == want, at + what + ": can " + std::to_string(can) + ", did " +
                                               std::to_string(did) + ", rule " +
                                               std::to_string(want));
      if (!did) {
        ++refused;
      } else {
        attn.rm(rs, p0, p1);
        if (rs < 0 && a != b) {
          for (seq_id_t q = 0; q < n_seq; ++q) {
            drop(q);
          }
        } else if (rs >= 0 && pos_of(rs) >= 0 && a <= pos_of(rs) && pos_of(rs) < b) {
          drop(rs);
        }
      }
    } else if (w < 72 && can_cp) {
      const auto dst = static_cast<seq_id_t>(rng.below(static_cast<uint32_t>(n_seq)));
      const pos_t p0 = rng.below(2) == 0 ? -1 : static_cast<pos_t>(rng.below(4));
      what = "seq_cp(" + std::to_string(s) + ", " + std::to_string(dst) + ", " +
             std::to_string(p0) + ", -1)";
      // the state is shared whole: the range must cover both sequences
      bool whole = true;
      for (const seq_id_t q : {s, dst}) {
        whole = whole && (attn.pmin(q) < 0 || std::max<pos_t>(p0, 0) <= attn.pmin(q));
      }
      if (s != dst && !whole) {
        expect_throws(c, errc::unsupported, at + what + " of a partial range",
                      [&] { m.seq_cp(s, dst, p0, -1); });
        ++h1_refused;
      } else {
        m.seq_cp(s, dst, p0, -1);
        if (s != dst) {
          attn.cp(s, dst, -1, -1);
          drop(dst);
          grp[static_cast<size_t>(dst)] = grp[static_cast<size_t>(s)];
        }
      }
    } else if (w < 76) {
      what = "seq_keep(" + std::to_string(s) + ")";
      m.seq_keep(s);
      attn.keep(s);
      for (seq_id_t q = 0; q < n_seq; ++q) {
        if (q != s) {
          attn.rm(q, -1, -1);  // every stream (S-77)
          drop(q);
        }
      }
    } else if (w < 90 && can_add && pos_of(s) >= 0) {
      // the server's context shift, or a random move
      const pos_t p = pos_of(s);
      const bool is_add = w < 86;
      pos_t p0 = static_cast<pos_t>(rng.below(static_cast<uint32_t>(p) + 2));
      pos_t p1 = rng.below(3) == 0 ? -1 : p0 + static_cast<pos_t>(rng.below(4));
      pos_t d =
          is_add ? -1 - static_cast<pos_t>(rng.below(3)) : 2 + static_cast<pos_t>(rng.below(2));
      if (is_add && rng.below(2) == 0 && attn.pmin(s) >= 0 && p - attn.pmin(s) >= 4) {
        // seq_rm(n_keep, n_keep + n_discard) has removed the range first
        const pos_t keep = attn.pmin(s) + 1;
        const pos_t nd = 1 + static_cast<pos_t>(rng.below(static_cast<uint32_t>(p - keep - 1)));
        c.require(m.seq_rm(s, keep, keep + nd), at + "seq_rm of a context shift refused");
        attn.rm(s, keep, keep + nd);
        p0 = keep + nd;
        p1 = -1;
        d = -nd;
      }
      what = std::string(is_add ? "seq_add" : "seq_div") + range_str(s, p0, p1) + " by " +
             std::to_string(d);
      pos_t a = p0;
      pos_t b = p1;
      norm(a, b);
      const auto moved = [&](pos_t x) -> pos_t {
        if (x < a || x >= b) {
          return x;
        }
        const pos_t y = is_add ? x + d : x / d;
        return y < 0 ? -1 : y;
      };
      pos_t attn_last = -1;
      bool any = false;
      for (const pos_t x : attn.positions(s)) {
        attn_last = std::max(attn_last, moved(x));
        any = any || (x >= a && x < b);
      }
      const bool state_in = p >= a && p < b;
      const bool refuse =
          attn.shared(s, p0, p1) || (state_in && sharers(s) > 1) || attn_last != moved(p);
      if (refuse) {
        expect_throws(c, errc::unsupported, at + what, [&] {
          if (is_add) {
            m.seq_add(s, p0, p1, d);
          } else {
            m.seq_div(s, p0, p1, d);
          }
        });
        h1_refused += attn_last != moved(p) ? 1U : 0U;
      } else {
        if (is_add) {
          m.seq_add(s, p0, p1, d);
          attn.shift(s, p0, p1, d);
        } else {
          m.seq_div(s, p0, p1, d);
          attn.div(s, p0, p1, d);
        }
        if (state_in) {
          if (moved(p) < 0) {
            drop(s);
          } else {
            gpos[grp[static_cast<size_t>(s)]] = moved(p);
          }
        }
        const memory_status st = e.update(c);
        c.require(st == (any ? memory_status::success : memory_status::no_update),
                  at + what + ": init_update returned " + std::string(to_string(st)));
      }
    } else if (w < 92) {
      what = "clear";
      m.clear(rng.below(2) == 0);
      attn.clear();
      for (seq_id_t q = 0; q < n_seq; ++q) {
        drop(q);
      }
    } else {
      what = "probe";
      if (has(t, BABE_KV_CAP_STATE_IO)) {
        for (seq_id_t q = 0; q < n_seq; ++q) {
          const auto pr = e.probe(c, q);
          c.require(pr.ok && pr.visible == (pos_of(q) >= 0 ? 1U : 0U),
                    at + "probe of seq " + std::to_string(q));
        }
      }
    }
    for (seq_id_t q = 0; q < n_seq; ++q) {
      const pos_t want_max =
          pos_of(q) < 0 || attn.pmax(q) < 0 ? -1 : std::min(attn.pmax(q), pos_of(q));
      const pos_t want_min =
          pos_of(q) < 0 || attn.pmin(q) < 0 ? -1 : std::max(attn.pmin(q), pos_of(q));
      c.require(attn.pmax(q) == pos_of(q),
                at + "after " + what + ": the model breaks H1 for seq " + std::to_string(q));
      c.require(m.seq_pos_min(q) == want_min && m.seq_pos_max(q) == want_max,
                at + "after " + what + ": seq " + std::to_string(q) + " is " + pos_str(m, q) +
                    ", model " + std::to_string(want_min) + ".." + std::to_string(want_max));
    }
    const uint32_t used = m.get_breakdown().cells_used;
    const auto want_used = attn.used() + static_cast<uint32_t>(gpos.size());
    c.require(used == want_used, at + "after " + what + ": " + std::to_string(used) +
                                     " cells used, model " + std::to_string(want_used));
    try {
      m.check_invariants();
    } catch (const std::exception& ex) {
      c.require(false, at + "after " + what + ": invariants: " + ex.what());
    }
  }
  c.expect(ok_decodes > n_ops / 10,
           "too few successful decodes (" + std::to_string(ok_decodes) + "): the run did no work");
  c.expect(refused > 0 || n_ops < 50, "no seq_rm was refused: the rule was not exercised");
  c.expect(h1_refused > 0 || n_ops < 50 || !can_add,
           "no operation was refused for H1: the hybrid rules were not exercised");
}

void c13(ctx& c, const target& t) {
  const uint32_t n_ops = model_ops();
  for_each_layout(c, t, 3, 16, [&](memory_i& m, const config& cfg) {
    const memory_info& info = m.info();
    if (info.kind == memory_kind::recurrent) {
      c13_recurrent(c, t, m, cfg);
      return;
    }
    if (info.kind == memory_kind::hybrid && info.swa == swa_type::none) {
      c13_hybrid(c, t, m, cfg);
      return;
    }
    // iSWA: the model describes the base child (every token, no window);
    // the SWA child holds a subset, checked through bounds, the probe of
    // layer 0 and the engine's re-processing rule (plan section 7)
    const bool iswa = info.kind == memory_kind::attention_swa;
    if ((info.kind != memory_kind::attention || info.swa != swa_type::none) && !iswa) {
      c.skip(
          "the C-13 model covers attention memories without a window, iSWA, recurrent and "
          "hybrid memories without a window");
    }
    engine e(m, cfg);
    const auto n_seq = cfg.params.n_seq_max;
    kv_model model(cfg.params.unified, n_seq, cfg.params.kv_size);
    splitmix rng(0xC013ULL + (cfg.params.unified ? 1U : 0U));
    const bool can_cp = has(t, BABE_KV_CAP_SEQ_CP);
    const bool can_add = has(t, BABE_KV_CAP_SEQ_ADD) && m.get_can_shift();
    uint64_t ok_decodes = 0;
    for (uint32_t i = 0; i < n_ops; ++i) {
      const std::string at = "op #" + std::to_string(i) + " ";
      const uint32_t w = rng.below(100);
      const auto s = static_cast<seq_id_t>(rng.below(n_seq));
      std::string what;
      if (w < 45) {
        uint32_t n = 1 + rng.below(6);
        const uint32_t free = model.free_in(s);
        if (free < 8 && rng.below(3) == 0) {
          n = std::max(free + rng.below(2), 1U);  // the capacity boundary: fits / one too many
        }
        if (iswa && !policies::can_reuse_prefix(m, s, model.pmax(s) + 1)) {
          // the window lost what the next token attends to: re-process
          c.require(m.seq_rm(s, -1, -1), at + "seq_rm(s, -1, -1) of a lost window refused");
          model.rm(s, -1, -1);
        }
        const pos_t p0 = model.pmax(s) + 1;
        what = "decode seq " + std::to_string(s) + " at " + std::to_string(p0) + " +" +
               std::to_string(n);
        const bool fits = model.free_in(s) >= n;
        const memory_status st = e.decode_run(c, s, p0, n);
        c.require(st == (fits ? memory_status::success : memory_status::failed_prepare),
                  at + what + ": " + std::string(to_string(st)) + " with " +
                      std::to_string(model.free_in(s)) + " free cells in the stream");
        if (fits) {
          model.add(s, p0, n);
          ++ok_decodes;
        }
      } else if (w < 65) {
        const seq_id_t rs = rng.below(8) == 0 ? -1 : s;
        const pos_t top = std::max<pos_t>(model.pmax(std::max(rs, 0)), 0) + 2;
        const pos_t p0 =
            rng.below(4) == 0 ? -1 : static_cast<pos_t>(rng.below(static_cast<uint32_t>(top)));
        const pos_t p1 =
            rng.below(3) == 0 ? -1 : std::max<pos_t>(p0, 0) + 1 + static_cast<pos_t>(rng.below(5));
        what = "seq_rm" + range_str(rs, p0, p1);
        const bool can = m.can_seq_rm(rs, p0, p1);
        const bool did = m.seq_rm(rs, p0, p1);
        c.require(can && did, at + what + ": refused (can " + std::to_string(can) + ")");
        model.rm(rs, p0, p1);
      } else if (w < 75 && can_cp) {
        auto dst = static_cast<seq_id_t>(rng.below(n_seq));
        if (dst == s) {
          dst = static_cast<seq_id_t>((static_cast<uint32_t>(s) + 1U) % n_seq);
        }
        pos_t p0 = -1;
        pos_t p1 = -1;
        if (cfg.params.unified && rng.below(2) == 0) {
          p0 = static_cast<pos_t>(rng.below(static_cast<uint32_t>(model.pmax(s) + 2)));
          p1 = p0 + 1 + static_cast<pos_t>(rng.below(6));
        }
        what = "seq_cp(" + std::to_string(s) + ", " + std::to_string(dst) + ", " +
               std::to_string(p0) + ", " + std::to_string(p1) + ")";
        m.seq_cp(s, dst, p0, p1);
        model.cp(s, dst, p0, p1);
      } else if (w < 79) {
        what = "seq_keep(" + std::to_string(s) + ")";
        m.seq_keep(s);
        model.keep(s);
      } else if (w < 87 && can_add && model.pmax(s) >= 0) {
        // seq_add of [p0, p1) with a random end (-1: the rest of the
        // sequence), never merging positions: the shifted cells must not land
        // on a position the sequence keeps
        const auto pos = model.positions(s);
        const pos_t p0 = pos[rng.below(static_cast<uint32_t>(pos.size()))];
        pos_t p1 = rng.below(3) == 0 ? -1
                                     : p0 + 1 +
                                           static_cast<pos_t>(rng.below(static_cast<uint32_t>(
                                               std::max<pos_t>(model.pmax(s) - p0, 0) + 3)));
        pos_t d = 1 + static_cast<pos_t>(rng.below(3));
        if (rng.below(2) == 0) {
          d = -d;
        }
        auto merges = [&](pos_t end, pos_t by) {
          const pos_t hi = end < 0 ? INT32_MAX : end;
          for (const pos_t p : pos) {
            if (p >= p0 && p < hi) {
              const pos_t q = p + by;
              for (const pos_t o : pos) {
                if ((o < p0 || o >= hi) && o == q) {
                  return true;
                }
              }
            }
          }
          return false;
        };
        if (merges(p1, d)) {
          d = -d;  // the other direction
        }
        if (merges(p1, d)) {
          p1 = -1;  // the whole tail moved up cannot merge
          d = std::abs(d);
        }
        what = "seq_add" + range_str(s, p0, p1) + " by " + std::to_string(d);
        if (model.shared(s, p0, p1)) {
          expect_throws(c, errc::unsupported, at + what + " on shared cells",
                        [&] { m.seq_add(s, p0, p1, d); });
        } else {
          m.seq_add(s, p0, p1, d);
          model.shift(s, p0, p1, d);
          const memory_status st = e.update(c);
          c.require(st == memory_status::success,
                    at + what + ": init_update returned " + std::string(to_string(st)));
        }
      } else if (w < 92 && can_add && model.pmax(s) >= 0) {
        // seq_div of a random range by 2..4 (positions may merge, S-24)
        const pos_t top = model.pmax(s) + 2;
        const pos_t p0 =
            rng.below(3) == 0 ? -1 : static_cast<pos_t>(rng.below(static_cast<uint32_t>(top)));
        const pos_t p1 =
            rng.below(3) == 0 ? -1 : std::max<pos_t>(p0, 0) + 1 + static_cast<pos_t>(rng.below(8));
        const int d = 2 + static_cast<int>(rng.below(3));
        what = "seq_div" + range_str(s, p0, p1) + " by " + std::to_string(d);
        if (model.shared(s, p0, p1)) {
          expect_throws(c, errc::unsupported, at + what + " on shared cells",
                        [&] { m.seq_div(s, p0, p1, d); });
        } else {
          // a K-shift is pending iff the range holds a cell of s
          bool any = false;
          for (const pos_t p : model.positions(s)) {
            any = any || (p >= std::max<pos_t>(p0, 0) && (p1 < 0 || p < p1));
          }
          m.seq_div(s, p0, p1, d);
          model.div(s, p0, p1, d);
          const memory_status st = e.update(c);
          c.require(st == (any ? memory_status::success : memory_status::no_update),
                    at + what + ": init_update returned " + std::string(to_string(st)));
        }
      } else if (w < 93) {
        what = "clear";
        m.clear(rng.below(2) == 0);
        model.clear();
      } else {
        what = "probe";
        for (seq_id_t q = 0; q < static_cast<seq_id_t>(n_seq); ++q) {
          if (model.free_in(q) == 0 || (iswa && m.seq_pos_max(q) != model.pmax(q))) {
            continue;
          }
          const auto p = e.probe(c, q);
          const auto expect = static_cast<uint32_t>(model.positions(q).size()) + 1U;
          c.require(p.ok && p.visible == expect, at + "probe of seq " + std::to_string(q) +
                                                     " sees " + std::to_string(p.visible) +
                                                     " cells (model: " + std::to_string(expect) +
                                                     ")");
        }
      }
      for (seq_id_t q = 0; q < static_cast<seq_id_t>(n_seq); ++q) {
        const pos_t lo = m.seq_pos_min(q);
        const pos_t hi = m.seq_pos_max(q);
        const bool ok = iswa ? (hi <= model.pmax(q) && (lo == -1) == (hi == -1) &&
                                (lo == -1 || (lo >= model.pmin(q) && lo <= hi)))
                             : (lo == model.pmin(q) && hi == model.pmax(q));
        c.require(ok, at + "after " + what + ": seq " + std::to_string(q) + " is " + pos_str(m, q) +
                          ", model " + std::to_string(model.pmin(q)) + ".." +
                          std::to_string(model.pmax(q)));
      }
      const uint32_t used = m.get_breakdown().cells_used;
      c.require(iswa ? (used >= model.used() && used <= 2 * model.used()) : used == model.used(),
                at + "after " + what + ": " + std::to_string(used) + " cells used, model " +
                    std::to_string(model.used()));
      try {
        m.check_invariants();
      } catch (const std::exception& ex) {
        c.require(false, at + "after " + what + ": invariants: " + ex.what());
      }
    }
    c.expect(ok_decodes > n_ops / 10, "too few successful decodes (" + std::to_string(ok_decodes) +
                                          "): the run did no work");
  });
}

// ---------------------------------------------------------------------------
// C-14 V5: a pending shift blocks init_batch and state_write

void c14(ctx& c, const target& t) {
  if (!has(t, BABE_KV_CAP_SEQ_ADD) || !has(t, BABE_KV_CAP_SHIFT)) {
    c.skip("needs CAP_SEQ_ADD and CAP_SHIFT");
  }
  for_each_layout(c, t, 1, 32, [&](memory_i& m, const config& cfg) {
    const bool can_shift = m.get_can_shift();
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 6);
    if (is_recurrent(m)) {
      // nothing is ever pending (B8, B9): seq_add moves the state's
      // position, init_batch and state_write go on, init_update is no_update
      m.seq_add(0, 2, -1, 2);
      c.expect(m.seq_pos_max(0) == 7, "recurrent seq_add(0, 2, -1, 2) of 5: " + pos_str(m, 0));
      if (has(t, BABE_KV_CAP_STATE_IO)) {
        buffer_writer w;
        m.state_write(w);
        c.expect(w.n_bytes() == m.state_size(), "recurrent state_write after seq_add");
      }
      c.expect(e.update(c) == memory_status::no_update, "recurrent: init_update is not no_update");
      e.must_decode(c, 0, 8, 1);
      check_inv(c, m, "recurrent seq_add");
      return;
    }
    m.seq_add(0, 2, -1, 2);
    uint64_t d0 = 0;
    const bool digest = try_digest(m, &d0);
    const memory_status st = e.decode_run(c, 0, 8, 1);
    c.expect(st == memory_status::failed_prepare,
             "init_batch with a pending shift: " + std::string(to_string(st)) +
                 " (expected failed_prepare)");
    uint64_t d1 = 0;
    if (digest && try_digest(m, &d1)) {
      c.expect(d1 == d0, "the blocked init_batch changed the state");
    }
    if (has(t, BABE_KV_CAP_STATE_IO)) {
      expect_throws(c, errc::pending_update, "state_write with a pending shift", [&] {
        buffer_writer w;
        m.state_write(w);
      });
    } else {
      c.note("state_write part not checked: no CAP_STATE_IO");
    }
    if (!can_shift) {
      // the shift cannot be performed (e.g. iSWA without swa_full): it stays
      // pending and blocks (C-09, V5) until the shifted cells are removed
      // (S-63 (3): a pending shift that moves no occupied cell is performed
      // as a no-op) or the memory is cleared
      c.expect(e.update(c) == memory_status::failed_compute,
               "get_can_shift() == false: init_update with a pending shift is not failed_compute");
      c.expect(e.decode_run(c, 0, 8, 1) == memory_status::failed_prepare,
               "init_batch after a refused update: the shift must stay pending");
      c.require(m.seq_rm(0, 4, -1), "seq_rm(0, 4, -1) of the shifted cells refused");
      c.expect(e.update(c) == memory_status::success,
               "the shifted cells were removed: init_update is not success (S-63)");
      c.expect(m.seq_pos_max(0) == 1, "after seq_rm(0, 4, -1): " + pos_str(m, 0));
      c.expect(e.decode_run(c, 0, 2, 1) == memory_status::success,
               "init_batch after the shifted cells were removed and the no-op update ran");
      check_inv(c, m, "removal of the shifted cells");
      m.seq_add(0, 2, -1, 2);  // 0 1 2 -> 0 1 4
      c.expect(e.decode_run(c, 0, 5, 1) == memory_status::failed_prepare,
               "init_batch with a second pending shift");
      m.clear(true);
      e.must_decode(c, 0, 0, 1);
      check_inv(c, m, "clear of a pending shift");
      return;
    }
    c.expect(e.update(c) == memory_status::success, "init_update with a pending shift");
    e.must_decode(c, 0, 8, 1);
    check_inv(c, m, "K-shift");
  });
}

// ---------------------------------------------------------------------------
// C-10 state roundtrip through the host envelope (P-STATE, shortened)

void c10(ctx& c, const target& t) {
  if (!has(t, BABE_KV_CAP_STATE_IO)) {
    c.skip("needs CAP_STATE_IO");
  }
  for_each_layout(c, t, 2, 16, [&](memory_i& m, const config& cfg) {
    engine e(m, cfg);
    e.must_decode(c, 0, 0, 6);
    e.must_decode(c, 1, 0, 4);
    c.require(m.seq_rm(0, 2, 3), "seq_rm(0, 2, 3) was refused");
    // size, determinism, envelope size
    const std::vector<std::byte> p1 = payload_of(m);
    c.expect(payload_of(m) == p1, "two state_write calls wrote different bytes");
    c.expect(m.state_size(-1, state_all) == p1.size(), "state_size != bytes of state_write");
    c.expect(m.state_size(0, state_all) == payload_of(m, 0).size(),
             "state_size(0) != bytes of state_write(0)");
    const std::vector<std::byte> whole = saved(m, cfg, -1);
    c.expect(saved_state_size(m, cfg.spec, cfg.params, -1, state_all) == whole.size(),
             "saved_state_size != bytes of save_state");
    try {
      const state_blob_info info = verify_state_blob(whole);
      c.expect(info.header.state_format_id == t.factory->state_format_id,
               "the envelope names format '" + info.header.state_format_id + "', the factory '" +
                   t.factory->state_format_id + "'");
      c.expect(info.payload_bytes == p1.size(), "the envelope payload is not state_write's");
    } catch (const error& ex) {
      c.expect(false, std::string("verify_state_blob: ") + ex.what());
    }

    // the whole memory into a second instance (that holds other data)
    auto m2 = create_or_fail(c, t, cfg);
    engine e2(*m2, cfg);
    e2.must_decode(c, 1, 0, 9);
    {
      buffer_reader r(whole);
      load_state(*m2, cfg.spec, cfg.params, r, -1, state_all);
      c.expect(r.n_remaining() == 0, "load_state left bytes unread");
    }
    check_inv(c, *m2, "loading a whole state");
    for (const seq_id_t s : {0, 1}) {
      c.expect(m2->seq_pos_min(s) == m.seq_pos_min(s) && m2->seq_pos_max(s) == m.seq_pos_max(s),
               "seq " + std::to_string(s) + ": positions " + pos_str(*m2, s) + " after the load, " +
                   pos_str(m, s) + " saved");
    }
    c.expect(payload_of(*m2) == p1, "the restored memory writes other bytes");
    for (const seq_id_t s : {0, 1}) {
      const engine::probe_result a = e.probe(c, s);
      const engine::probe_result b = e2.probe(c, s);
      c.expect(a.ok && b.ok && a.visible == b.visible && a.hash == b.hash,
               "seq " + std::to_string(s) + ": the restored memory attends to other K/V (" +
                   std::to_string(b.visible) + " cells visible, saved " +
                   std::to_string(a.visible) + ")");
    }

    // sequence 0 into sequence 1 of a third instance; sequence 0 stays
    auto m3 = create_or_fail(c, t, cfg);
    engine e3(*m3, cfg);
    e3.must_decode(c, 0, 0, 3);
    e3.must_decode(c, 1, 0, 2);
    const std::vector<std::byte> one = saved(m, cfg, 0);
    {
      buffer_reader r(one);
      load_state(*m3, cfg.spec, cfg.params, r, 1, state_all);
    }
    check_inv(c, *m3, "loading a sequence state into another sequence");
    if (m.info().swa == swa_type::none) {
      c.expect(m3->seq_pos_min(1) == m.seq_pos_min(0) && m3->seq_pos_max(1) == m.seq_pos_max(0),
               "seq 1 after loading seq 0: " + pos_str(*m3, 1) + ", saved " + pos_str(m, 0));
    } else {
      // a sequence state of a window holds only the window of its last
      // position (llama-verification.md part 1, 3.17)
      c.expect(m3->seq_pos_max(1) == m.seq_pos_max(0) && m3->seq_pos_min(1) >= m.seq_pos_min(0) &&
                   policies::can_reuse_prefix(*m3, 1, m.seq_pos_max(0) + 1),
               "seq 1 after loading seq 0: " + pos_str(*m3, 1) + ", saved " + pos_str(m, 0));
    }
    c.expect(m3->seq_pos_max(0) == 2, "loading into seq 1 changed seq 0: " + pos_str(*m3, 0));
    c.expect(e3.probe(c, 1).visible == e.probe(c, 0).visible,
             "the restored sequence sees another number of cells");

    // refused loads change nothing (S-44)
    uint64_t d0 = 0;
    const bool digest = try_digest(*m3, &d0);
    const std::vector<std::byte> before = payload_of(*m3);
    const auto refused = [&](const std::vector<std::byte>& blob, seq_id_t seq, errc code,
                             const std::string& what) {
      expect_throws(c, code, what, [&] {
        buffer_reader r(blob);
        load_state(*m3, cfg.spec, cfg.params, r, seq, state_all);
      });
      uint64_t d1 = 0;
      if (digest && try_digest(*m3, &d1)) {
        c.expect(d1 == d0, what + " changed the state");
      }
      c.expect(payload_of(*m3) == before, what + " changed state_write");
    };
    refused(std::vector<std::byte>(one.begin(), one.end() - 1), 0, errc::state_format,
            "a truncated state");
    std::vector<std::byte> damaged = one;
    // a byte of the payload's rows (that still parses, so the trailer's
    // CRC-32 finds it): the middle of a KV sequence state; the last payload
    // byte of a recurrent one, whose middle holds the row sizes (S-72)
    damaged[is_recurrent(m) ? damaged.size() - 13 : damaged.size() / 2] ^= std::byte{0x04};
    refused(damaged, 0, errc::state_format, "a damaged state");
    refused(whole, 0, errc::state_mismatch, "a whole-memory state into a sequence");
    model_memory_spec other = cfg.spec;
    other.arch = "conformance-other";
    {
      buffer_writer w;
      save_state(*m3, other, cfg.params, w, 0, state_all);  // the host claims another model
      refused(w.take(), 0, errc::state_mismatch, "a state of another model");
    }
    check_inv(c, *m3, "refused loads");
  });
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// C-15 engine policies (babe_kv_policies) on the toy model

/// C-15 for a recurrent target (plan 10.2, docs/policies.md "Recurrent
/// memories"): prompt_cache_reuse keeps the state only for a prompt that
/// continues it and otherwise re-processes or restores a checkpoint (the
/// full state as state_partial_only) at checkpoint position + 1;
/// rollback_batch reports the sequence it cannot roll back; context_shift
/// moves the state's position only (llama.cpp), the next token continues
/// the full history.
void c15_recurrent(ctx& c, const target& t) {
  ref::toy_recurrent_config tc;
  tc.seed = 9;
  const ref::toy_recurrent toy(tc);
  config cfg;
  cfg.spec = toy.spec();
  cfg.params.n_seq_max = 1;
  cfg.params.n_ubatch = 8;
  cfg.params.type_k = dtype::f32;
  cfg.params.type_v = dtype::f32;
  cfg.name = "toy recurrent";
  std::string why;
  auto mem = create(t, cfg, &why);
  if (!mem) {
    c.skip(why);
  }
  memory_i& m = *mem;
  const float tol = 1e-5F;
  batch_allocr balloc;
  ref::toy_rec_options opt;
  opt.n_ubatch = 8;
  // decodes tokens[from, size) at their index positions (or at pos0 + k) and
  // compares the outputs with forward_full(history), history = the tokens
  // the state has seen
  const auto run = [&](const std::vector<int32_t>& tokens, size_t from,
                       const std::vector<int32_t>& history, pos_t pos0, const std::string& what) {
    std::vector<ref::toy_rec_token> batch;
    for (size_t i = from; i < tokens.size(); ++i) {
      batch.push_back({tokens[i], pos0 + static_cast<pos_t>(i - from), {0}, true});
    }
    const ref::toy_rec_result r = toy.decode(m, balloc, batch, opt);
    c.require(r.status == memory_status::success,
              what + ": decode returned " + std::string(to_string(r.status)));
    const auto want = toy.forward_full(history);
    const size_t off = history.size() - batch.size();
    for (size_t i = 0; i < batch.size(); ++i) {
      const float err = max_err(r.out[i], want[off + i]);
      c.expect(err <= tol, what + ": token " + std::to_string(from + i) +
                               " differs from the oracle by " + std::to_string(err));
    }
  };
  std::vector<int32_t> cached;
  for (int i = 0; i < 20; ++i) {
    cached.push_back((i * 5 + 1) % static_cast<int32_t>(tc.n_vocab));
  }
  run(cached, 0, cached, 0, "prompt of 20 tokens");

  // 12 shared tokens: the state (at 19) cannot go back, full re-processing
  std::vector<int32_t> prompt(cached.begin(), cached.begin() + 12);
  for (const int32_t x : {7, 8, 9, 10}) {
    prompt.push_back(x);
  }
  policies::reuse_result rr =
      policies::prompt_cache_reuse(m, 0, cached, prompt, nullptr, policies::reuse_options{});
  c.expect(rr.n_past == 0 && rr.full_reprocess && m.seq_pos_max(0) == -1,
           "prompt_cache_reuse of 12 shared tokens: n_past " + std::to_string(rr.n_past) +
               ", sequence " + pos_str(m, 0));
  run(prompt, 0, prompt, 0, "re-processed prompt");
  // a prompt that continues the state keeps it
  std::vector<int32_t> longer = prompt;
  longer.push_back(11);
  longer.push_back(12);
  const pos_t n_past = policies::prompt_cache_reuse(m, 0, prompt, longer);
  c.expect(n_past == 16 && m.seq_pos_max(0) == 15,
           "prompt_cache_reuse of a continuing prompt: n_past " + std::to_string(n_past));
  const std::vector<int32_t> first(longer.begin(), longer.begin() + 17);
  run(first, 16, first, 16, "the continued prompt");

  policies::checkpoint_store store(4, 0);
  const bool state_io = has(t, BABE_KV_CAP_STATE_IO);
  if (state_io) {
    // the checkpoint holds the state at 16 (the full state as partial); a
    // full hit (n_past 17) cannot keep the state at 17 and restores it
    c.expect(store.maybe_checkpoint(m, 0, 16), "maybe_checkpoint refused");
  } else {
    c.note("checkpoint part not checked: no CAP_STATE_IO");
  }
  run(longer, 17, longer, 17, "the last prompt token");
  if (state_io) {
    rr = policies::prompt_cache_reuse(m, 0, longer, longer, &store, policies::reuse_options{});
    c.expect(rr.from_checkpoint && rr.n_past == 17 && m.seq_pos_max(0) == 16,
             "full hit with a checkpoint at 16: n_past " + std::to_string(rr.n_past) +
                 (rr.from_checkpoint ? "" : ", not from the checkpoint") + ", sequence " +
                 pos_str(m, 0));
    run(longer, 17, longer, 17, "after the restore");
  }

  // rollback_batch: the batch continued the state, which cannot be cut back
  {
    const std::vector<ref::toy_rec_token> batch{{3, 18, {0}, true}, {4, 19, {0}, true}};
    c.require(toy.decode(m, balloc, batch, opt).status == memory_status::success,
              "decode before the rollback failed");
    const std::vector<seq_id_t> refused = policies::rollback_batch(m, balloc);
    c.expect(refused == std::vector<seq_id_t>{0} && m.seq_pos_max(0) == 19,
             "rollback_batch of a continued recurrent state: sequence " + pos_str(m, 0) +
                 (refused.empty() ? ", nothing reported" : ""));
    // the engine restores a checkpoint (or removes the sequence)
    if (state_io) {
      const std::optional<pos_t> back = store.restore_at_or_before(m, 0, 18);
      c.expect(back.has_value() && *back == 17 && m.seq_pos_max(0) == 16,
               "restore after the refused rollback: " + pos_str(m, 0));
    } else {
      c.require(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
      run(longer, 0, longer, 0, "re-processing after the refused rollback");
    }
  }
  std::vector<int32_t> history(longer.begin(), longer.begin() + m.seq_pos_max(0) + 1);

  // context_shift: keep 4, discard 6; only the position moves (llama.cpp),
  // the state still holds every token
  if (!has(t, BABE_KV_CAP_SEQ_ADD) || !m.get_can_shift()) {
    c.note("context shift part not checked: needs CAP_SEQ_ADD and get_can_shift()");
    check_inv(c, m, "policies");
    return;
  }
  const pos_t before = m.seq_pos_max(0);
  c.require(policies::context_shift(m, 0, 4, 6, shift_fn{}), "context_shift refused");
  c.expect(m.seq_pos_min(0) == before - 6 && m.seq_pos_max(0) == before - 6,
           "context_shift(4, 6) of a state at " + std::to_string(before) + ": " + pos_str(m, 0));
  std::vector<int32_t> more = history;
  more.push_back(21);
  more.push_back(22);
  const std::vector<int32_t> next{21, 22};
  run(next, 0, more, before - 5, "decode after the context shift");
  check_inv(c, m, "policies");
}

/// C-15 for a hybrid target (plan 10.2, docs/policies.md "Hybrid memories"):
/// prompt_cache_reuse keeps the state only for a prompt that continues it
/// and otherwise re-processes or restores a checkpoint (the recurrent part as
/// state_partial_only; the restore truncates the attention part in the same
/// call) at checkpoint position + 1; rollback_batch reports the sequence it
/// cannot roll back; context_shift removes and moves the attention part
/// (K-shift) and moves the state's position, which keeps every token
/// (llama.cpp): the next token equals toy_hybrid::forward_shifted.
void c15_hybrid(ctx& c, const target& t) {
  const ref::toy_hybrid_config tc = toy_hybrid_for(9);
  const ref::toy_hybrid toy(tc);
  config cfg;
  cfg.spec = toy.spec();
  cfg.params.kv_size = 64;
  cfg.params.n_seq_max = 1;
  cfg.params.n_ubatch = 8;
  cfg.params.type_k = dtype::f32;
  cfg.params.type_v = dtype::f32;
  cfg.name = "toy hybrid";
  std::string why;
  auto mem = create(t, cfg, &why);
  if (!mem) {
    c.skip(why);
  }
  memory_i& m = *mem;
  const float tol = 1e-5F;
  batch_allocr balloc;
  ref::toy_hybrid_options opt;
  opt.n_ubatch = 8;
  // decodes tokens[from, size) at their index positions and compares the
  // outputs with forward_full(tokens)
  const auto run = [&](const std::vector<int32_t>& tokens, size_t from, const std::string& what) {
    std::vector<ref::toy_hybrid_token> batch;
    for (size_t i = from; i < tokens.size(); ++i) {
      batch.push_back({tokens[i], static_cast<pos_t>(i), {0}, true});
    }
    const ref::toy_hybrid_result r = toy.decode(m, balloc, batch, opt);
    c.require(r.status == memory_status::success,
              what + ": decode returned " + std::string(to_string(r.status)));
    const auto want = toy.forward_full(tokens);
    for (size_t i = from; i < tokens.size(); ++i) {
      const float err = max_err(r.out[i - from], want[i]);
      c.expect(err <= tol, what + ": token " + std::to_string(i) + " differs from the oracle by " +
                               std::to_string(err));
    }
  };
  std::vector<int32_t> cached;
  for (int i = 0; i < 20; ++i) {
    cached.push_back((i * 5 + 1) % static_cast<int32_t>(tc.n_vocab));
  }
  run(cached, 0, "prompt of 20 tokens");

  // 12 shared tokens: the state (at 19) cannot go back, full re-processing
  std::vector<int32_t> prompt(cached.begin(), cached.begin() + 12);
  for (const int32_t x : {7, 8, 9, 10}) {
    prompt.push_back(x);
  }
  policies::reuse_result rr =
      policies::prompt_cache_reuse(m, 0, cached, prompt, nullptr, policies::reuse_options{});
  c.expect(rr.n_past == 0 && rr.full_reprocess && m.seq_pos_max(0) == -1,
           "prompt_cache_reuse of 12 shared tokens: n_past " + std::to_string(rr.n_past) +
               ", sequence " + pos_str(m, 0));
  run(prompt, 0, "re-processed prompt");
  // a prompt that continues the state keeps it
  std::vector<int32_t> longer = prompt;
  longer.push_back(11);
  longer.push_back(12);
  const pos_t n_past = policies::prompt_cache_reuse(m, 0, prompt, longer);
  c.expect(n_past == 16 && m.seq_pos_max(0) == 15,
           "prompt_cache_reuse of a continuing prompt: n_past " + std::to_string(n_past));
  run(std::vector<int32_t>(longer.begin(), longer.begin() + 17), 16, "the continued prompt");

  policies::checkpoint_store store(4, 0);
  const bool state_io = has(t, BABE_KV_CAP_STATE_IO);
  if (state_io) {
    // the checkpoint holds the state at 16; a full hit (n_past 17) cannot
    // keep the state at 17 and restores it, truncating the attention part
    c.expect(store.maybe_checkpoint(m, 0, 16), "maybe_checkpoint refused");
  } else {
    c.note("checkpoint part not checked: no CAP_STATE_IO");
  }
  run(longer, 17, "the last prompt token");
  if (state_io) {
    rr = policies::prompt_cache_reuse(m, 0, longer, longer, &store, policies::reuse_options{});
    c.expect(rr.from_checkpoint && rr.n_past == 17 && m.seq_pos_max(0) == 16,
             "full hit with a checkpoint at 16: n_past " + std::to_string(rr.n_past) +
                 (rr.from_checkpoint ? "" : ", not from the checkpoint") + ", sequence " +
                 pos_str(m, 0));
    check_inv(c, m, "checkpoint restore");
    run(longer, 17, "after the restore");
  }

  // rollback_batch: the batch continued the state, which cannot be cut back
  {
    const std::vector<ref::toy_hybrid_token> batch{{3, 18, {0}, true}, {4, 19, {0}, true}};
    c.require(toy.decode(m, balloc, batch, opt).status == memory_status::success,
              "decode before the rollback failed");
    const std::vector<seq_id_t> refused = policies::rollback_batch(m, balloc);
    c.expect(refused == std::vector<seq_id_t>{0} && m.seq_pos_max(0) == 19,
             "rollback_batch of a continued hybrid state: sequence " + pos_str(m, 0) +
                 (refused.empty() ? ", nothing reported" : ""));
    check_inv(c, m, "refused rollback");
    if (state_io) {
      const std::optional<pos_t> back = store.restore_at_or_before(m, 0, 18);
      c.expect(back.has_value() && *back == 17 && m.seq_pos_max(0) == 16,
               "restore after the refused rollback: " + pos_str(m, 0));
    } else {
      c.require(m.seq_rm(0, -1, -1), "seq_rm(0, -1, -1) refused");
      run(longer, 0, "re-processing after the refused rollback");
    }
  }
  const std::vector<int32_t> history(longer.begin(), longer.begin() + m.seq_pos_max(0) + 1);

  // context_shift: keep 4, discard 6
  if (!has(t, BABE_KV_CAP_SEQ_ADD) || !has(t, BABE_KV_CAP_SHIFT) || !m.get_can_shift()) {
    c.note("context shift part not checked: needs CAP_SEQ_ADD, CAP_SHIFT and get_can_shift()");
    check_inv(c, m, "policies");
    return;
  }
  const pos_t before = m.seq_pos_max(0);
  c.require(policies::context_shift(m, 0, 4, 6, rope_shift_fn(cfg.spec)), "context_shift refused");
  c.expect(m.seq_pos_min(0) == before - 6 && m.seq_pos_max(0) == before - 6,
           "context_shift(4, 6) of a state at " + std::to_string(before) + ": " + pos_str(m, 0));
  check_inv(c, m, "context shift");
  const std::vector<int32_t> next{21, 22};
  const std::vector<ref::toy_hybrid_token> batch{{21, before - 5, {0}, true},
                                                 {22, before - 4, {0}, true}};
  const ref::toy_hybrid_result r = toy.decode(m, balloc, batch, opt);
  c.require(r.status == memory_status::success,
            "decode after the context shift: " + std::string(to_string(r.status)));
  const auto want = toy.forward_shifted(history, 4, 6, next);
  for (size_t i = 0; i < next.size(); ++i) {
    const float err = max_err(r.out[i], want[i]);
    c.expect(err <= tol, "decode after the context shift: token " + std::to_string(i) +
                             " differs from forward_shifted by " + std::to_string(err));
  }
  check_inv(c, m, "policies");
}

void c15(ctx& c, const target& t) {
  if (target_class(t) == memory_kind::recurrent) {
    c15_recurrent(c, t);
    return;
  }
  if (target_class(t) == memory_kind::hybrid) {
    c15_hybrid(c, t);
    return;
  }
  // one layer: K and V depend only on token and position, so the outputs
  // after a context shift have an exact oracle (forward_at)
  ref::toy_config tc;
  tc.seed = 9;
  tc.n_layer = 1;
  if (target_class(t) == memory_kind::attention_swa) {
    tc.n_layer = 2;  // iSWA needs a full and a sliding-window layer (no context shift then)
  }
  toy_for(t, tc);
  const ref::toy_transformer toy(tc);
  config cfg;
  cfg.spec = toy.spec();
  cfg.params.kv_size = 64;
  cfg.params.n_seq_max = 1;
  cfg.params.n_ubatch = 8;
  cfg.params.type_k = dtype::f32;
  cfg.params.type_v = dtype::f32;
  cfg.name = "toy transformer (1 layer)";
  std::string why;
  auto mem = create(t, cfg, &why);
  if (!mem) {
    c.skip(why);
  }
  memory_i& m = *mem;
  const float tol = 1e-5F;
  batch_allocr balloc;
  ref::toy_run_options opt;
  opt.n_ubatch = 8;
  std::vector<int32_t> cached;
  for (int i = 0; i < 20; ++i) {
    cached.push_back((i * 5 + 1) % static_cast<int32_t>(tc.n_vocab));
  }
  // decodes tokens[from, size) at positions pos[from..] and compares the
  // outputs with forward_at(tokens, pos)
  const auto run = [&](const std::vector<int32_t>& tokens, const std::vector<pos_t>& pos,
                       size_t from, const std::string& what) {
    std::vector<ref::toy_token> batch;
    for (size_t i = from; i < tokens.size(); ++i) {
      batch.push_back(ref::toy_token{tokens[i], pos[i], {0}, true});
    }
    const ref::toy_decode_result r = toy.decode(m, balloc, batch, opt);
    c.require(r.status == memory_status::success,
              what + ": decode returned " + std::string(to_string(r.status)));
    const auto want = toy.forward_at(tokens, pos);
    for (size_t i = from; i < tokens.size(); ++i) {
      const float err = max_err(r.out[i - from], want[i]);
      c.expect(err <= tol, what + ": token " + std::to_string(i) + " differs from the oracle by " +
                               std::to_string(err));
    }
  };
  const auto iota = [](size_t n) {
    std::vector<pos_t> p(n);
    for (size_t i = 0; i < n; ++i) {
      p[i] = static_cast<pos_t>(i);
    }
    return p;
  };
  run(cached, iota(cached.size()), 0, "prompt of 20 tokens");

  // prompt_cache_reuse: 12 shared tokens are kept
  std::vector<int32_t> prompt(cached.begin(), cached.begin() + 12);
  for (const int32_t x : {7, 8, 9, 10}) {
    prompt.push_back(x);
  }
  pos_t n_past = policies::prompt_cache_reuse(m, 0, cached, prompt);
  c.expect(n_past == 12 && m.seq_pos_max(0) == 11,
           "prompt_cache_reuse of 12 shared tokens: n_past " + std::to_string(n_past) +
               ", sequence " + pos_str(m, 0));
  run(prompt, iota(prompt.size()), static_cast<size_t>(n_past), "prompt after the reuse");
  // a full hit keeps one token less
  n_past = policies::prompt_cache_reuse(m, 0, prompt, prompt);
  c.expect(n_past == 15, "prompt_cache_reuse of the same prompt: n_past " + std::to_string(n_past));
  run(prompt, iota(prompt.size()), static_cast<size_t>(n_past), "full hit");

  // checkpoint_store: the live state is cut behind the engine's back, the
  // checkpoint restores it
  if (has(t, BABE_KV_CAP_STATE_IO)) {
    policies::checkpoint_store store(4, 0);
    c.expect(store.maybe_checkpoint(m, 0, 15), "maybe_checkpoint refused");
    if (m.info().swa == swa_type::none) {
      c.require(m.seq_rm(0, 3, -1), "seq_rm(0, 3, -1) refused");
    } else {
      // the window moves past the checkpoint: 24 more tokens, then the
      // sequence is cut back to 0..15, which leaves the window empty
      std::vector<int32_t> more = prompt;
      std::vector<pos_t> more_pos = iota(prompt.size());
      for (int i = 0; i < 24; ++i) {
        more.push_back((i * 3 + 2) % static_cast<int32_t>(tc.n_vocab));
        more_pos.push_back(static_cast<pos_t>(more_pos.size()));
      }
      run(more, more_pos, prompt.size(), "decode past the checkpoint");
      c.require(m.seq_rm(0, 16, -1), "seq_rm(0, 16, -1) refused");
      c.expect(!policies::can_reuse_prefix(m, 0, 15),
               "the window still holds the prompt: " + pos_str(m, 0));
    }
    const policies::reuse_result rr =
        policies::prompt_cache_reuse(m, 0, prompt, prompt, &store, policies::reuse_options{});
    c.expect(rr.from_checkpoint && rr.n_past == 15,
             "restore from the checkpoint: n_past " + std::to_string(rr.n_past) +
                 (rr.from_checkpoint ? "" : ", not from the checkpoint"));
    run(prompt, iota(prompt.size()), static_cast<size_t>(rr.n_past), "after the restore");
  } else {
    c.note("checkpoint part not checked: no CAP_STATE_IO");
  }

  // rollback_batch: the last batch is removed again
  {
    std::vector<ref::toy_token> batch{{3, 16, {0}, true}, {4, 17, {0}, true}};
    c.require(toy.decode(m, balloc, batch, opt).status == memory_status::success,
              "decode before the rollback failed");
    const std::vector<seq_id_t> refused = policies::rollback_batch(m, balloc);
    c.expect(refused.empty() && m.seq_pos_max(0) == 15,
             "rollback_batch: sequence " + pos_str(m, 0) + " (expected 0..15)");
  }

  // context_shift: keep 4, discard 6, the rest moves down by 6
  if (!has(t, BABE_KV_CAP_SEQ_ADD) || !has(t, BABE_KV_CAP_SHIFT) || !m.get_can_shift()) {
    c.note("context shift part not checked: needs CAP_SEQ_ADD, CAP_SHIFT and get_can_shift()");
    check_inv(c, m, "policies");
    return;
  }
  c.require(policies::context_shift(m, 0, 4, 6, rope_shift_fn(cfg.spec)), "context_shift refused");
  c.expect(m.seq_pos_min(0) == 0 && m.seq_pos_max(0) == 9,
           "context_shift(4, 6) of 0..15: " + pos_str(m, 0) + " (expected 0..9)");
  std::vector<int32_t> kept(prompt.begin(), prompt.begin() + 4);
  kept.insert(kept.end(), prompt.begin() + 10, prompt.end());
  kept.push_back(11);
  kept.push_back(12);
  run(kept, iota(kept.size()), 10, "decode after the context shift");
  check_inv(c, m, "policies");
}

struct entry {
  check_info info;
  void (*fn)(ctx&, const target&);
};

const std::vector<entry>& registry() {
  static const std::vector<entry> all = {
      {{"C-01", "fresh memory"}, &c01},
      {{"C-02", "positions after n tokens"}, &c02},
      {{"C-03", "full seq_rm and clear"}, &c03},
      {{"C-04", "V1: init_batch changes nothing"}, &c04},
      {{"C-05", "V2/V3: seq_rm == can_seq_rm, failures change nothing"}, &c05},
      {{"C-06", "invalid sequence ids"}, &c06},
      {{"C-07", "seq_keep (unified and stream scope)"}, &c07},
      {{"C-08", "equivalence oracle (toy model)"}, &c08},
      {{"C-09", "seq_add / K-shift capabilities"}, &c09},
      {{"C-10", "state roundtrip"}, &c10},
      {{"C-11", "breakdown == estimate_bytes"}, &c11},
      {{"C-12", "isolation of sequences"}, &c12},
      {{"C-13", "model-based operations"}, &c13},
      {{"C-14", "V5: pending shift blocks init_batch and state_write"}, &c14},
      {{"C-15", "engine policies (prompt cache, checkpoints, rollback, context shift)"}, &c15},
  };
  return all;
}

}  // namespace

const std::vector<check_info>& checks() {
  static const std::vector<check_info> infos = [] {
    std::vector<check_info> v;
    for (const entry& e : registry()) {
      v.push_back(e.info);
    }
    return v;
  }();
  return infos;
}

check_result run_check(std::string_view id, const target& t) {
  check_result r;
  r.id = std::string(id);
  const entry* found = nullptr;
  for (const entry& e : registry()) {
    if (e.info.id == id) {
      found = &e;
    }
  }
  if (found == nullptr) {
    r.result = verdict::fail;
    r.failures.push_back("unknown check id");
    return r;
  }
  r.title = found->info.title;
  if (!t.factory) {
    r.result = verdict::fail;
    r.failures.push_back("target without factory");
    return r;
  }
  ctx c;
  try {
    found->fn(c, t);
  } catch (const skip_signal& s) {
    r.skip_reason = s.why;
    if (c.failures.empty()) {
      r.result = verdict::skip;
      r.notes = std::move(c.notes);
      return r;
    }
  } catch (const abort_signal&) {  // NOLINT(bugprone-empty-catch): the failure is recorded
  } catch (const std::exception& e) {
    c.failures.push_back(c.prefix + "unexpected exception: " + e.what());
  } catch (...) {
    c.failures.push_back(c.prefix + "unexpected non-standard exception");
  }
  r.failures = std::move(c.failures);
  r.notes = std::move(c.notes);
  r.result = r.failures.empty() ? verdict::pass : verdict::fail;
  return r;
}

std::vector<check_result> run_all(const target& t, std::string_view filter) {
  std::vector<check_result> out;
  for (const entry& e : registry()) {
    if (e.info.id.starts_with(filter)) {
      out.push_back(run_check(e.info.id, t));
    }
  }
  return out;
}

}  // namespace babe::kv::conformance
