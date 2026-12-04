// Equivalence harness of P-EQ-1..5 (docs/plan.md 13.4): a toy_transformer
// session on a kv_cache whose decodes are compared with forward_full of the
// sequences' histories.
//
// Histories are kept per sequence as the token ids at positions 0, 1, 2, ...;
// the session only uses operations that keep this exact (tail removal,
// whole-sequence copies, seq_keep), so forward_full of a history is the
// result a fresh run would give.
//
// A model with mixed full and sliding-window layers runs on a kv_cache_iswa
// (P-SWA-2); forward_full then applies the window to the SWA layers. Such a
// session continues a sequence only while policies::can_reuse_prefix holds
// (otherwise the window lost what the next token needs, and the engine would
// re-process the sequence: continuable()).
#pragma once

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv_ref/toy_transformer.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::test {

/// Calibrated tolerances (max abs difference of the outputs, which are
/// RMS-normalised to 1) of incremental decoding against forward_full, per
/// cache dtype (docs/semantics.md S-32). Measured with
/// PEq1.ToleranceCalibration and BABE_KV_PEQ_CALIB_SEEDS=1000 (model seeds
/// 1..1000 with 2, 3 and 4 layers, the incremental_run protocol with two
/// token streams and a pure-SWA ring session per seed, layer count and
/// layout): f32 0 (2.8e-6 in the SWA ring, whose cells are not in position
/// order), f16 2.3e-3, q8_0 5.6e-2. The tolerances keep a margin of about
/// 1.3: f32 1e-5, f16 3e-3 (plan 2e-3), q8_0 7.5e-2 (plan 2e-2).
constexpr float tolerance(dtype t) noexcept {
  switch (t) {
    case dtype::f32:
      return 1e-5F;
    case dtype::f16:
      return 3e-3F;
    case dtype::q8_0:
      return 7.5e-2F;
  }
  return 0.0F;
}

struct eq_layout {
  dtype type_k = dtype::f32;
  dtype type_v = dtype::f32;
  bool v_trans = false;

  [[nodiscard]] float tol() const noexcept {
    return std::max(tolerance(type_k), tolerance(type_v));
  }
  [[nodiscard]] std::string name() const {
    std::string n = std::string("K_") + traits(type_k).name + "_V_" + traits(type_v).name;
    return v_trans ? n + "_trans" : n;
  }
};

struct cache_setup {
  eq_layout layout;
  bool unified = true;
  uint32_t n_seq_max = 1;
  uint32_t kv_size = 128;  // cells per stream
  uint32_t n_kv_pad = 1;
  uint32_t n_ubatch = 512;  // params.n_ubatch
  bool swa_full = false;    // kv_cache_iswa: SWA child with kv_size cells
};

using part = std::pair<seq_id_t, std::vector<int32_t>>;  // tokens appended to a sequence

/// max(acc, d) for error maxima that propagates NaN: once a NaN difference
/// was seen the result stays NaN, so EXPECT_LE(err, tol) fails
/// (std::max(0.0F, NaN) would return 0 and hide a NaN output).
inline float max_err(float acc, float d) noexcept {
  if (std::isnan(acc) || std::isnan(d)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return d > acc ? d : acc;
}

/// max |a - b| over two equally long vectors (inf if the sizes differ, NaN
/// if any difference is NaN).
inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }
  float m = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    m = max_err(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

class eq_session {
 public:
  eq_session(const ref::toy_transformer& model, const cache_setup& cs)
      : model_(&model),
        cs_(cs),
        mem_(make_memory(model, cs)),
        hist_(cs.n_seq_max),
        pending_(cs.n_seq_max) {}

  static memory_params params(const cache_setup& cs) {
    memory_params p;
    p.kv_size = cs.kv_size;
    p.n_seq_max = cs.n_seq_max;
    p.unified = cs.unified;
    p.n_ubatch = cs.n_ubatch;
    p.n_kv_pad = cs.n_kv_pad;
    p.type_k = cs.layout.type_k;
    p.type_v = cs.layout.type_v;
    p.v_trans = cs.layout.v_trans;
    p.swa_full = cs.swa_full;
    return p;
  }

  /// kv_cache_iswa for a model with mixed full and sliding-window layers,
  /// otherwise kv_cache.
  static std::unique_ptr<memory_i> make_memory(const ref::toy_transformer& model,
                                               const cache_setup& cs) {
    if (model.spec().classify() == memory_kind::attention_swa) {
      return std::make_unique<kv_cache_iswa>(model.spec(), params(cs));
    }
    return std::make_unique<kv_cache>(model.spec(), params(cs));
  }

  /// Appends the parts (tokens of different parts interleaved round-robin
  /// unless `interleave` is false) and decodes them with every token as an
  /// output. Fails the test if the decode does not succeed. The outputs are
  /// compared with forward_full by error().
  void decode(const std::vector<part>& parts, uint32_t n_ubatch = 0, bool interleave = true,
              ref::toy_run_options opt = {}) {
    std::vector<ref::toy_token> batch;
    std::vector<std::pair<seq_id_t, size_t>> where;  // per batch token: sequence, position
    std::vector<size_t> next(parts.size(), 0);
    std::vector<std::vector<int32_t>> after = hist_;
    auto push = [&](size_t p) {
      const seq_id_t s = parts[p].first;
      std::vector<int32_t>& h = after[static_cast<size_t>(s)];
      batch.push_back({parts[p].second[next[p]], static_cast<pos_t>(h.size()), {s}, true});
      where.emplace_back(s, h.size());
      h.push_back(parts[p].second[next[p]]);
      ++next[p];
    };
    if (interleave) {
      for (bool any = true; any;) {
        any = false;
        for (size_t p = 0; p < parts.size(); ++p) {
          if (next[p] < parts[p].second.size()) {
            push(p);
            any = true;
          }
        }
      }
    } else {
      for (size_t p = 0; p < parts.size(); ++p) {
        while (next[p] < parts[p].second.size()) {
          push(p);
        }
      }
    }
    run(batch, where, after, n_ubatch, opt);
  }

  /// Tokens that belong to all `seqs` at once (unified cache; the histories
  /// of the sequences must be equal).
  void decode_shared(const std::vector<seq_id_t>& seqs, const std::vector<int32_t>& ids,
                     uint32_t n_ubatch = 0) {
    std::vector<ref::toy_token> batch;
    std::vector<std::pair<seq_id_t, size_t>> where;
    std::vector<std::vector<int32_t>> after = hist_;
    for (const int32_t id : ids) {
      const auto pos = static_cast<pos_t>(after[static_cast<size_t>(seqs[0])].size());
      batch.push_back({id, pos, seqs, true});
      where.emplace_back(seqs[0], after[static_cast<size_t>(seqs[0])].size());
      for (const seq_id_t s : seqs) {
        after[static_cast<size_t>(s)].push_back(id);
      }
    }
    run(batch, where, after, n_ubatch, {});
  }

  void rm_tail(seq_id_t s, pos_t p0) {
    verify(s);
    EXPECT_TRUE(mem_->seq_rm(s, p0, -1));
    auto& h = hist_[static_cast<size_t>(s)];
    h.resize(std::min(h.size(), static_cast<size_t>(p0)));
  }
  void cp(seq_id_t src, seq_id_t dst) {
    verify(dst);
    mem_->seq_cp(src, dst, -1, -1);
    hist_[static_cast<size_t>(dst)] = hist_[static_cast<size_t>(src)];
  }
  void keep(seq_id_t s) {
    mem_->seq_keep(s);
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(hist_.size()); ++q) {
      if (q != s && (cs_.unified || cs_.n_seq_max == 1)) {
        verify(q);
        hist_[static_cast<size_t>(q)].clear();
      }
    }
  }

  /// Largest |output - forward_full| since the last call. Every output of
  /// the cache run is compared once with forward_full of its sequence's
  /// history (causality: the output at position p depends on positions <= p
  /// only, so one forward_full per sequence covers all its pending outputs).
  float error() {
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(hist_.size()); ++q) {
      verify(q);
    }
    const float e = err_;
    err_ = 0.0F;
    return e;
  }

  /// The kv_cache (throws for a kv_cache_iswa session).
  [[nodiscard]] kv_cache& kv() {
    auto* k = dynamic_cast<kv_cache*>(mem_.get());
    if (k == nullptr) {
      throw std::logic_error("eq_session: not a kv_cache");
    }
    return *k;
  }
  [[nodiscard]] memory_i& mem() noexcept { return *mem_; }
  /// policies::can_reuse_prefix for the next token of s: false if the window
  /// lost what that token needs (only possible with a sliding window).
  [[nodiscard]] bool continuable(seq_id_t s) const {
    return policies::can_reuse_prefix(*mem_, s, static_cast<pos_t>(history(s).size()));
  }
  [[nodiscard]] const std::vector<int32_t>& history(seq_id_t s) const {
    return hist_[static_cast<size_t>(s)];
  }
  /// Harness self-test hook: overwrites element 0 of the first output of s
  /// that has not been compared yet (false if there is none).
  bool corrupt_pending_output(seq_id_t s, float v) {
    auto& pend = pending_[static_cast<size_t>(s)];
    if (pend.empty() || pend.front().second.empty()) {
      return false;
    }
    pend.front().second[0] = v;
    return true;
  }
  /// Outputs of the last decode, per batch token.
  [[nodiscard]] const std::vector<std::vector<float>>& outputs() const noexcept { return out_; }

 private:
  void verify(seq_id_t s) {
    auto& pend = pending_[static_cast<size_t>(s)];
    if (pend.empty()) {
      return;
    }
    const auto full = model_->forward_full(hist_[static_cast<size_t>(s)]);
    for (const auto& [pos, out] : pend) {
      err_ = max_err(err_, max_abs_diff(out, full[pos]));
    }
    pend.clear();
  }

  void run(const std::vector<ref::toy_token>& batch,
           const std::vector<std::pair<seq_id_t, size_t>>& where,
           const std::vector<std::vector<int32_t>>& after, uint32_t n_ubatch,
           ref::toy_run_options opt) {
    opt.n_seq_max = cs_.n_seq_max;
    opt.n_ubatch = n_ubatch != 0 ? n_ubatch : cs_.n_ubatch;
    const ref::toy_decode_result r = model_->decode(*mem_, balloc_, batch, opt);
    EXPECT_EQ(r.status, memory_status::success);
    mem_->check_invariants();
    out_ = r.out;
    if (r.status != memory_status::success) {
      err_ = INFINITY;
      return;
    }
    hist_ = after;
    for (size_t i = 0; i < batch.size(); ++i) {
      pending_[static_cast<size_t>(where[i].first)].emplace_back(where[i].second, r.out[i]);
    }
  }

  const ref::toy_transformer* model_;
  cache_setup cs_;
  std::unique_ptr<memory_i> mem_;
  batch_allocr balloc_;
  std::vector<std::vector<int32_t>> hist_;
  std::vector<std::vector<std::pair<size_t, std::vector<float>>>> pending_;
  std::vector<std::vector<float>> out_;
  float err_ = 0.0F;
};

/// Deterministic token ids.
inline std::vector<int32_t> tokens(uint32_t n, uint32_t salt, uint32_t n_vocab = 64) {
  std::vector<int32_t> t(n);
  uint32_t x = salt * 2654435761U + 12345U;
  for (uint32_t i = 0; i < n; ++i) {
    x = x * 1664525U + 1013904223U;
    t[i] = static_cast<int32_t>((x >> 8U) % n_vocab);
  }
  return t;
}

}  // namespace babe::kv::test
