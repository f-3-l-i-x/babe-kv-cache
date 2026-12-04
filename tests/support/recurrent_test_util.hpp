// Helpers of the memory_recurrent tests: a small recurrent model, a toy
// engine that folds every ubatch into the state rows of its cells, and an
// independent model of the expected state of every sequence.
#pragma once

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {

/// Two recurrent layers (r/s widths 3/5 and 2/4) behind a layer without
/// memory, so that the model has three layers.
inline model_memory_spec recr_spec() {
  model_memory_spec s;
  s.arch = "recurrent-test";
  layer_spec none;
  none.kind = layer_kind::none;
  layer_spec a;
  a.kind = layer_kind::recurrent;
  a.n_embd_r = 3;
  a.n_embd_s = 5;
  layer_spec b = a;
  b.n_embd_r = 2;
  b.n_embd_s = 4;
  s.layers = {none, a, b};
  return s;
}

inline memory_params recr_params(uint32_t n_seq_max = 1, uint32_t rs_size = 0) {
  memory_params p;
  p.n_seq_max = n_seq_max;
  p.rs_size = rs_size;
  p.n_ubatch = 16;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

/// Contribution of a ubatch of `seq` ending at `pos` to element d.
inline float recr_val(seq_id_t seq, pos_t pos, int32_t il, uint32_t d, bool is_s) {
  return static_cast<float>((seq * 31 + pos * 7 + il * 3) % 89) * 0.125F +
         static_cast<float>(d) * (is_s ? 0.5F : 0.25F);
}

/// Toy engine: every applied ubatch folds into the rows of its cells,
/// row = row * 0.5 + recr_val(first sequence, last position). `expect` is
/// the independent model: the expected rows of every sequence (r rows then s
/// rows of every layer, concatenated), updated the same way.
class recr_engine {
 public:
  explicit recr_engine(memory_recurrent& mem) : mem_(mem) {}

  /// init_batch + apply + fold of every ubatch. Returns the status of
  /// init_batch; contexts that fail are not applied.
  memory_status decode(batch_builder& b, bool embd_all = false) {
    batch_allocr balloc;
    balloc.init(b.view(), &mem_, mem_.n_seq_max(), false);
    memory_context_ptr ctx = mem_.init_batch(balloc, mem_.params().n_ubatch, embd_all);
    if (ctx->get_status() != memory_status::success) {
      return ctx->get_status();
    }
    do {
      EXPECT_TRUE(ctx->apply());
      fold(*ctx);
    } while (ctx->next());
    return memory_status::success;
  }

  /// Folds the current (applied) ubatch of ctx into the rows and the model.
  void fold(memory_context_i& ctx) {
    const ubatch& ub = ctx.get_ubatch();
    recr_context_i* r = ctx.recr();
    ASSERT_NE(r, nullptr);
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      const uint32_t i0 = s * ub.n_seq_tokens;
      const seq_id_t q = ub.seq_id[i0][0];
      const pos_t last = ub.pos[i0 + ub.n_seq_tokens - 1];
      const int32_t c = mem_.tail(q);
      ASSERT_GE(c, 0);
      // the model: a sequence without a state starts from zero
      std::vector<float> st =
          expect_.count(q) != 0 ? expect_[q] : std::vector<float>(width(), 0.0F);
      size_t off = 0;
      for (const int32_t il : mem_.layer_ids()) {
        for (const bool is_s : {false, true}) {
          const tensor_view t = is_s ? r->get_s(il) : r->get_r(il);
          ASSERT_NE(t.data, nullptr);
          auto* row = reinterpret_cast<float*>(t.row(c));
          for (uint32_t d = 0; d < static_cast<uint32_t>(t.ne[0]); ++d) {
            const float v = recr_val(q, last, il, d, is_s);
            row[d] = row[d] * 0.5F + v;
            st[off + d] = st[off + d] * 0.5F + v;
          }
          off += static_cast<size_t>(t.ne[0]);
        }
      }
      for (int32_t j = 0; j < ub.n_seq_id[i0]; ++j) {
        expect_[ub.seq_id[i0][j]] = st;
      }
    }
  }

  /// Model updates for sequence operations.
  void on_seq_cp(seq_id_t src, seq_id_t dst) {
    if (src == dst) {
      return;
    }
    if (expect_.count(src) != 0) {
      expect_[dst] = expect_[src];
    } else {
      expect_.erase(dst);
    }
  }
  void on_drop(seq_id_t seq) { expect_.erase(seq); }

  /// Every sequence of the model has its expected rows in its tail cell.
  void check() const {
    for (const auto& [q, st] : expect_) {
      const int32_t c = mem_.tail(q);
      ASSERT_GE(c, 0) << "sequence " << q;
      size_t off = 0;
      for (const int32_t il : mem_.layer_ids()) {
        for (const bool is_s : {false, true}) {
          const tensor_view t = is_s ? mem_.s_tensor(il) : mem_.r_tensor(il);
          const auto* row = reinterpret_cast<const float*>(t.row(c));
          for (int64_t d = 0; d < t.ne[0]; ++d) {
            EXPECT_EQ(row[d], st[off + static_cast<size_t>(d)])
                << "sequence " << q << " layer " << il << (is_s ? " s" : " r") << " element " << d;
          }
          off += static_cast<size_t>(t.ne[0]);
        }
      }
    }
  }

  [[nodiscard]] const std::map<seq_id_t, std::vector<float>>& expect() const { return expect_; }

 private:
  [[nodiscard]] size_t width() const {
    size_t w = 0;
    for (const int32_t il : mem_.layer_ids()) {
      w += static_cast<size_t>(mem_.r_tensor(il).ne[0] + mem_.s_tensor(il).ne[0]);
    }
    return w;
  }

  memory_recurrent& mem_;
  std::map<seq_id_t, std::vector<float>> expect_;
};

/// The state_write payload of the whole memory.
inline std::vector<std::byte> recr_bytes(const memory_i& mem, seq_id_t seq = -1,
                                         uint32_t flags = state_all) {
  buffer_writer w;
  mem.state_write(w, seq, flags);
  return w.data();
}

}  // namespace babe::kv::test
