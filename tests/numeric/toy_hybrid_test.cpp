// toy_hybrid (babe_kv_ref, docs/plan.md 13.1): determinism and causality of
// forward_full, the spec it describes, its context-shift reference, and the
// engine-like decode path on a memory_hybrid: one sequence in several ubatch
// sizes, several sequences (unified and one stream per sequence) with
// seq_cp branching and seq_rm of whole sequences, the partial restore of a
// checkpoint (state_partial_only, also with a windowed attention part) and
// the context shift. The randomised equivalence property is P-HYB
// (tests/property/prop_hyb_test.cpp).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv_ref/toy_hybrid.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace babe::kv::test {
namespace {

std::vector<int32_t> ids(uint32_t n, int32_t salt = 0) {
  std::vector<int32_t> t(n);
  for (uint32_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>((i * 13 + static_cast<uint32_t>(salt) * 5 + 1) % 64);
  }
  return t;
}

memory_params hyb_params(uint32_t n_seq_max, bool unified = false, uint32_t n_ubatch = 512) {
  memory_params p;
  p.kv_size = 64;
  p.n_seq_max = n_seq_max;
  p.unified = unified;
  p.n_ubatch = n_ubatch;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

std::vector<ref::toy_hybrid_token> run(const std::vector<int32_t>& t, size_t from, size_t to,
                                       seq_id_t seq) {
  std::vector<ref::toy_hybrid_token> b;
  for (size_t i = from; i < to; ++i) {
    b.push_back({t[i], static_cast<pos_t>(i), {seq}, true});
  }
  return b;
}

float max_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }
  float m = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::fmax(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

constexpr float tol = 1e-5F;  // S-32, f32

// The outputs of a decoded run [from, to) of `hist` against forward_full(hist).
void expect_oracle(const ref::toy_hybrid& m, const ref::toy_hybrid_result& r,
                   const std::vector<int32_t>& hist, size_t from, size_t to, const char* what) {
  ASSERT_EQ(r.status, memory_status::success) << what;
  const auto full =
      m.forward_full(std::vector<int32_t>(hist.begin(), hist.begin() + static_cast<ptrdiff_t>(to)));
  for (size_t i = from; i < to; ++i) {
    EXPECT_LE(max_err(r.out[i - from], full[i]), tol) << what << " token " << i;
  }
}

TEST(ToyHybrid, DeterministicCausalAndBothLayerKindsMatter) {
  const ref::toy_hybrid_config c;
  const ref::toy_hybrid a(c);
  const ref::toy_hybrid b(c);
  ref::toy_hybrid_config c2 = c;
  c2.seed = 2;
  const ref::toy_hybrid other(c2);
  const auto x = ids(20);
  const auto out = a.forward_full(x);
  ASSERT_EQ(out.size(), 20U);
  ASSERT_EQ(out[0].size(), 64U);
  EXPECT_EQ(b.forward_full(x), out);
  EXPECT_NE(other.forward_full(x), out);
  const auto prefix = a.forward_full(std::vector<int32_t>(x.begin(), x.begin() + 7));
  for (size_t i = 0; i < prefix.size(); ++i) {
    EXPECT_EQ(prefix[i], out[i]) << i;
  }
  // an earlier token changes the later outputs (attention and states)
  std::vector<int32_t> y = x;
  y[2] = (y[2] + 1) % 64;
  EXPECT_NE(a.forward_full(y)[10], out[10]);
  // positions enter through the attention layers only
  std::vector<pos_t> shifted(20);
  for (size_t i = 0; i < shifted.size(); ++i) {
    shifted[i] = static_cast<pos_t>(i) + 3;
  }
  EXPECT_NE(a.forward_full(x, shifted)[10], out[10]);
  for (const auto& o : out) {
    for (const float v : o) {
      ASSERT_TRUE(std::isfinite(v));
    }
  }
}

TEST(ToyHybrid, SpecAndInvalidConfig) {
  ref::toy_hybrid_config c;
  c.recurrent = {true, false, false, true, false};
  c.swa = swa_type::standard;
  c.n_swa = 5;
  const ref::toy_hybrid m(c);
  const model_memory_spec s = m.spec();
  ASSERT_EQ(s.layers.size(), 5U);
  EXPECT_EQ(s.classify(), memory_kind::hybrid);
  EXPECT_EQ(s.swa, swa_type::standard);
  EXPECT_EQ(s.n_swa, 5U);
  for (size_t il = 0; il < s.layers.size(); ++il) {
    const layer_spec& l = s.layers[il];
    if (c.recurrent[il]) {
      EXPECT_EQ(l.kind, layer_kind::recurrent);
      EXPECT_EQ(l.n_embd_r, 24U);  // (d_conv - 1) * d_inner
      EXPECT_EQ(l.n_embd_s, 32U);  // d_inner * d_state
    } else {
      EXPECT_EQ(l.kind, layer_kind::attn_swa);
      EXPECT_EQ(s.n_embd_k_gqa(static_cast<int32_t>(il)), 64U);
    }
  }
  ASSERT_TRUE(s.rope.has_value());
  c.recurrent = {false, false};
  EXPECT_THROW(ref::toy_hybrid{c}, error);
  c.recurrent = {true};
  EXPECT_THROW(ref::toy_hybrid{c}, error);
  const ref::toy_hybrid ok{ref::toy_hybrid_config{}};
  EXPECT_THROW(static_cast<void>(ok.forward_full(std::vector<int32_t>{64})), error);
  const std::vector<int32_t> two{1, 2};
  const std::vector<pos_t> same{3, 3};
  EXPECT_THROW(static_cast<void>(ok.forward_full(two, same)), error);
  EXPECT_THROW(static_cast<void>(ok.forward_shifted(two, 1, 2, two)), error);
}

TEST(ToyHybrid, ShiftedReferenceWithoutAShiftIsForwardFull) {
  for (const uint32_t window : {0U, 4U}) {
    ref::toy_hybrid_config c;
    if (window != 0) {
      c.swa = swa_type::standard;
      c.n_swa = window;
    }
    const ref::toy_hybrid m(c);
    const auto x = ids(18);
    const std::vector<int32_t> hist(x.begin(), x.begin() + 12);
    const std::vector<int32_t> after(x.begin() + 12, x.end());
    const auto full = m.forward_full(x);
    const auto got = m.forward_shifted(hist, 5, 0, after);
    ASSERT_EQ(got.size(), after.size());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_LE(max_err(got[i], full[12 + i]), tol) << "window " << window << " token " << i;
    }
    if (window == 0) {
      // a real shift changes the outputs (a window of 4 sees the same
      // tokens at the same distances either way)
      EXPECT_GT(max_err(m.forward_shifted(hist, 4, 3, after)[0], full[12]), tol);
    }
  }
}

TEST(ToyHybrid, DecodeEqualsForwardFullForEveryUbatchSize) {
  const ref::toy_hybrid m{ref::toy_hybrid_config{}};
  const auto x = ids(23);
  for (const uint32_t n_ub : {1U, 3U, 16U}) {
    memory_hybrid mem(m.spec(), hyb_params(1));
    batch_allocr balloc;
    ref::toy_hybrid_options opt;
    opt.n_ubatch = n_ub;
    // a prompt of 15, then single tokens
    const auto r = m.decode(mem, balloc, run(x, 0, 15, 0), opt);
    EXPECT_EQ(r.n_ubatches, (15 + n_ub - 1) / n_ub);
    expect_oracle(m, r, x, 0, 15, "prompt");
    for (size_t i = 15; i < x.size(); ++i) {
      expect_oracle(m, m.decode(mem, balloc, run(x, i, i + 1, 0), opt), x, i, i + 1, "decode");
    }
    mem.check_invariants();
    EXPECT_EQ(mem.seq_pos_max(0), 22);
  }
}

TEST(ToyHybrid, SeveralSequencesBranchingAndRemoval) {
  const ref::toy_hybrid m{ref::toy_hybrid_config{}};
  const auto a = ids(30, 1);
  const auto b = ids(30, 2);
  for (const bool unified : {true, false}) {
    SCOPED_TRACE(unified ? "unified" : "one stream per sequence");
    memory_hybrid mem(m.spec(), hyb_params(3, unified, 8));
    batch_allocr balloc;
    ref::toy_hybrid_options opt;
    opt.n_seq_max = 3;
    opt.n_ubatch = 8;
    // both sequences interleaved: equal splits of two sequence sets
    std::vector<ref::toy_hybrid_token> batch;
    for (int i = 0; i < 10; ++i) {
      batch.push_back({a[static_cast<size_t>(i)], i, {0}, true});
      batch.push_back({b[static_cast<size_t>(i)], i, {1}, true});
    }
    const auto r = m.decode(mem, balloc, batch, opt);
    ASSERT_EQ(r.status, memory_status::success);
    const auto fa = m.forward_full(std::vector<int32_t>(a.begin(), a.begin() + 10));
    const auto fb = m.forward_full(std::vector<int32_t>(b.begin(), b.begin() + 10));
    for (size_t i = 0; i < 10; ++i) {
      EXPECT_LE(max_err(r.out[2 * i], fa[i]), tol) << i;
      EXPECT_LE(max_err(r.out[2 * i + 1], fb[i]), tol) << i;
    }
    // a branch of sequence 0 (whole copy; the state is copied on write)
    mem.seq_cp(0, 2, -1, -1);
    std::vector<int32_t> br(a.begin(), a.begin() + 10);
    for (int i = 0; i < 6; ++i) {
      br.push_back((i * 11 + 4) % 64);
    }
    expect_oracle(m, m.decode(mem, balloc, run(br, 10, 15, 2), opt), br, 10, 15, "branch");
    expect_oracle(m, m.decode(mem, balloc, run(a, 10, 14, 0), opt), a, 10, 14, "original");
    // sequence 1 removed entirely and processed again with other tokens
    ASSERT_TRUE(mem.seq_rm(1, -1, -1));
    EXPECT_EQ(mem.seq_pos_max(1), -1);
    const auto c = ids(12, 3);
    expect_oracle(m, m.decode(mem, balloc, run(c, 0, 12, 1), opt), c, 0, 12, "re-processed");
    expect_oracle(m, m.decode(mem, balloc, run(br, 15, 16, 2), opt), br, 15, 16, "branch again");
    mem.check_invariants();
  }
}

TEST(ToyHybrid, PartialRestoreFromACheckpoint) {
  for (const uint32_t window : {0U, 6U}) {
    SCOPED_TRACE(window == 0 ? "full attention" : "windowed attention");
    ref::toy_hybrid_config c;
    if (window != 0) {
      c.swa = swa_type::standard;
      c.n_swa = window;
    }
    const ref::toy_hybrid m(c);
    memory_hybrid mem(m.spec(), hyb_params(2, false, 8));
    batch_allocr balloc;
    ref::toy_hybrid_options opt;
    opt.n_seq_max = 2;
    opt.n_ubatch = 8;
    const auto x = ids(30, 4);
    expect_oracle(m, m.decode(mem, balloc, run(x, 0, 12, 0), opt), x, 0, 12, "prompt");
    buffer_writer w;
    mem.state_write(w, 0, state_partial_only);  // the checkpoint at 11
    const std::vector<std::byte> ckpt = w.take();
    expect_oracle(m, m.decode(mem, balloc, run(x, 12, 25, 0), opt), x, 12, 25,
                  "past the checkpoint");
    // the plan's example: the recurrent part refuses to cut the state back
    EXPECT_FALSE(mem.seq_rm(0, 12, -1));
    buffer_reader rd(ckpt);
    mem.state_read(rd, 0, state_partial_only);
    mem.check_invariants();  // H1 right after the partial restore
    EXPECT_EQ(mem.seq_pos_max(0), 11);
    EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(0), 11);
    // another continuation from the checkpoint
    std::vector<int32_t> y(x.begin(), x.begin() + 12);
    for (int i = 0; i < 9; ++i) {
      y.push_back((i * 7 + 5) % 64);
    }
    expect_oracle(m, m.decode(mem, balloc, run(y, 12, 21, 0), opt), y, 12, 21, "after the restore");
    mem.check_invariants();
  }
}

TEST(ToyHybrid, ContextShiftMatchesTheShiftedReference) {
  const ref::toy_hybrid m{ref::toy_hybrid_config{}};
  memory_hybrid mem(m.spec(), hyb_params(1, false, 8));
  ASSERT_TRUE(mem.get_can_shift());
  batch_allocr balloc;
  ref::toy_hybrid_options opt;
  opt.n_ubatch = 8;
  const auto x = ids(20, 5);
  ASSERT_EQ(m.decode(mem, balloc, run(x, 0, 20, 0), opt).status, memory_status::success);
  // llama-server: keep 4, discard 6, move the rest down
  ASSERT_TRUE(mem.seq_rm(0, 4, 10));
  mem.seq_add(0, 10, -1, -6);
  mem.check_invariants();
  EXPECT_EQ(mem.seq_pos_max(0), 13);
  const shift_fn fn = rope_shift_fn(m.spec());
  const memory_context_ptr u = mem.init_update(&fn, false);
  ASSERT_EQ(u->get_status(), memory_status::success);
  ASSERT_TRUE(u->apply());
  const std::vector<int32_t> after{7, 21, 33};
  std::vector<ref::toy_hybrid_token> batch;
  for (size_t i = 0; i < after.size(); ++i) {
    batch.push_back({after[i], static_cast<pos_t>(14 + i), {0}, true});
  }
  const auto r = m.decode(mem, balloc, batch, opt);
  ASSERT_EQ(r.status, memory_status::success);
  const auto want = m.forward_shifted(x, 4, 6, after);
  for (size_t i = 0; i < after.size(); ++i) {
    EXPECT_LE(max_err(r.out[i], want[i]), tol) << i;
  }
  mem.check_invariants();
}

}  // namespace
}  // namespace babe::kv::test
