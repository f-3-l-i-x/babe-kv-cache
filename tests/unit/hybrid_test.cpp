// memory_hybrid (docs/plan.md section 9, M10): construction and sizes, the
// split of C2, the forwarding of the context by layer, the seq_rm rule of C3
// through the composite for every id class, the hybrid rules of the other
// sequence operations (H1), positions and shift (C4), L1 / L2 and the
// invariant H1. Deviations: docs/semantics.md S-75 ff.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "batch_builder.hpp"
#include "hybrid_test_util.hpp"

namespace babe::kv::test {
namespace {

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

std::string what_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.what();
  }
  return {};
}

/// Positions of seq in the attention child, ascending.
std::vector<pos_t> attn_positions(const memory_hybrid& m, seq_id_t seq) {
  const kv_cache& a = *m.get_mem_attn();
  const kv_cells& c = a.cells(a.seq_to_stream(seq));
  std::vector<pos_t> out;
  for (const uint32_t i : c.seq_cells(seq, 0, max_pos + 1)) {
    out.push_back(c.pos_get(i));
  }
  return out;
}

std::vector<pos_t> range(pos_t from, pos_t to) {
  std::vector<pos_t> v;
  for (pos_t p = from; p < to; ++p) {
    v.push_back(p);
  }
  return v;
}

/// Both children end every sequence at the same position (H1), checked
/// through check_invariants and directly.
void expect_h1(const memory_hybrid& m) {
  EXPECT_NO_THROW(m.check_invariants());
  for (uint32_t s = 0; s < m.params().n_seq_max; ++s) {
    const auto q = static_cast<seq_id_t>(s);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(q), m.get_mem_recr()->seq_pos_max(q)) << "seq " << s;
  }
}

// ---------------------------------------------------------------------------
// construction

TEST(Hybrid, BuildsAnAttentionAndARecurrentChild) {  // C1
  const model_memory_spec spec = hyb_spec();
  const memory_params p = hyb_params(32, 2, false);
  memory_hybrid m(spec, p);
  const memory_info& info = m.info();
  EXPECT_EQ(info.name, "hybrid");
  EXPECT_EQ(info.origin, "builtin");
  EXPECT_EQ(info.kind, memory_kind::hybrid);
  EXPECT_EQ(info.state_format_id, "babe.hybrid.1");
  EXPECT_EQ(info.n_stream, 2u);
  EXPECT_FALSE(info.unified);
  EXPECT_EQ(info.swa, swa_type::none);
  EXPECT_EQ(info.n_swa, 0u);
  EXPECT_NE(info.caps & cap_attn_full, 0u);
  EXPECT_NE(info.caps & cap_recurrent, 0u);
  EXPECT_NE(info.caps & cap_composable, 0u);
  EXPECT_EQ(info.caps & cap_partial_seq_rm, 0u);  // a suffix cut is refused (C3)

  ASSERT_EQ(m.n_children(), 2u);
  EXPECT_EQ(m.child_name(0), "attn");
  EXPECT_EQ(m.child_name(1), "recr");
  EXPECT_EQ(&m.child_memory(0), m.get_mem_attn());
  EXPECT_EQ(&m.child_memory(1), m.get_mem_recr());
  EXPECT_EQ(m.get_mem_attn()->layer_ids(), (std::vector<int32_t>{0, 3}));
  EXPECT_EQ(m.get_mem_recr()->layer_ids(), (std::vector<int32_t>{1, 4}));
  EXPECT_EQ(m.get_mem_attn()->get_size(), 32u);
  EXPECT_EQ(m.get_mem_attn()->n_stream(), 2u);
  EXPECT_EQ(m.get_mem_attn()->swa(), swa_type::none);
  EXPECT_EQ(m.get_mem_recr()->get_size(), 2u);  // max(1, n_seq_max) (C1)
  EXPECT_EQ(m.layer_child(0), 0);
  EXPECT_EQ(m.layer_child(1), 1);
  EXPECT_EQ(m.layer_child(2), -1);  // a layer without memory
  EXPECT_EQ(m.layer_child(3), 0);
  EXPECT_EQ(m.layer_child(4), 1);
  // C2: the recurrent child prepares and applies first
  EXPECT_EQ(m.batch_order(), (std::vector<size_t>{1, 0}));

  // the sizes: breakdown == estimate_bytes, per layer in global order
  const memory_breakdown b = m.get_breakdown();
  EXPECT_EQ(b.k_bytes + b.v_bytes + b.r_bytes + b.s_bytes, spec.estimate_bytes(p));
  EXPECT_EQ(b.k_bytes, size_t{2} * 2 * 8 * 32 * sizeof(float));  // 2 layers x 2 streams
  EXPECT_EQ(b.r_bytes, size_t{3 + 2} * 2 * sizeof(float));
  EXPECT_EQ(b.s_bytes, size_t{5 + 4} * 2 * sizeof(float));
  const memory_breakdown ba = m.get_mem_attn()->get_breakdown();
  const memory_breakdown br = m.get_mem_recr()->get_breakdown();
  ASSERT_EQ(b.per_layer.size(), 4u);
  EXPECT_EQ(b.per_layer[0], ba.per_layer[0]);
  EXPECT_EQ(b.per_layer[1], br.per_layer[0]);
  EXPECT_EQ(b.per_layer[2], ba.per_layer[1]);
  EXPECT_EQ(b.per_layer[3], br.per_layer[1]);
  EXPECT_EQ(b.cells_total, ba.cells_total + br.cells_total);
  EXPECT_EQ(b.cells_used, 0u);
  expect_h1(m);
  std::ostringstream os;
  m.dump(os);
  EXPECT_NE(os.str().find("child 'attn'"), std::string::npos) << os.str();
  EXPECT_NE(os.str().find("child 'recr'"), std::string::npos) << os.str();
  EXPECT_NE(os.str().find("H1"), std::string::npos) << os.str();
}

TEST(Hybrid, OnlyForHybridModels) {
  const memory_params p = hyb_params();
  EXPECT_EQ(code_of([&] { memory_hybrid m(model_memory_spec::transformer(2, 2, 4), p); }),
            errc::invalid_arg);
  model_memory_spec recr = hyb_spec();
  recr.layers = {recr.layers[1], recr.layers[4]};
  EXPECT_EQ(code_of([&] { memory_hybrid m(recr, p); }), errc::invalid_arg);
  // attn_full and attn_swa next to recurrent layers: llama_memory_hybrid_iswa (v0.2)
  model_memory_spec mixed = hyb_spec(4);
  mixed.layers[0].kind = layer_kind::attn_full;
  EXPECT_EQ(code_of([&] { memory_hybrid m(mixed, p); }), errc::unsupported);
  // params are validated first
  memory_params bad = p;
  bad.n_seq_max = 0;
  EXPECT_EQ(code_of([&] { memory_hybrid m(hyb_spec(), bad); }), errc::invalid_arg);
}

TEST(Hybrid, PureSwaAttentionGetsTheWindow) {  // C1 / A7, S-13
  memory_params p = hyb_params(8);
  p.n_ubatch = 4;
  memory_hybrid m(hyb_spec(4), p);
  EXPECT_EQ(m.get_mem_attn()->swa(), swa_type::standard);
  EXPECT_EQ(m.get_mem_attn()->n_swa(), 4u);
  EXPECT_EQ(m.get_mem_attn()->get_size(), 8u);
  EXPECT_EQ(m.info().swa, swa_type::standard);
  EXPECT_EQ(m.info().n_swa, 4u);
  EXPECT_NE(m.info().caps & cap_attn_swa, 0u);
  // the window moves on: the attention child drops old positions, the
  // positions of the hybrid are those of C4
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 20), memory_status::success);
  EXPECT_GT(m.get_mem_attn()->seq_pos_min(0), 0);
  EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), 19);
  EXPECT_EQ(m.seq_pos_min(0), 19);  // max(attn, recr)
  EXPECT_EQ(m.seq_pos_max(0), 19);
  expect_h1(m);
}

TEST(Hybrid, TheWindowNeverTakesASequencesLastPosition) {  // H1, S-82
  // a chunked window masks every cell of a sequence for its next token at a
  // chunk boundary; a window of 1 masks the last cell itself. The SWA reuse
  // of the attention child keeps the last position, so the sequence keeps
  // the position its recurrent state is at (H1); a kv_cache alone reuses it
  // (llama.cpp)
  for (const swa_type type : {swa_type::chunked, swa_type::standard}) {
    SCOPED_TRACE(type == swa_type::chunked ? "chunked 4" : "standard 1");
    model_memory_spec spec = hyb_spec(type == swa_type::chunked ? 4 : 1);
    spec.swa = type;
    memory_params p = hyb_params(8, 2, true);
    p.n_ubatch = 8;
    memory_hybrid m(spec, p);
    EXPECT_TRUE(m.get_mem_attn()->keeps_last_position());
    hyb_engine e(m);
    ASSERT_EQ(e.run(0, 0, 4), memory_status::success);  // 0..3: masked for 4
    // seq 1 needs 7 cells: the 4 empty ones and 3 reused cells of seq 0
    ASSERT_EQ(e.run(1, 0, 7), memory_status::success);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), 3);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_min(0), 3);
    expect_h1(m);
    // seq 1 goes on in the cells it no longer needs; the last cell of seq 0
    // is never reused
    for (pos_t q = 7; q < 16; ++q) {
      ASSERT_EQ(e.run(1, q, 1), memory_status::success) << q;
    }
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), 3);
    expect_h1(m);
    // seq 0 continues behind its state
    ASSERT_TRUE(m.seq_rm(1, -1, -1));
    ASSERT_EQ(e.run(0, 4, 2), memory_status::success);
    expect_h1(m);
    // the same cache alone (llama.cpp): the last cell is reused too
    kv_cache alone(spec, p, [](int32_t il) { return il == 0 || il == 3; });
    EXPECT_FALSE(alone.keeps_last_position());
    hyb_engine ea(alone, spec, p);
    batch_builder b0;
    b0.add_run(0, 0, 4, true);
    batch_allocr balloc;
    balloc.init(b0.view(), &alone, 2, false);
    memory_context_ptr c0 = alone.init_batch(balloc, 8, false);
    ASSERT_EQ(c0->get_status(), memory_status::success);
    ASSERT_TRUE(c0->apply());
    batch_builder b1;
    b1.add_run(1, 0, 8, true);
    balloc.init(b1.view(), &alone, 2, false);
    memory_context_ptr c1 = alone.init_batch(balloc, 8, false);
    ASSERT_EQ(c1->get_status(), memory_status::success);
    ASSERT_TRUE(c1->apply());
    EXPECT_EQ(alone.seq_pos_max(0), -1);
  }
}

// ---------------------------------------------------------------------------
// split (C2) and context

/// "n_tokens/n_seqs:ids" of every ubatch.
std::vector<std::string> shapes_of(const std::vector<ubatch>& ubs) {
  std::vector<std::string> out;
  for (const ubatch& ub : ubs) {
    std::string s = std::to_string(ub.n_tokens) + "/" + std::to_string(ub.n_seqs) + ":";
    for (uint32_t k = 0; k < ub.n_seqs_unq; ++k) {
      s += std::to_string(ub.seq_id_unq[k]) + ",";
    }
    out.push_back(s);
  }
  return out;
}

std::vector<std::string> hybrid_split(memory_hybrid& m, batch_builder& b, bool embd_all) {
  batch_allocr balloc;
  balloc.init(b.view(), &m, m.params().n_seq_max, false);
  memory_context_ptr ctx = m.init_batch(balloc, 4, embd_all);
  EXPECT_EQ(ctx->get_status(), memory_status::success);
  std::vector<ubatch> ubs;
  do {
    ubs.push_back(ctx->get_ubatch());
    // both children got the same ubatch
    const auto* cc = dynamic_cast<const composite_context*>(ctx.get());
    EXPECT_NE(cc, nullptr);
    if (cc != nullptr) {
      EXPECT_EQ(shapes_of({cc->child_context(0)->get_ubatch()}), shapes_of({ctx->get_ubatch()}));
      EXPECT_EQ(shapes_of({cc->child_context(1)->get_ubatch()}), shapes_of({ctx->get_ubatch()}));
    }
  } while (ctx->next());
  return shapes_of(ubs);
}

std::vector<std::string> reference_split(memory_hybrid& m, batch_builder& b, bool embd_all,
                                         bool sequential) {
  batch_allocr balloc;
  balloc.init(b.view(), &m, m.params().n_seq_max, false);
  std::vector<ubatch> ubs;
  while (true) {
    const ubatch ub = embd_all ? balloc.split_seq(4) : balloc.split_equal(4, sequential);
    if (ub.n_tokens == 0) {
      break;
    }
    ubs.push_back(ub);
  }
  return shapes_of(ubs);
}

TEST(Hybrid, SplitFollowsLlamaCpp) {  // C2
  for (const bool unified : {false, true}) {
    memory_hybrid m(hyb_spec(), hyb_params(32, 3, unified));
    batch_builder b;
    b.add_run(0, 0, 3).add_run(2, 0, 3, true);
    // sequential = !unified: sequences 0 and 2 are not consecutive, so the
    // sequential split needs two ubatches (B10)
    const std::vector<std::string> got = hybrid_split(m, b, false);
    EXPECT_EQ(got, reference_split(m, b, false, !unified)) << "unified " << unified;
    ASSERT_EQ(got.size(), 2u);
    if (unified) {
      EXPECT_EQ(got[0], "4/2:0,2,");  // both sequences in one equal split
    } else {
      EXPECT_EQ(got[0], "3/1:0,");
    }
    // embd_all: split_seq, one sequence per ubatch
    memory_hybrid m2(hyb_spec(), hyb_params(32, 3, unified));
    EXPECT_EQ(hybrid_split(m2, b, true), reference_split(m2, b, true, false));
  }
}

TEST(Hybrid, ContextForwardsByLayer) {
  memory_hybrid m(hyb_spec(), hyb_params(32));
  batch_builder b;
  b.add_run(0, 0, 3, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  recr_context_i* r = ctx->recr();
  ASSERT_NE(a, nullptr);
  ASSERT_NE(r, nullptr);
  for (const int32_t il : {0, 3}) {
    EXPECT_TRUE(a->has_layer(il));
    EXPECT_FALSE(r->has_layer(il));
    EXPECT_EQ(a->get_n_kv(il), 3u);
    EXPECT_NE(a->get_k(il, 0).data, nullptr);
    EXPECT_NE(a->get_v(il, 0).data, nullptr);
    EXPECT_EQ(r->get_r(il).data, nullptr);
  }
  for (const int32_t il : {1, 4}) {
    EXPECT_FALSE(a->has_layer(il));
    EXPECT_TRUE(r->has_layer(il));
    EXPECT_EQ(a->get_n_kv(il), 0u);
    EXPECT_EQ(a->get_k(il, 0).data, nullptr);
    EXPECT_NE(r->get_r(il).data, nullptr);
    EXPECT_NE(r->get_s(il).data, nullptr);
  }
  EXPECT_FALSE(a->has_layer(2));
  EXPECT_FALSE(r->has_layer(2));
  EXPECT_EQ(r->get_r(1).ne[1], 1);  // [n_embd_r, size]
  EXPECT_EQ(r->get_r(1).ne[0], 3);
  EXPECT_EQ(r->get_s(4).ne[0], 4);
  // a K row for a recurrent layer is refused
  std::vector<float> rows(size_t{8} * 3, 1.0F);
  const tensor_view cur = tensor_view::contiguous(rows.data(), dtype::f32, {8, 3, 1, 1});
  EXPECT_FALSE(a->cpy_k(1, cur));
  EXPECT_TRUE(a->cpy_k(0, cur));
  EXPECT_EQ(a->n_stream(), 1u);
  EXPECT_EQ(a->stream_tokens(0).size(), 3u);
  EXPECT_EQ(r->n_seqs(), 1u);
  EXPECT_EQ(r->cell(0), 0);
  EXPECT_EQ(r->s_copy(0), -1);  // a new state, zeroed in apply
  std::vector<float> mask(size_t{3} * 3, 1.0F);
  EXPECT_TRUE(a->set_input_kq_mask(3, 0, mask.data(), 3, mask_flags{}));
  EXPECT_FALSE(a->set_input_kq_mask(1, 0, mask.data(), 3, mask_flags{}));
  EXPECT_FALSE(ctx->next());
  expect_h1(m);
}

TEST(Hybrid, BothChildrenGetTheSameUbatches) {
  for (const bool unified : {false, true}) {
    memory_hybrid m(hyb_spec(), hyb_params(64, 3, unified));
    hyb_engine e(m);
    batch_builder b;
    b.add_run(0, 0, 21).add_run(1, 0, 5).add_run(2, 0, 9, true);
    ASSERT_EQ(e.decode(b), memory_status::success);
    for (const seq_id_t s : {0, 1, 2}) {
      EXPECT_EQ(m.get_mem_recr()->seq_pos_max(s), m.get_mem_attn()->seq_pos_max(s));
    }
    EXPECT_EQ(m.seq_pos_max(0), 20);
    EXPECT_EQ(m.seq_pos_max(1), 4);
    EXPECT_EQ(m.seq_pos_max(2), 8);
    EXPECT_EQ(attn_positions(m, 0), range(0, 21));
    EXPECT_EQ(m.get_breakdown().cells_used, 21u + 5 + 9 + 3);
    expect_h1(m);
  }
}

TEST(Hybrid, FailedPrepareChangesNeitherChild) {  // V1
  memory_hybrid m(hyb_spec(), hyb_params(8, 2, false));
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 6), memory_status::success);
  const hyb_snapshot before(m);
  // the recurrent child can place the batch, the attention child cannot
  batch_builder b;
  b.add_run(0, 6, 4, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  EXPECT_EQ(m.init_batch(balloc, 16, false)->get_status(), memory_status::failed_prepare);
  EXPECT_EQ(hyb_snapshot(m), before);
  // n_ubatch is checked
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, 17, false)); }),
            errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, 0, false)); }), errc::invalid_arg);
  // positions must follow the stored state in both children (S-29, S-65)
  batch_builder gap;
  gap.add(3, {0}, true);
  batch_allocr balloc2;
  EXPECT_THROW(balloc2.init(gap.view(), &m, 2, false), error);
  EXPECT_EQ(hyb_snapshot(m), before);
  expect_h1(m);
}

TEST(Hybrid, InitFullAndInitUpdate) {
  memory_hybrid m(hyb_spec(), hyb_params(32, 2, true));
  const uint64_t d0 = m.state_digest();
  memory_context_ptr full = m.init_full();
  ASSERT_EQ(full->get_status(), memory_status::success);
  ASSERT_NE(full->attn(), nullptr);
  ASSERT_NE(full->recr(), nullptr);
  EXPECT_EQ(full->attn()->get_n_kv(0), 32u);
  EXPECT_EQ(full->recr()->get_r(1).ne[1], 2);
  EXPECT_GT(full->get_ubatch().n_tokens, 0u);
  EXPECT_FALSE(full->apply());
  EXPECT_EQ(m.state_digest(), d0);
  EXPECT_EQ(m.init_update(nullptr, false)->get_status(), memory_status::no_update);
}

// ---------------------------------------------------------------------------
// seq_rm (C3, D3 through the composite: open issues (i) and (iii))

struct rm_case {
  seq_id_t seq;
  pos_t p0;
  pos_t p1;
  bool result;
  std::vector<pos_t> attn0;  // attention positions of seq 0 after a true result
  pos_t recr0;               // recurrent position of seq 0 after a true result
};

TEST(HybridSeqRm, Matrix) {  // C3, B5, S-07, S-76
  // 60 tokens of sequence 0 (P = 59), sequence 1 empty, n_seq_max = 2
  const std::vector<pos_t> all = range(0, 60);
  std::vector<pos_t> without_10_19 = range(0, 10);
  for (pos_t p = 20; p < 60; ++p) {
    without_10_19.push_back(p);
  }
  const std::vector<rm_case> cases = {
      // a suffix cut through the recurrent state: refused, nothing changes
      {0, 9, -1, false, {}, 0},
      {0, 59, -1, false, {}, 0},
      {0, 30, 70, false, {}, 0},
      {0, 1, -1, false, {}, 0},
      // the whole sequence
      {0, 0, -1, true, {}, -1},
      {0, -1, -1, true, {}, -1},
      {0, -5, 60, true, {}, -1},
      // behind the state: no change
      {0, 60, -1, true, all, 59},
      {0, 100, 200, true, all, 59},
      // prefix and middle ranges: the recurrent state stays, the attention
      // child removes them (#17009, context shift)
      {0, 10, 20, true, without_10_19, 59},
      {0, 0, 59, true, {59}, 59},
      {0, -1, 30, true, range(30, 60), 59},
      // empty and inverted ranges
      {0, 5, 5, true, all, 59},
      {0, 20, 10, true, all, 59},
      // a sequence without a state
      {1, -1, -1, true, all, 59},
      {1, 3, -1, true, all, 59},
      // ids >= n_seq_max: the recurrent child refuses, nothing is thrown
      // (the attention child alone would throw invalid_arg)
      {2, -1, -1, false, {}, 0},
      {2, 0, 10, false, {}, 0},
      {300, -1, -1, false, {}, 0},
      // negative ids: every sequence, all or nothing (D3, S-07)
      {-1, -1, -1, true, {}, -1},
      {-1, 0, -1, true, {}, -1},
      {-2, -1, -1, true, {}, -1},
      {-1, 7, 7, true, all, 59},
      {-9, 3, 3, true, all, 59},
      {-1, 0, 10, false, {}, 0},
      {-1, 10, -1, false, {}, 0},
      {-1, 0, 100, false, {}, 0},  // a finite end beyond every position
      {-1, 60, -1, false, {}, 0},  // a range behind every state
      {-3, 1, 2, false, {}, 0},
  };
  for (const rm_case& c : cases) {
    const std::string at = "seq_rm(" + std::to_string(c.seq) + ", " + std::to_string(c.p0) + ", " +
                           std::to_string(c.p1) + ")";
    memory_hybrid m(hyb_spec(), hyb_params(64, 2, false));
    hyb_engine e(m);
    ASSERT_EQ(e.run(0, 0, 60), memory_status::success);
    const hyb_snapshot before(m);
    bool can = false;
    EXPECT_EQ(code_of([&] { can = m.can_seq_rm(c.seq, c.p0, c.p1); }), errc::ok) << at;
    EXPECT_EQ(can, c.result) << at;
    EXPECT_EQ(hyb_snapshot(m), before) << at;  // the dry run changes nothing
    bool res = !c.result;
    EXPECT_EQ(code_of([&] { res = m.seq_rm(c.seq, c.p0, c.p1); }), errc::ok) << at;
    EXPECT_EQ(res, c.result) << at;  // V3
    if (!c.result) {
      // V2: both children byte-identical
      EXPECT_EQ(hyb_snapshot(m), before) << at;
    } else {
      EXPECT_EQ(attn_positions(m, 0), c.attn0) << at;
      EXPECT_EQ(m.get_mem_recr()->seq_pos_max(0), c.recr0) << at;
    }
    expect_h1(m);
  }
}

TEST(HybridSeqRm, NineAfterSixtyTokensIsRefused) {  // plan 9 example, C3
  memory_hybrid m(hyb_spec(), hyb_params(64));
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 60), memory_status::success);
  const std::vector<std::byte> attn = hyb_bytes(*m.get_mem_attn());
  const std::vector<std::byte> recr = hyb_bytes(*m.get_mem_recr());
  const std::vector<std::byte> whole = hyb_bytes(m);
  EXPECT_FALSE(m.seq_rm(0, 9, -1));
  EXPECT_EQ(hyb_bytes(*m.get_mem_attn()), attn);
  EXPECT_EQ(hyb_bytes(*m.get_mem_recr()), recr);
  EXPECT_EQ(hyb_bytes(m), whole);
  EXPECT_EQ(m.seq_pos_max(0), 59);
  // the engine re-processes instead: the whole sequence goes
  EXPECT_TRUE(m.seq_rm(0, -1, -1));
  EXPECT_EQ(m.seq_pos_max(0), -1);
  EXPECT_EQ(m.get_breakdown().cells_used, 0u);
  expect_h1(m);
}

TEST(HybridSeqRm, MinusOneIsAllOrNothingThroughTheComposite) {  // D3, S-07, issue (iii)
  for (const bool unified : {false, true}) {
    memory_hybrid m(hyb_spec(), hyb_params(64, 3, unified));
    hyb_engine e(m);
    batch_builder b;
    b.add_run(0, 0, 10).add_run(1, 0, 5).add_run(2, 0, 7, true);
    ASSERT_EQ(e.decode(b), memory_status::success);
    const hyb_snapshot before(m);
    for (const auto& [p0, p1] : std::vector<std::pair<pos_t, pos_t>>{{0, 5}, {3, -1}, {0, 10}}) {
      EXPECT_FALSE(m.can_seq_rm(-1, p0, p1));
      EXPECT_FALSE(m.seq_rm(-1, p0, p1));
      EXPECT_EQ(hyb_snapshot(m), before);
    }
    EXPECT_TRUE(m.seq_rm(-1, 4, 4));  // empty range: no change
    EXPECT_EQ(m.seq_pos_max(0), 9);
    EXPECT_TRUE(m.can_seq_rm(-1, -1, -1));
    EXPECT_TRUE(m.seq_rm(-1, -1, -1));
    for (const seq_id_t s : {0, 1, 2}) {
      EXPECT_EQ(m.get_mem_attn()->seq_pos_max(s), -1);
      EXPECT_EQ(m.get_mem_recr()->seq_pos_max(s), -1);
    }
    EXPECT_EQ(m.get_breakdown().cells_used, 0u);
    EXPECT_EQ(m.get_mem_recr()->get_head(), 0u);
    expect_h1(m);
    // the memory is usable again from position 0
    ASSERT_EQ(e.run(1, 0, 3), memory_status::success);
    EXPECT_EQ(m.seq_pos_max(1), 2);
    expect_h1(m);
  }
}

TEST(HybridSeqRm, RefusalDoesNotReachTheAttentionChild) {  // C3, issue (i)
  memory_hybrid m(hyb_spec(), hyb_params(64, 2));
  hyb_engine e(m);
  ASSERT_EQ(e.run(1, 0, 8), memory_status::success);
  // the attention child alone throws for these ids ...
  EXPECT_EQ(code_of([&] { static_cast<void>(m.get_mem_attn()->can_seq_rm(2, 0, -1)); }),
            errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.get_mem_attn()->seq_rm(-2, -1, -1)); }),
            errc::invalid_arg);
  // ... the hybrid asks the recurrent child first and never throws
  EXPECT_FALSE(m.can_seq_rm(2, 0, -1));
  EXPECT_FALSE(m.seq_rm(2, 0, -1));
  EXPECT_EQ(m.seq_pos_max(1), 7);
  EXPECT_TRUE(m.can_seq_rm(-2, -1, -1));
  EXPECT_TRUE(m.seq_rm(-2, -1, -1));
  EXPECT_EQ(m.seq_pos_max(1), -1);
  expect_h1(m);
}

// ---------------------------------------------------------------------------
// the other sequence operations (issue (ii), H1)

TEST(HybridSeqOps, SeqCpNeedsTheWholeSequence) {  // B6, S-77, issue (ii)
  for (const bool unified : {false, true}) {
    memory_hybrid m(hyb_spec(), hyb_params(64, 3, unified));
    hyb_engine e(m);
    ASSERT_EQ(e.run(0, 0, 10), memory_status::success);
    const hyb_snapshot before(m);
    // a range that does not cover src: the recurrent state would be shared
    // whole while the attention child copied a part
    for (const auto& [p0, p1] : std::vector<std::pair<pos_t, pos_t>>{{0, 5}, {3, -1}, {1, 10}}) {
      const detail::seq_op op{detail::seq_op::cp, 0, 1, p0, p1, 0};
      EXPECT_EQ(m.check_seq_op(op), errc::unsupported);
      const std::string msg = what_of([&] { m.seq_cp(0, 1, p0, p1); });
      EXPECT_EQ(code_of([&] { m.seq_cp(0, 1, p0, p1); }), errc::unsupported);
      // across streams the attention child refuses first (S-20)
      EXPECT_NE(msg.find(unified ? "copied whole" : "whole sequences only"), std::string::npos)
          << msg;
      EXPECT_EQ(hyb_snapshot(m), before);
    }
    // a range that covers it (also a finite one)
    EXPECT_EQ(m.check_seq_op({detail::seq_op::cp, 0, 1, 0, 10, 0}), errc::ok);
    m.seq_cp(0, 1, 0, 10);
    EXPECT_EQ(attn_positions(m, 1), range(0, 10));
    EXPECT_EQ(m.get_mem_recr()->tail(1), m.get_mem_recr()->tail(0));  // shared
    expect_h1(m);
    // dst with a longer history of its own: the range must cover it too
    ASSERT_EQ(e.run(1, 10, 5), memory_status::success);  // copy on write
    EXPECT_EQ(m.seq_pos_max(1), 14);
    const hyb_snapshot mid(m);
    EXPECT_EQ(code_of([&] { m.seq_cp(0, 1, 0, 10); }), errc::unsupported);
    EXPECT_EQ(hyb_snapshot(m), mid);
    m.seq_cp(0, 1, -1, -1);
    EXPECT_EQ(attn_positions(m, 1), range(0, 10));
    EXPECT_EQ(m.seq_pos_max(1), 9);
    expect_h1(m);
    // an empty source empties dst in both children
    m.seq_cp(2, 1, -1, -1);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(1), -1);
    EXPECT_EQ(m.get_mem_recr()->seq_pos_max(1), -1);
    // src == dst: no-op for any range
    m.seq_cp(0, 0, 3, 4);
    EXPECT_EQ(m.seq_pos_max(0), 9);
    expect_h1(m);
    // invalid ids name the first child that refuses
    const std::string msg = what_of([&] { m.seq_cp(0, 7, -1, -1); });
    EXPECT_NE(msg.find("child 'attn'"), std::string::npos) << msg;
  }
}

TEST(HybridSeqOps, SeqKeepDropsTheOtherSequencesInEveryStream) {  // B7, 3.11, S-77
  for (const bool unified : {false, true}) {
    memory_hybrid m(hyb_spec(), hyb_params(64, 3, unified));
    hyb_engine e(m);
    batch_builder b;
    b.add_run(0, 0, 4).add_run(1, 0, 6).add_run(2, 0, 3, true);
    ASSERT_EQ(e.decode(b), memory_status::success);
    m.seq_keep(1);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), -1) << "unified " << unified;
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(2), -1) << "unified " << unified;
    EXPECT_EQ(m.get_mem_recr()->seq_pos_max(0), -1);
    EXPECT_EQ(m.get_mem_recr()->seq_pos_max(2), -1);
    EXPECT_EQ(attn_positions(m, 1), range(0, 6));
    EXPECT_EQ(m.seq_pos_max(1), 5);
    EXPECT_EQ(m.get_breakdown().cells_used, 6u + 1);
    expect_h1(m);
    EXPECT_EQ(code_of([&] { m.seq_keep(3); }), errc::invalid_arg);
  }
}

TEST(HybridSeqOps, ShiftsKeepH1) {  // B8, S-77
  // the context shift of the server: seq_rm(n_keep, n_keep + n_discard),
  // then seq_add(n_keep + n_discard, inf, -n_discard)
  {
    memory_hybrid m(hyb_spec(), hyb_params(64));
    hyb_engine e(m);
    ASSERT_EQ(e.run(0, 0, 20), memory_status::success);
    EXPECT_TRUE(m.seq_rm(0, 4, 8));
    m.seq_add(0, 8, -1, -4);
    EXPECT_EQ(attn_positions(m, 0), range(0, 16));
    EXPECT_EQ(m.get_mem_recr()->seq_pos_max(0), 15);
    expect_h1(m);
    // V5: the K-shift of the attention child is pending
    batch_builder b;
    b.add_run(0, 16, 2, true);
    {
      batch_allocr balloc;
      balloc.init(b.view(), &m, 1, false);
      EXPECT_EQ(m.init_batch(balloc, 16, false)->get_status(), memory_status::failed_prepare);
    }
    EXPECT_TRUE(m.get_can_shift());
    const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>,
                           const rope_spec&) {};
    memory_context_ptr up = m.init_update(&fn, false);
    ASSERT_EQ(up->get_status(), memory_status::success);
    EXPECT_TRUE(up->apply());
    EXPECT_EQ(e.decode(b), memory_status::success);
    EXPECT_EQ(m.seq_pos_max(0), 17);
    expect_h1(m);
  }
  struct shift_case {
    detail::seq_op::kind_t kind;
    pos_t p0, p1;
    int32_t arg;
    bool ok;
    pos_t after;
  };
  const std::vector<shift_case> cases = {
      {detail::seq_op::add, 50, 60, -20, false, 0},   // 30..39 collide below 50
      {detail::seq_op::add, 10, 20, 100, false, 0},   // a middle range beyond the state
      {detail::seq_op::add, 10, 20, 40, true, 59},    // merged into 50..59, end unchanged
      {detail::seq_op::add, 0, -1, 5, true, 64},      // everything
      {detail::seq_op::add, -1, -1, -100, true, -1},  // everything below 0: dropped
      {detail::seq_op::add, 0, 30, -100, true, 59},   // a prefix below 0
      {detail::seq_op::add, 60, -1, 7, true, 59},     // behind the state
      {detail::seq_op::div, 0, -1, 2, true, 29},      // everything
      {detail::seq_op::div, 30, -1, 2, true, 29},     // 30..59 -> 15..29, 0..29 stay
      {detail::seq_op::div, 50, -1, 2, false, 0},     // 25..29 below 0..49
      {detail::seq_op::div, 10, 20, 3, true, 59},     // a middle range moves down
      {detail::seq_op::add, 0, -1, 0, true, 59},      // no-op
      {detail::seq_op::div, 0, -1, 1, true, 59},      // no-op
  };
  for (const shift_case& c : cases) {
    const std::string at = std::string(c.kind == detail::seq_op::add ? "seq_add(" : "seq_div(") +
                           std::to_string(c.p0) + ", " + std::to_string(c.p1) + ", " +
                           std::to_string(c.arg) + ")";
    memory_hybrid m(hyb_spec(), hyb_params(64));
    hyb_engine e(m);
    ASSERT_EQ(e.run(0, 0, 60), memory_status::success);
    const hyb_snapshot before(m);
    const detail::seq_op op{c.kind, 0, 0, c.p0, c.p1, c.arg};
    EXPECT_EQ(m.check_seq_op(op), c.ok ? errc::ok : errc::unsupported) << at;
    const auto run = [&] {
      if (c.kind == detail::seq_op::add) {
        m.seq_add(0, c.p0, c.p1, c.arg);
      } else {
        m.seq_div(0, c.p0, c.p1, c.arg);
      }
    };
    if (c.ok) {
      EXPECT_EQ(code_of(run), errc::ok) << at;
      EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), c.after) << at;
      EXPECT_EQ(m.get_mem_recr()->seq_pos_max(0), c.after) << at;
    } else {
      const std::string msg = what_of(run);
      EXPECT_NE(msg.find("(H1)"), std::string::npos) << at << ": " << msg;
      EXPECT_EQ(hyb_snapshot(m), before) << at;
    }
    expect_h1(m);
  }
}

TEST(HybridSeqOps, RefusalsChangeNeitherChild) {  // P-ATOM, S-52
  memory_hybrid m(hyb_spec(), hyb_params(64, 2, true));
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 10), memory_status::success);
  m.seq_cp(0, 1, -1, -1);
  const hyb_snapshot before(m);
  // shared cells / a shared state: the attention child refuses first
  const std::string msg = what_of([&] { m.seq_add(1, -1, -1, 2); });
  EXPECT_NE(msg.find("child 'attn'"), std::string::npos) << msg;
  EXPECT_EQ(hyb_snapshot(m), before);
  EXPECT_EQ(m.check_seq_op({detail::seq_op::add, 1, 0, -1, -1, 2}), errc::unsupported);
  // a divisor below 1
  EXPECT_EQ(code_of([&] { m.seq_div(0, -1, -1, 0); }), errc::invalid_arg);
  EXPECT_EQ(hyb_snapshot(m), before);
  expect_h1(m);
}

// ---------------------------------------------------------------------------
// positions, shift, invariants

TEST(Hybrid, PositionsAndShiftFollowC4) {
  memory_hybrid m(hyb_spec(), hyb_params(64, 2));
  hyb_engine e(m);
  EXPECT_EQ(m.seq_pos_min(0), -1);
  EXPECT_EQ(m.seq_pos_max(0), -1);
  ASSERT_EQ(e.run(0, 0, 12), memory_status::success);
  // seq_pos_min = max(attn 0, recr 11), seq_pos_max = min(11, 11)
  EXPECT_EQ(m.get_mem_attn()->seq_pos_min(0), 0);
  EXPECT_EQ(m.seq_pos_min(0), 11);
  EXPECT_EQ(m.seq_pos_max(0), 11);
  EXPECT_EQ(m.get_can_shift(), m.get_mem_attn()->get_can_shift());
  EXPECT_TRUE(m.get_can_shift());
  EXPECT_EQ(code_of([&] { static_cast<void>(m.seq_pos_max(2)); }), errc::invalid_arg);
}

TEST(Hybrid, PendingShiftIsTheAttentionChilds) {  // issue (iv), S-79
  // both children are built in: the recurrent child never has a pending
  // shift, the attention child reports its own (no C ABI default applies)
  memory_hybrid m(hyb_spec(), hyb_params(64));
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 12), memory_status::success);
  EXPECT_TRUE(m.get_mem_recr()->pending_shift_is_noop());
  EXPECT_TRUE(m.pending_shift_is_noop());
  m.seq_add(0, -1, -1, 2);
  EXPECT_FALSE(m.get_mem_attn()->pending_shift_is_noop());
  EXPECT_FALSE(m.pending_shift_is_noop());
  // V5: blocked until the update ran
  EXPECT_EQ(code_of([&] { static_cast<void>(hyb_bytes(m)); }), errc::pending_update);
  EXPECT_EQ(m.init_update(nullptr, false)->get_status(), memory_status::failed_compute);
  const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>, const rope_spec&) {
  };
  memory_context_ptr up = m.init_update(&fn, false);
  ASSERT_EQ(up->get_status(), memory_status::success);
  EXPECT_TRUE(up->apply());
  EXPECT_TRUE(m.pending_shift_is_noop());
  EXPECT_EQ(m.seq_pos_max(0), 13);
  EXPECT_EQ(m.init_update(&fn, false)->get_status(), memory_status::no_update);
  expect_h1(m);
}

TEST(Hybrid, H1IsAnInvariant) {
  memory_hybrid m(hyb_spec(), hyb_params(64));
  hyb_engine e(m);
  ASSERT_EQ(e.run(0, 0, 12), memory_status::success);
  expect_h1(m);
  // a change through a child alone breaks H1
  ASSERT_TRUE(m.get_mem_attn()->seq_rm(0, 8, -1));
  const std::string msg = what_of([&] { m.check_invariants(); });
  EXPECT_NE(msg.find("H1"), std::string::npos) << msg;
  EXPECT_EQ(code_of([&] { m.check_invariants(); }), errc::internal);
  std::ostringstream os;
  m.dump(os);
  EXPECT_NE(os.str().find("seq 0: 7 != 11"), std::string::npos) << os.str();
}

// ---------------------------------------------------------------------------
// L1 / L2

TEST(HybridContext, ContextsAreRefusedAfterAnyChildChanged) {  // L1, S-52
  for (int which = 0; which < 3; ++which) {
    memory_hybrid m(hyb_spec(), hyb_params(64, 2));
    batch_builder b;
    b.add_run(0, 0, 3, true);
    batch_allocr balloc;
    balloc.init(b.view(), &m, 2, false);
    memory_context_ptr ctx = m.init_batch(balloc, 16, false);
    ASSERT_EQ(ctx->get_status(), memory_status::success);
    if (which == 0) {
      ASSERT_TRUE(m.get_mem_attn()->seq_rm(1, -1, -1));
    } else if (which == 1) {
      ASSERT_TRUE(m.get_mem_recr()->seq_rm(1, -1, -1));
    } else {
      ASSERT_TRUE(m.seq_rm(1, -1, -1));
    }
    EXPECT_FALSE(ctx->apply()) << which;
    EXPECT_EQ(m.seq_pos_max(0), -1);
    expect_h1(m);
  }
}

TEST(HybridContext, ViewsEndWithTheAllocator) {  // L2, epochs of both child contexts
  memory_hybrid m(hyb_spec(), hyb_params(64));
  batch_builder b;
  b.add_run(0, 0, 3, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_TRUE(ctx->apply());
  attn_context_i* a = ctx->attn();
  recr_context_i* r = ctx->recr();
  ASSERT_NE(a, nullptr);
  ASSERT_NE(r, nullptr);
  EXPECT_NE(a->get_k(0, 0).data, nullptr);
  EXPECT_NE(r->get_r(1).data, nullptr);
  EXPECT_EQ(r->cell(0), 0);
  const auto* cc = dynamic_cast<const composite_context*>(ctx.get());
  ASSERT_NE(cc, nullptr);
  EXPECT_EQ(cc->child_context(1)->get_ubatch().n_tokens, 3u);
  // the allocator is re-initialised: every view of both children ends
  batch_builder c;
  c.add(3, {0}, true);
  balloc.init(c.view(), &m, 1, false);
  EXPECT_EQ(a->get_k(0, 0).data, nullptr);
  EXPECT_EQ(r->get_r(1).data, nullptr);
  EXPECT_EQ(r->get_s(4).data, nullptr);
  EXPECT_EQ(r->cell(0), -1);
  EXPECT_EQ(ctx->get_ubatch().n_tokens, 0u);
  EXPECT_EQ(cc->child_context(0)->get_ubatch().n_tokens, 0u);
  EXPECT_EQ(cc->child_context(1)->get_ubatch().n_tokens, 0u);
  EXPECT_FALSE(ctx->apply());
  expect_h1(m);
}

TEST(HybridContext, ApplyIsInLockstep) {
  memory_hybrid m(hyb_spec(), hyb_params(64));
  batch_builder b;
  b.add_run(0, 0, 20, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 1, false);
  memory_context_ptr ctx = m.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  pos_t last = -1;
  uint32_t n_ub = 0;
  do {
    ASSERT_TRUE(ctx->apply());
    EXPECT_FALSE(ctx->apply());  // once per ubatch
    last += static_cast<pos_t>(ctx->get_ubatch().n_tokens);
    EXPECT_EQ(m.get_mem_attn()->seq_pos_max(0), last);
    EXPECT_EQ(m.get_mem_recr()->seq_pos_max(0), last);
    expect_h1(m);
    ++n_ub;
  } while (ctx->next());
  EXPECT_EQ(n_ub, 3u);  // 8 + 8 + 4
  EXPECT_EQ(last, 19);
}

}  // namespace
}  // namespace babe::kv::test
