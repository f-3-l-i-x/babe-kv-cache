// G-15 hybrid board statement and G-17 identical prompt for the hybrid
// memory (docs/plan.md 13.3), and the golden state files of the hybrid
// memory ("babe.hybrid.1", docs/state-format.md "hybrid").
//
// G-15: a hybrid model of 2 attention and 2 recurrent layers (toy_hybrid),
// 60 tokens of sequence 0. seq_rm(0, 9, -1) is false and both parts stay
// byte-identical (the recurrent part refuses, C3); the attention part alone
// (a kv_cache of the same layers) accepts it; seq_rm(0, -1, -1) is true and
// empties both parts. With a checkpoint at position 8,
// restore_at_or_before(0, 9) returns 9, check_invariants holds (H1: the
// attention part was truncated behind 8 in the same call) and the decode
// that follows equals forward_full.
//
// G-17 (hybrid): the prompt equals the slot content (21 tokens). The state
// cannot drop its last token, so without a checkpoint prompt_cache_reuse
// re-processes the whole prompt (n_past = 0); with a checkpoint at c <= 19 it
// restores it (the attention part is truncated behind c) and continues at
// n_past = c + 1. Either way the recomputed outputs equal a fresh run and
// forward_full (S-32: f32 1e-5).
//
// The golden files tests/data/state_v1_hybrid.bin (whole memory, both
// sections, a shared state) and state_v1_hybrid_partial.bin (a
// state_partial_only sequence state: the recurrent section of a checkpoint)
// come from the independent encoder tests/data/gen_state_v1.py; save_state
// must reproduce them byte for byte and both must load.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/fp16.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/toy_hybrid.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

// 2 attention and 2 recurrent layers
ref::toy_hybrid_config toy_config() {
  ref::toy_hybrid_config c;
  c.recurrent = {false, true, false, true};
  c.n_embd = 32;
  c.n_head = 2;
  c.n_head_kv = 1;
  c.head_dim = 16;
  c.rope.n_rot = 16;
  c.n_ff = 32;
  c.seed = 15;
  return c;
}

const ref::toy_hybrid& toy() {
  static const ref::toy_hybrid t{toy_config()};
  return t;
}

memory_params hyb_params() {
  memory_params p;
  p.kv_size = 64;
  p.n_seq_max = 1;
  p.n_ubatch = 32;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

std::vector<int32_t> tokens(size_t n) {
  std::vector<int32_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = static_cast<int32_t>((i * 11 + 5) % 64);
  }
  return v;
}

ref::toy_hybrid_result run(memory_i& mem, batch_allocr& balloc, const std::vector<int32_t>& toks,
                           size_t from, size_t to) {
  std::vector<ref::toy_hybrid_token> batch;
  for (size_t i = from; i < to; ++i) {
    batch.push_back({toks[i], static_cast<pos_t>(i), {0}, true});
  }
  ref::toy_hybrid_options opt;
  opt.n_ubatch = 8;
  return toy().decode(mem, balloc, batch, opt);
}

std::vector<std::byte> bytes_of(const memory_i& m, seq_id_t seq = -1) {
  buffer_writer w;
  m.state_write(w, seq);
  return w.take();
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

// the recomputed outputs of positions [from, toks.size()) against
// forward_full and (optionally) against a fresh run of the whole prompt
void expect_oracle(const ref::toy_hybrid_result& again, const std::vector<int32_t>& toks,
                   size_t from, bool fresh_run) {
  ASSERT_EQ(again.status, memory_status::success);
  ASSERT_EQ(again.out.size(), toks.size() - from);
  const auto full = toy().forward_full(toks);
  ref::toy_hybrid_result f;
  if (fresh_run) {
    memory_hybrid fresh(toy().spec(), hyb_params());
    batch_allocr b;
    f = run(fresh, b, toks, 0, toks.size());
    ASSERT_EQ(f.status, memory_status::success);
  }
  for (size_t i = from; i < toks.size(); ++i) {
    EXPECT_LE(max_err(again.out[i - from], full[i]), 1e-5F) << "position " << i;
    if (fresh_run) {
      EXPECT_LE(max_err(again.out[i - from], f.out[i]), 1e-5F) << "position " << i;
    }
  }
}

// ---------------------------------------------------------------------------
// G-15

TEST(G15Hybrid, SeqRmNineIsRefusedAndBothPartsStayByteIdentical) {
  const model_memory_spec spec = toy().spec();
  ASSERT_EQ(spec.layers.size(), 4U);
  ASSERT_EQ(spec.classify(), memory_kind::hybrid);
  memory_hybrid mem(spec, hyb_params());
  batch_allocr balloc;
  const auto t = tokens(60);
  ASSERT_EQ(run(mem, balloc, t, 0, 60).status, memory_status::success);
  EXPECT_EQ(mem.seq_pos_max(0), 59);
  const std::vector<std::byte> attn = bytes_of(*mem.get_mem_attn());
  const std::vector<std::byte> recr = bytes_of(*mem.get_mem_recr());
  const uint64_t digest = mem.state_digest();
  EXPECT_FALSE(mem.can_seq_rm(0, 9, -1));
  EXPECT_FALSE(mem.seq_rm(0, 9, -1));  // the recurrent part refuses (C3)
  EXPECT_EQ(bytes_of(*mem.get_mem_attn()), attn);
  EXPECT_EQ(bytes_of(*mem.get_mem_recr()), recr);
  EXPECT_EQ(mem.state_digest(), digest);
  EXPECT_EQ(mem.seq_pos_max(0), 59);
  mem.check_invariants();

  // the attention part alone (a kv_cache of the same attention layers)
  // returns true and keeps 0..8
  kv_cache kv(spec, hyb_params(), [](int32_t il) { return il == 0 || il == 2; });
  batch_builder b;
  b.add_run(0, 0, 60, true);
  balloc.init(b.view(), &kv, 1, false);
  memory_context_ptr ctx = kv.init_batch(balloc, 32, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
  ctx.reset();
  EXPECT_TRUE(kv.seq_rm(0, 9, -1));
  EXPECT_EQ(kv.seq_pos_min(0), 0);
  EXPECT_EQ(kv.seq_pos_max(0), 8);

  // the whole sequence: true, both parts empty
  EXPECT_TRUE(mem.seq_rm(0, -1, -1));
  EXPECT_EQ(mem.seq_pos_max(0), -1);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(0), -1);
  EXPECT_EQ(mem.get_mem_recr()->seq_pos_max(0), -1);
  EXPECT_EQ(mem.get_breakdown().cells_used, 0U);
  mem.check_invariants();
}

TEST(G15Hybrid, CheckpointAtEightRestoresNine) {
  memory_hybrid mem(toy().spec(), hyb_params());
  batch_allocr balloc;
  policies::checkpoint_store store(8, 0);
  const auto t = tokens(60);
  ASSERT_EQ(run(mem, balloc, t, 0, 9).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 8));
  EXPECT_EQ(store.checkpoints(0).back().flags, state_partial_only);  // the recurrent part
  ASSERT_EQ(run(mem, balloc, t, 9, 60).status, memory_status::success);
  EXPECT_FALSE(mem.seq_rm(0, 9, -1));
  // the restore and the truncation of the attention part are one call
  EXPECT_EQ(store.restore_at_or_before(mem, 0, 9), std::optional<pos_t>(9));
  mem.check_invariants();  // H1
  EXPECT_EQ(mem.seq_pos_min(0), 8);
  EXPECT_EQ(mem.seq_pos_max(0), 8);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_min(0), 0);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(0), 8);
  EXPECT_EQ(mem.get_mem_recr()->seq_pos_max(0), 8);
  // decode == forward_full: the same tokens again, then another continuation
  expect_oracle(run(mem, balloc, t, 9, 60), t, 9, true);
  ASSERT_EQ(store.restore_at_or_before(mem, 0, 9), std::optional<pos_t>(9));
  std::vector<int32_t> other(t.begin(), t.begin() + 9);
  for (int i = 0; i < 12; ++i) {
    other.push_back((i * 5 + 2) % 64);
  }
  expect_oracle(run(mem, balloc, other, 9, other.size()), other, 9, false);
  mem.check_invariants();
}

// ---------------------------------------------------------------------------
// G-17 (hybrid)

TEST(G17Hybrid, WithoutCheckpointTheWholePromptIsRecomputed) {
  const std::vector<int32_t> slot = tokens(21);
  memory_hybrid mem(toy().spec(), hyb_params());
  batch_allocr balloc;
  ASSERT_EQ(run(mem, balloc, slot, 0, slot.size()).status, memory_status::success);
  EXPECT_EQ(mem.seq_pos_max(0), 20);
  // n_past would be 20 (one token for the logits): the attention part could
  // keep 0..19, the recurrent part cannot go back
  EXPECT_FALSE(policies::can_reuse_prefix(mem, 0, 20));
  const policies::reuse_result rr =
      policies::prompt_cache_reuse(mem, 0, slot, slot, nullptr, policies::reuse_options{});
  EXPECT_EQ(rr.n_past, 0);
  EXPECT_EQ(rr.n_prefix, 21U);
  EXPECT_TRUE(rr.full_reprocess);
  EXPECT_FALSE(rr.from_checkpoint);
  EXPECT_EQ(mem.seq_pos_max(0), -1);
  EXPECT_EQ(mem.get_breakdown().cells_used, 0U);
  expect_oracle(run(mem, balloc, slot, 0, slot.size()), slot, 0, true);
}

class G17HybridCheckpoint : public ::testing::TestWithParam<pos_t> {};

TEST_P(G17HybridCheckpoint, RestoreContinuesBehindTheCheckpoint) {
  const pos_t c = GetParam();
  const std::vector<int32_t> slot = tokens(21);
  memory_hybrid mem(toy().spec(), hyb_params());
  batch_allocr balloc;
  policies::checkpoint_store store(8, 0);
  ASSERT_EQ(run(mem, balloc, slot, 0, static_cast<size_t>(c) + 1).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, c));
  ASSERT_EQ(run(mem, balloc, slot, static_cast<size_t>(c) + 1, slot.size()).status,
            memory_status::success);
  const policies::reuse_result rr =
      policies::prompt_cache_reuse(mem, 0, slot, slot, &store, policies::reuse_options{});
  EXPECT_TRUE(rr.from_checkpoint);
  EXPECT_FALSE(rr.full_reprocess);
  EXPECT_EQ(rr.n_past, c + 1);  // the checkpoint position + 1
  EXPECT_EQ(mem.seq_pos_max(0), c);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(0), c);  // truncated in the same call
  mem.check_invariants();
  expect_oracle(run(mem, balloc, slot, static_cast<size_t>(rr.n_past), slot.size()), slot,
                static_cast<size_t>(rr.n_past), true);
}

INSTANTIATE_TEST_SUITE_P(Positions, G17HybridCheckpoint, ::testing::Values(19, 15, 8, 0));

TEST(G17Hybrid, ACheckpointOfTheWholePromptCannotBeUsed) {
  const std::vector<int32_t> slot = tokens(21);
  memory_hybrid mem(toy().spec(), hyb_params());
  batch_allocr balloc;
  policies::checkpoint_store store(8, 0);
  ASSERT_EQ(run(mem, balloc, slot, 0, 13).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 12));
  ASSERT_EQ(run(mem, balloc, slot, 13, slot.size()).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 20));
  const pos_t n_past = policies::prompt_cache_reuse(mem, 0, slot, slot, &store);
  EXPECT_EQ(n_past, 13);
  expect_oracle(run(mem, balloc, slot, static_cast<size_t>(n_past), slot.size()), slot,
                static_cast<size_t>(n_past), true);
}

TEST(G17HybridEngine, IdenticalPromptWithAndWithoutCheckpoints) {
  const std::vector<int32_t> slot = tokens(21);
  const shift_fn fn = rope_shift_fn(toy().spec());
  for (const uint32_t n_ckpt : {0U, 8U}) {
    SCOPED_TRACE(n_ckpt);
    memory_hybrid mem(toy().spec(), hyb_params());
    testkit::engine_config ec;
    ec.n_slots = 1;
    ec.n_ctx_slot = 64;
    ec.n_batch = 8;
    ec.n_ubatch = 8;
    ec.n_ctx_checkpoints = n_ckpt;
    ec.checkpoint_min_step = 0;
    testkit::engine_sim eng(mem, ec, &fn);
    ASSERT_TRUE(eng.process_prompt(slot, 0).ok);
    eng.release(0);
    // checkpoints before the rounds at 8 and 16: positions 7 and 15
    EXPECT_EQ(eng.checkpoints().checkpoints(0).size(), n_ckpt == 0 ? 0U : 2U);
    const testkit::prompt_result r = eng.process_prompt(slot);
    ASSERT_TRUE(r.ok) << r.error;
    if (n_ckpt == 0) {
      EXPECT_EQ(r.n_past, 0);
      EXPECT_TRUE(r.full_reprocess);
      ASSERT_EQ(r.attempts.size(), 3U);  // 8 + 8 + 5 tokens again
    } else {
      EXPECT_EQ(r.n_past, 16);
      EXPECT_TRUE(r.from_checkpoint);
      ASSERT_EQ(r.attempts.size(), 1U);
      EXPECT_EQ(r.attempts[0].off, 16U);
      EXPECT_EQ(r.attempts[0].n_tokens, 5U);
    }
    EXPECT_EQ(mem.seq_pos_max(0), 20);
    EXPECT_EQ(mem.get_mem_attn()->seq_pos_min(0), 0);
    mem.check_invariants();
  }
}

// ---------------------------------------------------------------------------
// golden state files

model_memory_spec golden_spec() {
  model_memory_spec s;
  s.arch = "golden-hybrid";
  layer_spec attn;
  attn.kind = layer_kind::attn_full;
  attn.n_head_kv = 1;
  attn.head_dim_k = 4;
  attn.head_dim_v = 4;
  layer_spec a;
  a.kind = layer_kind::recurrent;
  a.n_embd_r = 3;
  a.n_embd_s = 5;
  layer_spec b = a;
  b.n_embd_r = 2;
  b.n_embd_s = 4;
  s.layers = {attn, a, attn, b};
  s.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  return s;
}

memory_params golden_params() {
  memory_params p;
  p.kv_size = 8;
  p.n_seq_max = 3;
  p.unified = true;
  p.n_ubatch = 8;
  p.type_k = dtype::f16;
  p.type_v = dtype::f32;
  return p;
}

// gen_state_v1.py k_val / v_val (rows of cell c in layer il)
float k_val(int32_t il, uint32_t c, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>((c * 5 + d * 3 + static_cast<uint32_t>(il) * 7) % 17) - 8) /
         4.0F;
}

float v_val(int32_t il, uint32_t c, uint32_t d) {
  return static_cast<float>(
             static_cast<int32_t>((c * 3 + d * 7 + static_cast<uint32_t>(il) * 5) % 13) - 6) /
         8.0F;
}

void decode_run(memory_hybrid& mem, seq_id_t s, uint32_t n) {
  batch_builder b;
  b.add_run(s, 0, n, true);
  batch_allocr balloc;
  balloc.init(b.view(), &mem, 3, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
}

// the golden rows into every cell of both children
void set_rows(memory_hybrid& mem) {
  const kv_cache& a = *mem.get_mem_attn();
  for (const int32_t il : a.layer_ids()) {
    const tensor_view k = a.k_tensor(il);
    const tensor_view v = a.v_tensor(il);
    for (uint32_t c = 0; c < a.get_size(); ++c) {
      for (uint32_t d = 0; d < 4; ++d) {
        const uint16_t h = fp32_to_fp16(k_val(il, c, d));
        std::memcpy(static_cast<std::byte*>(k.data) + size_t{c} * k.nb[1] + size_t{d} * 2, &h, 2);
        const float x = v_val(il, c, d);
        std::memcpy(static_cast<std::byte*>(v.data) + size_t{c} * v.nb[1] + size_t{d} * 4, &x, 4);
      }
    }
  }
  const memory_recurrent& r = *mem.get_mem_recr();
  for (const int32_t il : r.layer_ids()) {
    for (const bool is_s : {false, true}) {
      const tensor_view t = is_s ? r.s_tensor(il) : r.r_tensor(il);
      for (uint32_t c = 0; c < r.get_size(); ++c) {
        auto* row = reinterpret_cast<float*>(t.row(c));
        for (int64_t d = 0; d < t.ne[0]; ++d) {
          const auto e = static_cast<uint32_t>(d);
          row[d] = is_s ? v_val(il, c, e) : k_val(il, c, e);
        }
      }
    }
  }
}

std::vector<std::byte> read_file(const std::string& name) {
  std::ifstream f(std::string(BABE_KV_TEST_DATA_DIR) + "/" + name, std::ios::binary);
  EXPECT_TRUE(f.good()) << "cannot open " << name;
  const std::vector<char> c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<std::byte> b(c.size());
  std::memcpy(b.data(), c.data(), c.size());
  return b;
}

void expect_same(const std::vector<std::byte>& mine, const std::vector<std::byte>& golden) {
  ASSERT_EQ(mine.size(), golden.size());
  for (size_t i = 0; i < mine.size(); ++i) {
    ASSERT_EQ(mine[i], golden[i]) << "first difference at byte " << i;
  }
}

// the recurrent rows of cell c hold the golden values of cell want_c
void expect_rows(const memory_recurrent& mem, uint32_t c, uint32_t want_c) {
  for (const int32_t il : mem.layer_ids()) {
    for (const bool is_s : {false, true}) {
      const tensor_view v = is_s ? mem.s_tensor(il) : mem.r_tensor(il);
      const auto* row = reinterpret_cast<const float*>(v.row(c));
      for (int64_t d = 0; d < v.ne[0]; ++d) {
        const auto e = static_cast<uint32_t>(d);
        EXPECT_EQ(row[d], is_s ? v_val(il, want_c, e) : k_val(il, want_c, e))
            << "layer " << il << (is_s ? " s" : " r") << " cell " << c << " element " << d;
      }
    }
  }
}

TEST(G17StateHybrid, SaveReproducesTheGoldenFiles) {
  memory_hybrid mem(golden_spec(), golden_params());
  decode_run(mem, 0, 5);
  decode_run(mem, 1, 3);
  mem.seq_cp(1, 2, -1, -1);
  ASSERT_EQ(mem.get_mem_recr()->tail(0), 0);
  ASSERT_EQ(mem.get_mem_recr()->tail(1), 1);
  ASSERT_EQ(mem.get_mem_recr()->tail(2), 1);
  set_rows(mem);
  mem.check_invariants();
  buffer_writer w;
  save_state(mem, golden_spec(), golden_params(), w);
  expect_same(w.data(), read_file("state_v1_hybrid.bin"));
  buffer_writer wp;
  save_state(mem, golden_spec(), golden_params(), wp, 1, state_partial_only);
  expect_same(wp.data(), read_file("state_v1_hybrid_partial.bin"));
  EXPECT_EQ(saved_state_size(mem, golden_spec(), golden_params(), 1, state_partial_only),
            wp.data().size());
}

TEST(G17StateHybrid, TheGoldenFilesLoad) {
  const std::vector<std::byte> golden = read_file("state_v1_hybrid.bin");
  const state_blob_info info = verify_state_blob(golden);
  EXPECT_EQ(info.header.state_format_id, "babe.hybrid.1");
  EXPECT_EQ(info.header.spec_fingerprint, golden_spec().fingerprint());
  EXPECT_EQ(info.header.kind, memory_kind::hybrid);
  {
    memory_hybrid mem(golden_spec(), golden_params());
    decode_run(mem, 2, 6);  // replaced by the whole state
    buffer_reader r(golden);
    load_state(mem, golden_spec(), golden_params(), r);
    EXPECT_EQ(r.n_remaining(), 0U);
    mem.check_invariants();
    EXPECT_EQ(mem.seq_pos_max(0), 4);
    EXPECT_EQ(mem.seq_pos_max(1), 2);
    EXPECT_EQ(mem.seq_pos_max(2), 2);
    EXPECT_EQ(mem.get_mem_attn()->seq_pos_min(2), 0);
    EXPECT_EQ(mem.get_mem_attn()->get_breakdown().cells_used, 8U);
    EXPECT_EQ(mem.get_mem_recr()->tail(1), mem.get_mem_recr()->tail(2));
    expect_rows(*mem.get_mem_recr(), static_cast<uint32_t>(mem.get_mem_recr()->tail(0)), 0);
    expect_rows(*mem.get_mem_recr(), static_cast<uint32_t>(mem.get_mem_recr()->tail(1)), 1);
    buffer_writer w;
    save_state(mem, golden_spec(), golden_params(), w);
    EXPECT_EQ(w.data(), golden);
  }
  {
    // the checkpoint of sequence 1 (position 2) into sequence 0, which went
    // on to 6: the state comes back unshared, the attention part of sequence
    // 0 is truncated behind 2 in the same call (H1)
    memory_hybrid mem(golden_spec(), golden_params());
    decode_run(mem, 0, 7);
    const std::vector<std::byte> part = read_file("state_v1_hybrid_partial.bin");
    EXPECT_EQ(verify_state_blob(part).header.flags, state_partial_only);
    EXPECT_EQ(verify_state_blob(part).header.seq, 1);
    buffer_reader r(part);
    load_state(mem, golden_spec(), golden_params(), r, 0, state_partial_only);
    mem.check_invariants();
    EXPECT_EQ(mem.seq_pos_max(0), 2);
    EXPECT_EQ(mem.get_mem_attn()->seq_pos_min(0), 0);
    EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(0), 2);
    EXPECT_EQ(mem.get_mem_recr()->get_used(), 1U);
    expect_rows(*mem.get_mem_recr(), static_cast<uint32_t>(mem.get_mem_recr()->tail(0)), 1);
    // and the decode continues behind it
    batch_builder b;
    b.add_run(0, 3, 2, true);
    batch_allocr balloc;
    balloc.init(b.view(), &mem, 3, false);
    EXPECT_EQ(mem.init_batch(balloc, 8, false)->get_status(), memory_status::success);
  }
  {
    // into a sequence that does not reach position 2: refused, unchanged
    memory_hybrid mem(golden_spec(), golden_params());
    decode_run(mem, 0, 2);
    const std::vector<std::byte> before = bytes_of(mem);
    const std::vector<std::byte> part = read_file("state_v1_hybrid_partial.bin");
    buffer_reader r(part);
    EXPECT_THROW(load_state(mem, golden_spec(), golden_params(), r, 0, state_partial_only), error);
    EXPECT_EQ(bytes_of(mem), before);
  }
}

}  // namespace
}  // namespace babe::kv::test
