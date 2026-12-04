// babe_kv_policies on the hybrid memory (docs/plan.md 10.2, section 9,
// section 5 "Rollback"; docs/policies.md "Hybrid memories"; docs/semantics.md
// S-83): can_reuse_prefix / can_continue_at accept only the position right
// after the state (the recurrent part decides), a checkpoint is the partial
// state (the recurrent part, plus the window of a windowed attention part)
// and its restore truncates the attention part in the same call (H1), the
// context shift moves the attention part (K-shift) and the state's position
// while the state keeps every token (get_can_shift() is the attention
// part's), and a rollback that would cut through the state is refused and
// reported. The engine flow (engine_sim) is checked at the end.
#include <gtest/gtest.h>

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/policies.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv_ref/toy_hybrid.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

namespace pol = babe::kv::policies;

ref::toy_hybrid_config toy_cfg(uint32_t window = 0) {
  ref::toy_hybrid_config c;
  c.n_embd = 32;
  c.n_head = 2;
  c.n_head_kv = 1;
  c.head_dim = 16;
  c.rope.n_rot = 16;
  c.n_ff = 32;
  if (window != 0) {
    c.swa = swa_type::standard;
    c.n_swa = window;
  }
  return c;
}

const ref::toy_hybrid& toy() {
  static const ref::toy_hybrid t{toy_cfg()};
  return t;
}

memory_params params(uint32_t n_seq_max = 1) {
  memory_params p;
  p.kv_size = 64;
  p.n_seq_max = n_seq_max;
  p.n_ubatch = 8;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  return p;
}

std::vector<int32_t> ids(uint32_t n, int32_t salt = 0) {
  std::vector<int32_t> v(n);
  for (uint32_t i = 0; i < n; ++i) {
    v[i] = static_cast<int32_t>((i * 7 + static_cast<uint32_t>(salt) * 3 + 1) % 64);
  }
  return v;
}

// tokens[from, to) of seq at their index positions through the toy model
ref::toy_hybrid_result run(const ref::toy_hybrid& m, memory_i& mem, batch_allocr& balloc,
                           const std::vector<int32_t>& t, size_t from, size_t to, seq_id_t seq = 0,
                           uint32_t n_seq_max = 1) {
  std::vector<ref::toy_hybrid_token> b;
  for (size_t i = from; i < to; ++i) {
    b.push_back({t[i], static_cast<pos_t>(i), {seq}, true});
  }
  ref::toy_hybrid_options opt;
  opt.n_seq_max = n_seq_max;
  opt.n_ubatch = 8;
  return m.decode(mem, balloc, b, opt);
}

std::vector<std::byte> payload(const memory_i& m, seq_id_t seq = -1, uint32_t flags = state_all) {
  buffer_writer w;
  m.state_write(w, seq, flags);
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

// the outputs of a decode of prompt[from, ...) against forward_full(prompt)
void expect_oracle(const ref::toy_hybrid_result& r, const std::vector<int32_t>& prompt,
                   size_t from) {
  ASSERT_EQ(r.status, memory_status::success);
  const auto full = toy().forward_full(prompt);
  for (size_t i = from; i < prompt.size(); ++i) {
    EXPECT_LE(max_err(r.out[i - from], full[i]), 1e-5F) << i;
  }
}

TEST(PoliciesHybrid, CanReusePrefixOnlyRightAfterTheState) {
  memory_hybrid mem(toy().spec(), params());
  batch_allocr balloc;
  const auto t = ids(10);
  ASSERT_EQ(run(toy(), mem, balloc, t, 0, 10).status, memory_status::success);
  // the attention part alone could continue at 3; the state cannot go back
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 10));
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 0));
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 9));
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 3));
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 11));
  EXPECT_TRUE(pol::can_continue_at(mem.info(), 9, 9, 10));
  EXPECT_FALSE(pol::can_continue_at(mem.info(), 0, 9, 5));
}

TEST(PoliciesHybrid, PromptCacheReuseKeepsAContinuedPrompt) {
  memory_hybrid mem(toy().spec(), params());
  batch_allocr balloc;
  const auto cached = ids(10);
  ASSERT_EQ(run(toy(), mem, balloc, cached, 0, 10).status, memory_status::success);
  const std::vector<std::byte> before = payload(mem);
  std::vector<int32_t> prompt = cached;
  prompt.push_back(3);
  prompt.push_back(4);
  const pol::reuse_result rr =
      pol::prompt_cache_reuse(mem, 0, cached, prompt, nullptr, pol::reuse_options{});
  EXPECT_EQ(rr.n_past, 10);
  EXPECT_FALSE(rr.full_reprocess);
  EXPECT_EQ(payload(mem), before);  // both parts as they were
  expect_oracle(run(toy(), mem, balloc, prompt, 10, prompt.size()), prompt, 10);
  mem.check_invariants();
}

TEST(PoliciesHybrid, PromptCacheReuseOfADivergingPrompt) {
  // the prompt shares 6 tokens: seq_rm(0, 6, -1) is refused by the
  // recurrent part (the plan's example); a checkpoint at 4 is restored, the
  // attention part truncated to 0..4, and the engine continues at 5
  for (const bool with_ckpt : {false, true}) {
    SCOPED_TRACE(with_ckpt ? "checkpoint" : "no checkpoint");
    memory_hybrid mem(toy().spec(), params());
    batch_allocr balloc;
    pol::checkpoint_store store(8, 0);
    const auto cached = ids(10);
    ASSERT_EQ(run(toy(), mem, balloc, cached, 0, 5).status, memory_status::success);
    ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 4));
    ASSERT_EQ(run(toy(), mem, balloc, cached, 5, 10).status, memory_status::success);
    std::vector<int32_t> prompt(cached.begin(), cached.begin() + 6);
    prompt.push_back(60);
    prompt.push_back(61);
    const pol::reuse_result rr = pol::prompt_cache_reuse(
        mem, 0, cached, prompt, with_ckpt ? &store : nullptr, pol::reuse_options{});
    EXPECT_EQ(rr.n_prefix, 6U);
    EXPECT_EQ(rr.from_checkpoint, with_ckpt);
    EXPECT_EQ(rr.full_reprocess, !with_ckpt);
    EXPECT_EQ(rr.n_past, with_ckpt ? 5 : 0);
    EXPECT_EQ(mem.seq_pos_max(0), rr.n_past - 1);
    EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(0), rr.n_past - 1);  // truncated (H1)
    mem.check_invariants();
    expect_oracle(run(toy(), mem, balloc, prompt, static_cast<size_t>(rr.n_past), prompt.size()),
                  prompt, static_cast<size_t>(rr.n_past));
  }
}

TEST(PoliciesHybrid, CheckpointsHoldThePartialStateAndRestoreAtomically) {
  memory_hybrid mem(toy().spec(), params(2));
  batch_allocr balloc;
  const auto t = ids(12);
  ASSERT_EQ(run(toy(), mem, balloc, t, 0, 7, 0, 2).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 6));
  const pol::checkpoint& c = store.checkpoints(0).back();
  EXPECT_EQ(c.flags, state_partial_only);
  EXPECT_EQ(c.pos_min, 6);  // the composite's pos_min is the state's position
  EXPECT_EQ(c.pos_max, 6);
  EXPECT_EQ(c.data, payload(mem, 0, state_partial_only));  // the recurrent section
  EXPECT_LT(c.data.size(), payload(mem, 0).size());
  ASSERT_EQ(run(toy(), mem, balloc, t, 7, 12, 0, 2).status, memory_status::success);
  // a checkpoint after the target is not used; the one at 6 continues at 7
  // and truncates the attention part behind 6 in the same call
  EXPECT_FALSE(store.restore_at_or_before(mem, 0, 6).has_value());
  EXPECT_EQ(mem.seq_pos_max(0), 11);
  EXPECT_EQ(store.restore_at_or_before(mem, 0, 7), std::optional<pos_t>(7));
  EXPECT_EQ(mem.seq_pos_max(0), 6);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_min(0), 0);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(0), 6);
  mem.check_invariants();
  // into another, empty sequence: the attention part does not hold 0..6
  // there, the read is refused and nothing changes (S-63, S-78)
  const std::vector<std::byte> before = payload(mem);
  buffer_reader r(c.data);
  EXPECT_THROW(mem.state_read(r, 1, state_partial_only), error);
  EXPECT_EQ(payload(mem), before);
  // the continuation equals a fresh run
  std::vector<int32_t> next(t.begin(), t.begin() + 7);
  next.push_back(50);
  expect_oracle(run(toy(), mem, balloc, next, 7, 8, 0, 2), next, 7);
}

TEST(PoliciesHybrid, AWindowedCheckpointHoldsTheWindow) {
  // a windowed attention part is part of the checkpoint (S-78): the restore
  // also works for a sequence that was removed meanwhile
  const ref::toy_hybrid m{toy_cfg(4)};
  memory_hybrid mem(m.spec(), params());
  batch_allocr balloc;
  pol::checkpoint_store store(4, 0);
  const auto t = ids(16);
  ASSERT_EQ(run(m, mem, balloc, t, 0, 9).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 8));
  EXPECT_EQ(store.checkpoints(0).back().flags, state_partial_only);
  ASSERT_EQ(run(m, mem, balloc, t, 9, 16).status, memory_status::success);
  ASSERT_TRUE(mem.seq_rm(0, -1, -1));
  EXPECT_EQ(store.restore_at_or_before(mem, 0, 9), std::optional<pos_t>(9));
  EXPECT_EQ(mem.seq_pos_max(0), 8);
  mem.check_invariants();
  std::vector<int32_t> next(t.begin(), t.begin() + 9);
  next.push_back(33);
  next.push_back(34);
  const ref::toy_hybrid_result r = run(m, mem, balloc, next, 9, 11);
  ASSERT_EQ(r.status, memory_status::success);
  const auto full = m.forward_full(next);
  EXPECT_LE(max_err(r.out[0], full[9]), 1e-5F);
  EXPECT_LE(max_err(r.out[1], full[10]), 1e-5F);
}

TEST(PoliciesHybrid, ContextShiftMovesTheAttentionPartAndKeepsTheState) {
  // get_can_shift() is the attention part's (true): seq_rm(n_keep, n_keep +
  // n_discard) removes the range from the attention part only, seq_add moves
  // both parts (the K-shift rotates the attention keys); the state keeps
  // every token (llama.cpp)
  memory_hybrid mem(toy().spec(), params());
  ASSERT_TRUE(mem.get_can_shift());
  batch_allocr balloc;
  const auto t = ids(20);
  ASSERT_EQ(run(toy(), mem, balloc, t, 0, 20).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 19));
  ASSERT_TRUE(pol::context_shift(mem, 0, 4, 6, rope_shift_fn(toy().spec()), &store));
  EXPECT_EQ(mem.seq_pos_min(0), 13);
  EXPECT_EQ(mem.seq_pos_max(0), 13);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_min(0), 0);
  EXPECT_EQ(mem.get_mem_attn()->get_breakdown().cells_used, 14U);
  EXPECT_EQ(store.size(), 0U);  // the checkpoints are dropped
  mem.check_invariants();
  const std::vector<int32_t> after{9, 10};
  std::vector<ref::toy_hybrid_token> b;
  for (size_t i = 0; i < after.size(); ++i) {
    b.push_back({after[i], static_cast<pos_t>(14 + i), {0}, true});
  }
  ref::toy_hybrid_options opt;
  opt.n_ubatch = 8;
  const ref::toy_hybrid_result r = toy().decode(mem, balloc, b, opt);
  ASSERT_EQ(r.status, memory_status::success);
  const auto want = toy().forward_shifted(t, 4, 6, after);
  for (size_t i = 0; i < after.size(); ++i) {
    EXPECT_LE(max_err(r.out[i], want[i]), 1e-5F) << i;
  }
  mem.check_invariants();
}

TEST(PoliciesHybrid, RollbackIsRefusedForAContinuedSequence) {
  memory_hybrid mem(toy().spec(), params(2));
  batch_allocr balloc;
  const auto t = ids(12);
  ASSERT_EQ(run(toy(), mem, balloc, t, 0, 6, 0, 2).status, memory_status::success);
  // a batch that continues seq 0 and starts seq 1
  batch_builder b;
  b.add_run(0, 6, 4, true);
  b.add_run(1, 0, 3, true);
  balloc.init(b.view(), &mem, 2, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  const ubatch& ub = ctx->get_ubatch();
  ASSERT_EQ(ub.n_seqs, 2U);  // one equal split of both sequences
  // the ubatch failed: seq 0 cannot be rolled back (the recurrent part
  // refuses the cut, so the attention part keeps it too), seq 1 is removed
  // from both parts
  EXPECT_EQ(pol::rollback_ubatch(mem, ub), std::vector<seq_id_t>{0});
  EXPECT_EQ(mem.seq_pos_max(1), -1);
  EXPECT_EQ(mem.get_mem_attn()->seq_pos_max(1), -1);
  EXPECT_EQ(mem.seq_pos_max(0), 8);  // written in place
  mem.check_invariants();
  // the engine removes the sequence (or restores a checkpoint)
  EXPECT_TRUE(mem.seq_rm(0, -1, -1));
  EXPECT_EQ(mem.get_breakdown().cells_used, 0U);
  mem.check_invariants();
}

// --- engine_sim on the hybrid memory ----------------------------------------------

testkit::engine_config engine(uint32_t n_ckpt) {
  testkit::engine_config ec;
  ec.n_slots = 2;
  ec.n_ctx_slot = 64;
  ec.n_batch = 8;
  ec.n_ubatch = 8;
  ec.n_ctx_checkpoints = n_ckpt;
  ec.checkpoint_min_step = 0;
  return ec;
}

TEST(EngineSimHybrid, PromptReuseWithAndWithoutCheckpoints) {
  const shift_fn fn = rope_shift_fn(toy().spec());
  for (const uint32_t n_ckpt : {0U, 8U}) {
    SCOPED_TRACE(n_ckpt == 0 ? "no checkpoints" : "checkpoints");
    memory_hybrid mem(toy().spec(), params(2));
    testkit::engine_sim eng(mem, engine(n_ckpt), &fn);
    const std::vector<int32_t> first = ids(30, 1);
    ASSERT_TRUE(eng.process_prompt(first, 0).ok);
    eng.release(0);
    // the board: a similar prompt picks the slot; it shares 20 tokens
    std::vector<int32_t> second(first.begin(), first.begin() + 20);
    for (int32_t i = 0; i < 6; ++i) {
      second.push_back(40 + i);
    }
    const testkit::prompt_result r = eng.process_prompt(second);
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_EQ(r.slot, 0);
    EXPECT_TRUE(r.by_similarity);
    EXPECT_EQ(r.from_checkpoint, n_ckpt > 0);
    EXPECT_EQ(r.full_reprocess, n_ckpt == 0);
    // checkpoints before the rounds: positions 7, 15, 23; 15 is the newest
    // at or before 20
    EXPECT_EQ(r.n_past, n_ckpt > 0 ? 16 : 0);
    EXPECT_EQ(mem.seq_pos_max(0), 25);
    EXPECT_EQ(mem.get_mem_attn()->seq_pos_min(0), 0);
    mem.check_invariants();
  }
}

TEST(EngineSimHybrid, ContextShiftContinues) {
  const shift_fn fn = rope_shift_fn(toy().spec());
  memory_hybrid mem(toy().spec(), params(1));
  testkit::engine_config ec = engine(0);
  ec.n_slots = 1;
  ec.n_ctx_slot = 24;
  ec.ctx_shift = true;
  ec.n_keep = 4;
  testkit::engine_sim eng(mem, ec, &fn);
  ASSERT_TRUE(eng.process_prompt(ids(16), 0).ok);
  int ret = 0;
  for (int32_t i = 0; i < 20 && ret == 0; ++i) {
    ret = eng.generate(0, 30 + i % 30);
  }
  EXPECT_EQ(ret, 0);
  EXPECT_GT(eng.n_ctx_shifts(), 0U);
  EXPECT_EQ(mem.seq_pos_max(0) + 1, static_cast<pos_t>(eng.tokens(0).size()));
  EXPECT_LE(mem.get_mem_attn()->get_breakdown().cells_used, 24U);
  mem.check_invariants();
}

TEST(EngineSimHybrid, FailedUbatchReportsTheRefusedRollback) {
  const shift_fn fn = rope_shift_fn(toy().spec());
  memory_hybrid mem(toy().spec(), params(1));
  testkit::engine_config ec = engine(0);
  ec.n_slots = 1;
  testkit::engine_sim eng(mem, ec, &fn);
  ASSERT_TRUE(eng.process_prompt(ids(12), 0).ok);
  uint32_t n_ub = 0;
  eng.set_compute([&](memory_context_i&, const ubatch&) { return ++n_ub != 2; });
  EXPECT_EQ(eng.decode(0, 12, 16, true), -3);
  EXPECT_EQ(eng.last_rollback_refused(), std::vector<seq_id_t>{0});
  EXPECT_EQ(mem.seq_pos_max(0), 27);  // the failed ubatch was written in place
  mem.check_invariants();
}

}  // namespace
}  // namespace babe::kv::test
