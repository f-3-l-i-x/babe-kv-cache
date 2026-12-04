// babe_kv_policies on the recurrent memory (docs/plan.md 10.2, section 5
// "Rollback"; docs/policies.md "Recurrent memories"; docs/semantics.md S-70):
// can_reuse_prefix / can_continue_at accept only the position right after
// the state, checkpoints hold the full state (state_partial_only) and their
// restore continues behind the checkpoint, the context shift only moves the
// state's position (llama.cpp behaviour: the discarded tokens stay folded in
// the state), and a rollback that would cut through the state is refused and
// reported. The engine flow on the recurrent memory (engine_sim) is checked
// at the end.
#include <gtest/gtest.h>

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/policies.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_ref/toy_recurrent.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

namespace pol = babe::kv::policies;

const ref::toy_recurrent& toy() {
  static const ref::toy_recurrent t{ref::toy_recurrent_config{}};
  return t;
}

memory_params params(uint32_t n_seq_max = 1) {
  memory_params p;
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
ref::toy_rec_result run(memory_i& mem, batch_allocr& balloc, const std::vector<int32_t>& t,
                        size_t from, size_t to, seq_id_t seq = 0, uint32_t n_seq_max = 1) {
  std::vector<ref::toy_rec_token> b;
  for (size_t i = from; i < to; ++i) {
    b.push_back({t[i], static_cast<pos_t>(i), {seq}, true});
  }
  ref::toy_rec_options opt;
  opt.n_seq_max = n_seq_max;
  opt.n_ubatch = 8;
  return toy().decode(mem, balloc, b, opt);
}

std::vector<std::byte> payload(const memory_i& m, seq_id_t seq = -1) {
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

TEST(PoliciesRecurrent, CanReusePrefixOnlyRightAfterTheState) {
  memory_recurrent mem(toy().spec(), params());
  batch_allocr balloc;
  const auto t = ids(10);
  ASSERT_EQ(run(mem, balloc, t, 0, 10).status, memory_status::success);
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 10));
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 0));  // nothing kept
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 9));
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 11));
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 1));
  EXPECT_TRUE(pol::can_continue_at(mem.info(), 9, 9, 10));
  EXPECT_FALSE(pol::can_continue_at(mem.info(), 9, 9, 9));
}

TEST(PoliciesRecurrent, PromptCacheReuseKeepsAStateThatTheNewPromptContinues) {
  memory_recurrent mem(toy().spec(), params());
  batch_allocr balloc;
  const auto cached = ids(10);
  ASSERT_EQ(run(mem, balloc, cached, 0, 10).status, memory_status::success);
  const std::vector<std::byte> before = payload(mem);
  // the prompt extends the cached tokens: the state is kept as it is
  std::vector<int32_t> prompt = cached;
  prompt.push_back(3);
  prompt.push_back(4);
  const pol::reuse_result rr =
      pol::prompt_cache_reuse(mem, 0, cached, prompt, nullptr, pol::reuse_options{});
  EXPECT_EQ(rr.n_past, 10);
  EXPECT_FALSE(rr.full_reprocess);
  EXPECT_EQ(payload(mem), before);
  const ref::toy_rec_result r = run(mem, balloc, prompt, 10, prompt.size());
  ASSERT_EQ(r.status, memory_status::success);
  const auto full = toy().forward_full(prompt);
  EXPECT_LE(max_err(r.out[1], full[11]), 1e-5F);
}

TEST(PoliciesRecurrent, PromptCacheReuseOfADivergingPrompt) {
  // the prompt shares 6 tokens: the state (at 9) cannot go back to 6; a
  // checkpoint at 4 is restored and the engine continues at 5
  for (const bool with_ckpt : {false, true}) {
    SCOPED_TRACE(with_ckpt ? "checkpoint" : "no checkpoint");
    memory_recurrent mem(toy().spec(), params());
    batch_allocr balloc;
    pol::checkpoint_store store(8, 0);
    const auto cached = ids(10);
    ASSERT_EQ(run(mem, balloc, cached, 0, 5).status, memory_status::success);
    ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 4));
    ASSERT_EQ(run(mem, balloc, cached, 5, 10).status, memory_status::success);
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
    const ref::toy_rec_result r =
        run(mem, balloc, prompt, static_cast<size_t>(rr.n_past), prompt.size());
    ASSERT_EQ(r.status, memory_status::success);
    const auto full = toy().forward_full(prompt);
    for (size_t i = static_cast<size_t>(rr.n_past); i < prompt.size(); ++i) {
      EXPECT_LE(max_err(r.out[i - static_cast<size_t>(rr.n_past)], full[i]), 1e-5F) << i;
    }
    mem.check_invariants();
  }
}

TEST(PoliciesRecurrent, CheckpointsHoldTheFullStateAsPartial) {
  memory_recurrent mem(toy().spec(), params(2));
  batch_allocr balloc;
  const auto t = ids(12);
  ASSERT_EQ(run(mem, balloc, t, 0, 7, 0, 2).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 6));
  const pol::checkpoint& c = store.checkpoints(0).back();
  EXPECT_EQ(c.flags, state_partial_only);
  EXPECT_EQ(c.pos_min, 6);  // a recurrent state has one position
  EXPECT_EQ(c.pos_max, 6);
  EXPECT_EQ(c.data, payload(mem, 0));  // partial == full (B11)
  ASSERT_EQ(run(mem, balloc, t, 7, 12, 0, 2).status, memory_status::success);
  // a checkpoint after the target is not used, the one at 6 continues at 7
  EXPECT_FALSE(store.restore_at_or_before(mem, 0, 6).has_value());
  EXPECT_EQ(mem.seq_pos_max(0), 11);  // unchanged
  EXPECT_EQ(store.restore_at_or_before(mem, 0, 7), std::optional<pos_t>(7));
  EXPECT_EQ(mem.seq_pos_max(0), 6);
  EXPECT_EQ(payload(mem, 0), c.data);
  // it also loads into another sequence (an unshared copy)
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 6));
  buffer_reader r(store.checkpoints(0).back().data);
  mem.state_read(r, 1, state_partial_only);
  EXPECT_EQ(mem.seq_pos_max(1), 6);
  EXPECT_NE(mem.tail(1), mem.tail(0));
  mem.check_invariants();
}

TEST(PoliciesRecurrent, ContextShiftMovesOnlyThePosition) {
  // llama.cpp (get_can_shift() is true): seq_rm(n_keep, n_keep + n_discard)
  // changes nothing (P lies behind the range), seq_add moves the state's
  // position down; the discarded tokens stay folded into the state
  memory_recurrent mem(toy().spec(), params());
  batch_allocr balloc;
  const auto t = ids(20);
  ASSERT_EQ(run(mem, balloc, t, 0, 20).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(mem, 0, 19));
  std::vector<std::byte> rows_before;
  for (const int32_t il : mem.layer_ids()) {
    for (const tensor_view& v : {mem.r_tensor(il), mem.s_tensor(il)}) {
      const auto* p =
          static_cast<const std::byte*>(v.data) + static_cast<size_t>(mem.tail(0)) * v.nb[1];
      rows_before.insert(rows_before.end(), p, p + v.nb[1]);
    }
  }
  EXPECT_EQ(pol::context_shift_discard(20, 4, 0), 8);
  ASSERT_TRUE(pol::context_shift(mem, 0, 4, 6, shift_fn{}, &store));
  EXPECT_EQ(mem.seq_pos_min(0), 13);
  EXPECT_EQ(mem.seq_pos_max(0), 13);
  EXPECT_EQ(store.size(), 0U);  // the checkpoints are dropped
  std::vector<std::byte> rows_after;
  for (const int32_t il : mem.layer_ids()) {
    for (const tensor_view& v : {mem.r_tensor(il), mem.s_tensor(il)}) {
      const auto* p =
          static_cast<const std::byte*>(v.data) + static_cast<size_t>(mem.tail(0)) * v.nb[1];
      rows_after.insert(rows_after.end(), p, p + v.nb[1]);
    }
  }
  EXPECT_EQ(rows_after, rows_before);
  EXPECT_EQ(mem.init_update(nullptr, false)->get_status(), memory_status::no_update);
  // the next token continues the full history (all 20 tokens)
  std::vector<int32_t> next = t;
  next.push_back(9);
  std::vector<ref::toy_rec_token> b{{9, 14, {0}, true}};
  ref::toy_rec_options opt;
  opt.n_ubatch = 8;
  const ref::toy_rec_result r = toy().decode(mem, balloc, b, opt);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_LE(max_err(r.out[0], toy().forward_full(next)[20]), 1e-5F);
  mem.check_invariants();
}

TEST(PoliciesRecurrent, RollbackIsRefusedForAContinuedSequence) {
  memory_recurrent mem(toy().spec(), params(2));
  batch_allocr balloc;
  const auto t = ids(12);
  ASSERT_EQ(run(mem, balloc, t, 0, 6, 0, 2).status, memory_status::success);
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
  // the ubatch failed: seq 0 cannot be rolled back, seq 1 is removed
  EXPECT_EQ(pol::rollback_ubatch(mem, ub), std::vector<seq_id_t>{0});
  EXPECT_EQ(mem.seq_pos_max(1), -1);
  EXPECT_EQ(mem.seq_pos_max(0), 8);  // written in place
  // the engine removes the sequence (or restores a checkpoint)
  EXPECT_TRUE(mem.seq_rm(0, -1, -1));
  EXPECT_EQ(mem.get_used(), 0U);
  mem.check_invariants();
}

// --- engine_sim on the recurrent memory ------------------------------------------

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

TEST(EngineSimRecurrent, PromptReuseWithAndWithoutCheckpoints) {
  for (const uint32_t n_ckpt : {0U, 8U}) {
    SCOPED_TRACE(n_ckpt == 0 ? "no checkpoints" : "checkpoints");
    memory_recurrent mem(toy().spec(), params(2));
    testkit::engine_sim eng(mem, engine(n_ckpt));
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
    mem.check_invariants();
  }
}

TEST(EngineSimRecurrent, ContextShiftContinuesTheState) {
  memory_recurrent mem(toy().spec(), params(1));
  testkit::engine_config ec = engine(0);
  ec.n_slots = 1;
  ec.n_ctx_slot = 24;
  ec.ctx_shift = true;
  ec.n_keep = 4;
  testkit::engine_sim eng(mem, ec);
  ASSERT_TRUE(eng.process_prompt(ids(16), 0).ok);
  int ret = 0;
  for (int32_t i = 0; i < 20 && ret == 0; ++i) {
    ret = eng.generate(0, 30 + i % 30);
  }
  EXPECT_EQ(ret, 0);
  EXPECT_GT(eng.n_ctx_shifts(), 0U);
  EXPECT_EQ(mem.seq_pos_max(0) + 1, static_cast<pos_t>(eng.tokens(0).size()));
  mem.check_invariants();
}

TEST(EngineSimRecurrent, FailedUbatchReportsTheRefusedRollback) {
  memory_recurrent mem(toy().spec(), params(1));
  testkit::engine_config ec = engine(0);
  ec.n_slots = 1;
  testkit::engine_sim eng(mem, ec);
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
