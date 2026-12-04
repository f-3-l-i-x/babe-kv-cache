// babe_kv_policies on the windowed composite kv_iswa (docs/plan.md 10.2,
// section 7 "Consequence for the prompt cache"; docs/policies.md;
// docs/semantics.md S-58, S-59): can_reuse_prefix / can_continue_at follow
// the SWA child's positions and the window, checkpoints hold the SWA section
// only and their restore truncates the base child, the context shift needs
// children of equal size, and a rolled back ubatch keeps what its placement
// evicted from the SWA child lost (the engine then re-processes). The engine
// flow on kv_iswa (engine_sim) is checked at the end.
#include <gtest/gtest.h>

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/policies.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cstdint>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

namespace pol = babe::kv::policies;

model_memory_spec spec(swa_type t = swa_type::standard, uint32_t n_swa = 4) {
  model_memory_spec s = model_memory_spec::transformer(2, 2, 4);
  s.arch = "policies-iswa";
  s.layers[1].kind = layer_kind::attn_swa;
  s.swa = t;
  s.n_swa = n_swa;
  s.rope = rope_spec{4, 0, 10000.0F, 1.0F};
  return s;
}

memory_params params(bool swa_full = false, uint32_t kv_size = 64, uint32_t n_seq_max = 1) {
  memory_params p;
  p.kv_size = kv_size;
  p.n_seq_max = n_seq_max;
  p.unified = false;
  p.n_ubatch = 8;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  p.swa_full = swa_full;
  return p;
}

// n tokens of seq at p0.. in one batch, all ubatches applied
void decode(memory_i& mem, seq_id_t seq, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(seq, p0, n, true);
  batch_allocr balloc;
  balloc.init(b.view(), &mem, mem.info().n_stream > 1 ? 2 : 1, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
}

std::vector<int32_t> ids(size_t n, int32_t first = 0) {
  std::vector<int32_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = first + static_cast<int32_t>(i);
  }
  return v;
}

TEST(PoliciesIswa, CanReusePrefixFollowsTheWindowOfTheSwaChild) {
  kv_cache_iswa mem(spec(), params());
  ASSERT_EQ(mem.get_swa()->get_size(), 12u);
  decode(mem, 0, 0, 30);
  // the SWA child holds 18..29 (30 - 12)
  ASSERT_EQ(mem.seq_pos_min(0), 18);
  // n_past p needs first_visible(p) = p - 3 .. p - 1: 21 <= p <= 30
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 20));
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 21));
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 30));
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 31));  // beyond pos_max + 1
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 0));
  // can_continue_at with the composite's info (window of the spec)
  const memory_info& info = mem.info();
  EXPECT_EQ(info.kind, memory_kind::attention_swa);
  EXPECT_EQ(info.swa, swa_type::standard);
  EXPECT_EQ(info.n_swa, 4u);
  EXPECT_EQ(pol::first_visible(info, 21), 18);
  EXPECT_TRUE(pol::can_continue_at(info, 18, 29, 21));
  EXPECT_FALSE(pol::can_continue_at(info, 19, 29, 21));
}

TEST(PoliciesIswa, ChunkedWindowNeedsOnlyTheCurrentChunk) {
  kv_cache_iswa mem(spec(swa_type::chunked, 4), params());
  decode(mem, 0, 0, 30);
  const pos_t lo = mem.seq_pos_min(0);
  ASSERT_GT(lo, 0);
  // a chunked window sees the chunk of the next position only
  for (pos_t n = 1; n <= 30; ++n) {
    EXPECT_EQ(pol::can_reuse_prefix(mem, 0, n), lo <= n / 4 * 4) << "n_past " << n;
  }
}

TEST(PoliciesIswa, CheckpointsHoldTheSwaSectionAndTruncateTheBase) {
  kv_cache_iswa mem(spec(), params());
  pol::checkpoint_store ckpt(4, 0);
  decode(mem, 0, 0, 16);
  ASSERT_TRUE(ckpt.maybe_checkpoint(mem, 0, 15));
  const pol::checkpoint& c = ckpt.checkpoints(0).front();
  EXPECT_EQ(c.flags, state_partial_only);
  EXPECT_EQ(c.pos_min, mem.seq_pos_min(0));
  // the SWA section is far smaller than the whole sequence state
  EXPECT_LT(c.data.size(), mem.state_size(0, state_all) / 2);
  decode(mem, 0, 16, 20);
  ASSERT_FALSE(pol::can_reuse_prefix(mem, 0, 16));
  const std::optional<pos_t> r = ckpt.restore_at_or_before(mem, 0, 16);
  ASSERT_TRUE(r.has_value());
  EXPECT_EQ(r.value_or(-1), 15);  // re-evaluates the checkpoint's last token
  EXPECT_EQ(mem.seq_pos_max(0), 14);
  EXPECT_EQ(mem.seq_pos_min(0), 12);  // window 12..15 restored, 15 trimmed
  EXPECT_EQ(mem.get_base()->seq_pos_max(0), 14);
  EXPECT_EQ(mem.get_base()->seq_pos_min(0), 0);
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 15));
  mem.check_invariants();
}

TEST(PoliciesIswa, ContextShiftNeedsChildrenOfEqualSize) {
  const shift_fn fn = rope_shift_fn(spec());
  {
    kv_cache_iswa mem(spec(), params(false));
    decode(mem, 0, 0, 30);
    const uint64_t d = mem.state_digest();
    EXPECT_FALSE(mem.get_can_shift());
    EXPECT_FALSE(pol::context_shift(mem, 0, 4, 10, fn));
    EXPECT_EQ(mem.state_digest(), d);
  }
  {
    kv_cache_iswa mem(spec(), params(true));
    pol::checkpoint_store ckpt(4, 0);
    decode(mem, 0, 0, 30);
    ASSERT_TRUE(ckpt.maybe_checkpoint(mem, 0, 29));
    EXPECT_TRUE(pol::context_shift(mem, 0, 4, 10, fn, &ckpt));
    EXPECT_EQ(mem.seq_pos_max(0), 19);
    EXPECT_EQ(mem.get_base()->seq_pos_max(0), 19);
    EXPECT_FALSE(mem.get_base()->has_pending_shift());
    EXPECT_FALSE(mem.get_swa()->has_pending_shift());
    EXPECT_TRUE(ckpt.checkpoints(0).empty());  // positions moved: checkpoints dropped
    decode(mem, 0, 20, 4);
    mem.check_invariants();
  }
}

// A failed ubatch is rolled back in both children; cells its placement took
// over from the SWA child (eviction, I7 purge) are not restored, so the
// sequence may no longer be continuable: the engine re-processes it.
TEST(PoliciesIswa, RollbackRemovesTheUbatchFromBothChildren) {
  kv_cache_iswa mem(spec(), params());
  decode(mem, 0, 0, 12);  // the SWA child (12 cells) is full: 0..11
  batch_builder b;
  b.add_run(0, 12, 8, true);
  batch_allocr balloc;
  balloc.init(b.view(), &mem, 1, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());  // evicts 0..7 from the SWA child (window of 12 is 9..12)
  EXPECT_EQ(mem.seq_pos_min(0), 8);
  // the computation of this ubatch fails: llama_context::decode rolls it back
  EXPECT_TRUE(pol::rollback_ubatch(mem, ctx->get_ubatch()).empty());
  EXPECT_EQ(mem.seq_pos_max(0), 11);
  EXPECT_EQ(mem.get_base()->seq_pos_max(0), 11);
  EXPECT_EQ(mem.get_base()->seq_pos_min(0), 0);
  EXPECT_EQ(mem.seq_pos_min(0), 8);  // 0..7 are gone from the SWA child
  // position 12 needs 9..11: still continuable; position 9 would not be
  EXPECT_TRUE(pol::can_reuse_prefix(mem, 0, 12));
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 9));
  mem.check_invariants();
}

TEST(PoliciesIswa, RollbackOfTheWholeBatch) {
  kv_cache_iswa mem(spec(), params());
  decode(mem, 0, 0, 4);
  batch_builder b;
  b.add_run(0, 4, 20, true);
  batch_allocr balloc;
  balloc.init(b.view(), &mem, 1, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
  EXPECT_TRUE(pol::rollback_batch(mem, balloc).empty());
  EXPECT_EQ(mem.get_base()->seq_pos_max(0), 3);
  // the SWA child lost 0..3 while the batch went through (the composite
  // reports its positions: none): start over
  EXPECT_EQ(mem.seq_pos_min(0), -1);
  EXPECT_EQ(mem.seq_pos_max(0), -1);
  EXPECT_FALSE(pol::can_reuse_prefix(mem, 0, 4));
  const pol::reuse_result r = pol::prompt_cache_reuse(mem, 0, ids(4), ids(24), nullptr, {});
  EXPECT_TRUE(r.full_reprocess);
  EXPECT_EQ(r.n_past, 0);
  EXPECT_EQ(mem.get_base()->seq_pos_max(0), -1);
  mem.check_invariants();
}

// --- engine_sim on kv_iswa ---------------------------------------------------------

testkit::engine_config engine(uint32_t n_ctx_checkpoints) {
  testkit::engine_config ec;
  ec.n_slots = 2;
  ec.n_ctx_slot = 64;
  ec.n_batch = 8;
  ec.n_ubatch = 8;
  ec.n_ctx_checkpoints = n_ctx_checkpoints;
  ec.checkpoint_min_step = 8;
  return ec;
}

// A new prompt that shares 10 tokens with the slot's 40: without checkpoints
// the server re-processes everything (the window of position 10 is gone), with
// checkpoints it restores the newest one at or before 10.
TEST(EngineSimIswa, PromptReuseNeedsACheckpointOnceTheWindowMoved) {
  for (const uint32_t n_ckpt : {0U, 8U}) {
    SCOPED_TRACE(n_ckpt == 0 ? "no checkpoints" : "checkpoints");
    kv_cache_iswa mem(spec(), params(false, 64, 2));
    testkit::engine_sim eng(mem, engine(n_ckpt));
    const std::vector<int32_t> first = ids(40, 100);
    ASSERT_TRUE(eng.process_prompt(first, 0).ok);
    eng.release(0);
    std::vector<int32_t> second(first.begin(), first.begin() + 10);
    for (int32_t i = 0; i < 6; ++i) {
      second.push_back(500 + i);
    }
    const testkit::prompt_result r = eng.process_prompt(second, 0);
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_EQ(r.from_checkpoint, n_ckpt > 0);
    EXPECT_EQ(r.full_reprocess, n_ckpt == 0);
    if (n_ckpt > 0) {
      EXPECT_GT(r.n_past, 0);
      EXPECT_LE(r.n_past, 10);
    } else {
      EXPECT_EQ(r.n_past, 0);
    }
    EXPECT_EQ(mem.seq_pos_max(0), 15);
    EXPECT_EQ(mem.get_base()->seq_pos_max(0), 15);
    mem.check_invariants();
  }
}

// Generation into a full slot: with swa_full the server's context shift moves
// both children; without it the memory refuses the shift and the slot stops.
TEST(EngineSimIswa, ContextShiftOnlyWithSwaFull) {
  const shift_fn fn = rope_shift_fn(spec());
  for (const bool swa_full : {true, false}) {
    SCOPED_TRACE(swa_full ? "swa_full" : "small swa");
    kv_cache_iswa mem(spec(), params(swa_full, 32, 1));
    testkit::engine_config ec = engine(0);
    ec.n_slots = 1;
    ec.n_ctx_slot = 32;
    ec.ctx_shift = true;
    ec.n_keep = 4;
    testkit::engine_sim eng(mem, ec, &fn);
    ASSERT_TRUE(eng.process_prompt(ids(20), 0).ok);
    int ret = 0;
    for (int32_t i = 0; i < 20 && ret == 0; ++i) {
      ret = eng.generate(0, 900 + i);
    }
    if (swa_full) {
      EXPECT_EQ(ret, 0);
      EXPECT_GT(eng.n_ctx_shifts(), 0u);
    } else {
      EXPECT_EQ(ret, testkit::engine_sim::ret_ctx_full);
      EXPECT_EQ(eng.n_ctx_shifts(), 0u);
    }
    mem.check_invariants();
  }
}

// A failing computation rolls the ubatch back in both children (S-48 (5));
// the engine re-processes when the window was lost.
TEST(EngineSimIswa, FailedUbatchIsRolledBack) {
  kv_cache_iswa mem(spec(), params(false, 64, 1));
  testkit::engine_config ec = engine(0);
  ec.n_slots = 1;
  testkit::engine_sim eng(mem, ec);
  ASSERT_TRUE(eng.process_prompt(ids(12), 0).ok);
  uint32_t n_ub = 0;
  eng.set_compute([&](memory_context_i&, const ubatch&) { return ++n_ub != 2; });
  EXPECT_EQ(eng.decode(0, 12, 16, true), -3);
  EXPECT_TRUE(eng.last_rollback_refused().empty());
  EXPECT_EQ(mem.get_base()->seq_pos_max(0), 19);  // the first ubatch (12..19) stays
  EXPECT_EQ(mem.seq_pos_max(0), 19);
  mem.check_invariants();
}

}  // namespace
}  // namespace babe::kv::test
