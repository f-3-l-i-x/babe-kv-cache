// G-16 iSWA prompt cache and the kv_iswa part of G-17 (identical prompt),
// docs/plan.md 13.3; docs/semantics.md S-58.
//
// G-16: n_swa 4 (standard), n_ubatch 8, kv_size 64, n_kv_pad 1, 2 full and 2
// SWA layers of 8 x 128, F16, 2 slots (one stream per slot). The SWA child
// has min(64, 4 + 8) = 12 cells. 60 tokens of slot 0 in one batch (ubatches of
// 8): the SWA child keeps exactly the last 12 positions, so seq_pos_min = 48
// (= 60 - 12). Derived from llama_kv_cache::find_slot / apply_ubatch at
// 32da68d (llama-verification.md part 2, A1-A3): every ubatch takes the
// first 8 cells in ring order from the head that are empty or masked for the
// next position (pos_max + 1) of their sequence, and the I7 purge removes
// everything up to the largest overwritten position; the ring then holds
// 48..59. (The same 48 results for ubatches of 1 or 5 tokens.) Hence
// seq_pos_min(swa) = 48 > first_visible(9) = 6 and can_reuse_prefix(.., 9) is
// false; with swa_full the SWA child holds all 60 positions and it is true.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv_ref/toy_transformer.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "batch_builder.hpp"

namespace babe::kv::test {
namespace {

// --- G-16 ----------------------------------------------------------------------

model_memory_spec g16_spec() {
  model_memory_spec s = model_memory_spec::transformer(4, 8, 128);
  s.arch = "g16";
  s.layers[1].kind = layer_kind::attn_swa;
  s.layers[3].kind = layer_kind::attn_swa;
  s.swa = swa_type::standard;
  s.n_swa = 4;
  return s;
}

memory_params g16_params(bool swa_full) {
  memory_params p;
  p.kv_size = 64;
  p.n_seq_max = 2;
  p.unified = false;
  p.n_ubatch = 8;
  p.n_kv_pad = 1;
  p.type_k = dtype::f16;
  p.type_v = dtype::f16;
  p.swa_full = swa_full;
  return p;
}

// one batch of n tokens of seq at p0.., every ubatch applied
void decode(kv_cache_iswa& mem, batch_allocr& balloc, seq_id_t seq, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(seq, p0, n, true);
  balloc.init(b.view(), &mem, mem.params().n_seq_max, false);
  memory_context_ptr ctx = mem.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
}

TEST(G16, SwaChildKeepsTheLastTwelvePositions) {
  kv_cache_iswa mem(g16_spec(), g16_params(false));
  ASSERT_EQ(mem.get_swa()->get_size(), 12u);
  ASSERT_EQ(mem.get_base()->get_size(), 64u);
  batch_allocr balloc;
  decode(mem, balloc, 0, 0, 60);
  // pinned from the verified llama.cpp rules (header comment)
  EXPECT_EQ(mem.seq_pos_min(0), 48);
  EXPECT_EQ(mem.seq_pos_max(0), 59);
  EXPECT_EQ(mem.get_base()->seq_pos_min(0), 0);  // the base child keeps everything
  EXPECT_EQ(mem.get_swa()->cells(0).get_used(), 12u);
  EXPECT_GT(mem.seq_pos_min(0), std::max(0, 9 - 4));  // the plan's statement
  EXPECT_FALSE(policies::can_reuse_prefix(mem, 0, 9));
  // seq_rm(0, 9, -1) formally succeeds (plan section 7), the window is gone
  EXPECT_TRUE(mem.seq_rm(0, 9, -1));
  EXPECT_EQ(mem.seq_pos_min(0), -1);
  EXPECT_EQ(mem.get_base()->seq_pos_max(0), 8);
  EXPECT_FALSE(policies::can_reuse_prefix(mem, 0, 9));
  // starting over without removing the sequence is refused: the composite
  // reports no position (the allocator accepts position 0), but the base
  // child still holds 0..8 (S-58)
  batch_builder b;
  b.add_run(0, 0, 3, true);
  balloc.init(b.view(), &mem, 2, false);
  try {
    (void)mem.init_batch(balloc, 8, false);
    ADD_FAILURE() << "init_batch accepted a batch behind the base child's positions";
  } catch (const error& e) {
    EXPECT_EQ(e.code(), errc::invalid_batch);
  }
  // slot 1 (its own stream) is untouched
  EXPECT_EQ(mem.seq_pos_max(1), -1);
  mem.check_invariants();
}

TEST(G16, SwaFullKeepsTheWindow) {
  kv_cache_iswa mem(g16_spec(), g16_params(true));
  ASSERT_EQ(mem.get_swa()->get_size(), 64u);
  EXPECT_TRUE(mem.get_can_shift());
  batch_allocr balloc;
  decode(mem, balloc, 0, 0, 60);
  EXPECT_EQ(mem.seq_pos_min(0), 0);
  EXPECT_TRUE(policies::can_reuse_prefix(mem, 0, 9));
  EXPECT_TRUE(mem.seq_rm(0, 9, -1));
  EXPECT_TRUE(policies::can_reuse_prefix(mem, 0, 9));
  decode(mem, balloc, 0, 9, 12);
  EXPECT_EQ(mem.seq_pos_max(0), 20);
  mem.check_invariants();
}

// prompt_cache_reuse on the G-16 state: without a checkpoint the prompt is
// re-processed (n_past 0); a checkpoint at pos 8 (window 5..8) is restored
// and the engine continues at min(9, max(pos_min + 1, 8)) = 8.
TEST(G16, PromptCacheReuseFallsBackToACheckpoint) {
  std::vector<int32_t> cached(60);
  for (size_t i = 0; i < cached.size(); ++i) {
    cached[i] = static_cast<int32_t>(i);
  }
  std::vector<int32_t> prompt(cached.begin(), cached.begin() + 9);
  prompt.insert(prompt.end(), {100, 101, 102, 103});  // 9 tokens shared (board: 9 of 21)
  {
    kv_cache_iswa mem(g16_spec(), g16_params(false));
    batch_allocr balloc;
    decode(mem, balloc, 0, 0, 60);
    const policies::reuse_result r =
        policies::prompt_cache_reuse(mem, 0, cached, prompt, nullptr, {});
    EXPECT_EQ(r.n_prefix, 9u);
    EXPECT_EQ(r.n_past, 0);
    EXPECT_TRUE(r.full_reprocess);
    EXPECT_EQ(mem.get_base()->seq_pos_max(0), -1);  // the base child is cleared as well
  }
  {
    kv_cache_iswa mem(g16_spec(), g16_params(false));
    batch_allocr balloc;
    policies::checkpoint_store ckpt(8, 0);
    decode(mem, balloc, 0, 0, 9);
    ASSERT_TRUE(ckpt.maybe_checkpoint(mem, 0, 8));
    ASSERT_EQ(ckpt.checkpoints(0).size(), 1u);
    EXPECT_EQ(ckpt.checkpoints(0)[0].flags, state_partial_only);  // the SWA section only
    decode(mem, balloc, 0, 9, 51);
    ASSERT_EQ(mem.seq_pos_min(0), 48);
    const policies::reuse_result r =
        policies::prompt_cache_reuse(mem, 0, cached, prompt, &ckpt, {});
    EXPECT_TRUE(r.from_checkpoint);
    EXPECT_EQ(r.n_past, 8);
    // restored window 5..7 (8 is re-evaluated), base truncated behind it
    EXPECT_EQ(mem.seq_pos_min(0), 5);
    EXPECT_EQ(mem.seq_pos_max(0), 7);
    EXPECT_EQ(mem.get_base()->seq_pos_min(0), 0);
    EXPECT_EQ(mem.get_base()->seq_pos_max(0), 7);
    EXPECT_TRUE(policies::can_reuse_prefix(mem, 0, 8));
    decode(mem, balloc, 0, 8, 5);
    EXPECT_EQ(mem.seq_pos_max(0), 12);
    mem.check_invariants();
  }
}

// --- G-17, kv_iswa ---------------------------------------------------------------

std::vector<int32_t> slot_tokens(size_t n = 21) {
  std::vector<int32_t> v(n);
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = static_cast<int32_t>((i * 11 + 5) % 64);
  }
  return v;
}

ref::toy_transformer g17_model() {
  ref::toy_config tc;
  tc.n_layer = 4;
  tc.seed = 17;
  tc.swa = swa_type::standard;
  tc.n_swa = 4;
  tc.swa_layers = {false, true, false, true};
  return ref::toy_transformer(tc);
}

memory_params g17_params(dtype t, bool swa_full) {
  memory_params p;
  p.kv_size = 64;
  p.type_k = t;
  p.type_v = t;
  p.n_ubatch = 8;  // SWA child: 4 + 8 = 12 cells without swa_full
  p.swa_full = swa_full;
  return p;
}

ref::toy_decode_result run(const ref::toy_transformer& m, memory_i& mem, batch_allocr& balloc,
                           const std::vector<int32_t>& toks, size_t from, size_t to) {
  std::vector<ref::toy_token> batch;
  for (size_t i = from; i < to; ++i) {
    batch.push_back({toks[i], static_cast<pos_t>(i), {0}, true});
  }
  ref::toy_run_options opt;
  opt.n_ubatch = 8;
  return m.decode(mem, balloc, batch, opt);
}

float tol(dtype t) {
  return t == dtype::f32 ? 1e-5f : (t == dtype::f16 ? 3e-3f : 7.5e-2f);
}

float diff(const std::vector<float>& a, const std::vector<float>& b) {
  float e = 0.0f;
  for (size_t j = 0; j < a.size(); ++j) {
    e = std::fmax(e, std::fabs(a[j] - b[j]));
  }
  return e;
}

class G17Iswa : public ::testing::TestWithParam<dtype> {};

// prompt = slot content: n_past = 20 with and without swa_full (the window of
// position 20 is 17..20, which the SWA child always holds), exactly one token
// is recomputed, the result equals a fresh run.
TEST_P(G17Iswa, IdenticalPromptKeepsTwentyTokens) {
  const ref::toy_transformer m = g17_model();
  const std::vector<int32_t> slot = slot_tokens();
  const auto full = m.forward_full(slot);
  for (const bool swa_full : {true, false}) {
    SCOPED_TRACE(swa_full ? "swa_full" : "small swa");
    kv_cache_iswa mem(m.spec(), g17_params(GetParam(), swa_full));
    batch_allocr balloc;
    ASSERT_EQ(run(m, mem, balloc, slot, 0, slot.size()).status, memory_status::success);
    EXPECT_EQ(mem.seq_pos_min(0), swa_full ? 0 : 9);  // 21 - 12
    const policies::reuse_result r = policies::prompt_cache_reuse(mem, 0, slot, slot, nullptr, {});
    EXPECT_EQ(r.n_past, 20);
    EXPECT_FALSE(r.from_checkpoint);
    EXPECT_FALSE(r.full_reprocess);
    EXPECT_EQ(mem.seq_pos_max(0), 19);
    const ref::toy_decode_result again = run(m, mem, balloc, slot, 20, 21);
    ASSERT_EQ(again.status, memory_status::success);
    ASSERT_EQ(again.out.size(), 1u);  // exactly one token is recomputed
    EXPECT_LE(diff(again.out[0], full[20]), tol(GetParam()));
  }
}

// The slot generated 30 more tokens after the prompt; the next request is the
// original prompt again. Without swa_full the SWA child holds only 39..50:
// the live state cannot be kept, the checkpoint taken at pos 15 (window
// 12..15) is restored and the engine continues at 15; with swa_full the live
// state is kept (n_past 20). Either way the result equals a fresh run.
TEST_P(G17Iswa, IdenticalPromptAfterGenerationUsesTheCheckpoint) {
  const ref::toy_transformer m = g17_model();
  const std::vector<int32_t> all = slot_tokens(51);
  const std::vector<int32_t> prompt(all.begin(), all.begin() + 21);
  const auto full = m.forward_full(prompt);
  for (const bool swa_full : {true, false}) {
    SCOPED_TRACE(swa_full ? "swa_full" : "small swa");
    kv_cache_iswa mem(m.spec(), g17_params(GetParam(), swa_full));
    batch_allocr balloc;
    policies::checkpoint_store ckpt(4, 0);
    ASSERT_EQ(run(m, mem, balloc, all, 0, 16).status, memory_status::success);
    ASSERT_TRUE(ckpt.maybe_checkpoint(mem, 0, 15));
    ASSERT_EQ(run(m, mem, balloc, all, 16, 21).status, memory_status::success);
    for (size_t i = 21; i < all.size(); ++i) {  // generation, one token at a time
      ASSERT_EQ(run(m, mem, balloc, all, i, i + 1).status, memory_status::success);
    }
    const policies::reuse_result r = policies::prompt_cache_reuse(mem, 0, all, prompt, &ckpt, {});
    EXPECT_EQ(r.n_prefix, 21u);
    EXPECT_EQ(r.from_checkpoint, !swa_full);
    EXPECT_EQ(r.n_past, swa_full ? 20 : 15);
    EXPECT_EQ(mem.seq_pos_max(0), r.n_past - 1);
    EXPECT_EQ(mem.get_base()->seq_pos_max(0), r.n_past - 1);
    const ref::toy_decode_result again =
        run(m, mem, balloc, prompt, static_cast<size_t>(r.n_past), prompt.size());
    ASSERT_EQ(again.status, memory_status::success);
    EXPECT_LE(diff(again.out.back(), full[20]), tol(GetParam()));
    mem.check_invariants();
  }
}

INSTANTIATE_TEST_SUITE_P(AllTypes, G17Iswa, ::testing::Values(dtype::f32, dtype::f16, dtype::q8_0),
                         [](const auto& tp) { return std::string(traits(tp.param).name); });

// The same flow through engine_sim (llama-server's slot logic with context
// checkpoints): the second identical request keeps 20 tokens and recomputes
// one.
TEST(G17IswaEngine, IdenticalPromptRecomputesOneToken) {
  for (const bool swa_full : {true, false}) {
    SCOPED_TRACE(swa_full ? "swa_full" : "small swa");
    const ref::toy_transformer m = g17_model();
    kv_cache_iswa mem(m.spec(), g17_params(dtype::f16, swa_full));
    testkit::engine_config ec;
    ec.n_slots = 1;
    ec.n_ctx_slot = 64;
    ec.n_batch = 8;
    ec.n_ubatch = 8;
    ec.n_ctx_checkpoints = 4;
    ec.checkpoint_min_step = 4;
    testkit::engine_sim eng(mem, ec);
    const std::vector<int32_t> slot = slot_tokens();
    ASSERT_TRUE(eng.process_prompt(slot, 0).ok);
    EXPECT_GT(eng.checkpoints().checkpoints(0).size(), 0u);
    eng.release(0);
    const testkit::prompt_result r = eng.process_prompt(slot);
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_EQ(r.n_past, 20);
    EXPECT_FALSE(r.from_checkpoint);
    ASSERT_EQ(r.attempts.size(), 1u);
    EXPECT_EQ(r.attempts[0].n_tokens, 1u);
    EXPECT_EQ(mem.seq_pos_max(0), 20);
  }
}

}  // namespace
}  // namespace babe::kv::test
