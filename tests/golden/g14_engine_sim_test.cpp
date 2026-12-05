// G-14 EngineSim (docs/plan.md 13.3): the board flow driven like llama-server
// (slot selection by prompt similarity, prompt reuse, n_batch rounds), the
// context limit with the server's error text, and n_batch halving when the
// cache has no room (llama-verification.md part 3, items 12 and 13).
//
// Base setup: 32 layers, 8 KV heads x 128, F16, n_kv_pad 1, 2 slots,
// non-unified, kv_size 4096 per stream, n_batch 2048, n_ubatch 512; the
// buffers come from the lazy mmap allocator.
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/sizing.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace babe::kv::testkit {
namespace {

std::vector<int32_t> ids(int32_t first, uint32_t n) {
  std::vector<int32_t> v(n);
  for (uint32_t i = 0; i < n; ++i) {
    v[i] = first + static_cast<int32_t>(i);
  }
  return v;
}

memory_params board_params(bool unified, bool contiguous = false) {
  memory_params p;
  p.kv_size = 4096;
  p.n_seq_max = 2;
  p.unified = unified;
  p.n_ubatch = 512;
  p.type_k = dtype::f16;
  p.type_v = dtype::f16;
  p.n_kv_pad = 1;
  p.require_contiguous = contiguous;
  p.alloc = &lazy_mmap_allocator();
  return p;
}

engine_config board_engine(bool unified) {
  engine_config c;
  c.n_slots = 2;
  c.n_ctx_slot = 4096;
  c.n_batch = 2048;
  c.n_ubatch = 512;
  c.unified = unified;
  return c;
}

class G14 : public ::testing::Test {
 protected:
  void SetUp() override {
    kv_ =
        std::make_unique<kv_cache>(model_memory_spec::transformer(32, 8, 128), board_params(false));
    eng_ = std::make_unique<engine_sim>(*kv_, board_engine(false));
    // history (G-05): slot 0 holds 60 tokens, slot 1 holds 30 tokens
    slot0_ = ids(1000, 60);
    ASSERT_TRUE(eng_->process_prompt(slot0_, 0).ok);
    eng_->release(0);
    ASSERT_TRUE(eng_->process_prompt(ids(2000, 30), 1).ok);
    eng_->release(1);
    ASSERT_EQ(kv_->seq_pos_max(0), 59);
    ASSERT_EQ(kv_->head(0), 60u);
  }
  std::unique_ptr<kv_cache> kv_;
  std::unique_ptr<engine_sim> eng_;
  std::vector<int32_t> slot0_;
};

TEST_F(G14, SlotChosenBySimilarityAndPrefixReused) {
  // prompt of 21 tokens sharing the first 9 with slot 0
  std::vector<int32_t> prompt(slot0_.begin(), slot0_.begin() + 9);
  for (const int32_t t : ids(5000, 12)) {
    prompt.push_back(t);
  }
  ASSERT_EQ(prompt.size(), 21u);
  float sim = 0.0f;
  bool by_sim = false;
  EXPECT_EQ(eng_->select_slot(prompt, &sim, &by_sim), 0);
  EXPECT_TRUE(by_sim);
  EXPECT_FLOAT_EQ(sim, 9.0f / 21.0f);
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(sim));
  EXPECT_STREQ(buf, "0.43");  // board value, above the threshold 0.1
  EXPECT_GT(sim, eng_->config().slot_prompt_similarity);

  const prompt_result r = eng_->process_prompt(prompt);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.slot, 0);
  EXPECT_TRUE(r.by_similarity);
  EXPECT_EQ(r.n_past, 9);
  ASSERT_EQ(r.attempts.size(), 1u);  // 12 tokens in one n_batch round
  EXPECT_EQ(r.attempts[0].off, 9u);
  EXPECT_EQ(r.attempts[0].n_tokens, 12u);
  EXPECT_EQ(r.attempts[0].ret, 0);
  // G-06 / G-07: seq_rm(0, 9, -1) kept cells 0..8, the prompt went to 9..20
  EXPECT_EQ(kv_->seq_pos_min(0), 0);
  EXPECT_EQ(kv_->seq_pos_max(0), 20);
  EXPECT_EQ(kv_->cells(0).get_used(), 21u);
  EXPECT_EQ(kv_->head(0), 21u);
  EXPECT_EQ(eng_->tokens(0), prompt);
  // slot 1 is untouched
  EXPECT_EQ(kv_->seq_pos_max(1), 29);
  EXPECT_EQ(kv_->cells(1).get_used(), 30u);
  // G-09: the first generated token goes to cell 21
  EXPECT_EQ(eng_->generate(0, 7), 0);
  EXPECT_EQ(kv_->head(0), 22u);
  kv_->check_invariants();
}

// The reuse goes through policies::prompt_cache_reuse: with the server's
// context checkpoints (32, spacing 8192) the board flow is unchanged, and a
// checkpoint of the 9 shared tokens is taken before the prefill round; when
// the live state is lost, the next prompt restores it.
TEST(G14Policies, BoardFlowWithServerCheckpoints) {
  kv_cache kv(model_memory_spec::transformer(32, 8, 128), board_params(false));
  engine_config ec = board_engine(false);
  ec.n_ctx_checkpoints = 32;
  ec.checkpoint_min_step = 8192;
  engine_sim eng(kv, ec);
  const std::vector<int32_t> slot0 = ids(1000, 60);
  ASSERT_TRUE(eng.process_prompt(slot0, 0).ok);
  eng.release(0);
  ASSERT_TRUE(eng.process_prompt(ids(2000, 30), 1).ok);
  eng.release(1);
  EXPECT_EQ(eng.checkpoints().size(), 0u);  // the slots were empty before their rounds
  std::vector<int32_t> prompt(slot0.begin(), slot0.begin() + 9);
  for (const int32_t t : ids(5000, 12)) {
    prompt.push_back(t);
  }
  const prompt_result r = eng.process_prompt(prompt);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.slot, 0);
  EXPECT_EQ(r.n_past, 9);
  EXPECT_FALSE(r.from_checkpoint);
  EXPECT_FALSE(r.full_reprocess);
  ASSERT_EQ(eng.checkpoints().checkpoints(0).size(), 1u);
  EXPECT_EQ(eng.checkpoints().checkpoints(0)[0].pos_max, 8);
  EXPECT_EQ(kv.seq_pos_max(0), 20);
  eng.release(0);
  // the live state of slot 0 is lost behind the engine's back
  ASSERT_TRUE(kv.seq_rm(0, 3, -1));
  const prompt_result again = eng.process_prompt(prompt);
  ASSERT_TRUE(again.ok) << again.error;
  EXPECT_EQ(again.slot, 0);
  EXPECT_TRUE(again.from_checkpoint);
  EXPECT_EQ(again.n_past, 8);  // min(20, max(0 + 1, 8)): token 8 is evaluated again
  EXPECT_EQ(kv.seq_pos_max(0), 20);
  EXPECT_EQ(eng.tokens(0), prompt);
  kv.check_invariants();
}

TEST_F(G14, PromptLongerThanTheContextIsRefused) {
  const std::vector<int32_t> prompt = ids(9000, 5000);
  const uint64_t calls = eng_->n_decode_calls();
  const prompt_result r = eng_->process_prompt(prompt);
  EXPECT_FALSE(r.ok);
  const std::string plan_text =
      "request (5000 tokens) exceeds the available context size (4096 tokens)";
  EXPECT_EQ(r.error.rfind(plan_text, 0), 0u) << r.error;
  EXPECT_EQ(r.error, plan_text + ", try increasing it");  // llama-server's full text
  EXPECT_EQ(r.slot, 0);  // no similar slot: the least recently used one (loaded first)
  EXPECT_FALSE(eng_->processing(r.slot));
  // nothing was decoded or removed
  EXPECT_EQ(eng_->n_decode_calls(), calls);
  EXPECT_EQ(kv_->seq_pos_max(0), 59);
  EXPECT_EQ(kv_->seq_pos_max(1), 29);
  // the limit is "n_tokens >= n_ctx": 4096 tokens are refused as well
  EXPECT_FALSE(eng_->process_prompt(ids(9000, 4096)).ok);
}

// A fragmented cache (require_contiguous, holes of 300 cells left by a busy
// slot): ubatches of 512 do not fit, so n_batch is halved until the ubatches
// fit into the holes, and restored after every successful round.
TEST(G14Halving, FragmentedCacheHalvesNBatchUntilItFits) {
  kv_cache kv(model_memory_spec::transformer(32, 8, 128), board_params(true, true));
  engine_sim eng(kv, board_engine(true));
  ASSERT_TRUE(eng.process_prompt(ids(1, 3600), 1).ok);  // slot 1 stays busy
  for (pos_t k = 0; k < 6; ++k) {
    ASSERT_TRUE(kv.seq_rm(1, k * 600, k * 600 + 300));  // holes [600k, 600k + 300)
  }
  const prompt_result r = eng.process_prompt(ids(50000, 1200), 0);
  ASSERT_TRUE(r.ok) << r.error;
  ASSERT_GE(r.attempts.size(), 4u);
  const uint32_t want_n_batch[4] = {2048, 1024, 512, 256};
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(r.attempts[i].n_batch, want_n_batch[i]) << i;
    EXPECT_EQ(r.attempts[i].ret, i < 3 ? 1 : 0) << i;
    EXPECT_EQ(r.attempts[i].cleared_slot, -1) << i;  // the other slot is busy
  }
  uint32_t halvings = 0;
  for (size_t i = 0; i + 1 < r.attempts.size(); ++i) {
    const decode_attempt& a = r.attempts[i];
    const decode_attempt& b = r.attempts[i + 1];
    if (a.ret == 0) {
      EXPECT_EQ(b.n_batch, 2048u) << i;  // restored after success
      EXPECT_EQ(b.off, a.off + a.n_tokens) << i;
    } else {
      EXPECT_EQ(b.n_batch, a.n_batch / 2) << i;  // halved, same offset
      EXPECT_EQ(b.off, a.off) << i;
      ++halvings;
    }
  }
  EXPECT_GE(halvings, 6u);
  EXPECT_EQ(r.attempts.back().ret, 0);
  EXPECT_EQ(kv.seq_pos_max(0), 1199);
  EXPECT_EQ(kv.cells(0).seq_n_cells(0), 1200u);
  kv.check_invariants();
}

// A cache filled by a busy slot: halving down to n_batch == 1 fails with the
// server's "Context size has been exceeded." and clears the processing slots.
TEST(G14Halving, FullCacheHalvesDownToOneAndFails) {
  kv_cache kv(model_memory_spec::transformer(32, 8, 128), board_params(true));
  engine_sim eng(kv, board_engine(true));
  ASSERT_TRUE(eng.process_prompt(ids(1, 4000), 1).ok);  // busy: 96 cells left
  const prompt_result r = eng.process_prompt(ids(50000, 200), 0);
  EXPECT_FALSE(r.ok);
  EXPECT_EQ(r.error, "Context size has been exceeded.");
  ASSERT_GE(r.attempts.size(), 2u);
  EXPECT_EQ(r.attempts.front().n_batch, 2048u);
  EXPECT_EQ(r.attempts.back().n_batch, 1u);
  EXPECT_EQ(r.attempts.back().ret, 1);
  // 64 + 32 tokens fitted on the way down before the cache was full
  uint32_t placed = 0;
  for (const decode_attempt& a : r.attempts) {
    placed += a.ret == 0 ? a.n_tokens : 0;
  }
  EXPECT_EQ(placed, 96u);
  // both processing slots were cleared (server: release + prompt_clear)
  EXPECT_EQ(kv.seq_pos_max(0), -1);
  EXPECT_EQ(kv.seq_pos_max(1), -1);
  EXPECT_TRUE(eng.tokens(0).empty());
  EXPECT_TRUE(eng.tokens(1).empty());
  kv.check_invariants();
}

// With a unified cache an idle slot is purged first; n_batch is not halved.
TEST(G14Halving, IdleSlotIsPurgedBeforeHalving) {
  kv_cache kv(model_memory_spec::transformer(32, 8, 128), board_params(true));
  engine_sim eng(kv, board_engine(true));
  ASSERT_TRUE(eng.process_prompt(ids(1, 4000), 1).ok);
  eng.release(1);  // idle
  const prompt_result r = eng.process_prompt(ids(50000, 200), 0);
  ASSERT_TRUE(r.ok) << r.error;
  ASSERT_EQ(r.attempts.size(), 2u);
  EXPECT_EQ(r.attempts[0].ret, 1);
  EXPECT_EQ(r.attempts[0].cleared_slot, 1);
  EXPECT_EQ(r.attempts[1].n_batch, 2048u);
  EXPECT_EQ(r.attempts[1].ret, 0);
  EXPECT_EQ(kv.seq_pos_max(1), -1);
  EXPECT_EQ(kv.seq_pos_max(0), 199);
}

// The defaults of llama-server (llama-verification.md part 1, 3.8 and part 3,
// item 15; semantics.md S-91): with the automatic n_parallel the server runs
// 4 slots on one unified KV stream of n_ctx (padded to 256) cells, each slot
// with the whole context. memory_params (unified = false, like
// llama_context) and engine_config (the board's 2 slots) do not default to
// it, so a server-like run sets it explicitly. Empty slots are taken first,
// then the slot with the most similar prompt; all slots share the stream.
TEST(G14ServerDefaults, FourSlotsShareOneUnifiedStream) {
  memory_params p = board_params(true);
  p.n_seq_max = 4;
  p.kv_size = policies::kv_size_from_n_ctx(4000, 4, true);  // 4000 -> 4096 cells
  ASSERT_EQ(p.kv_size, 4096u);
  kv_cache kv(model_memory_spec::transformer(32, 8, 128), p);
  engine_config ec = board_engine(true);
  ec.n_slots = 4;
  ec.n_ctx_slot = p.kv_size;
  engine_sim eng(kv, ec);
  EXPECT_EQ(kv.info().n_stream, 1u);
  for (int s = 0; s < 4; ++s) {
    const prompt_result r = eng.process_prompt(ids(1000 * (s + 1), 100));
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_EQ(r.slot, s);  // an empty slot first
    EXPECT_FALSE(r.by_similarity);
    eng.release(r.slot);
  }
  EXPECT_EQ(kv.cells(0).get_used(), 400u);
  // a prompt that continues slot 2's prompt goes to slot 2 by similarity
  std::vector<int32_t> prompt = ids(3000, 100);
  for (const int32_t t : ids(9000, 20)) {
    prompt.push_back(t);
  }
  const prompt_result r = eng.process_prompt(prompt);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.slot, 2);
  EXPECT_TRUE(r.by_similarity);
  EXPECT_EQ(r.n_past, 100);
  EXPECT_EQ(kv.seq_pos_max(2), 119);
  EXPECT_EQ(kv.cells(0).get_used(), 420u);
  kv.check_invariants();
}

}  // namespace
}  // namespace babe::kv::testkit
