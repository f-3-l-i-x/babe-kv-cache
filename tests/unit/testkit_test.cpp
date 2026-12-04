// Unit tests of the testkit (docs/plan.md 13.1): the shadow model against
// hand-computed expectations of the documented semantics, the runner, the
// generator, ddmin and the reproducer printer, the poison allocator and the
// slot selection of engine_sim.
#include <gtest/gtest.h>

#include <babe_kv/buffer.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv_testkit/engine_sim.hpp>
#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/op_generator.hpp>
#include <babe_kv_testkit/poison_allocator.hpp>
#include <babe_kv_testkit/shadow_model.hpp>
#include <babe_kv_testkit/shrinker.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace tk = babe::kv::testkit;
namespace bk = babe::kv;

namespace {

tk::op run_of(bk::seq_id_t s, bk::pos_t p0, uint32_t n) {
  std::vector<tk::token> toks;
  for (uint32_t i = 0; i < n; ++i) {
    toks.push_back(tk::token{p0 + static_cast<bk::pos_t>(i), {s}, i + 1 == n});
  }
  return tk::op::decode(toks);
}

tk::kv_case_config unified(uint32_t kv_size, uint32_t n_seq) {
  tk::kv_case_config c;
  c.kv_size = kv_size;
  c.n_seq_max = n_seq;
  c.unified = true;
  c.n_ubatch = 8;
  return c;
}

// ---------------------------------------------------------------------------
// shadow model: hand-computed expectations

TEST(ShadowKv, SeqCpSharesAndOverwritesAndHeadRules) {
  tk::shadow_kv m(unified(8, 2));
  tk::apply_to_model(m, run_of(0, 0, 4));  // cells 0..3, head 4
  EXPECT_EQ(m.head(0), 4u);
  tk::apply_to_model(m, run_of(1, 0, 2));  // seq 1: cells 4, 5
  EXPECT_EQ(m.used(0), 6u);
  // S-19: seq_cp first removes dst's range, then shares src's cells
  EXPECT_EQ(m.seq_cp(0, 1, -1, -1), bk::errc::ok);
  EXPECT_EQ(m.used(0), 4u);
  EXPECT_EQ(m.positions(1), (std::vector<bk::pos_t>{0, 1, 2, 3}));
  EXPECT_EQ(m.head(0), 4u);  // the head jumps back from 6 to the freed cell 4
  EXPECT_EQ(m.cell(0, 2).seqs, (std::vector<bk::seq_id_t>{0, 1}));
  // removing one owner frees nothing; removing the other frees and moves the head back
  EXPECT_EQ(m.seq_rm(0, 2, -1), bk::errc::ok);
  EXPECT_EQ(m.used(0), 4u);
  EXPECT_EQ(m.seq_rm(1, 2, -1), bk::errc::ok);
  EXPECT_EQ(m.used(0), 2u);
  EXPECT_EQ(m.head(0), 2u);
  // S-21: seq_add on a shared cell is rejected without change
  EXPECT_EQ(m.check_seq_op(tk::op::add(0, 0, 1, 5)), bk::errc::unsupported);
  EXPECT_EQ(m.seq_add(0, 0, 1, 5), bk::errc::unsupported);
  EXPECT_FALSE(m.pending_shift());
  // seq_div leaves the head, seq_add resets it (S-27)
  tk::apply_to_model(m, run_of(0, 2, 2));  // cells 2, 3
  EXPECT_EQ(m.head(0), 4u);
  EXPECT_EQ(m.seq_div(0, 2, -1, 2), bk::errc::ok);  // positions 2, 3 -> 1, 1
  EXPECT_EQ(m.head(0), 4u);
  EXPECT_TRUE(m.pending_shift());
  EXPECT_EQ(m.cell(0, 3).shift, -2);       // new - old (S-08)
  EXPECT_EQ(m.seq_keep(0), bk::errc::ok);  // cells 0, 1 lose seq 1, nothing is freed
  EXPECT_EQ(m.head(0), 4u);
  EXPECT_EQ(m.seq_add(0, 1, -1, 1), bk::errc::ok);
  EXPECT_EQ(m.head(0), 0u);  // nothing freed -> 0
}

TEST(ShadowKv, SeqKeepActsOnTheStreamOfTheSequence) {
  tk::kv_case_config c = unified(4, 2);
  c.unified = false;
  tk::shadow_kv m(c);
  tk::apply_to_model(m, run_of(0, 0, 2));
  tk::apply_to_model(m, run_of(1, 0, 3));
  EXPECT_EQ(m.seq_keep(0), bk::errc::ok);
  EXPECT_EQ(m.used(1), 3u);
  // partial copies across streams are unsupported (S-20)
  EXPECT_EQ(m.seq_cp(1, 0, 1, -1), bk::errc::unsupported);
  EXPECT_EQ(m.seq_cp(1, 0, -1, -1), bk::errc::ok);
  EXPECT_EQ(m.positions(0), (std::vector<bk::pos_t>{0, 1, 2}));
  EXPECT_EQ(m.head(0), m.head(1));
}

TEST(ShadowKv, SwaReuseEvictsAndPurgesOlderPositions) {
  tk::kv_case_config c = unified(4, 1);
  c.swa = bk::swa_type::standard;
  c.n_swa = 1;  // only the token itself is visible: every older cell is reusable
  tk::shadow_kv m(c);
  tk::apply_to_model(m, run_of(0, 0, 4));      // cells 0..3 = p0..p3, head 4
  EXPECT_EQ(m.seq_rm(0, 1, 2), bk::errc::ok);  // frees cell 1, head 1
  EXPECT_EQ(m.head(0), 1u);
  const tk::shadow_decode_plan plan = m.plan_decode(run_of(0, 4, 2));
  ASSERT_EQ(plan.status, bk::memory_status::success);
  ASSERT_EQ(plan.slots.size(), 1u);
  EXPECT_EQ(plan.slots[0].idxs[0], (std::vector<uint32_t>{1, 2}));  // empty cell 1, reused 2
  m.apply_ubatch(plan.slots[0], plan.ubatches[0]);
  // evicting p2 purges every older position of the sequence (I7): p0 in cell 0
  EXPECT_TRUE(m.cell(0, 0).empty());
  EXPECT_EQ(m.cell(0, 1).pos, 4);
  EXPECT_EQ(m.cell(0, 2).pos, 5);
  EXPECT_EQ(m.cell(0, 3).pos, 3);
  EXPECT_EQ(m.head(0), 3u);
}

TEST(ShadowKv, RingSearchRestartsBelowTheHeadAndBlocksDoNotWrap) {
  tk::kv_case_config c = unified(8, 2);
  c.require_contiguous = true;
  tk::shadow_kv m(c);
  tk::apply_to_model(m, run_of(0, 0, 8));
  EXPECT_EQ(m.seq_rm(0, 2, 4), bk::errc::ok);   // free 2, 3 -> head 2
  tk::apply_to_model(m, run_of(1, 0, 1));       // cell 2, head 3
  EXPECT_EQ(m.seq_rm(0, 6, -1), bk::errc::ok);  // free 6, 7 (above the head)
  // a block of 2: cell 3 alone is too small, 6-7 fits
  tk::shadow_decode_plan plan = m.plan_decode(run_of(1, 1, 2));
  ASSERT_EQ(plan.status, bk::memory_status::success);
  EXPECT_EQ(plan.slots[0].idxs[0], (std::vector<uint32_t>{6, 7}));
  m.apply_ubatch(plan.slots[0], plan.ubatches[0]);
  EXPECT_EQ(m.head(0), 8u);
  // a block of 2 does not fit anywhere (only cell 3 is free)
  plan = m.plan_decode(run_of(1, 3, 2));
  EXPECT_EQ(plan.status, bk::memory_status::failed_prepare);
  // a single token wraps from the head (8) to cell 3
  plan = m.plan_decode(run_of(1, 3, 1));
  ASSERT_EQ(plan.status, bk::memory_status::success);
  EXPECT_EQ(plan.slots[0].idxs[0], (std::vector<uint32_t>{3}));
}

TEST(ShadowKv, BatchValidationAndPendingShift) {
  tk::shadow_kv m(unified(8, 2));
  tk::apply_to_model(m, run_of(0, 0, 3));
  EXPECT_EQ(m.plan_decode(run_of(0, 4, 1)).error, bk::errc::invalid_batch);  // gap
  EXPECT_EQ(m.plan_decode(run_of(0, 3, 1)).error, bk::errc::ok);
  EXPECT_EQ(m.plan_decode(run_of(1, 7, 1)).error, bk::errc::ok);  // empty: anywhere
  // coupled sequences must be in sync
  EXPECT_EQ(m.plan_decode(tk::op::decode({{3, {0, 1}}})).error, bk::errc::invalid_batch);
  EXPECT_EQ(m.plan_decode(run_of(0, 3, 1).with_n_ubatch(9)).error, bk::errc::invalid_arg);
  EXPECT_EQ(m.seq_add(0, 1, -1, 2), bk::errc::ok);
  EXPECT_EQ(m.plan_decode(run_of(0, 5, 1)).status, bk::memory_status::failed_prepare);  // V5
  EXPECT_EQ(m.init_update_status(false), bk::memory_status::failed_compute);  // RoPE needs fn
  EXPECT_EQ(m.init_update_status(true), bk::memory_status::success);
  m.apply_update();
  EXPECT_EQ(m.plan_decode(run_of(0, 5, 1)).status, bk::memory_status::success);
}

// ---------------------------------------------------------------------------
// runner, generator, shrinker

TEST(KvRunner, HandWrittenCasePasses) {
  tk::kv_case_config c = unified(8, 3);
  const std::vector<tk::op> ops = {
      run_of(0, 0, 5),
      tk::op::cp(0, 1, -1, -1),
      tk::op::decode({{5, {0, 1}}, {6, {0, 1}, true}}),
      tk::op::rm(1, 3, -1),
      tk::op::add(0, 0, -1, -2),  // shared cells -> unsupported
      tk::op::keep(0),
      tk::op::add(0, 4, -1, -2),  // merges positions 4..6 into 2..4 (S-24)
      run_of(0, 5, 1),            // blocked by the pending shift (V5)
      tk::op::update_op(true, true),
      run_of(0, 5, 1),
      tk::op::rm(-1, -1, -1),
  };
  const tk::run_result r = tk::run_kv_case(c, ops);
  EXPECT_TRUE(r.ok) << r.op_index << " [" << r.check << "] " << r.message;
  EXPECT_EQ(r.stats.blocked_by_shift, 1u);
  EXPECT_EQ(r.stats.unsupported, 1u);
  EXPECT_EQ(r.stats.updates_applied, 1u);
}

TEST(KvRunner, OracleFaultIsReported) {
  tk::run_options opt;
  opt.fault = tk::shadow_fault::no_head_jump_back;
  const std::vector<tk::op> ops = {run_of(0, 0, 4), tk::op::rm(0, 1, -1), run_of(0, 1, 1)};
  const tk::run_result r = tk::run_kv_case(unified(8, 1), ops, opt);
  EXPECT_FALSE(r.ok);
  EXPECT_EQ(r.op_index, 1u);
  EXPECT_EQ(r.check, "state");
}

TEST(OpGenerator, DeterministicPerSeed) {
  tk::rng r(7);
  const tk::kv_case_config c = tk::random_config(r, tk::config_space{});
  tk::gen_options opt;
  opt.n_ops = 50;
  const auto a = tk::generate_ops(c, 42, opt);
  const auto b = tk::generate_ops(c, 42, opt);
  const auto d = tk::generate_ops(c, 43, opt);
  EXPECT_EQ(a.size(), 50u);
  EXPECT_EQ(a, b);
  EXPECT_NE(a, d);
}

TEST(Shrinker, DdminFindsAOneMinimalSubset) {
  std::vector<int> items(100);
  std::iota(items.begin(), items.end(), 0);
  const std::function<bool(const std::vector<int>&)> fails = [](const std::vector<int>& v) {
    bool a = false;
    bool b = false;
    for (const int x : v) {
      a = a || x == 13;
      b = b || x == 57;
    }
    return a && b;
  };
  tk::shrink_budget budget;
  EXPECT_EQ(tk::ddmin(items, fails, budget), (std::vector<int>{13, 57}));
  EXPECT_GT(budget.tests, 0u);
  EXPECT_LT(budget.tests, 200u);
}

TEST(Shrinker, ShrinksAFaultToAReproducer) {
  tk::run_options opt;
  opt.fault = tk::shadow_fault::seq_cp_no_rm;
  std::vector<tk::op> ops = {run_of(1, 0, 3), run_of(0, 0, 2),          tk::op::keep(1),
                             run_of(0, 2, 2), tk::op::cp(0, 1, -1, -1), run_of(0, 4, 1)};
  const tk::kv_case_config c = unified(8, 2);
  const tk::run_result r = tk::run_kv_case(c, ops, opt);
  ASSERT_FALSE(r.ok);
  const tk::shrink_result s = tk::shrink_kv_case(c, ops, r, opt);
  EXPECT_FALSE(s.result.ok);
  EXPECT_EQ(s.result.check, r.check);
  EXPECT_LE(s.ops.size(), 3u);
}

// The printer emits exactly the code of the test below (which therefore
// compiles and runs).
TEST(Shrinker, ReproducerPrintsCompilableCode) {
  tk::kv_case_config cfg = unified(8, 2);
  cfg.swa = bk::swa_type::chunked;
  cfg.n_swa = 3;
  const std::vector<tk::op> ops = {
      tk::op::decode({{0, {0, 1}}, {1, {0, 1}, true}}).with_n_ubatch(1).with_n_apply(1),
      tk::op::rm(1, 1, -1),
      tk::op::update_op(false, true),
  };
  const std::string want = R"(// note
TEST(KvPropertyRepro, Example) {
  namespace tk = babe::kv::testkit;
  babe::kv::testkit::kv_case_config cfg;
  cfg.kv_size = 8;
  cfg.n_seq_max = 2;
  cfg.unified = true;
  cfg.n_ubatch = 8;
  cfg.swa = babe::kv::swa_type::chunked;
  cfg.n_swa = 3;
  cfg.require_contiguous = false;
  cfg.rope = true;
  cfg.n_layer = 1;
  cfg.n_kv_pad = 1;
  cfg.type_k = babe::kv::dtype::f32;
  cfg.type_v = babe::kv::dtype::f32;
  cfg.v_trans = false;
  cfg.head_dim = 4;
  const std::vector<tk::op> ops = {
      tk::op::decode({{0, {0, 1}}, {1, {0, 1}, true}}).with_n_ubatch(1).with_n_apply(1),
      tk::op::rm(1, 1, -1),
      tk::op::update_op(false, true),
  };
  const tk::run_result r = tk::run_kv_case(cfg, ops);
  EXPECT_TRUE(r.ok) << "op " << r.op_index << " [" << r.check << "] " << r.message;
}
)";
  EXPECT_EQ(tk::kv_reproducer(cfg, ops, "Example", "note"), want);
}

// note
TEST(KvPropertyRepro, Example) {
  namespace tk = babe::kv::testkit;
  babe::kv::testkit::kv_case_config cfg;
  cfg.kv_size = 8;
  cfg.n_seq_max = 2;
  cfg.unified = true;
  cfg.n_ubatch = 8;
  cfg.swa = babe::kv::swa_type::chunked;
  cfg.n_swa = 3;
  cfg.require_contiguous = false;
  cfg.rope = true;
  cfg.n_layer = 1;
  cfg.n_kv_pad = 1;
  cfg.type_k = babe::kv::dtype::f32;
  cfg.type_v = babe::kv::dtype::f32;
  cfg.v_trans = false;
  cfg.head_dim = 4;
  const std::vector<tk::op> ops = {
      tk::op::decode({{0, {0, 1}}, {1, {0, 1}, true}}).with_n_ubatch(1).with_n_apply(1),
      tk::op::rm(1, 1, -1),
      tk::op::update_op(false, true),
  };
  const tk::run_result r = tk::run_kv_case(cfg, ops);
  EXPECT_TRUE(r.ok) << "op " << r.op_index << " [" << r.check << "] " << r.message;
}

TEST(TestkitEnv, HexAndDescription) {
  EXPECT_EQ(tk::hex(0xABCULL), "0xabc");
  EXPECT_NE(tk::env_description().find("BABE_KV_SEED="), std::string::npos);
  EXPECT_GE(tk::env_iters(), 1u);
}

// ---------------------------------------------------------------------------
// poison allocator

TEST(PoisonAllocator, FillsCountsAndInjectsOom) {
  tk::poison_allocator a;
  EXPECT_FALSE(a.returns_zeroed());
  void* p = a.allocate(1000, 64);
  EXPECT_EQ(tk::poison_allocator::count_fill(p, 1000, 0xFF), 1000u);
  EXPECT_EQ(tk::poison_allocator::count_nan_f32(static_cast<const float*>(p), 250), 250u);
  EXPECT_EQ(a.live_bytes(), 1000u);
  a.discard(p, 1000);
  EXPECT_EQ(tk::poison_allocator::count_fill(p, 1000, 0), 1000u);  // discard reads as zero
  a.release(p, 1000);
  EXPECT_EQ(a.live_bytes(), 0u);
  EXPECT_EQ(a.peak_bytes(), 1000u);

  a.fail_after(1);
  void* q = a.allocate(16, 64);
  try {
    (void)a.allocate(16, 64);
    ADD_FAILURE() << "no injected OOM";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::oom);
  }
  a.release(q, 16);
  a.reset_failures();
  a.fail_above(100);
  EXPECT_THROW((void)a.allocate(101, 64), bk::error);
  a.reset_failures();
  EXPECT_EQ(a.n_failed(), 2u);
  EXPECT_EQ(a.n_allocations(), a.n_releases());
}

TEST(PoisonAllocator, BufferHonoursReturnsZeroed) {
  tk::poison_allocator a;
  {
    const bk::buffer zeroed(4096, a);  // returns_zeroed() == false -> memset
    EXPECT_EQ(tk::poison_allocator::count_fill(zeroed.data(), zeroed.size(), 0), 4096u);
    const bk::buffer raw(4096, a, bk::buffer_init::as_allocated);  // poison stays
    EXPECT_EQ(tk::poison_allocator::count_fill(raw.data(), raw.size(), 0xFF), 4096u);
  }
  EXPECT_EQ(a.live_bytes(), 0u);
}

TEST(PoisonAllocator, KvCacheZeroesPoisonAndSurvivesOom) {
  tk::poison_allocator a;
  tk::kv_case_config c = unified(16, 2);
  c.n_layer = 2;
  bk::memory_params p = c.params();
  p.alloc = &a;
  {
    bk::kv_cache kv(c.spec(), p);
    for (const int32_t il : kv.layer_ids()) {
      for (const bk::tensor_view& t : {kv.k_tensor(il), kv.v_tensor(il)}) {
        const size_t bytes = static_cast<size_t>(t.ne[0] * t.ne[1] * t.ne[2]) * sizeof(float);
        EXPECT_EQ(tk::poison_allocator::count_fill(t.data, bytes, 0xFF), 0u) << il;
        EXPECT_EQ(tk::poison_allocator::count_nan_f32(static_cast<const float*>(t.data),
                                                      bytes / sizeof(float)),
                  0u);
      }
    }
    kv.clear(true);
    EXPECT_EQ(a.n_discards(), 1u);
  }
  EXPECT_EQ(a.live_bytes(), 0u);
  // allocation failure: error(oom), nothing leaked
  a.fail_after(0);
  try {
    bk::kv_cache kv(c.spec(), p);
    ADD_FAILURE() << "no OOM";
  } catch (const bk::error& e) {
    EXPECT_EQ(e.code(), bk::errc::oom);
  }
  EXPECT_EQ(a.live_bytes(), 0u);
  EXPECT_EQ(a.n_allocations(), a.n_releases());
}

// ---------------------------------------------------------------------------
// engine_sim

class EngineSimSlots : public ::testing::Test {
 protected:
  void SetUp() override {
    tk::kv_case_config c = unified(64, 3);
    c.n_ubatch = 16;
    c.rope = false;
    kv_ = std::make_unique<bk::kv_cache>(c.spec(), c.params());
    tk::engine_config ec;
    ec.n_slots = 3;
    ec.n_ctx_slot = 32;
    ec.n_batch = 16;
    ec.n_ubatch = 16;
    ec.unified = true;
    eng_ = std::make_unique<tk::engine_sim>(*kv_, ec);
  }
  void load(int slot, std::vector<int32_t> toks) {
    ASSERT_TRUE(eng_->process_prompt(toks, slot).ok);
    eng_->release(slot);
  }
  std::unique_ptr<bk::kv_cache> kv_;
  std::unique_ptr<tk::engine_sim> eng_;
};

TEST_F(EngineSimSlots, SimilarityIsStrictAndEmptySlotsComeFirst) {
  load(0, {1, 2, 3, 4});
  load(1, {1, 2, 9, 9});
  // lcp 2 of 10 = 0.2 for both: strict '>' keeps the first
  float sim = 0.0f;
  bool by_sim = false;
  const std::vector<int32_t> p = {1, 2, 5, 5, 5, 5, 5, 5, 5, 5};
  EXPECT_EQ(eng_->select_slot(p, &sim, &by_sim), 0);
  EXPECT_TRUE(by_sim);
  EXPECT_FLOAT_EQ(sim, 0.2f);
  // lcp 1 of 10 = 0.1 is not above the threshold: the empty slot 2 wins
  const std::vector<int32_t> q = {1, 7, 7, 7, 7, 7, 7, 7, 7, 7};
  EXPECT_EQ(eng_->select_slot(q, &sim, &by_sim), 2);
  EXPECT_FALSE(by_sim);
  // without an empty slot: the least recently used one
  load(2, {8});
  EXPECT_EQ(eng_->select_slot(q, &sim, &by_sim), 0);
  eng_->release(0);  // slot 0 becomes the most recent
  EXPECT_EQ(eng_->select_slot(q, &sim, &by_sim), 1);
}

TEST_F(EngineSimSlots, FullHitRecomputesTheLastToken) {
  load(0, {1, 2, 3, 4, 5});
  const std::vector<int32_t> same = {1, 2, 3, 4, 5};
  const tk::prompt_result r = eng_->process_prompt(same);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.slot, 0);
  EXPECT_EQ(r.n_past, 4);
  ASSERT_EQ(r.attempts.size(), 1u);
  EXPECT_EQ(r.attempts[0].n_tokens, 1u);
  EXPECT_EQ(kv_->seq_pos_max(0), 4);
  EXPECT_EQ(eng_->tokens(0), same);
}

// ---------------------------------------------------------------------------
// engine_sim through babe_kv_policies (rollback, context shift, checkpoints,
// chunk reuse)

class EngineSimPolicies : public ::testing::Test {
 protected:
  void make(const tk::engine_config& ec, bool with_fn = true) {
    bk::model_memory_spec spec = bk::model_memory_spec::transformer(2, 2, 4);
    spec.rope = bk::rope_spec{4, 0, 10000.0f, 1.0f};
    bk::memory_params p;
    p.kv_size = 64;
    p.n_seq_max = ec.n_slots;
    p.unified = true;
    p.n_ubatch = ec.n_ubatch;
    p.type_k = bk::dtype::f32;
    p.type_v = bk::dtype::f32;
    kv_ = std::make_unique<bk::kv_cache>(spec, p);
    fn_ = bk::rope_shift_fn(spec);
    eng_ = std::make_unique<tk::engine_sim>(*kv_, ec, with_fn ? &fn_ : nullptr);
  }
  static tk::engine_config config() {
    tk::engine_config ec;
    ec.n_slots = 2;
    ec.n_ctx_slot = 32;
    ec.n_batch = 8;
    ec.n_ubatch = 4;
    ec.unified = true;
    return ec;
  }
  static std::vector<int32_t> toks(int32_t first, size_t n) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), first);
    return v;
  }
  std::unique_ptr<bk::kv_cache> kv_;
  bk::shift_fn fn_;
  std::unique_ptr<tk::engine_sim> eng_;
};

// llama_context::decode: the failing ubatch is rolled back, earlier ubatches
// of the batch stay (policies::rollback_ubatch).
TEST_F(EngineSimPolicies, ComputeFailureRollsBackTheFailingUbatch) {
  make(config());
  int n_ub = 0;
  eng_->set_compute([&](bk::memory_context_i&, const bk::ubatch&) { return ++n_ub != 3; });
  EXPECT_EQ(eng_->decode(0, 0, 12, true), -3);
  EXPECT_EQ(kv_->seq_pos_max(0), 7);  // ubatches 0..3 and 4..7 stay
  EXPECT_TRUE(eng_->last_rollback_refused().empty());
  n_ub = 0;
  eng_->set_compute({});
  EXPECT_EQ(eng_->decode(0, 8, 4, true), 0);
  EXPECT_EQ(kv_->seq_pos_max(0), 11);
  kv_->check_invariants();
}

// The server's context shift when a generating slot is full: n_keep tokens
// stay, half of the rest is discarded, the K-shift is applied at once.
TEST_F(EngineSimPolicies, ContextShiftWhenTheSlotIsFull) {
  tk::engine_config ec = config();
  ec.ctx_shift = true;
  ec.n_keep = 4;
  make(ec);
  const std::vector<int32_t> prompt = toks(1, 20);
  ASSERT_TRUE(eng_->process_prompt(prompt, 0).ok);
  for (int32_t t = 0; t < 30; ++t) {
    ASSERT_EQ(eng_->generate(0, 100 + t), 0) << t;
    ASSERT_EQ(kv_->seq_pos_max(0) + 1, static_cast<bk::pos_t>(eng_->tokens(0).size()));
    ASSERT_LT(eng_->tokens(0).size(), 32u);
  }
  EXPECT_GE(eng_->n_ctx_shifts(), 1u);
  EXPECT_EQ(std::vector<int32_t>(eng_->tokens(0).begin(), eng_->tokens(0).begin() + 4), toks(1, 4));
  EXPECT_FALSE(kv_->has_pending_shift());
  EXPECT_EQ(kv_->cells(0).seq_n_cells(0), eng_->tokens(0).size());
  kv_->check_invariants();
}

TEST_F(EngineSimPolicies, FullSlotWithoutContextShiftStops) {
  make(config());
  ASSERT_TRUE(eng_->process_prompt(toks(1, 28), 0).ok);
  EXPECT_EQ(eng_->generate(0, 7), 0);
  EXPECT_EQ(eng_->generate(0, 8), 0);
  EXPECT_EQ(eng_->generate(0, 9), 0);
  EXPECT_EQ(eng_->generate(0, 10), tk::engine_sim::ret_ctx_full);  // 31 + 1 >= 32
  EXPECT_FALSE(eng_->processing(0));
  EXPECT_EQ(eng_->tokens(0).size(), 31u);
  EXPECT_EQ(eng_->n_ctx_shifts(), 0u);
}

// Checkpoints are taken before every n_batch round; when the live state of
// a slot cannot be kept, the newest usable one is restored.
TEST_F(EngineSimPolicies, CheckpointRestoresWhenTheLiveStateIsLost) {
  tk::engine_config ec = config();
  ec.n_ctx_checkpoints = 4;
  ec.checkpoint_min_step = 4;
  make(ec);
  const std::vector<int32_t> prompt = toks(1, 30);
  ASSERT_TRUE(eng_->process_prompt(prompt, 0).ok);
  eng_->release(0);
  // rounds of 8: before rounds 2, 3 and 4 the slot holds 0..7, 0..15, 0..23
  ASSERT_EQ(eng_->checkpoints().checkpoints(0).size(), 3u);
  EXPECT_EQ(eng_->checkpoints().checkpoints(0).back().pos_max, 23);
  ASSERT_TRUE(kv_->seq_rm(0, 5, -1));  // the live state is lost behind the engine's back
  const tk::prompt_result r = eng_->process_prompt(prompt);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.slot, 0);
  EXPECT_TRUE(r.from_checkpoint);
  EXPECT_EQ(r.n_past, 23);  // min(29, max(1, 23)): the checkpoint's last token again
  EXPECT_EQ(kv_->seq_pos_max(0), 29);
  EXPECT_EQ(eng_->tokens(0), prompt);
  kv_->check_invariants();
}

TEST_F(EngineSimPolicies, ChunkReuseMovesCachedTokens) {
  tk::engine_config ec = config();
  ec.n_cache_reuse = 4;
  make(ec);
  const std::vector<int32_t> a = toks(1, 6);
  const std::vector<int32_t> b = toks(50, 5);
  const std::vector<int32_t> c = toks(80, 10);
  std::vector<int32_t> cached = a;
  cached.insert(cached.end(), b.begin(), b.end());
  cached.insert(cached.end(), c.begin(), c.end());
  ASSERT_TRUE(eng_->process_prompt(cached, 0).ok);
  eng_->release(0);
  std::vector<int32_t> prompt = a;
  prompt.insert(prompt.end(), c.begin(), c.end());
  prompt.push_back(99);
  const tk::prompt_result r = eng_->process_prompt(prompt, 0);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.n_chunks, 1u);
  EXPECT_EQ(r.n_past, 16);
  EXPECT_EQ(kv_->seq_pos_max(0), 16);
  EXPECT_EQ(eng_->tokens(0), prompt);
  EXPECT_FALSE(kv_->has_pending_shift());
}

}  // namespace
