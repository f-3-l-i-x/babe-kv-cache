// G-17 identical prompt (docs/plan.md 13.3), the `kv` part: the prompt equals
// the slot content (21 tokens); policies::prompt_cache_reuse keeps n_past =
// 20, exactly one token is recomputed, and the result equals a fresh run.
// The kv_iswa part is in g16_g17_iswa_test.cpp, the recurrent part in
// g17_recurrent_test.cpp; the hybrid part follows with M10. The golden state files that share the id G-17
// are in g17_state_test.cpp (docs/semantics.md S-46) and
// g17_state_iswa_test.cpp.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/prompt_cache.hpp>
#include <babe_kv_ref/toy_transformer.hpp>
#include <babe_kv_testkit/engine_sim.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace babe::kv::test {
namespace {

std::vector<int32_t> slot_tokens() {
  std::vector<int32_t> v(21);
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = static_cast<int32_t>((i * 11 + 5) % 64);
  }
  return v;
}

memory_params params(dtype t) {
  memory_params p;
  p.kv_size = 64;
  p.type_k = t;
  p.type_v = t;
  p.n_ubatch = 32;
  return p;
}

ref::toy_decode_result run(const ref::toy_transformer& m, memory_i& mem, batch_allocr& balloc,
                           const std::vector<int32_t>& toks, size_t from) {
  std::vector<ref::toy_token> batch;
  for (size_t i = from; i < toks.size(); ++i) {
    batch.push_back({toks[i], static_cast<pos_t>(i), {0}, true});
  }
  ref::toy_run_options opt;
  opt.n_ubatch = 32;
  return m.decode(mem, balloc, batch, opt);
}

class G17Prompt : public ::testing::TestWithParam<dtype> {};

TEST_P(G17Prompt, KvKeepsTwentyTokensAndEqualsAFreshRun) {
  ref::toy_config tc;
  tc.n_layer = 2;
  tc.seed = 17;
  const ref::toy_transformer m(tc);
  const std::vector<int32_t> slot = slot_tokens();
  kv_cache kv(m.spec(), params(GetParam()));
  batch_allocr balloc;
  ASSERT_EQ(run(m, kv, balloc, slot, 0).status, memory_status::success);

  const pos_t n_past = policies::prompt_cache_reuse(kv, 0, slot, slot);
  EXPECT_EQ(n_past, 20);
  EXPECT_EQ(kv.seq_pos_max(0), 19);
  EXPECT_EQ(kv.cells(0).get_used(), 20u);
  const ref::toy_decode_result again = run(m, kv, balloc, slot, static_cast<size_t>(n_past));
  ASSERT_EQ(again.status, memory_status::success);
  ASSERT_EQ(again.out.size(), 1u);  // exactly one token is recomputed

  kv_cache fresh(m.spec(), params(GetParam()));
  batch_allocr b2;
  const ref::toy_decode_result f = run(m, fresh, b2, slot, 0);
  ASSERT_EQ(f.status, memory_status::success);
  EXPECT_EQ(again.out[0], f.out[20]);  // same cells, same order: bit-identical
  const auto full = m.forward_full(slot);
  float err = 0.0f;
  for (size_t j = 0; j < full[20].size(); ++j) {
    err = std::fmax(err, std::fabs(again.out[0][j] - full[20][j]));
  }
  EXPECT_LE(err, GetParam() == dtype::f32 ? 1e-5f : (GetParam() == dtype::f16 ? 3e-3f : 7.5e-2f));
}

INSTANTIATE_TEST_SUITE_P(AllTypes, G17Prompt,
                         ::testing::Values(dtype::f32, dtype::f16, dtype::q8_0),
                         [](const auto& tp) { return std::string(traits(tp.param).name); });

TEST(G17PromptEngine, IdenticalPromptRecomputesOneToken) {
  kv_cache kv(model_memory_spec::transformer(2, 2, 32), params(dtype::f16));
  testkit::engine_config ec;
  ec.n_slots = 1;
  ec.n_ctx_slot = 64;
  ec.n_batch = 32;
  ec.n_ubatch = 32;
  testkit::engine_sim eng(kv, ec);
  const std::vector<int32_t> slot = slot_tokens();
  ASSERT_TRUE(eng.process_prompt(slot, 0).ok);
  eng.release(0);
  const testkit::prompt_result r = eng.process_prompt(slot);
  ASSERT_TRUE(r.ok) << r.error;
  EXPECT_EQ(r.n_past, 20);
  EXPECT_FALSE(r.from_checkpoint);
  ASSERT_EQ(r.attempts.size(), 1u);
  EXPECT_EQ(r.attempts[0].off, 20u);
  EXPECT_EQ(r.attempts[0].n_tokens, 1u);
  EXPECT_EQ(kv.seq_pos_max(0), 20);
}

}  // namespace
}  // namespace babe::kv::test
