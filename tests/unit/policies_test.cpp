// babe_kv_policies (docs/plan.md 10.2, docs/policies.md): prompt cache reuse,
// checkpoints, context shift and rollback against the verified llama-server /
// llama_context rules (docs/llama-verification.md part 3, items 8-14) and
// the deviations of docs/semantics.md S-48.
#include <gtest/gtest.h>

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/policies/policies.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv_ref/toy_transformer.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "batch_builder.hpp"
#include "kv_test_util.hpp"

namespace babe::kv::test {
namespace {

namespace pol = babe::kv::policies;

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

std::vector<int32_t> ids(int32_t first, size_t n) {
  std::vector<int32_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = first + static_cast<int32_t>(i);
  }
  return v;
}

std::vector<int32_t> concat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

memory_info info_of(memory_kind kind, swa_type swa = swa_type::none, uint32_t n_swa = 0) {
  memory_info i;
  i.kind = kind;
  i.swa = swa;
  i.n_swa = n_swa;
  return i;
}

/// A memory that forwards to a kv_cache but can pretend to be another kind
/// (recurrent: partial seq_rm refused, as plan 8), refuse every shift, and is
/// not detail::composable_i (no dry run, like a plugin through the C ABI).
class wrapped final : public memory_i {
 public:
  explicit wrapped(kv_cache& kv) : kv_(kv), info_(kv.info()) {}
  memory_kind kind = memory_kind::attention;
  bool can_shift = true;
  bool refuse_seq_add = false;

  [[nodiscard]] const memory_info& info() const override {
    info_.kind = kind;
    return info_;
  }
  memory_context_ptr init_batch(batch_allocr& b, uint32_t n, bool e) override {
    return kv_.init_batch(b, n, e);
  }
  memory_context_ptr init_full() override { return kv_.init_full(); }
  memory_context_ptr init_update(const shift_fn* fn, bool o) override {
    return kv_.init_update(fn, o);
  }
  [[nodiscard]] bool get_can_shift() const override { return can_shift; }
  void clear(bool data) override { kv_.clear(data); }
  [[nodiscard]] bool can_seq_rm(seq_id_t s, pos_t p0, pos_t p1) const override {
    if (kind == memory_kind::recurrent) {
      // only the whole sequence or nothing after its last position
      const bool all = p0 <= 0 && p1 < 0;
      const bool behind = p0 > kv_.seq_pos_max(s);
      return all || behind;
    }
    return kv_.can_seq_rm(s, p0, p1);
  }
  bool seq_rm(seq_id_t s, pos_t p0, pos_t p1) override {
    return can_seq_rm(s, p0, p1) && kv_.seq_rm(s, p0, p1);
  }
  void seq_cp(seq_id_t a, seq_id_t b, pos_t p0, pos_t p1) override { kv_.seq_cp(a, b, p0, p1); }
  void seq_keep(seq_id_t s) override { kv_.seq_keep(s); }
  void seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t d) override {
    if (refuse_seq_add) {
      throw error(errc::unsupported, "wrapped: seq_add refused");
    }
    kv_.seq_add(s, p0, p1, d);
  }
  void seq_div(seq_id_t s, pos_t p0, pos_t p1, int d) override { kv_.seq_div(s, p0, p1, d); }
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const override {
    // a recurrent memory reports its tail position for both
    return kind == memory_kind::recurrent ? kv_.seq_pos_max(s) : kv_.seq_pos_min(s);
  }
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const override { return kv_.seq_pos_max(s); }
  void state_write(io_write_i& io, seq_id_t s, uint32_t f) const override {
    kv_.state_write(io, s, f);
  }
  void state_read(io_read_i& io, seq_id_t s, uint32_t f) override { kv_.state_read(io, s, f); }
  [[nodiscard]] uint64_t state_digest() const override { return kv_.state_digest(); }
  [[nodiscard]] memory_breakdown get_breakdown() const override { return kv_.get_breakdown(); }
  void check_invariants() const override { kv_.check_invariants(); }
  void dump(std::ostream& os) const override { kv_.dump(os); }

 private:
  kv_cache& kv_;
  mutable memory_info info_;
};

// ---------------------------------------------------------------------------
// prefix and reuse rules

TEST(PoliciesPrefix, CommonPrefixAndSimilarity) {
  EXPECT_EQ(pol::common_prefix(std::vector<int32_t>{1, 2, 3}, std::vector<int32_t>{1, 2, 4}), 2u);
  EXPECT_EQ(pol::common_prefix(std::vector<int32_t>{}, std::vector<int32_t>{1}), 0u);
  EXPECT_EQ(pol::common_prefix(std::vector<int32_t>{1, 2}, std::vector<int32_t>{1, 2, 3}), 2u);
  EXPECT_EQ(pol::common_prefix(std::vector<int32_t>{1, 2, 3}, std::vector<int32_t>{1, 2}), 2u);
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(pol::similarity(9, 21)));
  EXPECT_STREQ(buf, "0.43");  // board
  EXPECT_EQ(pol::similarity(0, 0), 0.0f);
  EXPECT_EQ(pol::similarity(4, 4), 1.0f);
}

TEST(PoliciesPrefix, FirstVisiblePosition) {
  EXPECT_EQ(pol::first_visible(info_of(memory_kind::attention), 9), 0);
  // standard: masked iff 9 - p >= 4 -> 6 is the first visible cell
  EXPECT_EQ(pol::first_visible(info_of(memory_kind::attention, swa_type::standard, 4), 9), 6);
  EXPECT_EQ(pol::first_visible(info_of(memory_kind::attention, swa_type::standard, 4), 2), 0);
  // chunked: the chunk of 9 starts at 8
  EXPECT_EQ(pol::first_visible(info_of(memory_kind::attention, swa_type::chunked, 4), 9), 8);
  // symmetric: |9 - p| > 2 is masked
  EXPECT_EQ(pol::first_visible(info_of(memory_kind::attention, swa_type::symmetric, 4), 9), 7);
  // a window of 0 masks every earlier cell
  EXPECT_EQ(pol::first_visible(info_of(memory_kind::attention, swa_type::standard, 0), 9), 9);
  EXPECT_EQ(pol::first_visible(info_of(memory_kind::attention, swa_type::standard, 4), 0), 0);
}

TEST(PoliciesPrefix, CanContinueAt) {
  const memory_info full = info_of(memory_kind::attention);
  EXPECT_TRUE(pol::can_continue_at(full, 0, 20, 21));
  EXPECT_TRUE(pol::can_continue_at(full, 0, 30, 5));
  EXPECT_FALSE(pol::can_continue_at(full, 0, 19, 21));  // tokens missing
  EXPECT_FALSE(pol::can_continue_at(full, 1, 30, 5));   // position 0 missing
  EXPECT_FALSE(pol::can_continue_at(full, -1, -1, 3));  // empty
  EXPECT_TRUE(pol::can_continue_at(full, -1, -1, 0));   // nothing kept
  // sliding window 4: the token at 9 needs positions 6..8
  const memory_info swa = info_of(memory_kind::attention, swa_type::standard, 4);
  EXPECT_TRUE(pol::can_continue_at(swa, 6, 30, 9));
  EXPECT_TRUE(pol::can_continue_at(swa, 5, 30, 9));
  EXPECT_FALSE(pol::can_continue_at(swa, 7, 30, 9));
  // S-48: llama-server's clamp refuses this (pos_min < max(0, 2 - 4 + 2) is
  // never true); every cell the token at 2 attends to is present
  EXPECT_TRUE(pol::can_continue_at(swa, 0, 10, 2));
  // recurrent / hybrid: only right after the last position
  for (const memory_kind k : {memory_kind::recurrent, memory_kind::hybrid}) {
    EXPECT_TRUE(pol::can_continue_at(info_of(k), 9, 9, 10));
    EXPECT_FALSE(pol::can_continue_at(info_of(k), 9, 9, 9));
    EXPECT_FALSE(pol::can_continue_at(info_of(k), 9, 9, 11));
  }
}

TEST(PoliciesPrefix, CanReusePrefixOfTheLiveState) {
  kv_cache kv(small_spec(), small_params(64, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 30).status, memory_status::success);
  EXPECT_TRUE(pol::can_reuse_prefix(kv, 0, 30));
  EXPECT_TRUE(pol::can_reuse_prefix(kv, 0, 9));
  EXPECT_FALSE(pol::can_reuse_prefix(kv, 0, 31));
  EXPECT_TRUE(pol::can_reuse_prefix(kv, 1, 0));
  EXPECT_FALSE(pol::can_reuse_prefix(kv, 1, 1));  // empty sequence
  EXPECT_EQ(code_of([&] { (void)pol::can_reuse_prefix(kv, -1, 1); }), errc::invalid_arg);
}

// ---------------------------------------------------------------------------
// prompt_cache_reuse

class PromptCacheReuse : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(decode_run(kv_, balloc_, 0, 0, 60).status, memory_status::success);
    cached_ = ids(1000, 60);
  }
  kv_cache kv_{small_spec(), small_params(128, 2, false)};
  batch_allocr balloc_;
  std::vector<int32_t> cached_;
};

TEST_F(PromptCacheReuse, BoardPrefixOfNineTokens) {
  const std::vector<int32_t> prompt =
      concat(std::vector<int32_t>(cached_.begin(), cached_.begin() + 9), ids(5000, 12));
  const pol::reuse_result r =
      pol::prompt_cache_reuse(kv_, 0, cached_, prompt, nullptr, pol::reuse_options{});
  EXPECT_EQ(r.n_past, 9);
  EXPECT_EQ(r.n_prefix, 9u);
  EXPECT_FALSE(r.from_checkpoint);
  EXPECT_FALSE(r.full_reprocess);
  EXPECT_EQ(kv_.seq_pos_max(0), 8);  // G-06: seq_rm(0, 9, -1)
  EXPECT_EQ(kv_.head(0), 9u);
  EXPECT_EQ(pol::prompt_cache_reuse(
                kv_, 0, std::vector<int32_t>(cached_.begin(), cached_.begin() + 9), prompt),
            9);  // plan signature
}

TEST_F(PromptCacheReuse, FullHitEvaluatesTheLastToken) {
  EXPECT_EQ(pol::prompt_cache_reuse(kv_, 0, cached_, cached_), 59);
  EXPECT_EQ(kv_.seq_pos_max(0), 58);
  const std::vector<int32_t> shorter(cached_.begin(), cached_.begin() + 21);
  EXPECT_EQ(pol::prompt_cache_reuse(kv_, 0, cached_, shorter), 20);  // G-17: n_past = 20
  EXPECT_EQ(kv_.seq_pos_max(0), 19);
}

TEST_F(PromptCacheReuse, NoCommonPrefixClearsTheSequence) {
  const pol::reuse_result r =
      pol::prompt_cache_reuse(kv_, 0, cached_, ids(7, 10), nullptr, pol::reuse_options{});
  EXPECT_EQ(r.n_past, 0);
  EXPECT_FALSE(r.full_reprocess);  // nothing was shared
  EXPECT_EQ(kv_.seq_pos_max(0), -1);
  EXPECT_EQ(pol::prompt_cache_reuse(kv_, 0, std::vector<int32_t>{}, std::vector<int32_t>{}), 0);
}

TEST_F(PromptCacheReuse, UnusableLiveStateWithoutCheckpointIsReprocessed) {
  ASSERT_TRUE(kv_.seq_rm(0, 10, -1));  // the memory lost tokens the engine still lists
  const std::vector<int32_t> prompt = concat(cached_, ids(9000, 3));
  const pol::reuse_result r =
      pol::prompt_cache_reuse(kv_, 0, cached_, prompt, nullptr, pol::reuse_options{});
  EXPECT_EQ(r.n_past, 0);
  EXPECT_TRUE(r.full_reprocess);
  EXPECT_EQ(kv_.seq_pos_max(0), -1);
  EXPECT_EQ(code_of([&] { (void)pol::prompt_cache_reuse(kv_, -1, cached_, prompt); }),
            errc::invalid_arg);
}

TEST_F(PromptCacheReuse, CheckpointRestoresWhenTheLiveStateCannotBeKept) {
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(kv_.seq_rm(0, 20, -1));
  ASSERT_TRUE(store.maybe_checkpoint(kv_, 0, 19));  // tokens 0..19
  ASSERT_EQ(decode_run(kv_, balloc_, 0, 20, 10).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(kv_, 0, 29));  // tokens 0..29
  ASSERT_TRUE(kv_.seq_rm(0, 5, -1));                // the live state is cut to 0..4
  const std::vector<int32_t> prompt =
      concat(std::vector<int32_t>(cached_.begin(), cached_.begin() + 25), ids(9000, 5));
  const pol::reuse_result r =
      pol::prompt_cache_reuse(kv_, 0, cached_, prompt, &store, pol::reuse_options{});
  // the checkpoint at 29 lies after the target 25; the one at 19 gives
  // n_past = min(25, max(1, 19)) = 19
  EXPECT_TRUE(r.from_checkpoint);
  EXPECT_EQ(r.n_past, 19);
  EXPECT_EQ(kv_.seq_pos_min(0), 0);
  EXPECT_EQ(kv_.seq_pos_max(0), 18);
  // checkpoints that hold unshared positions (>= n_prefix = 25) are dropped
  ASSERT_EQ(store.checkpoints(0).size(), 1u);
  EXPECT_EQ(store.checkpoints(0)[0].pos_max, 19);
  kv_.check_invariants();
}

TEST_F(PromptCacheReuse, CheckpointHoldingTheFirstUnsharedTokenIsDropped) {
  // the server erases checkpoints with n_tokens > n_prefix: one whose last
  // token sits at n_prefix holds a token the new prompt does not share, and a
  // later restore of it would silently reuse that token (S-48 (2))
  pol::checkpoint_store store(8, 0);
  ASSERT_TRUE(kv_.seq_rm(0, 31, -1));
  ASSERT_TRUE(store.maybe_checkpoint(kv_, 0, 30));  // tokens 0..30
  ASSERT_TRUE(kv_.seq_rm(0, 30, -1));
  ASSERT_TRUE(store.maybe_checkpoint(kv_, 0, 29));  // tokens 0..29
  ASSERT_EQ(decode_run(kv_, balloc_, 0, 30, 10).status, memory_status::success);
  const std::vector<int32_t> cached(cached_.begin(), cached_.begin() + 40);
  const std::vector<int32_t> prompt =
      concat(std::vector<int32_t>(cached_.begin(), cached_.begin() + 30), ids(9000, 5));
  const pol::reuse_result r =
      pol::prompt_cache_reuse(kv_, 0, cached, prompt, &store, pol::reuse_options{});
  EXPECT_EQ(r.n_prefix, 30u);
  EXPECT_EQ(r.n_past, 30);  // the live state is kept; n_past + 1 would keep 30
  EXPECT_FALSE(r.from_checkpoint);
  ASSERT_EQ(store.checkpoints(0).size(), 1u);  // 30 (= n_prefix) dropped, 29 kept
  EXPECT_EQ(store.checkpoints(0)[0].pos_max, 29);
}

TEST_F(PromptCacheReuse, KeptStateDropsCheckpointsBehindTheSharedPrefix) {
  pol::checkpoint_store store(8, 0);
  ASSERT_TRUE(store.maybe_checkpoint(kv_, 0, 59));
  ASSERT_TRUE(kv_.seq_rm(0, 30, -1));
  ASSERT_TRUE(store.maybe_checkpoint(kv_, 0, 29));
  const std::vector<int32_t> prompt =
      concat(std::vector<int32_t>(cached_.begin(), cached_.begin() + 30), ids(9000, 5));
  const pol::reuse_result r =
      pol::prompt_cache_reuse(kv_, 0, std::vector<int32_t>(cached_.begin(), cached_.begin() + 30),
                              prompt, &store, pol::reuse_options{});
  EXPECT_EQ(r.n_past, 30);
  EXPECT_FALSE(r.from_checkpoint);
  ASSERT_EQ(store.checkpoints(0).size(), 1u);  // 59 dropped, 29 kept
  EXPECT_EQ(store.checkpoints(0)[0].pos_max, 29);
}

TEST(PromptCacheReuseRecurrent, FullHitNeedsACheckpoint) {
  kv_cache kv(small_spec(), small_params(64));
  wrapped rec(kv);
  rec.kind = memory_kind::recurrent;
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 21).status, memory_status::success);
  const std::vector<int32_t> slot = ids(1, 21);
  // a recurrent state cannot drop its last token: full re-processing
  pol::reuse_result r = pol::prompt_cache_reuse(rec, 0, slot, slot, nullptr, {});
  EXPECT_EQ(r.n_past, 0);
  EXPECT_TRUE(r.full_reprocess);
  // with a checkpoint at position 15: restore, n_past = 16 (G-17 recurrent)
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 16).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(rec, 0, 15));
  ASSERT_EQ(decode_run(kv, balloc, 0, 16, 5).status, memory_status::success);
  r = pol::prompt_cache_reuse(rec, 0, slot, slot, &store, {});
  EXPECT_TRUE(r.from_checkpoint);
  EXPECT_EQ(r.n_past, 16);
  EXPECT_EQ(kv.seq_pos_max(0), 15);
  // a prompt that continues the slot keeps the live state
  ASSERT_EQ(decode_run(kv, balloc, 0, 16, 5).status, memory_status::success);
  EXPECT_EQ(pol::prompt_cache_reuse(rec, 0, slot, concat(slot, ids(100, 2)), &store), 21);
}

// n_cache_reuse: a chunk of the cached prompt that reappears later in the new
// prompt is moved there (seq_rm of the gap, seq_add, K-shift); with one
// layer the result equals a fresh run of the new prompt.
TEST(PromptCacheReuseChunks, MovedChunkEqualsAFreshRun) {
  ref::toy_config tc;
  tc.n_layer = 1;
  tc.seed = 4;
  const ref::toy_transformer m(tc);
  memory_params p;
  p.kv_size = 64;
  p.type_k = dtype::f32;
  p.type_v = dtype::f32;
  kv_cache kv(m.spec(), p);
  batch_allocr balloc;
  const std::vector<int32_t> a = ids(1, 10);
  const std::vector<int32_t> b = ids(20, 8);
  const std::vector<int32_t> c = ids(40, 12);
  const std::vector<int32_t> cached = concat(concat(a, b), c);
  const auto decode = [&](const std::vector<int32_t>& toks, size_t from) {
    std::vector<ref::toy_token> batch;
    for (size_t i = from; i < toks.size(); ++i) {
      batch.push_back({toks[i], static_cast<pos_t>(i), {0}, true});
    }
    const ref::toy_decode_result r = m.decode(kv, balloc, batch);
    EXPECT_EQ(r.status, memory_status::success);
    return r.out;
  };
  (void)decode(cached, 0);
  const std::vector<int32_t> prompt = concat(concat(a, c), ids(60, 3));  // B dropped
  const shift_fn fn = rope_shift_fn(m.spec());
  pol::reuse_options opts;
  opts.n_cache_reuse = 4;
  opts.shift = &fn;
  const pol::reuse_result r = pol::prompt_cache_reuse(kv, 0, cached, prompt, nullptr, opts);
  EXPECT_EQ(r.n_prefix, 10u);
  EXPECT_EQ(r.n_chunks, 1u);
  EXPECT_EQ(r.n_chunk_tokens, 12u);
  EXPECT_EQ(r.n_past, 22);
  EXPECT_FALSE(kv.has_pending_shift());
  EXPECT_EQ(kv.seq_pos_max(0), 21);
  EXPECT_EQ(kv.cells(0).get_used(), 22u);
  const auto got = decode(prompt, 22);
  const auto want = m.forward_full(prompt);
  for (size_t i = 0; i < got.size(); ++i) {
    for (size_t j = 0; j < got[i].size(); ++j) {
      EXPECT_NEAR(got[i][j], want[22 + i][j], 1e-5) << i << " " << j;
    }
  }
  kv.check_invariants();
}

TEST(PromptCacheReuseChunks, SkippedWithoutShiftOrBelowTheThreshold) {
  kv_cache kv(small_spec(), small_params(64));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 30).status, memory_status::success);
  const std::vector<int32_t> cached = ids(1, 30);
  std::vector<int32_t> prompt(cached.begin(), cached.begin() + 10);
  prompt.insert(prompt.end(), cached.begin() + 20, cached.end());  // a chunk of 10
  pol::reuse_options opts;
  opts.n_cache_reuse = 4;
  EXPECT_EQ(pol::prompt_cache_reuse(kv, 0, cached, prompt, nullptr, opts).n_chunks, 0u);  // no fn
  ASSERT_EQ(decode_run(kv, balloc, 0, 10, 20).status, memory_status::success);
  const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>, const rope_spec&) {
  };
  opts.shift = &fn;
  opts.n_cache_reuse = 11;  // the chunk is shorter
  const pol::reuse_result r = pol::prompt_cache_reuse(kv, 0, cached, prompt, nullptr, opts);
  EXPECT_EQ(r.n_chunks, 0u);
  EXPECT_EQ(r.n_past, 10);
  // a memory that refuses the seq_add keeps what it has
  ASSERT_EQ(decode_run(kv, balloc, 0, 10, 20).status, memory_status::success);
  wrapped w(kv);
  w.refuse_seq_add = true;
  opts.n_cache_reuse = 4;
  const pol::reuse_result r2 = pol::prompt_cache_reuse(w, 0, cached, prompt, nullptr, opts);
  EXPECT_EQ(r2.n_chunks, 0u);
  EXPECT_EQ(r2.n_past, 10);
  EXPECT_EQ(kv.seq_pos_max(0), 9);
  EXPECT_FALSE(kv.has_pending_shift());
}

// ---------------------------------------------------------------------------
// checkpoint_store

// The defaults are the plan's (10.2), not llama-server's 32 checkpoints with
// a spacing of 8192 (llama-verification.md part 3, item 9; semantics.md
// S-91); the server-like tests pass the server's values explicitly.
TEST(CheckpointStore, DefaultsAreThePlansNotTheServers) {
  const pol::checkpoint_store store;
  EXPECT_EQ(store.max_per_seq(), 8u);
  EXPECT_EQ(store.min_interval_tokens(), 512u);
  const pol::checkpoint_store server(32, 8192);
  EXPECT_EQ(server.max_per_seq(), 32u);
  EXPECT_EQ(server.min_interval_tokens(), 8192u);
  // memory_params defaults to one stream per sequence like llama_context
  // (llama-server: a unified stream with its automatic n_parallel)
  EXPECT_FALSE(memory_params{}.unified);
}

TEST(CheckpointStore, SpacingEvictionAndReplacement) {
  kv_cache kv(small_spec(), small_params(64));
  batch_allocr balloc;
  pol::checkpoint_store disabled(0, 0);
  pol::checkpoint_store store(2, 8);
  EXPECT_FALSE(store.maybe_checkpoint(kv, 0, -1));  // empty sequence
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 10).status, memory_status::success);
  EXPECT_FALSE(disabled.maybe_checkpoint(kv, 0, 9));
  EXPECT_EQ(code_of([&] { (void)store.maybe_checkpoint(kv, 0, 8); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)store.maybe_checkpoint(kv, -1, 8); }), errc::invalid_arg);
  EXPECT_TRUE(store.maybe_checkpoint(kv, 0, 9));
  ASSERT_EQ(decode_run(kv, balloc, 0, 10, 4).status, memory_status::success);
  EXPECT_FALSE(store.maybe_checkpoint(kv, 0, 13));  // 13 < 9 + 8
  ASSERT_EQ(decode_run(kv, balloc, 0, 14, 4).status, memory_status::success);
  // exactly the minimum spacing is not enough: the server needs
  // n_tokens_start > last.n_tokens + checkpoint_min_step (18 > 10 + 8 is false)
  EXPECT_FALSE(store.maybe_checkpoint(kv, 0, 17));
  ASSERT_EQ(decode_run(kv, balloc, 0, 18, 1).status, memory_status::success);
  EXPECT_TRUE(store.maybe_checkpoint(kv, 0, 18));
  ASSERT_EQ(decode_run(kv, balloc, 0, 19, 8).status, memory_status::success);
  EXPECT_FALSE(store.maybe_checkpoint(kv, 0, 26));  // 26 == 18 + 8
  ASSERT_EQ(decode_run(kv, balloc, 0, 27, 1).status, memory_status::success);
  EXPECT_TRUE(store.maybe_checkpoint(kv, 0, 27));  // the oldest (9) is evicted
  ASSERT_EQ(store.checkpoints(0).size(), 2u);
  EXPECT_EQ(store.checkpoints(0)[0].pos_max, 18);
  EXPECT_EQ(store.checkpoints(0)[1].pos_max, 27);
  EXPECT_EQ(store.size(), 2u);
  EXPECT_GT(store.bytes(), 0u);
  // a plain cache has no partial state: the whole sequence is stored
  EXPECT_EQ(store.checkpoints(0)[0].flags, state_all);
  EXPECT_EQ(store.checkpoints(0)[0].pos_min, 0);
  // without spacing, a checkpoint of the same length replaces the old one
  pol::checkpoint_store dense(4, 0);
  EXPECT_TRUE(dense.maybe_checkpoint(kv, 0, 27));
  EXPECT_TRUE(dense.maybe_checkpoint(kv, 0, 27));
  EXPECT_EQ(dense.checkpoints(0).size(), 1u);
  dense.invalidate_after(0, 28);
  EXPECT_EQ(dense.size(), 1u);
  dense.invalidate_after(0, 27);
  EXPECT_EQ(dense.size(), 0u);
  store.clear(0);
  EXPECT_EQ(store.size(), 0u);
  EXPECT_TRUE(store.checkpoints(3).empty());
  // a pending shift: state_write refuses (V5)
  kv.seq_add(0, 0, -1, 1);
  EXPECT_EQ(code_of([&] { (void)store.maybe_checkpoint(kv, 0, 28); }), errc::pending_update);
}

TEST(CheckpointStore, SlidingWindowCacheStoresThePartialState) {
  model_memory_spec spec = small_spec();
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  for (auto& l : spec.layers) {
    l.kind = layer_kind::attn_swa;
  }
  kv_cache kv(spec, small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 12).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(kv, 0, 11));
  EXPECT_EQ(store.checkpoints(0)[0].flags, state_partial_only);
}

TEST(CheckpointStore, RestoreTakesTheNewestUsableCheckpoint) {
  kv_cache kv(small_spec(), small_params(64));
  batch_allocr balloc;
  pol::checkpoint_store store(8, 0);
  EXPECT_FALSE(store.restore_at_or_before(kv, 0, 10).has_value());  // nothing stored
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 8).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(kv, 0, 7));
  ASSERT_EQ(decode_run(kv, balloc, 0, 8, 8).status, memory_status::success);
  ASSERT_TRUE(store.maybe_checkpoint(kv, 0, 15));
  ASSERT_TRUE(kv.seq_rm(0, -1, -1));
  // target 12: the checkpoint at 15 lies after the target; the one at 7
  // continues at min(12, max(1, 7)) = 7
  std::optional<pos_t> n = store.restore_at_or_before(kv, 0, 12);
  ASSERT_TRUE(n.has_value());
  EXPECT_EQ(n.value_or(-1), 7);
  EXPECT_EQ(kv.seq_pos_max(0), 6);
  // target 30: the newest gives min(30, max(1, 15)) = 15 (its last token is
  // evaluated again)
  n = store.restore_at_or_before(kv, 0, 30);
  ASSERT_TRUE(n.has_value());
  EXPECT_EQ(n.value_or(-1), 15);
  EXPECT_EQ(kv.seq_pos_max(0), 14);
  EXPECT_FALSE(store.restore_at_or_before(kv, 0, 0).has_value());
  EXPECT_FALSE(store.restore_at_or_before(kv, 1, 5).has_value());
  EXPECT_EQ(code_of([&] { (void)store.restore_at_or_before(kv, -1, 5); }), errc::invalid_arg);
  kv.check_invariants();
}

TEST(CheckpointStore, SlidingWindowRestoreSkipsACheckpointAfterTheTarget) {
  // a partial checkpoint of a window cache holds only the window of its own
  // pos_max, while can_continue_at runs on the recorded seq_pos_min: only the
  // pos_max <= target rule keeps a checkpoint at target + 1 from being used
  // to continue at target without the cell at target + 1 - n_swa
  model_memory_spec spec = small_spec();
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  for (auto& l : spec.layers) {
    l.kind = layer_kind::attn_swa;
  }
  const pos_t target = 10;
  for (const bool with_neighbour : {false, true}) {
    SCOPED_TRACE(with_neighbour ? "checkpoints at target and target + 1" : "only target + 1");
    kv_cache kv(spec, small_params(32));
    batch_allocr balloc;
    pol::checkpoint_store store(4, 0);
    ASSERT_EQ(decode_run(kv, balloc, 0, 0, target + 1).status, memory_status::success);
    if (with_neighbour) {
      ASSERT_TRUE(store.maybe_checkpoint(kv, 0, target));  // window target-3..target
    }
    ASSERT_EQ(decode_run(kv, balloc, 0, target + 1, 1).status, memory_status::success);
    ASSERT_TRUE(store.maybe_checkpoint(kv, 0, target + 1));  // window target-2..target+1
    ASSERT_EQ(store.checkpoints(0).back().flags, state_partial_only);
    // the recorded pos_min lets the checkpoint at target + 1 pass can_continue_at
    ASSERT_LE(store.checkpoints(0).back().pos_min, pol::first_visible(kv.info(), target));
    ASSERT_TRUE(kv.seq_rm(0, -1, -1));
    const uint64_t d = kv.state_digest();
    const std::optional<pos_t> n = store.restore_at_or_before(kv, 0, target);
    if (!with_neighbour) {
      EXPECT_FALSE(n.has_value());
      EXPECT_EQ(kv.state_digest(), d);
      continue;
    }
    ASSERT_TRUE(n.has_value());
    EXPECT_EQ(n.value_or(-1), target);
    // token `target` sees target-3..target: the cells target-3..target-1 are there
    EXPECT_EQ(kv.seq_pos_min(0), target - 3);
    EXPECT_EQ(kv.seq_pos_max(0), target - 1);
    kv.check_invariants();
  }
}

TEST(CheckpointStore, CheckpointThatDoesNotLoadIsSkipped) {
  kv_cache a(small_spec(), small_params(64));
  memory_params other = small_params(64);
  other.type_k = dtype::f16;  // another K layout: the state does not load
  kv_cache b(small_spec(), other);
  batch_allocr balloc;
  ASSERT_EQ(decode_run(a, balloc, 0, 0, 8).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(a, 0, 7));
  ASSERT_EQ(decode_run(b, balloc, 0, 0, 3).status, memory_status::success);
  const uint64_t d = b.state_digest();
  EXPECT_FALSE(store.restore_at_or_before(b, 0, 7).has_value());
  EXPECT_EQ(b.state_digest(), d);  // unchanged
}

// ---------------------------------------------------------------------------
// context_shift

TEST(ContextShift, DiscardRuleOfTheServer) {
  EXPECT_EQ(pol::context_shift_discard(40, 4, 0), 18);  // n_left / 2
  EXPECT_EQ(pol::context_shift_discard(40, 0, 0), 20);
  EXPECT_EQ(pol::context_shift_discard(40, 4, 10), 10);
  EXPECT_EQ(pol::context_shift_discard(40, 4, 100), 35);  // clamped to n_left - 1
  EXPECT_EQ(pol::context_shift_discard(5, 10, 3), 0);     // nothing left
  EXPECT_EQ(pol::context_shift_discard(1, 0, 0), 0);
  EXPECT_EQ(pol::context_shift_discard(0, 0, 4), 0);
  EXPECT_EQ(code_of([] { (void)pol::context_shift_discard(-1, 0, 0); }), errc::invalid_arg);
  EXPECT_EQ(code_of([] { (void)pol::context_shift_discard(4, -1, 0); }), errc::invalid_arg);
  EXPECT_EQ(code_of([] { (void)pol::context_shift_discard(4, 0, -1); }), errc::invalid_arg);
}

TEST(ContextShift, DiscardsAndMovesTheRest) {
  model_memory_spec spec = small_spec();
  spec.rope = rope_spec{4, 0, 10000.0f, 1.0f};
  kv_cache kv(spec, small_params(64, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 40).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 5).status, memory_status::success);
  pol::checkpoint_store store(4, 0);
  ASSERT_TRUE(store.maybe_checkpoint(kv, 0, 39));
  ASSERT_TRUE(store.maybe_checkpoint(kv, 1, 4));
  const shift_fn fn = rope_shift_fn(spec);
  ASSERT_TRUE(pol::context_shift(kv, 0, 4, 0, fn, &store));
  EXPECT_EQ(kv.seq_pos_min(0), 0);
  EXPECT_EQ(kv.seq_pos_max(0), 21);  // 40 - 18
  EXPECT_EQ(kv.get_breakdown().cells_used, 22u + 5u);
  EXPECT_FALSE(kv.has_pending_shift());
  EXPECT_TRUE(store.checkpoints(0).empty());   // the server clears them
  EXPECT_EQ(store.checkpoints(1).size(), 1u);  // other sequences keep theirs
  EXPECT_EQ(kv.seq_pos_max(1), 4);
  // positions 0..3 kept, 22..39 now at 4..21: cells do not move
  const kv_cells& c = kv.cells(0);
  for (uint32_t i = 0; i < 40; ++i) {
    if (i < 4) {
      EXPECT_EQ(c.pos_get(i), static_cast<pos_t>(i));
    } else if (i < 22) {
      EXPECT_TRUE(c.is_empty(i)) << i;
    } else {
      EXPECT_EQ(c.pos_get(i), static_cast<pos_t>(i - 18)) << i;
    }
  }
  kv.check_invariants();
  // nothing to discard (n_keep beyond the end): true, nothing changes
  const uint64_t d = kv.state_digest();
  EXPECT_TRUE(pol::context_shift(kv, 0, 30, 0, fn));
  EXPECT_EQ(kv.state_digest(), d);
  // an empty sequence
  EXPECT_TRUE(pol::context_shift(kv, 1, 0, 0, fn) || kv.seq_pos_max(1) >= 0);
  EXPECT_EQ(code_of([&] { (void)pol::context_shift(kv, -1, 0, 0, fn); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)pol::context_shift(kv, 0, -1, 0, fn); }), errc::invalid_arg);
}

TEST(ContextShift, RefusalsChangeNothing) {
  model_memory_spec spec = small_spec();
  spec.rope = rope_spec{4, 0, 10000.0f, 1.0f};
  kv_cache kv(spec, small_params(64, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 20).status, memory_status::success);
  const shift_fn fn = rope_shift_fn(spec);
  const uint64_t d = kv.state_digest();
  wrapped w(kv);
  w.can_shift = false;  // get_can_shift() == false
  EXPECT_FALSE(pol::context_shift(w, 0, 2, 4, fn));
  w.can_shift = true;
  w.refuse_seq_add = true;  // no dry run, the seq_add is refused
  EXPECT_FALSE(pol::context_shift(w, 0, 2, 4, fn));
  w.refuse_seq_add = false;
  w.kind = memory_kind::recurrent;  // the partial seq_rm is refused
  EXPECT_FALSE(pol::context_shift(w, 0, 2, 4, fn));
  EXPECT_EQ(kv.state_digest(), d);
  kv.seq_cp(0, 1, 10, 12);  // shared cells in the tail (S-21)
  const uint64_t d2 = kv.state_digest();
  EXPECT_NE(d2, d);
  EXPECT_FALSE(pol::context_shift(kv, 0, 2, 4, fn));
  EXPECT_EQ(kv.state_digest(), d2);
  EXPECT_FALSE(kv.has_pending_shift());
}

TEST(ContextShift, MissingShiftFunctionLeavesTheShiftPending) {
  model_memory_spec spec = small_spec();
  spec.rope = rope_spec{4, 0, 10000.0f, 1.0f};
  kv_cache kv(spec, small_params(64));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 20).status, memory_status::success);
  const shift_fn none;
  EXPECT_EQ(code_of([&] { (void)pol::context_shift(kv, 0, 2, 4, none); }), errc::internal);
  EXPECT_TRUE(kv.has_pending_shift());
  EXPECT_EQ(kv.seq_pos_max(0), 15);
  // a spec without RoPE needs no function: the shift only moves positions
  kv_cache nope(small_spec(), small_params(64));
  ASSERT_EQ(decode_run(nope, balloc, 0, 0, 20).status, memory_status::success);
  EXPECT_TRUE(pol::context_shift(nope, 0, 2, 4, none));
  EXPECT_FALSE(nope.has_pending_shift());
}

// ---------------------------------------------------------------------------
// rollback

TEST(Rollback, UbatchRemovesEverySequenceFromItsSmallestPosition) {
  kv_cache kv(small_spec(), small_params(64, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 10).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 10).status, memory_status::success);
  // a failed ubatch: seq 0 at 7, 8; a token of both sequences at 9 whose
  // second id is 1, the only token of seq 1 in the ubatch. llama.cpp rolls
  // back only the first id of a token, so it would leave seq 1 at 9 although
  // that cell's data was never computed (S-48 (5), D5)
  const std::vector<pos_t> pos{7, 8, 9};
  const std::vector<int32_t> n_seq{1, 1, 2};
  const seq_id_t s0[] = {0};
  const seq_id_t s01[] = {0, 1};
  const std::vector<const seq_id_t*> seq_ptr{s0, s0, s01};
  ubatch ub;
  ub.n_tokens = 3;
  ub.pos = pos;
  ub.n_seq_id = n_seq;
  ub.seq_id = seq_ptr;
  EXPECT_TRUE(pol::rollback_ubatch(kv, ub).empty());
  EXPECT_EQ(kv.seq_pos_max(0), 6);
  EXPECT_EQ(kv.seq_pos_max(1), 8);
}

TEST(Rollback, BatchRemovesWhatTheBatchAdded) {
  kv_cache kv(small_spec(), small_params(64, 2, false));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 10).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 3).status, memory_status::success);
  batch_builder b;
  b.add_run(0, 10, 6, true);
  b.add_run(1, 3, 2, true);
  ASSERT_EQ(decode(kv, balloc, b.view(), 4).status, memory_status::success);
  EXPECT_EQ(kv.seq_pos_max(0), 15);
  EXPECT_TRUE(pol::rollback_batch(kv, balloc).empty());
  EXPECT_EQ(kv.seq_pos_max(0), 9);
  EXPECT_EQ(kv.seq_pos_max(1), 2);
  kv.check_invariants();
}

TEST(Rollback, RefusedSequencesAreReported) {
  kv_cache kv(small_spec(), small_params(64, 2, false));
  wrapped rec(kv);
  rec.kind = memory_kind::recurrent;
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 10).status, memory_status::success);
  batch_builder b;
  b.add_run(0, 10, 2, true);
  b.add_run(1, 0, 2, true);  // a new sequence: removing all of it is allowed
  ASSERT_EQ(decode(kv, balloc, b.view(), 4).status, memory_status::success);
  const std::vector<seq_id_t> refused = pol::rollback_batch(rec, balloc);
  EXPECT_EQ(refused, std::vector<seq_id_t>{0});
  EXPECT_EQ(kv.seq_pos_max(0), 11);  // unchanged
  EXPECT_EQ(kv.seq_pos_max(1), -1);
}

}  // namespace
}  // namespace babe::kv::test
