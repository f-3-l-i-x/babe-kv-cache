// Unit tests for the kv_cache metadata side (docs/plan.md 6.2, 13.2).
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv/memory.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "batch_builder.hpp"
#include "kv_test_util.hpp"

namespace babe::kv::test {

// White-box access to corrupt internals (declared as friend in kv_cache.hpp).
struct kv_cache_access {
  static std::vector<uint32_t>& heads(kv_cache& kv) { return kv.v_heads_; }
  static std::vector<kv_cells>& cells(kv_cache& kv) { return kv.v_cells_; }
  static std::vector<pos_t>& swa_floor(kv_cache& kv) { return kv.swa_floor_; }
};

namespace {

using vec = std::vector<uint32_t>;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

std::string invariant_message(const kv_cache& kv) {
  try {
    kv.check_invariants();
  } catch (const error& e) {
    EXPECT_EQ(e.code(), errc::internal);
    return e.what();
  }
  return {};
}

vec iota(uint32_t a, uint32_t n) {
  vec v(n);
  for (uint32_t i = 0; i < n; ++i) {
    v[i] = a + i;
  }
  return v;
}

// Cells of stream s that hold sequence q, ascending.
vec cells_of(const kv_cache& kv, uint32_t s, seq_id_t q) {
  vec out;
  const kv_cells& c = kv.cells(s);
  for (uint32_t i = 0; i < c.size(); ++i) {
    if (!c.is_empty(i) && c.seq_has(i, q)) {
      out.push_back(i);
    }
  }
  return out;
}

model_memory_spec swa_spec(swa_type t, uint32_t n_swa, uint32_t n_layer = 2) {
  model_memory_spec spec = small_spec(n_layer);
  for (auto& l : spec.layers) {
    l.kind = layer_kind::attn_swa;
  }
  spec.swa = t;
  spec.n_swa = n_swa;
  return spec;
}

// --- construction -----------------------------------------------------------

TEST(KvCache, ConstructionInfoAndLayout) {
  memory_params p = small_params(16, 3);
  kv_cache kv(small_spec(3), p);
  EXPECT_EQ(kv.n_stream(), 3u);
  EXPECT_EQ(kv.get_size(), 16u);
  EXPECT_EQ(kv.info().name, "kv");
  EXPECT_EQ(kv.info().origin, "builtin");
  EXPECT_EQ(kv.info().kind, memory_kind::attention);
  EXPECT_EQ(kv.info().n_stream, 3u);
  EXPECT_FALSE(kv.info().unified);
  EXPECT_NE(kv.info().caps & cap_attn_full, 0u);
  EXPECT_NE(kv.info().caps & cap_seq_add, 0u);
  EXPECT_NE(kv.info().caps & cap_composable, 0u);
  EXPECT_EQ(kv.info().caps & cap_attn_swa, 0u);
  EXPECT_EQ(kv.seq_to_stream(2), 2u);
  EXPECT_EQ(kv.layer_ids(), (std::vector<int32_t>{0, 1, 2}));
  // K [8, 16, 3], V same (rows)
  const tensor_view k = kv.k_tensor(1);
  EXPECT_EQ(k.ne, (std::array<int64_t, 4>{8, 16, 3, 1}));
  EXPECT_EQ(kv.v_tensor(1).ne, (std::array<int64_t, 4>{8, 16, 3, 1}));
  EXPECT_EQ(kv.k_tensor(7).data, nullptr);
  const memory_breakdown b = kv.get_breakdown();
  EXPECT_EQ(b.k_bytes, 3u * 8 * 16 * 3 * 4);
  EXPECT_EQ(b.v_bytes, b.k_bytes);
  EXPECT_EQ(b.per_layer.size(), 3u);
  EXPECT_EQ(b.cells_total, 48u);
  EXPECT_EQ(b.cells_used, 0u);
  EXPECT_EQ(b.head_per_stream, (vec{0, 0, 0}));
  EXPECT_EQ(b.k_bytes + b.v_bytes, small_spec(3).estimate_bytes(p));
  // zeroed
  const auto* bytes = static_cast<const unsigned char*>(k.data);
  for (size_t i = 0; i < static_cast<size_t>(k.nb[3]); ++i) {
    ASSERT_EQ(bytes[i], 0);
  }
  kv.check_invariants();
}

TEST(KvCache, UnifiedAndTransposedV) {
  memory_params p = small_params(16, 4, true);
  p.v_trans = true;
  kv_cache kv(small_spec(), p);
  EXPECT_EQ(kv.n_stream(), 1u);
  EXPECT_TRUE(kv.info().unified);
  for (seq_id_t s = 0; s < 4; ++s) {
    EXPECT_EQ(kv.seq_to_stream(s), 0u);
  }
  EXPECT_EQ(kv.v_tensor(0).ne, (std::array<int64_t, 4>{16, 8, 1, 1}));
}

TEST(KvCache, LayerFilterAndKvSizeOverride) {
  kv_cache kv(small_spec(4), small_params(16), [](int32_t il) { return il % 2 == 1; }, 8);
  EXPECT_EQ(kv.layer_ids(), (std::vector<int32_t>{1, 3}));
  EXPECT_TRUE(kv.has_layer(3));
  EXPECT_FALSE(kv.has_layer(2));
  EXPECT_EQ(kv.get_size(), 8u);
}

TEST(KvCache, SwaConfiguration) {
  // pure SWA model: the window of the spec is taken
  kv_cache pure(swa_spec(swa_type::standard, 4), small_params(16));
  EXPECT_EQ(pure.swa(), swa_type::standard);
  EXPECT_EQ(pure.n_swa(), 4u);
  EXPECT_NE(pure.info().caps & cap_attn_swa, 0u);
  EXPECT_EQ(pure.info().kind, memory_kind::attention);
  // explicit window
  kv_cache expl(swa_spec(swa_type::standard, 4), small_params(16), {}, 0, 2, swa_type::chunked);
  EXPECT_EQ(expl.swa(), swa_type::chunked);
  EXPECT_EQ(expl.n_swa(), 2u);
  // invalid combinations
  model_memory_spec mixed = small_spec(2);
  mixed.layers[1].kind = layer_kind::attn_swa;
  mixed.swa = swa_type::standard;
  mixed.n_swa = 4;
  EXPECT_EQ(code_of([&] { kv_cache k(mixed, small_params(16)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv_cache k(small_spec(), small_params(16), {}, 0, 4); }),
            errc::invalid_arg);  // n_swa without type
  EXPECT_EQ(code_of([&] {
              kv_cache k(swa_spec(swa_type::standard, 4), small_params(16), {}, 0, 0,
                         swa_type::standard);
            }),
            errc::invalid_arg);  // type without n_swa
  EXPECT_EQ(
      code_of([&] { kv_cache k(small_spec(), small_params(16), {}, 0, 4, swa_type::standard); }),
      errc::invalid_arg);  // window on attn_full layers
  // mixed spec through a filter: only the SWA layers
  kv_cache swa_child(
      mixed, small_params(16), [&](int32_t il) { return il == 1; }, 0, 4, swa_type::standard);
  EXPECT_EQ(swa_child.layer_ids(), (std::vector<int32_t>{1}));
}

TEST(KvCache, InvalidParamsThrow) {
  memory_params p = small_params(16);
  p.n_seq_max = 0;
  EXPECT_EQ(code_of([&] { kv_cache k(small_spec(), p); }), errc::invalid_arg);
}

// --- find_slot ----------------------------------------------------------------

TEST(KvCacheFindSlot, EmptyCacheGivesContiguousSlotAtZero) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  const auto r = decode_run(kv, balloc, 0, 0, 5);
  ASSERT_EQ(r.status, memory_status::success);
  ASSERT_EQ(r.slots.size(), 1u);
  EXPECT_EQ(r.slots[0].idxs[0], iota(0, 5));
  EXPECT_TRUE(r.slots[0].is_contiguous());
  EXPECT_EQ(kv.head(0), 5u);
  EXPECT_EQ(kv.cells(0).get_used(), 5u);
  EXPECT_EQ(r.n_kv[0], 5u);
}

TEST(KvCacheFindSlot, FullCacheFailsWithoutChange) {
  kv_cache kv(small_spec(), small_params(8));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 8).status, memory_status::success);
  EXPECT_EQ(kv.head(0), 8u);
  const uint64_t d = kv.state_digest();
  EXPECT_EQ(decode_run(kv, balloc, 0, 8, 1).status, memory_status::failed_prepare);
  EXPECT_EQ(kv.state_digest(), d);
  kv.check_invariants();
}

TEST(KvCacheFindSlot, UbatchLargerThanCacheFails) {
  kv_cache kv(small_spec(), small_params(8));
  batch_allocr balloc;
  EXPECT_EQ(decode_run(kv, balloc, 0, 0, 9).status, memory_status::failed_prepare);
  EXPECT_EQ(kv.cells(0).get_used(), 0u);
}

TEST(KvCacheFindSlot, FragmentedSlotIsNonContiguous) {
  kv_cache kv(small_spec(), small_params(8, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);  // cells 0..3
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 4).status, memory_status::success);  // cells 4..7
  ASSERT_TRUE(kv.seq_rm(0, 1, 2));                                            // frees cell 1
  ASSERT_TRUE(kv.seq_rm(0, 3, 4));                                            // frees cell 3
  EXPECT_EQ(kv.head(0), 1u);
  const auto r = decode_run(kv, balloc, 1, 4, 2);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], (vec{1, 3}));
  EXPECT_FALSE(r.slots[0].is_contiguous());
  EXPECT_EQ(kv.head(0), 4u);
}

TEST(KvCacheFindSlot, RequireContiguousRejectsFragments) {
  memory_params p = small_params(8, 2, true);
  p.require_contiguous = true;
  kv_cache kv(small_spec(), p);
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 4).status, memory_status::success);
  ASSERT_TRUE(kv.seq_rm(0, 1, 2));
  ASSERT_TRUE(kv.seq_rm(0, 3, 4));
  const uint64_t d = kv.state_digest();
  EXPECT_EQ(decode_run(kv, balloc, 1, 4, 2).status, memory_status::failed_prepare);
  EXPECT_EQ(kv.state_digest(), d);
  // a single token still fits
  const auto r = decode_run(kv, balloc, 1, 4, 1);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], (vec{1}));
  // the white-box find_slot with cont = true behaves the same without the policy
  kv_cache plain(small_spec(), small_params(8, 2, true));
  ASSERT_EQ(decode_run(plain, balloc, 0, 0, 4).status, memory_status::success);
  ASSERT_EQ(decode_run(plain, balloc, 1, 0, 4).status, memory_status::success);
  ASSERT_TRUE(plain.seq_rm(0, 1, 2));
  ASSERT_TRUE(plain.seq_rm(0, 3, 4));
  batch_builder b;
  b.add_run(1, 4, 2);
  balloc.init(b.view(), &plain, 2, false);
  const ubatch ub = balloc.split_simple(8);
  EXPECT_TRUE(plain.find_slot(ub, true).empty());
  EXPECT_EQ(plain.find_slot(ub, false).idxs[0], (vec{1, 3}));
}

TEST(KvCacheFindSlot, HeadHeuristicRestartsAtZero) {
  kv_cache kv(small_spec(), small_params(32));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 2).status, memory_status::success);  // cells 0, 1
  // head far behind the used cells: head 20 > used 2 + 2 * 4 -> search from 0
  kv_cache_access::heads(kv)[0] = 20;
  auto r = decode_run(kv, balloc, 0, 2, 4);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], iota(2, 4));
  // head 10 == used 6 + 2 * 2: not strictly greater -> search from the head
  kv_cache_access::heads(kv)[0] = 10;
  r = decode_run(kv, balloc, 0, 6, 2);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], (vec{10, 11}));
  EXPECT_EQ(kv.head(0), 12u);
}

TEST(KvCacheFindSlot, RingWrapAroundWithoutSwa) {
  kv_cache kv(small_spec(), small_params(8));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 6).status, memory_status::success);  // 0..5
  ASSERT_TRUE(kv.seq_rm(0, 0, 2));    // frees 0, 1 -> head 0
  kv_cache_access::heads(kv)[0] = 6;  // continue at the head (4 used, 6 <= 4 + 2*3)
  const auto r = decode_run(kv, balloc, 0, 6, 3);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], (vec{6, 7, 0}));
  EXPECT_EQ(kv.head(0), 1u);  // behind the last cell in token order
  EXPECT_EQ(kv.cells(0).used_max_p1(), 8u);
}

TEST(KvCacheFindSlot, RingWrapAroundWithSwaReuse) {
  // standard window 2: the cells of positions <= max - 1 are reusable
  kv_cache kv(swa_spec(swa_type::standard, 2), small_params(8));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 6).status, memory_status::success);  // cells 0..5
  auto r = decode_run(kv, balloc, 0, 6, 4);  // 6, 7, then wrap to 0, 1
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], (vec{6, 7, 0, 1}));
  EXPECT_EQ(kv.head(0), 2u);
  EXPECT_EQ(kv.cells(0).pos_get(0), 8);
  EXPECT_EQ(kv.seq_pos_min(0), 2);
  // single tokens around the ring: cell index follows the position
  for (pos_t p = 10; p < 40; ++p) {
    r = decode_run(kv, balloc, 0, p, 1);
    ASSERT_EQ(r.status, memory_status::success);
    EXPECT_EQ(r.slots[0].idxs[0][0], static_cast<uint32_t>(p % 8));
    EXPECT_LE(kv.cells(0).get_used(), 8u);
  }
  EXPECT_EQ(kv.seq_pos_max(0), 39);
}

// --- prepare / V1 -------------------------------------------------------------

TEST(KvCachePrepare, SuccessfulInitBatchChangesNothing) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 3).status, memory_status::success);
  const uint64_t d = kv.state_digest();
  batch_builder b;
  b.add_run(0, 3, 9);
  balloc.init(b.view(), &kv, 1, false);
  auto ctx = kv.init_batch(balloc, 4, false);  // 3 ubatches
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_EQ(kv.state_digest(), d);  // V1
  int n = 0;
  do {
    ASSERT_TRUE(ctx->apply());
    ++n;
  } while (ctx->next());
  EXPECT_EQ(n, 3);
  EXPECT_EQ(kv.seq_pos_max(0), 11);
  EXPECT_EQ(kv.head(0), 12u);
}

TEST(KvCachePrepare, SwaReuseIsRestoredExactly) {
  // llama.cpp leaks the I7 purge of prepare(); babe restores everything.
  // unified, window 4: seq 1 holds cells 0..3 (pos 0..3), seq 0 cells 4, 5 (pos 0, 1)
  kv_cache kv(swa_spec(swa_type::standard, 4), small_params(6, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 4).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 2).status, memory_status::success);
  const uint64_t d = kv.state_digest();
  const kv_cells before = kv.cells(0);
  // one token fits by reusing cell 0 (pos 0 of seq 1 is outside its window)
  batch_builder ok;
  ok.add_run(0, 2, 1);
  balloc.init(ok.view(), &kv, 2, false);
  auto ctx = kv.init_batch(balloc, 1, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_EQ(dynamic_cast<kv_cache_context*>(ctx.get())->slot().idxs[0], (vec{0}));
  EXPECT_EQ(kv.state_digest(), d);  // V1
  EXPECT_TRUE(kv.cells(0) == before);
  // two single-token ubatches: the first reuses cell 0, the second finds nothing
  batch_builder bad;
  bad.add_run(0, 2, 2);
  balloc.init(bad.view(), &kv, 2, false);
  auto ctx2 = kv.init_batch(balloc, 1, false);
  EXPECT_EQ(ctx2->get_status(), memory_status::failed_prepare);
  EXPECT_EQ(kv.state_digest(), d);
  EXPECT_TRUE(kv.cells(0) == before);
  EXPECT_EQ(kv.head(0), 6u);
  kv.check_invariants();
  // applying the successful case really evicts and records the I7 floor
  ASSERT_EQ(decode_run(kv, balloc, 0, 2, 1).status, memory_status::success);
  EXPECT_EQ(kv.seq_pos_min(1), 1);
  EXPECT_EQ(kv_cache_access::swa_floor(kv)[1], 0);
}

TEST(KvCachePrepare, StaleContextRefusesApply) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 4);
  balloc.init(b.view(), &kv, 1, false);
  auto ctx = kv.init_batch(balloc, 64, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  kv.clear(false);  // mutation after init_batch
  EXPECT_FALSE(ctx->apply());
  EXPECT_EQ(kv.cells(0).get_used(), 0u);
}

TEST(KvCachePrepare, InitBatchArguments) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 4);
  balloc.init(b.view(), &kv, 1, false);
  EXPECT_EQ(code_of([&] { (void)kv.init_batch(balloc, 65, false); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)kv.init_batch(balloc, 0, false); }), errc::invalid_arg);
  EXPECT_EQ(kv.init_ubatches({})->get_status(), memory_status::failed_prepare);
}

TEST(KvCachePrepare, MalformedUbatchIsRejected) {
  kv_cache kv(small_spec(), small_params(16, 2));
  batch_allocr balloc;
  batch_builder b;
  b.add(0, {0}).add(0, {1});
  balloc.init(b.view(), &kv, 2, false);
  const ubatch simple = balloc.split_simple(8);  // two sequences, not grouped by stream
  ASSERT_EQ(simple.n_tokens, 2u);
  const std::vector<ubatch> ubs{simple};
  // fine: 2 tokens, 2 sequences, one token per group
  EXPECT_EQ(kv.init_ubatches(ubs)->get_status(), memory_status::success);
  batch_builder c;
  c.add(0, {0}).add(1, {0}).add(0, {1});
  balloc.init(c.view(), &kv, 2, false);
  const std::vector<ubatch> bad{balloc.split_simple(8)};  // 3 tokens, 2 sequences
  EXPECT_EQ(code_of([&] { (void)kv.init_ubatches(bad); }), errc::invalid_batch);
}

// S-29: the cache checks ubatch positions against its own state, also when
// the allocator ran without a memory or a composite hands in ubatches.
TEST(KvCachePrepare, RepeatedPositionsAreRejectedWithoutMemoryInTheAllocator) {
  kv_cache kv(small_spec(), small_params(8));
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 3);
  balloc.init(b.view(), nullptr, 1, false);  // mem == nullptr: no position check there
  auto ctx = kv.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  const uint64_t d = kv.state_digest();
  balloc.init(b.view(), nullptr, 1, false);  // positions 0..2 again
  EXPECT_EQ(code_of([&] { (void)kv.init_batch(balloc, 8, false); }), errc::invalid_batch);
  EXPECT_EQ(kv.state_digest(), d);
  kv.check_invariants();
  // the continuation is fine
  batch_builder c;
  c.add_run(0, 3, 2);
  balloc.init(c.view(), nullptr, 1, false);
  EXPECT_EQ(kv.init_batch(balloc, 8, false)->get_status(), memory_status::success);
}

TEST(KvCachePrepare, InitUbatchesChecksPositionsAgainstTheCache) {
  kv_cache kv(small_spec(), small_params(8, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 3).status, memory_status::success);
  const uint64_t d = kv.state_digest();
  {
    batch_builder b;
    b.add(1, {0});  // the cache holds 0..2
    balloc.init(b.view(), nullptr, 2, false);
    const std::vector<ubatch> ubs{balloc.split_simple(8)};
    EXPECT_EQ(code_of([&] { (void)kv.init_ubatches(ubs); }), errc::invalid_batch);
  }
  {
    // a shared token is checked for every sequence it belongs to
    batch_builder b;
    b.add(2, {1, 0});
    balloc.init(b.view(), nullptr, 2, false);
    const std::vector<ubatch> ubs{balloc.split_simple(8)};
    EXPECT_EQ(code_of([&] { (void)kv.init_ubatches(ubs); }), errc::invalid_batch);
  }
  {
    // across ubatches the positions of a sequence must increase strictly
    batch_builder b;
    b.add(3, {0}).add(3, {1}).add(4, {0});
    balloc.init(b.view(), nullptr, 2, false);
    batch_builder c;
    c.add(4, {0});
    batch_allocr balloc2;
    balloc2.init(c.view(), nullptr, 2, false);
    std::vector<ubatch> ubs{balloc.split_simple(8), balloc2.split_simple(8)};
    EXPECT_EQ(code_of([&] { (void)kv.init_ubatches(ubs); }), errc::invalid_batch);
    ubs.pop_back();
    EXPECT_EQ(kv.init_ubatches(ubs)->get_status(), memory_status::success);
  }
  EXPECT_EQ(kv.state_digest(), d);
  kv.check_invariants();
}

// Contract L2: a context whose batch_allocr was re-initialised or destroyed
// refuses to work instead of reading freed ubatch arrays.
TEST(KvCacheContext, ContextRefusesApplyAfterTheAllocatorIsReinitialised) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 4);
  balloc.init(b.view(), &kv, 1, false);
  auto ctx = kv.init_batch(balloc, 2, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  auto* kctx = dynamic_cast<kv_cache_context*>(ctx.get());
  ASSERT_NE(kctx, nullptr);
  ASSERT_TRUE(ctx->apply());
  EXPECT_EQ(ctx->get_ubatch().n_tokens, 2u);
  ASSERT_TRUE(ctx->next());
  const uint64_t gen = balloc.generation();
  batch_builder other;
  other.add_run(0, 7, 3);
  balloc.init(other.view(), nullptr, 1, false);  // invalidates the ubatches of ctx
  EXPECT_NE(balloc.generation(), gen);
  EXPECT_TRUE(kctx->batch_expired());
  EXPECT_FALSE(ctx->apply());
  EXPECT_TRUE(ctx->get_ubatch().empty());
  EXPECT_EQ(kv.cells(0).get_used(), 2u);
  kv.check_invariants();
  // a fresh context works; it survives split_reset and moving the allocator
  batch_builder cont;
  cont.add_run(0, 2, 2);
  balloc.init(cont.view(), &kv, 1, false);
  ctx = kv.init_batch(balloc, 8, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  balloc.split_reset();
  batch_allocr moved(std::move(balloc));
  EXPECT_TRUE(ctx->apply());
  EXPECT_EQ(kv.seq_pos_max(0), 3);
}

TEST(KvCacheContext, ContextRefusesWorkAfterTheAllocatorIsDestroyed) {
  kv_cache kv(small_spec(), small_params(16));
  memory_context_ptr ctx;
  {
    batch_allocr balloc;
    batch_builder b;
    b.add_run(0, 0, 4);
    balloc.init(b.view(), &kv, 1, false);
    ctx = kv.init_batch(balloc, 8, false);
    ASSERT_EQ(ctx->get_status(), memory_status::success);
    ASSERT_TRUE(ctx->apply());
  }
  std::vector<float> m(size_t{4} * 16);
  attn_context_i* a = ctx->attn();
  ASSERT_NE(a, nullptr);
  EXPECT_FALSE(a->set_input_kq_mask(0, 0, m.data(), 16, {}));
  EXPECT_TRUE(ctx->get_ubatch().empty());
  // the default token of a moved-from or never-used path observes nothing
  const batch_allocr::epoch_token none;
  EXPECT_FALSE(none.tracking());
  EXPECT_FALSE(none.expired());
}

// --- multi-stream -----------------------------------------------------------------

TEST(KvCacheStreams, BatchWithTwoSequencesUsesEqualSplit) {
  kv_cache kv(small_spec(), small_params(16, 2));
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 6).add_run(1, 0, 3);
  const auto r = decode(kv, balloc, b.view());
  ASSERT_EQ(r.status, memory_status::success);
  ASSERT_EQ(r.slots.size(), 2u);  // {3 + 3}, {3}
  EXPECT_EQ(r.slots[0].n_groups(), 2u);
  EXPECT_EQ(r.slots[0].strm, (vec{0, 1}));
  EXPECT_EQ(r.slots[0].s0, 0u);
  EXPECT_EQ(r.slots[0].s1, 1u);
  EXPECT_EQ(cells_of(kv, 0, 0), iota(0, 6));
  EXPECT_EQ(cells_of(kv, 1, 1), iota(0, 3));
  EXPECT_EQ(kv.head(0), 6u);
  EXPECT_EQ(kv.head(1), 3u);
}

TEST(KvCacheStreams, EmbdAllUsesSplitSeq) {
  kv_cache kv(small_spec(), small_params(16, 2));
  batch_allocr balloc;
  batch_builder b;
  b.add_run(0, 0, 3).add_run(1, 0, 3);
  const auto r = decode(kv, balloc, b.view(), 64, true);
  ASSERT_EQ(r.status, memory_status::success);
  ASSERT_EQ(r.slots.size(), 2u);  // one sequence per ubatch
  EXPECT_EQ(r.slots[0].n_groups(), 1u);
  EXPECT_EQ(r.slots[1].n_groups(), 1u);
}

TEST(KvCacheStreams, OperationsOnOneSequenceLeaveOtherStreamsAlone) {
  kv_cache kv(small_spec(), small_params(16, 3));
  batch_allocr balloc;
  for (seq_id_t s = 0; s < 3; ++s) {
    ASSERT_EQ(decode_run(kv, balloc, s, 0, 5).status, memory_status::success);
  }
  const uint64_t d1 = kv.cells(1).digest();
  const uint64_t d2 = kv.cells(2).digest();
  ASSERT_TRUE(kv.seq_rm(0, 2, -1));
  kv.seq_add(0, 0, -1, 3);
  kv.seq_keep(0);
  kv.seq_div(0, 0, -1, 2);
  EXPECT_EQ(kv.cells(1).digest(), d1);
  EXPECT_EQ(kv.cells(2).digest(), d2);
  EXPECT_EQ(kv.head(1), 5u);
  kv.check_invariants();
}

TEST(KvCacheStreams, CrossStreamCopyIsImmediateAndWhole) {
  kv_cache kv(small_spec(), small_params(8, 2));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 5).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 2).status, memory_status::success);
  // write a pattern into stream 0 of every layer
  for (const int32_t il : kv.layer_ids()) {
    for (const tensor_view& t : {kv.k_tensor(il), kv.v_tensor(il)}) {
      auto* p = static_cast<float*>(t.data);
      for (int64_t i = 0; i < t.ne[0] * t.ne[1]; ++i) {
        p[i] = static_cast<float>(static_cast<int64_t>(il) * 1000 + i);
      }
    }
  }
  // partial range across streams: unsupported, nothing changed
  const uint64_t d = kv.state_digest();
  EXPECT_EQ(code_of([&] { kv.seq_cp(0, 1, 2, -1); }), errc::unsupported);
  EXPECT_EQ(code_of([&] { kv.seq_cp(0, 1, 0, 4); }), errc::unsupported);
  EXPECT_EQ(kv.state_digest(), d);
  EXPECT_EQ(kv.check_seq_op({detail::seq_op::cp, 0, 1, 0, 4, 0}), errc::unsupported);
  // a range covering the whole sequence is a whole copy
  EXPECT_EQ(kv.check_seq_op({detail::seq_op::cp, 0, 1, 0, 5, 0}), errc::ok);
  kv.seq_cp(0, 1, -1, -1);
  kv.check_invariants();
  EXPECT_EQ(cells_of(kv, 1, 1), iota(0, 5));
  EXPECT_EQ(kv.seq_pos_max(1), 4);
  EXPECT_EQ(kv.head(1), kv.head(0));
  for (const int32_t il : kv.layer_ids()) {
    for (const tensor_view& t : {kv.k_tensor(il), kv.v_tensor(il)}) {
      const size_t stream_bytes = t.nb[2];
      EXPECT_EQ(std::memcmp(static_cast<const char*>(t.data) + stream_bytes, t.data, stream_bytes),
                0);
    }
  }
  // seq 0 untouched
  EXPECT_EQ(cells_of(kv, 0, 0), iota(0, 5));
}

TEST(KvCacheStreams, CrossStreamCopyKeepsPendingShift) {
  kv_cache kv(small_spec(), small_params(8, 2));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);
  kv.seq_add(0, 2, -1, 3);  // pos 2, 3 -> 5, 6 with shift 3
  kv.seq_cp(0, 1, -1, -1);
  kv.check_invariants();
  const kv_cells& c1 = kv.cells(1);
  EXPECT_EQ(c1.pos_get(2), 5);
  EXPECT_EQ(c1.get_shift(2), 3);
  EXPECT_EQ(c1.get_shift(0), 0);
  EXPECT_TRUE(c1.get_has_shift());
}

TEST(KvCacheStreams, SeqKeepActsOnTheStreamOfTheSequenceOnly) {
  kv_cache kv(small_spec(), small_params(8, 2));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 3).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 3).status, memory_status::success);
  kv.seq_keep(0);
  EXPECT_EQ(kv.seq_pos_max(1), 2);  // other stream untouched (llama.cpp)
  EXPECT_EQ(kv.seq_pos_max(0), 2);
  kv.check_invariants();
}

// --- unified mode ---------------------------------------------------------------

TEST(KvCacheSeqOps, PreparedOperationIsOnlyUsedUnchanged) {  // composable_i, S-87
  // prepare_seq_op allocates for exactly one operation on exactly this
  // state: after a change, or for another operation, the operation computes
  // its own plan
  kv_cache kv(small_spec(), small_params(16, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 10).status, memory_status::success);
  const auto positions = [&](seq_id_t q) {
    std::vector<pos_t> out;
    for (const uint32_t i : kv.cells(0).seq_cells(q, 0, 100)) {
      out.push_back(kv.cells(0).pos_get(i));
    }
    return out;
  };
  const detail::seq_op add{detail::seq_op::add, 0, 0, 5, -1, 3};
  kv.prepare_seq_op(add);
  ASSERT_TRUE(kv.seq_rm(0, 7, -1));  // the prepared cells of 7..9 are gone
  kv.seq_add(0, 5, -1, 3);
  kv.check_invariants();
  EXPECT_EQ(positions(0), (std::vector<pos_t>{0, 1, 2, 3, 4, 8, 9}));
  // prepared for another operation
  const detail::seq_op cp{detail::seq_op::cp, 0, 1, -1, -1, 0};
  kv.prepare_seq_op(cp);
  kv.seq_cp(0, 1, 0, 3);
  kv.check_invariants();
  EXPECT_EQ(positions(1), (std::vector<pos_t>{0, 1, 2}));
  // prepared and used
  kv.prepare_seq_op(cp);
  kv.seq_cp(0, 1, -1, -1);
  kv.check_invariants();
  EXPECT_EQ(positions(1), positions(0));
  // an invalid operation is refused by the preparation as by the operation
  EXPECT_EQ(code_of([&] { kv.prepare_seq_op({detail::seq_op::add, 0, 0, -1, -1, 1}); }),
            errc::unsupported);  // shared cells (S-21)
}

TEST(KvCacheUnified, SharedPrefixViaSeqCp) {
  kv_cache kv(small_spec(), small_params(32, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 9).status, memory_status::success);
  kv.seq_cp(0, 1, -1, -1);
  kv.check_invariants();
  EXPECT_EQ(kv.cells(0).get_used(), 9u);  // stored once
  EXPECT_EQ(kv.seq_pos_min(1), 0);
  EXPECT_EQ(kv.seq_pos_max(1), 8);
  EXPECT_EQ(kv.cells(0).seq_count(4), 2);
  // both continue on their own cells
  batch_builder b;
  b.add(9, {0}).add(9, {1}, true);
  const auto r = decode(kv, balloc, b.view());
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], (vec{9, 10}));
  EXPECT_EQ(kv.cells(0).get_used(), 11u);
  EXPECT_EQ(cells_of(kv, 0, 1), (vec{0, 1, 2, 3, 4, 5, 6, 7, 8, 10}));
}

TEST(KvCacheUnified, SeqCpIntoNonEmptyDestinationReplacesTheRange) {
  // deliberate deviation: implicit seq_rm(dst, p0, p1) keeps I6
  kv_cache kv(small_spec(), small_params(32, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);  // 0..3
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 6).status, memory_status::success);  // 4..9
  kv.seq_cp(0, 1, 0, 4);
  kv.check_invariants();  // no duplicate (seq 1, pos) pair
  EXPECT_EQ(cells_of(kv, 0, 1), (vec{0, 1, 2, 3, 8, 9}));
  EXPECT_EQ(kv.cells(0).get_used(), 6u);
  EXPECT_EQ(kv.head(0), 4u);  // implicit seq_rm moved the head back to the freed cell 4
  // copy into itself: nothing
  const uint64_t d = kv.state_digest();
  kv.seq_cp(1, 1, -1, -1);
  EXPECT_EQ(kv.state_digest(), d);
}

TEST(KvCacheUnified, SeqKeepRemovesAllOtherSequences) {
  kv_cache kv(small_spec(), small_params(16, 3, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 3).status, memory_status::success);  // 0..2
  kv.seq_cp(0, 2, -1, -1);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 3).status, memory_status::success);  // 3..5
  ASSERT_EQ(decode_run(kv, balloc, 2, 3, 2).status, memory_status::success);  // 6..7
  kv.seq_keep(2);
  kv.check_invariants();
  EXPECT_EQ(kv.seq_pos_max(0), -1);
  EXPECT_EQ(kv.seq_pos_max(1), -1);
  EXPECT_EQ(kv.seq_pos_max(2), 4);
  EXPECT_EQ(kv.cells(0).get_used(), 5u);
  EXPECT_EQ(kv.cells(0).seq_count(0), 1);
  EXPECT_EQ(kv.head(0), 3u);  // first freed cell
}

TEST(KvCacheUnified, SeqAddOnSharedCellIsUnsupported) {
  kv_cache kv(small_spec(), small_params(16, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);
  kv.seq_cp(0, 1, 0, 2);  // cells 0, 1 shared
  const uint64_t d = kv.state_digest();
  EXPECT_EQ(code_of([&] { kv.seq_add(0, 0, -1, 2); }), errc::unsupported);
  EXPECT_EQ(code_of([&] { kv.seq_div(1, 0, -1, 2); }), errc::unsupported);
  EXPECT_EQ(kv.state_digest(), d);  // V2
  EXPECT_EQ(kv.check_seq_op({detail::seq_op::add, 0, 0, -1, -1, 2}), errc::unsupported);
  // outside the shared cells it works
  kv.seq_add(0, 2, -1, 5);
  EXPECT_EQ(kv.seq_pos_max(0), 8);
  kv.check_invariants();
}

TEST(KvCacheUnified, SwaReusesSharedCellsMaskedForEveryOwner) {
  // verified part 1, 3.2: the plan's "known limitation" does not exist in 32da68d
  memory_params p = small_params(8, 2, true);
  kv_cache kv(swa_spec(swa_type::standard, 2), p);
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);  // cells 0..3
  kv.seq_cp(0, 1, -1, -1);                                                    // all shared
  ASSERT_EQ(decode_run(kv, balloc, 0, 4, 2).status, memory_status::success);  // cells 4, 5
  ASSERT_EQ(decode_run(kv, balloc, 1, 4, 2).status, memory_status::success);  // cells 6, 7
  // full; seq 0 max 5, seq 1 max 5: shared cells 0..3 (pos 0..3) are masked
  // for both owners at the next position 6 (6 - p >= 2 for p <= 4)
  const auto r = decode_run(kv, balloc, 0, 6, 2);
  ASSERT_EQ(r.status, memory_status::success);
  EXPECT_EQ(r.slots[0].idxs[0], (vec{0, 1}));
  kv.check_invariants();
  // I7 purge for both owners of the reused cells: positions <= 1 are gone
  EXPECT_EQ(kv.seq_pos_min(0), 2);
  EXPECT_EQ(kv.seq_pos_min(1), 2);
}

TEST(KvCacheUnified, SwaSharedCellNotMaskedForOneOwnerIsKept) {
  kv_cache kv(swa_spec(swa_type::standard, 5), small_params(6, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 2).status, memory_status::success);  // cells 0, 1
  kv.seq_cp(0, 1, -1, -1);
  ASSERT_EQ(decode_run(kv, balloc, 0, 2, 4).status, memory_status::success);  // cells 2..5
  // seq 1 ends at 1: cells 0, 1 are visible for its next token (pos 2) ->
  // the cache is full although seq 0 alone would allow reuse
  EXPECT_EQ(decode_run(kv, balloc, 0, 6, 1).status, memory_status::failed_prepare);
  kv.check_invariants();
}

// --- seq_rm / head rules ----------------------------------------------------------

TEST(KvCacheSeqRm, HeadMovesBackOnlyToALowerFreedCell) {
  kv_cache kv(small_spec(), small_params(16, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);  // 0..3
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 4).status, memory_status::success);  // 4..7
  ASSERT_TRUE(kv.seq_rm(1, 2, -1));  // frees 6, 7 (>= head 8? no: 6 < 8)
  EXPECT_EQ(kv.head(0), 6u);
  kv_cache_access::heads(kv)[0] = 2;
  ASSERT_TRUE(kv.seq_rm(0, 3, -1));  // frees cell 3 > head 2: head stays
  EXPECT_EQ(kv.head(0), 2u);
  ASSERT_TRUE(kv.seq_rm(0, 0, 1));  // frees cell 0 < head 2
  EXPECT_EQ(kv.head(0), 0u);
  ASSERT_TRUE(kv.seq_rm(0, 50, 60));  // nothing freed
  EXPECT_EQ(kv.head(0), 0u);
}

TEST(KvCacheSeqRm, AllSequencesWithMinusOne) {
  kv_cache kv(small_spec(), small_params(16, 2));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 6).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 6).status, memory_status::success);
  EXPECT_TRUE(kv.can_seq_rm(-1, 2, 4));
  ASSERT_TRUE(kv.seq_rm(-1, 2, 4));
  EXPECT_EQ(cells_of(kv, 0, 0), (vec{0, 1, 4, 5}));
  EXPECT_EQ(cells_of(kv, 1, 1), (vec{0, 1, 4, 5}));
  EXPECT_EQ(kv.head(0), 2u);
  EXPECT_EQ(kv.head(1), 2u);
  ASSERT_TRUE(kv.seq_rm(-1, -1, -1));
  EXPECT_EQ(kv.get_breakdown().cells_used, 0u);
  kv.check_invariants();
}

TEST(KvCacheSeqRm, InvalidSequenceIds) {
  kv_cache kv(small_spec(), small_params(16, 2));
  EXPECT_EQ(code_of([&] { (void)kv.seq_rm(-2, 0, 1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)kv.can_seq_rm(-2, 0, 1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)kv.seq_rm(2, 0, 1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)kv.seq_pos_min(-1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)kv.seq_pos_max(2); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.seq_cp(-1, 0, 0, 1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.seq_cp(0, 2, 0, 1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.seq_keep(-1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.seq_add(-1, 0, 1, 1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.seq_div(5, 0, 1, 2); }), errc::invalid_arg);
  EXPECT_EQ(kv.check_seq_op({detail::seq_op::keep, 7, 0, -1, -1, 0}), errc::invalid_arg);
  EXPECT_EQ(kv.check_seq_op({detail::seq_op::keep, 1, 0, -1, -1, 0}), errc::ok);
}

TEST(KvCacheSeqRm, ClearWithAndWithoutData) {
  kv_cache kv(small_spec(), small_params(8));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);
  auto* k = static_cast<float*>(kv.k_tensor(0).data);
  k[3] = 1.5f;
  kv.clear(false);
  EXPECT_EQ(kv.cells(0).get_used(), 0u);
  EXPECT_EQ(kv.head(0), 0u);
  EXPECT_EQ(k[3], 1.5f);
  kv.clear(true);
  EXPECT_EQ(k[3], 0.0f);
}

// --- seq_add / seq_div ------------------------------------------------------------

TEST(KvCacheSeqAdd, ShiftAndHeadReset) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 8).status, memory_status::success);
  EXPECT_EQ(kv.head(0), 8u);
  kv.seq_add(0, 0, -1, 0);  // shift 0: early return, head unchanged
  EXPECT_EQ(kv.head(0), 8u);
  kv.seq_add(0, 3, 3, 5);  // empty range: early return
  EXPECT_EQ(kv.head(0), 8u);
  EXPECT_FALSE(kv.has_pending_shift());
  kv.seq_add(0, 4, -1, 2);  // nothing freed -> head 0
  EXPECT_EQ(kv.head(0), 0u);
  EXPECT_EQ(kv.seq_pos_max(0), 9);
  EXPECT_TRUE(kv.has_pending_shift());
  kv_cache_access::heads(kv)[0] = 8;
  kv.seq_add(0, 0, 4, -2);  // positions 0, 1 become negative: cells 0, 1 freed
  EXPECT_EQ(kv.head(0), 0u);
  EXPECT_EQ(kv.cells(0).get_used(), 6u);
  EXPECT_EQ(kv.seq_pos_min(0), 0);  // pos 2 -> 0
  kv.check_invariants();
}

TEST(KvCacheSeqAdd, ContextShiftPattern) {
  // n_keep 2, n_discard 3: seq_rm(2, 5) + seq_add(5, inf, -3)
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 10).status, memory_status::success);
  ASSERT_TRUE(kv.seq_rm(0, 2, 5));
  kv.seq_add(0, 5, -1, -3);
  kv.check_invariants();
  EXPECT_EQ(kv.seq_pos_min(0), 0);
  EXPECT_EQ(kv.seq_pos_max(0), 6);
  EXPECT_EQ(kv.cells(0).get_used(), 7u);
  EXPECT_EQ(kv.cells(0).get_shift(5), -3);
}

TEST(KvCacheSeqDiv, ShiftSignAndHeadUntouched) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 8).status, memory_status::success);
  kv_cache_access::heads(kv)[0] = 5;
  kv.seq_div(0, 4, -1, 1);  // d == 1: nothing
  EXPECT_FALSE(kv.has_pending_shift());
  kv.seq_div(0, 4, -1, 2);    // 4..7 -> 2, 2, 3, 3 (merged)
  EXPECT_EQ(kv.head(0), 5u);  // seq_div does not touch the head (verified part 1, 3.12)
  EXPECT_EQ(kv.cells(0).pos_get(7), 3);
  EXPECT_EQ(kv.cells(0).get_shift(7), 3 - 7);  // new - old (S-08)
  EXPECT_TRUE(kv.cells(0).seq_merged(0));
  kv.check_invariants();
  EXPECT_EQ(code_of([&] { kv.seq_div(0, 0, -1, 0); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { kv.seq_div(0, 0, -1, -2); }), errc::invalid_arg);
  EXPECT_EQ(kv.check_seq_op({detail::seq_op::div, 0, 0, -1, -1, 0}), errc::invalid_arg);
}

TEST(KvCacheSeqAdd, ShiftingTheOnlyCellOfAMergedSequenceKeepsTheMark) {  // S-24
  // seq_add and seq_div re-key the only cell of a merged sequence in place:
  // the mark stays until the sequence loses its last cell
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 3).status, memory_status::success);
  kv.seq_add(0, 2, -1, -1);  // 0, 1, 1
  ASSERT_TRUE(kv.cells(0).seq_merged(0));
  ASSERT_TRUE(kv.seq_rm(0, 1, -1));
  ASSERT_EQ(kv.cells(0).seq_n_cells(0), 1u);
  EXPECT_TRUE(kv.cells(0).seq_merged(0));
  kv.seq_add(0, 0, -1, 8);
  EXPECT_EQ(kv.seq_pos_max(0), 8);
  EXPECT_TRUE(kv.cells(0).seq_merged(0));
  kv.seq_div(0, 0, -1, 2);
  EXPECT_EQ(kv.seq_pos_max(0), 4);
  EXPECT_TRUE(kv.cells(0).seq_merged(0));
  kv.check_invariants();
  kv.seq_add(0, 0, -1, -5);  // the last cell goes: the mark with it
  EXPECT_EQ(kv.seq_pos_max(0), -1);
  EXPECT_FALSE(kv.cells(0).seq_merged(0));
  kv.check_invariants();
}

TEST(KvCachePrepare, DryRunRestoresEveryCellAndFlagExactly) {  // V1, design.md "Dry run"
  // A window of 1 masks every cell for the next token. The dry run of a
  // batch of three ubatches of sequence 0 places the first one into the
  // sequence's own cell and the second one into a cell of the merged
  // sequence 1, purging its other cell (I7): sequence 1 is empty and its
  // merge mark gone until the undo log puts the cells and the mark back.
  model_memory_spec spec = swa_spec(swa_type::standard, 1);
  kv_cache kv(spec, small_params(4, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 1).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 2).status, memory_status::success);
  kv.seq_add(1, 1, -1, -1);                              // positions 0, 0
  ASSERT_TRUE(kv.init_update(nullptr, false)->apply());  // no RoPE: resets the shifts
  ASSERT_TRUE(kv.cells(0).seq_merged(1));
  ASSERT_EQ(kv.cells(0).get_used(), 3u);
  const kv_cells before = kv.cells(0);
  const uint32_t head = kv.head(0);
  const uint64_t gen = kv.generation();
  batch_builder b;
  b.add_run(0, 1, 3, true);
  balloc.init(b.view(), &kv, 2, false);
  memory_context_ptr ctx = kv.init_batch(balloc, 1, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_TRUE(kv.cells(0) == before);
  EXPECT_TRUE(kv.cells(0).seq_merged(1));
  EXPECT_EQ(kv.head(0), head);
  EXPECT_EQ(kv.generation(), gen);
  kv.check_invariants();
  // the slots of the dry run are the ones the batch takes
  auto* kc = dynamic_cast<kv_cache_context*>(ctx.get());
  ASSERT_NE(kc, nullptr);
  std::vector<uint32_t> taken;
  do {
    ASSERT_TRUE(ctx->apply());
    taken.push_back(kc->slot().idxs[0][0]);
    kv.check_invariants();
  } while (ctx->next());
  EXPECT_EQ(taken, (vec{0, 1, 2}));
  EXPECT_EQ(kv.seq_pos_max(1), -1);  // reused and purged for real now
}

TEST(KvCacheSeqAdd, OverflowIsRejectedBeforeAnyChange) {
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);
  const uint64_t d = kv.state_digest();
  EXPECT_EQ(code_of([&] { kv.seq_add(0, 0, -1, std::numeric_limits<pos_t>::max()); }),
            errc::invalid_arg);
  EXPECT_EQ(kv.state_digest(), d);
}

// S-28: INT32_MAX is the open end of position ranges and cannot be stored.
TEST(KvCachePositions, Int32MaxIsNotAStorablePosition) {
  constexpr pos_t int_max = std::numeric_limits<pos_t>::max();
  static_assert(max_pos == int_max - 1);
  batch_allocr balloc;
  {
    // rejected by the allocator and by the cache itself
    kv_cache kv(small_spec(), small_params(4));
    batch_builder b;
    b.add(int_max, {0});
    EXPECT_EQ(code_of([&] { balloc.init(b.view(), &kv, 1, false); }), errc::invalid_batch);
    const pos_t pos[] = {int_max};
    const int32_t n_seq_id[] = {1};
    const seq_id_t s0[] = {0};
    const seq_id_t* const seq_id[] = {s0};
    const int8_t out[] = {1};
    const uint32_t bidx[] = {0};
    const seq_id_t unq[] = {0};
    std::vector<int32_t> seq_idx(max_seq, -1);
    seq_idx[0] = 0;
    ubatch u;
    u.n_tokens = u.n_seq_tokens = u.n_seqs = u.n_seqs_unq = 1;
    u.pos = pos;
    u.n_seq_id = n_seq_id;
    u.seq_id = seq_id;
    u.seq_id_unq = unq;
    u.seq_idx = seq_idx;
    u.output = out;
    u.batch_idx = bidx;
    EXPECT_EQ(code_of([&] { (void)kv.init_ubatches(std::vector<ubatch>{u}); }),
              errc::invalid_batch);
    // max_pos itself is fine
    kv_cells c;
    c.resize(1);
    EXPECT_EQ(code_of([&] { c.pos_set(0, int_max); }), errc::invalid_arg);
    c.pos_set(0, max_pos);
    c.seq_add(0, 0);
    EXPECT_EQ(code_of([&] { (void)c.pos_add(0, 1); }), errc::invalid_arg);
  }
  {
    // (a) seq_pos_max + 1 in find_slot does not overflow; (b) full-range
    // removals take the cell at max_pos
    kv_cache kv(small_spec(), small_params(1, 2, true));
    batch_builder b;
    b.add(max_pos, {0}, true);
    ASSERT_EQ(decode(kv, balloc, b.view()).status, memory_status::success);
    EXPECT_EQ(decode_run(kv, balloc, 1, 0, 1).status, memory_status::failed_prepare);
    EXPECT_EQ(kv.seq_pos_max(0), max_pos);
    ASSERT_TRUE(kv.seq_rm(0, -1, -1));
    EXPECT_EQ(kv.cells(0).get_used(), 0u);
    EXPECT_EQ(kv.seq_pos_max(0), -1);
    ASSERT_EQ(decode(kv, balloc, b.view()).status, memory_status::success);
    ASSERT_TRUE(kv.seq_rm(-1, -1, -1));
    EXPECT_EQ(kv.cells(0).get_used(), 0u);
    ASSERT_EQ(decode(kv, balloc, b.view()).status, memory_status::success);
    ASSERT_TRUE(kv.seq_rm(0, 0, -1));
    EXPECT_EQ(kv.cells(0).get_used(), 0u);
    kv.check_invariants();
  }
  {
    // (c) seq_add cannot reach INT32_MAX; at max_pos a whole-sequence copy
    // across streams works
    kv_cache kv(small_spec(), small_params(8, 2));
    ASSERT_EQ(decode_run(kv, balloc, 0, 0, 2).status, memory_status::success);
    const uint64_t d = kv.state_digest();
    EXPECT_EQ(code_of([&] { kv.seq_add(0, -1, -1, int_max - 1); }), errc::invalid_arg);
    EXPECT_EQ(kv.check_seq_op({detail::seq_op::add, 0, 0, -1, -1, int_max - 1}), errc::invalid_arg);
    EXPECT_EQ(kv.state_digest(), d);
    kv.seq_add(0, -1, -1, max_pos - 1);
    EXPECT_EQ(kv.seq_pos_max(0), max_pos);
    ASSERT_EQ(kv.init_update(nullptr, false)->apply(), true);
    EXPECT_EQ(kv.check_seq_op({detail::seq_op::cp, 0, 1, -1, -1, 0}), errc::ok);
    kv.seq_cp(0, 1, -1, -1);
    EXPECT_EQ(kv.seq_pos_max(1), max_pos);
    EXPECT_EQ(kv.seq_pos_min(1), max_pos - 1);
    // the sequence is full: no further token fits
    EXPECT_EQ(code_of([&] { (void)decode_run(kv, balloc, 1, int_max, 1); }), errc::invalid_batch);
    kv.check_invariants();
  }
}

TEST(KvCache, GetNKvIgnoresForeignStreams) {
  kv_cache kv(small_spec(), small_params(16, 2));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 3).status, memory_status::success);
  kv_cache::slot_info si;
  si.strm = {7};
  si.idxs = {{0}};
  EXPECT_EQ(kv.get_n_kv(si), 0u);
  si.strm = {7, 1};
  si.idxs = {{0}, {0}};
  EXPECT_EQ(kv.get_n_kv(si), 3u);  // n_kv_pad 1
}

// --- K-shift and V5 -----------------------------------------------------------

TEST(KvCacheShift, PendingShiftBlocksInitBatchUntilUpdate) {
  model_memory_spec spec = small_spec();
  spec.rope = rope_spec{4, 0, 10000.0f, 1.0f};
  kv_cache kv(spec, small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 6).status, memory_status::success);
  EXPECT_TRUE(kv.get_can_shift());
  EXPECT_EQ(kv.init_update(nullptr, false)->get_status(), memory_status::no_update);
  ASSERT_TRUE(kv.seq_rm(0, 1, 3));
  kv.seq_add(0, 3, -1, -2);
  // V5
  EXPECT_EQ(decode_run(kv, balloc, 0, 4, 1).status, memory_status::failed_prepare);
  buffer_writer w;
  EXPECT_EQ(code_of([&] { kv.state_write(w); }), errc::pending_update);
  EXPECT_EQ(kv.init_update(nullptr, false)->get_status(), memory_status::failed_compute);
  // the engine's shift callback gets the accumulated deltas per stream and layer
  std::vector<int32_t> layers_seen;
  std::vector<pos_t> delta_seen;
  const shift_fn fn = [&](int32_t il, uint32_t s, tensor_view k_rows, std::span<const pos_t> d,
                          const rope_spec& r) {
    EXPECT_EQ(s, 0u);
    EXPECT_EQ(k_rows.ne[1], 16);
    EXPECT_EQ(r.n_rot, 4);
    layers_seen.push_back(il);
    delta_seen.assign(d.begin(), d.end());
  };
  auto ctx = kv.init_update(&fn, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_EQ(ctx->attn(), nullptr);
  EXPECT_TRUE(ctx->apply());
  EXPECT_EQ(layers_seen, (std::vector<int32_t>{0, 1}));
  ASSERT_EQ(delta_seen.size(), 16u);
  EXPECT_EQ(delta_seen[0], 0);
  EXPECT_EQ(delta_seen[1], 0);  // freed cell
  EXPECT_EQ(delta_seen[3], -2);
  EXPECT_EQ(delta_seen[5], -2);
  EXPECT_EQ(delta_seen[6], 0);
  EXPECT_FALSE(kv.has_pending_shift());
  EXPECT_EQ(kv.seq_pos_max(0), 3);
  EXPECT_EQ(decode_run(kv, balloc, 0, 4, 1).status, memory_status::success);
}

TEST(KvCacheShift, WithoutRopeTheShiftIsMetadataOnly) {
  // get_can_shift does not require RoPE (verified part 1, 3.13)
  kv_cache kv(small_spec(), small_params(16));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 4).status, memory_status::success);
  EXPECT_TRUE(kv.get_can_shift());
  kv.seq_add(0, 0, -1, 3);
  auto ctx = kv.init_update(nullptr, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_TRUE(ctx->apply());
  EXPECT_FALSE(kv.has_pending_shift());
  EXPECT_EQ(kv.seq_pos_min(0), 3);
}

// --- mask --------------------------------------------------------------------------

struct mask_fixture {
  explicit mask_fixture(kv_cache& kv_) : kv(&kv_) {}
  kv_cache* kv;
  batch_allocr balloc;
  memory_context_ptr ctx;

  attn_context_i* start(const batch_view& v) {
    balloc.init(v, kv, kv->n_seq_max(), false);
    ctx = kv->init_batch(balloc, kv->params().n_ubatch, false);
    EXPECT_EQ(ctx->get_status(), memory_status::success);
    EXPECT_TRUE(ctx->apply());
    return ctx->attn();
  }
};

std::vector<float> mask_of(attn_context_i* a, uint32_t s, mask_flags f = {}) {
  const uint32_t n_kv = a->get_n_kv(0);
  const auto rows = a->stream_tokens(s).size();
  std::vector<float> m(rows * n_kv, 1.0f);
  EXPECT_TRUE(a->set_input_kq_mask(0, s, m.data(), n_kv, f));
  return m;
}

TEST(KvCacheMask, OtherSequencesAndEmptyCellsAreMasked) {
  kv_cache kv(small_spec(), small_params(16, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 2).status, memory_status::success);  // cells 0, 1
  ASSERT_EQ(decode_run(kv, balloc, 1, 0, 2).status, memory_status::success);  // cells 2, 3
  ASSERT_TRUE(kv.seq_rm(1, 0, 1));                                            // cell 2 empty
  mask_fixture mf(kv);
  batch_builder b;
  b.add(2, {0}).add(2, {1}, true);
  attn_context_i* a = mf.start(b.view());
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->slot_indices(0)[0], 2u);  // the freed cell is reused first
  ASSERT_EQ(a->get_n_kv(0), 5u);
  const auto m = mask_of(a, 0);
  // row 0: seq 0 pos 2 -> cells 0, 1 (pos 0, 1) and 2 (itself)
  const std::vector<float> r0{0, 0, 0, neg_inf, neg_inf};
  // row 1: seq 1 pos 2 -> cell 3 (pos 1) and 4 (itself)
  const std::vector<float> r1{neg_inf, neg_inf, neg_inf, 0, 0};
  EXPECT_EQ(std::vector<float>(m.begin(), m.begin() + 5), r0);
  EXPECT_EQ(std::vector<float>(m.begin() + 5, m.end()), r1);
}

TEST(KvCacheMask, CausalNonCausalAndAlibi) {
  kv_cache kv(small_spec(), small_params(16));
  mask_fixture mf(kv);
  batch_builder b;
  b.add_run(0, 0, 3, true);
  attn_context_i* a = mf.start(b.view());
  ASSERT_EQ(a->get_n_kv(0), 3u);
  EXPECT_EQ(mask_of(a, 0), (std::vector<float>{0, neg_inf, neg_inf, 0, 0, neg_inf, 0, 0, 0}));
  EXPECT_EQ(mask_of(a, 0, {false, false}), std::vector<float>(9, 0.0f));
  EXPECT_EQ(mask_of(a, 0, {true, true}),
            (std::vector<float>{0, neg_inf, neg_inf, -1, 0, neg_inf, -2, -1, 0}));
  EXPECT_EQ(mask_of(a, 0, {false, true}), (std::vector<float>{0, -1, -2, -1, 0, -1, -2, -1, 0}));
}

TEST(KvCacheMask, RowStrideAndArguments) {
  kv_cache kv(small_spec(), small_params(16));
  mask_fixture mf(kv);
  batch_builder b;
  b.add_run(0, 0, 2, true);
  attn_context_i* a = mf.start(b.view());
  std::vector<float> m(size_t{8}, 7.0f);
  ASSERT_TRUE(a->set_input_kq_mask(0, 0, m.data(), 4, {}));
  EXPECT_EQ(m, (std::vector<float>{0, neg_inf, 7, 7, 0, 0, 7, 7}));  // padding untouched
  EXPECT_FALSE(a->set_input_kq_mask(0, 0, m.data(), 1, {}));         // row_stride < n_kv
  EXPECT_FALSE(a->set_input_kq_mask(9, 0, m.data(), 4, {}));         // unknown layer
  EXPECT_FALSE(a->set_input_kq_mask(0, 1, m.data(), 4, {}));         // unknown stream
  EXPECT_FALSE(a->set_input_kq_mask(0, 0, nullptr, 4, {}));
  EXPECT_EQ(a->get_n_kv(9), 0u);
  EXPECT_TRUE(a->has_layer(1));
  EXPECT_EQ(a->n_stream(), 1u);
}

TEST(KvCacheMask, PaddedNKvMasksExtraCells) {
  memory_params p = small_params(512);
  p.n_kv_pad = 256;
  kv_cache kv(small_spec(), p);
  mask_fixture mf(kv);
  batch_builder b;
  b.add_run(0, 0, 3, true);
  attn_context_i* a = mf.start(b.view());
  ASSERT_EQ(a->get_n_kv(0), 256u);
  const auto m = mask_of(a, 0);
  size_t visible = 0;
  for (const float v : m) {
    visible += v == 0.0f ? 1 : 0;
    EXPECT_TRUE(v == 0.0f || v == neg_inf);
  }
  EXPECT_EQ(visible, 6u);
  // n_kv never exceeds the cache size
  memory_params q = small_params(100);
  q.n_kv_pad = 256;
  kv_cache small(small_spec(), q);
  batch_allocr balloc;
  EXPECT_EQ(decode_run(small, balloc, 0, 0, 1).n_kv[0], 100u);
}

TEST(KvCacheMask, SwaWindowInMask) {
  kv_cache kv(swa_spec(swa_type::standard, 2), small_params(16));
  mask_fixture mf(kv);
  batch_builder b;
  b.add_run(0, 0, 4, true);
  attn_context_i* a = mf.start(b.view());
  const auto m = mask_of(a, 0);
  // token p sees cells p-1 and p
  const std::vector<float> want{0, neg_inf, neg_inf, neg_inf, 0,       0, neg_inf, neg_inf, neg_inf,
                                0, 0,       neg_inf, neg_inf, neg_inf, 0, 0};
  EXPECT_EQ(m, want);
}

// The window applies independently of causal masking, as in llama.cpp's
// set_input_kq_mask (llama-verification.md part 1, 3.14). llama.cpp's
// non-causal LLAMA_NON_CAUSAL_TYPE_SWA_FULL exception (cells of the ubatch's
// sequence from its first position on stay visible) is not modelled
// (semantics.md S-91): a symmetric window sees both directions, a standard
// one only cells less than n_swa before the token, also without causality.
TEST(KvCacheMask, NonCausalMaskKeepsTheWindow) {
  kv_cache kv(swa_spec(swa_type::symmetric, 2), small_params(16));
  mask_fixture mf(kv);
  batch_builder b;
  b.add_run(0, 0, 4, true);
  attn_context_i* a = mf.start(b.view());
  // symmetric, n_swa 2: |p_token - p_cell| <= 1 is visible
  const std::vector<float> want{0,       0, neg_inf, neg_inf, 0,       0,       0, neg_inf,
                                neg_inf, 0, 0,       0,       neg_inf, neg_inf, 0, 0};
  EXPECT_EQ(mask_of(a, 0, {false, false}), want);
  kv_cache std_kv(swa_spec(swa_type::standard, 2), small_params(16));
  mask_fixture mf2(std_kv);
  attn_context_i* a2 = mf2.start(b.view());
  // standard, n_swa 2, non-causal: cells after the token are visible, cells
  // two or more before it are not
  const std::vector<float> want2{0, 0, 0, 0, 0, 0, 0, 0, neg_inf, 0, 0, 0, neg_inf, neg_inf, 0, 0};
  EXPECT_EQ(mask_of(a2, 0, {false, false}), want2);
}

TEST(KvCacheMask, IsMaskedSwaBoundaries) {
  using k = kv_cache;
  // standard: masked iff p_tok - p_cell >= n_swa
  EXPECT_FALSE(k::is_masked_swa(4, swa_type::standard, 6, 9));
  EXPECT_TRUE(k::is_masked_swa(4, swa_type::standard, 5, 9));
  EXPECT_FALSE(k::is_masked_swa(4, swa_type::standard, 12, 9));  // future: not SWA's business
  // chunked: masked iff p_cell < (p_tok / n_swa) * n_swa
  EXPECT_TRUE(k::is_masked_swa(4, swa_type::chunked, 7, 9));
  EXPECT_FALSE(k::is_masked_swa(4, swa_type::chunked, 8, 9));
  EXPECT_FALSE(k::is_masked_swa(4, swa_type::chunked, 3, 3));
  EXPECT_TRUE(k::is_masked_swa(4, swa_type::chunked, 3, 4));
  // symmetric: masked iff |p_tok - p_cell| > n_swa / 2
  EXPECT_FALSE(k::is_masked_swa(5, swa_type::symmetric, 7, 9));  // 2 <= 2
  EXPECT_TRUE(k::is_masked_swa(5, swa_type::symmetric, 6, 9));
  EXPECT_FALSE(k::is_masked_swa(5, swa_type::symmetric, 11, 9));
  EXPECT_TRUE(k::is_masked_swa(5, swa_type::symmetric, 12, 9));
  // none, and degenerate windows
  EXPECT_FALSE(k::is_masked_swa(4, swa_type::none, 0, 1000));
  EXPECT_TRUE(k::is_masked_swa(0, swa_type::standard, 3, 3));
  EXPECT_TRUE(k::is_masked_swa(0, swa_type::chunked, 3, 3));
}

TEST(KvCacheMask, OtherStreamsNeverAppear) {
  kv_cache kv(small_spec(), small_params(16, 3));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 2, 0, 5).status, memory_status::success);
  mask_fixture mf(kv);
  batch_builder b;
  b.add_run(0, 0, 2, true);
  attn_context_i* a = mf.start(b.view());
  EXPECT_EQ(a->get_n_kv(0), 2u);  // only the streams of the ubatch count
  EXPECT_TRUE(a->stream_tokens(1).empty());
  EXPECT_TRUE(a->slot_indices(2).empty());
  float dummy = 3.0f;
  EXPECT_TRUE(a->set_input_kq_mask(0, 2, &dummy, 2, {}));  // nothing to write
  EXPECT_EQ(dummy, 3.0f);
  EXPECT_EQ(mask_of(a, 0), (std::vector<float>{0, neg_inf, 0, 0}));
}

// The column-blocked mask construction (M11, docs/benchmarks.md) equals the
// cell-wise definition: a cell is visible to a token if it holds the
// token's first sequence and neither the causal rule nor
// kv_cache::is_masked_swa masks it; ALiBi gives -|p_cell - p_token|.
// Random states over more than two blocks of 256 columns, shared cells,
// holes, interleaved sequences in one ubatch, a padded n_kv, every window
// type and every flag combination; compared bit for bit (-0.0 included).
TEST(KvCacheMask, MatchesTheCellwiseDefinition) {
  std::mt19937 rng(2024);
  for (const swa_type t :
       {swa_type::none, swa_type::standard, swa_type::chunked, swa_type::symmetric}) {
    for (const uint32_t n_swa : {1U, 7U, 300U}) {
      if (t == swa_type::none && n_swa != 1) {
        continue;
      }
      memory_params p = small_params(700, 3, true);
      p.n_kv_pad = 64;
      kv_cache kv(t == swa_type::none ? small_spec() : swa_spec(t, n_swa), p);
      batch_allocr balloc;
      batch_builder shared;
      for (pos_t q = 0; q < 10; ++q) {
        shared.add(q, {0, 1});
      }
      ASSERT_EQ(decode(kv, balloc, shared.view()).status, memory_status::success);
      for (seq_id_t s = 0; s < 3; ++s) {
        const auto n = std::uniform_int_distribution<uint32_t>(180, 220)(rng);
        const pos_t p0 = kv.seq_pos_max(s) + 1;
        ASSERT_EQ(decode_run(kv, balloc, s, p0, n).status, memory_status::success);
      }
      for (int k = 0; k < 8; ++k) {
        const auto s = std::uniform_int_distribution<seq_id_t>(0, 2)(rng);
        const auto a = std::uniform_int_distribution<pos_t>(0, 150)(rng);
        ASSERT_TRUE(kv.seq_rm(s, a, a + std::uniform_int_distribution<pos_t>(1, 6)(rng)));
      }
      mask_fixture mf(kv);
      batch_builder b;
      pos_t next[3] = {kv.seq_pos_max(0) + 1, kv.seq_pos_max(1) + 1, kv.seq_pos_max(2) + 1};
      for (int k = 0; k < 12; ++k) {
        const auto s = static_cast<seq_id_t>(k % 3);
        b.add(next[s]++, {s}, k == 11);
      }
      attn_context_i* a = mf.start(b.view());
      ASSERT_NE(a, nullptr);
      const ubatch& ub = mf.ctx->get_ubatch();
      const uint32_t n_kv = a->get_n_kv(0);
      if (t == swa_type::none) {
        ASSERT_GT(n_kv, 512U);  // three column blocks
      }
      const kv_cells& cells = kv.cells(0);
      const auto toks = a->stream_tokens(0);
      for (const bool causal : {true, false}) {
        for (const bool alibi : {false, true}) {
          const auto m = mask_of(a, 0, {causal, alibi});
          for (size_t r = 0; r < toks.size(); ++r) {
            const seq_id_t seq = ub.seq_id[toks[r]][0];
            const pos_t p_tok = ub.pos[toks[r]];
            for (uint32_t j = 0; j < n_kv; ++j) {
              float want = neg_inf;
              if (j < cells.size() && !cells.is_empty(j) && cells.seq_has(j, seq)) {
                const pos_t pc = cells.pos_get(j);
                if (!((causal && pc > p_tok) ||
                      kv_cache::is_masked_swa(kv.n_swa(), kv.swa(), pc, p_tok))) {
                  want = alibi ? -static_cast<float>(std::abs(static_cast<int64_t>(pc) - p_tok))
                               : 0.0f;
                }
              }
              const float got = m[r * n_kv + j];
              ASSERT_EQ(std::bit_cast<uint32_t>(got), std::bit_cast<uint32_t>(want))
                  << "swa " << static_cast<int>(t) << " n_swa " << n_swa << " causal " << causal
                  << " alibi " << alibi << " row " << r << " cell " << j;
            }
          }
        }
      }
    }
  }
}

// --- contexts ---------------------------------------------------------------------

TEST(KvCacheContext, InitFullIsAReservation) {
  memory_params p = small_params(16, 2);
  p.n_ubatch = 8;
  kv_cache kv(small_spec(), p);
  auto ctx = kv.init_full();
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  attn_context_i* a = ctx->attn();
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a->get_n_kv(0), 16u);
  EXPECT_EQ(ctx->get_ubatch().n_tokens, 8u);
  EXPECT_EQ(a->stream_tokens(0).size(), 4u);
  EXPECT_EQ(a->stream_tokens(1).size(), 4u);
  std::vector<float> m(size_t{64});
  EXPECT_TRUE(a->set_input_kq_mask(0, 0, m.data(), 16, {}));
  EXPECT_FALSE(ctx->apply());
  EXPECT_FALSE(ctx->next());
  EXPECT_EQ(kv.cells(0).get_used(), 0u);
}

TEST(KvCacheContext, FailedContextIsInert) {
  kv_cache_context ctx(memory_status::failed_prepare);
  EXPECT_EQ(ctx.get_status(), memory_status::failed_prepare);
  EXPECT_FALSE(ctx.apply());
  EXPECT_FALSE(ctx.next());
  EXPECT_EQ(ctx.get_ubatch().n_tokens, 0u);
  EXPECT_EQ(ctx.attn(), nullptr);
  EXPECT_EQ(ctx.recr(), nullptr);
}

TEST(KvCacheContext, StateIoOfAnEmptyCache) {
  // the payload in detail: tests/state (M7)
  kv_cache kv(small_spec(), small_params(16));
  EXPECT_NE(kv.info().caps & cap_state_io, 0u);
  buffer_writer w;
  kv.state_write(w);
  EXPECT_EQ(w.n_bytes(), 4u + 4u);  // n_stream, one empty stream
  EXPECT_EQ(kv.state_size(), w.n_bytes());
  buffer_reader r(w.data());
  kv.state_read(r);
  EXPECT_EQ(r.n_remaining(), 0u);
  const std::vector<std::byte> none;
  buffer_reader empty(none);
  EXPECT_EQ(code_of([&] { kv.state_read(empty); }), errc::io);
  EXPECT_EQ(code_of([&] { kv.state_write(w, 0, 2); }), errc::invalid_arg);  // unknown flag
}

// --- diagnostics ------------------------------------------------------------------

TEST(KvCacheDiagnostics, DigestCoversMetadataAndData) {
  kv_cache kv(small_spec(), small_params(8));
  const uint64_t d0 = kv.state_digest();
  static_cast<float*>(kv.v_tensor(1).data)[5] = 2.0f;
  const uint64_t d1 = kv.state_digest();
  EXPECT_NE(d0, d1);
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 1).status, memory_status::success);
  EXPECT_NE(kv.state_digest(), d1);
}

TEST(KvCacheDiagnostics, DumpListsStreamsAndSequences) {
  kv_cache kv(small_spec(), small_params(8, 2, true));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 3).status, memory_status::success);
  kv.seq_cp(0, 1, 0, 1);
  std::ostringstream os;
  kv.dump(os);
  const std::string s = os.str();
  EXPECT_NE(s.find("stream 0: head 3, used 3"), std::string::npos) << s;
  EXPECT_NE(s.find("seq 1: cells 1, pos [0, 0]"), std::string::npos) << s;
  EXPECT_NE(s.find("M 0 0"), std::string::npos) << s;
}

TEST(KvCacheInvariants, I5SequenceOutsideItsStream) {
  kv_cache kv(small_spec(), small_params(8, 2));
  kv_cells& c0 = kv_cache_access::cells(kv)[0];
  c0.pos_set(0, 0);
  c0.seq_add(0, 1);  // sequence 1 belongs to stream 1
  EXPECT_NE(invariant_message(kv).find("I5"), std::string::npos);
}

TEST(KvCacheInvariants, I7OlderPositionAfterReuse) {
  kv_cache kv(swa_spec(swa_type::standard, 2), small_params(8));
  batch_allocr balloc;
  ASSERT_EQ(decode_run(kv, balloc, 0, 0, 8).status, memory_status::success);
  ASSERT_EQ(decode_run(kv, balloc, 0, 8, 2).status, memory_status::success);  // reuses 0, 1
  EXPECT_EQ(kv_cache_access::swa_floor(kv)[0], 1);
  EXPECT_EQ(invariant_message(kv), "");
  kv_cache_access::swa_floor(kv)[0] = 5;  // pretend position 5 was evicted
  EXPECT_NE(invariant_message(kv).find("I7"), std::string::npos);
}

TEST(KvCacheInvariants, CellLevelViolationIsReportedWithStream) {
  kv_cache kv(small_spec(), small_params(8, 2));
  kv_cache_access::cells(kv)[1].pos_set(3, 1);  // I1 in stream 1
  const std::string msg = invariant_message(kv);
  EXPECT_NE(msg.find("stream 1"), std::string::npos) << msg;
  EXPECT_NE(msg.find("I1"), std::string::npos) << msg;
}

TEST(MemoryStatus, CombineAndNames) {
  using ms = memory_status;
  EXPECT_EQ(combine(ms::failed_prepare, ms::failed_compute), ms::failed_prepare);
  EXPECT_EQ(combine(ms::success, ms::failed_compute), ms::failed_compute);
  EXPECT_EQ(combine(ms::no_update, ms::success), ms::success);
  EXPECT_EQ(combine(ms::no_update, ms::no_update), ms::no_update);
  EXPECT_TRUE(is_fail(ms::failed_compute));
  EXPECT_FALSE(is_fail(ms::no_update));
  EXPECT_EQ(to_string(ms::failed_prepare), "failed_prepare");
}

TEST(Io, BufferWriterReaderAndCountingWriter) {
  buffer_writer w;
  const uint32_t a = 0x01020304;
  w.write(&a, sizeof a);
  w.write("xy", 2);
  EXPECT_EQ(w.n_bytes(), 6u);
  counting_writer c;
  c.write(nullptr, 17);
  EXPECT_EQ(c.n_bytes(), 17u);
  const std::vector<std::byte> bytes = w.take();
  EXPECT_EQ(w.n_bytes(), 0u);
  buffer_reader r(bytes);
  uint32_t b = 0;
  r.read_to(&b, sizeof b);
  EXPECT_EQ(b, a);
  EXPECT_EQ(r.n_remaining(), 2u);
  char xy[3] = {};
  EXPECT_EQ(code_of([&] { r.read_to(xy, 3); }), errc::io);
  r.read_to(xy, 2);
  EXPECT_EQ(std::string(xy), "xy");
  EXPECT_EQ(r.n_bytes(), 6u);
}

}  // namespace
}  // namespace babe::kv::test
