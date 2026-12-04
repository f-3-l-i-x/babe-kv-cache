// Out-of-memory injection on the built-in memories (review M10, semantics.md
// S-87): every allocation of an operation is failed in turn, and after each
// failure the memory must be unchanged (V2, the strong guarantee) with every
// invariant intact. Covers the sequence operations and the batch path of
// kv_cache, the composite operations of memory_hybrid (seq_keep across
// streams, the atomic checkpoint restore, the attention child failing after
// the recurrent child applied, S-79), the checkpoint restore of kv_iswa and
// batch_allocr::init. Every allocation of this executable goes through the
// replaceable operator new of alloc_failure.cpp.
#include <gtest/gtest.h>

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "alloc_failure.hpp"
#include "batch_builder.hpp"
#include "hybrid_test_util.hpp"
#include "kv_test_util.hpp"

namespace babe::kv::test {
namespace {

// An upper bound on the allocations of one operation of these small memories.
constexpr int64_t max_points = 20000;

std::string invariants_of(const memory_i& m) {
  try {
    m.check_invariants();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

/// n tokens of sequence s at p0.. (no K/V data).
void run(memory_i& m, uint32_t n_seq_max, uint32_t n_ubatch, seq_id_t s, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(s, p0, n, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, n_seq_max, false);
  memory_context_ptr ctx = m.init_batch(balloc, n_ubatch, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
}

using make_fn = std::function<std::unique_ptr<memory_i>()>;
using op_fn = std::function<bool(memory_i&)>;

/// Runs op on a fresh memory with the k-th allocation failing, for k = 0, 1,
/// ... until op runs without a failed allocation; returns the number of
/// failure points. An op that fails (throws or returns false) must leave the
/// memory unchanged and every invariant intact; with `dry_run`, so must an op
/// that succeeds.
int64_t sweep(const std::string& what, const make_fn& make, const op_fn& op, bool dry_run = false) {
  for (int64_t k = 0; k < max_points; ++k) {
    const std::unique_ptr<memory_i> m = make();
    const uint64_t before = m->state_digest();
    bool ok = false;
    std::exception_ptr ex;
    bool fired = false;
    {
      const alloc_failure_scope scope(k);
      try {
        ok = op(*m);
      } catch (...) {
        ex = std::current_exception();  // examined once nothing fails any more
      }
      fired = scope.fired();
    }
    std::string err;
    if (ex) {
      try {
        std::rethrow_exception(ex);
      } catch (const std::exception& e) {
        err = e.what();
      }
      err = err.empty() ? "an exception" : err;
    }
    if (!fired) {
      EXPECT_TRUE(ok) << what << " without a failed allocation: " << err;
      EXPECT_EQ(invariants_of(*m), "") << what;
      return k;
    }
    if (!ok || !err.empty() || dry_run) {
      EXPECT_EQ(m->state_digest(), before)
          << what << ": failed allocation #" << k << " changed the memory (" << err << ")";
    }
    EXPECT_EQ(invariants_of(*m), "") << what << ": failed allocation #" << k << " (" << err << ")";
    if (::testing::Test::HasFailure()) {
      return k;
    }
  }
  ADD_FAILURE() << what << ": did not finish";
  return max_points;
}

// --- kv_cache -----------------------------------------------------------------

/// Sequences 0 / 1 / 2 with 9 / 5 / 7 tokens.
std::unique_ptr<memory_i> make_kv(bool unified) {
  auto m = std::make_unique<kv_cache>(small_spec(), small_params(32, 3, unified));
  run(*m, 3, 64, 0, 0, 9);
  run(*m, 3, 64, 1, 0, 5);
  run(*m, 3, 64, 2, 0, 7);
  return m;
}

TEST(OomKvCache, SequenceOperationsAreAtomic) {  // V2, S-87
  const std::vector<std::pair<std::string, op_fn>> ops = {
      {"seq_rm", [](memory_i& m) { return m.seq_rm(0, 2, 6); }},
      {"seq_rm(-1)", [](memory_i& m) { return m.seq_rm(-1, 3, -1); }},
      {"seq_cp", [](memory_i& m) { return (m.seq_cp(0, 1, -1, -1), true); }},
      {"seq_keep", [](memory_i& m) { return (m.seq_keep(1), true); }},
      {"seq_add", [](memory_i& m) { return (m.seq_add(0, 3, -1, 5), true); }},
      {"seq_add drop", [](memory_i& m) { return (m.seq_add(2, 0, -1, -3), true); }},
      {"seq_div", [](memory_i& m) { return (m.seq_div(2, -1, -1, 2), true); }},
  };
  for (const bool unified : {true, false}) {
    for (const auto& [name, op] : ops) {
      const std::string what = name + (unified ? " (unified)" : " (streams)");
      sweep(what, [unified] { return make_kv(unified); }, op);
    }
  }
  // a range (implicit seq_rm of dst, then the copy) needs one stream (S-20)
  sweep(
      "seq_cp range", [] { return make_kv(true); },
      [](memory_i& m) { return (m.seq_cp(0, 2, 2, 6), true); });
}

/// Every attention layer has a window of 4; 8 cells, all taken by sequence
/// 1 at 0..5 and sequence 0 at 0..1: placing sequence 0 behind position 1
/// reuses the cells of sequence 1 that are masked for its next token and
/// purges its older positions (I7), so sequence 1 loses cells.
std::unique_ptr<kv_cache> make_swa_kv() {
  model_memory_spec spec = small_spec();
  for (layer_spec& l : spec.layers) {
    l.kind = layer_kind::attn_swa;
  }
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  auto m = std::make_unique<kv_cache>(spec, small_params(8, 2, true));
  run(*m, 2, 64, 1, 0, 6);
  run(*m, 2, 64, 0, 0, 2);
  return m;
}

TEST(OomKvCache, PrepareIsADryRun) {  // V1, S-87
  for (const bool swa : {false, true}) {
    sweep(
        swa ? "init_batch with reuse" : "init_batch",
        [swa]() -> std::unique_ptr<memory_i> {
          if (swa) {
            return make_swa_kv();
          }
          return make_kv(true);
        },
        [swa](memory_i& m) {
          batch_builder b;
          if (swa) {
            b.add_run(0, 2, 3, true);  // every ubatch reuses masked cells
          } else {
            b.add_run(0, 9, 3).add_run(2, 7, 2, true);
          }
          batch_allocr balloc;
          balloc.init(b.view(), &m, swa ? 2 : 3, false);
          // several ubatches: the dry run places them in a row
          return m.init_batch(balloc, 2, false)->get_status() == memory_status::success;
        },
        true);
  }
}

TEST(OomKvCache, FailedApplyChangesNothingAndCanBeRetried) {  // S-87
  for (const bool swa : {false, true}) {
    SCOPED_TRACE(swa ? "reuse of masked cells" : "free cells");
    int64_t points = 0;
    for (int64_t k = 0; k < max_points; ++k) {
      std::unique_ptr<kv_cache> m;
      if (swa) {
        m = make_swa_kv();
      } else {
        m = std::make_unique<kv_cache>(small_spec(), small_params(32, 3, true));
        run(*m, 3, 64, 0, 0, 9);
      }
      batch_builder b;
      b.add_run(0, swa ? 2 : 9, 3, true);
      batch_allocr balloc;
      balloc.init(b.view(), m.get(), m->n_seq_max(), false);
      memory_context_ptr ctx = m->init_batch(balloc, 64, false);
      ASSERT_EQ(ctx->get_status(), memory_status::success);
      const uint64_t before = m->state_digest();
      bool ok = false;
      bool fired = false;
      {
        const alloc_failure_scope scope(k);
        ok = ctx->apply();
        fired = scope.fired();
      }
      if (!fired) {
        EXPECT_TRUE(ok);
        points = k;
        break;
      }
      EXPECT_FALSE(ok) << "failed allocation #" << k;
      EXPECT_EQ(m->state_digest(), before) << "failed allocation #" << k;
      EXPECT_EQ(invariants_of(*m), "") << "failed allocation #" << k;
      // nothing changed: the same context applies on a retry
      EXPECT_TRUE(ctx->apply()) << "failed allocation #" << k;
      EXPECT_EQ(invariants_of(*m), "") << "failed allocation #" << k;
      EXPECT_EQ(m->seq_pos_max(0), swa ? 4 : 11);
      if (swa) {
        EXPECT_EQ(m->seq_pos_min(1), 3);  // cells 0..2 were reused
      }
      if (HasFailure()) {
        return;
      }
    }
    EXPECT_GT(points, 0);
  }
}

// --- memory_hybrid --------------------------------------------------------------

/// Sequences 0 / 1 / 2 with 9 / 5 / 7 tokens (hyb_engine data).
std::unique_ptr<memory_hybrid> make_hyb(uint32_t window, bool unified) {
  auto m = std::make_unique<memory_hybrid>(hyb_spec(window), hyb_params(48, 3, unified));
  hyb_engine e(*m);
  EXPECT_EQ(e.run(0, 0, 9), memory_status::success);
  EXPECT_EQ(e.run(1, 0, 5), memory_status::success);
  EXPECT_EQ(e.run(2, 0, 7), memory_status::success);
  return m;
}

TEST(OomHybrid, SequenceOperationsAreAtomic) {  // V2, S-77, S-87
  const std::vector<std::pair<std::string, op_fn>> ops = {
      {"seq_keep", [](memory_i& m) { return (m.seq_keep(1), true); }},
      {"seq_rm prefix", [](memory_i& m) { return m.seq_rm(0, 0, 3); }},
      {"seq_rm(-1)", [](memory_i& m) { return m.seq_rm(-1, -1, -1); }},
      {"seq_cp", [](memory_i& m) { return (m.seq_cp(0, 1, -1, -1), true); }},
      {"seq_add", [](memory_i& m) { return (m.seq_add(0, 0, -1, 5), true); }},
      {"seq_div", [](memory_i& m) { return (m.seq_div(2, -1, -1, 2), true); }},
  };
  for (const uint32_t window : {0u, 4u}) {
    for (const bool unified : {false, true}) {
      for (const auto& [name, op] : ops) {
        const std::string what =
            name + " (window " + std::to_string(window) + (unified ? ", unified)" : ", streams)");
        sweep(what, [=] { return make_hyb(window, unified); }, op);
      }
    }
  }
}

TEST(OomHybrid, StateReadsAreAtomic) {  // S-78, plan section 9
  for (const uint32_t window : {0u, 4u}) {
    for (const bool unified : {false, true}) {
      const std::string cfg =
          " (window " + std::to_string(window) + (unified ? ", unified)" : ", streams)");
      // the states of the memory, then sequence 0 grows past them: a
      // checkpoint read truncates the attention child behind position 8
      const std::unique_ptr<memory_hybrid> src = make_hyb(window, unified);
      const std::vector<std::byte> ckpt = hyb_bytes(*src, 0, state_partial_only);
      const std::vector<std::byte> ckpt_all = hyb_bytes(*src, -1, state_partial_only);
      const std::vector<std::byte> whole = hyb_bytes(*src);
      const std::vector<std::byte> seq0 = hyb_bytes(*src, 0);
      const auto make = [=]() -> std::unique_ptr<memory_i> {
        std::unique_ptr<memory_hybrid> m = make_hyb(window, unified);
        hyb_engine e(*m);
        EXPECT_EQ(e.run(0, 9, 4), memory_status::success);
        return m;
      };
      const auto reader = [](const std::vector<std::byte>& bytes, seq_id_t seq, uint32_t flags) {
        return [&bytes, seq, flags](memory_i& m) {
          buffer_reader r(bytes);
          m.state_read(r, seq, flags);
          return true;
        };
      };
      sweep("checkpoint of sequence 0" + cfg, make, reader(ckpt, 0, state_partial_only));
      sweep("checkpoint of every sequence" + cfg, make, reader(ckpt_all, -1, state_partial_only));
      sweep("whole state" + cfg, make, reader(whole, -1, state_all));
      sweep("sequence 0 into 1" + cfg, make, reader(seq0, 1, state_all));
    }
  }
}

TEST(OomHybrid, FailedApplyLeavesTheAttentionChildIntact) {  // S-79, S-87
  // the recurrent child applies first; if the attention child then fails,
  // it is unchanged, so only H1 of the ubatch's sequence is broken and
  // seq_rm(s, -1, -1) restores every invariant (S-79)
  for (const bool unified : {true, false}) {
    SCOPED_TRACE(unified ? "unified" : "streams");
    int64_t n_attn_failed = 0;
    for (int64_t k = 0; k < max_points; ++k) {
      const std::unique_ptr<memory_hybrid> m = make_hyb(0, unified);
      batch_builder b;
      b.add_run(0, 9, 3, true);
      batch_allocr balloc;
      balloc.init(b.view(), m.get(), 3, false);
      memory_context_ptr ctx = m->init_batch(balloc, 4, false);
      ASSERT_EQ(ctx->get_status(), memory_status::success);
      const uint64_t attn_before = m->get_mem_attn()->state_digest();
      const uint64_t recr_before = m->get_mem_recr()->state_digest();
      bool ok = false;
      bool fired = false;
      {
        const alloc_failure_scope scope(k);
        ok = ctx->apply();
        fired = scope.fired();
      }
      if (!fired) {
        EXPECT_TRUE(ok);
        break;
      }
      ASSERT_FALSE(ok) << "failed allocation #" << k;
      EXPECT_EQ(m->get_mem_attn()->state_digest(), attn_before) << "failed allocation #" << k;
      EXPECT_EQ(invariants_of(*m->get_mem_attn()), "") << "failed allocation #" << k;
      EXPECT_EQ(invariants_of(*m->get_mem_recr()), "") << "failed allocation #" << k;
      if (m->get_mem_recr()->state_digest() == recr_before) {
        // the recurrent child failed: nothing changed, the context is retried
        EXPECT_EQ(invariants_of(*m), "") << "failed allocation #" << k;
        EXPECT_TRUE(ctx->apply()) << "failed allocation #" << k;
      } else {
        // the attention child failed after the recurrent child applied
        ++n_attn_failed;
        EXPECT_EQ(m->get_mem_recr()->seq_pos_max(0), 11);
        EXPECT_EQ(m->get_mem_attn()->seq_pos_max(0), 8);
        EXPECT_FALSE(ctx->apply());  // the context is broken (S-52)
        ASSERT_TRUE(m->seq_rm(0, -1, -1));
        EXPECT_EQ(invariants_of(*m), "") << "failed allocation #" << k;
        // 5 + 7 attention cells, 2 states
        EXPECT_EQ(m->get_breakdown().cells_used, 14u) << "failed allocation #" << k;
      }
      if (HasFailure()) {
        return;
      }
    }
    EXPECT_GT(n_attn_failed, 0);
  }
}

TEST(OomHybrid, FailedShiftIsResumed) {  // S-47
  // a K-shift that fails on an allocation keeps the layers it rotated and
  // resumes with the others (as for a throwing shift_fn): the retry ends
  // where a shift without a failure ends
  const auto make = [] {
    std::unique_ptr<memory_hybrid> m = make_hyb(0, true);
    m->seq_add(1, -1, -1, 3);
    return m;
  };
  uint64_t expected = 0;
  {
    const std::unique_ptr<memory_hybrid> ref = make();
    const shift_fn fn = rope_shift_fn(ref->spec());
    ASSERT_TRUE(ref->init_update(&fn, false)->apply());
    expected = ref->state_digest();
  }
  int64_t points = 0;
  for (int64_t k = 0; k < max_points; ++k) {
    const std::unique_ptr<memory_hybrid> m = make();
    const shift_fn fn = rope_shift_fn(m->spec());
    bool ok = false;
    bool fired = false;
    {
      const alloc_failure_scope scope(k);
      try {
        ok = m->init_update(&fn, false)->apply();
      } catch (const std::bad_alloc&) {
        ok = false;
      }
      fired = scope.fired();
    }
    if (!fired) {
      EXPECT_TRUE(ok);
      points = k;
      break;
    }
    EXPECT_FALSE(ok) << "failed allocation #" << k;
    EXPECT_EQ(invariants_of(*m), "") << "failed allocation #" << k;
    EXPECT_TRUE(m->init_update(&fn, false)->apply()) << "failed allocation #" << k;
    EXPECT_EQ(m->state_digest(), expected) << "failed allocation #" << k;
    if (HasFailure()) {
      return;
    }
  }
  EXPECT_GT(points, 0);
}

// --- kv_iswa ----------------------------------------------------------------------

TEST(OomIswa, CheckpointRestoreIsAtomic) {  // S-55, S-87
  model_memory_spec spec = small_spec();
  spec.layers[1].kind = layer_kind::attn_swa;
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  for (const bool unified : {true, false}) {
    memory_params p = small_params(64, 2, unified);
    p.n_ubatch = 4;
    const auto make_base = [=]() {
      auto m = std::make_unique<kv_cache_iswa>(spec, p);
      run(*m, 2, 4, 0, 0, 12);
      run(*m, 2, 4, 1, 0, 3);
      return m;
    };
    const std::vector<std::byte> ckpt = hyb_bytes(*make_base(), 0, state_partial_only);
    const std::vector<std::byte> ckpt_all = hyb_bytes(*make_base(), -1, state_partial_only);
    const auto make = [=]() -> std::unique_ptr<memory_i> {
      std::unique_ptr<kv_cache_iswa> m = make_base();
      run(*m, 2, 4, 0, 12, 16);  // the base child is truncated behind 11 by the restore
      run(*m, 2, 4, 1, 3, 4);
      return m;
    };
    const std::string cfg = unified ? " (unified)" : " (streams)";
    sweep("checkpoint of sequence 0" + cfg, make, [&](memory_i& m) {
      buffer_reader r(ckpt);
      m.state_read(r, 0, state_partial_only);
      return m.seq_pos_max(0) == 11;
    });
    sweep("checkpoint of every sequence" + cfg, make, [&](memory_i& m) {
      buffer_reader r(ckpt_all);
      m.state_read(r, -1, state_partial_only);
      return m.seq_pos_max(0) == 11 && m.seq_pos_max(1) == 2;
    });
  }
}

TEST(OomIswa, SequenceOperationsAreAtomic) {  // V2, S-87
  model_memory_spec spec = small_spec();
  spec.layers[1].kind = layer_kind::attn_swa;
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  const std::vector<std::pair<std::string, op_fn>> ops = {
      {"seq_rm", [](memory_i& m) { return m.seq_rm(0, 2, 6); }},
      {"seq_cp", [](memory_i& m) { return (m.seq_cp(0, 1, -1, -1), true); }},
      {"seq_keep", [](memory_i& m) { return (m.seq_keep(1), true); }},
      {"seq_add", [](memory_i& m) { return (m.seq_add(0, 3, -1, 5), true); }},
      {"seq_div", [](memory_i& m) { return (m.seq_div(2, -1, -1, 2), true); }},
  };
  for (const bool unified : {true, false}) {
    memory_params p = small_params(64, 3, unified);
    p.n_ubatch = 4;
    for (const auto& [name, op] : ops) {
      sweep(
          name + (unified ? " (unified)" : " (streams)"),
          [=]() -> std::unique_ptr<memory_i> {
            auto m = std::make_unique<kv_cache_iswa>(spec, p);
            run(*m, 3, 4, 0, 0, 9);
            run(*m, 3, 4, 1, 0, 5);
            run(*m, 3, 4, 2, 0, 7);
            return m;
          },
          op);
    }
  }
}

// --- batch_allocr -----------------------------------------------------------------

TEST(OomBatchAllocr, InitOfALargerBatchReportsTheFailure) {  // review M10
  // split_reset() is noexcept: init() sizes the flags of the tokens, so an
  // allocation failure throws from init() instead of terminating
  batch_builder small;
  small.add_run(0, 0, 2, true);
  batch_builder large;
  large.add_run(0, 0, 200, true);  // more flags than the 64 of one word
  const batch_view small_view = small.view();
  const batch_view large_view = large.view();
  int64_t points = 0;
  for (int64_t k = 0; k < max_points; ++k) {
    batch_allocr balloc;
    balloc.init(small_view, nullptr, 1, false);
    bool threw = false;
    bool fired = false;
    {
      const alloc_failure_scope scope(k);
      try {
        balloc.init(large_view, nullptr, 1, false);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      fired = scope.fired();
    }
    if (!fired) {
      EXPECT_FALSE(threw);
      EXPECT_EQ(balloc.n_tokens(), 200u);
      points = k;
      break;
    }
    EXPECT_TRUE(threw) << "failed allocation #" << k;
    EXPECT_EQ(balloc.n_tokens(), 0u) << "failed allocation #" << k;
    balloc.init(large_view, nullptr, 1, false);
    balloc.split_reset();
    EXPECT_EQ(balloc.split_simple(256).n_tokens, 200u) << "failed allocation #" << k;
  }
  EXPECT_GT(points, 0);
}

}  // namespace
}  // namespace babe::kv::test
