// Out-of-memory injection on the built-in memories (review M10, semantics.md
// S-87): every allocation of an operation is failed in turn, and after each
// failure the memory must be unchanged (V2, the strong guarantee) with every
// invariant intact. Covers the sequence operations and the batch path of
// kv_cache, the apply() and prepare_apply() of kv_cache and memory_recurrent
// (a retry after a failure must give the context views of a run without
// one, S-89), the composite operations of memory_hybrid (seq_keep across
// streams, the atomic checkpoint restore, the atomic apply() of both
// children, S-79), the checkpoint restore and the apply() of kv_iswa and
// batch_allocr::init. Every allocation of this executable goes through the
// replaceable operator new of alloc_failure.cpp.
#include <gtest/gtest.h>

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/rope_shift.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "alloc_failure.hpp"
#include "batch_builder.hpp"
#include "hybrid_test_util.hpp"
#include "kv_test_util.hpp"
#include "recurrent_test_util.hpp"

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

// Upper bound on the layer ids of the specs of these tests.
constexpr int32_t max_layers = 8;

/// FNV-1a over the f32 elements of a view (any strides); other types are
/// only described by their shape.
uint64_t content_hash(const tensor_view& t) {
  uint64_t h = 1469598103934665603ULL;
  if (t.data == nullptr || t.type != dtype::f32) {
    return h;
  }
  const auto* base = static_cast<const std::byte*>(t.data);
  for (int64_t i3 = 0; i3 < t.ne[3]; ++i3) {
    for (int64_t i2 = 0; i2 < t.ne[2]; ++i2) {
      for (int64_t i1 = 0; i1 < t.ne[1]; ++i1) {
        for (int64_t i0 = 0; i0 < t.ne[0]; ++i0) {
          const size_t off = static_cast<size_t>(i0) * t.nb[0] + static_cast<size_t>(i1) * t.nb[1] +
                             static_cast<size_t>(i2) * t.nb[2] + static_cast<size_t>(i3) * t.nb[3];
          uint32_t bits = 0;
          std::memcpy(&bits, base + off, sizeof(bits));
          h = (h ^ bits) * 1099511628211ULL;
        }
      }
    }
  }
  return h;
}

/// Shape, strides, offset from `origin` and content of a view.
void describe(std::ostringstream& os, const tensor_view& t, const void* origin) {
  if (t.data == nullptr) {
    os << " null";
    return;
  }
  os << " [" << t.ne[0] << ',' << t.ne[1] << ',' << t.ne[2] << ',' << t.ne[3] << "]/[" << t.nb[0]
     << ',' << t.nb[1] << ',' << t.nb[2] << ',' << t.nb[3] << "]@"
     << (origin != nullptr
             ? static_cast<const std::byte*>(t.data) - static_cast<const std::byte*>(origin)
             : 0)
     << '#' << content_hash(t);
}

/// What an engine reads from the attention view of the current ubatch.
void attn_views(std::ostringstream& os, const attn_context_i& a) {
  os << "attn n_stream " << a.n_stream() << '\n';
  for (uint32_t s = 0; s < a.n_stream(); ++s) {
    os << " stream " << s << " tokens";
    for (const uint32_t t : a.stream_tokens(s)) {
      os << ' ' << t;
    }
    os << " slot";
    for (const uint32_t i : a.slot_indices(s)) {
      os << ' ' << i;
    }
    os << '\n';
  }
  for (int32_t il = 0; il < max_layers; ++il) {
    if (!a.has_layer(il)) {
      continue;
    }
    const uint32_t n_kv = a.get_n_kv(il);
    os << " layer " << il << " n_kv " << n_kv << '\n';
    const void* k0 = a.get_k(il, 0).data;
    const void* v0 = a.get_v(il, 0).data;
    for (uint32_t s = 0; s < a.n_stream(); ++s) {
      os << "  k" << s;
      describe(os, a.get_k(il, s), k0);
      os << " v" << s;
      describe(os, a.get_v(il, s), v0);
      const size_t n_tok = a.stream_tokens(s).size();
      std::vector<float> mask(n_tok * n_kv + 1, 1.0F);
      os << " mask " << a.set_input_kq_mask(il, s, mask.data(), n_kv, mask_flags{});
      os << '#'
         << content_hash(tensor_view::contiguous(mask.data(), dtype::f32,
                                                 {static_cast<int64_t>(mask.size()), 1, 1, 1}))
         << '\n';
    }
  }
}

/// What an engine reads from the recurrent view of the current ubatch.
void recr_views(std::ostringstream& os, const recr_context_i& r) {
  os << "recr n_seqs " << r.n_seqs() << " cell/s_copy";
  for (uint32_t i = 0; i <= r.n_seqs(); ++i) {  // one behind: -1
    os << ' ' << r.cell(i) << '/' << r.s_copy(i);
  }
  os << '\n';
  for (int32_t il = 0; il < max_layers; ++il) {
    if (!r.has_layer(il)) {
      continue;
    }
    os << " layer " << il << " r";
    describe(os, r.get_r(il), nullptr);
    os << " s";
    describe(os, r.get_s(il), nullptr);
    os << '\n';
  }
}

/// Every view of the current ubatch of a batch context that an engine reads
/// (S-89): the attention view (stream tokens, slot indices, n_kv, K/V views
/// with their content, the KQ mask) and the recurrent view (cell, s_copy,
/// r/s with their content), of the context and of every child of a
/// composite context.
std::string views_of(memory_context_i& ctx) {
  std::ostringstream os;
  if (const attn_context_i* a = ctx.attn(); a != nullptr) {
    attn_views(os, *a);
  }
  if (const recr_context_i* r = ctx.recr(); r != nullptr) {
    recr_views(os, *r);
  }
  if (const auto* cc = dynamic_cast<const composite_context*>(&ctx); cc != nullptr) {
    for (size_t i = 0; i < cc->n_children(); ++i) {
      os << "child " << i << '\n';
      const memory_context_i* c = cc->child_context(i);
      if (const auto* a = dynamic_cast<const attn_context_i*>(c); a != nullptr) {
        attn_views(os, *a);
      }
      if (const auto* r = dynamic_cast<const recr_context_i*>(c); r != nullptr) {
        recr_views(os, *r);
      }
    }
  }
  return os.str();
}

/// Where sweep_apply injects the failure.
enum class fail_in {
  apply,          // ctx.apply(), retried by ctx.apply()
  prepare_apply,  // composable_i::prepare_apply(ctx), then prepared again and applied
};

/// For every ubatch u of the batch that `fill` builds and every allocation k
/// of its apply() (or prepare_apply()): a fresh memory, the ubatches before
/// u applied, then apply() (prepare_apply()) of u with the k-th allocation
/// failing. The failure must leave the memory unchanged with every
/// invariant intact (also the composite's: H1 of a hybrid); the retry of the
/// same context must apply (after a failed prepare_apply(): prepare again,
/// then apply without allocating), the views of the context must be those
/// of a run without a failure (S-89), and the rest of the batch must end
/// where a run without a failure ends, with the same views. Returns the
/// number of failure points.
int64_t sweep_apply(const std::string& what, const make_fn& make,
                    const std::function<void(batch_builder&)>& fill, uint32_t n_seq_max,
                    uint32_t n_ubatch, fail_in where = fail_in::apply) {
  batch_builder b;
  fill(b);
  uint64_t expected = 0;
  std::vector<std::string> expected_views;  // per ubatch, after its apply()
  {
    const std::unique_ptr<memory_i> m = make();
    batch_allocr balloc;
    balloc.init(b.view(), m.get(), n_seq_max, false);
    memory_context_ptr ctx = m->init_batch(balloc, n_ubatch, false);
    EXPECT_EQ(ctx->get_status(), memory_status::success) << what;
    do {
      EXPECT_TRUE(ctx->apply()) << what;
      expected_views.push_back(views_of(*ctx));
    } while (ctx->next());
    expected = m->state_digest();
  }
  const size_t n_ub = expected_views.size();
  int64_t points = 0;
  for (size_t u = 0; u < n_ub; ++u) {
    for (int64_t k = 0; k < max_points; ++k) {
      const std::unique_ptr<memory_i> m = make();
      auto* comp = dynamic_cast<detail::composable_i*>(m.get());
      if (comp == nullptr) {
        ADD_FAILURE() << what << ": not composable";
        return points;
      }
      batch_allocr balloc;
      balloc.init(b.view(), m.get(), n_seq_max, false);
      memory_context_ptr ctx = m->init_batch(balloc, n_ubatch, false);
      if (ctx->get_status() != memory_status::success) {
        ADD_FAILURE() << what;
        return points;
      }
      for (size_t v = 0; v < u; ++v) {
        EXPECT_TRUE(ctx->apply()) << what;
        EXPECT_TRUE(ctx->next()) << what;
      }
      const uint64_t before = m->state_digest();
      bool ok = false;
      bool threw = false;
      bool fired = false;
      {
        const alloc_failure_scope scope(k);
        if (where == fail_in::apply) {
          ok = ctx->apply();
        } else {
          try {
            ok = comp->prepare_apply(*ctx);
          } catch (const std::bad_alloc&) {
            threw = true;
          }
        }
        fired = scope.fired();
      }
      const std::string at = what + (where == fail_in::apply ? "" : ", prepare_apply") +
                             ", ubatch " + std::to_string(u) + ", failed allocation #" +
                             std::to_string(k);
      if (!fired) {
        EXPECT_TRUE(ok) << at;
        points += k;
        break;
      }
      if (where == fail_in::apply) {
        EXPECT_FALSE(ok) << at;
      } else {
        EXPECT_TRUE(threw) << at;
      }
      EXPECT_EQ(m->state_digest(), before) << at << " changed the memory";
      EXPECT_EQ(invariants_of(*m), "") << at;
      if (where == fail_in::apply) {
        // nothing changed: the same context applies on a retry
        EXPECT_TRUE(ctx->apply()) << at;
      } else {
        // a preparation after a failed one is complete: apply() does not
        // allocate any more
        EXPECT_TRUE(comp->prepare_apply(*ctx)) << at;
        bool retry_fired = false;
        {
          const alloc_failure_scope scope(0);
          EXPECT_TRUE(ctx->apply()) << at;
          retry_fired = scope.fired();
        }
        EXPECT_FALSE(retry_fired) << at << ": the prepared apply() allocated";
      }
      EXPECT_EQ(views_of(*ctx), expected_views[u]) << at << ": views after the retry";
      for (size_t v = u + 1; ctx->next(); ++v) {
        EXPECT_TRUE(ctx->apply()) << at;
        EXPECT_EQ(views_of(*ctx), v < n_ub ? expected_views[v] : std::string()) << at;
      }
      EXPECT_EQ(m->state_digest(), expected) << at;
      EXPECT_EQ(invariants_of(*m), "") << at;
      if (::testing::Test::HasFailure()) {
        return points;
      }
    }
  }
  EXPECT_GT(points, 0) << what;
  return points;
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

TEST(OomKvCache, FailedApplyOrPreparationIsRetriedWithTheSameViews) {  // S-87, S-89
  // every allocation of apply() and of prepare_apply() of every ubatch: the
  // retry gives the slot, the stream maps, n_kv and the K/V views of a run
  // without a failure
  for (const fail_in where : {fail_in::apply, fail_in::prepare_apply}) {
    for (const bool unified : {true, false}) {
      sweep_apply(
          unified ? "kv_cache (unified)" : "kv_cache (streams)",
          [unified]() -> std::unique_ptr<memory_i> { return make_kv(unified); },
          [](batch_builder& b) { b.add_run(0, 9, 3).add_run(2, 7, 2, true); }, 3, 2, where);
    }
    sweep_apply(
        "kv_cache (reuse of masked cells)",
        []() -> std::unique_ptr<memory_i> { return make_swa_kv(); },
        [](batch_builder& b) { b.add_run(0, 2, 3, true); }, 2, 2, where);
  }
}

// --- memory_recurrent -------------------------------------------------------------

/// Sequences 2 / 0 / 1 with 3 / 4 / 2 tokens (cells 0 / 1 / 2, recr_engine
/// data); with `drop`, sequence 2 is removed again, so that the next ubatch
/// of sequences 0 and 1 moves their states (reorder).
std::unique_ptr<memory_recurrent> make_recr(bool drop) {
  auto m = std::make_unique<memory_recurrent>(recr_spec(), recr_params(3));
  recr_engine e(*m);
  for (const auto& [s, n] : {std::pair<seq_id_t, uint32_t>{2, 3}, {0, 4}, {1, 2}}) {
    batch_builder b;
    b.add_run(s, 0, n, true);
    EXPECT_EQ(e.decode(b), memory_status::success);
  }
  if (drop) {
    EXPECT_TRUE(m->seq_rm(2, -1, -1));
  }
  return m;
}

TEST(OomRecurrent, FailedApplyOrPreparationIsRetriedWithTheSameViews) {  // S-64, S-89
  // every allocation of apply() and of prepare_apply() of every ubatch: the
  // memory is unchanged, and the retry gives the cells, the sources and the
  // state rows of a run without a failure (before the fix, a failure after
  // the plan was made left it marked ready without the views: the retry
  // reported cell() == -1)
  for (const fail_in where : {fail_in::apply, fail_in::prepare_apply}) {
    sweep_apply(
        "recurrent (new sequences)",
        []() -> std::unique_ptr<memory_i> {
          return std::make_unique<memory_recurrent>(recr_spec(), recr_params(2));
        },
        [](batch_builder& b) { b.add_run(0, 0, 2).add_run(1, 0, 2, true); }, 2, 16, where);
    for (const bool drop : {false, true}) {
      sweep_apply(
          drop ? "recurrent (reorder)" : "recurrent (continued)",
          [drop]() -> std::unique_ptr<memory_i> { return make_recr(drop); },
          [](batch_builder& b) { b.add_run(0, 4, 2).add_run(1, 2, 2, true); }, 3, 2, where);
    }
    sweep_apply(
        "recurrent (copy-on-write)",
        []() -> std::unique_ptr<memory_i> {
          std::unique_ptr<memory_recurrent> m = make_recr(true);
          m->seq_cp(0, 2, -1, -1);
          return m;
        },
        [](batch_builder& b) { b.add_run(0, 4, 2).add_run(2, 4, 2, true); }, 3, 2, where);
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

TEST(OomHybrid, FailedApplyChangesNothingAndCanBeRetried) {  // S-79, S-87
  // both children reserve what their apply allocates before the first one
  // applies: a failed allocation changes neither child, H1 holds and the
  // same context applies on a retry, with the views of both children of a
  // run without a failure (S-89); also when the preparation itself fails
  for (const fail_in where : {fail_in::apply, fail_in::prepare_apply}) {
    for (const uint32_t window : {0u, 4u}) {
      for (const bool unified : {true, false}) {
        const std::string what =
            "hybrid (window " + std::to_string(window) + (unified ? ", unified)" : ", streams)");
        sweep_apply(
            what, [=]() -> std::unique_ptr<memory_i> { return make_hyb(window, unified); },
            [](batch_builder& b) { b.add_run(0, 9, 3).add_run(2, 7, 2, true); }, 3, 2, where);
        // sequence 1 is gone: the recurrent child moves the state of
        // sequence 2 next to that of sequence 0 (reorder)
        sweep_apply(
            what + " reorder",
            [=]() -> std::unique_ptr<memory_i> {
              std::unique_ptr<memory_hybrid> m = make_hyb(window, unified);
              EXPECT_TRUE(m->seq_rm(1, -1, -1));
              return m;
            },
            [](batch_builder& b) { b.add_run(0, 9, 2).add_run(2, 7, 2, true); }, 3, 2, where);
      }
    }
    sweep_apply(
        "hybrid (new sequences)",
        []() -> std::unique_ptr<memory_i> {
          return std::make_unique<memory_hybrid>(hyb_spec(0), hyb_params(32, 2, false));
        },
        [](batch_builder& b) { b.add_run(0, 0, 2).add_run(1, 0, 2, true); }, 2, 16, where);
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

TEST(OomIswa, FailedApplyChangesNothingAndCanBeRetried) {  // S-79, S-87
  // the base child applies first; the SWA child's apply allocates as well
  // (and reuses masked cells): both reserve before the first one applies,
  // so a failed allocation changes neither child
  model_memory_spec spec = small_spec();
  spec.layers[1].kind = layer_kind::attn_swa;
  spec.swa = swa_type::standard;
  spec.n_swa = 4;
  // (the views of both children after the retry are those of a run without
  // a failure, S-89; also when the preparation itself fails)
  for (const fail_in where : {fail_in::apply, fail_in::prepare_apply}) {
    for (const bool unified : {true, false}) {
      memory_params p = small_params(64, 3, unified);
      p.n_ubatch = 4;
      sweep_apply(
          unified ? "kv_iswa (unified)" : "kv_iswa (streams)",
          [=]() -> std::unique_ptr<memory_i> {
            auto m = std::make_unique<kv_cache_iswa>(spec, p);
            run(*m, 3, 4, 0, 0, 9);
            run(*m, 3, 4, 1, 0, 5);
            run(*m, 3, 4, 2, 0, 7);
            // the SWA child already reuses masked cells
            EXPECT_LT(m->get_swa()->get_breakdown().cells_used,
                      m->get_base()->get_breakdown().cells_used);
            return m;
          },
          [](batch_builder& b) { b.add_run(0, 9, 3).add_run(2, 7, 2, true); }, 3, 2, where);
    }
  }
}

TEST(OomContexts, ApplyAfterPrepareApplyDoesNotAllocate) {  // S-79, S-87
  // composable_i::prepare_apply reserves everything apply() allocates: with
  // every allocation failing, the prepared apply() still succeeds (kv_cache
  // with reuse, kv_iswa, and the hybrid with the reorder and copy-on-write
  // of its recurrent child)
  model_memory_spec iswa_spec = small_spec();
  iswa_spec.layers[1].kind = layer_kind::attn_swa;
  iswa_spec.swa = swa_type::standard;
  iswa_spec.n_swa = 4;
  memory_params iswa_p = small_params(64, 3, true);
  iswa_p.n_ubatch = 4;
  const std::vector<std::pair<std::string, make_fn>> mems = {
      {"kv_cache", [] { return std::unique_ptr<memory_i>(make_swa_kv()); }},
      {"kv_iswa",
       [=]() -> std::unique_ptr<memory_i> {
         auto m = std::make_unique<kv_cache_iswa>(iswa_spec, iswa_p);
         run(*m, 3, 4, 0, 0, 9);
         run(*m, 3, 4, 1, 0, 5);
         run(*m, 3, 4, 2, 0, 7);
         return m;
       }},
      {"hybrid", [] { return std::unique_ptr<memory_i>(make_hyb(4, true)); }},
      {"hybrid (streams)", [] { return std::unique_ptr<memory_i>(make_hyb(0, false)); }},
  };
  for (const auto& [name, make] : mems) {
    SCOPED_TRACE(name);
    const std::unique_ptr<memory_i> m = make();
    auto* comp = dynamic_cast<detail::composable_i*>(m.get());
    ASSERT_NE(comp, nullptr);
    batch_builder b;
    if (name == "kv_cache") {
      b.add_run(0, 2, 3, true);  // reuses masked cells of sequence 1
    } else {
      // sequence 1 continues on a copy of sequence 0 (copy-on-write of the
      // shared recurrent state)
      m->seq_cp(0, 1, -1, -1);
      b.add_run(0, 9, 2).add_run(1, 9, 2, true);
    }
    batch_allocr balloc;
    balloc.init(b.view(), m.get(), name == "kv_cache" ? 2 : 3, false);
    memory_context_ptr ctx = m->init_batch(balloc, 2, false);
    ASSERT_EQ(ctx->get_status(), memory_status::success);
    int n = 0;
    do {
      ASSERT_TRUE(comp->prepare_apply(*ctx));
      ASSERT_TRUE(comp->prepare_apply(*ctx));  // a second preparation reserves nothing new
      bool ok = false;
      bool fired = false;
      {
        const alloc_failure_scope scope(0);
        ok = ctx->apply();
        fired = scope.fired();
      }
      EXPECT_TRUE(ok) << "ubatch " << n;
      EXPECT_FALSE(fired) << "ubatch " << n;
      EXPECT_FALSE(comp->prepare_apply(*ctx));  // applied: nothing to prepare
      EXPECT_EQ(invariants_of(*m), "");
      ++n;
    } while (ctx->next());
    EXPECT_GE(n, 2);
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
