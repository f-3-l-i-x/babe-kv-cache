// Unit tests of memory_recurrent (docs/plan.md section 8, M9; llama.cpp
// behaviour verified in docs/llama-verification.md part 2, section B;
// deviations S-07, S-64 ff.).
#include <gtest/gtest.h>

#include <babe_kv/allocator.hpp>
#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/tensor.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "batch_builder.hpp"
#include "recurrent_test_util.hpp"

namespace babe::kv::test {

struct memory_recurrent_access {
  static std::vector<memory_recurrent::cell>& cells(memory_recurrent& m) { return m.cells_; }
  static uint32_t& used(memory_recurrent& m) { return m.used_; }
  static uint32_t& head(memory_recurrent& m) { return m.head_; }
};

namespace {

template <class F>
errc code_of(const F& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

// The observable state: digest and payload of the whole memory.
struct snapshot {
  uint64_t digest;
  std::vector<std::byte> bytes;
  bool operator==(const snapshot&) const = default;
};
snapshot snap(const memory_recurrent& m) {
  return {m.state_digest(), recr_bytes(m)};
}

// n tokens of seq starting at p0, in one batch
void run(recr_engine& e, seq_id_t seq, pos_t p0, uint32_t n) {
  batch_builder b;
  b.add_run(seq, p0, n, true);
  ASSERT_EQ(e.decode(b), memory_status::success);
}

const float* row_of(const tensor_view& t, int32_t c) {
  return reinterpret_cast<const float*>(t.row(c));
}

// ---------------------------------------------------------------------------
// construction (B1, B2)

TEST(Recurrent, SizeTensorsAndInfo) {
  const model_memory_spec spec = recr_spec();
  memory_recurrent m(spec, recr_params(3));
  EXPECT_EQ(m.get_size(), 3u);  // max(1, n_seq_max)
  EXPECT_EQ(m.layer_ids(), (std::vector<int32_t>{1, 2}));
  EXPECT_FALSE(m.has_layer(0));
  const tensor_view r1 = m.r_tensor(1);
  EXPECT_EQ(r1.type, dtype::f32);
  EXPECT_EQ(r1.ne[0], 3);
  EXPECT_EQ(r1.ne[1], 3);
  EXPECT_EQ(m.s_tensor(2).ne[0], 4);
  EXPECT_EQ(m.r_tensor(0).data, nullptr);
  const memory_breakdown b = m.get_breakdown();
  EXPECT_EQ(b.r_bytes, size_t{3 + 2} * 3 * sizeof(float));
  EXPECT_EQ(b.s_bytes, size_t{5 + 4} * 3 * sizeof(float));
  EXPECT_EQ(b.k_bytes + b.v_bytes, 0u);
  EXPECT_EQ(b.per_layer, (std::vector<size_t>{size_t{8} * 3 * 4, size_t{6} * 3 * 4}));
  EXPECT_EQ(b.r_bytes + b.s_bytes, spec.estimate_bytes(recr_params(3)));
  EXPECT_EQ(b.cells_total, 3u);
  EXPECT_EQ(b.cells_used, 0u);
  // zeroed on creation
  for (const int32_t il : m.layer_ids()) {
    for (const tensor_view& t : {m.r_tensor(il), m.s_tensor(il)}) {
      for (int64_t c = 0; c < t.ne[1]; ++c) {
        for (int64_t d = 0; d < t.ne[0]; ++d) {
          EXPECT_EQ(row_of(t, static_cast<int32_t>(c))[d], 0.0F);
        }
      }
    }
  }
  const memory_info& info = m.info();
  EXPECT_EQ(info.name, "recurrent");
  EXPECT_EQ(info.kind, memory_kind::recurrent);
  EXPECT_EQ(info.state_format_id, "babe.recurrent.1");
  EXPECT_EQ(info.caps,
            cap_recurrent | cap_seq_cp | cap_shift | cap_state_io | cap_seq_add | cap_composable);
  EXPECT_EQ(info.n_stream, 1u);
  EXPECT_TRUE(m.get_can_shift());
  EXPECT_EQ(m.init_update(nullptr, false)->get_status(), memory_status::no_update);
  EXPECT_FALSE(m.init_update(nullptr, false)->apply());
  EXPECT_TRUE(m.pending_shift_is_noop());
  m.check_invariants();

  // rs_size overrides the cell count; it must hold every sequence (B1)
  EXPECT_EQ(memory_recurrent(spec, recr_params(2, 5)).get_size(), 5u);
  EXPECT_EQ(memory_recurrent(spec, recr_params(1)).get_size(), 1u);
  EXPECT_EQ(code_of([&] { memory_recurrent bad(spec, recr_params(3, 2)); }), errc::invalid_arg);
  // a selected layer must be recurrent
  EXPECT_EQ(code_of([&] {
              memory_recurrent bad(spec, recr_params(), [](int32_t il) { return il != 2; });
            }),
            errc::invalid_arg);
  memory_recurrent only1(spec, recr_params(), [](int32_t il) { return il == 1; });
  EXPECT_EQ(only1.layer_ids(), (std::vector<int32_t>{1}));
}

// Counts the bytes a memory allocates through memory_params::alloc.
struct counting_allocator final : allocator_i {
  size_t total = 0;
  void* allocate(size_t bytes, size_t align) override {
    total += bytes;
    return default_allocator().allocate(bytes, align);
  }
  void release(void* p, size_t bytes) noexcept override { default_allocator().release(p, bytes); }
  [[nodiscard]] bool returns_zeroed() const noexcept override {
    return default_allocator().returns_zeroed();
  }
};

TEST(Recurrent, BufferHoldsExactlyTheAlignedTensors) {
  counting_allocator a;
  memory_params p = recr_params(3);
  p.alloc = &a;
  { const memory_recurrent m(recr_spec(), p); }
  // 3 cells: r1 3*3*4 = 36, s1 5*3*4 = 60, r2 2*3*4 = 24, s2 4*3*4 = 48
  // bytes, each tensor padded to 64 bytes
  EXPECT_EQ(a.total, 4u * buffer_alignment);
}

// ---------------------------------------------------------------------------
// placement, zeroing, copy-on-write, reorder (B4)

TEST(Recurrent, OneStatePerSequence) {
  memory_recurrent m(recr_spec(), recr_params(2));
  recr_engine e(m);
  for (pos_t p = 0; p < 60; p += 15) {
    run(e, 0, p, 15);
  }
  EXPECT_EQ(m.seq_pos_min(0), 59);
  EXPECT_EQ(m.seq_pos_max(0), 59);
  EXPECT_EQ(m.seq_pos_max(1), -1);
  EXPECT_EQ(m.tail(0), 0);
  EXPECT_EQ(m.get_used(), 1u);
  e.check();
  m.check_invariants();
}

TEST(Recurrent, NewStateIsZeroedInApply) {
  memory_recurrent m(recr_spec(), recr_params(2));
  // garbage in every row, as if a previous user left it there
  for (const int32_t il : m.layer_ids()) {
    for (const tensor_view& t : {m.r_tensor(il), m.s_tensor(il)}) {
      for (int64_t c = 0; c < t.ne[1]; ++c) {
        auto* row = reinterpret_cast<float*>(t.row(c));
        for (int64_t d = 0; d < t.ne[0]; ++d) {
          row[d] = std::numeric_limits<float>::quiet_NaN();
        }
      }
    }
  }
  batch_builder b;
  b.add_run(1, 0, 4, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  recr_context_i* r = ctx->recr();
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->get_r(1).data, nullptr);  // no views before apply (L1)
  EXPECT_EQ(r->cell(0), -1);
  ASSERT_TRUE(ctx->apply());
  ASSERT_EQ(r->n_seqs(), 1u);
  const int32_t c = r->cell(0);
  EXPECT_EQ(c, m.tail(1));
  EXPECT_EQ(r->s_copy(0), -1);  // zeroed (llama.cpp: rs_z)
  for (const int32_t il : m.layer_ids()) {
    for (const tensor_view& t : {r->get_r(il), r->get_s(il)}) {
      for (int64_t d = 0; d < t.ne[0]; ++d) {
        EXPECT_EQ(row_of(t, c)[d], 0.0F);
      }
    }
  }
  // the other row is left alone
  const int32_t other = 1 - c;
  EXPECT_TRUE(std::isnan(row_of(m.r_tensor(1), other)[0]));
  // a second ubatch of the same sequence keeps the state in place
  recr_engine e(m);
  e.fold(*ctx);
  run(e, 1, 4, 3);
  EXPECT_EQ(m.tail(1), c);
  e.check();
}

TEST(Recurrent, CopyOnWriteLeavesTheOriginalUntouched) {
  memory_recurrent m(recr_spec(), recr_params(3));
  recr_engine e(m);
  run(e, 0, 0, 5);
  const int32_t c0 = m.tail(0);
  m.seq_cp(0, 1, -1, -1);
  e.on_seq_cp(0, 1);
  EXPECT_EQ(m.tail(1), c0);  // shared, no copy yet
  EXPECT_EQ(m.cell_at(static_cast<uint32_t>(c0)).seq_count(), 2u);
  EXPECT_EQ(m.seq_pos_max(1), 4);
  EXPECT_EQ(m.get_used(), 1u);
  m.check_invariants();
  const std::vector<float> orig(row_of(m.s_tensor(1), c0), row_of(m.s_tensor(1), c0) + 5);

  batch_builder b;
  b.add(5, {1}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 3, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_TRUE(ctx->apply());
  recr_context_i* r = ctx->recr();
  const int32_t c1 = r->cell(0);
  EXPECT_NE(c1, c0);
  EXPECT_EQ(r->s_copy(0), c0);  // copied on write from the shared cell
  // the copy holds the original state before the engine writes
  for (uint32_t d = 0; d < 5; ++d) {
    EXPECT_EQ(row_of(m.s_tensor(1), c1)[d], orig[d]);
  }
  e.fold(*ctx);
  // the change to the copy leaves the original untouched
  for (uint32_t d = 0; d < 5; ++d) {
    EXPECT_EQ(row_of(m.s_tensor(1), c0)[d], orig[d]);
    EXPECT_NE(row_of(m.s_tensor(1), c1)[d], orig[d]);
  }
  EXPECT_EQ(m.tail(0), c0);
  EXPECT_EQ(m.cell_at(static_cast<uint32_t>(c0)).seq_count(), 1u);
  EXPECT_EQ(m.seq_pos_max(0), 4);
  EXPECT_EQ(m.seq_pos_max(1), 5);
  EXPECT_EQ(m.get_used(), 2u);
  e.check();
  // the original owns its cell again: no copy for sequence 0
  run(e, 0, 5, 2);
  EXPECT_EQ(m.tail(0), c0);
  e.check();
  m.check_invariants();
}

TEST(Recurrent, FindSlotReordersIntoAContiguousBlock) {
  memory_recurrent m(recr_spec(), recr_params(4));
  recr_engine e(m);
  run(e, 2, 0, 3);  // -> cell 0
  run(e, 1, 0, 2);  // -> cell 1
  ASSERT_EQ(m.tail(2), 0);
  ASSERT_EQ(m.tail(1), 1);
  const snapshot before = snap(m);

  // one ubatch with the sets {1}, {2}: they go to cells head + 0, head + 1
  // in ubatch order, so the two states swap their cells (B4 step 6)
  batch_builder b;
  b.add(2, {1}).add(3, {2}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 4, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_EQ(snap(m), before);  // V1
  const ubatch& ub = ctx->get_ubatch();
  ASSERT_EQ(ub.n_seqs, 2u);
  ASSERT_EQ(ub.seq_id[0][0], 1);
  const std::vector<float> s1(row_of(m.s_tensor(2), 1), row_of(m.s_tensor(2), 1) + 4);
  const std::vector<float> s2(row_of(m.s_tensor(2), 0), row_of(m.s_tensor(2), 0) + 4);
  ASSERT_TRUE(ctx->apply());
  EXPECT_EQ(m.tail(1), 0);
  EXPECT_EQ(m.tail(2), 1);
  EXPECT_EQ(m.get_head(), 0u);
  const auto* r = dynamic_cast<memory_recurrent_context*>(ctx.get());
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->slot().head, 0u);
  EXPECT_EQ(r->slot().n, 2u);
  EXPECT_EQ(r->slot().src0, (std::vector<int32_t>{1, 0}));
  // the rows moved with the states (before the engine writes)
  for (uint32_t d = 0; d < 4; ++d) {
    EXPECT_EQ(row_of(m.s_tensor(2), 0)[d], s1[d]);
    EXPECT_EQ(row_of(m.s_tensor(2), 1)[d], s2[d]);
  }
  for (uint32_t k = 0; k < 2; ++k) {
    const seq_id_t q = ub.seq_id_unq[k];
    EXPECT_EQ(ctx->recr()->cell(k), m.tail(q));
    EXPECT_EQ(ctx->recr()->s_copy(k), q == 1 ? 1 : 0);
  }
  e.fold(*ctx);
  e.check();
  m.check_invariants();
}

TEST(Recurrent, HeadHeuristicAndCopyOnWriteIntoAFreeCell) {
  memory_recurrent m(recr_spec(), recr_params(4));
  recr_engine e(m);
  run(e, 0, 0, 2);  // cell 0
  run(e, 1, 0, 2);  // cell 1
  run(e, 2, 0, 2);  // cell 2
  EXPECT_EQ(m.get_head(), 2u);
  ASSERT_TRUE(m.seq_rm(0, -1, -1));
  e.on_drop(0);
  EXPECT_EQ(m.get_head(), 0u);  // the freed cell
  m.seq_cp(2, 3, -1, -1);
  e.on_seq_cp(2, 3);
  // sequence 3 needs its own cell: the first free one from the head (0)
  run(e, 3, 2, 1);
  EXPECT_EQ(m.tail(3), 0);
  EXPECT_EQ(m.tail(2), 2);
  e.check();
  m.check_invariants();
}

// find_slot's head heuristic (B4): head > used + 2 * n_seqs restarts the
// search for an empty cell at 0; the cell indices match llama.cpp (S-64).
TEST(Recurrent, HeadHeuristicRestartsAtZero) {
  memory_recurrent m(recr_spec(), recr_params(5, 8));
  recr_engine e(m);
  for (seq_id_t s = 0; s < 5; ++s) {
    run(e, s, 0, 2);  // cells 0..4, head 4
  }
  for (seq_id_t s = 0; s < 4; ++s) {
    m.seq_cp(4, s, -1, -1);  // cells 0..3 freed, the head stays at 4
    e.on_seq_cp(4, s);
  }
  ASSERT_EQ(m.get_head(), 4u);
  ASSERT_EQ(m.get_used(), 1u);
  run(e, 0, 2, 1);  // head 4 > 1 + 2 * 1: copy on write into cell 0
  EXPECT_EQ(m.tail(0), 0);
  e.check();
  m.check_invariants();
}

TEST(Recurrent, HeadHeuristicKeepsTheHead) {
  memory_recurrent m(recr_spec(), recr_params(4, 8));
  recr_engine e(m);
  for (seq_id_t s = 0; s < 4; ++s) {
    run(e, s, 0, 2);  // cells 0..3, head 3
  }
  m.seq_cp(3, 0, -1, -1);  // cell 0 freed, the head stays at 3
  e.on_seq_cp(3, 0);
  ASSERT_EQ(m.get_head(), 3u);
  run(e, 0, 2, 1);  // head 3 <= 3 + 2 * 1: the ring search from 3 finds cell 4
  EXPECT_EQ(m.tail(0), 4);
  e.check();
  m.check_invariants();
}

TEST(Recurrent, MultiSequenceTokensShareACell) {
  memory_recurrent m(recr_spec(), recr_params(3));
  recr_engine e(m);
  run(e, 1, 0, 2);
  const snapshot before = snap(m);
  // a token of two sequences: the sequential equal split refuses (B10) ...
  batch_builder b;
  b.add(0, {0, 2}).add(1, {0, 2}, true);
  EXPECT_EQ(e.decode(b), memory_status::failed_prepare);
  EXPECT_EQ(snap(m), before);  // V1
  // ... split_seq (embd_all) places it in one cell for both sequences
  ASSERT_EQ(e.decode(b, true), memory_status::success);
  EXPECT_EQ(m.tail(0), m.tail(2));
  EXPECT_EQ(m.cell_at(static_cast<uint32_t>(m.tail(0))).seq_count(), 2u);
  EXPECT_EQ(m.seq_pos_max(2), 1);
  e.check();
  m.check_invariants();
  // the extra sequence of a token drops its own state first (B4 step 3)
  batch_builder c;
  c.add(2, {1, 0}, true);
  ASSERT_EQ(e.decode(c, true), memory_status::success);
  EXPECT_EQ(m.tail(1), m.tail(0));
  EXPECT_NE(m.tail(1), m.tail(2));
  EXPECT_EQ(m.seq_pos_max(0), 2);
  EXPECT_EQ(m.seq_pos_max(2), 1);
  EXPECT_EQ(m.get_used(), 2u);
  e.check();
  m.check_invariants();
}

TEST(Recurrent, SequentialSplitTakesConsecutiveSequences) {
  memory_recurrent m(recr_spec(), recr_params(3));
  batch_builder b;
  b.add(0, {0}).add(0, {2}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 3, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  // sequences 0 and 2 are not consecutive: two ubatches
  size_t n = 0;
  recr_engine e(m);
  do {
    EXPECT_EQ(ctx->get_ubatch().n_seqs, 1u);
    ASSERT_TRUE(ctx->apply());
    e.fold(*ctx);
    ++n;
  } while (ctx->next());
  EXPECT_EQ(n, 2u);
  e.check();
}

TEST(Recurrent, UbatchesWithoutEqualSplitAreFailedPrepare) {
  memory_recurrent m(recr_spec(), recr_params(2));
  batch_builder b;
  b.add(0, {0}).add(0, {1}).add(1, {0}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  const ubatch ub = balloc.split_simple(16);
  ASSERT_FALSE(ub.equal_seqs);
  const snapshot before = snap(m);
  EXPECT_EQ(m.init_ubatches(std::vector<ubatch>{ub})->get_status(), memory_status::failed_prepare);
  EXPECT_EQ(m.init_ubatches({})->get_status(), memory_status::failed_prepare);
  EXPECT_EQ(snap(m), before);
  // an equal split of the same batch is accepted through init_ubatches
  balloc.split_reset();
  std::vector<ubatch> ubs;
  for (ubatch u = balloc.split_equal(16, true); u.n_tokens != 0; u = balloc.split_equal(16, true)) {
    ubs.push_back(u);
  }
  memory_context_ptr ctx = m.init_ubatches(ubs);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_EQ(snap(m), before);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, 17, false)); }),
            errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, 0, false)); }), errc::invalid_arg);
}

TEST(Recurrent, PositionsMustFollowTheState) {
  memory_recurrent m(recr_spec(), recr_params(2));
  recr_engine e(m);
  run(e, 0, 0, 5);
  // an allocator without the memory does not check the positions; the
  // memory does (S-65)
  batch_builder b;
  b.add(4, {0}, true);
  batch_allocr balloc;
  balloc.init(b.view(), nullptr, 2, false);
  const snapshot before = snap(m);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, 16, false)); }),
            errc::invalid_batch);
  EXPECT_EQ(snap(m), before);
  // gaps are allowed (llama.cpp only warns)
  batch_builder g;
  g.add(9, {0}, true);
  balloc.init(g.view(), nullptr, 2, false);
  ASSERT_EQ(m.init_batch(balloc, 16, false)->get_status(), memory_status::success);
}

// A ubatch built by hand (one sequence id per token, every token an output),
// as a composite or another allocator may pass to init_ubatches.
struct hand_ubatch {
  std::vector<pos_t> pos;
  std::vector<int32_t> n_seq_id;
  std::vector<seq_id_t> ids;
  std::vector<const seq_id_t*> ptrs;
  std::vector<seq_id_t> unq;
  std::vector<int32_t> idx = std::vector<int32_t>(max_seq, -1);
  std::vector<int8_t> out;
  ubatch ub;

  hand_ubatch(std::vector<pos_t> p, std::vector<seq_id_t> s, uint32_t n_seq_tokens, uint32_t n_seqs,
              std::vector<seq_id_t> u)
      : pos(std::move(p)), ids(std::move(s)), unq(std::move(u)) {
    const auto n = static_cast<uint32_t>(pos.size());
    n_seq_id.assign(n, 1);
    out.assign(n, 1);
    for (uint32_t i = 0; i < n; ++i) {
      ptrs.push_back(&ids[i]);
    }
    for (size_t k = 0; k < unq.size(); ++k) {
      if (unq[k] >= 0 && unq[k] < max_seq) {
        idx[static_cast<size_t>(unq[k])] = static_cast<int32_t>(k);
      }
    }
    ub.n_tokens = n;
    ub.n_seq_tokens = n_seq_tokens;
    ub.n_seqs = n_seqs;
    ub.n_seqs_unq = static_cast<uint32_t>(unq.size());
    ub.equal_seqs = true;
    ub.pos = pos;
    ub.n_seq_id = n_seq_id;
    ub.seq_id = ptrs;
    ub.seq_id_unq = unq;
    ub.seq_idx = idx;
    ub.output = out;
  }
  // ub points into the vectors: not copyable or movable
  hand_ubatch(const hand_ubatch&) = delete;
  hand_ubatch& operator=(const hand_ubatch&) = delete;
  hand_ubatch(hand_ubatch&&) = delete;
  hand_ubatch& operator=(hand_ubatch&&) = delete;
  ~hand_ubatch() = default;
};

errc init_code(memory_recurrent& m, const std::vector<ubatch>& ubs) {
  return code_of([&] { static_cast<void>(m.init_ubatches(ubs)); });
}

// Every rule of S-65, one malformed ubatch each; nothing changes.
TEST(Recurrent, MalformedUbatchesAreInvalidBatch) {
  memory_recurrent m(recr_spec(), recr_params(3, 4));
  recr_engine e(m);
  run(e, 2, 0, 2);
  const snapshot before = snap(m);
  const auto code = [&](const hand_ubatch& h) { return init_code(m, {h.ub}); };
  // the well-formed reference: sets {0} and {1}, one token each
  EXPECT_EQ(code(hand_ubatch({0, 0}, {0, 1}, 1, 2, {0, 1})), errc::ok);
  // n_tokens 2 != n_seq_tokens 1 * n_seqs 1
  EXPECT_EQ(code(hand_ubatch({0, 0}, {0, 1}, 1, 1, {0})), errc::invalid_batch);
  // sequence 0 in two sets
  EXPECT_EQ(code(hand_ubatch({0, 1}, {0, 0}, 1, 2, {0})), errc::invalid_batch);
  // seq_id_unq misses sequence 1
  EXPECT_EQ(code(hand_ubatch({0, 0}, {0, 1}, 1, 2, {0})), errc::invalid_batch);
  // seq_id_unq names sequence 2, which is not in the ubatch
  EXPECT_EQ(code(hand_ubatch({0, 0}, {0, 1}, 1, 2, {0, 2})), errc::invalid_batch);
  // a token names sequence 0 twice
  {
    hand_ubatch h({0}, {0}, 1, 1, {0});
    static constexpr seq_id_t twice[2] = {0, 0};
    h.ptrs[0] = twice;
    h.n_seq_id[0] = 2;
    EXPECT_EQ(code(h), errc::invalid_batch);
  }
  // INT32_MAX is not a storable position (S-28)
  EXPECT_EQ(code(hand_ubatch({std::numeric_limits<pos_t>::max()}, {0}, 1, 1, {0})),
            errc::invalid_batch);
  // sequence 3 >= n_seq_max 3 (but < rs_size 4) and a negative id
  EXPECT_EQ(code(hand_ubatch({0}, {3}, 1, 1, {3})), errc::invalid_batch);
  EXPECT_EQ(code(hand_ubatch({0}, {-1}, 1, 1, {-1})), errc::invalid_batch);
  // a position at or before the stored state of sequence 2 (pos 1)
  EXPECT_EQ(code(hand_ubatch({1}, {2}, 1, 1, {2})), errc::invalid_batch);
  // the second ubatch repeats the position of the first
  {
    const hand_ubatch a({1}, {0}, 1, 1, {0});
    const hand_ubatch b({1}, {0}, 1, 1, {0});
    EXPECT_EQ(init_code(m, {a.ub, b.ub}), errc::invalid_batch);
    const hand_ubatch c({2}, {0}, 1, 1, {0});
    EXPECT_EQ(init_code(m, {a.ub, c.ub}), errc::ok);
  }
  EXPECT_EQ(snap(m), before);
  m.check_invariants();
}

// ---------------------------------------------------------------------------
// seq_rm (B5, S-07)

struct rm_case {
  seq_id_t seq;
  pos_t p0, p1;
  bool result;
  bool drops;  // the state of sequence 0 is gone afterwards
};

TEST(RecurrentSeqRm, Matrix) {
  // after 60 tokens of sequence 0 (P = 59); n_seq_max 2, 4 cells
  const std::vector<rm_case> cases = {
      {0, 9, -1, false, false},   // plan example: partial suffix
      {0, 59, -1, false, false},  // p0 == P: the last token cannot be removed alone
      {0, 1, 60, false, false},   // 0 < p0 <= P < p1
      {0, 60, -1, true, false},   // behind P
      {0, 100, 200, true, false}, {0, 0, 10, true, false},    // prefix before P (#17009)
      {0, 10, 20, true, false},                               // middle
      {0, 0, 59, true, false},                                // [0, P)
      {0, 5, 5, true, false},                                 // empty range
      {0, -1, -1, true, true},                                // full
      {0, 0, 60, true, true},                                 // [0, P]
      {0, -5, 100, true, true},   {1, -1, -1, true, false},   // no state: nothing to do
      {1, 9, -1, true, false},    {2, -1, -1, false, false},  // seq >= n_seq_max (< size)
      {4, -1, -1, false, false},                              // seq >= size
      {1000, 0, 1, false, false}, {-1, 5, 5, true, false},    // S-07: empty range
      {-1, -1, -1, true, true},                               // S-07: everything
      {-1, 0, -1, true, true},    {-2, -1, -1, true, true},   // every negative id means "all"
      {-1, 0, 10, false, false},                              // S-07: anything else is refused
      {-1, 5, -1, false, false},  {-1, 60, -1, false, false},
      {-1, 0, 100, false, false},  // S-07: a finite p1 is refused even beyond every position
  };
  for (const rm_case& c : cases) {
    SCOPED_TRACE("seq_rm(" + std::to_string(c.seq) + ", " + std::to_string(c.p0) + ", " +
                 std::to_string(c.p1) + ")");
    memory_recurrent m(recr_spec(), recr_params(2, 4));
    recr_engine e(m);
    for (pos_t p = 0; p < 60; p += 15) {
      run(e, 0, p, 15);
    }
    const snapshot before = snap(m);
    EXPECT_EQ(m.can_seq_rm(c.seq, c.p0, c.p1), c.result);  // V3
    EXPECT_EQ(snap(m), before);
    EXPECT_EQ(m.seq_rm(c.seq, c.p0, c.p1), c.result);
    m.check_invariants();
    if (!c.result || !c.drops) {
      EXPECT_EQ(snap(m), before);  // V2: false => byte-identical state
      EXPECT_EQ(m.seq_pos_max(0), 59);
    } else {
      EXPECT_EQ(m.seq_pos_max(0), -1);
      EXPECT_EQ(m.get_used(), 0u);
      EXPECT_EQ(m.get_head(), 0u);
    }
  }
}

TEST(RecurrentSeqRm, MinusOneDropsEveryStateAndTail) {
  memory_recurrent m(recr_spec(), recr_params(3));
  recr_engine e(m);
  run(e, 0, 0, 4);
  run(e, 1, 0, 2);
  m.seq_cp(1, 2, -1, -1);
  EXPECT_FALSE(m.seq_rm(-1, 1, -1));
  EXPECT_EQ(m.get_used(), 2u);
  EXPECT_TRUE(m.seq_rm(-1, -1, -1));
  for (seq_id_t q = 0; q < 3; ++q) {
    EXPECT_EQ(m.tail(q), -1);
    EXPECT_EQ(m.seq_pos_max(q), -1);
  }
  EXPECT_EQ(m.get_used(), 0u);
  m.check_invariants();
  // the memory is usable again; a new state starts from zero
  recr_engine e2(m);
  run(e2, 2, 0, 3);
  e2.check();
}

TEST(RecurrentSeqRm, DropAllResetsTheHead) {
  memory_recurrent m(recr_spec(), recr_params(3, 8));
  recr_engine e(m);
  run(e, 0, 0, 2);
  run(e, 1, 0, 2);
  run(e, 2, 0, 2);
  ASSERT_EQ(m.get_head(), 2u);
  ASSERT_TRUE(m.seq_rm(-1, -1, -1));
  EXPECT_EQ(m.get_head(), 0u);  // S-07
  m.check_invariants();
}

TEST(RecurrentSeqRm, SharedStateIsDroppedOnlyForOneSequence) {
  memory_recurrent m(recr_spec(), recr_params(2));
  recr_engine e(m);
  run(e, 0, 0, 10);
  m.seq_cp(0, 1, -1, -1);
  e.on_seq_cp(0, 1);
  const snapshot before = snap(m);
  EXPECT_FALSE(m.can_seq_rm(1, 9, -1));  // partial on a shared cell
  EXPECT_FALSE(m.seq_rm(1, 9, -1));
  EXPECT_EQ(snap(m), before);
  EXPECT_TRUE(m.seq_rm(1, -1, -1));
  e.on_drop(1);
  EXPECT_EQ(m.seq_pos_max(0), 9);
  EXPECT_EQ(m.seq_pos_max(1), -1);
  EXPECT_EQ(m.get_used(), 1u);
  e.check();
  m.check_invariants();
}

TEST(RecurrentSeqRm, WithoutRecurrentLayersOnlyThePositionMovesBack) {
  // llama.cpp is_empty(): a memory whose filter kept no layer
  memory_recurrent m(recr_spec(), recr_params(2), [](int32_t /*il*/) { return false; });
  batch_builder b;
  b.add_run(0, 0, 20, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
  EXPECT_TRUE(m.can_seq_rm(0, 10, -1));
  EXPECT_TRUE(m.seq_rm(0, 10, -1));
  EXPECT_EQ(m.seq_pos_max(0), 9);
  m.seq_cp(0, 1, -1, -1);
  EXPECT_FALSE(m.seq_rm(0, 5, -1));  // shared: refused
  m.check_invariants();
}

// ---------------------------------------------------------------------------
// seq_cp, seq_keep, seq_add, seq_div (B6-B8)

TEST(RecurrentSeqOps, SeqCpSharesTheWholeState) {
  memory_recurrent m(recr_spec(), recr_params(3));
  recr_engine e(m);
  run(e, 0, 0, 8);
  run(e, 1, 0, 3);
  // the range is ignored (B6), dst's own state is dropped first
  m.seq_cp(0, 1, 2, 4);
  EXPECT_EQ(m.tail(1), m.tail(0));
  EXPECT_EQ(m.seq_pos_max(1), 7);
  EXPECT_EQ(m.get_used(), 1u);
  m.check_invariants();
  // copying an empty sequence empties dst
  m.seq_cp(2, 1, -1, -1);
  EXPECT_EQ(m.tail(1), -1);
  EXPECT_EQ(m.get_used(), 1u);
  const snapshot before = snap(m);
  m.seq_cp(0, 0, -1, -1);  // no-op
  EXPECT_EQ(snap(m), before);
  EXPECT_EQ(code_of([&] { m.seq_cp(0, 3, -1, -1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { m.seq_cp(-1, 1, -1, -1); }), errc::invalid_arg);
  EXPECT_EQ(snap(m), before);
  EXPECT_EQ(m.check_seq_op({detail::seq_op::cp, 0, 3, -1, -1, 0}), errc::invalid_arg);
  EXPECT_EQ(m.check_seq_op({detail::seq_op::cp, 0, 2, -1, -1, 0}), errc::ok);
}

TEST(RecurrentSeqOps, SeqKeep) {
  memory_recurrent m(recr_spec(), recr_params(3));
  recr_engine e(m);
  run(e, 0, 0, 2);
  run(e, 1, 0, 3);
  run(e, 2, 0, 4);
  m.seq_cp(1, 0, -1, -1);  // cell of 1 is shared by 0 and 1
  m.seq_keep(1);
  EXPECT_EQ(m.seq_pos_max(1), 2);
  EXPECT_EQ(m.seq_pos_max(0), -1);
  EXPECT_EQ(m.seq_pos_max(2), -1);
  EXPECT_EQ(m.get_used(), 1u);
  EXPECT_EQ(m.cell_at(static_cast<uint32_t>(m.tail(1))).seq_count(), 1u);
  EXPECT_EQ(m.get_head(), 0u);
  m.check_invariants();
  EXPECT_EQ(code_of([&] { m.seq_keep(3); }), errc::invalid_arg);
}

TEST(RecurrentSeqOps, SeqAddAndSeqDivMoveTheTailPosition) {
  memory_recurrent m(recr_spec(), recr_params(2));
  recr_engine e(m);
  run(e, 0, 0, 20);  // P = 19
  m.seq_add(0, 10, -1, -5);
  EXPECT_EQ(m.seq_pos_max(0), 14);
  EXPECT_EQ(m.seq_pos_min(0), 14);
  m.seq_add(0, 0, 10, 100);  // P outside [0, 10): unchanged
  EXPECT_EQ(m.seq_pos_max(0), 14);
  m.seq_div(0, 0, -1, 4);
  EXPECT_EQ(m.seq_pos_max(0), 3);
  m.seq_div(0, 5, -1, 2);  // outside
  EXPECT_EQ(m.seq_pos_max(0), 3);
  const snapshot s = snap(m);
  m.seq_add(0, -1, -1, 0);  // early returns
  m.seq_add(0, 2, 2, 7);
  m.seq_div(0, -1, -1, 1);
  EXPECT_EQ(snap(m), s);
  // the next batch continues behind the moved position
  run(e, 0, 4, 2);
  EXPECT_EQ(m.seq_pos_max(0), 5);
  e.check();
  // errors leave the state unchanged (V2)
  const snapshot before = snap(m);
  EXPECT_EQ(code_of([&] { m.seq_div(0, -1, -1, 0); }), errc::invalid_arg);
  EXPECT_EQ(snap(m), before);
  EXPECT_EQ(code_of([&] { m.seq_add(0, -1, -1, max_pos); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { m.seq_add(2, -1, -1, 1); }), errc::invalid_arg);
  m.seq_cp(0, 1, -1, -1);
  const snapshot shared = snap(m);
  EXPECT_EQ(code_of([&] { m.seq_add(1, -1, -1, 3); }), errc::unsupported);
  EXPECT_EQ(code_of([&] { m.seq_div(0, -1, -1, 2); }), errc::unsupported);
  EXPECT_EQ(m.check_seq_op({detail::seq_op::add, 1, 0, -1, -1, 3}), errc::unsupported);
  EXPECT_EQ(m.check_seq_op({detail::seq_op::add, 1, 0, 100, -1, 3}), errc::ok);  // out of range
  EXPECT_EQ(m.check_seq_op({detail::seq_op::div, 0, 0, -1, -1, 0}), errc::invalid_arg);
  EXPECT_EQ(m.check_seq_op({detail::seq_op::keep, 5, 0, -1, -1, 0}), errc::invalid_arg);
  EXPECT_EQ(snap(m), shared);
  m.check_invariants();
}

TEST(RecurrentSeqOps, SeqAddBelowZeroDropsTheState) {
  memory_recurrent m(recr_spec(), recr_params(2));
  recr_engine e(m);
  run(e, 0, 0, 4);
  m.seq_add(0, -1, -1, -10);
  EXPECT_EQ(m.seq_pos_max(0), -1);
  EXPECT_EQ(m.get_used(), 0u);
  m.check_invariants();
}

TEST(RecurrentSeqOps, InvalidIdsOfQueries) {
  const memory_recurrent m(recr_spec(), recr_params(2, 4));
  EXPECT_EQ(code_of([&] { static_cast<void>(m.seq_pos_min(-1)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.seq_pos_max(2)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.tail(3)); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { static_cast<void>(m.cell_at(4)); }), errc::invalid_arg);
}

TEST(RecurrentSeqOps, ClearDropsEverything) {
  memory_recurrent m(recr_spec(), recr_params(2));
  recr_engine e(m);
  run(e, 0, 0, 3);
  run(e, 1, 0, 3);
  m.clear(false);
  EXPECT_EQ(m.get_used(), 0u);
  EXPECT_EQ(m.seq_pos_max(1), -1);
  EXPECT_NE(row_of(m.s_tensor(1), 0)[0], 0.0F);  // the data stays without `data`
  m.clear(true);
  EXPECT_EQ(row_of(m.s_tensor(1), 0)[0], 0.0F);
  m.check_invariants();
}

// ---------------------------------------------------------------------------
// contexts: L1, L2, init_full

TEST(RecurrentContext, StaleContextsAreRefused) {
  memory_recurrent m(recr_spec(), recr_params(2));
  recr_engine e(m);
  run(e, 0, 0, 3);
  batch_builder b;
  b.add(3, {0}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(m.seq_rm(0, 100, -1));  // a mutation (even without effect)
  EXPECT_FALSE(ctx->apply());         // L1: stale

  memory_context_ptr ok = m.init_batch(balloc, 16, false);
  ASSERT_TRUE(ok->apply());
  EXPECT_FALSE(ok->apply());  // twice
  recr_context_i* r = ok->recr();
  ASSERT_NE(r->get_s(1).data, nullptr);
  EXPECT_EQ(r->get_s(0).data, nullptr);  // not a layer of the memory
  EXPECT_TRUE(r->has_layer(2));
  EXPECT_FALSE(r->has_layer(0));
  EXPECT_EQ(r->cell(1), -1);
  m.seq_add(0, -1, -1, 1);
  EXPECT_EQ(r->get_s(1).data, nullptr);  // L1: views end with the next mutation
  EXPECT_EQ(r->cell(0), -1);
  EXPECT_EQ(r->s_copy(0), -1);

  // L2: the allocator is re-initialised
  // the batch no longer follows the moved position
  EXPECT_EQ(code_of([&] { static_cast<void>(m.init_batch(balloc, 16, false)); }),
            errc::invalid_batch);
  batch_builder c;
  c.add(5, {0}, true);
  balloc.init(c.view(), &m, 2, false);
  memory_context_ptr l2 = m.init_batch(balloc, 16, false);
  ASSERT_EQ(l2->get_status(), memory_status::success);
  batch_builder d;
  d.add(0, {1}, true);
  balloc.init(d.view(), &m, 2, false);
  EXPECT_FALSE(l2->apply());
  EXPECT_EQ(l2->get_ubatch().n_tokens, 0u);
  EXPECT_EQ(l2->recr()->n_seqs(), 0u);
}

// L1: applying one context is a mutation that ends every other context
// built from the same state.
TEST(RecurrentContext, ApplyEndsOtherContexts) {
  memory_recurrent m(recr_spec(), recr_params(2));
  batch_builder b;
  b.add(0, {0}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr c1 = m.init_batch(balloc, 16, false);
  memory_context_ptr c2 = m.init_batch(balloc, 16, false);
  ASSERT_TRUE(c1->apply());
  EXPECT_FALSE(c2->apply());
  EXPECT_EQ(m.seq_pos_max(0), 0);
  m.check_invariants();
}

// L1, S-89: find_slot changes the metadata, so it ends the contexts and the
// plans made before; a prepared context does not apply its plan over the
// changed metadata.
TEST(RecurrentContext, FindSlotEndsPreparedContexts) {
  memory_recurrent m(recr_spec(), recr_params(2));
  batch_builder b;
  b.add(0, {0}).add(0, {1}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(m.prepare_apply(*ctx));
  const uint64_t gen = m.generation();
  ubatch only0 = ctx->get_ubatch();  // the first sequence alone
  only0.n_tokens = 1;
  only0.n_seqs = 1;
  only0.n_seqs_unq = 1;
  ASSERT_TRUE(m.find_slot(only0));
  EXPECT_NE(m.generation(), gen);
  EXPECT_EQ(m.tail(0), 0);
  EXPECT_FALSE(ctx->apply());  // stale: the plan of both sequences is not applied
  EXPECT_FALSE(m.prepare_apply(*ctx));
  EXPECT_EQ(m.tail(1), -1);
  EXPECT_EQ(m.get_used(), 1u);
}

// L2: the views of an applied context end when its allocator is
// re-initialised.
TEST(RecurrentContext, ViewsEndWithTheAllocator) {
  memory_recurrent m(recr_spec(), recr_params(2));
  batch_builder b;
  b.add(0, {0}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_TRUE(ctx->apply());
  recr_context_i* r = ctx->recr();
  ASSERT_NE(r->get_s(1).data, nullptr);
  ASSERT_EQ(r->cell(0), 0);
  batch_builder c;
  c.add(0, {1}, true);
  balloc.init(c.view(), &m, 2, false);
  EXPECT_EQ(r->get_s(1).data, nullptr);
  EXPECT_EQ(r->get_r(1).data, nullptr);
  EXPECT_EQ(r->cell(0), -1);
  EXPECT_EQ(r->s_copy(0), -1);
}

// A composite with a single recurrent child: the composite forwards the
// allocator epoch to the child's context, so its views end with the
// allocator too (L2).
class recurrent_only_composite final : public composite_memory {
 public:
  recurrent_only_composite(const model_memory_spec& spec, const memory_params& params)
      : composite_memory(spec, params, children(spec, params), split, info_of(spec, params)) {}

 private:
  static std::optional<std::vector<ubatch>> split(batch_allocr& balloc, uint32_t n_ubatch,
                                                  bool /*embd_all*/, uint32_t attempt) {
    if (attempt > 0) {
      return std::nullopt;
    }
    std::vector<ubatch> ubs;
    for (ubatch ub = balloc.split_equal(n_ubatch, true); ub.n_tokens != 0;
         ub = balloc.split_equal(n_ubatch, true)) {
      ubs.push_back(ub);
    }
    return ubs;
  }
  static std::vector<child> children(const model_memory_spec& spec, const memory_params& params) {
    std::vector<child> c(1);
    auto m = std::make_unique<memory_recurrent>(spec, params);
    c[0].comp = m.get();
    c[0].mem = std::move(m);
    c[0].layers = [](int32_t il) { return il == 1 || il == 2; };
    c[0].name = "rec";
    c[0].tag = 1;
    return c;
  }
  static memory_info info_of(const model_memory_spec& spec, const memory_params& params) {
    return memory_recurrent(spec, params).info();
  }
};

TEST(RecurrentContext, CompositeChildViewsEndWithTheAllocator) {
  recurrent_only_composite m(recr_spec(), recr_params(2));
  batch_builder b;
  b.add(0, {0}, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  ASSERT_EQ(ctx->get_status(), memory_status::success);
  ASSERT_TRUE(ctx->apply());
  recr_context_i* r = ctx->recr();
  ASSERT_NE(r, nullptr);
  ASSERT_NE(r->get_s(1).data, nullptr);
  ASSERT_EQ(r->cell(0), 0);
  batch_builder c;
  c.add(0, {1}, true);
  balloc.init(c.view(), &m, 2, false);
  EXPECT_EQ(r->get_s(1).data, nullptr);
  EXPECT_EQ(r->get_r(1).data, nullptr);
  EXPECT_EQ(r->cell(0), -1);
}

// L1: the truncation of a memory without recurrent layers (only the position
// moves back) is a mutation.
TEST(RecurrentContext, TruncationEndsContexts) {
  memory_recurrent m(recr_spec(), recr_params(2), [](int32_t /*il*/) { return false; });
  batch_builder b;
  b.add_run(0, 0, 20, true);
  batch_allocr balloc;
  balloc.init(b.view(), &m, 2, false);
  memory_context_ptr ctx = m.init_batch(balloc, 16, false);
  do {
    ASSERT_TRUE(ctx->apply());
  } while (ctx->next());
  batch_builder c;
  c.add(20, {0}, true);
  balloc.init(c.view(), &m, 2, false);
  memory_context_ptr next = m.init_batch(balloc, 16, false);
  ASSERT_EQ(next->get_status(), memory_status::success);
  ASSERT_TRUE(m.seq_rm(0, 10, -1));
  EXPECT_EQ(m.seq_pos_max(0), 9);
  EXPECT_FALSE(next->apply());
}

TEST(RecurrentContext, InitFullIsAReservation) {
  memory_recurrent m(recr_spec(), recr_params(3));
  const snapshot before = snap(m);
  memory_context_ptr ctx = m.init_full();
  EXPECT_EQ(ctx->get_status(), memory_status::success);
  EXPECT_FALSE(ctx->apply());
  EXPECT_FALSE(ctx->next());
  recr_context_i* r = ctx->recr();
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->n_seqs(), 3u);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(r->cell(i), static_cast<int32_t>(i));
  }
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_EQ(r->s_copy(i), static_cast<int32_t>(i));  // every cell is its own source
  }
  EXPECT_EQ(r->get_r(1).ne[1], 3);
  // n_ubatch rounded up to a multiple of the sequences, like llama.cpp's
  // graph_reserve: ceil(16 / 3) = 6 tokens per sequence (S-64)
  EXPECT_EQ(ctx->get_ubatch().n_tokens, 3u * 6u);
  EXPECT_EQ(ctx->get_ubatch().n_seq_tokens, 6u);
  EXPECT_EQ(snap(m), before);
  {
    // n_ubatch 10, 4 sequences: 12 >= 10 tokens (a real ubatch of one
    // sequence can hold all 10)
    memory_params p = recr_params(4);
    p.n_ubatch = 10;
    memory_recurrent m4(recr_spec(), p);
    memory_context_ptr c4 = m4.init_full();
    EXPECT_EQ(c4->get_ubatch().n_tokens, 12u);
    EXPECT_EQ(c4->get_ubatch().n_seqs, 4u);
    // fewer tokens than sequences: one token each
    p.n_ubatch = 2;
    memory_recurrent m2(recr_spec(), p);
    EXPECT_EQ(m2.init_full()->get_ubatch().n_tokens, 4u);
  }
  EXPECT_EQ(memory_recurrent_context(memory_status::failed_prepare).recr(), nullptr);
}

// ---------------------------------------------------------------------------
// invariants and dump

TEST(RecurrentInvariants, CorruptionIsDetected) {
  using acc = memory_recurrent_access;
  const auto expect_violation = [](const std::function<void(memory_recurrent&)>& corrupt,
                                   const std::string& what) {
    memory_recurrent m(recr_spec(), recr_params(3));
    recr_engine e(m);
    run(e, 0, 0, 3);
    run(e, 1, 0, 2);
    m.check_invariants();
    corrupt(m);
    try {
      m.check_invariants();
      ADD_FAILURE() << "no violation: " << what;
    } catch (const error& err) {
      EXPECT_EQ(err.code(), errc::internal);
      EXPECT_NE(std::string(err.what()).find(what), std::string::npos) << err.what();
    }
  };
  expect_violation([](memory_recurrent& m) { acc::used(m) = 1; }, "used");
  expect_violation([](memory_recurrent& m) { acc::head(m) = 3; }, "head");
  expect_violation([](memory_recurrent& m) { acc::cells(m)[0].tail = 1; }, "tail of sequence 0");
  expect_violation([](memory_recurrent& m) { acc::cells(m)[1].seq.set(0); }, "has states");
  expect_violation([](memory_recurrent& m) { acc::cells(m)[0].src = 2; }, "takes its state");
  expect_violation([](memory_recurrent& m) { acc::cells(m)[2].pos = 4; }, "is empty");
  expect_violation([](memory_recurrent& m) { acc::cells(m)[0].seq.set(7); }, ">= n_seq_max");
}

TEST(RecurrentInvariants, Dump) {
  memory_recurrent m(recr_spec(), recr_params(3));
  recr_engine e(m);
  run(e, 0, 0, 3);
  m.seq_cp(0, 2, -1, -1);
  std::ostringstream os;
  m.dump(os);
  EXPECT_NE(os.str().find("seq 2: cell 0, pos 2 (shared)"), std::string::npos) << os.str();
  EXPECT_NE(os.str().find("M . ."), std::string::npos) << os.str();
}

}  // namespace
}  // namespace babe::kv::test
