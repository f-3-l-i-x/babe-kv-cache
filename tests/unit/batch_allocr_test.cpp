// Unit tests of batch_allocr (docs/plan.md 4.4, 13.2 "batch_allocr").
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/types.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "batch_builder.hpp"
#include "fake_memory.hpp"

namespace babe::kv {
namespace {

using test::batch_builder;
using test::default_view;
using test::fake_memory;

// errc of the exception thrown by f, errc::ok if none
template <class F>
errc thrown(const F& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

std::vector<pos_t> to_vec(std::span<const pos_t> s) {
  return {s.begin(), s.end()};
}

std::vector<seq_id_t> seqs_of(const ubatch& u, uint32_t i) {
  return {u.seq_id[i], u.seq_id[i] + u.n_seq_id[i]};
}

// Structural checks every ubatch must pass.
void expect_well_formed(const ubatch& u, uint32_t n_ubatch) {
  ASSERT_GT(u.n_tokens, 0U);
  EXPECT_LE(u.n_tokens, n_ubatch);
  EXPECT_EQ(u.n_tokens, u.n_seq_tokens * u.n_seqs);
  EXPECT_EQ(u.pos.size(), u.n_tokens);
  EXPECT_EQ(u.n_seq_id.size(), u.n_tokens);
  EXPECT_EQ(u.seq_id.size(), u.n_tokens);
  EXPECT_EQ(u.output.size(), u.n_tokens);
  EXPECT_EQ(u.batch_idx.size(), u.n_tokens);
  EXPECT_EQ(u.seq_idx.size(), static_cast<size_t>(max_seq));
  ASSERT_EQ(u.seq_id_unq.size(), u.n_seqs_unq);
  EXPECT_TRUE(std::is_sorted(u.seq_id_unq.begin(), u.seq_id_unq.end()));
  std::set<seq_id_t> unq;
  for (uint32_t i = 0; i < u.n_tokens; ++i) {
    for (const seq_id_t s : seqs_of(u, i)) {
      unq.insert(s);
    }
  }
  EXPECT_EQ(unq, std::set<seq_id_t>(u.seq_id_unq.begin(), u.seq_id_unq.end()));
  for (int32_t s = 0; s < max_seq; ++s) {
    const int32_t idx = u.seq_idx[static_cast<size_t>(s)];
    if (unq.count(s) != 0) {
      ASSERT_GE(idx, 0);
      EXPECT_EQ(u.seq_id_unq[static_cast<size_t>(idx)], s);
    } else {
      EXPECT_EQ(idx, -1);
    }
  }
  if (u.equal_seqs) {
    // rectangular: n_seqs blocks of n_seq_tokens tokens with one sequence set each
    for (uint32_t b = 0; b < u.n_seqs; ++b) {
      const auto first = seqs_of(u, b * u.n_seq_tokens);
      const std::set<seq_id_t> set0(first.begin(), first.end());
      for (uint32_t t = 0; t < u.n_seq_tokens; ++t) {
        const auto cur = seqs_of(u, b * u.n_seq_tokens + t);
        if (u.n_seqs > 1) {
          EXPECT_EQ(std::set<seq_id_t>(cur.begin(), cur.end()), set0);
        }
      }
    }
  } else {
    EXPECT_EQ(u.n_seq_tokens, 1U);
    EXPECT_EQ(u.n_seqs, u.n_tokens);
  }
}

enum class split_kind {
  simple,
  equal,
  equal_seq,
  seq
};

ubatch do_split(batch_allocr& ba, split_kind k, uint32_t n_ubatch, uint32_t n_keep_tail = 0) {
  switch (k) {
    case split_kind::simple:
      return ba.split_simple(n_ubatch);
    case split_kind::equal:
      return ba.split_equal(n_ubatch, false, n_keep_tail);
    case split_kind::equal_seq:
      return ba.split_equal(n_ubatch, true, n_keep_tail);
    case split_kind::seq:
      return ba.split_seq(n_ubatch);
  }
  return {};
}

std::vector<ubatch> split_all(batch_allocr& ba, split_kind k, uint32_t n_ubatch,
                              uint32_t n_keep_tail = 0) {
  ba.split_reset();
  std::vector<ubatch> out;
  for (ubatch u = do_split(ba, k, n_ubatch, n_keep_tail); !u.empty();
       u = do_split(ba, k, n_ubatch, n_keep_tail)) {
    out.push_back(u);
  }
  return out;
}

std::vector<uint32_t> sizes(const std::vector<ubatch>& v) {
  std::vector<uint32_t> s;
  for (const auto& u : v) {
    s.push_back(u.n_tokens);
  }
  return s;
}

// Every token appears exactly once and each sequence sees its positions in
// batch order.
void expect_complete_and_ordered(const batch_allocr& ba, const std::vector<ubatch>& ubs,
                                 uint32_t n_ubatch) {
  std::vector<int> seen(ba.n_tokens(), 0);
  std::map<seq_id_t, pos_t> last;
  for (const auto& u : ubs) {
    expect_well_formed(u, n_ubatch);
    for (uint32_t i = 0; i < u.n_tokens; ++i) {
      ++seen[u.batch_idx[i]];
      for (const seq_id_t s : seqs_of(u, i)) {
        const auto it = last.find(s);
        if (it != last.end()) {
          EXPECT_GT(u.pos[i], it->second) << "seq " << s;
        }
        last[s] = u.pos[i];
      }
    }
  }
  for (uint32_t i = 0; i < ba.n_tokens(); ++i) {
    EXPECT_EQ(seen[i], 1) << "token " << i;
  }
  EXPECT_EQ(ba.n_used(), ba.n_tokens());
}

// ---------------------------------------------------------------- init

TEST(BatchAllocr, EmptyBeforeInit) {
  batch_allocr ba;
  EXPECT_EQ(ba.n_tokens(), 0U);
  EXPECT_EQ(ba.n_outputs(), 0U);
  EXPECT_EQ(ba.seq_pos_min(0), -1);
  EXPECT_TRUE(ba.split_simple(8).empty());
  EXPECT_TRUE(ba.split_equal(8, false).empty());
  EXPECT_TRUE(ba.split_seq(8).empty());
}

TEST(BatchAllocr, AutoPositionsContinueAtSeqPosMaxPlusOne) {
  fake_memory mem;
  mem.set_range(0, 0, 8);
  batch_allocr ba;
  ba.init(default_view(12), &mem, 1, false);
  EXPECT_EQ(ba.n_tokens(), 12U);
  EXPECT_EQ(ba.seq_pos_min(0), 9);
  EXPECT_EQ(ba.seq_pos_max(0), 20);
  const ubatch u = ba.split_simple(512);
  std::vector<pos_t> expect(12);
  for (pos_t i = 0; i < 12; ++i) {
    expect[static_cast<size_t>(i)] = 9 + i;
  }
  EXPECT_EQ(to_vec(u.pos), expect);
  EXPECT_EQ(seqs_of(u, 0), std::vector<seq_id_t>{0});
}

TEST(BatchAllocr, AutoPositionsWithoutMemoryStartAtZeroPerFirstSequence) {
  std::vector<seq_id_t> s0{0};
  std::vector<seq_id_t> s1{1};
  std::vector<seq_id_t> s10{1, 0};
  const seq_id_t* ids[] = {s0.data(), s1.data(), s0.data(), s10.data(), s1.data()};
  int32_t n_ids[] = {1, 1, 1, 2, 1};
  batch_view v;
  v.n_tokens = 5;
  v.n_seq_id = n_ids;
  v.seq_id = ids;
  batch_allocr ba;
  // token 3 continues sequence 1 (its first id) at 1; sequence 0 then sees
  // 0, 1, 1 -> duplicate position, which babe rejects (S-09)
  EXPECT_EQ(thrown([&] { ba.init(v, nullptr, 2, false); }), errc::invalid_batch);
  // without the coupled token everything is continuous
  const seq_id_t* ids2[] = {s0.data(), s1.data(), s0.data(), s1.data()};
  v.n_tokens = 4;
  v.n_seq_id = nullptr;  // one sequence per token
  v.seq_id = ids2;
  ba.init(v, nullptr, 2, false);
  const ubatch u = ba.split_simple(8);
  EXPECT_EQ(to_vec(u.pos), (std::vector<pos_t>{0, 0, 1, 1}));
}

TEST(BatchAllocr, AutoPositionOverflowIsRejected) {
  fake_memory mem;
  mem.set_range(0, 0, std::numeric_limits<pos_t>::max());
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(default_view(1), &mem, 1, false); }), errc::invalid_batch);
}

TEST(BatchAllocr, DefaultOutputIsLastTokenOnly) {
  batch_allocr ba;
  ba.init(default_view(5), nullptr, 1, false);
  EXPECT_EQ(ba.n_outputs(), 1U);
  const ubatch u = ba.split_simple(8);
  EXPECT_EQ(std::vector<int8_t>(u.output.begin(), u.output.end()),
            (std::vector<int8_t>{0, 0, 0, 0, 1}));
  EXPECT_EQ(std::vector<uint32_t>(ba.out_ids().begin(), ba.out_ids().end()),
            std::vector<uint32_t>{4});
}

TEST(BatchAllocr, OutputAllMarksEveryToken) {
  batch_allocr ba;
  ba.init(default_view(5), nullptr, 1, true);
  EXPECT_EQ(ba.n_outputs(), 5U);
}

TEST(BatchAllocr, ExplicitOutputsAreNormalised) {
  std::vector<int8_t> out{0, 7, 0, -1};
  batch_view v = default_view(4);
  v.output = out.data();
  batch_allocr ba;
  ba.init(v, nullptr, 1, false);
  EXPECT_EQ(ba.n_outputs(), 2U);
  const ubatch u = ba.split_simple(8);
  EXPECT_EQ(std::vector<int8_t>(u.output.begin(), u.output.end()),
            (std::vector<int8_t>{0, 1, 0, 1}));
}

TEST(BatchAllocr, RepeatedSeqIdsOfATokenAreDropped) {
  batch_builder b;
  b.add(0, {1, 1, 0, 1}).add(1, {1, 0});
  batch_view v = b.view();
  batch_allocr ba;
  ba.init(v, nullptr, 2, false);
  const ubatch u = ba.split_simple(8);
  EXPECT_EQ(seqs_of(u, 0), (std::vector<seq_id_t>{1, 0}));  // order kept, repeats dropped
  EXPECT_EQ(u.n_seqs_unq, 2U);
}

TEST(BatchAllocr, SeqPosMinMaxOfTheBatch) {
  batch_builder b;
  b.add_run(0, 3, 4).add_run(2, 10, 2);
  batch_view v = b.view();
  batch_allocr ba;
  ba.init(v, nullptr, 4, false);
  EXPECT_EQ(ba.seq_pos_min(0), 3);
  EXPECT_EQ(ba.seq_pos_max(0), 6);
  EXPECT_EQ(ba.seq_pos_min(1), -1);
  EXPECT_EQ(ba.seq_pos_max(1), -1);
  EXPECT_EQ(ba.seq_pos_min(2), 10);
  EXPECT_EQ(ba.seq_pos_max(2), 11);
  EXPECT_EQ(ba.seq_pos_min(-1), -1);
  EXPECT_EQ(ba.seq_pos_max(4), -1);
  EXPECT_EQ(ba.seq_pos_max(max_seq), -1);
}

// ---------------------------------------------------------------- validation

TEST(BatchAllocrValidation, NSeqMaxOutOfRange) {
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(default_view(1), nullptr, 0, false); }), errc::invalid_arg);
  EXPECT_EQ(thrown([&] { ba.init(default_view(1), nullptr, max_seq + 1, false); }),
            errc::invalid_arg);
  EXPECT_EQ(thrown([&] { ba.init(default_view(1), nullptr, max_seq, false); }), errc::ok);
}

TEST(BatchAllocrValidation, EmptyBatch) {
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(default_view(0), nullptr, 1, false); }), errc::invalid_batch);
}

TEST(BatchAllocrValidation, SeqIdOutOfRange) {
  batch_allocr ba;
  {
    batch_builder b;
    b.add(0, {2});
    EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 2, false); }), errc::invalid_batch);
  }
  {
    batch_builder b;
    b.add(0, {-1});
    EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 2, false); }), errc::invalid_batch);
  }
  {
    batch_builder b;
    b.add(0, {0, 5});
    EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 2, false); }), errc::invalid_batch);
  }
  {
    batch_builder b;
    b.add(0, {1});
    EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 2, false); }), errc::ok);
  }
}

TEST(BatchAllocrValidation, BadSeqIdArrays) {
  batch_allocr ba;
  int32_t zero = 0;
  batch_view v = default_view(1);
  v.n_seq_id = &zero;
  EXPECT_EQ(thrown([&] { ba.init(v, nullptr, 1, false); }), errc::invalid_batch);
  int32_t two = 2;
  v.n_seq_id = &two;  // seq_id == nullptr allows only one (implicit) sequence
  EXPECT_EQ(thrown([&] { ba.init(v, nullptr, 1, false); }), errc::invalid_batch);
  const seq_id_t* null_row[] = {nullptr};
  v.n_seq_id = nullptr;
  v.seq_id = null_row;
  EXPECT_EQ(thrown([&] { ba.init(v, nullptr, 1, false); }), errc::invalid_batch);
}

TEST(BatchAllocrValidation, NegativePosition) {
  batch_builder b;
  b.add(-1, {0});
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 1, false); }), errc::invalid_batch);
}

// S-28: INT32_MAX is the open end of position ranges, not a position.
TEST(BatchAllocrValidation, Int32MaxPositionIsRejected) {
  batch_allocr ba;
  {
    batch_builder b;
    b.add(std::numeric_limits<pos_t>::max(), {0});
    EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 1, false); }), errc::invalid_batch);
  }
  {
    batch_builder b;
    b.add(max_pos, {0});
    ba.init(b.view(), nullptr, 1, false);
    EXPECT_EQ(ba.seq_pos_max(0), max_pos);
  }
  fake_memory mem;
  mem.set_range(0, 0, max_pos);  // automatic positions would reach INT32_MAX
  EXPECT_EQ(thrown([&] { ba.init(default_view(1), &mem, 1, false); }), errc::invalid_batch);
}

TEST(BatchAllocrValidation, FirstPositionMustContinueTheMemory) {
  fake_memory mem;
  mem.set_range(0, 0, 59);
  batch_allocr ba;
  batch_builder b;
  b.add_run(0, 9, 12, true);  // board: prefill 9..20 before seq_rm(0, 9, -1)
  EXPECT_EQ(thrown([&] { ba.init(b.view(), &mem, 1, false); }), errc::invalid_batch);
  batch_builder c;
  c.add_run(0, 61, 1);  // one too far
  EXPECT_EQ(thrown([&] { ba.init(c.view(), &mem, 1, false); }), errc::invalid_batch);
  batch_builder d;
  d.add_run(0, 60, 1);
  EXPECT_EQ(thrown([&] { ba.init(d.view(), &mem, 1, false); }), errc::ok);
}

TEST(BatchAllocrValidation, EmptySequenceMayStartAnywhere) {
  fake_memory mem;  // X = -1 for every sequence
  batch_allocr ba;
  batch_builder b;
  b.add_run(0, 100, 3);
  EXPECT_EQ(thrown([&] { ba.init(b.view(), &mem, 1, false); }), errc::ok);
  EXPECT_EQ(ba.seq_pos_min(0), 100);
}

TEST(BatchAllocrValidation, GapInPositions) {
  batch_builder b;
  b.add(0, {0}).add(1, {0}).add(3, {0});
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 1, false); }), errc::invalid_batch);
}

TEST(BatchAllocrValidation, DecreasingPositions) {
  batch_builder b;
  b.add(1, {0}).add(0, {0});
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 1, false); }), errc::invalid_batch);
}

TEST(BatchAllocrValidation, DuplicatePositionIsRejected) {
  // llama.cpp accepts this (positions are a std::set); babe rejects it to
  // keep invariant I6 (S-09)
  batch_builder b;
  b.add(0, {0}).add(1, {0}).add(1, {0}).add(2, {0});
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 1, false); }), errc::invalid_batch);
}

TEST(BatchAllocrValidation, PositionsOfDifferentSequencesAreIndependent) {
  batch_builder b;
  b.add(5, {1}).add(0, {0}).add(6, {1}).add(1, {0});
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 2, false); }), errc::ok);
}

TEST(BatchAllocrValidation, CoupledSequencesMustNotHaveDiverged) {
  fake_memory mem;
  mem.set_range(0, 0, 5);
  mem.set_range(1, 2, 5);  // same end, different start
  batch_builder b;
  b.add(6, {0, 1});
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(b.view(), &mem, 2, false); }), errc::invalid_batch);
  mem.set_range(1, 0, 5);
  EXPECT_EQ(thrown([&] { ba.init(b.view(), &mem, 2, false); }), errc::ok);
}

TEST(BatchAllocrValidation, SharedTokensNeedASingleStream) {
  batch_builder b;
  b.add(0, {0, 1});
  batch_allocr ba;
  fake_memory unified(1);
  EXPECT_EQ(thrown([&] { ba.init(b.view(), &unified, 2, false); }), errc::ok);
  fake_memory per_seq(2);
  EXPECT_EQ(thrown([&] { ba.init(b.view(), &per_seq, 2, false); }), errc::invalid_batch);
  batch_builder c;
  c.add(0, {0}).add(0, {1});  // one sequence per token: fine with streams
  EXPECT_EQ(thrown([&] { ba.init(c.view(), &per_seq, 2, false); }), errc::ok);
}

TEST(BatchAllocrValidation, DifferingSequenceSetsAreAcceptedLikeLlama) {
  // llama.cpp's "incompatible sequence sets" check cannot fire (S-10)
  batch_builder b;
  b.add(0, {0, 1}).add(1, {0, 1}).add(2, {1, 2});
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 3, false); }), errc::ok);
  const auto ubs = split_all(ba, split_kind::equal, 8);
  expect_complete_and_ordered(ba, ubs, 8);
}

TEST(BatchAllocrValidation, FailedInitLeavesAnEmptyAllocator) {
  batch_allocr ba;
  ba.init(default_view(4), nullptr, 1, false);
  batch_builder b;
  b.add(0, {0}).add(2, {0});
  EXPECT_EQ(thrown([&] { ba.init(b.view(), nullptr, 1, false); }), errc::invalid_batch);
  EXPECT_EQ(ba.n_tokens(), 0U);
  EXPECT_EQ(ba.n_outputs(), 0U);
  EXPECT_TRUE(ba.split_simple(8).empty());
}

// ---------------------------------------------------------------- splits

TEST(BatchAllocrSplit, SimpleShapeAndInputOrder) {
  batch_builder b;
  b.add_run(0, 0, 3).add_run(1, 0, 2).add(3, {0}, true);
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  const auto ubs = split_all(ba, split_kind::simple, 4);
  ASSERT_EQ(sizes(ubs), (std::vector<uint32_t>{4, 2}));
  expect_complete_and_ordered(ba, ubs, 4);
  for (const auto& u : ubs) {
    EXPECT_FALSE(u.equal_seqs);
    EXPECT_EQ(u.n_seq_tokens, 1U);
    EXPECT_EQ(u.n_seqs, u.n_tokens);
  }
  EXPECT_EQ(std::vector<uint32_t>(ubs[0].batch_idx.begin(), ubs[0].batch_idx.end()),
            (std::vector<uint32_t>{0, 1, 2, 3}));
  EXPECT_EQ(to_vec(ubs[1].pos), (std::vector<pos_t>{1, 3}));
  EXPECT_EQ(ubs[0].n_seqs_unq, 2U);
  EXPECT_EQ(ubs[1].n_seqs_unq, 2U);
}

TEST(BatchAllocrSplit, EqualIsRectangular) {
  batch_builder b;
  b.add_run(0, 0, 5).add_run(1, 0, 3).add_run(2, 0, 7);
  batch_allocr ba;
  ba.init(b.view(), nullptr, 3, false);
  const auto ubs = split_all(ba, split_kind::equal, 8);
  expect_complete_and_ordered(ba, ubs, 8);
  ASSERT_FALSE(ubs.empty());
  // round 1: three sets, (2+1)*3 > 8 -> 2 tokens per set
  EXPECT_EQ(ubs[0].n_seqs, 3U);
  EXPECT_EQ(ubs[0].n_seq_tokens, 2U);
  EXPECT_EQ(ubs[0].n_tokens, 6U);
  EXPECT_TRUE(ubs[0].equal_seqs);
  // set-major layout
  EXPECT_EQ(to_vec(ubs[0].pos), (std::vector<pos_t>{0, 1, 0, 1, 0, 1}));
  for (const auto& u : ubs) {
    EXPECT_TRUE(u.equal_seqs);
  }
}

TEST(BatchAllocrSplit, EqualTokensPerSetIsLimitedByTheShortestSet) {
  batch_builder b;
  b.add_run(0, 0, 60).add_run(1, 0, 30);
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  const auto ubs = split_all(ba, split_kind::equal, 512);
  ASSERT_EQ(ubs.size(), 2U);
  EXPECT_EQ(ubs[0].n_seqs, 2U);
  EXPECT_EQ(ubs[0].n_seq_tokens, 30U);
  EXPECT_EQ(ubs[1].n_seqs, 1U);
  EXPECT_EQ(ubs[1].n_seq_tokens, 30U);
  expect_complete_and_ordered(ba, ubs, 512);
}

TEST(BatchAllocrSplit, EqualSequentialNeedsConsecutiveSeqIds) {
  batch_builder b;
  b.add_run(0, 0, 2).add_run(2, 0, 2);
  batch_allocr ba;
  ba.init(b.view(), nullptr, 3, false);
  // llama-verification part 2, B10: seqs {0, 2} -> two ubatches
  EXPECT_EQ(split_all(ba, split_kind::equal_seq, 8).size(), 2U);
  EXPECT_EQ(split_all(ba, split_kind::equal, 8).size(), 1U);

  batch_builder c;
  c.add_run(1, 0, 2).add_run(2, 0, 2).add_run(0, 0, 2);
  ba.init(c.view(), nullptr, 3, false);
  const auto ubs = split_all(ba, split_kind::equal_seq, 8);
  ASSERT_EQ(ubs.size(), 2U);
  EXPECT_EQ(std::vector<seq_id_t>(ubs[0].seq_id_unq.begin(), ubs[0].seq_id_unq.end()),
            (std::vector<seq_id_t>{1, 2}));
  EXPECT_EQ(std::vector<seq_id_t>(ubs[1].seq_id_unq.begin(), ubs[1].seq_id_unq.end()),
            std::vector<seq_id_t>{0});
}

TEST(BatchAllocrSplit, EqualSequentialRefusesSharedTokens) {
  batch_builder b;
  b.add(0, {0, 1}).add(1, {0});
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  EXPECT_TRUE(ba.split_equal(8, true).empty());
  EXPECT_EQ(ba.n_used(), 0U);
  const auto ubs = split_all(ba, split_kind::equal, 8);
  expect_complete_and_ordered(ba, ubs, 8);
  ASSERT_EQ(ubs.size(), 2U);
  EXPECT_EQ(ubs[0].n_seqs, 1U);
  EXPECT_EQ(ubs[0].n_seqs_unq, 2U);  // one set {0, 1} with two sequence ids
}

TEST(BatchAllocrSplit, EqualHasAtMostNUbatchSets) {
  // llama.cpp would take n_ubatch + 1 sets here (S-11)
  batch_builder b;
  b.add(0, {0}).add(0, {1}).add(0, {2});
  batch_allocr ba;
  ba.init(b.view(), nullptr, 3, false);
  const auto ubs = split_all(ba, split_kind::equal, 2);
  EXPECT_EQ(sizes(ubs), (std::vector<uint32_t>{2, 1}));
  expect_complete_and_ordered(ba, ubs, 2);
}

TEST(BatchAllocrSplit, EqualKeepTail) {
  batch_allocr ba;
  {
    // one sequence of 10, n_ubatch 8, keep 3: 8 would leave 2 -> truncate to 7
    batch_builder b;
    b.add_run(0, 0, 10);
    ba.init(b.view(), nullptr, 1, false);
    ba.split_reset();
    std::vector<uint32_t> got;
    for (ubatch u = ba.split_equal(8, true, 3); !u.empty(); u = ba.split_equal(8, true, 3)) {
      got.push_back(u.n_tokens);
    }
    EXPECT_EQ(got, (std::vector<uint32_t>{7, 3}));
  }
  {
    // sequence of 9: 8 + 1 left -> 9 > 8, truncate to 6, then 3
    batch_builder b;
    b.add_run(0, 0, 9);
    ba.init(b.view(), nullptr, 1, false);
    std::vector<uint32_t> got;
    for (ubatch u = ba.split_equal(8, true, 3); !u.empty(); u = ba.split_equal(8, true, 3)) {
      got.push_back(u.n_tokens);
    }
    EXPECT_EQ(got, (std::vector<uint32_t>{6, 3}));
  }
  {
    // two sequences: seq 0 (5 tokens) would leave 1 < 3 after round 4 -> the
    // first set is resolved alone: 4 + 1 <= 8, extended to completion
    batch_builder b;
    b.add_run(0, 0, 5).add_run(1, 0, 8);
    ba.init(b.view(), nullptr, 2, false);
    const ubatch u = ba.split_equal(8, true, 3);
    EXPECT_EQ(u.n_seqs, 1U);
    EXPECT_EQ(u.n_tokens, 5U);
    EXPECT_EQ(std::vector<seq_id_t>(u.seq_id_unq.begin(), u.seq_id_unq.end()),
              std::vector<seq_id_t>{0});
    EXPECT_EQ(ba.n_used(), 5U);
  }
  EXPECT_EQ(thrown([&] { (void)ba.split_equal(3, true, 3); }), errc::invalid_arg);
}

TEST(BatchAllocrSplit, SeqTakesSubsetsOfTheCurrentSet) {
  batch_builder b;
  b.add(0, {0, 1}).add(1, {0, 1}).add(2, {0}).add(2, {1}).add(3, {0});
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  const auto ubs = split_all(ba, split_kind::seq, 8);
  expect_complete_and_ordered(ba, ubs, 8);
  ASSERT_EQ(ubs.size(), 2U);
  EXPECT_EQ(std::vector<uint32_t>(ubs[0].batch_idx.begin(), ubs[0].batch_idx.end()),
            (std::vector<uint32_t>{0, 1, 2, 4}));
  EXPECT_EQ(ubs[0].n_seqs, 1U);
  EXPECT_EQ(ubs[0].n_seq_tokens, 4U);
  EXPECT_EQ(ubs[0].n_seqs_unq, 2U);
  EXPECT_TRUE(ubs[0].equal_seqs);
  EXPECT_EQ(std::vector<uint32_t>(ubs[1].batch_idx.begin(), ubs[1].batch_idx.end()),
            std::vector<uint32_t>{3});
}

TEST(BatchAllocrSplit, SeqRespectsNUbatch) {
  batch_builder b;
  b.add_run(0, 0, 5).add_run(1, 0, 2);
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  const auto ubs = split_all(ba, split_kind::seq, 2);
  EXPECT_EQ(sizes(ubs), (std::vector<uint32_t>{2, 2, 1, 2}));
  expect_complete_and_ordered(ba, ubs, 2);
  for (const auto& u : ubs) {
    EXPECT_EQ(u.n_seqs, 1U);
    EXPECT_EQ(u.n_seqs_unq, 1U);
  }
}

// S-12: llama.cpp's split_equal / split_seq can hand out a later position of
// a sequence before an earlier one when sequence sets partially overlap.
TEST(BatchAllocrSplit, EqualKeepsSequenceOrderWithPartiallyOverlappingSets) {
  batch_allocr ba;
  {
    // seq 0: t0 (pos 0), t1 (pos 1, shared with seq 1), t2 (pos 2).
    // llama.cpp: ubatch 1 = set {0} = [t0, t2], ubatch 2 = [t1] -> 0, 2, 1.
    batch_builder b;
    b.add(0, {0}).add(1, {0, 1}).add(2, {0});
    ba.init(b.view(), nullptr, 2, false);
    const auto ubs = split_all(ba, split_kind::equal, 8);
    expect_complete_and_ordered(ba, ubs, 8);
    EXPECT_EQ(sizes(ubs), (std::vector<uint32_t>{1, 1, 1}));
  }
  {
    // t0 {0} p0, t1 {0,1} p1, t2 {1} p2, t3 {0} p2. llama.cpp picks the sets
    // {0} and {1} first and hands out seq 1 pos 2 (t2) before pos 1 (t1).
    batch_builder b;
    b.add(0, {0}).add(1, {0, 1}).add(2, {1}).add(2, {0});
    ba.init(b.view(), nullptr, 2, false);
    const auto ubs = split_all(ba, split_kind::equal, 8);
    expect_complete_and_ordered(ba, ubs, 8);
    EXPECT_EQ(sizes(ubs), (std::vector<uint32_t>{1, 1, 2}));
  }
}

// S-12 with n_keep_tail: resolving the first set alone must not extend it
// past a token of a partially overlapping set (llama.cpp does).
TEST(BatchAllocrSplit, EqualKeepTailKeepsSequenceOrderWithPartiallyOverlappingSets) {
  batch_allocr ba;
  {
    // t0 {0} p0, t1 {0,1} p1, t2 {0} p2. llama.cpp with n_keep_tail 2:
    // [t0, t2] [t1], i.e. seq 0 receives p2 before p1.
    batch_builder b;
    b.add(0, {0}).add(1, {0, 1}).add(2, {0});
    ba.init(b.view(), nullptr, 4, false);
    std::vector<ubatch> ubs;
    for (ubatch u = ba.split_equal(4, false, 2); !u.empty(); u = ba.split_equal(4, false, 2)) {
      ubs.push_back(u);
    }
    expect_complete_and_ordered(ba, ubs, 4);
    EXPECT_EQ(sizes(ubs), (std::vector<uint32_t>{1, 1, 1}));
  }
  {
    // the set {0} is blocked by t2 {0,1}: [t0, t1] first, then t2, then t3, t4
    batch_builder b;
    b.add(0, {0}).add(1, {0}).add(2, {0, 1}).add(3, {0}).add(4, {0});
    ba.init(b.view(), nullptr, 2, false);
    std::vector<ubatch> ubs;
    for (ubatch u = ba.split_equal(8, false, 3); !u.empty(); u = ba.split_equal(8, false, 3)) {
      ubs.push_back(u);
    }
    expect_complete_and_ordered(ba, ubs, 8);
    EXPECT_EQ(sizes(ubs), (std::vector<uint32_t>{2, 1, 2}));
  }
}

TEST(BatchAllocrSplit, SeqKeepsSequenceOrderWithPartiallyOverlappingSets) {
  // t0 {0,1} p0, t1 {0} p1, t2 {1} p1, t3 {0,1} p2, t4 {0} p3. llama.cpp:
  // ubatch 1 = [t0, t1, t4], i.e. seq 0 sees pos 3 before pos 2 (t3).
  batch_builder b;
  b.add(0, {0, 1}).add(1, {0}).add(1, {1}).add(2, {0, 1}).add(3, {0});
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  const auto ubs = split_all(ba, split_kind::seq, 8);
  expect_complete_and_ordered(ba, ubs, 8);
  ASSERT_EQ(ubs.size(), 3U);
  EXPECT_EQ(std::vector<uint32_t>(ubs[0].batch_idx.begin(), ubs[0].batch_idx.end()),
            (std::vector<uint32_t>{0, 1}));
  EXPECT_EQ(std::vector<uint32_t>(ubs[2].batch_idx.begin(), ubs[2].batch_idx.end()),
            (std::vector<uint32_t>{3, 4}));
}

TEST(BatchAllocrSplit, ZeroNUbatchIsRejected) {
  batch_allocr ba;
  ba.init(default_view(2), nullptr, 1, false);
  EXPECT_EQ(thrown([&] { (void)ba.split_simple(0); }), errc::invalid_arg);
  EXPECT_EQ(thrown([&] { (void)ba.split_equal(0, false); }), errc::invalid_arg);
  EXPECT_EQ(thrown([&] { (void)ba.split_seq(0); }), errc::invalid_arg);
}

TEST(BatchAllocrSplit, OutIdsFollowTheUbatchOrder) {
  batch_builder b;
  b.add(0, {0}, true).add(0, {1}, true).add(1, {0}, false).add(1, {1}, true);
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  EXPECT_EQ(ba.n_outputs(), 3U);
  (void)split_all(ba, split_kind::equal, 8);  // set-major: 0, 2 | 1, 3
  EXPECT_EQ(std::vector<uint32_t>(ba.out_ids().begin(), ba.out_ids().end()),
            (std::vector<uint32_t>{0, 1, 3}));
  ba.split_reset();
  EXPECT_TRUE(ba.out_ids().empty());
}

// Deterministic random batches with shared tokens: every split hands out
// each token once, keeps per-sequence order and has the documented shape.
TEST(BatchAllocrSplit, RandomBatchesAllSplits) {
  std::mt19937 rng(1234);
  auto rnd = [&rng](uint32_t m) { return static_cast<uint32_t>(rng() % m); };
  for (int iter = 0; iter < 200; ++iter) {
    const uint32_t n_seq = 1 + rnd(5);
    batch_builder b;
    std::vector<pos_t> next(n_seq, 0);
    const uint32_t n = 1 + rnd(40);
    const bool shared_ok = iter % 2 == 0;
    for (uint32_t i = 0; i < n; ++i) {
      const auto s = static_cast<seq_id_t>(rnd(n_seq));
      if (shared_ok && n_seq > 1 && rnd(4) == 0) {
        // a token shared by s and s2: both must continue at the same position
        const auto s2 = static_cast<seq_id_t>((static_cast<uint32_t>(s) + 1) % n_seq);
        const pos_t p = std::max(next[static_cast<size_t>(s)], next[static_cast<size_t>(s2)]);
        if (p != next[static_cast<size_t>(s)] || p != next[static_cast<size_t>(s2)]) {
          continue;
        }
        b.add(p, {s, s2});
        next[static_cast<size_t>(s)] = next[static_cast<size_t>(s2)] = p + 1;
      } else {
        b.add(next[static_cast<size_t>(s)]++, {s});
      }
    }
    if (b.size() == 0) {
      continue;
    }
    batch_allocr ba;
    ba.init(b.view(), nullptr, n_seq, false);
    const uint32_t n_ubatch = 1 + rnd(9);
    for (const split_kind k :
         {split_kind::simple, split_kind::equal, split_kind::equal_seq, split_kind::seq}) {
      const auto ubs = split_all(ba, k, n_ubatch);
      if (k == split_kind::equal_seq && !shared_ok) {
        expect_complete_and_ordered(ba, ubs, n_ubatch);
        if (n_ubatch > 1) {
          const uint32_t tail = 1 + rnd(n_ubatch - 1);
          expect_complete_and_ordered(ba, split_all(ba, k, n_ubatch, tail), n_ubatch);
        }
      } else if (k == split_kind::equal) {
        expect_complete_and_ordered(ba, ubs, n_ubatch);
        if (n_ubatch > 1) {
          // n_keep_tail with coupled tokens (unified hybrid, sequential = false)
          const uint32_t tail = 1 + rnd(n_ubatch - 1);
          expect_complete_and_ordered(ba, split_all(ba, k, n_ubatch, tail), n_ubatch);
        }
      } else if (k != split_kind::equal_seq) {
        expect_complete_and_ordered(ba, ubs, n_ubatch);
        if (k == split_kind::seq) {
          for (const auto& u : ubs) {
            EXPECT_EQ(u.n_seqs, 1U);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- reserve

TEST(BatchAllocrReserve, Shape) {
  batch_allocr ba;
  ba.init(default_view(3), nullptr, 1, false);
  const ubatch u = ba.ubatch_reserve(4, 3);
  EXPECT_EQ(ba.n_tokens(), 0U);  // the allocator is cleared, as in llama.cpp
  EXPECT_EQ(u.n_tokens, 12U);
  EXPECT_EQ(u.n_seq_tokens, 4U);
  EXPECT_EQ(u.n_seqs, 3U);
  EXPECT_EQ(u.n_seqs_unq, 3U);
  EXPECT_TRUE(u.equal_seqs);
  expect_well_formed(u, 12);
  EXPECT_EQ(std::vector<seq_id_t>(u.seq_id_unq.begin(), u.seq_id_unq.end()),
            (std::vector<seq_id_t>{0, 1, 2}));
  for (uint32_t i = 0; i < 12; ++i) {
    EXPECT_EQ(seqs_of(u, i), std::vector<seq_id_t>{static_cast<seq_id_t>(i / 4)});
    EXPECT_EQ(u.pos[i], static_cast<pos_t>(i % 4));
    EXPECT_EQ(u.output[i], 0);
    EXPECT_EQ(u.batch_idx[i], i);
  }
}

TEST(BatchAllocrReserve, InvalidArguments) {
  batch_allocr ba;
  EXPECT_EQ(thrown([&] { (void)ba.ubatch_reserve(0, 1); }), errc::invalid_arg);
  EXPECT_EQ(thrown([&] { (void)ba.ubatch_reserve(1, 0); }), errc::invalid_arg);
  EXPECT_EQ(thrown([&] { (void)ba.ubatch_reserve(1, max_seq + 1); }), errc::invalid_arg);
  EXPECT_EQ(thrown([&] { (void)ba.ubatch_reserve(1U << 30, 8); }), errc::invalid_arg);
  EXPECT_EQ(ba.ubatch_reserve(2, max_seq).n_tokens, 2U * max_seq);
}

// ---------------------------------------------------------------- lifetime

TEST(BatchAllocrLifetime, UbatchesSurviveSplitResetAndMove) {
  batch_builder b;
  b.add_run(0, 0, 10).add_run(1, 0, 6);
  batch_allocr ba;
  ba.init(b.view(), nullptr, 2, false);
  const auto first = split_all(ba, split_kind::equal, 4);
  std::vector<std::vector<pos_t>> saved;
  for (const auto& u : first) {
    saved.push_back(to_vec(u.pos));
  }
  // re-split several times with different strategies; the arena only grows
  for (int r = 0; r < 3; ++r) {
    (void)split_all(ba, split_kind::simple, 3);
    (void)split_all(ba, split_kind::seq, 5);
  }
  batch_allocr moved = std::move(ba);
  for (size_t i = 0; i < first.size(); ++i) {
    EXPECT_EQ(to_vec(first[i].pos), saved[i]);
    expect_well_formed(first[i], 4);
  }
  // the moved-to allocator continues where the old one was
  EXPECT_EQ(moved.n_tokens(), 16U);
  // a moved-from allocator is empty and can be initialised again
  EXPECT_EQ(ba.n_tokens(), 0U);  // NOLINT(bugprone-use-after-move)
  EXPECT_TRUE(ba.split_simple(4).empty());
  ba.init(default_view(2), nullptr, 1, false);
  EXPECT_EQ(ba.n_tokens(), 2U);
}

// Contract L2: epoch tokens observe re-initialisation and destruction.
TEST(BatchAllocrLifetime, EpochTokenExpiresWithTheUbatches) {
  batch_allocr::epoch_token t0;
  batch_allocr::epoch_token t2;
  {
    batch_allocr ba;
    ba.init(default_view(3), nullptr, 1, false);
    const batch_allocr::epoch_token t1 = ba.epoch();
    EXPECT_TRUE(t1.tracking());
    (void)ba.split_simple(2);
    ba.split_reset();  // keeps the ubatches
    EXPECT_FALSE(t1.expired());
    batch_allocr moved(std::move(ba));  // so does moving
    EXPECT_FALSE(t1.expired());
    const uint64_t g = moved.generation();
    (void)moved.ubatch_reserve(1, 1);
    EXPECT_TRUE(t1.expired());
    EXPECT_NE(moved.generation(), g);
    t2 = moved.epoch();
    moved.init(default_view(1), nullptr, 1, false);
    EXPECT_TRUE(t2.expired());
    t2 = moved.epoch();
    EXPECT_FALSE(t2.expired());
  }
  EXPECT_TRUE(t2.expired());  // the allocator is gone
  EXPECT_FALSE(t0.expired());
  EXPECT_FALSE(t0.tracking());
}

TEST(BatchAllocrLifetime, SpansPointIntoTheArenaNotIntoTheInput) {
  batch_builder b;
  b.add_run(0, 0, 4);
  ubatch u;
  batch_allocr ba;
  {
    batch_builder tmp;
    tmp.add_run(0, 0, 4, true);
    ba.init(tmp.view(), nullptr, 1, false);
    u = ba.split_simple(8);
  }  // the input arrays are gone
  EXPECT_EQ(to_vec(u.pos), (std::vector<pos_t>{0, 1, 2, 3}));
  EXPECT_EQ(seqs_of(u, 3), std::vector<seq_id_t>{0});
  EXPECT_EQ(u.output[3], 1);
}

// ---------------------------------------------------------------- chunk_sizes

TEST(ChunkSizes, Values) {
  EXPECT_EQ(chunk_sizes(5000, 2048), (std::vector<uint32_t>{2048, 2048, 904}));
  EXPECT_EQ(chunk_sizes(4096, 2048), (std::vector<uint32_t>{2048, 2048}));
  EXPECT_EQ(chunk_sizes(1, 2048), std::vector<uint32_t>{1});
  EXPECT_TRUE(chunk_sizes(0, 2048).empty());
  EXPECT_EQ(chunk_sizes(5, 1), (std::vector<uint32_t>{1, 1, 1, 1, 1}));
  const auto big = chunk_sizes(std::numeric_limits<uint32_t>::max(), 1U << 31);
  EXPECT_EQ(big, (std::vector<uint32_t>{1U << 31, (1U << 31) - 1}));
  EXPECT_EQ(thrown([] { (void)chunk_sizes(10, 0); }), errc::invalid_arg);
}

}  // namespace
}  // namespace babe::kv
