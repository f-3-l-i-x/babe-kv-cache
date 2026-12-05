// Unit tests for kv_cells (docs/plan.md 6.1, 13.2): every operation, the
// invariants I1-I4 and I6 (positive and negative), snapshots.
#include <gtest/gtest.h>

#include <babe_kv/error.hpp>
#include <babe_kv/kv_cells.hpp>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::test {

// White-box access to corrupt internals (declared as friend in kv_cells.hpp).
struct kv_cells_access {
  static std::vector<pos_t>& pos(kv_cells& c) { return c.pos_; }
  static std::vector<pos_t>& shift(kv_cells& c) { return c.shift_; }
  static std::set<uint32_t>& used(kv_cells& c) { return c.used_; }
  static std::set<std::pair<pos_t, uint32_t>>& seq_pos(kv_cells& c, seq_id_t s) {
    return c.seq_pos_[static_cast<size_t>(s)];
  }
  static bool& has_shift(kv_cells& c) { return c.has_shift_; }
};

namespace {

using vec = std::vector<uint32_t>;

// Occupy cell i with position p for the given sequences.
void put(kv_cells& c, uint32_t i, pos_t p, std::initializer_list<seq_id_t> seqs) {
  c.pos_set(i, p);
  for (const seq_id_t s : seqs) {
    c.seq_add(i, s);
  }
}

errc code_of(const std::function<void()>& f) {
  try {
    f();
  } catch (const error& e) {
    return e.code();
  }
  return errc::ok;
}

std::string invariant_message(const kv_cells& c) {
  try {
    c.check_invariants();
  } catch (const error& e) {
    EXPECT_EQ(e.code(), errc::internal);
    return e.what();
  }
  return {};
}

TEST(SeqSet, Operations) {
  seq_set s;
  EXPECT_TRUE(s.none());
  EXPECT_EQ(s.first(), -1);
  s.set(255);
  s.set(3);
  s.set(64);
  EXPECT_EQ(s.count(), 3);
  EXPECT_TRUE(s.test(64));
  EXPECT_FALSE(s.test(65));
  EXPECT_EQ(s.first(), 3);
  std::vector<seq_id_t> ids;
  s.for_each([&](seq_id_t q) { ids.push_back(q); });
  EXPECT_EQ(ids, (std::vector<seq_id_t>{3, 64, 255}));
  s.reset(3);
  EXPECT_EQ(s.first(), 64);
  s.clear();
  EXPECT_TRUE(s.none());
}

TEST(KvCells, FreshCellsAreEmpty) {
  kv_cells c;
  c.resize(8);
  EXPECT_EQ(c.size(), 8u);
  EXPECT_EQ(c.get_used(), 0u);
  EXPECT_EQ(c.used_max_p1(), 0u);
  EXPECT_EQ(c.used_min(), 0u);  // like llama_kv_cells::used_min (llama-kv-cells.h:134-138)
  EXPECT_FALSE(c.get_has_shift());
  for (uint32_t i = 0; i < 8; ++i) {
    EXPECT_TRUE(c.is_empty(i));
    EXPECT_EQ(c.pos_get(i), -1);
    EXPECT_EQ(c.seq_count(i), 0);
  }
  EXPECT_EQ(c.seq_pos_min(0), -1);
  EXPECT_EQ(c.seq_pos_max(0), -1);
  c.check_invariants();
}

TEST(KvCells, PosSetAndSeqAdd) {
  kv_cells c;
  c.resize(8);
  put(c, 2, 10, {0});
  put(c, 5, 11, {0, 3});
  c.check_invariants();
  EXPECT_EQ(c.get_used(), 2u);
  EXPECT_EQ(c.used_min(), 2u);
  EXPECT_EQ(c.used_max_p1(), 6u);
  EXPECT_FALSE(c.is_empty(2));
  EXPECT_EQ(c.pos_get(5), 11);
  EXPECT_TRUE(c.seq_has(5, 3));
  EXPECT_FALSE(c.seq_has(2, 3));
  EXPECT_EQ(c.seq_count(5), 2);
  EXPECT_EQ(c.seq_get(2), 0);
  EXPECT_EQ(code_of([&] { (void)c.seq_get(5); }), errc::invalid_arg);
  EXPECT_EQ(c.seq_pos_min(0), 10);
  EXPECT_EQ(c.seq_pos_max(0), 11);
  EXPECT_EQ(c.seq_pos_min(3), 11);
  EXPECT_EQ(c.seq_n_cells(0), 2u);
  EXPECT_TRUE(c.pos_in(2, 10, 11));
  EXPECT_FALSE(c.pos_in(2, 0, 10));
  EXPECT_FALSE(c.pos_in(0, 0, 100));  // empty cell
}

TEST(KvCells, PreconditionsThrow) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 0, {0});
  EXPECT_EQ(code_of([&] { c.pos_set(0, 1); }), errc::invalid_arg);   // occupied
  EXPECT_EQ(code_of([&] { c.pos_set(1, -1); }), errc::invalid_arg);  // negative
  EXPECT_EQ(code_of([&] { c.seq_add(1, 0); }), errc::invalid_arg);   // empty cell
  EXPECT_EQ(code_of([&] { c.seq_add(0, 0); }), errc::invalid_arg);   // already has it
  EXPECT_EQ(code_of([&] { c.seq_rm(0, 1); }), errc::invalid_arg);    // does not have it
  EXPECT_EQ(code_of([&] { c.rm(1); }), errc::invalid_arg);           // empty
  EXPECT_EQ(code_of([&] { (void)c.pos_add(1, 1); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { c.pos_div(1, 2); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { c.pos_div(0, 0); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)c.is_empty(4); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)c.seq_pos_min(max_seq); }), errc::invalid_arg);
  EXPECT_EQ(code_of([&] { (void)c.seq_has(0, -1); }), errc::invalid_arg);
  c.check_invariants();
}

TEST(KvCells, SeqRmOnCell) {
  kv_cells c;
  c.resize(4);
  put(c, 1, 7, {0, 1});
  EXPECT_FALSE(c.seq_rm(1, 0));  // seq 1 remains
  EXPECT_EQ(c.seq_get(1), 1);
  EXPECT_EQ(c.seq_pos_min(0), -1);
  c.check_invariants();
  EXPECT_TRUE(c.seq_rm(1, 1));  // now empty
  EXPECT_TRUE(c.is_empty(1));
  EXPECT_EQ(c.get_used(), 0u);
  c.check_invariants();
}

TEST(KvCells, SeqKeepOnCell) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 0, {0, 1, 2});
  put(c, 1, 1, {2});
  EXPECT_FALSE(c.seq_keep(0, 1));  // reduced to {1}
  EXPECT_EQ(c.seq_count(0), 1);
  EXPECT_EQ(c.seq_get(0), 1);
  EXPECT_EQ(c.seq_pos_max(0), -1);
  EXPECT_TRUE(c.seq_keep(1, 1));  // occupied without 1: cleared
  EXPECT_TRUE(c.is_empty(1));
  EXPECT_FALSE(c.seq_keep(2, 1));  // empty: nothing
  c.check_invariants();
  EXPECT_EQ(c.get_used(), 1u);
  EXPECT_EQ(c.seq_pos_min(2), -1);
}

TEST(KvCells, RmClearsAllOwners) {
  kv_cells c;
  c.resize(4);
  put(c, 3, 5, {0, 4});
  c.rm(3);
  EXPECT_TRUE(c.is_empty(3));
  EXPECT_EQ(c.seq_pos_min(0), -1);
  EXPECT_EQ(c.seq_pos_min(4), -1);
  EXPECT_EQ(c.used_max_p1(), 0u);
  c.check_invariants();
}

TEST(KvCells, PosAddAccumulatesShift) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 10, {0});
  EXPECT_FALSE(c.pos_add(0, 5));
  EXPECT_FALSE(c.pos_add(0, -3));
  EXPECT_EQ(c.pos_get(0), 12);
  EXPECT_EQ(c.get_shift(0), 2);  // new - old, accumulated
  EXPECT_TRUE(c.get_has_shift());
  EXPECT_EQ(c.seq_pos_max(0), 12);
  c.check_invariants();
  c.reset_shift();
  EXPECT_EQ(c.get_shift(0), 0);
  EXPECT_FALSE(c.get_has_shift());
  EXPECT_EQ(c.pos_get(0), 12);
  c.check_invariants();
}

TEST(KvCells, PosAddToZeroKeepsCell) {
  kv_cells c;
  c.resize(2);
  put(c, 0, 4, {0});
  EXPECT_FALSE(c.pos_add(0, -4));
  EXPECT_EQ(c.pos_get(0), 0);
  EXPECT_FALSE(c.is_empty(0));
  c.check_invariants();
}

TEST(KvCells, PosAddIntoNegativeClearsForAllOwners) {
  kv_cells c;
  c.resize(4);
  put(c, 1, 3, {0, 1});
  put(c, 2, 4, {1});
  EXPECT_TRUE(c.pos_add(1, -4));
  EXPECT_TRUE(c.is_empty(1));
  EXPECT_EQ(c.get_shift(1), 0);
  EXPECT_TRUE(c.get_has_shift());  // stays set (llama.cpp)
  EXPECT_EQ(c.seq_pos_min(0), -1);
  EXPECT_EQ(c.seq_pos_min(1), 4);
  EXPECT_EQ(c.get_used(), 1u);
  c.check_invariants();
}

TEST(KvCells, PosDivShiftIsNewMinusOld) {
  // docs/semantics.md S-08: llama.cpp accumulates old - new here
  kv_cells c;
  c.resize(4);
  put(c, 0, 9, {0});
  put(c, 1, 0, {1});
  c.pos_div(0, 2);
  EXPECT_EQ(c.pos_get(0), 4);
  EXPECT_EQ(c.get_shift(0), 4 - 9);
  c.pos_div(1, 3);  // pos 0 stays 0, has_shift is set anyway
  EXPECT_EQ(c.pos_get(1), 0);
  EXPECT_EQ(c.get_shift(1), 0);
  EXPECT_TRUE(c.get_has_shift());
  c.check_invariants();
}

TEST(KvCells, PosAddOverflowThrowsWithoutChange) {
  kv_cells c;
  c.resize(2);
  put(c, 0, 5, {0});
  const kv_cells before = c;
  EXPECT_EQ(code_of([&] { (void)c.pos_add(0, std::numeric_limits<pos_t>::max()); }),
            errc::invalid_arg);
  EXPECT_TRUE(c == before);
}

TEST(KvCells, RangeSeqRmReturnsLowestFreedIndex) {
  kv_cells c;
  c.resize(8);
  put(c, 0, 0, {0});
  put(c, 5, 1, {0});
  put(c, 3, 2, {0, 1});  // shared: not freed
  put(c, 6, 3, {0});
  EXPECT_EQ(c.seq_rm(0, 1, 3), 5u);  // pos 1 (cell 5), pos 2 (cell 3, keeps seq 1)
  EXPECT_FALSE(c.is_empty(3));
  EXPECT_EQ(c.seq_pos_min(0), 0);
  EXPECT_EQ(c.seq_pos_max(0), 3);
  EXPECT_EQ(c.seq_rm(0, 10, 20), 8u);  // nothing -> size()
  c.check_invariants();
}

TEST(KvCells, SeqCellsOrderedByPosition) {
  kv_cells c;
  c.resize(8);
  put(c, 7, 0, {2});
  put(c, 1, 2, {2});
  put(c, 4, 1, {2});
  EXPECT_EQ(c.seq_cells(2, 0, 100), (vec{7, 4, 1}));
  EXPECT_EQ(c.seq_cells(2, 1, 2), (vec{4}));
  EXPECT_TRUE(c.seq_cells(2, 5, 1).empty());
}

TEST(KvCells, SeqPosMinMaxTrackRemovals) {
  kv_cells c;
  c.resize(8);
  for (uint32_t i = 0; i < 6; ++i) {
    put(c, i, static_cast<pos_t>(10 + i), {0});
  }
  c.rm(0);
  c.rm(5);
  EXPECT_EQ(c.seq_pos_min(0), 11);
  EXPECT_EQ(c.seq_pos_max(0), 14);
  (void)c.seq_rm(2, 0);
  EXPECT_EQ(c.seq_pos_min(0), 11);  // gap in the middle is allowed
  EXPECT_EQ(c.seq_n_cells(0), 3u);
  c.check_invariants();
}

TEST(KvCells, MergedPositionsAreExemptFromI6) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 4, {0});
  put(c, 1, 5, {0});
  EXPECT_FALSE(c.seq_merged(0));
  c.pos_div(0, 2);
  c.pos_div(1, 2);  // both at position 2 now (self-extend style)
  EXPECT_TRUE(c.seq_merged(0));
  EXPECT_EQ(c.seq_pos_min(0), 2);
  EXPECT_EQ(c.seq_pos_max(0), 2);
  c.check_invariants();
  c.rm(0);
  c.rm(1);
  EXPECT_FALSE(c.seq_merged(0));  // cleared when the sequence is empty
  c.check_invariants();
}

TEST(KvCells, ShiftingTheOnlyCellOfAMergedSequenceKeepsTheMark) {  // S-24
  // the mark is kept until the sequence loses its last cell: pos_add and
  // pos_div re-key the index node of the only cell in place and do not
  // empty the sequence on the way
  kv_cells c;
  c.resize(4);
  put(c, 0, 4, {0});
  put(c, 1, 5, {0});
  c.pos_add(1, -1);  // both at position 4
  ASSERT_TRUE(c.seq_merged(0));
  c.rm(0);
  ASSERT_EQ(c.seq_n_cells(0), 1u);
  EXPECT_TRUE(c.seq_merged(0));
  c.pos_add(1, 3);
  EXPECT_TRUE(c.seq_merged(0));
  EXPECT_EQ(c.seq_pos_max(0), 7);
  c.pos_div(1, 2);
  EXPECT_TRUE(c.seq_merged(0));
  EXPECT_EQ(c.seq_pos_max(0), 3);
  c.check_invariants();
  EXPECT_FALSE(c.pos_add(1, -2));
  EXPECT_TRUE(c.seq_merged(0));
  EXPECT_TRUE(c.pos_add(1, -2));  // negative: the cell is cleared, the sequence empty
  EXPECT_FALSE(c.seq_merged(0));
  c.check_invariants();
}

TEST(KvCells, RestoreCellPutsBackEveryCellWithoutAllocating) {
  // the undo log of kv_cache::prepare: single cells back into their earlier
  // states, in reverse order, nodes from a pool, flags restored last
  kv_cells c;
  c.resize(8);
  put(c, 0, 0, {0});
  put(c, 1, 1, {0, 1});
  put(c, 2, 2, {1});
  c.pos_add(2, -1);  // sequence 1 merged at position 1
  c.reset_shift();
  ASSERT_TRUE(c.seq_merged(1));
  const kv_cells before = c;
  const vec touched{1, 2, 3, 1};
  std::vector<kv_cells::cell_state> log;
  const kv_cells::flags_state flags = c.flags_get();
  kv_cells::node_pool pool;
  size_t n_cell = 0;
  size_t n_seq = 0;
  // change the cells one by one, logging each one first
  const auto record = [&](uint32_t i) {
    log.push_back(c.cell_get(i));
    n_cell += log.back().n_cell_nodes();
    n_seq += log.back().n_seq_nodes();
  };
  record(1);
  c.rm(1);
  record(2);
  c.seq_rm(2, 1);  // sequence 1 is empty now: the mark is gone
  EXPECT_FALSE(c.seq_merged(1));
  record(3);
  put(c, 3, 7, {2});
  record(1);
  put(c, 1, 9, {0, 2});
  c.check_invariants();
  kv_cells::reserve(pool, n_cell, n_seq);
  for (size_t k = log.size(); k-- > 0;) {
    c.restore_cell(touched[k], log[k], pool);
  }
  c.flags_set(flags);
  EXPECT_EQ(pool.n_cell_nodes(), 0u);
  EXPECT_EQ(pool.n_seq_nodes(), 0u);
  c.check_invariants();
  EXPECT_TRUE(c == before);
  EXPECT_EQ(c.digest(), before.digest());
}

TEST(KvCells, CpSetRestoresExactly) {
  kv_cells c;
  c.resize(8);
  put(c, 0, 0, {0});
  put(c, 1, 1, {0, 1});
  const kv_cells before = c;
  const vec idxs{1, 2, 3};
  const kv_cells saved = c.cp(idxs);
  EXPECT_EQ(saved.size(), 3u);
  // modify: reuse cell 1, fill 2 and 3
  c.rm(1);
  put(c, 1, 9, {2});
  put(c, 2, 10, {2});
  put(c, 3, 11, {0});
  c.check_invariants();
  c.set(idxs, saved);
  c.check_invariants();
  EXPECT_TRUE(c == before);
  EXPECT_EQ(code_of([&] { c.set(vec{1}, saved); }), errc::invalid_arg);  // size mismatch
}

TEST(KvCells, SnapshotAllRestoresExactly) {
  kv_cells c;
  c.resize(8);
  put(c, 0, 0, {0});
  put(c, 4, 1, {0, 1});
  (void)c.pos_add(4, 2);
  const kv_cells snap = c.snapshot_all();
  c.reset();
  put(c, 7, 3, {5});
  c.restore_all(snap);
  EXPECT_TRUE(c == snap);
  EXPECT_EQ(c.get_shift(4), 2);
  EXPECT_TRUE(c.get_has_shift());
  c.check_invariants();
}

TEST(KvCells, ResetAndResize) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 0, {0});
  (void)c.pos_add(0, 1);
  c.reset();
  EXPECT_EQ(c.size(), 4u);
  EXPECT_EQ(c.get_used(), 0u);
  EXPECT_FALSE(c.get_has_shift());
  c.resize(2);
  EXPECT_EQ(c.size(), 2u);
  c.check_invariants();
}

TEST(KvCells, DigestChangesWithMetadata) {
  kv_cells a;
  a.resize(4);
  kv_cells b = a;
  EXPECT_EQ(a.digest(), b.digest());
  put(a, 0, 0, {0});
  EXPECT_NE(a.digest(), b.digest());
  put(b, 0, 0, {1});
  EXPECT_NE(a.digest(), b.digest());
  a.rm(0);
  b.rm(0);
  EXPECT_EQ(a.digest(), b.digest());
}

// --- invariant detection: corrupt one field at a time

TEST(KvCellsInvariants, I1PositionWithoutSequence) {
  kv_cells c;
  c.resize(4);
  c.pos_set(1, 3);  // transiently violates I1 until seq_add
  EXPECT_NE(invariant_message(c).find("I1"), std::string::npos);
  c.seq_add(1, 0);
  EXPECT_EQ(invariant_message(c), "");
}

TEST(KvCellsInvariants, I1SequenceWithoutPosition) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 2, {0});
  kv_cells_access::pos(c)[0] = -1;
  EXPECT_NE(invariant_message(c).find("I1"), std::string::npos);
}

TEST(KvCellsInvariants, I2UsedSetMismatch) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 2, {0});
  kv_cells_access::used(c).insert(3);
  EXPECT_NE(invariant_message(c).find("I2"), std::string::npos);
  kv_cells_access::used(c).erase(3);
  kv_cells_access::used(c).erase(0);
  EXPECT_NE(invariant_message(c).find("I2"), std::string::npos);
}

TEST(KvCellsInvariants, I3PositionIndexMismatch) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 2, {0});
  kv_cells_access::seq_pos(c, 0).clear();
  EXPECT_NE(invariant_message(c).find("I3"), std::string::npos);
  kv_cells d;
  d.resize(4);
  put(d, 0, 2, {0});
  kv_cells_access::seq_pos(d, 1).insert({2, 0});
  EXPECT_NE(invariant_message(d).find("I3"), std::string::npos);
}

TEST(KvCellsInvariants, I4UsedMaxP1) {
  // used_max_p1 is derived from the used set; a stale entry beyond the last
  // occupied cell is reported (as I2 for the empty cell or I4)
  kv_cells c;
  c.resize(8);
  put(c, 2, 0, {0});
  kv_cells_access::used(c).insert(6);
  const std::string msg = invariant_message(c);
  EXPECT_TRUE(msg.find("I2") != std::string::npos || msg.find("I4") != std::string::npos) << msg;
  EXPECT_EQ(c.used_max_p1(), 7u);
}

TEST(KvCellsInvariants, I6DuplicatePosition) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 5, {0});
  put(c, 1, 5, {0});  // placement duplicate: not merged
  EXPECT_FALSE(c.seq_merged(0));
  EXPECT_NE(invariant_message(c).find("I6"), std::string::npos);
}

TEST(KvCellsInvariants, ShiftConsistency) {
  kv_cells c;
  c.resize(4);
  put(c, 0, 5, {0});
  kv_cells_access::shift(c)[0] = 3;  // shift without has_shift
  EXPECT_NE(invariant_message(c).find("has_shift"), std::string::npos);
  kv_cells_access::has_shift(c) = true;
  EXPECT_EQ(invariant_message(c), "");
  kv_cells_access::shift(c)[2] = 1;  // shift on an empty cell
  EXPECT_NE(invariant_message(c).find("empty cell"), std::string::npos);
}

}  // namespace
}  // namespace babe::kv::test
