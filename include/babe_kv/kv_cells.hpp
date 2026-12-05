// Cell metadata of one KV stream (docs/plan.md 6.1; llama_kv_cells in
// src/llama-kv-cells.h, verified in docs/llama-verification.md part 1,
// section 2).
//
// A cell holds one position and the set of sequences that share it. Empty
// cells have position -1 and no sequence. Per sequence, the positions of its
// cells are kept as an ordered multiset of (pos, cell) pairs, so that
// seq_pos_min/max are O(1) and range removals O(log n + k) (llama.cpp uses the
// same structure; the plan's map<pos, count> would lose the cell index).
//
// Invariants (check_invariants(), plan 6.1):
//   I1 pos == -1 <=> the cell has no sequence;
//   I2 get_used() == number of non-empty cells, used set == non-empty cells;
//   I3 seq_pos[s] == {(pos[i], i) : s in seq[i]};
//   I4 used_max_p1() > every occupied index (and == max + 1);
//   I6 no (seq, pos) pair occurs twice, except for sequences whose positions
//      were merged by pos_add / pos_div (seq_merged(); llama.cpp's
//      self-extend relies on seq_div merging positions, docs/semantics.md);
//   plus: empty cells have shift 0; without has_shift every shift is 0.
// I5 (sequence lives only in its stream) and I7 (SWA reuse leaves no older
// positions) are cache-level invariants, checked by kv_cache.
#pragma once

#include <babe_kv/export.h>
#include <babe_kv/types.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace babe::kv {

namespace test {
struct kv_cells_access;  // white-box tests: corrupts internals to test check_invariants
}  // namespace test

/// Set of sequence ids in [0, max_seq) (std::bitset<max_seq> with fast
/// iteration).
class seq_set {
 public:
  [[nodiscard]] bool test(seq_id_t s) const noexcept { return ((w_[word(s)] >> bit(s)) & 1u) != 0; }
  void set(seq_id_t s) noexcept { w_[word(s)] |= uint64_t{1} << bit(s); }
  void reset(seq_id_t s) noexcept { w_[word(s)] &= ~(uint64_t{1} << bit(s)); }
  void clear() noexcept { w_ = {}; }
  [[nodiscard]] bool none() const noexcept { return (w_[0] | w_[1] | w_[2] | w_[3]) == 0; }
  [[nodiscard]] int count() const noexcept {
    return std::popcount(w_[0]) + std::popcount(w_[1]) + std::popcount(w_[2]) +
           std::popcount(w_[3]);
  }
  /// Smallest id in the set, -1 if empty.
  [[nodiscard]] seq_id_t first() const noexcept {
    for (size_t k = 0; k < n_words; ++k) {
      if (w_[k] != 0) {
        return static_cast<seq_id_t>(k * 64 + static_cast<size_t>(std::countr_zero(w_[k])));
      }
    }
    return -1;
  }
  /// Calls f(s) for every id in ascending order.
  template <class F>
  void for_each(const F& f) const {
    for (size_t k = 0; k < n_words; ++k) {
      uint64_t w = w_[k];
      while (w != 0) {
        f(static_cast<seq_id_t>(k * 64 + static_cast<size_t>(std::countr_zero(w))));
        w &= w - 1;
      }
    }
  }
  [[nodiscard]] const std::array<uint64_t, 4>& words() const noexcept { return w_; }
  friend bool operator==(const seq_set&, const seq_set&) = default;

 private:
  static constexpr size_t n_words = 4;
  static_assert(max_seq == 256, "seq_set assumes max_seq == 256");
  static size_t word(seq_id_t s) noexcept { return static_cast<size_t>(s) >> 6; }
  static unsigned bit(seq_id_t s) noexcept { return static_cast<unsigned>(s) & 63u; }
  std::array<uint64_t, 4> w_{};
};

class BABE_KV_EXPORT kv_cells {
 public:
  /// Reserved per-cell extension (M-RoPE 2D position, token id; llama_kv_cell_ext,
  /// 12 bytes). Unused in v0.1, but copied by cp/set and snapshots.
  struct cell_ext {
    int32_t x = 0;
    int32_t y = 0;
    int32_t tok = -1;
    friend bool operator==(const cell_ext&, const cell_ext&) = default;
  };

  /// Nodes of the cell index allocated in advance (reserve()). pos_set and
  /// seq_add with a pool take their node from it and do not allocate while it
  /// holds one, so a caller can allocate first and then change the cells
  /// without a failure point in between (strong guarantee of
  /// kv_cache::apply_ubatch and kv_cache::seq_cp, docs/semantics.md S-87).
  /// Any kv_cells can use the nodes of any pool.
  class node_pool {
   public:
    [[nodiscard]] size_t n_cell_nodes() const noexcept { return cell_nodes_.size(); }
    [[nodiscard]] size_t n_seq_nodes() const noexcept { return seq_nodes_.size(); }

   private:
    friend class kv_cells;
    std::vector<std::set<uint32_t>::node_type> cell_nodes_;
    std::vector<std::set<std::pair<pos_t, uint32_t>>::node_type> seq_nodes_;
  };
  /// Adds n_cell nodes for pos_set and n_seq nodes for seq_add to the pool.
  static void reserve(node_pool& pool, size_t n_cell, size_t n_seq);

  /// Resizes to n cells and empties everything.
  void resize(uint32_t n);
  /// Empties every cell (size unchanged).
  void reset();
  /// Sets every shift to 0 and has_shift to false (after a K-shift).
  void reset_shift() noexcept;

  [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(pos_.size()); }
  [[nodiscard]] uint32_t get_used() const noexcept { return static_cast<uint32_t>(used_.size()); }
  /// Index of the last occupied cell + 1, 0 if none.
  [[nodiscard]] uint32_t used_max_p1() const noexcept {
    return used_.empty() ? 0 : *used_.rbegin() + 1;
  }
  /// Index of the first occupied cell, 0 if none (llama_kv_cells::used_min).
  [[nodiscard]] uint32_t used_min() const noexcept { return used_.empty() ? 0 : *used_.begin(); }

  /// Position of every cell (-1 = empty, otherwise >= 0), for hot loops that
  /// keep the index in range themselves (the KQ mask).
  [[nodiscard]] std::span<const pos_t> positions() const noexcept { return pos_; }
  /// Sequence set of every cell, parallel to positions().
  [[nodiscard]] std::span<const seq_set> seq_sets() const noexcept { return seq_; }

  // --- per cell (i < size(), otherwise error(invalid_arg))
  [[nodiscard]] bool is_empty(uint32_t i) const;
  [[nodiscard]] pos_t pos_get(uint32_t i) const;
  /// Occupies an empty cell with position p in [0, max_pos] (no sequence yet:
  /// I1 holds again once seq_add follows). error(invalid_arg) if the cell is
  /// occupied or p is out of range. Unchanged if it throws.
  void pos_set(uint32_t i, pos_t p);
  /// pos_set with the index node taken from the pool.
  void pos_set(uint32_t i, pos_t p, node_pool& pool);
  /// pos in [p0, p1); false for an empty cell when p0 >= 0.
  [[nodiscard]] bool pos_in(uint32_t i, pos_t p0, pos_t p1) const;
  /// pos += d, shift += d (new - old), has_shift = true. If the position
  /// becomes negative the cell is cleared for all its sequences and true is
  /// returned. error(invalid_arg) on an empty cell or if the new position
  /// exceeds max_pos or the shift overflows. Does not allocate (the index
  /// nodes are re-keyed in place).
  bool pos_add(uint32_t i, pos_t d);
  /// pos /= d (d >= 1), shift += new - old (docs/semantics.md S-08: llama.cpp
  /// accumulates old - new), has_shift = true. error(invalid_arg) on an empty
  /// cell or d < 1. Does not allocate.
  void pos_div(uint32_t i, int d);
  /// Accumulated shift of the cell (0 for an empty cell).
  [[nodiscard]] pos_t get_shift(uint32_t i) const;
  [[nodiscard]] bool get_has_shift() const noexcept { return has_shift_; }
  [[nodiscard]] const cell_ext& ext_get(uint32_t i) const;

  [[nodiscard]] bool seq_has(uint32_t i, seq_id_t s) const;
  [[nodiscard]] int seq_count(uint32_t i) const;
  /// The only sequence of a cell with seq_count == 1 (error(invalid_arg) otherwise).
  [[nodiscard]] seq_id_t seq_get(uint32_t i) const;
  [[nodiscard]] const seq_set& seq_get_all(uint32_t i) const;
  /// Adds s to an occupied cell that does not have it yet (llama.cpp asserts
  /// both), otherwise error(invalid_arg). Unchanged if it throws.
  void seq_add(uint32_t i, seq_id_t s);
  /// seq_add with the index node taken from the pool.
  void seq_add(uint32_t i, seq_id_t s, node_pool& pool);
  // The removals below only erase index nodes: they never allocate.
  /// Removes s from a cell that has it (otherwise error(invalid_arg)); true if
  /// the cell is empty afterwards.
  bool seq_rm(uint32_t i, seq_id_t s);
  /// Cell has s: reduce it to {s}, false. Cell occupied without s: clear it,
  /// true. Empty cell: false.
  bool seq_keep(uint32_t i, seq_id_t s);
  /// Clears an occupied cell completely (error(invalid_arg) on an empty cell).
  void rm(uint32_t i);

  // --- per sequence (s in [0, max_seq), otherwise error(invalid_arg))
  /// Removes s from every cell with a position in [p0, p1); returns the lowest
  /// index of a cell that became empty, or size() if none did. Does not
  /// allocate.
  uint32_t seq_rm(seq_id_t s, pos_t p0, pos_t p1);
  /// Cells of s with a position in [p0, p1), ordered by (pos, cell).
  [[nodiscard]] std::vector<uint32_t> seq_cells(seq_id_t s, pos_t p0, pos_t p1) const;
  /// Calls f(cell) for the cells of seq_cells(s, p0, p1) in the same order,
  /// without allocating. f must not change the cells.
  template <class F>
  void for_each_cell(seq_id_t s, pos_t p0, pos_t p1, const F& f) const {
    check_seq(s);
    if (p0 >= p1) {
      return;
    }
    const auto& sp = seq_pos_[static_cast<size_t>(s)];
    for (auto it = sp.lower_bound({p0, 0}); it != sp.end() && it->first < p1; ++it) {
      f(it->second);
    }
  }
  /// Smallest / largest position of s, -1 if s has no cell. O(1).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const;
  /// Number of cells of s.
  [[nodiscard]] uint32_t seq_n_cells(seq_id_t s) const;
  /// true if pos_add / pos_div merged two positions of s (I6 exemption);
  /// cleared when s loses its last cell.
  [[nodiscard]] bool seq_merged(seq_id_t s) const;
  /// Marks s as merged (copies of a merged sequence, kv_cache::seq_cp).
  void seq_mark_merged(seq_id_t s);

  // --- snapshots (prepare / restore)
  /// Copy of the cells idxs[k] as cells 0..idxs.size()-1 (pos, shift, ext,
  /// seq). The per-sequence index of the copy is not maintained; it is only
  /// meant as input for set().
  [[nodiscard]] kv_cells cp(std::span<const uint32_t> idxs) const;
  /// Restores cell idxs[k] from cell k of `other` (a cp() result), fixing up
  /// the used set and the per-sequence positions.
  void set(std::span<const uint32_t> idxs, const kv_cells& other);
  [[nodiscard]] kv_cells snapshot_all() const { return *this; }
  void restore_all(const kv_cells& other) { *this = other; }

  // --- undo log of single cells (the dry run of kv_cache::prepare)
  /// Everything one cell holds.
  struct cell_state {
    pos_t pos = -1;
    pos_t shift = 0;
    cell_ext ext;
    seq_set seq;
    /// Index nodes that restore_cell needs for this state: one of the used
    /// set and one per sequence.
    [[nodiscard]] size_t n_cell_nodes() const noexcept { return pos == -1 ? 0 : 1; }
    [[nodiscard]] size_t n_seq_nodes() const noexcept {
      return pos == -1 ? 0 : static_cast<size_t>(seq.count());
    }
  };
  /// The flags of the whole stream that the cell operations change.
  struct flags_state {
    bool has_shift = false;
    seq_set merged;
  };
  [[nodiscard]] cell_state cell_get(uint32_t i) const;
  [[nodiscard]] flags_state flags_get() const noexcept { return {has_shift_, merged_}; }
  /// Puts cell i (i < size()) back into a state that cell_get returned,
  /// fixing up the used set and the per-sequence positions. Takes the index
  /// nodes from the pool (restore_cell does not allocate while the pool
  /// holds the nodes of cell_state::n_cell_nodes / n_seq_nodes) and does not
  /// touch has_shift / merged: restore those with flags_set once every cell
  /// is back. The state must be consistent with the other cells (the state
  /// cell i had before the changes being undone).
  void restore_cell(uint32_t i, const cell_state& st, node_pool& pool) noexcept;
  void flags_set(const flags_state& f) noexcept {
    has_shift_ = f.has_shift;
    merged_ = f.merged;
  }

  /// Throws error(internal) naming the violated invariant (see top of file).
  void check_invariants() const;

  /// 64-bit hash over the complete metadata (state_digest).
  [[nodiscard]] uint64_t digest() const noexcept;

  friend BABE_KV_EXPORT bool operator==(const kv_cells& a, const kv_cells& b);

 private:
  friend struct test::kv_cells_access;

  void check_index(uint32_t i) const;
  static void check_seq(seq_id_t s);
  void pos_set_impl(uint32_t i, pos_t p, node_pool* pool);
  void seq_add_impl(uint32_t i, seq_id_t s, node_pool* pool);
  // insert / erase (pos[i], i) for every sequence of cell i
  void seq_pos_add(uint32_t i);
  void seq_pos_rm(uint32_t i);
  void seq_pos_erase(seq_id_t s, pos_t p, uint32_t i);
  // (p_old, i) -> (pos[i], i) for every sequence of cell i, re-using the nodes
  void seq_pos_rekey(uint32_t i, pos_t p_old) noexcept;

  std::vector<pos_t> pos_;
  std::vector<pos_t> shift_;
  std::vector<cell_ext> ext_;
  std::vector<seq_set> seq_;
  bool has_shift_ = false;
  std::set<uint32_t> used_;
  std::array<std::set<std::pair<pos_t, uint32_t>>, max_seq> seq_pos_;
  seq_set merged_;
};

}  // namespace babe::kv
