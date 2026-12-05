// kv_cells: port of llama_kv_cells (src/llama-kv-cells.h at 32da68d) with the
// deviations documented in docs/semantics.md (S-08 pos_div sign, I6 merge
// tracking, explicit errors instead of asserts).
#include <babe_kv/error.hpp>
#include <babe_kv/kv_cells.hpp>

#include <algorithm>
#include <iterator>
#include <limits>
#include <string>

#include "digest.hpp"

namespace babe::kv {

namespace {

[[noreturn]] void fail_internal(const std::string& msg) {
  throw error(errc::internal, "kv_cells invariant violated: " + msg);
}

bool fits_pos(int64_t v) noexcept {
  return v >= std::numeric_limits<pos_t>::min() && v <= std::numeric_limits<pos_t>::max();
}

}  // namespace

void kv_cells::check_index(uint32_t i) const {
  if (i >= size()) {
    throw error(errc::invalid_arg, "kv_cells: cell index " + std::to_string(i) +
                                       " out of range (size " + std::to_string(size()) + ")");
  }
}

void kv_cells::check_seq(seq_id_t s) {
  if (s < 0 || s >= max_seq) {
    throw error(errc::invalid_arg, "kv_cells: sequence id " + std::to_string(s) + " outside [0, " +
                                       std::to_string(max_seq) + ")");
  }
}

void kv_cells::reserve(node_pool& pool, size_t n_cell, size_t n_seq) {
  pool.cell_nodes_.reserve(pool.cell_nodes_.size() + n_cell);
  pool.seq_nodes_.reserve(pool.seq_nodes_.size() + n_seq);
  std::set<uint32_t> cells;
  for (size_t k = 0; k < n_cell; ++k) {
    pool.cell_nodes_.push_back(cells.extract(cells.insert(cells.end(), 0)));
  }
  std::set<std::pair<pos_t, uint32_t>> seqs;
  for (size_t k = 0; k < n_seq; ++k) {
    pool.seq_nodes_.push_back(seqs.extract(seqs.insert(seqs.end(), {0, 0})));
  }
}

void kv_cells::resize(uint32_t n) {
  pos_.assign(n, -1);
  shift_.assign(n, 0);
  ext_.assign(n, cell_ext{});
  seq_.assign(n, seq_set{});
  has_shift_ = false;
  used_.clear();
  for (auto& sp : seq_pos_) {
    sp.clear();
  }
  merged_.clear();
}

void kv_cells::reset() {
  resize(size());
}

void kv_cells::reset_shift() noexcept {
  has_shift_ = false;
  std::fill(shift_.begin(), shift_.end(), 0);
}

bool kv_cells::is_empty(uint32_t i) const {
  check_index(i);
  return pos_[i] == -1;
}

pos_t kv_cells::pos_get(uint32_t i) const {
  check_index(i);
  return pos_[i];
}

void kv_cells::pos_set(uint32_t i, pos_t p) {
  pos_set_impl(i, p, nullptr);
}

void kv_cells::pos_set(uint32_t i, pos_t p, node_pool& pool) {
  pos_set_impl(i, p, &pool);
}

void kv_cells::pos_set_impl(uint32_t i, pos_t p, node_pool* pool) {
  check_index(i);
  if (pos_[i] != -1) {
    throw error(errc::invalid_arg, "kv_cells::pos_set: cell " + std::to_string(i) + " is occupied");
  }
  if (p < 0 || p > max_pos) {
    throw error(errc::invalid_arg,
                "kv_cells::pos_set: position " + std::to_string(p) + " outside [0, max_pos]");
  }
  // the only allocation comes first
  if (pool != nullptr && !pool->cell_nodes_.empty()) {
    std::set<uint32_t>::node_type node = std::move(pool->cell_nodes_.back());
    pool->cell_nodes_.pop_back();
    node.value() = i;
    used_.insert(std::move(node));
  } else {
    used_.insert(i);
  }
  pos_[i] = p;
}

bool kv_cells::pos_in(uint32_t i, pos_t p0, pos_t p1) const {
  check_index(i);
  return pos_[i] >= p0 && pos_[i] < p1;
}

bool kv_cells::pos_add(uint32_t i, pos_t d) {
  check_index(i);
  if (pos_[i] == -1) {
    throw error(errc::invalid_arg, "kv_cells::pos_add: cell " + std::to_string(i) + " is empty");
  }
  const int64_t p = static_cast<int64_t>(pos_[i]) + d;
  const int64_t sh = static_cast<int64_t>(shift_[i]) + d;
  if (!fits_pos(p) || p > max_pos || !fits_pos(sh)) {  // INT32_MAX is reserved (S-28)
    throw error(errc::invalid_arg, "kv_cells::pos_add: position or shift overflows");
  }
  has_shift_ = true;
  if (p < 0) {
    // cleared for all owners (llama-verification part 1, 2.4)
    seq_pos_rm(i);
    seq_[i].clear();
    pos_[i] = -1;
    shift_[i] = 0;
    ext_[i] = cell_ext{};
    used_.erase(i);
    return true;
  }
  const pos_t p_old = pos_[i];
  pos_[i] = static_cast<pos_t>(p);
  shift_[i] = static_cast<pos_t>(sh);
  seq_pos_rekey(i, p_old);
  return false;
}

void kv_cells::pos_div(uint32_t i, int d) {
  check_index(i);
  if (pos_[i] == -1) {
    throw error(errc::invalid_arg, "kv_cells::pos_div: cell " + std::to_string(i) + " is empty");
  }
  if (d < 1) {
    throw error(errc::invalid_arg, "kv_cells::pos_div: divisor " + std::to_string(d) + " < 1");
  }
  const pos_t p_old = pos_[i];
  const pos_t p_new = p_old / d;
  const int64_t sh = static_cast<int64_t>(shift_[i]) + (p_new - p_old);
  if (!fits_pos(sh)) {
    throw error(errc::invalid_arg, "kv_cells::pos_div: shift overflows");
  }
  pos_[i] = p_new;
  shift_[i] = static_cast<pos_t>(sh);  // new - old, like pos_add (S-08)
  has_shift_ = true;
  seq_pos_rekey(i, p_old);
}

pos_t kv_cells::get_shift(uint32_t i) const {
  check_index(i);
  return shift_[i];
}

const kv_cells::cell_ext& kv_cells::ext_get(uint32_t i) const {
  check_index(i);
  return ext_[i];
}

bool kv_cells::seq_has(uint32_t i, seq_id_t s) const {
  check_index(i);
  check_seq(s);
  return seq_[i].test(s);
}

int kv_cells::seq_count(uint32_t i) const {
  check_index(i);
  return seq_[i].count();
}

seq_id_t kv_cells::seq_get(uint32_t i) const {
  check_index(i);
  if (seq_[i].count() != 1) {
    throw error(errc::invalid_arg, "kv_cells::seq_get: cell " + std::to_string(i) + " has " +
                                       std::to_string(seq_[i].count()) + " sequences, not 1");
  }
  return seq_[i].first();
}

const seq_set& kv_cells::seq_get_all(uint32_t i) const {
  check_index(i);
  return seq_[i];
}

void kv_cells::seq_add(uint32_t i, seq_id_t s) {
  seq_add_impl(i, s, nullptr);
}

void kv_cells::seq_add(uint32_t i, seq_id_t s, node_pool& pool) {
  seq_add_impl(i, s, &pool);
}

void kv_cells::seq_add_impl(uint32_t i, seq_id_t s, node_pool* pool) {
  check_index(i);
  check_seq(s);
  if (pos_[i] == -1) {
    throw error(errc::invalid_arg, "kv_cells::seq_add: cell " + std::to_string(i) + " is empty");
  }
  if (seq_[i].test(s)) {
    throw error(errc::invalid_arg, "kv_cells::seq_add: cell " + std::to_string(i) +
                                       " already has sequence " + std::to_string(s));
  }
  // the only allocation comes first
  auto& sp = seq_pos_[static_cast<size_t>(s)];
  if (pool != nullptr && !pool->seq_nodes_.empty()) {
    std::set<std::pair<pos_t, uint32_t>>::node_type node = std::move(pool->seq_nodes_.back());
    pool->seq_nodes_.pop_back();
    node.value() = {pos_[i], i};
    sp.insert(std::move(node));
  } else {
    sp.insert({pos_[i], i});
  }
  seq_[i].set(s);
}

bool kv_cells::seq_rm(uint32_t i, seq_id_t s) {
  check_index(i);
  check_seq(s);
  if (!seq_[i].test(s)) {
    throw error(errc::invalid_arg, "kv_cells::seq_rm: cell " + std::to_string(i) +
                                       " does not have sequence " + std::to_string(s));
  }
  seq_[i].reset(s);
  seq_pos_erase(s, pos_[i], i);
  if (seq_[i].none()) {
    pos_[i] = -1;
    shift_[i] = 0;
    ext_[i] = cell_ext{};
    used_.erase(i);
    return true;
  }
  return false;
}

bool kv_cells::seq_keep(uint32_t i, seq_id_t s) {
  check_index(i);
  check_seq(s);
  if (seq_[i].test(s)) {
    seq_set other = seq_[i];
    other.reset(s);
    other.for_each([&](seq_id_t o) { seq_pos_erase(o, pos_[i], i); });
    seq_[i].clear();
    seq_[i].set(s);
    return false;
  }
  if (!seq_[i].none()) {
    rm(i);
    return true;
  }
  return false;
}

void kv_cells::rm(uint32_t i) {
  check_index(i);
  if (pos_[i] == -1) {
    throw error(errc::invalid_arg, "kv_cells::rm: cell " + std::to_string(i) + " is empty");
  }
  seq_pos_rm(i);
  seq_[i].clear();
  pos_[i] = -1;
  shift_[i] = 0;
  ext_[i] = cell_ext{};
  used_.erase(i);
}

uint32_t kv_cells::seq_rm(seq_id_t s, pos_t p0, pos_t p1) {
  check_seq(s);
  uint32_t first_freed = size();
  if (p0 >= p1) {
    return first_freed;
  }
  // erases while iterating, without a list of the cells: a removal must not
  // allocate (composite commits and seq_keep rely on it, semantics.md S-87)
  auto& sp = seq_pos_[static_cast<size_t>(s)];
  auto it = sp.lower_bound({p0, 0});
  while (it != sp.end() && it->first < p1) {
    const uint32_t i = it->second;
    it = sp.erase(it);
    seq_[i].reset(s);
    if (seq_[i].none()) {
      pos_[i] = -1;
      shift_[i] = 0;
      ext_[i] = cell_ext{};
      used_.erase(i);
      first_freed = std::min(first_freed, i);
    }
  }
  if (sp.empty()) {
    merged_.reset(s);
  }
  return first_freed;
}

std::vector<uint32_t> kv_cells::seq_cells(seq_id_t s, pos_t p0, pos_t p1) const {
  check_seq(s);
  std::vector<uint32_t> out;
  if (p0 >= p1) {
    return out;
  }
  const auto& sp = seq_pos_[static_cast<size_t>(s)];
  for (auto it = sp.lower_bound({p0, 0}); it != sp.end() && it->first < p1; ++it) {
    out.push_back(it->second);
  }
  return out;
}

pos_t kv_cells::seq_pos_min(seq_id_t s) const {
  check_seq(s);
  const auto& sp = seq_pos_[static_cast<size_t>(s)];
  return sp.empty() ? -1 : sp.begin()->first;
}

pos_t kv_cells::seq_pos_max(seq_id_t s) const {
  check_seq(s);
  const auto& sp = seq_pos_[static_cast<size_t>(s)];
  return sp.empty() ? -1 : sp.rbegin()->first;
}

uint32_t kv_cells::seq_n_cells(seq_id_t s) const {
  check_seq(s);
  return static_cast<uint32_t>(seq_pos_[static_cast<size_t>(s)].size());
}

bool kv_cells::seq_merged(seq_id_t s) const {
  check_seq(s);
  return merged_.test(s);
}

void kv_cells::seq_mark_merged(seq_id_t s) {
  check_seq(s);
  if (!seq_pos_[static_cast<size_t>(s)].empty()) {
    merged_.set(s);
  }
}

void kv_cells::seq_pos_add(uint32_t i) {
  seq_[i].for_each([&](seq_id_t s) { seq_pos_[static_cast<size_t>(s)].insert({pos_[i], i}); });
}

void kv_cells::seq_pos_rekey(uint32_t i, pos_t p_old) noexcept {
  const pos_t p_new = pos_[i];
  seq_[i].for_each([&](seq_id_t s) {
    auto& sp = seq_pos_[static_cast<size_t>(s)];
    std::set<std::pair<pos_t, uint32_t>>::node_type node = sp.extract({p_old, i});
    if (node.empty()) {
      return;  // not indexed (a broken I3, reported by check_invariants)
    }
    node.value().first = p_new;
    const auto res = sp.insert(std::move(node));
    if (!res.inserted) {
      return;
    }
    const auto it = res.position;
    const bool dup_next = std::next(it) != sp.end() && std::next(it)->first == p_new;
    const bool dup_prev = it != sp.begin() && std::prev(it)->first == p_new;
    if (dup_next || dup_prev) {
      merged_.set(s);
    }
  });
}

void kv_cells::seq_pos_rm(uint32_t i) {
  seq_[i].for_each([&](seq_id_t s) { seq_pos_erase(s, pos_[i], i); });
}

void kv_cells::seq_pos_erase(seq_id_t s, pos_t p, uint32_t i) {
  auto& sp = seq_pos_[static_cast<size_t>(s)];
  sp.erase({p, i});
  if (sp.empty()) {
    merged_.reset(s);
  }
}

kv_cells kv_cells::cp(std::span<const uint32_t> idxs) const {
  kv_cells res;
  const auto n = idxs.size();
  res.pos_.resize(n);
  res.shift_.resize(n);
  res.ext_.resize(n);
  res.seq_.resize(n);
  for (size_t k = 0; k < n; ++k) {
    const uint32_t i = idxs[k];
    check_index(i);
    res.pos_[k] = pos_[i];
    res.shift_[k] = shift_[i];
    res.ext_[k] = ext_[i];
    res.seq_[k] = seq_[i];
  }
  return res;
}

void kv_cells::set(std::span<const uint32_t> idxs, const kv_cells& other) {
  if (other.size() != idxs.size()) {
    throw error(errc::invalid_arg, "kv_cells::set: size mismatch");
  }
  for (const uint32_t i : idxs) {
    check_index(i);
  }
  for (size_t k = 0; k < idxs.size(); ++k) {
    const uint32_t i = idxs[k];
    if (pos_[i] != -1) {
      seq_pos_rm(i);
      used_.erase(i);
    }
    pos_[i] = other.pos_[k];
    shift_[i] = other.shift_[k];
    ext_[i] = other.ext_[k];
    seq_[i] = other.seq_[k];
    if (pos_[i] != -1) {
      used_.insert(i);
      seq_pos_add(i);
    }
    has_shift_ = has_shift_ || shift_[i] != 0;
  }
}

kv_cells::cell_state kv_cells::cell_get(uint32_t i) const {
  check_index(i);
  return {pos_[i], shift_[i], ext_[i], seq_[i]};
}

void kv_cells::restore_cell(uint32_t i, const cell_state& st, node_pool& pool) noexcept {
  if (pos_[i] != -1) {
    seq_pos_rm(i);  // erases only
    used_.erase(i);
  }
  pos_[i] = st.pos;
  shift_[i] = st.shift;
  ext_[i] = st.ext;
  seq_[i] = st.seq;
  if (st.pos == -1) {
    return;
  }
  // the caller reserved the nodes; inserting without one would allocate in a
  // noexcept function (std::terminate on failure)
  if (!pool.cell_nodes_.empty()) {
    std::set<uint32_t>::node_type node = std::move(pool.cell_nodes_.back());
    pool.cell_nodes_.pop_back();
    node.value() = i;
    used_.insert(std::move(node));
  } else {
    used_.insert(i);
  }
  st.seq.for_each([&](seq_id_t s) {
    auto& sp = seq_pos_[static_cast<size_t>(s)];
    if (!pool.seq_nodes_.empty()) {
      std::set<std::pair<pos_t, uint32_t>>::node_type node = std::move(pool.seq_nodes_.back());
      pool.seq_nodes_.pop_back();
      node.value() = {st.pos, i};
      sp.insert(std::move(node));
    } else {
      sp.insert({st.pos, i});
    }
  });
}

void kv_cells::check_invariants() const {
  const uint32_t n = size();
  if (shift_.size() != n || ext_.size() != n || seq_.size() != n) {
    fail_internal("field sizes differ");
  }
  uint32_t n_used = 0;
  uint32_t max_p1 = 0;
  std::array<size_t, max_seq> n_per_seq{};
  for (uint32_t i = 0; i < n; ++i) {
    const bool empty_pos = pos_[i] == -1;
    if (pos_[i] < -1) {
      fail_internal("I1: cell " + std::to_string(i) + " has position " + std::to_string(pos_[i]));
    }
    if (empty_pos != seq_[i].none()) {
      fail_internal("I1: cell " + std::to_string(i) + " has position " + std::to_string(pos_[i]) +
                    " and " + std::to_string(seq_[i].count()) + " sequences");
    }
    if (empty_pos && shift_[i] != 0) {
      fail_internal("empty cell " + std::to_string(i) + " has shift " + std::to_string(shift_[i]));
    }
    if (!has_shift_ && shift_[i] != 0) {
      fail_internal("cell " + std::to_string(i) + " has shift " + std::to_string(shift_[i]) +
                    " but has_shift is false");
    }
    if (empty_pos) {
      if (used_.count(i) != 0) {
        fail_internal("I2: empty cell " + std::to_string(i) + " is in the used set");
      }
      continue;
    }
    ++n_used;
    max_p1 = i + 1;
    if (used_.count(i) == 0) {
      fail_internal("I2: occupied cell " + std::to_string(i) + " is not in the used set");
    }
    seq_[i].for_each([&](seq_id_t s) {
      ++n_per_seq[static_cast<size_t>(s)];
      if (seq_pos_[static_cast<size_t>(s)].count({pos_[i], i}) == 0) {
        fail_internal("I3: (pos " + std::to_string(pos_[i]) + ", cell " + std::to_string(i) +
                      ") missing in the positions of sequence " + std::to_string(s));
      }
    });
  }
  if (n_used != used_.size()) {
    fail_internal("I2: used set has " + std::to_string(used_.size()) + " entries, " +
                  std::to_string(n_used) + " cells are occupied");
  }
  if (used_max_p1() != max_p1) {
    fail_internal("I4: used_max_p1 is " + std::to_string(used_max_p1()) + ", expected " +
                  std::to_string(max_p1));
  }
  for (seq_id_t s = 0; s < max_seq; ++s) {
    const auto& sp = seq_pos_[static_cast<size_t>(s)];
    if (sp.size() != n_per_seq[static_cast<size_t>(s)]) {
      fail_internal("I3: sequence " + std::to_string(s) + " lists " + std::to_string(sp.size()) +
                    " positions, " + std::to_string(n_per_seq[static_cast<size_t>(s)]) +
                    " cells have it");
    }
    if (sp.empty() && merged_.test(s)) {
      fail_internal("empty sequence " + std::to_string(s) + " is marked merged");
    }
    if (merged_.test(s)) {
      continue;
    }
    pos_t prev = -1;
    for (const auto& [p, i] : sp) {
      if (p == prev) {
        fail_internal("I6: sequence " + std::to_string(s) + " has position " + std::to_string(p) +
                      " twice (cell " + std::to_string(i) + ")");
      }
      prev = p;
    }
  }
}

uint64_t kv_cells::digest() const noexcept {
  detail::digest_hasher h;
  h.u32(size());
  h.u32(has_shift_ ? 1 : 0);
  for (const uint32_t i : used_) {
    h.u32(i);
    h.i32(pos_[i]);
    h.i32(shift_[i]);
    h.i32(ext_[i].x);
    h.i32(ext_[i].y);
    h.i32(ext_[i].tok);
    for (const uint64_t w : seq_[i].words()) {
      h.u64(w);
    }
  }
  for (const uint64_t w : merged_.words()) {
    h.u64(w);
  }
  return h.value();
}

bool operator==(const kv_cells& a, const kv_cells& b) {
  return a.pos_ == b.pos_ && a.shift_ == b.shift_ && a.ext_ == b.ext_ && a.seq_ == b.seq_ &&
         a.has_shift_ == b.has_shift_ && a.used_ == b.used_ && a.seq_pos_ == b.seq_pos_ &&
         a.merged_ == b.merged_;
}

}  // namespace babe::kv
