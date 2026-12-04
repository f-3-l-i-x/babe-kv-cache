#include <babe_kv/error.hpp>
#include <babe_kv_testkit/shadow_model.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

namespace {

constexpr pos_t pos_inf = std::numeric_limits<pos_t>::max();

std::string seqs_str(const std::vector<seq_id_t>& seqs) {
  std::string s = "{";
  for (size_t i = 0; i < seqs.size(); ++i) {
    s += (i != 0 ? "," : "") + std::to_string(seqs[i]);
  }
  return s + "}";
}

std::vector<seq_id_t> dedup_keep_order(const std::vector<seq_id_t>& in) {
  std::vector<seq_id_t> out;
  for (const seq_id_t s : in) {
    if (std::find(out.begin(), out.end(), s) == out.end()) {
      out.push_back(s);
    }
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// small types

bool shadow_cell::has(seq_id_t s) const noexcept {
  return std::find(seqs.begin(), seqs.end(), s) != seqs.end();
}

shadow_ubatch shadow_ubatch::from(const ubatch& ub) {
  shadow_ubatch r;
  r.n_seqs = ub.n_seqs;
  r.n_seqs_unq = ub.n_seqs_unq;
  r.equal_seqs = ub.equal_seqs;
  for (uint32_t i = 0; i < ub.n_tokens; ++i) {
    r.idx.push_back(i < ub.batch_idx.size() ? ub.batch_idx[i] : ~0U);
    r.output.push_back(i < ub.output.size() && ub.output[i] != 0);
    r.pos.push_back(ub.pos[i]);
    std::vector<seq_id_t> s;
    for (int32_t k = 0; k < ub.n_seq_id[i]; ++k) {
      s.push_back(ub.seq_id[i][k]);
    }
    r.seqs.push_back(std::move(s));
  }
  return r;
}

std::string shadow_ubatch::describe() const {
  std::string s = "[";
  for (size_t i = 0; i < pos.size(); ++i) {
    s += (i != 0 ? " " : "");
    if (i < idx.size()) {
      s += "t" + std::to_string(idx[i]) + ":";
    }
    s += std::to_string(pos[i]) + seqs_str(seqs[i]);
    if (i < output.size() && output[i]) {
      s += "*";
    }
  }
  return s + "] n_seqs " + std::to_string(n_seqs) + " n_seqs_unq " + std::to_string(n_seqs_unq) +
         (equal_seqs ? " equal" : "");
}

std::string shadow_slot::describe() const {
  std::string s;
  for (size_t g = 0; g < idxs.size(); ++g) {
    s += (g != 0 ? " " : "") + std::string("stream ") + std::to_string(strm[g]) + ": [";
    for (size_t k = 0; k < idxs[g].size(); ++k) {
      s += (k != 0 ? "," : "") + std::to_string(idxs[g][k]);
    }
    s += "]";
  }
  return s.empty() ? "<none>" : s;
}

// ---------------------------------------------------------------------------
// batch_storage

batch_storage::batch_storage(const op& o) : auto_pos_(o.auto_pos) {
  for (const token& t : o.tokens) {
    pos_.push_back(t.pos);
    n_seq_id_.push_back(static_cast<int32_t>(t.seqs.size()));
    seqs_.push_back(t.seqs);
    output_.push_back(t.output ? 1 : 0);
  }
  for (const auto& s : seqs_) {
    seq_ptr_.push_back(s.empty() ? nullptr : s.data());
  }
}

batch_view batch_storage::view() const {
  batch_view v;
  v.n_tokens = static_cast<uint32_t>(pos_.size());
  v.pos = auto_pos_ ? nullptr : pos_.data();
  v.n_seq_id = n_seq_id_.data();
  v.seq_id = seq_ptr_.data();
  v.output = output_.data();
  return v;
}

// ---------------------------------------------------------------------------
// shadow_kv: queries

shadow_kv::shadow_kv(const kv_case_config& cfg) : cfg_(cfg) {
  const uint32_t ns = cfg.n_stream();
  cells_.assign(ns, std::vector<shadow_cell>(cfg.kv_size));
  heads_.assign(ns, 0);
  has_shift_.assign(ns, false);
  data_.assign(ns, std::vector<uint64_t>(cfg.kv_size, 0));
}

uint64_t shadow_kv::data(uint32_t stream, uint32_t i) const {
  return data_.at(stream).at(i);
}

const shadow_cell& shadow_kv::cell(uint32_t stream, uint32_t i) const {
  return cells_.at(stream).at(i);
}

uint32_t shadow_kv::head(uint32_t stream) const {
  return heads_.at(stream);
}

uint32_t shadow_kv::used(uint32_t stream) const {
  uint32_t n = 0;
  for (const shadow_cell& c : cells_.at(stream)) {
    n += c.empty() ? 0U : 1U;
  }
  return n;
}

uint32_t shadow_kv::used_max_p1(uint32_t stream) const {
  const auto& cs = cells_.at(stream);
  for (uint32_t i = size(); i > 0; --i) {
    if (!cs[i - 1].empty()) {
      return i;
    }
  }
  return 0;
}

bool shadow_kv::has_shift(uint32_t stream) const {
  return has_shift_.at(stream);
}

bool shadow_kv::pending_shift() const {
  return std::find(has_shift_.begin(), has_shift_.end(), true) != has_shift_.end();
}

bool shadow_kv::valid_seq(seq_id_t s) const noexcept {
  return s >= 0 && static_cast<uint32_t>(s) < cfg_.n_seq_max;
}

uint32_t shadow_kv::seq_to_stream(seq_id_t s) const {
  return cfg_.unified ? 0 : static_cast<uint32_t>(s);
}

pos_t shadow_kv::seq_pos_min(seq_id_t s) const {
  if (!valid_seq(s)) {
    return -1;
  }
  pos_t r = -1;
  for (const shadow_cell& c : cells_[seq_to_stream(s)]) {
    if (!c.empty() && c.has(s) && (r < 0 || c.pos < r)) {
      r = c.pos;
    }
  }
  return r;
}

pos_t shadow_kv::seq_pos_max(seq_id_t s) const {
  if (!valid_seq(s)) {
    return -1;
  }
  pos_t r = -1;
  for (const shadow_cell& c : cells_[seq_to_stream(s)]) {
    if (!c.empty() && c.has(s) && c.pos > r) {
      r = c.pos;
    }
  }
  return r;
}

std::vector<pos_t> shadow_kv::positions(seq_id_t s) const {
  std::vector<pos_t> r;
  if (!valid_seq(s)) {
    return r;
  }
  for (const shadow_cell& c : cells_[seq_to_stream(s)]) {
    if (!c.empty() && c.has(s)) {
      r.push_back(c.pos);
    }
  }
  std::sort(r.begin(), r.end());
  return r;
}

bool shadow_kv::swa_masked(swa_type t, uint32_t n_swa, pos_t p_cell, pos_t p_tok) {
  const int64_t d = static_cast<int64_t>(p_tok) - p_cell;
  switch (t) {
    case swa_type::none:
      return false;
    case swa_type::standard:  // the window holds the last n_swa positions
      return d >= static_cast<int64_t>(n_swa);
    case swa_type::chunked: {  // only the chunk of p_tok
      if (n_swa == 0) {
        return true;
      }
      const int64_t chunk_start = (static_cast<int64_t>(p_tok) / n_swa) * n_swa;
      return p_cell < chunk_start;
    }
    case swa_type::symmetric: {  // |d| <= n_swa / 2
      const int64_t half = n_swa / 2;
      return d > half || d < -half;
    }
  }
  return false;
}

uint32_t shadow_kv::unusable(uint32_t stream) const {
  uint32_t n = 0;
  for (uint32_t i = 0; i < size(); ++i) {
    n += usable(stream, i) ? 0U : 1U;
  }
  return n;
}

bool shadow_kv::usable(uint32_t stream, uint32_t i) const {
  const shadow_cell& c = cells_[stream][i];
  if (c.empty()) {
    return true;
  }
  if (cfg_.swa == swa_type::none) {
    return false;
  }
  // SWA reuse: masked for the next token of every owner (and, with
  // keep_last_, the last position of none of them, S-82)
  return std::all_of(c.seqs.begin(), c.seqs.end(), [&](seq_id_t t) {
    const pos_t last = seq_pos_max(t);
    return swa_masked(cfg_.swa, cfg_.n_swa, c.pos, last + 1) && !(keep_last_ && c.pos == last);
  });
}

// ---------------------------------------------------------------------------
// shadow_kv: helpers

void shadow_kv::normalize(pos_t& p0, pos_t& p1) const noexcept {
  if (p0 < 0) {
    p0 = 0;
  }
  if (p1 < 0) {
    p1 = pos_inf;
  }
}

void shadow_kv::move_head_back(uint32_t stream, uint32_t freed) noexcept {
  if (fault_ == shadow_fault::no_head_jump_back) {
    return;
  }
  if (freed < size() && freed < heads_[stream]) {
    heads_[stream] = freed;
  }
}

void shadow_kv::clear_cell(shadow_cell& c) noexcept {
  c.pos = -1;
  c.seqs.clear();
  c.shift = 0;
  c.payload = 0;
}

bool shadow_kv::remove_seq(shadow_cell& c, seq_id_t s) {
  c.seqs.erase(std::remove(c.seqs.begin(), c.seqs.end(), s), c.seqs.end());
  if (c.seqs.empty()) {
    clear_cell(c);
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// shadow_kv: sequence operations

errc shadow_kv::seq_rm(seq_id_t s, pos_t p0, pos_t p1) {
  if (s != -1 && !valid_seq(s)) {
    return errc::invalid_arg;
  }
  normalize(p0, p1);
  for (uint32_t st = 0; st < n_stream(); ++st) {
    if (s >= 0 && st != seq_to_stream(s)) {
      continue;
    }
    uint32_t freed = size();
    for (uint32_t i = 0; i < size(); ++i) {
      shadow_cell& c = cells_[st][i];
      if (c.empty() || c.pos < p0 || c.pos >= p1) {
        continue;
      }
      bool emptied = false;
      if (s < 0) {
        clear_cell(c);
        emptied = true;
      } else if (c.has(s)) {
        emptied = remove_seq(c, s);
      }
      if (emptied) {
        freed = std::min(freed, i);
        if (fault_ == shadow_fault::rm_zeroes_data) {
          data_[st][i] = 0;
        }
      }
    }
    move_head_back(st, freed);
  }
  return errc::ok;
}

errc shadow_kv::check_seq_op(const op& o) const {
  pos_t p0 = o.p0;
  pos_t p1 = o.p1;
  switch (o.k) {
    case op::kind::seq_cp: {
      if (!valid_seq(o.seq) || !valid_seq(o.dst)) {
        return errc::invalid_arg;
      }
      if (o.seq == o.dst) {
        return errc::ok;
      }
      normalize(p0, p1);
      if (seq_to_stream(o.seq) != seq_to_stream(o.dst)) {
        // across streams: the range must cover the whole source (S-20)
        const pos_t lo = seq_pos_min(o.seq);
        const pos_t hi = seq_pos_max(o.seq);
        if (lo >= 0 && (p0 > lo || p1 <= hi)) {
          return errc::unsupported;
        }
      }
      return errc::ok;
    }
    case op::kind::seq_keep:
      return valid_seq(o.seq) ? errc::ok : errc::invalid_arg;
    case op::kind::seq_add:
    case op::kind::seq_div: {
      const bool is_add = o.k == op::kind::seq_add;
      if (!valid_seq(o.seq)) {
        return errc::invalid_arg;
      }
      if (!is_add && o.arg < 1) {
        return errc::invalid_arg;
      }
      if ((is_add && o.arg == 0) || (!is_add && o.arg == 1)) {
        return errc::ok;
      }
      normalize(p0, p1);
      if (p0 == p1) {
        return errc::ok;
      }
      // cells of the sequence in the range, ordered by (pos, cell); the first
      // violation decides the code
      std::vector<std::pair<pos_t, uint32_t>> hits;
      const auto& cs = cells_[seq_to_stream(o.seq)];
      for (uint32_t i = 0; i < size(); ++i) {
        if (!cs[i].empty() && cs[i].has(o.seq) && cs[i].pos >= p0 && cs[i].pos < p1) {
          hits.emplace_back(cs[i].pos, i);
        }
      }
      std::sort(hits.begin(), hits.end());
      for (const auto& [p, i] : hits) {
        if (cs[i].seqs.size() > 1) {
          return errc::unsupported;  // S-21
        }
        const int64_t np = is_add ? static_cast<int64_t>(p) + o.arg : p / o.arg;
        const int64_t sh = static_cast<int64_t>(cs[i].shift) + (np - p);
        if (np > max_pos || sh > pos_inf || sh < std::numeric_limits<pos_t>::min()) {
          return errc::invalid_arg;  // S-28
        }
      }
      return errc::ok;
    }
    default:
      return errc::invalid_arg;
  }
}

errc shadow_kv::seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
  const errc e = check_seq_op(op::cp(src, dst, p0, p1));
  if (e != errc::ok || src == dst) {
    return e;
  }
  normalize(p0, p1);
  const uint32_t ss = seq_to_stream(src);
  const uint32_t sd = seq_to_stream(dst);
  if (ss == sd) {
    if (fault_ != shadow_fault::seq_cp_no_rm) {
      seq_rm(dst, p0, p1);  // S-19: overwrite semantics
    }
    for (shadow_cell& c : cells_[ss]) {
      if (!c.empty() && c.has(src) && !c.has(dst) && c.pos >= p0 && c.pos < p1) {
        c.seqs.push_back(dst);
        std::sort(c.seqs.begin(), c.seqs.end());
      }
    }
    return errc::ok;
  }
  // across streams (S-20): dst stream := the cells of src, shifts kept
  std::vector<shadow_cell>& to = cells_[sd];
  for (shadow_cell& c : to) {
    clear_cell(c);
  }
  has_shift_[sd] = false;
  for (uint32_t i = 0; i < size(); ++i) {
    const shadow_cell& from = cells_[ss][i];
    if (from.empty() || !from.has(src)) {
      continue;
    }
    to[i].pos = from.pos;
    to[i].seqs = {dst};
    to[i].shift = from.shift;
    to[i].payload = from.payload;
    if (from.shift != 0) {
      has_shift_[sd] = true;
    }
  }
  heads_[sd] = heads_[ss];
  if (fault_ != shadow_fault::no_stream_data_copy) {
    data_[sd] = data_[ss];  // every layer, the whole stream (ops::copy_stream)
  }
  return errc::ok;
}

errc shadow_kv::seq_keep(seq_id_t s) {
  if (!valid_seq(s)) {
    return errc::invalid_arg;
  }
  for (uint32_t st = 0; st < n_stream(); ++st) {
    if (st != seq_to_stream(s) && fault_ != shadow_fault::keep_all_streams) {
      continue;  // stream scope (plan 6.2)
    }
    uint32_t freed = size();
    for (uint32_t i = 0; i < size(); ++i) {
      shadow_cell& c = cells_[st][i];
      if (c.empty()) {
        continue;
      }
      if (c.has(s)) {
        c.seqs = {s};
      } else {
        clear_cell(c);
        freed = std::min(freed, i);
      }
    }
    move_head_back(st, freed);
  }
  return errc::ok;
}

errc shadow_kv::seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift) {
  const errc e = check_seq_op(op::add(s, p0, p1, shift));
  if (e != errc::ok || shift == 0) {
    return e;
  }
  normalize(p0, p1);
  if (p0 == p1) {
    return errc::ok;
  }
  const uint32_t st = seq_to_stream(s);
  uint32_t freed = size();
  for (uint32_t i = 0; i < size(); ++i) {
    shadow_cell& c = cells_[st][i];
    if (c.empty() || !c.has(s) || c.pos < p0 || c.pos >= p1) {
      continue;
    }
    has_shift_[st] = true;
    c.pos += shift;
    c.shift += shift;
    if (c.pos < 0) {
      clear_cell(c);
      freed = std::min(freed, i);
    }
  }
  heads_[st] = freed < size() ? freed : 0;  // always reset (verified part 1, 3.12)
  return errc::ok;
}

errc shadow_kv::seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d) {
  const errc e = check_seq_op(op::div(s, p0, p1, d));
  if (e != errc::ok || d == 1) {
    return e;
  }
  normalize(p0, p1);
  if (p0 == p1) {
    return errc::ok;
  }
  const uint32_t st = seq_to_stream(s);
  for (shadow_cell& c : cells_[st]) {
    if (c.empty() || !c.has(s) || c.pos < p0 || c.pos >= p1) {
      continue;
    }
    has_shift_[st] = true;
    const pos_t np = c.pos / d;
    c.shift += np - c.pos;  // new - old (S-08)
    c.pos = np;
  }
  return errc::ok;  // the head stays (S-27)
}

void shadow_kv::clear(bool data) {
  for (auto& cs : cells_) {
    for (shadow_cell& c : cs) {
      clear_cell(c);
    }
  }
  if (data) {
    for (auto& d : data_) {
      std::fill(d.begin(), d.end(), 0);
    }
  }
  std::fill(heads_.begin(), heads_.end(), 0);
  std::fill(has_shift_.begin(), has_shift_.end(), false);
}

// ---------------------------------------------------------------------------
// shadow_kv: state I/O

errc shadow_kv::save_state(seq_id_t seq, bool partial, shadow_state& out) const {
  if (seq != -1 && !valid_seq(seq)) {
    return errc::invalid_arg;
  }
  if (pending_shift()) {
    return errc::pending_update;  // V5
  }
  out = shadow_state{};
  out.seq = seq;
  out.partial = partial;
  if (partial && cfg_.swa == swa_type::none) {
    out.empty = true;  // partial_only names the SWA part; a cache without one has none
    return errc::ok;
  }
  if (seq == -1) {
    for (uint32_t st = 0; st < n_stream(); ++st) {
      std::vector<shadow_state::cell> cells;
      for (uint32_t i = 0; i < size(); ++i) {
        const shadow_cell& c = cells_[st][i];
        if (!c.empty()) {
          cells.push_back({c.pos, c.seqs, data_[st][i]});
        }
      }
      out.streams.push_back(std::move(cells));
    }
    return errc::ok;
  }
  const uint32_t st = seq_to_stream(seq);
  const pos_t last = seq_pos_max(seq);
  std::vector<shadow_state::cell> cells;
  for (uint32_t i = 0; i < size(); ++i) {
    const shadow_cell& c = cells_[st][i];
    // the window of the last position (no +1, unlike the reuse rule)
    const bool masked =
        fault_ != shadow_fault::state_no_window && swa_masked(cfg_.swa, cfg_.n_swa, c.pos, last);
    if (!c.empty() && c.has(seq) && !masked) {
      cells.push_back({c.pos, {seq}, data_[st][i]});
    }
  }
  out.streams.push_back(std::move(cells));
  return errc::ok;
}

errc shadow_kv::load_state(const shadow_state& st, seq_id_t dst) {
  if ((st.seq == -1) != (dst == -1)) {
    return errc::state_mismatch;  // checked on the envelope header
  }
  if (dst != -1 && !valid_seq(dst)) {
    return errc::invalid_arg;
  }
  if (st.empty) {
    return errc::ok;
  }
  if (dst == -1) {
    // clear(true), then every stream's cells from index 0
    clear(true);
    for (uint32_t s = 0; s < n_stream() && s < st.streams.size(); ++s) {
      for (size_t k = 0; k < st.streams[s].size(); ++k) {
        const shadow_state::cell& sc = st.streams[s][k];
        shadow_cell& c = cells_[s][k];
        c.pos = sc.pos;
        c.seqs = sc.seqs;
        c.shift = 0;
        c.payload = sc.data;
        data_[s][k] = sc.data;
      }
    }
    return errc::ok;
  }
  shadow_kv trial = *this;
  if (fault_ != shadow_fault::load_keeps_target) {
    trial.seq_rm(dst, -1, -1);
  }
  const std::vector<shadow_state::cell> cells =
      st.streams.empty() ? std::vector<shadow_state::cell>{} : st.streams.front();
  if (!cells.empty()) {
    shadow_ubatch ub;
    for (size_t k = 0; k < cells.size(); ++k) {
      ub.idx.push_back(static_cast<uint32_t>(k));
      ub.output.push_back(false);
      ub.pos.push_back(cells[k].pos);
      ub.seqs.push_back({dst});
    }
    ub.n_seqs = 1;
    ub.n_seqs_unq = 1;
    ub.equal_seqs = true;
    const shadow_slot slot = trial.find_slot(ub);
    if (slot.empty()) {
      return errc::no_slot;  // the model stays unchanged
    }
    trial.apply_ubatch(slot, ub);
    for (size_t k = 0; k < cells.size(); ++k) {
      const uint32_t i = slot.idxs[0][k];
      trial.cells_[slot.strm[0]][i].payload = cells[k].data;
      trial.data_[slot.strm[0]][i] = cells[k].data;
    }
  }
  *this = std::move(trial);
  return errc::ok;
}

errc shadow_kv::checkpoint_save(int32_t slot, seq_id_t seq, bool partial) {
  shadow_state st;
  const errc e = save_state(seq, partial, st);
  if (e == errc::ok) {
    slots_[slot] = std::move(st);
  }
  return e;
}

errc shadow_kv::checkpoint_load(int32_t slot, seq_id_t dst) {
  const auto it = slots_.find(slot);
  if (it == slots_.end()) {
    return errc::ok;
  }
  const shadow_state st = it->second;  // load_state may replace *this
  return load_state(st, dst);
}

const shadow_state* shadow_kv::checkpoint(int32_t slot) const {
  const auto it = slots_.find(slot);
  return it == slots_.end() ? nullptr : &it->second;
}

errc shadow_kv::state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt) {
  shadow_state st;
  const errc e = save_state(seq, partial, st);
  if (e != errc::ok) {
    return e;
  }
  if (corrupt == 0) {
    return load_state(st, dst);
  }
  shadow_kv trial = *this;
  const errc l = trial.load_state(st, dst);
  return l != errc::ok ? l : errc::state_format;  // refused at the commit point
}

memory_status shadow_kv::init_update_status(bool with_fn) const {
  if (!pending_shift()) {
    return memory_status::no_update;
  }
  if (cfg_.rope && !with_fn) {
    return memory_status::failed_compute;
  }
  return memory_status::success;
}

pos_t shadow_kv::update_delta(uint32_t stream, uint32_t i) const {
  const shadow_cell& c = cell(stream, i);
  return c.empty() ? 0 : c.shift;
}

void shadow_kv::apply_update() {
  for (auto& cs : cells_) {
    for (shadow_cell& c : cs) {
      c.shift = 0;
    }
  }
  std::fill(has_shift_.begin(), has_shift_.end(), false);
}

// ---------------------------------------------------------------------------
// shadow_kv: decode

bool check_batch(const op& o, uint32_t n_seq_max, bool multi_stream,
                 const std::function<pos_t(seq_id_t)>& pos_min,
                 const std::function<pos_t(seq_id_t)>& pos_max, std::vector<pos_t>& positions,
                 std::string& why) {
  const auto valid_seq = [&](seq_id_t s) { return s >= 0 && static_cast<uint32_t>(s) < n_seq_max; };
  const size_t n = o.tokens.size();
  if (n == 0) {
    why = "empty batch";
    return false;
  }
  std::vector<std::vector<seq_id_t>> seqs(n);
  for (size_t i = 0; i < n; ++i) {
    if (o.tokens[i].seqs.empty()) {
      why = "token without sequence";
      return false;
    }
    for (const seq_id_t s : o.tokens[i].seqs) {
      if (!valid_seq(s)) {
        why = "sequence id " + std::to_string(s) + " out of range";
        return false;
      }
    }
    seqs[i] = dedup_keep_order(o.tokens[i].seqs);
    if (multi_stream && seqs[i].size() > 1) {
      why = "shared token in a multi-stream cache";
      return false;
    }
  }
  positions.assign(n, 0);
  if (o.auto_pos) {
    std::vector<int64_t> next(n_seq_max, -1);
    for (size_t i = 0; i < n; ++i) {
      int64_t& nx = next[static_cast<size_t>(seqs[i][0])];
      if (nx < 0) {
        nx = static_cast<int64_t>(std::max<pos_t>(pos_max(seqs[i][0]), -1)) + 1;
      }
      if (nx > max_pos) {
        why = "automatic position overflows";
        return false;
      }
      positions[i] = static_cast<pos_t>(nx++);
    }
  } else {
    for (size_t i = 0; i < n; ++i) {
      if (o.tokens[i].pos < 0 || o.tokens[i].pos > max_pos) {
        why = "position out of range";
        return false;
      }
      positions[i] = o.tokens[i].pos;
    }
  }
  // per sequence: start behind the memory, gap-free, strictly increasing
  for (seq_id_t s = 0; s < static_cast<seq_id_t>(n_seq_max); ++s) {
    std::vector<pos_t> ps;
    for (size_t i = 0; i < n; ++i) {
      if (std::find(seqs[i].begin(), seqs[i].end(), s) != seqs[i].end()) {
        ps.push_back(positions[i]);
      }
    }
    if (ps.empty()) {
      continue;
    }
    for (size_t k = 1; k < ps.size(); ++k) {
      if (ps[k] <= ps[k - 1]) {
        why = "positions of sequence " + std::to_string(s) + " do not increase";
        return false;
      }
      if (ps[k] != ps[k - 1] + 1) {
        why = "positions of sequence " + std::to_string(s) + " have a gap";
        return false;
      }
    }
    const pos_t x = pos_max(s);
    if (x >= 0 && ps.front() != x + 1) {
      why = "sequence " + std::to_string(s) + " does not continue at " + std::to_string(x + 1);
      return false;
    }
  }
  // coupled sequences must not have diverged in the memory
  for (size_t i = 0; i < n; ++i) {
    for (size_t k = 1; k < seqs[i].size(); ++k) {
      const seq_id_t a = seqs[i][0];
      const seq_id_t c = seqs[i][k];
      if (pos_min(a) != pos_min(c) || pos_max(a) != pos_max(c)) {
        why = "coupled sequences " + std::to_string(a) + " and " + std::to_string(c) +
              " have diverged";
        return false;
      }
    }
  }
  return true;
}

bool shadow_kv::batch_valid(const op& o, std::vector<pos_t>& positions, std::string& why) const {
  return check_batch(
      o, cfg_.n_seq_max, n_stream() > 1, [this](seq_id_t s) { return seq_pos_min(s); },
      [this](seq_id_t s) { return seq_pos_max(s); }, positions, why);
}

std::vector<std::vector<uint32_t>> split_by_sequence(const std::vector<std::vector<seq_id_t>>& seqs,
                                                     uint32_t n_seq_max, uint32_t n_ubatch,
                                                     bool embd_all) {
  // every token has exactly one sequence, so a "sequence set" is a single
  // sequence; per sequence its unused tokens in input order
  const auto n = static_cast<uint32_t>(seqs.size());
  const uint32_t n_ub = n_ubatch;
  std::vector<std::vector<uint32_t>> parts;
  std::vector<std::vector<uint32_t>> queue(n_seq_max);
  for (uint32_t i = 0; i < n; ++i) {
    queue[static_cast<size_t>(seqs[i][0])].push_back(i);
  }
  std::vector<size_t> taken(n_seq_max, 0);
  auto first_unused_seq = [&]() -> seq_id_t {
    // the sequence of the first unused token in input order (-1 if none)
    uint32_t best = n;
    seq_id_t res = -1;
    for (seq_id_t s = 0; s < static_cast<seq_id_t>(n_seq_max); ++s) {
      const auto& q = queue[static_cast<size_t>(s)];
      if (taken[static_cast<size_t>(s)] < q.size() && q[taken[static_cast<size_t>(s)]] < best) {
        best = q[taken[static_cast<size_t>(s)]];
        res = s;
      }
    }
    return res;
  };
  auto remaining = [&](seq_id_t s) {
    return queue[static_cast<size_t>(s)].size() - taken[static_cast<size_t>(s)];
  };
  while (true) {
    const seq_id_t s0 = first_unused_seq();
    if (s0 < 0) {
      break;
    }
    std::vector<seq_id_t> chosen{s0};
    if (!embd_all) {
      // split_equal(n_ub, sequential = true): scanning the unused tokens in
      // input order, a sequence joins when it is the successor of the last
      // one that joined (llama.cpp's "seq_id == last_seq_id + 1" at the
      // token where it is met), so s+1 joins only with an unused token
      // behind the token at which s joined; at most n_ub sequences (S-11).
      uint32_t at = queue[static_cast<size_t>(s0)][taken[static_cast<size_t>(s0)]];
      for (seq_id_t s = s0 + 1; s < static_cast<seq_id_t>(n_seq_max) && chosen.size() < n_ub; ++s) {
        const auto& q = queue[static_cast<size_t>(s)];
        const auto it = std::upper_bound(
            q.begin() + static_cast<std::ptrdiff_t>(taken[static_cast<size_t>(s)]), q.end(), at);
        if (it == q.end()) {
          break;
        }
        at = *it;
        chosen.push_back(s);
      }
    }
    // the same number of tokens from every chosen sequence, as many as fit
    // (split_seq: the one sequence, up to n_ub of its tokens)
    size_t per = n_ub / chosen.size();
    for (const seq_id_t s : chosen) {
      per = std::min(per, remaining(s));
    }
    std::vector<uint32_t> part;
    for (const seq_id_t s : chosen) {
      const auto& q = queue[static_cast<size_t>(s)];
      size_t& t = taken[static_cast<size_t>(s)];
      for (size_t k = 0; k < per; ++k) {
        part.push_back(q[t++]);
      }
    }
    parts.push_back(std::move(part));
  }
  return parts;
}

std::vector<std::vector<uint32_t>> shadow_kv::reference_split(
    const std::vector<std::vector<seq_id_t>>& seqs, uint32_t n_ubatch, bool embd_all) const {
  uint32_t n_ub = n_ubatch;
  if (fault_ == shadow_fault::split_short && n_ub > 1) {
    --n_ub;
  }
  const auto n = static_cast<uint32_t>(seqs.size());
  std::vector<std::vector<uint32_t>> parts;
  if (n_stream() == 1) {
    // split_simple: the tokens in input order, n_ub at a time
    for (uint32_t i = 0; i < n; i += n_ub) {
      std::vector<uint32_t> part;
      for (uint32_t k = i; k < n && k < i + n_ub; ++k) {
        part.push_back(k);
      }
      parts.push_back(std::move(part));
    }
    return parts;
  }
  // several streams: every token has exactly one sequence (batch_valid)
  return split_by_sequence(seqs, cfg_.n_seq_max, n_ub, embd_all);
}

shadow_decode_plan shadow_kv::plan_decode(const op& o) const {
  shadow_decode_plan plan;
  if (!batch_valid(o, plan.positions, plan.note)) {
    plan.error = errc::invalid_batch;
    return plan;
  }
  const uint32_t n_ub = o.n_ubatch != 0 ? o.n_ubatch : cfg_.n_ubatch;
  if (n_ub == 0 || n_ub > cfg_.n_ubatch) {
    plan.error = errc::invalid_arg;
    plan.note = "n_ubatch outside [1, params.n_ubatch]";
    return plan;
  }
  if (pending_shift()) {
    plan.note = "pending K-shift (V5)";
    return plan;  // failed_prepare
  }

  // the split: an independent reference written from plan 4.4 / S-27 (the
  // implementation side uses batch_allocr), on the positions resolved above
  std::vector<std::vector<seq_id_t>> seqs(o.tokens.size());
  for (size_t i = 0; i < o.tokens.size(); ++i) {
    seqs[i] = dedup_keep_order(o.tokens[i].seqs);
  }
  for (const std::vector<uint32_t>& part : reference_split(seqs, n_ub, o.embd_all)) {
    shadow_ubatch ub;
    std::vector<seq_id_t> unq;
    for (const uint32_t i : part) {
      ub.idx.push_back(i);
      ub.pos.push_back(plan.positions[i]);
      ub.seqs.push_back(seqs[i]);
      ub.output.push_back(o.tokens[i].output);
      unq.insert(unq.end(), seqs[i].begin(), seqs[i].end());
    }
    std::sort(unq.begin(), unq.end());
    ub.n_seqs_unq = static_cast<uint32_t>(std::unique(unq.begin(), unq.end()) - unq.begin());
    if (n_stream() == 1) {  // split_simple: one token per "sequence"
      ub.n_seqs = ub.n_tokens();
      ub.equal_seqs = false;
    } else {  // split_equal / split_seq: rectangular, one sequence per row
      ub.n_seqs = ub.n_seqs_unq;
      ub.equal_seqs = true;
    }
    plan.ubatches.push_back(std::move(ub));
  }

  if (plan.ubatches.size() == 1) {  // common case: no simulation copy needed
    shadow_slot slot = find_slot(plan.ubatches[0]);
    if (slot.empty()) {
      plan.note = "no room for ubatch 0";
      return plan;
    }
    plan.slots.push_back(std::move(slot));
    plan.status = memory_status::success;
    return plan;
  }
  shadow_kv sim = *this;
  for (size_t k = 0; k < plan.ubatches.size(); ++k) {
    shadow_slot slot = sim.find_slot(plan.ubatches[k]);
    if (slot.empty()) {
      plan.note = "no room for ubatch " + std::to_string(k);
      plan.slots.clear();
      return plan;
    }
    sim.apply_ubatch(slot, plan.ubatches[k]);
    plan.slots.push_back(std::move(slot));
  }
  plan.status = memory_status::success;
  return plan;
}

shadow_slot shadow_kv::find_slot(const shadow_ubatch& ub) const {
  const uint32_t n_groups = n_stream() > 1 ? ub.n_seqs_unq : 1;
  if (n_groups == 0 || ub.n_tokens() % n_groups != 0) {
    return {};
  }
  const uint32_t n = ub.n_tokens() / n_groups;
  if (n == 0 || n > size()) {
    return {};
  }
  shadow_slot res;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint32_t strm = seq_to_stream(ub.seqs[static_cast<size_t>(g) * n][0]);
    std::vector<bool> ok(size());
    for (uint32_t i = 0; i < size(); ++i) {
      ok[i] = cells_[strm][i].empty() || (cfg_.swa != swa_type::none && usable(strm, i));
    }
    uint32_t start = heads_[strm];
    if (static_cast<uint64_t>(start) > used(strm) + 2ULL * n) {
      start = 0;  // plenty of room before the head: search from the start
    }
    std::vector<uint32_t> idxs;
    if (!cfg_.require_contiguous) {
      // the first n usable cells in ring order from start
      for (uint32_t k = 0; k < size() && idxs.size() < n; ++k) {
        const uint32_t i = (start + k) % size();
        if (ok[i]) {
          idxs.push_back(i);
        }
      }
    } else {
      // the first block of n usable cells that does not wrap, in ring order
      for (uint32_t k = 0; k < size() && idxs.empty(); ++k) {
        const uint32_t j = (start + k) % size();
        if (j + n > size()) {
          continue;
        }
        bool all = true;
        for (uint32_t i = j; i < j + n; ++i) {
          all = all && ok[i];
        }
        if (all) {
          for (uint32_t i = j; i < j + n; ++i) {
            idxs.push_back(i);
          }
        }
      }
    }
    if (idxs.size() < n) {
      return {};
    }
    res.strm.push_back(strm);
    res.idxs.push_back(std::move(idxs));
  }
  return res;
}

void shadow_kv::apply_ubatch(const shadow_slot& slot, const shadow_ubatch& ub) {
  const size_t n_groups = slot.idxs.size();
  const size_t per = n_groups == 0 ? 0 : ub.n_tokens() / n_groups;
  std::vector<pos_t> evicted(cfg_.n_seq_max, -1);
  bool any = false;
  for (size_t g = 0; g < n_groups; ++g) {
    for (size_t k = 0; k < per; ++k) {
      const size_t t = g * per + k;
      shadow_cell& c = cells_[slot.strm[g]][slot.idxs[g][k]];
      if (!c.empty()) {  // SWA reuse
        for (const seq_id_t s : c.seqs) {
          evicted[static_cast<size_t>(s)] = std::max(evicted[static_cast<size_t>(s)], c.pos);
        }
        any = true;
        clear_cell(c);
      }
      c.pos = ub.pos[t];
      c.seqs = dedup_keep_order(ub.seqs[t]);
      std::sort(c.seqs.begin(), c.seqs.end());
      c.shift = 0;
      c.payload = next_payload_++;
      data_[slot.strm[g]][slot.idxs[g][k]] = c.payload;
    }
  }
  // I7: an evicted sequence keeps no position up to the evicted one
  if (any && fault_ != shadow_fault::no_swa_purge) {
    for (seq_id_t s = 0; s < static_cast<seq_id_t>(cfg_.n_seq_max); ++s) {
      const pos_t hi = evicted[static_cast<size_t>(s)];
      if (hi < 0) {
        continue;
      }
      for (shadow_cell& c : cells_[seq_to_stream(s)]) {
        if (!c.empty() && c.has(s) && c.pos <= hi) {
          remove_seq(c, s);
        }
      }
    }
  }
  for (size_t g = 0; g < n_groups; ++g) {
    heads_[slot.strm[g]] = slot.idxs[g].back() + 1;
  }
}

uint32_t shadow_kv::n_kv(const shadow_slot& slot) const {
  const uint32_t pad = std::max<uint32_t>(cfg_.n_kv_pad, 1);
  uint32_t r = 0;
  for (const uint32_t s : slot.strm) {
    const uint64_t u = used_max_p1(s);
    const uint64_t padded = (u + pad - 1) / pad * pad;
    r = std::max(
        r, static_cast<uint32_t>(std::min<uint64_t>(size(), std::max<uint64_t>(pad, padded))));
  }
  return r;
}

bool shadow_kv::visible(uint32_t stream, uint32_t i, seq_id_t seq, pos_t p_tok, bool causal) const {
  if (i >= size()) {
    return false;
  }
  const shadow_cell& c = cells_.at(stream)[i];
  if (c.empty() || !c.has(seq)) {
    return false;
  }
  if (causal && c.pos > p_tok) {
    return false;
  }
  return !swa_masked(cfg_.swa, cfg_.n_swa, c.pos, p_tok);
}

std::string shadow_kv::dump() const {
  std::ostringstream os;
  for (uint32_t s = 0; s < n_stream(); ++s) {
    os << "stream " << s << ": head " << heads_[s] << ", used " << used(s)
       << (has_shift_[s] ? ", shift pending" : "") << "\n  ";
    for (uint32_t i = 0; i < size(); ++i) {
      const shadow_cell& c = cells_[s][i];
      if (c.empty()) {
        os << i << ":. ";
      } else {
        os << i << ':' << c.pos << seqs_str(c.seqs);
        if (c.shift != 0) {
          os << "(" << (c.shift > 0 ? "+" : "") << c.shift << ")";
        }
        os << ' ';
      }
    }
    os << '\n';
  }
  return os.str();
}

float payload_value(uint64_t payload, int32_t il, bool is_v, uint32_t d) noexcept {
  // splitmix64 finaliser over the coordinates; 24 random bits -> [-2, 2)
  uint64_t z = (payload * 0x9E3779B97F4A7C15ULL) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(il)) << 32U) ^
               (static_cast<uint64_t>(d) << 1U) ^ (is_v ? 1U : 0U);
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  z ^= z >> 31U;
  return static_cast<float>(z >> 40U) * 0x1p-22F - 2.0F;
}

}  // namespace babe::kv::testkit
