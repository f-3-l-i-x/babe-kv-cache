#include <babe_kv/batch_allocr.hpp>
#include <babe_kv_testkit/shadow_recurrent.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

namespace {

constexpr pos_t pos_inf = std::numeric_limits<pos_t>::max();

std::vector<seq_id_t> unique_keep_order(const std::vector<seq_id_t>& in) {
  std::vector<seq_id_t> out;
  for (const seq_id_t s : in) {
    if (std::find(out.begin(), out.end(), s) == out.end()) {
      out.push_back(s);
    }
  }
  return out;
}

std::vector<seq_id_t> sorted(std::vector<seq_id_t> v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

void normalize(pos_t& p0, pos_t& p1) noexcept {
  if (p0 < 0) {
    p0 = 0;
  }
  if (p1 < 0) {
    p1 = pos_inf;
  }
}

}  // namespace

float rec_fold(float x, uint64_t payload, int32_t il, bool is_s, uint32_t d) noexcept {
  return x * 0.5F + payload_value(payload, il, is_s, d);
}

shadow_recurrent::shadow_recurrent(const kv_case_config& cfg)
    : cfg_(cfg), size_(cfg.rs_size != 0 ? cfg.rs_size : std::max<uint32_t>(1, cfg.n_seq_max)) {
  const model_memory_spec spec = cfg.spec();
  for (const layer_spec& l : spec.layers) {
    r_width_.push_back(l.n_embd_r);
    s_width_.push_back(l.n_embd_s);
    width_ += l.n_embd_r + l.n_embd_s;
  }
}

uint32_t shadow_recurrent::n_embd_r(int32_t il) const {
  return r_width_.at(static_cast<size_t>(il));
}

uint32_t shadow_recurrent::n_embd_s(int32_t il) const {
  return s_width_.at(static_cast<size_t>(il));
}

bool shadow_recurrent::valid_seq(seq_id_t s) const noexcept {
  return s >= 0 && static_cast<uint32_t>(s) < cfg_.n_seq_max;
}

int shadow_recurrent::find(seq_id_t s) const {
  for (size_t g = 0; g < groups_.size(); ++g) {
    const auto& q = groups_[g].seqs;
    if (std::find(q.begin(), q.end(), s) != q.end()) {
      return static_cast<int>(g);
    }
  }
  return -1;
}

const shadow_rec_group* shadow_recurrent::group_of(seq_id_t s) const {
  const int g = find(s);
  return g < 0 ? nullptr : &groups_[static_cast<size_t>(g)];
}

pos_t shadow_recurrent::seq_pos_min(seq_id_t s) const {
  const shadow_rec_group* g = group_of(s);
  return g == nullptr ? -1 : g->pos;
}

pos_t shadow_recurrent::seq_pos_max(seq_id_t s) const {
  return seq_pos_min(s);
}

void shadow_recurrent::drop(seq_id_t s) {
  const int g = find(s);
  if (g < 0) {
    return;
  }
  auto& q = groups_[static_cast<size_t>(g)].seqs;
  q.erase(std::find(q.begin(), q.end(), s));
  if (q.empty()) {
    groups_.erase(groups_.begin() + g);
  }
}

void shadow_recurrent::fold(std::vector<float>& st, uint64_t payload) const {
  size_t off = 0;
  for (size_t il = 0; il < r_width_.size(); ++il) {
    for (const bool is_s : {false, true}) {
      const uint32_t w = is_s ? s_width_[il] : r_width_[il];
      for (uint32_t d = 0; d < w; ++d) {
        st[off + d] = rec_fold(st[off + d], payload, static_cast<int32_t>(il), is_s, d);
      }
      off += w;
    }
  }
}

// ---------------------------------------------------------------------------
// sequence operations

shadow_recurrent::rm_kind shadow_recurrent::rm_decision(seq_id_t s, pos_t p0, pos_t p1) const {
  normalize(p0, p1);
  if (s < 0) {
    if (fault_ == shadow_fault::rec_neg_id_refused) {
      return rm_kind::refuse;  // llama.cpp's (uint32_t) cast
    }
    if (p0 == p1) {
      return rm_kind::noop;
    }
    return p0 == 0 && p1 == pos_inf ? rm_kind::drop_all : rm_kind::refuse;
  }
  if (!valid_seq(s)) {
    return rm_kind::refuse;
  }
  const shadow_rec_group* g = group_of(s);
  if (g == nullptr) {
    return rm_kind::noop;
  }
  const pos_t p = g->pos;
  if (fault_ == shadow_fault::rec_old_rm_rule) {
    if ((0 < p0 && p0 < p) || (0 < p1 && p1 <= p)) {
      return rm_kind::refuse;
    }
  } else if (0 < p0 && p0 <= p && p < p1) {
    return rm_kind::refuse;  // a suffix cut through the state
  }
  return p0 <= p && p < p1 ? rm_kind::drop : rm_kind::noop;
}

bool shadow_recurrent::can_seq_rm(seq_id_t s, pos_t p0, pos_t p1) const {
  return rm_decision(s, p0, p1) != rm_kind::refuse;
}

bool shadow_recurrent::seq_rm(seq_id_t s, pos_t p0, pos_t p1) {
  switch (rm_decision(s, p0, p1)) {
    case rm_kind::refuse:
      return false;
    case rm_kind::noop:
      return true;
    case rm_kind::drop:
      drop(s);
      return true;
    case rm_kind::drop_all:
      groups_.clear();
      return true;
  }
  return false;
}

errc shadow_recurrent::check_seq_op(const op& o) const {
  switch (o.k) {
    case op::kind::seq_cp:
      return valid_seq(o.seq) && valid_seq(o.dst) ? errc::ok : errc::invalid_arg;
    case op::kind::seq_keep:
      return valid_seq(o.seq) ? errc::ok : errc::invalid_arg;
    case op::kind::seq_add:
    case op::kind::seq_div: {
      const bool is_add = o.k == op::kind::seq_add;
      if (!valid_seq(o.seq) || (!is_add && o.arg < 1)) {
        return errc::invalid_arg;
      }
      if ((is_add && o.arg == 0) || (!is_add && o.arg == 1)) {
        return errc::ok;
      }
      pos_t p0 = o.p0;
      pos_t p1 = o.p1;
      normalize(p0, p1);
      const shadow_rec_group* g = group_of(o.seq);
      if (p0 == p1 || g == nullptr || g->pos < p0 || g->pos >= p1) {
        return errc::ok;
      }
      if (g->seqs.size() > 1) {
        return errc::unsupported;  // a shared state (plan decision, S-21 / S-66)
      }
      if (is_add && static_cast<int64_t>(g->pos) + o.arg > max_pos) {
        return errc::invalid_arg;
      }
      return errc::ok;
    }
    default:
      return errc::invalid_arg;
  }
}

errc shadow_recurrent::seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
  const errc e = check_seq_op(op::cp(src, dst, p0, p1));
  if (e != errc::ok || src == dst) {
    return e;
  }
  drop(dst);
  const int g = find(src);
  if (g >= 0) {
    auto& q = groups_[static_cast<size_t>(g)].seqs;
    q.push_back(dst);
    q = sorted(q);
  }
  return errc::ok;
}

errc shadow_recurrent::seq_keep(seq_id_t s) {
  const errc e = check_seq_op(op::keep(s));
  if (e != errc::ok) {
    return e;
  }
  std::vector<shadow_rec_group> kept;
  for (shadow_rec_group& g : groups_) {
    if (std::find(g.seqs.begin(), g.seqs.end(), s) != g.seqs.end()) {
      g.seqs = {s};
      kept.push_back(std::move(g));
    }
  }
  groups_ = std::move(kept);
  return errc::ok;
}

errc shadow_recurrent::seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift) {
  const errc e = check_seq_op(op::add(s, p0, p1, shift));
  if (e != errc::ok || shift == 0) {
    return e;
  }
  normalize(p0, p1);
  const int g = find(s);
  if (p0 == p1 || g < 0) {
    return errc::ok;
  }
  shadow_rec_group& grp = groups_[static_cast<size_t>(g)];
  if (grp.pos < p0 || grp.pos >= p1) {
    return errc::ok;
  }
  const int64_t p = static_cast<int64_t>(grp.pos) + shift;
  if (p < 0) {
    drop(s);  // like a cell moved below 0
  } else {
    grp.pos = static_cast<pos_t>(p);
  }
  return errc::ok;
}

errc shadow_recurrent::seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d) {
  const errc e = check_seq_op(op::div(s, p0, p1, d));
  if (e != errc::ok || d == 1) {
    return e;
  }
  normalize(p0, p1);
  const int g = find(s);
  if (p0 == p1 || g < 0) {
    return errc::ok;
  }
  shadow_rec_group& grp = groups_[static_cast<size_t>(g)];
  if (grp.pos >= p0 && grp.pos < p1) {
    grp.pos /= d;
  }
  return errc::ok;
}

void shadow_recurrent::clear(bool /*data*/) {
  groups_.clear();
}

// ---------------------------------------------------------------------------
// state I/O

errc shadow_recurrent::save_state(seq_id_t seq, bool partial, shadow_rec_state& out) const {
  if (seq != -1 && !valid_seq(seq)) {
    return errc::invalid_arg;
  }
  out = shadow_rec_state{};
  out.seq = seq;
  out.partial = partial;  // the full state either way (B11)
  if (seq == -1) {
    out.cells = groups_;
    return errc::ok;
  }
  if (const shadow_rec_group* g = group_of(seq)) {
    out.cells.push_back(shadow_rec_group{g->pos, {}, g->data});
  }
  return errc::ok;
}

errc shadow_recurrent::load_state(const shadow_rec_state& st, seq_id_t dst) {
  if ((st.seq == -1) != (dst == -1)) {
    return errc::state_mismatch;  // checked on the envelope header
  }
  if (dst != -1 && !valid_seq(dst)) {
    return errc::invalid_arg;
  }
  if (dst == -1) {
    groups_ = st.cells;
    return errc::ok;
  }
  if (fault_ != shadow_fault::load_keeps_target) {
    drop(dst);  // the target is cleared first, also for an empty state (S-44)
  }
  if (!st.cells.empty()) {
    drop(dst);  // replaced by the loaded state either way
    groups_.push_back(shadow_rec_group{st.cells.front().pos, {dst}, st.cells.front().data});
  }
  return errc::ok;
}

errc shadow_recurrent::checkpoint_save(int32_t slot, seq_id_t seq, bool partial) {
  shadow_rec_state st;
  const errc e = save_state(seq, partial, st);
  if (e == errc::ok) {
    slots_[slot] = std::move(st);
  }
  return e;
}

errc shadow_recurrent::checkpoint_load(int32_t slot, seq_id_t dst) {
  const auto it = slots_.find(slot);
  if (it == slots_.end()) {
    return errc::ok;
  }
  const shadow_rec_state st = it->second;
  return load_state(st, dst);
}

const shadow_rec_state* shadow_recurrent::checkpoint(int32_t slot) const {
  const auto it = slots_.find(slot);
  return it == slots_.end() ? nullptr : &it->second;
}

errc shadow_recurrent::state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt) {
  shadow_rec_state st;
  const errc e = save_state(seq, partial, st);
  if (e != errc::ok) {
    return e;
  }
  if (corrupt == 0) {
    return load_state(st, dst);
  }
  shadow_recurrent trial = *this;
  const errc l = trial.load_state(st, dst);
  return l != errc::ok ? l : errc::state_format;  // refused at the commit point
}

// ---------------------------------------------------------------------------
// decode

rec_decode_plan shadow_recurrent::plan_decode(const op& o) const {
  rec_decode_plan plan;
  if (!check_batch(
          o, cfg_.n_seq_max, false, [this](seq_id_t s) { return seq_pos_min(s); },
          [this](seq_id_t s) { return seq_pos_max(s); }, plan.positions, plan.note)) {
    plan.error = errc::invalid_batch;
    return plan;
  }
  const uint32_t n_ub = o.n_ubatch != 0 ? o.n_ubatch : cfg_.n_ubatch;
  if (n_ub == 0 || n_ub > cfg_.n_ubatch) {
    plan.error = errc::invalid_arg;
    plan.note = "n_ubatch outside [1, params.n_ubatch]";
    return plan;
  }
  const size_t n = o.tokens.size();
  std::vector<std::vector<seq_id_t>> seqs(n);
  bool single = true;
  for (size_t i = 0; i < n; ++i) {
    seqs[i] = unique_keep_order(o.tokens[i].seqs);
    single = single && seqs[i].size() == 1;
  }
  if (single) {
    // the independent reference of split_equal(sequential) / split_seq
    for (const std::vector<uint32_t>& part :
         split_by_sequence(seqs, cfg_.n_seq_max, n_ub, o.embd_all)) {
      shadow_ubatch ub;
      std::vector<seq_id_t> unq;
      for (const uint32_t i : part) {
        ub.idx.push_back(i);
        ub.pos.push_back(plan.positions[i]);
        ub.seqs.push_back(seqs[i]);
        ub.output.push_back(o.tokens[i].output);
        if (unq.empty() || unq.back() != seqs[i][0]) {
          unq.push_back(seqs[i][0]);
        }
      }
      ub.n_seqs = static_cast<uint32_t>(unq.size());
      ub.n_seqs_unq = ub.n_seqs;
      ub.equal_seqs = true;
      plan.ubatches.push_back(std::move(ub));
    }
  } else {
    // tokens of several sequences: the ubatches of batch_allocr
    op resolved = o;
    resolved.auto_pos = false;
    for (size_t i = 0; i < n; ++i) {
      resolved.tokens[i].pos = plan.positions[i];
    }
    const batch_storage storage(resolved);
    batch_allocr ba;
    ba.init(storage.view(), nullptr, cfg_.n_seq_max, false);
    while (true) {
      const ubatch ub = o.embd_all ? ba.split_seq(n_ub) : ba.split_equal(n_ub, true);
      if (ub.n_tokens == 0) {
        break;
      }
      plan.ubatches.push_back(shadow_ubatch::from(ub));
    }
    if (ba.n_used() < ba.n_tokens()) {
      plan.ubatches.clear();
      plan.note = "the split cannot take every token (a token of several sequences needs embd_all)";
      return plan;  // failed_prepare
    }
  }
  if (plan.ubatches.empty()) {
    plan.note = "no ubatch";
    return plan;
  }
  for (const shadow_ubatch& ub : plan.ubatches) {
    if (!ub.equal_seqs) {
      plan.note = "a ubatch without an equal split";
      return plan;  // failed_prepare
    }
  }
  // S-65: the sequence sets of a ubatch
  for (const shadow_ubatch& ub : plan.ubatches) {
    const uint32_t nst = ub.n_seqs == 0 ? 0 : ub.n_tokens() / ub.n_seqs;
    std::vector<seq_id_t> all;
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      const std::vector<seq_id_t> set = sorted(ub.seqs[static_cast<size_t>(s) * nst]);
      for (uint32_t k = 1; k < nst; ++k) {
        if (sorted(ub.seqs[s * nst + k]) != set) {
          plan.error = errc::invalid_batch;
          plan.from_init_batch = true;
          plan.note = "the tokens of a sequence set differ in their sequences";
          return plan;
        }
      }
      for (const seq_id_t q : set) {
        if (std::find(all.begin(), all.end(), q) != all.end()) {
          plan.error = errc::invalid_batch;
          plan.from_init_batch = true;
          plan.note = "a sequence appears in two sequence sets of a ubatch";
          return plan;
        }
        all.push_back(q);
      }
    }
  }
  plan.status = memory_status::success;
  return plan;
}

rec_apply_info shadow_recurrent::apply_ubatch(const shadow_ubatch& ub) {
  rec_apply_info info;
  const uint32_t n_sets = ub.n_seqs;
  const uint32_t nst = n_sets == 0 ? 0 : ub.n_tokens() / n_sets;
  // the extra sequences of a token lose their own state
  for (uint32_t s = 0; s < n_sets; ++s) {
    const std::vector<seq_id_t>& q = ub.seqs[static_cast<size_t>(s) * nst];
    for (size_t j = 1; j < q.size(); ++j) {
      drop(q[j]);
    }
  }
  for (uint32_t s = 0; s < n_sets; ++s) {
    const std::vector<seq_id_t>& q = ub.seqs[static_cast<size_t>(s) * nst];
    int g = find(q[0]);
    std::vector<float> st;
    bool fresh = false;
    bool copied = false;
    if (g < 0) {
      st.assign(width_, 0.0F);
      fresh = true;
    } else if (groups_[static_cast<size_t>(g)].seqs.size() > 1 &&
               fault_ != shadow_fault::rec_shared_in_place) {
      // copy-on-write: the sequence leaves the shared state with a copy
      st = groups_[static_cast<size_t>(g)].data;
      auto& members = groups_[static_cast<size_t>(g)].seqs;
      members.erase(std::find(members.begin(), members.end(), q[0]));
      g = -1;
      copied = true;
    } else {
      st = groups_[static_cast<size_t>(g)].data;
    }
    info.fresh.push_back(fresh);
    info.copied.push_back(copied);
    info.before.push_back(st);
    std::vector<uint64_t> ids;
    for (uint32_t k = 0; k < nst; ++k) {
      ids.push_back(next_payload_);
      fold(st, next_payload_++);
    }
    info.payload.push_back(std::move(ids));
    const pos_t last = ub.pos[s * nst + nst - 1];
    if (g >= 0) {
      shadow_rec_group& grp = groups_[static_cast<size_t>(g)];
      grp.pos = last;
      grp.data = std::move(st);
      std::vector<seq_id_t> members = q;
      if (fault_ == shadow_fault::rec_shared_in_place) {
        members.insert(members.end(), grp.seqs.begin(), grp.seqs.end());
      }
      grp.seqs = sorted(members);
    } else {
      groups_.push_back(shadow_rec_group{last, sorted(q), std::move(st)});
    }
  }
  return info;
}

std::string shadow_recurrent::dump() const {
  std::ostringstream os;
  os << "shadow_recurrent: size " << size_ << ", " << groups_.size() << " states\n";
  for (const shadow_rec_group& g : groups_) {
    os << "  pos " << g.pos << " seqs {";
    for (size_t i = 0; i < g.seqs.size(); ++i) {
      os << (i != 0 ? "," : "") << g.seqs[i];
    }
    os << "} data[0] " << (g.data.empty() ? 0.0F : g.data[0]) << '\n';
  }
  return os.str();
}

void apply_to_model(shadow_recurrent& m, const op& o) {
  switch (o.k) {
    case op::kind::decode: {
      const rec_decode_plan plan = m.plan_decode(o);
      if (plan.error != errc::ok || plan.status != memory_status::success) {
        return;
      }
      const size_t n = o.n_apply < 0
                           ? plan.ubatches.size()
                           : std::min(plan.ubatches.size(), static_cast<size_t>(o.n_apply));
      for (size_t k = 0; k < n; ++k) {
        m.apply_ubatch(plan.ubatches[k]);
      }
      return;
    }
    case op::kind::seq_rm:
      m.seq_rm(o.seq, o.p0, o.p1);
      return;
    case op::kind::seq_cp:
      m.seq_cp(o.seq, o.dst, o.p0, o.p1);
      return;
    case op::kind::seq_keep:
      m.seq_keep(o.seq);
      return;
    case op::kind::seq_add:
      m.seq_add(o.seq, o.p0, o.p1, o.arg);
      return;
    case op::kind::seq_div:
      m.seq_div(o.seq, o.p0, o.p1, o.arg);
      return;
    case op::kind::update:
      return;  // never pending
    case op::kind::clear:
      m.clear(o.data);
      return;
    case op::kind::state_rt:
      m.state_roundtrip(o.seq, o.dst, o.partial, o.arg);
      return;
    case op::kind::checkpoint:
      if (o.restore) {
        m.checkpoint_load(o.arg, o.dst);
      } else {
        m.checkpoint_save(o.arg, o.seq, o.partial);
      }
      return;
  }
}

}  // namespace babe::kv::testkit
