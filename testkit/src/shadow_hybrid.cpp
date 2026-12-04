#include <babe_kv/batch_allocr.hpp>
#include <babe_kv_testkit/shadow_hybrid.hpp>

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

void normalize(pos_t& p0, pos_t& p1) noexcept {
  if (p0 < 0) {
    p0 = 0;
  }
  if (p1 < 0) {
    p1 = pos_inf;
  }
}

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

// Places the ubatches in a copy of the attention child; empty if one does
// not fit.
std::vector<shadow_slot> place_all(const shadow_kv& child, const std::vector<shadow_ubatch>& ubs) {
  shadow_kv sim = child;
  std::vector<shadow_slot> slots;
  for (const shadow_ubatch& ub : ubs) {
    shadow_slot slot = sim.find_slot(ub);
    if (slot.empty()) {
      return {};
    }
    sim.apply_ubatch(slot, ub);
    slots.push_back(std::move(slot));
  }
  return slots;
}

// The new last position of a position x moved by seq_add (is_add) or
// seq_div if it lies in [p0, p1); -1 if it drops below 0.
int64_t moved(int64_t x, bool is_add, int32_t arg, pos_t p0, pos_t p1) noexcept {
  if (x >= p0 && x < p1) {
    x = is_add ? x + arg : x / arg;
  }
  return x < 0 ? -1 : x;
}

}  // namespace

shadow_hybrid::shadow_hybrid(const kv_case_config& cfg) : cfg_(cfg), attn_(cfg), recr_(cfg) {
  attn_.set_keep_last(true);  // the attention child of memory_hybrid (S-82)
}

void shadow_hybrid::set_fault(shadow_fault f) noexcept {
  fault_ = f;
  attn_.set_fault(f);
  recr_.set_fault(f);
}

pos_t shadow_hybrid::seq_pos_min(seq_id_t s) const {
  const pos_t a = attn_.seq_pos_min(s);
  const pos_t r = recr_.seq_pos_min(s);
  return a < 0 || r < 0 ? -1 : std::max(a, r);
}

pos_t shadow_hybrid::seq_pos_max(seq_id_t s) const {
  const pos_t a = attn_.seq_pos_max(s);
  const pos_t r = recr_.seq_pos_max(s);
  return a < 0 || r < 0 ? -1 : std::min(a, r);
}

bool shadow_hybrid::h1_holds() const {
  for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
    if (attn_.seq_pos_max(q) != recr_.seq_pos_max(q)) {
      return false;
    }
  }
  return true;
}

pos_t shadow_hybrid::attn_last_at_or_before(seq_id_t s, pos_t p) const {
  pos_t best = -1;
  for (const pos_t x : attn_.positions(s)) {
    if (x <= p) {
      best = std::max(best, x);
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// sequence operations

bool shadow_hybrid::can_seq_rm(seq_id_t s, pos_t p0, pos_t p1) const {
  return recr_.can_seq_rm(s, p0, p1);  // the attention child never refuses a valid id
}

bool shadow_hybrid::seq_rm(seq_id_t s, pos_t p0, pos_t p1) {
  if (fault_ == shadow_fault::hyb_one_sided_rm) {
    // every child on its own (no C3 order): the attention child removes
    // the range even where the recurrent child refuses
    const bool r = recr_.seq_rm(s, p0, p1);
    if (s < 0 || valid_seq(s)) {
      static_cast<void>(attn_.seq_rm(s < 0 ? -1 : s, p0, p1));
    }
    return r;
  }
  if (!recr_.can_seq_rm(s, p0, p1)) {
    return false;  // C3: neither child changes
  }
  static_cast<void>(recr_.seq_rm(s, p0, p1));
  static_cast<void>(attn_.seq_rm(s < 0 ? -1 : s, p0, p1));
  return true;
}

errc shadow_hybrid::h1_rule(const op& o) const {
  pos_t p0 = o.p0;
  pos_t p1 = o.p1;
  switch (o.k) {
    case op::kind::seq_cp: {
      if (o.seq == o.dst || fault_ == shadow_fault::hyb_cp_partial) {
        return errc::ok;
      }
      // the state is shared whole: the range must cover every attention
      // position of src and of dst
      normalize(p0, p1);
      for (const seq_id_t q : {o.seq, o.dst}) {
        const pos_t lo = attn_.seq_pos_min(q);
        const pos_t hi = attn_.seq_pos_max(q);
        if (lo >= 0 && (p0 > lo || p1 <= hi)) {
          return errc::unsupported;
        }
      }
      return errc::ok;
    }
    case op::kind::seq_add:
    case op::kind::seq_div: {
      const bool is_add = o.k == op::kind::seq_add;
      if ((is_add && o.arg == 0) || (!is_add && o.arg == 1)) {
        return errc::ok;
      }
      normalize(p0, p1);
      if (p0 == p1) {
        return errc::ok;
      }
      int64_t a = -1;
      for (const pos_t x : attn_.positions(o.seq)) {
        a = std::max(a, moved(x, is_add, o.arg, p0, p1));
      }
      const pos_t tail = recr_.seq_pos_max(o.seq);
      const int64_t r = tail < 0 ? -1 : moved(tail, is_add, o.arg, p0, p1);
      return a == r ? errc::ok : errc::unsupported;
    }
    default:
      return errc::ok;
  }
}

errc shadow_hybrid::check_seq_op(const op& o) const {
  errc e = attn_.check_seq_op(o);
  if (e != errc::ok) {
    return e;
  }
  e = recr_.check_seq_op(o);
  if (e != errc::ok) {
    return e;
  }
  return h1_rule(o);
}

errc shadow_hybrid::seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
  const errc e = check_seq_op(op::cp(src, dst, p0, p1));
  if (e != errc::ok) {
    return e;
  }
  attn_.seq_cp(src, dst, p0, p1);
  recr_.seq_cp(src, dst, p0, p1);
  return e;
}

errc shadow_hybrid::seq_keep(seq_id_t s) {
  const errc e = check_seq_op(op::keep(s));
  if (e != errc::ok) {
    return e;
  }
  attn_.seq_keep(s);
  recr_.seq_keep(s);
  if (attn_.n_stream() > 1 && fault_ != shadow_fault::hyb_keep_one_stream) {
    // the recurrent child dropped every other state: so does the attention
    // child in the other streams (D5, S-77)
    for (seq_id_t t = 0; t < static_cast<seq_id_t>(cfg_.n_seq_max); ++t) {
      if (t != s && attn_.seq_pos_max(t) >= 0) {
        static_cast<void>(attn_.seq_rm(t, -1, -1));
      }
    }
  }
  return e;
}

errc shadow_hybrid::seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift) {
  const errc e = check_seq_op(op::add(s, p0, p1, shift));
  if (e != errc::ok) {
    return e;
  }
  attn_.seq_add(s, p0, p1, shift);
  recr_.seq_add(s, p0, p1, shift);
  return e;
}

errc shadow_hybrid::seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d) {
  const errc e = check_seq_op(op::div(s, p0, p1, d));
  if (e != errc::ok) {
    return e;
  }
  attn_.seq_div(s, p0, p1, d);
  recr_.seq_div(s, p0, p1, d);
  return e;
}

void shadow_hybrid::clear(bool data) {
  attn_.clear(data);
  recr_.clear(data);
}

// ---------------------------------------------------------------------------
// update

memory_status shadow_hybrid::init_update_status(bool with_fn) const {
  return combine(attn_.init_update_status(with_fn), memory_status::no_update);
}

void shadow_hybrid::apply_update() {
  attn_.apply_update();
}

// ---------------------------------------------------------------------------
// state I/O

errc shadow_hybrid::save_state(seq_id_t seq, bool partial, shadow_hybrid_state& out) const {
  out = shadow_hybrid_state{};
  out.seq = seq;
  out.partial = partial;
  // every child is asked first (state_size): an invalid id or a pending
  // shift refuses before the first byte
  shadow_state a;
  const errc ea = attn_.save_state(seq, partial, a);
  if (ea != errc::ok) {
    return ea;
  }
  const errc er = recr_.save_state(seq, partial, out.recr);
  if (er != errc::ok) {
    return er;
  }
  out.has_attn = !partial || windowed();
  if (out.has_attn) {
    out.attn = std::move(a);
  }
  return errc::ok;
}

errc shadow_hybrid::load_state(const shadow_hybrid_state& st, seq_id_t dst, bool corrupt) {
  if ((st.seq == -1) != (dst == -1)) {
    return errc::state_mismatch;  // checked on the envelope header
  }
  if (dst != -1 && !valid_seq(dst)) {
    return errc::invalid_arg;
  }
  shadow_kv a = attn_;
  shadow_recurrent r = recr_;
  if (st.has_attn) {
    const errc e = a.load_state(st.attn, dst);
    if (e != errc::ok) {
      return e;
    }
  }
  const errc e = r.load_state(st.recr, dst);
  if (e != errc::ok) {
    return e;
  }
  std::vector<seq_id_t> affected;
  for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
    if (dst == -1 || q == dst) {
      affected.push_back(q);
    }
  }
  const bool truncate = st.partial && !st.has_attn;
  for (const seq_id_t q : affected) {
    const pos_t rp = r.seq_pos_max(q);
    if (truncate && rp >= 0 && attn_.seq_pos_max(q) < rp) {
      return errc::state_mismatch;  // S-63: the attention child ends before the state
    }
    // H1 for the result (S-78)
    const pos_t ap = st.has_attn ? a.seq_pos_max(q) : attn_last_at_or_before(q, rp);
    if (ap != rp) {
      return errc::state_mismatch;
    }
  }
  if (corrupt) {
    return errc::state_format;  // refused at the commit point
  }
  attn_ = std::move(a);
  recr_ = std::move(r);
  if (truncate && fault_ != shadow_fault::hyb_no_truncate) {
    for (const seq_id_t q : affected) {
      static_cast<void>(attn_.seq_rm(q, recr_.seq_pos_max(q) + 1, -1));
    }
  }
  return errc::ok;
}

errc shadow_hybrid::checkpoint_save(int32_t slot, seq_id_t seq, bool partial) {
  shadow_hybrid_state st;
  const errc e = save_state(seq, partial, st);
  if (e == errc::ok) {
    slots_[slot] = std::move(st);
  }
  return e;
}

errc shadow_hybrid::checkpoint_load(int32_t slot, seq_id_t dst) {
  const auto it = slots_.find(slot);
  if (it == slots_.end()) {
    return errc::ok;
  }
  const shadow_hybrid_state st = it->second;
  return load_state(st, dst);
}

const shadow_hybrid_state* shadow_hybrid::checkpoint(int32_t slot) const {
  const auto it = slots_.find(slot);
  return it == slots_.end() ? nullptr : &it->second;
}

errc shadow_hybrid::state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt) {
  shadow_hybrid_state st;
  const errc e = save_state(seq, partial, st);
  if (e != errc::ok) {
    return e;
  }
  return load_state(st, dst, corrupt != 0);
}

// ---------------------------------------------------------------------------
// decode

hybrid_decode_plan shadow_hybrid::plan_decode(const op& o) const {
  hybrid_decode_plan plan;
  if (!check_batch(
          o, cfg_.n_seq_max, attn_.n_stream() > 1, [this](seq_id_t s) { return seq_pos_min(s); },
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
  // C2: a single attempt
  const size_t n = o.tokens.size();
  std::vector<std::vector<seq_id_t>> seqs(n);
  for (size_t i = 0; i < n; ++i) {
    seqs[i] = unique_keep_order(o.tokens[i].seqs);
  }
  if (attn_.n_stream() > 1) {
    // several streams (one sequence per token): split_equal(sequential) /
    // split_seq, the independent reference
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
    // one stream: split_equal(sequential = false) / split_seq over the
    // sequence sets of shared tokens, from batch_allocr
    op resolved = o;
    resolved.auto_pos = false;
    for (size_t i = 0; i < n; ++i) {
      resolved.tokens[i].pos = plan.positions[i];
    }
    const batch_storage storage(resolved);
    batch_allocr ba;
    ba.init(storage.view(), nullptr, cfg_.n_seq_max, false);
    while (true) {
      const ubatch ub = o.embd_all ? ba.split_seq(n_ub) : ba.split_equal(n_ub, false);
      if (ub.n_tokens == 0) {
        break;
      }
      plan.ubatches.push_back(shadow_ubatch::from(ub));
    }
    if (ba.n_used() < ba.n_tokens()) {
      plan.ubatches.clear();
      plan.note = "the split cannot take every token";
      return plan;  // failed_prepare
    }
  }
  if (plan.ubatches.empty()) {
    plan.note = "no ubatch";
    return plan;
  }
  // the recurrent child prepares first (C2): equal splits, the sequence
  // sets of S-65
  for (const shadow_ubatch& ub : plan.ubatches) {
    if (!ub.equal_seqs) {
      plan.note = "a ubatch without an equal split";
      return plan;
    }
  }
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
  // then the attention child: V5 and the reference ring search
  if (attn_.pending_shift()) {
    plan.note = "pending K-shift (V5)";
    return plan;
  }
  std::vector<shadow_slot> slots = place_all(attn_, plan.ubatches);
  if (slots.empty()) {
    plan.attn_full = true;
    plan.note = "no room in the attention child";
    return plan;
  }
  plan.status = memory_status::success;
  plan.attn_slots = std::move(slots);
  return plan;
}

rec_apply_info shadow_hybrid::apply_ubatch(const hybrid_decode_plan& plan, size_t k) {
  const shadow_ubatch& ub = plan.ubatches.at(k);
  rec_apply_info info = recr_.apply_ubatch(ub);
  attn_.apply_ubatch(plan.attn_slots.at(k), ub);
  return info;
}

std::string shadow_hybrid::dump() const {
  std::ostringstream os;
  os << "[attn]\n" << attn_.dump() << "[recr]\n" << recr_.dump();
  return os.str();
}

void apply_to_model(shadow_hybrid& m, const op& o) {
  switch (o.k) {
    case op::kind::decode: {
      const hybrid_decode_plan plan = m.plan_decode(o);
      if (plan.error != errc::ok || plan.status != memory_status::success) {
        return;
      }
      const size_t n = o.n_apply < 0
                           ? plan.ubatches.size()
                           : std::min(plan.ubatches.size(), static_cast<size_t>(o.n_apply));
      for (size_t k = 0; k < n; ++k) {
        static_cast<void>(m.apply_ubatch(plan, k));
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
      if (o.apply && m.init_update_status(o.with_fn) == memory_status::success) {
        m.apply_update();
      }
      return;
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
