#include <babe_kv/batch_allocr.hpp>
#include <babe_kv_testkit/shadow_iswa.hpp>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

namespace {

std::vector<seq_id_t> unique_seqs(const std::vector<seq_id_t>& in) {
  std::vector<seq_id_t> out;
  for (const seq_id_t s : in) {
    if (std::find(out.begin(), out.end(), s) == out.end()) {
      out.push_back(s);
    }
  }
  return out;
}

// Places the ubatches in a copy of the child; empty if one does not fit.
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

}  // namespace

shadow_iswa::shadow_iswa(const kv_case_config& cfg)
    : cfg_(cfg), base_(cfg.iswa_child(false)), swa_(cfg.iswa_child(true)) {}

void shadow_iswa::set_fault(shadow_fault f) noexcept {
  fault_ = f;
  base_.set_fault(f);
  swa_.set_fault(f);
}

pos_t shadow_iswa::seq_pos_min(seq_id_t s) const {
  return fault_ == shadow_fault::iswa_base_positions ? base_.seq_pos_min(s) : swa_.seq_pos_min(s);
}

pos_t shadow_iswa::seq_pos_max(seq_id_t s) const {
  return fault_ == shadow_fault::iswa_base_positions ? base_.seq_pos_max(s) : swa_.seq_pos_max(s);
}

// ---------------------------------------------------------------------------
// sequence operations

errc shadow_iswa::seq_rm(seq_id_t s, pos_t p0, pos_t p1) {
  if (s != -1 && !valid_seq(s)) {
    return errc::invalid_arg;
  }
  base_.seq_rm(s, p0, p1);
  swa_.seq_rm(s, p0, p1);
  return errc::ok;
}

errc shadow_iswa::check_seq_op(const op& o) const {
  const errc e = base_.check_seq_op(o);
  return e != errc::ok ? e : swa_.check_seq_op(o);
}

errc shadow_iswa::seq_cp(seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) {
  const errc e = check_seq_op(op::cp(src, dst, p0, p1));
  if (e != errc::ok && fault_ != shadow_fault::iswa_no_precheck) {
    return e;
  }
  base_.seq_cp(src, dst, p0, p1);
  swa_.seq_cp(src, dst, p0, p1);
  return e;
}

errc shadow_iswa::seq_keep(seq_id_t s) {
  const errc e = check_seq_op(op::keep(s));
  if (e != errc::ok) {
    return e;
  }
  base_.seq_keep(s);
  swa_.seq_keep(s);
  return e;
}

errc shadow_iswa::seq_add(seq_id_t s, pos_t p0, pos_t p1, pos_t shift) {
  const errc e = check_seq_op(op::add(s, p0, p1, shift));
  if (e != errc::ok && fault_ != shadow_fault::iswa_no_precheck) {
    return e;
  }
  base_.seq_add(s, p0, p1, shift);  // a child that refuses stays unchanged
  swa_.seq_add(s, p0, p1, shift);
  return e;
}

errc shadow_iswa::seq_div(seq_id_t s, pos_t p0, pos_t p1, int32_t d) {
  const errc e = check_seq_op(op::div(s, p0, p1, d));
  if (e != errc::ok && fault_ != shadow_fault::iswa_no_precheck) {
    return e;
  }
  base_.seq_div(s, p0, p1, d);
  swa_.seq_div(s, p0, p1, d);
  return e;
}

void shadow_iswa::clear(bool data) {
  base_.clear(data);
  swa_.clear(data);
}

// ---------------------------------------------------------------------------
// update

memory_status shadow_iswa::init_update_status(bool with_fn) const {
  const memory_status st =
      combine(base_.init_update_status(with_fn), swa_.init_update_status(with_fn));
  if (st == memory_status::success && !can_shift()) {
    // S-53: the shift stays pending, unless it moves no occupied cell any
    // more (S-63: then the update runs like on a memory that can shift)
    for (const shadow_kv* c : {&base_, &swa_}) {
      for (uint32_t s = 0; s < c->n_stream(); ++s) {
        for (uint32_t i = 0; i < c->size(); ++i) {
          if (c->update_delta(s, i) != 0) {
            return memory_status::failed_compute;
          }
        }
      }
    }
  }
  return st;
}

void shadow_iswa::apply_update() {
  base_.apply_update();
  swa_.apply_update();
}

// ---------------------------------------------------------------------------
// state I/O

errc shadow_iswa::save_state(seq_id_t seq, bool partial, shadow_iswa_state& out) const {
  out = shadow_iswa_state{};
  out.seq = seq;
  out.partial = partial;
  // every child is asked first (state_size): an invalid id or a pending
  // shift anywhere refuses before the first byte
  shadow_state b;
  const errc eb = base_.save_state(seq, partial, b);
  if (eb != errc::ok) {
    return eb;
  }
  const errc es = swa_.save_state(seq, partial, out.swa);
  if (es != errc::ok) {
    return es;
  }
  if (!partial) {
    out.base = std::move(b);
  }
  return errc::ok;
}

errc shadow_iswa::load_state(const shadow_iswa_state& st, seq_id_t dst, bool corrupt) {
  if ((st.seq == -1) != (dst == -1)) {
    return errc::state_mismatch;  // checked on the envelope header
  }
  if (dst != -1 && !valid_seq(dst)) {
    return errc::invalid_arg;
  }
  shadow_kv b = base_;
  shadow_kv s = swa_;
  if (!st.partial) {
    const errc e = b.load_state(st.base, dst);
    if (e != errc::ok) {
      return e;
    }
  }
  const errc e = s.load_state(st.swa, dst);
  if (e != errc::ok) {
    return e;
  }
  if (st.partial) {
    // the base child must hold every restored sequence up to its restored
    // last position (semantics.md S-63)
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      if ((dst == -1 || q == dst) && s.seq_pos_max(q) >= 0 && b.seq_pos_max(q) < s.seq_pos_max(q)) {
        return errc::state_mismatch;
      }
    }
  }
  if (corrupt) {
    return errc::state_format;  // refused at the commit point
  }
  if (st.partial && fault_ != shadow_fault::iswa_no_truncate) {
    // the base child is truncated behind the restored last position
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      if (dst == -1 || q == dst) {
        b.seq_rm(q, s.seq_pos_max(q) + 1, -1);
      }
    }
  }
  base_ = std::move(b);
  swa_ = std::move(s);
  return errc::ok;
}

errc shadow_iswa::checkpoint_save(int32_t slot, seq_id_t seq, bool partial) {
  shadow_iswa_state st;
  const errc e = save_state(seq, partial, st);
  if (e == errc::ok) {
    slots_[slot] = std::move(st);
  }
  return e;
}

errc shadow_iswa::checkpoint_load(int32_t slot, seq_id_t dst) {
  const auto it = slots_.find(slot);
  if (it == slots_.end()) {
    return errc::ok;
  }
  const shadow_iswa_state st = it->second;
  return load_state(st, dst);
}

const shadow_iswa_state* shadow_iswa::checkpoint(int32_t slot) const {
  const auto it = slots_.find(slot);
  return it == slots_.end() ? nullptr : &it->second;
}

errc shadow_iswa::state_roundtrip(seq_id_t seq, seq_id_t dst, bool partial, int32_t corrupt) {
  shadow_iswa_state st;
  const errc e = save_state(seq, partial, st);
  if (e != errc::ok) {
    return e;
  }
  return load_state(st, dst, corrupt != 0);
}

// ---------------------------------------------------------------------------
// decode

std::vector<shadow_ubatch> shadow_iswa::split(const op& o, const std::vector<pos_t>& positions,
                                              uint32_t n_ubatch, uint32_t attempt) const {
  const size_t n = o.tokens.size();
  std::vector<std::vector<seq_id_t>> seqs(n);
  for (size_t i = 0; i < n; ++i) {
    seqs[i] = unique_seqs(o.tokens[i].seqs);
  }
  auto make = [&](const std::vector<uint32_t>& part, bool equal) {
    shadow_ubatch ub;
    std::vector<seq_id_t> unq;
    for (const uint32_t i : part) {
      ub.idx.push_back(i);
      ub.pos.push_back(positions[i]);
      ub.seqs.push_back(seqs[i]);
      ub.output.push_back(o.tokens[i].output);
      unq.insert(unq.end(), seqs[i].begin(), seqs[i].end());
    }
    std::sort(unq.begin(), unq.end());
    ub.n_seqs_unq = static_cast<uint32_t>(std::unique(unq.begin(), unq.end()) - unq.begin());
    ub.equal_seqs = equal;
    ub.n_seqs = equal ? ub.n_seqs_unq : ub.n_tokens();
    return ub;
  };
  auto chunks = [&] {
    std::vector<std::vector<uint32_t>> parts;
    for (uint32_t i = 0; i < n; i += n_ubatch) {
      std::vector<uint32_t> part;
      for (uint32_t k = i; k < n && k < i + n_ubatch; ++k) {
        part.push_back(k);
      }
      parts.push_back(std::move(part));
    }
    return parts;
  };
  std::vector<shadow_ubatch> out;
  if (attempt == 0) {
    if (!cfg_.unified) {
      return out;  // equal splits only
    }
    for (const auto& part : chunks()) {
      out.push_back(make(part, false));  // split_simple
    }
    return out;
  }
  if (attempt != 1) {
    return out;
  }
  if (!cfg_.unified) {
    if (base_.n_stream() == 1) {
      // one sequence: split_equal and split_seq take n_ubatch tokens at a
      // time in input order, as one sequence set
      for (const auto& part : chunks()) {
        out.push_back(make(part, true));
      }
      return out;
    }
    // several streams: the independent reference of shadow_kv
    for (const auto& part : swa_.reference_split(seqs, n_ubatch, o.embd_all)) {
      out.push_back(make(part, true));
    }
    return out;
  }
  // unified: split_seq / split_equal(sequential = false) over sequence sets
  // of shared tokens, from batch_allocr (see the header)
  op resolved = o;
  resolved.auto_pos = false;
  for (size_t i = 0; i < n; ++i) {
    resolved.tokens[i].pos = positions[i];
  }
  const batch_storage storage(resolved);
  batch_allocr ba;
  ba.init(storage.view(), nullptr, cfg_.n_seq_max, false);
  while (true) {
    const ubatch ub = o.embd_all ? ba.split_seq(n_ubatch) : ba.split_equal(n_ubatch, false);
    if (ub.n_tokens == 0) {
      break;
    }
    out.push_back(shadow_ubatch::from(ub));
  }
  if (ba.n_used() < ba.n_tokens()) {
    out.clear();  // a split that cannot take the whole batch does not apply
  }
  return out;
}

iswa_decode_plan shadow_iswa::plan_decode(const op& o) const {
  iswa_decode_plan plan;
  const shadow_kv& positions_of = fault_ == shadow_fault::iswa_base_positions ? base_ : swa_;
  if (!positions_of.validate_batch(o, plan.positions, plan.note)) {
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
    return plan;
  }
  // S-29 in the base child: the batch must continue behind its positions
  for (size_t i = 0; i < o.tokens.size(); ++i) {
    for (const seq_id_t s : o.tokens[i].seqs) {
      if (plan.positions[i] <= base_.seq_pos_max(s)) {
        plan.error = errc::invalid_batch;
        plan.from_init_batch = true;
        plan.note = "position " + std::to_string(plan.positions[i]) + " of sequence " +
                    std::to_string(s) + " does not follow the base child's position " +
                    std::to_string(base_.seq_pos_max(s));
        return plan;
      }
    }
  }
  for (uint32_t attempt = 0; attempt < 2; ++attempt) {
    std::vector<shadow_ubatch> ubs = split(o, plan.positions, n_ub, attempt);
    if (ubs.empty()) {
      continue;
    }
    std::vector<shadow_slot> b = place_all(base_, ubs);
    if (b.empty()) {
      plan.note += "attempt " + std::to_string(attempt) + ": no room in the base child; ";
      continue;
    }
    std::vector<shadow_slot> s = place_all(swa_, ubs);
    if (s.empty()) {
      plan.note += "attempt " + std::to_string(attempt) + ": no room in the swa child; ";
      continue;
    }
    plan.status = memory_status::success;
    plan.attempt = attempt;
    plan.ubatches = std::move(ubs);
    plan.base_slots = std::move(b);
    plan.swa_slots = std::move(s);
    return plan;
  }
  return plan;
}

void shadow_iswa::apply_ubatch(const iswa_decode_plan& plan, size_t k) {
  base_.apply_ubatch(plan.base_slots.at(k), plan.ubatches.at(k));
  swa_.apply_ubatch(plan.swa_slots.at(k), plan.ubatches.at(k));
}

std::string shadow_iswa::dump() const {
  std::ostringstream os;
  os << "[base]\n" << base_.dump() << "[swa]\n" << swa_.dump();
  return os.str();
}

void apply_to_model(shadow_iswa& m, const op& o) {
  switch (o.k) {
    case op::kind::decode: {
      const iswa_decode_plan plan = m.plan_decode(o);
      if (plan.error != errc::ok || plan.status != memory_status::success) {
        return;
      }
      const size_t n = o.n_apply < 0
                           ? plan.ubatches.size()
                           : std::min(plan.ubatches.size(), static_cast<size_t>(o.n_apply));
      for (size_t k = 0; k < n; ++k) {
        m.apply_ubatch(plan, k);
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
