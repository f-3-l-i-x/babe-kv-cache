#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv_testkit/kv_runner.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

void run_stats::add(const run_stats& o) {
  ops += o.ops;
  decodes += o.decodes;
  decode_ok += o.decode_ok;
  failed_prepare += o.failed_prepare;
  blocked_by_shift += o.blocked_by_shift;
  invalid_batch += o.invalid_batch;
  invalid_arg += o.invalid_arg;
  unsupported += o.unsupported;
  ubatches_applied += o.ubatches_applied;
  partial_applies += o.partial_applies;
  multi_ubatch += o.multi_ubatch;
  shared_tokens += o.shared_tokens;
  swa_evictions += o.swa_evictions;
  ring_wraps += o.ring_wraps;
  head_restarts += o.head_restarts;
  cache_full += o.cache_full;
  updates_applied += o.updates_applied;
  seq_ops_ok += o.seq_ops_ok;
}

std::string run_stats::describe() const {
  std::ostringstream os;
  os << "ops " << ops << ", decodes " << decodes << " (ok " << decode_ok << ", failed_prepare "
     << failed_prepare << ", blocked by shift " << blocked_by_shift << ", invalid batch "
     << invalid_batch << ", cache full " << cache_full << "), ubatches " << ubatches_applied
     << " (multi " << multi_ubatch << ", partial " << partial_applies << "), shared tokens "
     << shared_tokens << ", swa evictions " << swa_evictions << ", ring wraps " << ring_wraps
     << ", head restarts " << head_restarts << ", updates " << updates_applied << ", seq ops ok "
     << seq_ops_ok << ", invalid_arg " << invalid_arg << ", unsupported " << unsupported;
  return os.str();
}

namespace {

struct shift_call {
  int32_t il = 0;
  uint32_t stream = 0;
  int64_t n_cells = 0;
  std::vector<pos_t> delta;
};

std::string seq_list(const seq_set& s) {
  std::string r = "{";
  bool first = true;
  s.for_each([&](seq_id_t q) {
    r += (first ? "" : ",") + std::to_string(q);
    first = false;
  });
  return r + "}";
}

std::string vec_str(std::span<const uint32_t> v) {
  std::string r = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    r += (i != 0 ? "," : "") + std::to_string(v[i]);
  }
  return r + "]";
}

class runner {
 public:
  runner(const kv_case_config& cfg, const run_options& opt)
      : cfg_(cfg), opt_(opt), kv_(cfg.spec(), cfg.params()), sh_(cfg) {
    sh_.set_fault(opt.fault);
    fn_ = [this](int32_t il, uint32_t stream, tensor_view k_rows, std::span<const pos_t> delta,
                 const rope_spec& /*rope*/) {
      calls_.push_back(shift_call{il, stream, k_rows.ne[1], {delta.begin(), delta.end()}});
    };
  }

  run_result run(std::span<const op> ops) {
    if (const std::string d = diff_state(); !d.empty()) {
      fail("state", "initial state: " + d);
      return std::move(res_);
    }
    for (size_t i = 0; i < ops.size() && res_.ok; ++i) {
      index_ = i;
      ++res_.stats.ops;
      verified_ = false;
      try {
        step(ops[i]);
      } catch (const std::exception& e) {
        fail("exception", std::string("unexpected exception: ") + e.what());
      }
      if (res_.ok) {
        after_op();
      }
    }
    return std::move(res_);
  }

 private:
  // ---- reporting
  void fail(const std::string& check, const std::string& msg) {
    if (!res_.ok) {
      return;
    }
    res_.ok = false;
    res_.op_index = index_;
    res_.check = check;
    std::ostringstream os;
    os << msg << "\n-- cache:\n";
    kv_.dump(os);
    os << "-- model:\n" << sh_.dump();
    res_.message = os.str();
  }

  // ---- full comparison cache <-> model (P-MB)
  std::string diff_state() const {
    std::ostringstream os;
    if (kv_.has_pending_shift() != sh_.pending_shift()) {
      os << "pending shift: cache " << kv_.has_pending_shift() << ", model " << sh_.pending_shift();
      return os.str();
    }
    for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
      const kv_cells& c = kv_.cells(s);
      if (kv_.head(s) != sh_.head(s)) {
        os << "stream " << s << ": head " << kv_.head(s) << ", model " << sh_.head(s);
        return os.str();
      }
      if (c.get_used() != sh_.used(s) || c.used_max_p1() != sh_.used_max_p1(s)) {
        os << "stream " << s << ": used " << c.get_used() << "/" << c.used_max_p1() << ", model "
           << sh_.used(s) << "/" << sh_.used_max_p1(s);
        return os.str();
      }
      if (c.get_has_shift() != sh_.has_shift(s)) {
        os << "stream " << s << ": has_shift " << c.get_has_shift() << ", model "
           << sh_.has_shift(s);
        return os.str();
      }
      for (uint32_t i = 0; i < sh_.size(); ++i) {
        const shadow_cell& m = sh_.cell(s, i);
        std::vector<seq_id_t> seqs;
        c.seq_get_all(i).for_each([&](seq_id_t q) { seqs.push_back(q); });
        if (c.pos_get(i) != m.pos || seqs != m.seqs || c.get_shift(i) != m.shift) {
          os << "stream " << s << " cell " << i << ": cache pos " << c.pos_get(i) << " seqs "
             << seq_list(c.seq_get_all(i)) << " shift " << c.get_shift(i) << ", model pos " << m.pos
             << " shift " << m.shift;
          return os.str();
        }
      }
    }
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      if (kv_.seq_pos_min(q) != sh_.seq_pos_min(q) || kv_.seq_pos_max(q) != sh_.seq_pos_max(q)) {
        os << "seq " << q << ": pos [" << kv_.seq_pos_min(q) << ", " << kv_.seq_pos_max(q)
           << "], model [" << sh_.seq_pos_min(q) << ", " << sh_.seq_pos_max(q) << "]";
        return os.str();
      }
    }
    const memory_breakdown b = kv_.get_breakdown();
    uint32_t used = 0;
    for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
      used += sh_.used(s);
    }
    if (b.cells_used != used || b.cells_total != sh_.size() * sh_.n_stream()) {
      os << "breakdown: used " << b.cells_used << " of " << b.cells_total << ", model " << used;
      return os.str();
    }
    return {};
  }

  void after_op() {
    // a decode whose last ubatch was just checked needs no second comparison
    if (!verified_) {
      try {
        kv_.check_invariants();
      } catch (const std::exception& e) {
        fail("invariants", e.what());
        return;
      }
      if (const std::string d = diff_state(); !d.empty()) {
        fail("state", d);
        return;
      }
    }
    // V5: state_write refuses while a shift is pending. Checked whenever the
    // model's pending flag changes, on every 8th op while a shift is pending
    // and on every 32nd op otherwise (state_write throws until M7, and many
    // exceptions slow ASan's fake stack down considerably).
    const bool pending = sh_.pending_shift();
    const bool changed = pending != prev_pending_;
    prev_pending_ = pending;
    if (!changed && index_ % (pending ? 8 : 32) != 0) {
      return;
    }
    counting_writer w;
    errc code = errc::ok;
    try {
      kv_.state_write(w);
    } catch (const error& e) {
      code = e.code();
    }
    if (sh_.pending_shift() != (code == errc::pending_update)) {
      fail("pending_shift", std::string("state_write gave ") + std::string(to_string(code)) +
                                " with a pending shift = " + (sh_.pending_shift() ? "yes" : "no"));
    }
  }

  void expect_unchanged(uint64_t d0, const char* what) {
    if (kv_.state_digest() != d0) {
      fail("digest", std::string(what) + " changed state_digest");
    }
  }

  void count_error(errc e) {
    if (e == errc::invalid_arg) {
      ++res_.stats.invalid_arg;
    } else if (e == errc::unsupported) {
      ++res_.stats.unsupported;
    }
  }

  // ---- ops
  void step(const op& o) {
    switch (o.k) {
      case op::kind::decode:
        decode(o);
        return;
      case op::kind::seq_rm:
        seq_rm(o);
        return;
      case op::kind::seq_cp:
      case op::kind::seq_keep:
      case op::kind::seq_add:
      case op::kind::seq_div:
        seq_op(o);
        return;
      case op::kind::update:
        update(o);
        return;
      case op::kind::clear:
        kv_.clear(o.data);
        sh_.clear();
        return;
    }
  }

  void seq_rm(const op& o) {
    const uint64_t d0 = kv_.state_digest();
    const bool valid = o.seq == -1 || sh_.valid_seq(o.seq);
    errc can_code = errc::ok;
    bool can = false;
    try {
      can = kv_.can_seq_rm(o.seq, o.p0, o.p1);
    } catch (const error& e) {
      can_code = e.code();
    }
    expect_unchanged(d0, "can_seq_rm");
    errc code = errc::ok;
    bool res = false;
    try {
      res = kv_.seq_rm(o.seq, o.p0, o.p1);
    } catch (const error& e) {
      code = e.code();
    }
    if (can_code != code || (code == errc::ok && can != res)) {
      fail("can_seq_rm", "can_seq_rm " + std::string(to_string(can_code)) + "/" +
                             std::to_string(can) + ", seq_rm " + std::string(to_string(code)) +
                             "/" + std::to_string(res));
      return;
    }
    if (!valid) {
      if (code != errc::invalid_arg) {
        fail("exception", "seq_rm with an invalid id gave " + std::string(to_string(code)));
      }
      count_error(code);
      expect_unchanged(d0, "a rejected seq_rm");
      return;
    }
    if (code != errc::ok || !res) {
      fail("exception", "seq_rm failed: " + std::string(to_string(code)));
      return;
    }
    sh_.seq_rm(o.seq, o.p0, o.p1);
    ++res_.stats.seq_ops_ok;
  }

  void seq_op(const op& o) {
    const uint64_t d0 = kv_.state_digest();
    const errc pred = sh_.check_seq_op(o);
    detail::seq_op so;
    so.seq = o.seq;
    so.dst = o.dst;
    so.p0 = o.p0;
    so.p1 = o.p1;
    so.arg = o.arg;
    switch (o.k) {
      case op::kind::seq_cp:
        so.kind = detail::seq_op::cp;
        break;
      case op::kind::seq_keep:
        so.kind = detail::seq_op::keep;
        break;
      case op::kind::seq_add:
        so.kind = detail::seq_op::add;
        break;
      default:
        so.kind = detail::seq_op::div;
        break;
    }
    const errc dry = kv_.check_seq_op(so);
    expect_unchanged(d0, "check_seq_op");
    if (dry != pred) {
      fail("check_seq_op", "check_seq_op gave " + std::string(to_string(dry)) + ", model " +
                               std::string(to_string(pred)));
      return;
    }
    errc code = errc::ok;
    try {
      switch (o.k) {
        case op::kind::seq_cp:
          kv_.seq_cp(o.seq, o.dst, o.p0, o.p1);
          break;
        case op::kind::seq_keep:
          kv_.seq_keep(o.seq);
          break;
        case op::kind::seq_add:
          kv_.seq_add(o.seq, o.p0, o.p1, o.arg);
          break;
        default:
          kv_.seq_div(o.seq, o.p0, o.p1, o.arg);
          break;
      }
    } catch (const error& e) {
      code = e.code();
    }
    if (code != pred) {
      fail("exception", std::string(to_string(o.k)) + " gave " + std::string(to_string(code)) +
                            ", model " + std::string(to_string(pred)));
      return;
    }
    if (code != errc::ok) {
      count_error(code);
      expect_unchanged(d0, "a throwing sequence operation (V2)");
      return;
    }
    switch (o.k) {
      case op::kind::seq_cp:
        sh_.seq_cp(o.seq, o.dst, o.p0, o.p1);
        break;
      case op::kind::seq_keep:
        sh_.seq_keep(o.seq);
        break;
      case op::kind::seq_add:
        sh_.seq_add(o.seq, o.p0, o.p1, o.arg);
        break;
      default:
        sh_.seq_div(o.seq, o.p0, o.p1, o.arg);
        break;
    }
    ++res_.stats.seq_ops_ok;
  }

  void update(const op& o) {
    const uint64_t d0 = kv_.state_digest();
    const memory_status pred = sh_.init_update_status(o.with_fn);
    calls_.clear();
    memory_context_ptr ctx = kv_.init_update(o.with_fn ? &fn_ : nullptr, false);
    expect_unchanged(d0, "init_update");
    if (ctx->get_status() != pred) {
      fail("status", "init_update status " + std::string(to_string(ctx->get_status())) +
                         ", model " + std::string(to_string(pred)));
      return;
    }
    if (pred != memory_status::success) {
      if (ctx->apply()) {
        fail("apply",
             "an update context with status " + std::string(to_string(pred)) + " could be applied");
      }
      expect_unchanged(d0, "a failed init_update");
      return;
    }
    if (!o.apply) {
      ctx.reset();
      expect_unchanged(d0, "an unapplied update context");
      return;
    }
    if (!ctx->apply()) {
      fail("apply", "update context refused apply()");
      return;
    }
    // expected callbacks: every layer of every stream with a pending shift
    std::vector<shift_call> want;
    if (cfg_.rope) {
      for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
        if (!sh_.has_shift(s)) {
          continue;
        }
        for (const int32_t il : kv_.layer_ids()) {
          shift_call c{il, s, static_cast<int64_t>(sh_.size()), {}};
          for (uint32_t i = 0; i < sh_.size(); ++i) {
            c.delta.push_back(sh_.update_delta(s, i));
          }
          want.push_back(std::move(c));
        }
      }
    }
    bool same = want.size() == calls_.size();
    for (size_t k = 0; same && k < want.size(); ++k) {
      same = want[k].il == calls_[k].il && want[k].stream == calls_[k].stream &&
             want[k].n_cells == calls_[k].n_cells && want[k].delta == calls_[k].delta;
    }
    if (!same) {
      fail("shift_fn", "shift_fn got " + std::to_string(calls_.size()) + " calls, expected " +
                           std::to_string(want.size()) + " (or wrong layer/stream/deltas)");
      return;
    }
    sh_.apply_update();
    ++res_.stats.updates_applied;
  }

  void decode(const op& o) {
    ++res_.stats.decodes;
    const shadow_decode_plan plan = sh_.plan_decode(o);
    if (plan.split_disagrees) {
      fail("batch_validation", plan.note);
      return;
    }
    const batch_storage storage(o);
    const uint64_t d0 = kv_.state_digest();
    try {
      balloc_.init(storage.view(), &kv_, cfg_.n_seq_max, false);
    } catch (const error& e) {
      if (plan.error == errc::invalid_batch && e.code() == errc::invalid_batch) {
        ++res_.stats.invalid_batch;
        expect_unchanged(d0, "a rejected batch");
        return;
      }
      fail("batch_validation",
           std::string("batch_allocr::init threw: ") + e.what() + " (model: " + plan.note + ")");
      return;
    }
    if (plan.error == errc::invalid_batch) {
      fail("batch_validation", "batch_allocr accepted a batch the model rejects: " + plan.note);
      return;
    }
    const uint32_t n_ub = o.n_ubatch != 0 ? o.n_ubatch : cfg_.n_ubatch;
    memory_context_ptr ctx;
    try {
      ctx = kv_.init_batch(balloc_, n_ub, o.embd_all);
    } catch (const error& e) {
      if (plan.error == errc::invalid_arg && e.code() == errc::invalid_arg) {
        ++res_.stats.invalid_arg;
        expect_unchanged(d0, "a rejected init_batch");
        return;
      }
      fail("exception", std::string("init_batch threw: ") + e.what());
      return;
    }
    if (plan.error != errc::ok) {
      fail("exception", "init_batch did not throw " + std::string(to_string(plan.error)));
      return;
    }
    expect_unchanged(d0, "init_batch (V1)");
    if (!res_.ok) {
      return;
    }
    const memory_status st = ctx->get_status();
    if (st != plan.status) {
      fail("status", "init_batch status " + std::string(to_string(st)) + ", model " +
                         std::string(to_string(plan.status)) + " (" + plan.note + ")");
      return;
    }
    check_capacity(plan);
    if (!res_.ok) {
      return;
    }
    if (st != memory_status::success) {
      if (sh_.pending_shift()) {
        ++res_.stats.blocked_by_shift;
      } else {
        ++res_.stats.failed_prepare;
        bool full = true;
        for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
          full = full && sh_.used(s) == sh_.size();
        }
        res_.stats.cache_full += full ? 1U : 0U;
      }
      if (ctx->apply()) {
        fail("apply", "a failed_prepare context could be applied");
      }
      expect_unchanged(d0, "a failed init_batch (V1, P-ATOM)");
      return;
    }
    ++res_.stats.decode_ok;
    res_.stats.multi_ubatch += plan.ubatches.size() > 1 ? 1U : 0U;
    auto* kctx = dynamic_cast<kv_cache_context*>(ctx.get());
    if (kctx == nullptr) {
      fail("exception", "init_batch did not return a kv_cache_context");
      return;
    }
    const size_t n_all = plan.ubatches.size();
    const size_t n_apply = o.n_apply < 0 ? n_all : std::min(n_all, static_cast<size_t>(o.n_apply));
    if (n_apply < n_all) {
      ++res_.stats.partial_applies;
    }
    for (size_t k = 0; k < n_apply && res_.ok; ++k) {
      if (k > 0 && !ctx->next()) {
        fail("ubatch", "the context ended after " + std::to_string(k) + " ubatches, model " +
                           std::to_string(n_all));
        return;
      }
      apply_one(*kctx, plan, k);
    }
    if (res_.ok && n_apply == n_all && ctx->next()) {
      fail("ubatch",
           "the context has more ubatches than the model (" + std::to_string(n_all) + ")");
    }
  }

  void apply_one(kv_cache_context& ctx, const shadow_decode_plan& plan, size_t k) {
    const shadow_ubatch& sub = plan.ubatches[k];
    const shadow_slot& slot = plan.slots[k];
    const shadow_ubatch got = shadow_ubatch::from(ctx.get_ubatch());
    if (got != sub) {
      fail("ubatch",
           "ubatch " + std::to_string(k) + ": " + got.describe() + ", split " + sub.describe());
      return;
    }
    const kv_cache::slot_info& si = ctx.slot();
    for (size_t g = 0; g < si.idxs.size() && g < si.strm.size(); ++g) {
      std::vector<uint32_t> sorted = si.idxs[g];
      std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        fail("slot", "ubatch " + std::to_string(k) + ": a cell is handed out twice");
        return;
      }
      for (const uint32_t i : sorted) {
        const shadow_cell& c = sh_.cell(si.strm[g], i);
        bool masked = !c.empty() && cfg_.swa != swa_type::none;
        for (const seq_id_t t : c.seqs) {
          masked =
              masked && shadow_kv::swa_masked(cfg_.swa, cfg_.n_swa, c.pos, sh_.seq_pos_max(t) + 1);
        }
        if (!c.empty() && !masked) {
          fail("slot", "ubatch " + std::to_string(k) + ": cell " + std::to_string(i) +
                           " is occupied and not reusable");
          return;
        }
      }
    }
    if (si.strm != slot.strm || si.idxs != slot.idxs) {
      shadow_slot have{si.strm, si.idxs};
      fail("slot", "ubatch " + std::to_string(k) + " " + sub.describe() + " placed at " +
                       have.describe() + ", reference " + slot.describe());
      return;
    }
    // statistics of the placement (before applying)
    for (size_t g = 0; g < slot.idxs.size(); ++g) {
      const uint32_t strm = slot.strm[g];
      const auto& idx = slot.idxs[g];
      for (size_t q = 0; q < idx.size(); ++q) {
        res_.stats.swa_evictions += sh_.cell(strm, idx[q]).empty() ? 0U : 1U;
        res_.stats.ring_wraps += (q > 0 && idx[q] < idx[q - 1]) ? 1U : 0U;
      }
      res_.stats.head_restarts += idx.front() < sh_.head(strm) ? 1U : 0U;
    }
    for (const auto& s : sub.seqs) {
      res_.stats.shared_tokens += s.size() > 1 ? 1U : 0U;
    }
    if (!ctx.apply()) {
      fail("apply", "apply() of ubatch " + std::to_string(k) + " returned false");
      return;
    }
    sh_.apply_ubatch(slot, sub);
    ++res_.stats.ubatches_applied;
    try {
      kv_.check_invariants();
    } catch (const std::exception& e) {
      fail("invariants", std::string("after ubatch ") + std::to_string(k) + ": " + e.what());
      return;
    }
    if (const std::string d = diff_state(); !d.empty()) {
      fail("state", "after ubatch " + std::to_string(k) + ": " + d);
      return;
    }
    if (opt_.check_mask) {
      check_mask(ctx, sub, slot, k);
    }
    verified_ = res_.ok;
  }

  // stream maps, n_kv and the KQ mask of the applied ubatch against the model
  void check_mask(kv_cache_context& ctx, const shadow_ubatch& sub, const shadow_slot& slot,
                  size_t k) {
    const uint32_t n_kv = sh_.n_kv(slot);
    const size_t n_groups = slot.idxs.size();
    const size_t per = sub.n_tokens() / n_groups;
    for (const int32_t il : kv_.layer_ids()) {
      if (ctx.get_n_kv(il) != n_kv) {
        fail("mask", "ubatch " + std::to_string(k) + ": n_kv " + std::to_string(ctx.get_n_kv(il)) +
                         ", model " + std::to_string(n_kv));
        return;
      }
    }
    const int32_t il = kv_.layer_ids().front();
    for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
      std::vector<uint32_t> want_toks;
      std::vector<uint32_t> want_idx;
      for (size_t g = 0; g < n_groups; ++g) {
        if (slot.strm[g] != s) {
          continue;
        }
        for (size_t q = 0; q < per; ++q) {
          want_toks.push_back(static_cast<uint32_t>(g * per + q));
        }
        want_idx = slot.idxs[g];
      }
      const auto toks = ctx.stream_tokens(s);
      const auto idxs = ctx.slot_indices(s);
      if (!std::equal(toks.begin(), toks.end(), want_toks.begin(), want_toks.end()) ||
          !std::equal(idxs.begin(), idxs.end(), want_idx.begin(), want_idx.end())) {
        fail("mask", "stream " + std::to_string(s) + ": stream_tokens " + vec_str(toks) +
                         " slot_indices " + vec_str(idxs) + ", model " + vec_str(want_toks) + " " +
                         vec_str(want_idx));
        return;
      }
      if (toks.empty()) {
        continue;
      }
      for (const bool causal : {true, false}) {
        const size_t stride = static_cast<size_t>(n_kv) + 3;  // row_stride > n_kv
        std::vector<float> m(toks.size() * stride, 7.0f);
        if (!ctx.set_input_kq_mask(il, s, m.data(), stride, mask_flags{causal, false})) {
          fail("mask", "set_input_kq_mask refused stream " + std::to_string(s));
          return;
        }
        for (size_t r = 0; r < toks.size(); ++r) {
          const uint32_t t = toks[r];
          const seq_id_t seq = sub.seqs[t][0];
          const pos_t p = sub.pos[t];
          for (size_t j = 0; j < stride; ++j) {
            const float v = m[r * stride + j];
            bool good = false;
            if (j >= n_kv) {
              good = v == 7.0f;  // never written beyond n_kv
            } else if (sh_.visible(s, static_cast<uint32_t>(j), seq, p, causal)) {
              good = v == 0.0f;
            } else {
              good = std::isinf(v) && v < 0;
            }
            if (!good) {
              fail("mask", "ubatch " + std::to_string(k) + " stream " + std::to_string(s) +
                               " token " + std::to_string(t) + " (seq " + std::to_string(seq) +
                               " pos " + std::to_string(p) + ", causal " + std::to_string(causal) +
                               ") cell " + std::to_string(j) + ": mask " + std::to_string(v));
              return;
            }
          }
        }
      }
    }
  }

  // P-RING: without SWA and without the contiguity rule, a batch fails
  // exactly when some stream has fewer free cells than tokens for it
  void check_capacity(const shadow_decode_plan& plan) {
    if (cfg_.swa != swa_type::none || cfg_.require_contiguous || sh_.pending_shift() ||
        plan.ubatches.empty()) {
      return;
    }
    std::vector<uint64_t> need(sh_.n_stream(), 0);
    for (const shadow_ubatch& ub : plan.ubatches) {
      for (const auto& s : ub.seqs) {
        ++need[sh_.seq_to_stream(s[0])];
      }
    }
    bool fits = true;
    for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
      const kv_cells& c = kv_.cells(s);
      fits = fits && need[s] <= static_cast<uint64_t>(c.size() - c.get_used());
    }
    if (fits != (plan.status == memory_status::success)) {
      fail("capacity", std::string("free cells say ") + (fits ? "fits" : "full") +
                           " but init_batch says " + std::string(to_string(plan.status)));
    }
  }

  kv_case_config cfg_;
  run_options opt_;
  kv_cache kv_;
  shadow_kv sh_;
  batch_allocr balloc_;
  shift_fn fn_;
  std::vector<shift_call> calls_;
  run_result res_;
  size_t index_ = 0;
  bool verified_ = false;      // the state was compared after the last change
  bool prev_pending_ = false;  // model's pending-shift flag after the previous op
};

}  // namespace

run_result run_kv_case(const kv_case_config& cfg, std::span<const op> ops, const run_options& opt) {
  try {
    runner r(cfg, opt);
    return r.run(ops);
  } catch (const std::exception& e) {
    run_result res;
    res.ok = false;
    res.check = "exception";
    res.message = std::string("setup failed: ") + e.what();
    return res;
  }
}

}  // namespace babe::kv::testkit
