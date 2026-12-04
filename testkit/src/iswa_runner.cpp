// run_iswa_case: the kv_runner checks for a kv_cache_iswa (docs/plan.md 13.4
// P-ATOM for composites, P-SWA-1, P-SWA-ATOM, P-STATE; contracts V1-V5,
// L1 / L2 of section 5; docs/semantics.md S-52 .. S-56).
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cache_iswa.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/shadow_iswa.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "kv_check.hpp"

namespace babe::kv::testkit {

namespace {

struct shift_call {
  int32_t il = 0;
  uint32_t stream = 0;
  int64_t n_cells = 0;
  std::vector<pos_t> delta;
  friend bool operator==(const shift_call&, const shift_call&) = default;
};

class iswa_runner {
 public:
  iswa_runner(const kv_case_config& cfg, const run_options& opt)
      : cfg_(cfg),
        opt_(opt),
        mem_(cfg.spec(), cfg.params()),
        sh_(cfg),
        spec_(cfg.spec()),
        params_(cfg.params()),
        rows_(cfg) {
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
        after_op(ops[i]);
      }
    }
    return std::move(res_);
  }

 private:
  [[nodiscard]] kv_cache& base() const { return *mem_.get_base(); }
  [[nodiscard]] kv_cache& swa() const { return *mem_.get_swa(); }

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
    mem_.dump(os);
    os << "-- model:\n" << sh_.dump();
    res_.message = os.str();
  }

  // ---- comparison of both children and the composite with the model
  std::string diff_state() const {
    if (std::string d = check::diff_kv_state(base(), sh_.base()); !d.empty()) {
      return "base child: " + d;
    }
    if (std::string d = check::diff_kv_state(swa(), sh_.swa()); !d.empty()) {
      return "swa child: " + d;
    }
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      if (mem_.seq_pos_min(q) != sh_.seq_pos_min(q) || mem_.seq_pos_max(q) != sh_.seq_pos_max(q)) {
        return "seq " + std::to_string(q) + ": composite pos [" +
               std::to_string(mem_.seq_pos_min(q)) + ", " + std::to_string(mem_.seq_pos_max(q)) +
               "], model [" + std::to_string(sh_.seq_pos_min(q)) + ", " +
               std::to_string(sh_.seq_pos_max(q)) + "]";
      }
    }
    if (mem_.get_can_shift() != sh_.can_shift()) {
      return "get_can_shift " + std::to_string(mem_.get_can_shift()) + ", model " +
             std::to_string(sh_.can_shift());
    }
    const memory_breakdown b = mem_.get_breakdown();
    const memory_breakdown bb = base().get_breakdown();
    const memory_breakdown bs = swa().get_breakdown();
    if (b.cells_used != bb.cells_used + bs.cells_used ||
        b.cells_total != bb.cells_total + bs.cells_total || b.k_bytes != bb.k_bytes + bs.k_bytes ||
        b.v_bytes != bb.v_bytes + bs.v_bytes) {
      return "composite breakdown is not the sum of the children";
    }
    return {};
  }

  void expect_unchanged(uint64_t d0, const char* what) {
    if (mem_.state_digest() != d0) {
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

  // Data of both children: tensors, and every layer and stream through the
  // composite's init_full context (n_kv = the size of the layer's child).
  void check_data(const std::string& where) {
    if (!opt_.check_data) {
      return;
    }
    ++res_.stats.data_checks;
    if (std::string d = rows_.diff_data(base(), sh_.base()); !d.empty()) {
      fail("data", where + "base child: " + d);
      return;
    }
    if (std::string d = rows_.diff_data(swa(), sh_.swa()); !d.empty()) {
      fail("data", where + "swa child: " + d);
      return;
    }
    memory_context_ptr full = mem_.init_full();
    attn_context_i* a = full->attn();
    if (a == nullptr) {
      fail("data", where + "init_full context without attention view");
      return;
    }
    for (int32_t il = 0; il < static_cast<int32_t>(cfg_.n_layer); ++il) {
      const shadow_kv& c = sh_.child_of(il);
      if (a->get_n_kv(il) != c.size()) {
        fail("data", where + "init_full: n_kv " + std::to_string(a->get_n_kv(il)) + " of layer " +
                         std::to_string(il));
        return;
      }
      for (uint32_t s = 0; s < c.n_stream(); ++s) {
        for (const bool is_v : {false, true}) {
          const tensor_view v = is_v ? a->get_v(il, s) : a->get_k(il, s);
          if (std::string d = rows_.diff_view(v, il, is_v, s, c.size(), c); !d.empty()) {
            fail("data", where + "init_full: " + d);
            return;
          }
        }
      }
    }
  }

  // L1: a context kept from a partially applied decode must be refused once
  // the memory changed (any child)
  void check_stale(const char* what, bool force) {
    if (!stale_) {
      return;
    }
    const uint64_t d = mem_.state_digest();
    if (!force && d == stale_digest_) {
      return;  // nothing changed: the context may still be used
    }
    if (stale_->apply()) {
      fail("stale_context", std::string("a context was applied after ") + what);
      return;
    }
    expect_unchanged(d, "apply() of a stale context");
    ++res_.stats.stale_refused;
    stale_.reset();
  }

  void after_op(const op& o) {
    check_stale(to_string(o.k), false);
    if (!res_.ok) {
      return;
    }
    if (!verified_) {
      try {
        mem_.check_invariants();
      } catch (const std::exception& e) {
        fail("invariants", e.what());
        return;
      }
      if (const std::string d = diff_state(); !d.empty()) {
        fail("state", d);
        return;
      }
    }
    check_data("after the op: ");
    if (!res_.ok) {
      return;
    }
    // V5 for the composite: state_write refuses while any child has a
    // pending shift; otherwise state_size is exact
    const bool pending = sh_.pending_shift();
    const bool changed = pending != prev_pending_;
    prev_pending_ = pending;
    if (pending && !changed && index_ % 8 != 0) {
      return;
    }
    buffer_writer w;
    errc code = errc::ok;
    try {
      mem_.state_write(w);
    } catch (const error& e) {
      code = e.code();
    }
    if (pending != (code == errc::pending_update) || (!pending && code != errc::ok)) {
      fail("pending_shift", std::string("state_write gave ") + std::string(to_string(code)) +
                                " with a pending shift = " + (pending ? "yes" : "no"));
      return;
    }
    if (code == errc::pending_update && w.n_bytes() != 0) {
      fail("pending_shift", "a refused state_write wrote bytes");
      return;
    }
    if (code == errc::ok && mem_.state_size() != w.n_bytes()) {
      fail("state", "state_size " + std::to_string(mem_.state_size()) +
                        " != " + std::to_string(w.n_bytes()) + " bytes written");
    }
  }

  [[nodiscard]] std::vector<std::byte> payload() const {
    if (sh_.pending_shift()) {
      return {};
    }
    buffer_writer w;
    mem_.state_write(w);
    return w.take();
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
        mem_.clear(o.data);
        sh_.clear(o.data);
        return;
      case op::kind::state_rt:
      case op::kind::checkpoint:
        state_op(o);
        return;
    }
  }

  void seq_rm(const op& o) {
    const uint64_t d0 = mem_.state_digest();
    errc can_code = errc::ok;
    bool can = false;
    try {
      can = mem_.can_seq_rm(o.seq, o.p0, o.p1);
    } catch (const error& e) {
      can_code = e.code();
    }
    expect_unchanged(d0, "can_seq_rm");
    errc code = errc::ok;
    bool res = false;
    try {
      res = mem_.seq_rm(o.seq, o.p0, o.p1);
    } catch (const error& e) {
      code = e.code();
    }
    if (can_code != code || (code == errc::ok && can != res)) {
      fail("can_seq_rm", "can_seq_rm " + std::string(to_string(can_code)) + "/" +
                             std::to_string(can) + ", seq_rm " + std::string(to_string(code)) +
                             "/" + std::to_string(res));
      return;
    }
    const errc pred = sh_.seq_rm(o.seq, o.p0, o.p1);
    if (code != pred || (code == errc::ok && !res)) {
      fail("exception", "seq_rm gave " + std::string(to_string(code)) + "/" + std::to_string(res) +
                            ", model " + std::string(to_string(pred)));
      return;
    }
    if (code != errc::ok) {
      count_error(code);
      expect_unchanged(d0, "a rejected seq_rm");
      return;
    }
    ++res_.stats.seq_ops_ok;
  }

  void seq_op(const op& o) {
    const uint64_t d0 = mem_.state_digest();
    const errc pred = sh_.check_seq_op(o);
    const errc pred_base = sh_.base().check_seq_op(o);
    const errc pred_swa = sh_.swa().check_seq_op(o);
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
    // the dry runs of the composite and of each child
    const errc dry = mem_.check_seq_op(so);
    const errc dry_base = base().check_seq_op(so);
    const errc dry_swa = swa().check_seq_op(so);
    expect_unchanged(d0, "check_seq_op");
    if (dry != pred || dry_base != pred_base || dry_swa != pred_swa) {
      fail("check_seq_op", "check_seq_op gave " + std::string(to_string(dry)) + " (base " +
                               std::string(to_string(dry_base)) + ", swa " +
                               std::string(to_string(dry_swa)) + "), model " +
                               std::string(to_string(pred)) + " (base " +
                               std::string(to_string(pred_base)) + ", swa " +
                               std::string(to_string(pred_swa)) + ")");
      return;
    }
    errc code = errc::ok;
    try {
      switch (o.k) {
        case op::kind::seq_cp:
          mem_.seq_cp(o.seq, o.dst, o.p0, o.p1);
          break;
        case op::kind::seq_keep:
          mem_.seq_keep(o.seq);
          break;
        case op::kind::seq_add:
          mem_.seq_add(o.seq, o.p0, o.p1, o.arg);
          break;
        default:
          mem_.seq_div(o.seq, o.p0, o.p1, o.arg);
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
    if (code == errc::ok && o.k == op::kind::seq_cp && o.seq != o.dst &&
        sh_.seq_to_stream(o.seq) != sh_.seq_to_stream(o.dst)) {
      ++res_.stats.stream_copies;
    }
    apply_to_model(sh_, o);
    if (code != errc::ok) {
      count_error(code);
      // P-ATOM: an operation that one child refuses changes no child
      res_.stats.child_only_errors += (pred_base == errc::ok) != (pred_swa == errc::ok) ? 1U : 0U;
      expect_unchanged(d0, "a throwing sequence operation (V2, P-ATOM)");
      return;
    }
    ++res_.stats.seq_ops_ok;
  }

  void update(const op& o) {
    const uint64_t d0 = mem_.state_digest();
    const memory_status pred = sh_.init_update_status(o.with_fn);
    calls_.clear();
    memory_context_ptr ctx = mem_.init_update(o.with_fn ? &fn_ : nullptr, false);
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
    // expected callbacks: per child (base first) every layer of every stream
    // with a pending shift
    std::vector<shift_call> want;
    if (cfg_.rope) {
      for (const bool swa_child : {false, true}) {
        const shadow_kv& c = swa_child ? sh_.swa() : sh_.base();
        const kv_cache& k = swa_child ? swa() : base();
        for (uint32_t s = 0; s < c.n_stream(); ++s) {
          if (!c.has_shift(s)) {
            continue;
          }
          for (const int32_t il : k.layer_ids()) {
            shift_call call{il, s, static_cast<int64_t>(c.size()), {}};
            for (uint32_t i = 0; i < c.size(); ++i) {
              call.delta.push_back(c.update_delta(s, i));
            }
            want.push_back(std::move(call));
          }
        }
      }
    }
    if (want != calls_) {
      fail("shift_fn", "shift_fn got " + std::to_string(calls_.size()) + " calls, expected " +
                           std::to_string(want.size()) + " (or wrong layer/stream/deltas)");
      return;
    }
    sh_.apply_update();
    ++res_.stats.updates_applied;
  }

  // ---- state I/O (S-55) through the host envelope
  errc save(seq_id_t seq, uint32_t flags, std::vector<std::byte>& blob) {
    const uint64_t d0 = mem_.state_digest();
    buffer_writer w;
    errc code = errc::ok;
    try {
      save_state(mem_, spec_, params_, w, seq, flags);
    } catch (const error& e) {
      code = e.code();
    }
    expect_unchanged(d0, "save_state");
    if (code != errc::ok) {
      if (w.n_bytes() != 0) {
        fail("state", "a refused save_state wrote " + std::to_string(w.n_bytes()) + " bytes");
      }
      return code;
    }
    blob = w.take();
    const size_t want = saved_state_size(mem_, spec_, params_, seq, flags);
    if (blob.size() != want) {
      fail("state", "save_state wrote " + std::to_string(blob.size()) +
                        " bytes, saved_state_size says " + std::to_string(want));
    }
    ++res_.stats.state_saves;
    return code;
  }

  void load(const std::vector<std::byte>& blob, seq_id_t dst, uint32_t flags, errc pred,
            shadow_iswa next) {
    const uint64_t d0 = mem_.state_digest();
    const uint32_t used_base = base().get_breakdown().cells_used;
    buffer_reader r(blob);
    errc code = errc::ok;
    try {
      load_state(mem_, spec_, params_, r, dst, flags);
    } catch (const error& e) {
      code = e.code();
    }
    if (code != pred) {
      fail("state", "load_state gave " + std::string(to_string(code)) + ", model " +
                        std::string(to_string(pred)));
      return;
    }
    if (code != errc::ok) {
      count_error(code);
      ++res_.stats.state_load_errors;
      expect_unchanged(d0, "a refused load_state (both children)");
      return;
    }
    if (r.n_remaining() != 0) {
      fail("state", "load_state left " + std::to_string(r.n_remaining()) + " bytes unread");
      return;
    }
    sh_ = std::move(next);
    ++res_.stats.state_loads;
    if ((flags & state_partial_only) != 0) {
      ++res_.stats.partial_reads;
      res_.stats.base_truncations += base().get_breakdown().cells_used < used_base ? 1U : 0U;
    }
  }

  void state_op(const op& o) {
    const uint32_t flags = o.partial ? state_partial_only : state_all;
    if (o.k == op::kind::checkpoint && o.restore) {
      const auto it = blobs_.find(o.arg);
      const shadow_iswa_state* st = sh_.checkpoint(o.arg);
      if ((it == blobs_.end()) != (st == nullptr)) {
        fail("state", "checkpoint slot " + std::to_string(o.arg) + ": runner and model disagree");
        return;
      }
      if (st == nullptr) {
        return;
      }
      shadow_iswa next = sh_;
      const errc pred = next.checkpoint_load(o.arg, o.dst);
      load(it->second, o.dst, st->partial ? state_partial_only : state_all, pred, std::move(next));
      return;
    }
    shadow_iswa_state st;
    const errc pred_save = sh_.save_state(o.seq, o.partial, st);
    std::vector<std::byte> blob;
    const errc code = save(o.seq, flags, blob);
    if (!res_.ok) {
      return;
    }
    if (code != pred_save) {
      fail("state", "save_state gave " + std::string(to_string(code)) + ", model " +
                        std::string(to_string(pred_save)));
      return;
    }
    if (code != errc::ok) {
      count_error(code);
      return;
    }
    if (o.k == op::kind::checkpoint) {
      blobs_[o.arg] = std::move(blob);
      static_cast<void>(sh_.checkpoint_save(o.arg, o.seq, o.partial));
      return;
    }
    if (o.arg == 1) {
      blob.pop_back();
    } else if (o.arg == 2) {
      blob.back() ^= std::byte{0x10};
    }
    shadow_iswa next = sh_;
    const errc pred = next.state_roundtrip(o.seq, o.dst, o.partial, o.arg);
    load(blob, o.dst, flags, pred, std::move(next));
  }

  // ---- decode
  void decode(const op& o) {
    ++res_.stats.decodes;
    const iswa_decode_plan plan = sh_.plan_decode(o);
    const batch_storage storage(o);
    const uint64_t d0 = mem_.state_digest();
    const std::vector<std::byte> p0 = payload();
    try {
      balloc_.init(storage.view(), &mem_, cfg_.n_seq_max, false);
    } catch (const error& e) {
      check_stale("batch_allocr::init", true);  // L2 (init clears the allocator)
      if (plan.error == errc::invalid_batch && !plan.from_init_batch &&
          e.code() == errc::invalid_batch) {
        ++res_.stats.invalid_batch;
        expect_unchanged(d0, "a rejected batch");
        return;
      }
      fail("batch_validation",
           std::string("batch_allocr::init threw: ") + e.what() + " (model: " + plan.note + ")");
      return;
    }
    check_stale("batch_allocr::init", true);  // L2: the ubatches of the context are gone
    if (!res_.ok) {
      return;
    }
    if (plan.error == errc::invalid_batch && !plan.from_init_batch) {
      fail("batch_validation", "batch_allocr accepted a batch the model rejects: " + plan.note);
      return;
    }
    const uint32_t n_ub = o.n_ubatch != 0 ? o.n_ubatch : cfg_.n_ubatch;
    memory_context_ptr ctx;
    try {
      ctx = mem_.init_batch(balloc_, n_ub, o.embd_all);
    } catch (const error& e) {
      if ((plan.error == errc::invalid_arg || plan.from_init_batch) && e.code() == plan.error) {
        ++(plan.error == errc::invalid_arg ? res_.stats.invalid_arg : res_.stats.invalid_batch);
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
    // V1 / P-SWA-ATOM: preparing (also with SWA reuse and scattered slots)
    // changes nothing
    expect_unchanged(d0, "init_batch (V1, P-SWA-ATOM)");
    if (!res_.ok) {
      return;
    }
    const memory_status st = ctx->get_status();
    if (st != plan.status) {
      fail("status", "init_batch status " + std::string(to_string(st)) + ", model " +
                         std::string(to_string(plan.status)) + " (" + plan.note + ")");
      return;
    }
    if (st != memory_status::success) {
      if (sh_.pending_shift()) {
        ++res_.stats.blocked_by_shift;
      } else {
        ++res_.stats.failed_prepare;
      }
      if (ctx->apply()) {
        fail("apply", "a failed_prepare context could be applied");
      }
      expect_unchanged(d0, "a failed init_batch (V1, P-ATOM)");
      if (res_.ok && payload() != p0) {
        fail("state", "state_write after a failed_prepare is not byte-identical (V1)");
      }
      return;
    }
    ++res_.stats.decode_ok;
    res_.stats.multi_ubatch += plan.ubatches.size() > 1 ? 1U : 0U;
    res_.stats.attempt1_decodes += cfg_.unified && plan.attempt == 1 ? 1U : 0U;
    auto* cctx = dynamic_cast<composite_context*>(ctx.get());
    if (cctx == nullptr || cctx->n_children() != 2) {
      fail("exception", "init_batch did not return a composite context with two children");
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
      apply_one(*cctx, plan, k);
    }
    if (!res_.ok) {
      return;
    }
    if (n_apply == n_all) {
      if (ctx->next()) {
        fail("ubatch",
             "the context has more ubatches than the model (" + std::to_string(n_all) + ")");
      }
      return;
    }
    // keep the partly applied context: it must be refused after the next
    // change (L1) or the next batch_allocr::init (L2)
    if (n_apply > 0 && !ctx->next()) {
      fail("ubatch", "the context ended after " + std::to_string(n_apply) + " ubatches, model " +
                         std::to_string(n_all));
      return;
    }
    stale_ = std::move(ctx);
    stale_digest_ = mem_.state_digest();
  }

  // the placement of one child against its reference slot
  bool check_slot(const kv_cache_context& c, const shadow_kv& m, const shadow_slot& slot,
                  const shadow_ubatch& sub, size_t k, const char* name) {
    const kv_cache::slot_info& si = c.slot();
    for (size_t g = 0; g < si.idxs.size() && g < si.strm.size(); ++g) {
      std::vector<uint32_t> sorted = si.idxs[g];
      std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        fail("slot",
             std::string(name) + " ubatch " + std::to_string(k) + ": a cell is handed out twice");
        return false;
      }
      // P-SWA-1: reuse never takes a cell that an owner can still see
      for (const uint32_t i : sorted) {
        const shadow_cell& cell = m.cell(si.strm[g], i);
        bool masked = !cell.empty() && m.config().swa != swa_type::none;
        for (const seq_id_t t : cell.seqs) {
          masked = masked && shadow_kv::swa_masked(m.config().swa, m.config().n_swa, cell.pos,
                                                   m.seq_pos_max(t) + 1);
        }
        if (!cell.empty() && !masked) {
          fail("slot", std::string(name) + " ubatch " + std::to_string(k) + ": cell " +
                           std::to_string(i) + " is occupied and not reusable");
          return false;
        }
      }
    }
    if (si.strm != slot.strm || si.idxs != slot.idxs) {
      const shadow_slot have{si.strm, si.idxs};
      fail("slot", std::string(name) + " ubatch " + std::to_string(k) + " " + sub.describe() +
                       " placed at " + have.describe() + ", reference " + slot.describe());
      return false;
    }
    return true;
  }

  void apply_one(composite_context& ctx, const iswa_decode_plan& plan, size_t k) {
    const shadow_ubatch& sub = plan.ubatches[k];
    const shadow_ubatch got = shadow_ubatch::from(ctx.get_ubatch());
    if (got != sub) {
      fail("ubatch", "ubatch " + std::to_string(k) + " (attempt " + std::to_string(plan.attempt) +
                         "): " + got.describe() + ", split " + sub.describe());
      return;
    }
    const auto* cb = dynamic_cast<const kv_cache_context*>(ctx.child_context(0));
    const auto* cs = dynamic_cast<const kv_cache_context*>(ctx.child_context(1));
    if (cb == nullptr || cs == nullptr) {
      fail("exception", "the children of the composite context are not kv_cache contexts");
      return;
    }
    if (!check_slot(*cb, sh_.base(), plan.base_slots[k], sub, k, "base") ||
        !check_slot(*cs, sh_.swa(), plan.swa_slots[k], sub, k, "swa")) {
      return;
    }
    const shadow_slot& ws = plan.swa_slots[k];
    for (size_t g = 0; g < ws.idxs.size(); ++g) {
      const auto& idx = ws.idxs[g];
      for (const uint32_t i : idx) {
        res_.stats.swa_evictions += sh_.swa().cell(ws.strm[g], i).empty() ? 0U : 1U;
      }
      bool scattered = false;
      for (size_t q = 1; q < idx.size(); ++q) {
        scattered = scattered || idx[q] != idx[q - 1] + 1;
      }
      res_.stats.swa_scattered += scattered ? 1U : 0U;
    }
    for (const auto& s : sub.seqs) {
      res_.stats.shared_tokens += s.size() > 1 ? 1U : 0U;
    }
    if (opt_.check_data) {
      // no write before apply()
      std::vector<float> probe(static_cast<size_t>(rows_.n_embd()) * sub.n_tokens(), 1.0F);
      const tensor_view pv = tensor_view::contiguous(
          probe.data(), dtype::f32, {rows_.n_embd(), static_cast<int64_t>(sub.n_tokens()), 1, 1});
      if (ctx.cpy_k(0, pv) || ctx.cpy_v(1, pv) || ctx.get_k(1, 0).data != nullptr) {
        fail("data", "ubatch " + std::to_string(k) + ": cpy / get worked before apply()");
        return;
      }
    }
    if (!ctx.apply()) {
      fail("apply", "apply() of ubatch " + std::to_string(k) + " returned false");
      return;
    }
    sh_.apply_ubatch(plan, k);
    ++res_.stats.ubatches_applied;
    if (opt_.check_data) {
      // through the composite context: it forwards every layer to its child
      for (const bool swa_child : {false, true}) {
        const kv_cache& c = swa_child ? swa() : base();
        const shadow_kv& m = swa_child ? sh_.swa() : sh_.base();
        const shadow_slot& slot = swa_child ? plan.swa_slots[k] : plan.base_slots[k];
        if (std::string d = rows_.write_ubatch(ctx, c.layer_ids(), m, sub, slot); !d.empty()) {
          fail("data", "ubatch " + std::to_string(k) + ": " + d);
          return;
        }
        const uint32_t n_kv = m.n_kv(slot);
        for (const int32_t il : c.layer_ids()) {
          for (uint32_t s = 0; s < m.n_stream(); ++s) {
            for (const bool is_v : {false, true}) {
              const tensor_view v = is_v ? ctx.get_v(il, s) : ctx.get_k(il, s);
              if (std::string d = rows_.diff_view(v, il, is_v, s, n_kv, m); !d.empty()) {
                fail("data", "ubatch " + std::to_string(k) + ": " + d);
                return;
              }
            }
          }
        }
      }
    }
    try {
      mem_.check_invariants();
    } catch (const std::exception& e) {
      fail("invariants", std::string("after ubatch ") + std::to_string(k) + ": " + e.what());
      return;
    }
    if (const std::string d = diff_state(); !d.empty()) {
      fail("state", "after ubatch " + std::to_string(k) + ": " + d);
      return;
    }
    if (opt_.check_mask) {
      // through the composite: the n_kv of every layer, and the stream maps
      // (those of the base child) and the masks of layer 0 (base) and
      // layer 1 (SWA)
      for (int32_t il = 0; il < static_cast<int32_t>(cfg_.n_layer); ++il) {
        const bool is_swa = il % 2 == 1;
        const shadow_slot& slot = is_swa ? plan.swa_slots[k] : plan.base_slots[k];
        const shadow_kv& m = sh_.child_of(il);
        std::string d;
        if (il <= 1) {
          d = check::diff_kv_mask(ctx, il, m, sub, slot, !is_swa);
        } else if (ctx.get_n_kv(il) != m.n_kv(slot)) {
          d = "layer " + std::to_string(il) + ": n_kv " + std::to_string(ctx.get_n_kv(il)) +
              ", model " + std::to_string(m.n_kv(slot));
        }
        if (!d.empty()) {
          fail("mask", "ubatch " + std::to_string(k) + ": " + d);
          return;
        }
      }
    }
    if (opt_.check_window) {
      check_window(plan, k);
    }
    verified_ = res_.ok;
  }

  // P-SWA-1: what the SWA layers see is what a full cache with the window
  // would show (the base child's visible positions filtered by the window)
  void check_window(const iswa_decode_plan& plan, size_t k) {
    const shadow_ubatch& sub = plan.ubatches[k];
    const shadow_kv& b = sh_.base();
    const shadow_kv& w = sh_.swa();
    for (uint32_t t = 0; t < sub.n_tokens(); ++t) {
      const seq_id_t seq = sub.seqs[t][0];
      const pos_t p = sub.pos[t];
      const uint32_t s = b.seq_to_stream(seq);
      std::vector<pos_t> want;
      std::vector<pos_t> have;
      for (uint32_t i = 0; i < b.size(); ++i) {
        if (b.visible(s, i, seq, p, true) &&
            !shadow_kv::swa_masked(cfg_.swa, cfg_.n_swa, b.cell(s, i).pos, p)) {
          want.push_back(b.cell(s, i).pos);
        }
      }
      for (uint32_t i = 0; i < w.size(); ++i) {
        if (w.visible(s, i, seq, p, true)) {
          have.push_back(w.cell(s, i).pos);
        }
      }
      std::sort(want.begin(), want.end());
      std::sort(have.begin(), have.end());
      if (want != have) {
        fail("window", "ubatch " + std::to_string(k) + " token " + std::to_string(t) + " (seq " +
                           std::to_string(seq) + " pos " + std::to_string(p) +
                           "): the SWA layers see " + std::to_string(have.size()) +
                           " positions, a full cache with the window " +
                           std::to_string(want.size()));
        return;
      }
      ++res_.stats.window_checks;
    }
  }

  kv_case_config cfg_;
  run_options opt_;
  kv_cache_iswa mem_;
  shadow_iswa sh_;
  model_memory_spec spec_;
  memory_params params_;
  check::kv_rows rows_;
  std::map<int32_t, std::vector<std::byte>> blobs_;
  batch_allocr balloc_;
  shift_fn fn_;
  std::vector<shift_call> calls_;
  memory_context_ptr stale_;  // a partly applied batch context (L1 / L2)
  uint64_t stale_digest_ = 0;
  run_result res_;
  size_t index_ = 0;
  bool verified_ = false;
  bool prev_pending_ = false;
};

}  // namespace

run_result run_iswa_case(const kv_case_config& cfg, std::span<const op> ops,
                         const run_options& opt) {
  try {
    iswa_runner r(cfg, opt);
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
