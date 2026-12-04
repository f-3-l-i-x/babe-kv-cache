// run_hybr_case: the kv_runner checks for a memory_hybrid (docs/plan.md 13.4
// P-HYB, P-ATOM, P-STATE; contracts V1-V5, L1 / L2 of section 5; H1 of
// section 9; docs/semantics.md S-75 .. S-81) against shadow_hybrid.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/composite_memory.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/shadow_hybrid.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <set>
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

std::string ids_str(const std::vector<seq_id_t>& v) {
  std::string s = "{";
  for (size_t i = 0; i < v.size(); ++i) {
    s += (i != 0 ? "," : "") + std::to_string(v[i]);
  }
  return s + "}";
}

detail::seq_op to_seq_op(const op& o) {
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
  return so;
}

class hybr_runner {
 public:
  hybr_runner(const kv_case_config& cfg, const run_options& opt)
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
  [[nodiscard]] kv_cache& attn() const { return *mem_.get_mem_attn(); }
  [[nodiscard]] memory_recurrent& recr() const { return *mem_.get_mem_recr(); }

  // ---- reporting
  void fail(const std::string& check, const std::string& msg) {
    if (!res_.ok) {
      return;
    }
    res_.ok = false;
    res_.op_index = index_;
    res_.check = check;
    std::ostringstream os;
    os << msg << "\n-- memory:\n";
    mem_.dump(os);
    os << "-- model:\n" << sh_.dump();
    res_.message = os.str();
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

  [[nodiscard]] std::vector<std::byte> payload() const {
    if (sh_.pending_shift()) {
      return {};
    }
    buffer_writer w;
    mem_.state_write(w);
    return w.take();
  }

  // ---- comparison with the model
  // The recurrent child: per sequence presence and position of its state;
  // per state its cell holds exactly the model's sequences and position,
  // distinct states use distinct cells, every other cell is empty.
  [[nodiscard]] std::string diff_recr() const {
    const memory_recurrent& r = recr();
    const shadow_recurrent& m = sh_.recr();
    const auto n_seq = static_cast<seq_id_t>(cfg_.n_seq_max);
    for (seq_id_t q = 0; q < n_seq; ++q) {
      const int32_t t = r.tail(q);
      const shadow_rec_group* g = m.group_of(q);
      if ((t >= 0) != (g != nullptr)) {
        return "seq " + std::to_string(q) + ": tail " + std::to_string(t) + ", the model " +
               (g != nullptr ? "has" : "has no") + " state";
      }
      const pos_t want = g != nullptr ? g->pos : -1;
      if (r.seq_pos_min(q) != want || r.seq_pos_max(q) != want) {
        return "seq " + std::to_string(q) + ": state at " + std::to_string(r.seq_pos_max(q)) +
               ", model " + std::to_string(want);
      }
    }
    std::set<int32_t> cells;
    for (const shadow_rec_group& g : m.groups()) {
      const int32_t c = r.tail(g.seqs.front());
      if (!cells.insert(c).second) {
        return "two states share cell " + std::to_string(c);
      }
      const memory_recurrent::cell& cell = r.cell_at(static_cast<uint32_t>(c));
      std::vector<seq_id_t> have;
      for (seq_id_t q = 0; q < n_seq; ++q) {
        if (cell.has_seq(q)) {
          have.push_back(q);
        }
      }
      if (have != g.seqs || cell.seq_count() != g.seqs.size() || cell.pos != g.pos) {
        return "cell " + std::to_string(c) + " holds " + ids_str(have) + " at " +
               std::to_string(cell.pos) + ", model " + ids_str(g.seqs) + " at " +
               std::to_string(g.pos);
      }
    }
    for (uint32_t i = 0; i < r.get_size(); ++i) {
      if (!cells.contains(static_cast<int32_t>(i)) && !r.cell_at(i).is_empty()) {
        return "cell " + std::to_string(i) + " is occupied without a state of the model";
      }
    }
    if (r.get_used() != m.used()) {
      return "used " + std::to_string(r.get_used()) + ", model " + std::to_string(m.used());
    }
    return {};
  }

  [[nodiscard]] std::string diff_state() const {
    if (std::string d = check::diff_kv_state(attn(), sh_.attn()); !d.empty()) {
      return "attention child: " + d;
    }
    if (std::string d = diff_recr(); !d.empty()) {
      return "recurrent child: " + d;
    }
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      if (mem_.seq_pos_min(q) != sh_.seq_pos_min(q) || mem_.seq_pos_max(q) != sh_.seq_pos_max(q)) {
        return "seq " + std::to_string(q) + ": composite pos [" +
               std::to_string(mem_.seq_pos_min(q)) + ", " + std::to_string(mem_.seq_pos_max(q)) +
               "], model [" + std::to_string(sh_.seq_pos_min(q)) + ", " +
               std::to_string(sh_.seq_pos_max(q)) + "]";
      }
    }
    if (mem_.get_can_shift() != shadow_hybrid::can_shift()) {
      return "get_can_shift " + std::to_string(mem_.get_can_shift());
    }
    const memory_breakdown b = mem_.get_breakdown();
    const memory_breakdown ba = attn().get_breakdown();
    const memory_breakdown br = recr().get_breakdown();
    if (b.cells_used != ba.cells_used + br.cells_used ||
        b.cells_total != ba.cells_total + br.cells_total || b.k_bytes != ba.k_bytes ||
        b.v_bytes != ba.v_bytes || b.r_bytes != br.r_bytes || b.s_bytes != br.s_bytes) {
      return "composite breakdown is not the sum of the children";
    }
    return {};
  }

  // H1 on the memory itself (independently of check_invariants): every
  // sequence ends at the same position in both children
  void check_h1(const std::string& where) {
    ++res_.stats.h1_checks;
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      const pos_t a = attn().seq_pos_max(q);
      const pos_t r = recr().seq_pos_max(q);
      if (a != r) {
        fail("h1", where + "sequence " + std::to_string(q) + " ends at " + std::to_string(a) +
                       " in the attention child and at " + std::to_string(r) +
                       " in the recurrent child");
        return;
      }
    }
  }

  // The r / s rows of row `c` of the views of every recurrent layer against `want`.
  [[nodiscard]] std::string diff_rows(int32_t c, const std::vector<float>& want,
                                      const std::function<tensor_view(int32_t, bool)>& view,
                                      const std::string& what) const {
    size_t off = 0;
    for (const int32_t il : recr().layer_ids()) {
      // the model's data holds the layers in spec order (attention layers
      // have no r / s elements)
      off = 0;
      for (int32_t j = 0; j < il; ++j) {
        off += sh_.recr().n_embd_r(j) + sh_.recr().n_embd_s(j);
      }
      for (const bool is_s : {false, true}) {
        const tensor_view v = view(il, is_s);
        const uint32_t w = is_s ? sh_.recr().n_embd_s(il) : sh_.recr().n_embd_r(il);
        if (v.data == nullptr || v.type != dtype::f32 || v.ne[0] != w || c < 0 || c >= v.ne[1]) {
          return what + ": no f32 view of layer " + std::to_string(il) + (is_s ? " s" : " r") +
                 " with row " + std::to_string(c);
        }
        const auto* row = reinterpret_cast<const float*>(v.row(c));
        for (uint32_t d = 0; d < w; ++d) {
          if (std::bit_cast<uint32_t>(row[d]) != std::bit_cast<uint32_t>(want[off + d])) {
            return what + ": layer " + std::to_string(il) + (is_s ? " s" : " r") + " element " +
                   std::to_string(d) + " of cell " + std::to_string(c) + " is " +
                   std::to_string(row[d]) + ", model " + std::to_string(want[off + d]);
          }
        }
        off += w;
      }
    }
    return {};
  }

  // Data of both children: the attention tensors and views (every attention
  // layer and stream through the composite's init_full context), the rows of
  // every recurrent state.
  void check_data(const std::string& where) {
    if (!opt_.check_data) {
      return;
    }
    ++res_.stats.data_checks;
    if (std::string d = rows_.diff_data(attn(), sh_.attn()); !d.empty()) {
      fail("data", where + "attention child: " + d);
      return;
    }
    memory_context_ptr full = mem_.init_full();
    attn_context_i* a = full->attn();
    if (a == nullptr || full->recr() == nullptr) {
      fail("data", where + "init_full context without attention or recurrent view");
      return;
    }
    const shadow_kv& m = sh_.attn();
    for (const int32_t il : attn().layer_ids()) {
      if (a->get_n_kv(il) != m.size()) {
        fail("data", where + "init_full: n_kv " + std::to_string(a->get_n_kv(il)) + " of layer " +
                         std::to_string(il));
        return;
      }
      for (uint32_t s = 0; s < m.n_stream(); ++s) {
        for (const bool is_v : {false, true}) {
          const tensor_view v = is_v ? a->get_v(il, s) : a->get_k(il, s);
          if (std::string d = rows_.diff_view(v, il, is_v, s, m.size(), m); !d.empty()) {
            fail("data", where + "init_full: " + d);
            return;
          }
        }
      }
    }
    for (const shadow_rec_group& g : sh_.recr().groups()) {
      const int32_t c = recr().tail(g.seqs.front());
      const auto view = [this](int32_t il, bool is_s) {
        return is_s ? recr().s_tensor(il) : recr().r_tensor(il);
      };
      if (std::string d = diff_rows(c, g.data, view, where + "state of " + ids_str(g.seqs));
          !d.empty()) {
        fail("data", d);
        return;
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
      return;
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
      check_h1("after " + std::string(to_string(o.k)) + ": ");
      if (!res_.ok) {
        return;
      }
    }
    check_data("after the op: ");
    if (!res_.ok) {
      return;
    }
    // V5: state_write refuses while the attention child has a pending
    // shift; otherwise state_size is exact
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

  // C3 (S-76): V3, the recurrent child decides, a refusal leaves both
  // children byte-identical (V2) and never reaches the attention child
  void seq_rm(const op& o) {
    const uint64_t d0 = mem_.state_digest();
    const uint64_t da = attn().state_digest();
    const std::vector<std::byte> p0 = payload();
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
    const pos_t state_before = o.seq >= 0 ? sh_.recr().seq_pos_max(o.seq) : -1;
    const bool pred = sh_.seq_rm(o.seq, o.p0, o.p1);
    if (code != errc::ok || res != pred) {
      fail("exception", "seq_rm gave " + std::string(to_string(code)) + "/" + std::to_string(res) +
                            ", model " + std::to_string(pred));
      return;
    }
    res_.stats.hyb_rm_neg += o.seq < 0 ? 1U : 0U;
    if (!res) {
      ++res_.stats.rec_rm_refused;
      pos_t a = o.p0 < 0 ? 0 : o.p0;
      pos_t b = o.p1 < 0 ? std::numeric_limits<pos_t>::max() : o.p1;
      if (o.seq >= 0 && state_before >= 0 && 0 < a && a <= state_before && state_before < b) {
        ++res_.stats.hyb_rm_cut_refused;  // the plan's seq_rm(0, 9, -1)
      }
      expect_unchanged(d0, "a refused seq_rm (V2)");
      if (res_.ok && attn().state_digest() != da) {
        fail("digest", "a refused seq_rm reached the attention child (C3)");
      }
      if (res_.ok && !p0.empty() && payload() != p0) {
        fail("state", "state_write after a refused seq_rm is not byte-identical (V2)");
      }
      return;
    }
    res_.stats.rec_rm_dropped +=
        o.seq >= 0 && state_before >= 0 && sh_.recr().seq_pos_max(o.seq) < 0 ? 1U : 0U;
    if (o.seq >= 0 && attn().state_digest() != da &&
        sh_.recr().seq_pos_max(o.seq) == state_before && state_before >= 0) {
      ++res_.stats.hyb_rm_attn_only;  // a prefix or middle range (context shift)
    }
    ++res_.stats.seq_ops_ok;
  }

  void seq_op(const op& o) {
    const uint64_t d0 = mem_.state_digest();
    const errc pred = sh_.check_seq_op(o);
    const errc pred_attn = sh_.attn().check_seq_op(o);
    const errc pred_recr = sh_.recr().check_seq_op(o);
    const detail::seq_op so = to_seq_op(o);
    // the dry runs of the composite and of each child
    const errc dry = mem_.check_seq_op(so);
    const errc dry_attn = attn().check_seq_op(so);
    const errc dry_recr = recr().check_seq_op(so);
    expect_unchanged(d0, "check_seq_op");
    if (dry != pred || dry_attn != pred_attn || dry_recr != pred_recr) {
      fail("check_seq_op", "check_seq_op gave " + std::string(to_string(dry)) + " (attn " +
                               std::string(to_string(dry_attn)) + ", recr " +
                               std::string(to_string(dry_recr)) + "), model " +
                               std::string(to_string(pred)) + " (attn " +
                               std::string(to_string(pred_attn)) + ", recr " +
                               std::string(to_string(pred_recr)) + ")");
      return;
    }
    // seq_keep across streams: the other sequences leave the attention child
    bool other_streams = false;
    if (o.k == op::kind::seq_keep && sh_.n_stream() > 1 && sh_.valid_seq(o.seq)) {
      for (seq_id_t t = 0; t < static_cast<seq_id_t>(cfg_.n_seq_max); ++t) {
        other_streams = other_streams || (sh_.seq_to_stream(t) != sh_.seq_to_stream(o.seq) &&
                                          sh_.attn().seq_pos_max(t) >= 0);
      }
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
      // P-ATOM: an operation that one child or H1 refuses changes no child
      res_.stats.child_only_errors += (pred_attn == errc::ok) != (pred_recr == errc::ok) ? 1U : 0U;
      res_.stats.hyb_h1_refused += pred_attn == errc::ok && pred_recr == errc::ok ? 1U : 0U;
      expect_unchanged(d0, "a throwing sequence operation (V2, P-ATOM)");
      return;
    }
    res_.stats.hyb_keep_streams += other_streams ? 1U : 0U;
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
    // expected callbacks: every attention layer of every stream with a
    // pending shift (the recurrent child has nothing to rotate)
    std::vector<shift_call> want;
    if (cfg_.rope) {
      const shadow_kv& c = sh_.attn();
      for (uint32_t s = 0; s < c.n_stream(); ++s) {
        if (!c.has_shift(s)) {
          continue;
        }
        for (const int32_t il : attn().layer_ids()) {
          shift_call call{il, s, static_cast<int64_t>(c.size()), {}};
          for (uint32_t i = 0; i < c.size(); ++i) {
            call.delta.push_back(c.update_delta(s, i));
          }
          want.push_back(std::move(call));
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

  // ---- state I/O (S-78) through the host envelope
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
            shadow_hybrid next) {
    const uint64_t d0 = mem_.state_digest();
    const uint32_t used_attn = attn().get_breakdown().cells_used;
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
      res_.stats.base_truncations += attn().get_breakdown().cells_used < used_attn ? 1U : 0U;
      // H1 right after the restore, before anything else runs
      check_h1("after a partial restore: ");
    }
  }

  void state_op(const op& o) {
    const uint32_t flags = o.partial ? state_partial_only : state_all;
    if (o.k == op::kind::checkpoint && o.restore) {
      const auto it = blobs_.find(o.arg);
      const shadow_hybrid_state* st = sh_.checkpoint(o.arg);
      if ((it == blobs_.end()) != (st == nullptr)) {
        fail("state", "checkpoint slot " + std::to_string(o.arg) + ": runner and model disagree");
        return;
      }
      if (st == nullptr) {
        return;
      }
      shadow_hybrid next = sh_;
      const errc pred = next.checkpoint_load(o.arg, o.dst);
      load(it->second, o.dst, st->partial ? state_partial_only : state_all, pred, std::move(next));
      return;
    }
    shadow_hybrid_state st;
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
    shadow_hybrid next = sh_;
    const errc pred = next.state_roundtrip(o.seq, o.dst, o.partial, o.arg);
    load(blob, o.dst, flags, pred, std::move(next));
  }

  // ---- decode
  void decode(const op& o) {
    ++res_.stats.decodes;
    const hybrid_decode_plan plan = sh_.plan_decode(o);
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
      fail("exception", std::string("init_batch threw: ") + e.what() +
                            " (model: " + (plan.note.empty() ? "ok" : plan.note) + ")");
      return;
    }
    if (plan.error != errc::ok) {
      fail("exception", "init_batch did not throw " + std::string(to_string(plan.error)) + " (" +
                            plan.note + ")");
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
    if (st != memory_status::success) {
      if (sh_.pending_shift()) {
        ++res_.stats.blocked_by_shift;
      } else {
        ++res_.stats.failed_prepare;
        res_.stats.cache_full += plan.attn_full ? 1U : 0U;
      }
      if (ctx->apply()) {
        fail("apply", "a failed_prepare context could be applied");
      }
      expect_unchanged(d0, "a failed init_batch (V1, P-ATOM)");
      if (res_.ok && !p0.empty() && payload() != p0) {
        fail("state", "state_write after a failed_prepare is not byte-identical (V1)");
      }
      return;
    }
    ++res_.stats.decode_ok;
    res_.stats.multi_ubatch += plan.ubatches.size() > 1 ? 1U : 0U;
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
    if (n_apply > 0 && !ctx->next()) {
      fail("ubatch", "the context ended after " + std::to_string(n_apply) + " ubatches, model " +
                         std::to_string(n_all));
      return;
    }
    // keep the partly applied context: it must be refused after the next
    // change (L1) or the next batch_allocr::init (L2)
    stale_ = std::move(ctx);
    stale_digest_ = mem_.state_digest();
  }

  // the attention placement against its reference slot
  bool check_slot(const kv_cache_context& c, const shadow_slot& slot, const shadow_ubatch& sub,
                  size_t k) {
    const kv_cache::slot_info& si = c.slot();
    for (size_t g = 0; g < si.idxs.size(); ++g) {
      std::vector<uint32_t> sorted = si.idxs[g];
      std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        fail("slot", "ubatch " + std::to_string(k) + ": a cell is handed out twice");
        return false;
      }
    }
    if (si.strm != slot.strm || si.idxs != slot.idxs) {
      const shadow_slot have{si.strm, si.idxs};
      fail("slot", "ubatch " + std::to_string(k) + " " + sub.describe() + " placed at " +
                       have.describe() + ", reference " + slot.describe());
      return false;
    }
    return true;
  }

  // the recurrent placement of a ubatch (B4): cells, the block of the
  // sequence sets, s_copy and the rows each set starts from
  bool check_recr_placement(recr_context_i& rc, const ubatch& ub, const rec_apply_info& info,
                            std::vector<int32_t>& set_cells, const std::string& at) {
    if (rc.n_seqs() != ub.n_seqs_unq) {
      fail("recurrent", at + "n_seqs() " + std::to_string(rc.n_seqs()) + ", ubatch n_seqs_unq " +
                            std::to_string(ub.n_seqs_unq));
      return false;
    }
    for (uint32_t u = 0; u < ub.n_seqs_unq; ++u) {
      if (rc.cell(u) != recr().tail(ub.seq_id_unq[u])) {
        fail("recurrent", at + "cell(" + std::to_string(u) + ") = " + std::to_string(rc.cell(u)) +
                              ", the state of seq " + std::to_string(ub.seq_id_unq[u]) +
                              " is in cell " + std::to_string(recr().tail(ub.seq_id_unq[u])));
        return false;
      }
    }
    const uint32_t nst = ub.n_seq_tokens;
    set_cells.assign(ub.n_seqs, -1);
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      const seq_id_t q = ub.seq_id[static_cast<size_t>(s) * nst][0];
      const auto u = static_cast<uint32_t>(ub.seq_idx[static_cast<size_t>(q)]);
      set_cells[s] = rc.cell(u);
      if (set_cells[s] != set_cells[0] + static_cast<int32_t>(s)) {
        fail("recurrent", at + "set " + std::to_string(s) + " is in cell " +
                              std::to_string(set_cells[s]) + ", not in the block after " +
                              std::to_string(set_cells[0]));
        return false;
      }
      const size_t i0 = static_cast<size_t>(s) * nst;
      res_.stats.shared_tokens += ub.n_seq_id[i0] > 1 ? nst : 0U;
      const int32_t src = rc.s_copy(u);
      if (info.fresh[s]) {
        if (src != -1) {
          fail("recurrent", at + "a new state has s_copy " + std::to_string(src) + " (not -1)");
          return false;
        }
        ++res_.stats.rec_zeroed;
      } else if (src < 0 || static_cast<uint32_t>(src) >= recr().get_size()) {
        fail("recurrent", at + "a kept or copied state has s_copy " + std::to_string(src));
        return false;
      } else if (info.copied[s]) {
        ++res_.stats.rec_copies;
      } else if (src != set_cells[s]) {
        ++res_.stats.rec_moved;
      }
      if (opt_.check_data) {
        const auto view = [&rc](int32_t il, bool is_s) {
          return is_s ? rc.get_s(il) : rc.get_r(il);
        };
        if (std::string d = diff_rows(set_cells[s], info.before[s], view,
                                      at + "set " + std::to_string(s) + " before its tokens");
            !d.empty()) {
          fail("data", d);
          return false;
        }
      }
    }
    return true;
  }

  void apply_one(composite_context& ctx, const hybrid_decode_plan& plan, size_t k) {
    const std::string at = "ubatch " + std::to_string(k) + ": ";
    const shadow_ubatch& sub = plan.ubatches[k];
    const ubatch& ub = ctx.get_ubatch();
    const shadow_ubatch got = shadow_ubatch::from(ub);
    if (got != sub) {
      fail("ubatch", at + got.describe() + ", split " + sub.describe());
      return;
    }
    const auto* ca = dynamic_cast<const kv_cache_context*>(ctx.child_context(0));
    recr_context_i* rc = ctx.recr();
    if (ca == nullptr || rc == nullptr || ctx.attn() == nullptr) {
      fail("exception", "the composite context lacks the attention or the recurrent child");
      return;
    }
    if (!check_slot(*ca, plan.attn_slots[k], sub, k)) {
      return;
    }
    if (rc->cell(0) != -1 || rc->get_r(1).data != nullptr) {
      fail("recurrent", at + "cell / get_r worked before apply()");
      return;
    }
    if (opt_.check_data) {
      std::vector<float> probe(static_cast<size_t>(rows_.n_embd()) * sub.n_tokens(), 1.0F);
      const tensor_view pv = tensor_view::contiguous(
          probe.data(), dtype::f32, {rows_.n_embd(), static_cast<int64_t>(sub.n_tokens()), 1, 1});
      if (ctx.cpy_k(0, pv) || ctx.get_k(0, 0).data != nullptr) {
        fail("data", at + "cpy / get worked before apply()");
        return;
      }
    }
    if (!ctx.apply()) {
      fail("apply", at + "apply() returned false");
      return;
    }
    const shadow_slot& placed = plan.attn_slots[k];
    for (size_t g = 0; g < placed.idxs.size(); ++g) {
      for (const uint32_t i : placed.idxs[g]) {
        res_.stats.swa_evictions += sh_.attn().cell(placed.strm[g], i).empty() ? 0U : 1U;
      }
    }
    const rec_apply_info info = sh_.apply_ubatch(plan, k);
    ++res_.stats.ubatches_applied;
    std::vector<int32_t> set_cells;
    if (!check_recr_placement(*rc, ub, info, set_cells, at)) {
      return;
    }
    // the engine: K/V rows of the attention layers, then every token folds
    // into the rows of its set's cell in the recurrent layers
    if (opt_.check_data) {
      const shadow_slot& slot = plan.attn_slots[k];
      if (std::string d = rows_.write_ubatch(ctx, attn().layer_ids(), sh_.attn(), sub, slot);
          !d.empty()) {
        fail("data", at + d);
        return;
      }
      const uint32_t n_kv = sh_.attn().n_kv(slot);
      for (const int32_t il : attn().layer_ids()) {
        for (uint32_t s = 0; s < sh_.attn().n_stream(); ++s) {
          for (const bool is_v : {false, true}) {
            const tensor_view v = is_v ? ctx.get_v(il, s) : ctx.get_k(il, s);
            if (std::string d = rows_.diff_view(v, il, is_v, s, n_kv, sh_.attn()); !d.empty()) {
              fail("data", at + d);
              return;
            }
          }
        }
      }
    }
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      for (const int32_t il : recr().layer_ids()) {
        for (const bool is_s : {false, true}) {
          const tensor_view v = is_s ? rc->get_s(il) : rc->get_r(il);
          if (v.data == nullptr) {
            fail("recurrent", at + "get_r / get_s returned no view after apply()");
            return;
          }
          auto* row = reinterpret_cast<float*>(v.row(set_cells[s]));
          const uint32_t w = is_s ? sh_.recr().n_embd_s(il) : sh_.recr().n_embd_r(il);
          for (const uint64_t pl : info.payload[s]) {
            for (uint32_t d = 0; d < w; ++d) {
              row[d] = rec_fold(row[d], pl, il, is_s, d);
            }
          }
        }
      }
    }
    try {
      mem_.check_invariants();
    } catch (const std::exception& e) {
      fail("invariants", at + e.what());
      return;
    }
    if (const std::string d = diff_state(); !d.empty()) {
      fail("state", at + d);
      return;
    }
    check_h1(at);
    if (!res_.ok) {
      return;
    }
    if (opt_.check_mask) {
      // through the composite: n_kv of every attention layer, the stream maps
      // and the mask of layer 0 (the first attention layer)
      const shadow_slot& slot = plan.attn_slots[k];
      if (std::string d = check::diff_kv_mask(ctx, 0, sh_.attn(), sub, slot, true); !d.empty()) {
        fail("mask", at + d);
        return;
      }
      for (const int32_t il : attn().layer_ids()) {
        if (ctx.get_n_kv(il) != sh_.attn().n_kv(slot)) {
          fail("mask", at + "layer " + std::to_string(il) + ": n_kv " +
                           std::to_string(ctx.get_n_kv(il)) + ", model " +
                           std::to_string(sh_.attn().n_kv(slot)));
          return;
        }
      }
    }
    if (opt_.check_data) {
      check_data(at);
    }
    verified_ = res_.ok;
  }

  kv_case_config cfg_;
  run_options opt_;
  memory_hybrid mem_;
  shadow_hybrid sh_;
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

run_result run_hybr_case(const kv_case_config& cfg, std::span<const op> ops,
                         const run_options& opt) {
  try {
    hybr_runner r(cfg, opt);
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
