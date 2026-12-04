// run_recr_case: the kv_runner checks for a memory_recurrent (docs/plan.md
// 13.4 P-REC, P-ATOM, P-STATE; contracts V1-V5, L1 / L2 of section 5;
// docs/semantics.md S-07, S-64 .. S-67) against shadow_recurrent.
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/memory_recurrent.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/shadow_recurrent.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

namespace {

std::string ids_str(const std::vector<seq_id_t>& v) {
  std::string s = "{";
  for (size_t i = 0; i < v.size(); ++i) {
    s += (i != 0 ? "," : "") + std::to_string(v[i]);
  }
  return s + "}";
}

class recr_runner {
 public:
  recr_runner(const kv_case_config& cfg, const run_options& opt)
      : cfg_(cfg),
        opt_(opt),
        mem_(cfg.spec(), cfg.params()),
        sh_(cfg),
        spec_(cfg.spec()),
        params_(cfg.params()) {
    sh_.set_fault(opt.fault);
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
    buffer_writer w;
    mem_.state_write(w);
    return w.take();
  }

  // ---- comparison with the model
  // Per sequence: presence and position of its state; per state: its cell
  // holds exactly the model's sequences and position, distinct states use
  // distinct cells, and every other cell is empty.
  [[nodiscard]] std::string diff_state() const {
    const auto n_seq = static_cast<seq_id_t>(cfg_.n_seq_max);
    for (seq_id_t q = 0; q < n_seq; ++q) {
      const int32_t t = mem_.tail(q);
      const shadow_rec_group* g = sh_.group_of(q);
      if ((t >= 0) != (g != nullptr)) {
        return "seq " + std::to_string(q) + ": tail " + std::to_string(t) + ", the model " +
               (g != nullptr ? "has" : "has no") + " state";
      }
      const pos_t want = g != nullptr ? g->pos : -1;
      if (mem_.seq_pos_min(q) != want || mem_.seq_pos_max(q) != want) {
        return "seq " + std::to_string(q) + ": pos [" + std::to_string(mem_.seq_pos_min(q)) + ", " +
               std::to_string(mem_.seq_pos_max(q)) + "], model " + std::to_string(want);
      }
    }
    std::set<int32_t> cells;
    for (const shadow_rec_group& g : sh_.groups()) {
      const int32_t c = mem_.tail(g.seqs.front());
      if (!cells.insert(c).second) {
        return "two states share cell " + std::to_string(c);
      }
      const memory_recurrent::cell& cell = mem_.cell_at(static_cast<uint32_t>(c));
      std::vector<seq_id_t> have;
      for (seq_id_t q = 0; q < n_seq; ++q) {
        if (cell.has_seq(q)) {
          have.push_back(q);
        }
      }
      if (have != g.seqs || cell.seq_count() != g.seqs.size()) {
        return "cell " + std::to_string(c) + " holds " + ids_str(have) + ", model " +
               ids_str(g.seqs);
      }
      if (cell.pos != g.pos) {
        return "cell " + std::to_string(c) + " at pos " + std::to_string(cell.pos) + ", model " +
               std::to_string(g.pos);
      }
    }
    for (uint32_t i = 0; i < mem_.get_size(); ++i) {
      if (!cells.contains(static_cast<int32_t>(i)) && !mem_.cell_at(i).is_empty()) {
        return "cell " + std::to_string(i) + " is occupied without a state of the model";
      }
    }
    if (mem_.get_used() != sh_.used() || mem_.get_breakdown().cells_used != sh_.used()) {
      return "used " + std::to_string(mem_.get_used()) + ", model " + std::to_string(sh_.used());
    }
    return {};
  }

  // The r / s rows of row `c` of the views of every layer against `want`.
  [[nodiscard]] std::string diff_rows(int32_t c, const std::vector<float>& want,
                                      const std::function<tensor_view(int32_t, bool)>& view,
                                      const std::string& what) const {
    size_t off = 0;
    for (const int32_t il : mem_.layer_ids()) {
      for (const bool is_s : {false, true}) {
        const tensor_view v = view(il, is_s);
        const uint32_t w = is_s ? sh_.n_embd_s(il) : sh_.n_embd_r(il);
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

  void check_data(const std::string& where) {
    if (!opt_.check_data) {
      return;
    }
    ++res_.stats.data_checks;
    for (const shadow_rec_group& g : sh_.groups()) {
      const int32_t c = mem_.tail(g.seqs.front());
      const auto view = [this](int32_t il, bool is_s) {
        return is_s ? mem_.s_tensor(il) : mem_.r_tensor(il);
      };
      if (std::string d = diff_rows(c, g.data, view, where + "state of " + ids_str(g.seqs));
          !d.empty()) {
        fail("data", d);
        return;
      }
    }
  }

  // L1: a context kept from a partially applied decode must be refused once
  // the memory changed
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
    }
    check_data("after the op: ");
    if (!res_.ok) {
      return;
    }
    // V5: nothing is ever pending, state_write always works, state_size is exact
    buffer_writer w;
    errc code = errc::ok;
    try {
      mem_.state_write(w);
    } catch (const error& e) {
      code = e.code();
    }
    if (code != errc::ok) {
      fail("pending_shift", "state_write gave " + std::string(to_string(code)));
      return;
    }
    if (mem_.state_size() != w.n_bytes()) {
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
        update();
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

  // the seq_rm matrix (S-07, S-66): V3, the verified rule, and a refusal
  // leaves the state byte-identical (V2)
  void seq_rm(const op& o) {
    const uint64_t d0 = mem_.state_digest();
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
    const uint32_t used0 = sh_.used();
    const bool pred = sh_.seq_rm(o.seq, o.p0, o.p1);
    if (code != errc::ok || res != pred) {
      fail("exception", "seq_rm gave " + std::string(to_string(code)) + "/" + std::to_string(res) +
                            ", model " + std::to_string(pred));
      return;
    }
    if (!res) {
      ++res_.stats.rec_rm_refused;
      expect_unchanged(d0, "a refused seq_rm (V2)");
      if (res_.ok && payload() != p0) {
        fail("state", "state_write after a refused seq_rm is not byte-identical (V2)");
      }
      return;
    }
    res_.stats.rec_rm_dropped += sh_.used() < used0 ? 1U : 0U;
    ++res_.stats.seq_ops_ok;
  }

  void seq_op(const op& o) {
    const uint64_t d0 = mem_.state_digest();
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
    // the dry run (composite atomicity, S-52)
    const errc dry = mem_.check_seq_op(so);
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
    apply_to_model(sh_, o);
    if (code != errc::ok) {
      count_error(code);
      expect_unchanged(d0, "a throwing sequence operation (V2, P-ATOM)");
      return;
    }
    ++res_.stats.seq_ops_ok;
  }

  // nothing is pending: no_update, whose apply() returns false (B9, S-64)
  void update() {
    const uint64_t d0 = mem_.state_digest();
    memory_context_ptr ctx = mem_.init_update(nullptr, false);
    if (ctx->get_status() != memory_status::no_update) {
      fail("status", "init_update status " + std::string(to_string(ctx->get_status())) +
                         ", expected no_update");
      return;
    }
    if (ctx->apply()) {
      fail("apply", "a no_update context could be applied");
    }
    expect_unchanged(d0, "init_update");
  }

  // ---- state I/O through the host envelope (S-67)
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
    // state_partial_only is the full state (B11)
    if (res_.ok && (flags & state_partial_only) != 0) {
      buffer_writer a;
      buffer_writer b;
      mem_.state_write(a, seq, state_partial_only);
      mem_.state_write(b, seq, state_all);
      if (a.data() != b.data()) {
        fail("state", "state_partial_only differs from the full state");
      }
    }
    ++res_.stats.state_saves;
    return code;
  }

  void load(const std::vector<std::byte>& blob, seq_id_t dst, uint32_t flags, errc pred,
            shadow_recurrent next) {
    const uint64_t d0 = mem_.state_digest();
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
      expect_unchanged(d0, "a refused load_state (S-44)");
      return;
    }
    if (r.n_remaining() != 0) {
      fail("state", "load_state left " + std::to_string(r.n_remaining()) + " bytes unread");
      return;
    }
    sh_ = std::move(next);
    ++res_.stats.state_loads;
    res_.stats.partial_reads += (flags & state_partial_only) != 0 ? 1U : 0U;
  }

  void state_op(const op& o) {
    const uint32_t flags = o.partial ? state_partial_only : state_all;
    if (o.k == op::kind::checkpoint && o.restore) {
      const auto it = blobs_.find(o.arg);
      const shadow_rec_state* st = sh_.checkpoint(o.arg);
      if ((it == blobs_.end()) != (st == nullptr)) {
        fail("state", "checkpoint slot " + std::to_string(o.arg) + ": runner and model disagree");
        return;
      }
      if (st == nullptr) {
        return;
      }
      shadow_recurrent next = sh_;
      const errc pred = next.checkpoint_load(o.arg, o.dst);
      load(it->second, o.dst, st->partial ? state_partial_only : state_all, pred, std::move(next));
      return;
    }
    shadow_rec_state st;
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
    shadow_recurrent next = sh_;
    const errc pred = next.state_roundtrip(o.seq, o.dst, o.partial, o.arg);
    load(blob, o.dst, flags, pred, std::move(next));
  }

  // ---- decode
  void decode(const op& o) {
    ++res_.stats.decodes;
    const rec_decode_plan plan = sh_.plan_decode(o);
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
      ++res_.stats.failed_prepare;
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
      apply_one(*ctx, plan.ubatches[k], k);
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

  void apply_one(memory_context_i& ctx, const shadow_ubatch& sub, size_t k) {
    const std::string at = "ubatch " + std::to_string(k) + ": ";
    const ubatch& ub = ctx.get_ubatch();
    const shadow_ubatch got = shadow_ubatch::from(ub);
    if (got != sub) {
      fail("ubatch", at + got.describe() + ", split " + sub.describe());
      return;
    }
    recr_context_i* rc = ctx.recr();
    if (rc == nullptr || ctx.attn() != nullptr) {
      fail("recurrent", at + "the context has no recurrent view (or an attention view)");
      return;
    }
    // no cell and no data view before apply()
    if (rc->cell(0) != -1 || rc->get_r(0).data != nullptr || rc->get_s(0).data != nullptr) {
      fail("recurrent", at + "cell / get_r / get_s worked before apply()");
      return;
    }
    if (!ctx.apply()) {
      fail("apply", at + "apply() returned false");
      return;
    }
    const rec_apply_info info = sh_.apply_ubatch(sub);
    ++res_.stats.ubatches_applied;
    if (rc->n_seqs() != ub.n_seqs_unq) {
      fail("recurrent", at + "n_seqs() " + std::to_string(rc->n_seqs()) + ", ubatch n_seqs_unq " +
                            std::to_string(ub.n_seqs_unq));
      return;
    }
    // every unique sequence: its cell is its state's cell
    for (uint32_t u = 0; u < ub.n_seqs_unq; ++u) {
      if (rc->cell(u) != mem_.tail(ub.seq_id_unq[u])) {
        fail("recurrent", at + "cell(" + std::to_string(u) + ") = " + std::to_string(rc->cell(u)) +
                              ", the state of seq " + std::to_string(ub.seq_id_unq[u]) +
                              " is in cell " + std::to_string(mem_.tail(ub.seq_id_unq[u])));
        return;
      }
    }
    if (rc->cell(ub.n_seqs_unq) != -1 || rc->s_copy(ub.n_seqs_unq) != -1) {
      fail("recurrent", at + "cell / s_copy of an index past n_seqs()");
      return;
    }
    const uint32_t nst = ub.n_seq_tokens;
    std::vector<int32_t> set_cells(ub.n_seqs);
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      const seq_id_t q = ub.seq_id[static_cast<size_t>(s) * nst][0];
      const auto u = static_cast<uint32_t>(ub.seq_idx[static_cast<size_t>(q)]);
      set_cells[s] = rc->cell(u);
      // the reorder of B4: the sets occupy one block in ubatch order
      if (set_cells[s] != set_cells[0] + static_cast<int32_t>(s)) {
        fail("recurrent", at + "set " + std::to_string(s) + " is in cell " +
                              std::to_string(set_cells[s]) + ", not in the block after " +
                              std::to_string(set_cells[0]));
        return;
      }
      const size_t i0 = static_cast<size_t>(s) * nst;
      for (int32_t j = 0; j < ub.n_seq_id[i0]; ++j) {
        const seq_id_t o = ub.seq_id[i0][j];
        if (rc->cell(static_cast<uint32_t>(ub.seq_idx[static_cast<size_t>(o)])) != set_cells[s]) {
          fail("recurrent", at + "the sequences of a shared token are in different cells");
          return;
        }
      }
      res_.stats.shared_tokens += ub.n_seq_id[i0] > 1 ? nst : 0U;
      // where the state came from (s_copy) and what apply() wrote there
      const int32_t src = rc->s_copy(u);
      if (info.fresh[s]) {
        if (src != -1) {
          fail("recurrent", at + "a new state has s_copy " + std::to_string(src) + " (not -1)");
          return;
        }
        ++res_.stats.rec_zeroed;
      } else if (src < 0 || static_cast<uint32_t>(src) >= mem_.get_size()) {
        fail("recurrent", at + "a kept or copied state has s_copy " + std::to_string(src));
        return;
      } else if (info.copied[s]) {
        // the source is the shared state's cell (which the reorder may have
        // swapped into the set's own cell); the rows are checked below
        ++res_.stats.rec_copies;
      } else if (src != set_cells[s]) {
        ++res_.stats.rec_moved;
      }
      if (opt_.check_data) {
        const auto view = [rc](int32_t il, bool is_s) {
          return is_s ? rc->get_s(il) : rc->get_r(il);
        };
        if (std::string d = diff_rows(set_cells[s], info.before[s], view,
                                      at + "set " + std::to_string(s) + " before its tokens");
            !d.empty()) {
          fail("data", d);
          return;
        }
      }
    }
    // the engine: every token folds into the rows of its set's cell
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
      for (const int32_t il : mem_.layer_ids()) {
        for (const bool is_s : {false, true}) {
          const tensor_view v = is_s ? rc->get_s(il) : rc->get_r(il);
          if (v.data == nullptr) {
            fail("recurrent", at + "get_r / get_s returned no view after apply()");
            return;
          }
          auto* row = reinterpret_cast<float*>(v.row(set_cells[s]));
          const uint32_t w = is_s ? sh_.n_embd_s(il) : sh_.n_embd_r(il);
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
    check_data(at);
    verified_ = res_.ok;
  }

  kv_case_config cfg_;
  run_options opt_;
  memory_recurrent mem_;
  shadow_recurrent sh_;
  model_memory_spec spec_;
  memory_params params_;
  std::map<int32_t, std::vector<std::byte>> blobs_;
  batch_allocr balloc_;
  memory_context_ptr stale_;  // a partly applied batch context (L1 / L2)
  uint64_t stale_digest_ = 0;
  run_result res_;
  size_t index_ = 0;
  bool verified_ = false;
};

}  // namespace

run_result run_recr_case(const kv_case_config& cfg, std::span<const op> ops,
                         const run_options& opt) {
  try {
    recr_runner r(cfg, opt);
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
