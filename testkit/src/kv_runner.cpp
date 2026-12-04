#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/dtype.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/kv_cells.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv/tensor.hpp>
#include <babe_kv_testkit/kv_runner.hpp>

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
  stream_copies += o.stream_copies;
  data_checks += o.data_checks;
  isolation_checks += o.isolation_checks;
  state_saves += o.state_saves;
  state_loads += o.state_loads;
  state_load_errors += o.state_load_errors;
  child_only_errors += o.child_only_errors;
  stale_refused += o.stale_refused;
  attempt1_decodes += o.attempt1_decodes;
  partial_reads += o.partial_reads;
  base_truncations += o.base_truncations;
  swa_scattered += o.swa_scattered;
  window_checks += o.window_checks;
  rec_zeroed += o.rec_zeroed;
  rec_copies += o.rec_copies;
  rec_moved += o.rec_moved;
  rec_rm_refused += o.rec_rm_refused;
  rec_rm_dropped += o.rec_rm_dropped;
  hyb_rm_cut_refused += o.hyb_rm_cut_refused;
  hyb_rm_attn_only += o.hyb_rm_attn_only;
  hyb_rm_neg += o.hyb_rm_neg;
  hyb_h1_refused += o.hyb_h1_refused;
  hyb_keep_streams += o.hyb_keep_streams;
  h1_checks += o.h1_checks;
}

std::string run_stats::describe() const {
  std::ostringstream os;
  os << "ops " << ops << ", decodes " << decodes << " (ok " << decode_ok << ", failed_prepare "
     << failed_prepare << ", blocked by shift " << blocked_by_shift << ", invalid batch "
     << invalid_batch << ", cache full " << cache_full << "), ubatches " << ubatches_applied
     << " (multi " << multi_ubatch << ", partial " << partial_applies << "), shared tokens "
     << shared_tokens << ", swa evictions " << swa_evictions << ", ring wraps " << ring_wraps
     << ", head restarts " << head_restarts << ", updates " << updates_applied << ", seq ops ok "
     << seq_ops_ok << " (stream copies " << stream_copies << "), invalid_arg " << invalid_arg
     << ", unsupported " << unsupported << ", data checks " << data_checks << ", isolation checks "
     << isolation_checks << ", state saves " << state_saves << ", loads " << state_loads
     << " (refused " << state_load_errors << ")";
  if (child_only_errors + stale_refused + attempt1_decodes + partial_reads + swa_scattered +
          window_checks !=
      0) {
    os << ", iswa: child-only errors " << child_only_errors << ", stale contexts refused "
       << stale_refused << ", attempt-1 decodes " << attempt1_decodes << ", partial reads "
       << partial_reads << " (base truncated " << base_truncations << "), scattered swa slots "
       << swa_scattered << ", window checks " << window_checks;
  }
  if (rec_zeroed + rec_copies + rec_moved + rec_rm_refused + rec_rm_dropped != 0) {
    os << ", recurrent: zeroed " << rec_zeroed << ", copied on write " << rec_copies << ", moved "
       << rec_moved << ", seq_rm refused " << rec_rm_refused << ", dropped " << rec_rm_dropped
       << ", stale contexts refused " << stale_refused;
  }
  if (hyb_rm_cut_refused + hyb_rm_attn_only + hyb_rm_neg + hyb_h1_refused + h1_checks != 0) {
    os << ", hybrid: seq_rm cuts refused " << hyb_rm_cut_refused << ", attention-only removals "
       << hyb_rm_attn_only << ", negative ids " << hyb_rm_neg << ", H1 refusals " << hyb_h1_refused
       << ", seq_keep across streams " << hyb_keep_streams << ", H1 checks " << h1_checks
       << ", partial reads " << partial_reads << " (attention truncated " << base_truncations
       << ")";
  }
  return os.str();
}

namespace {

struct shift_call {
  int32_t il = 0;
  uint32_t stream = 0;
  int64_t n_cells = 0;
  std::vector<pos_t> delta;
};

class runner {
 public:
  runner(const kv_case_config& cfg, const run_options& opt)
      : cfg_(cfg),
        opt_(opt),
        kv_(cfg.spec(), cfg.params()),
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
      const seq_id_t target = iso_target(ops[i]);
      std::vector<pos_t> iso_next;
      std::vector<uint64_t> iso_before;
      if (target >= 0) {
        iso_next = iso_reference();
        iso_before = iso_hashes(iso_next, target);
      }
      try {
        step(ops[i]);
      } catch (const std::exception& e) {
        fail("exception", std::string("unexpected exception: ") + e.what());
      }
      if (res_.ok && target >= 0) {
        check_isolation(ops[i], target, iso_next, iso_before);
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
  std::string diff_state() const { return check::diff_kv_state(kv_, sh_); }

  // ---- data (P-MB data part)
  [[nodiscard]] uint32_t n_embd() const noexcept { return rows_.n_embd(); }
  std::string diff_view(const tensor_view& v, int32_t il, bool is_v, uint32_t s, uint32_t n_kv) {
    return rows_.diff_view(v, il, is_v, s, n_kv, sh_);
  }

  // Full data check: tensors, and every stream through an init_full context
  // (n_kv = kv_size).
  void check_data(const std::string& where) {
    if (!opt_.check_data) {
      return;
    }
    ++res_.stats.data_checks;
    if (const std::string d = rows_.diff_data(kv_, sh_); !d.empty()) {
      fail("data", where + d);
      return;
    }
    memory_context_ptr full = kv_.init_full();
    attn_context_i* a = full->attn();
    if (a == nullptr) {
      fail("data", where + "init_full context without attention view");
      return;
    }
    for (const int32_t il : kv_.layer_ids()) {
      if (a->get_n_kv(il) != sh_.size()) {
        fail("data", where + "init_full: n_kv " + std::to_string(a->get_n_kv(il)));
        return;
      }
      for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
        for (const bool is_v : {false, true}) {
          const tensor_view v = is_v ? a->get_v(il, s) : a->get_k(il, s);
          if (const std::string d = diff_view(v, il, is_v, s, sh_.size()); !d.empty()) {
            fail("data", where + "init_full: " + d);
            return;
          }
        }
      }
    }
  }

  // Writes the K/V rows of the applied ubatch through cpy_k / cpy_v and checks
  // the views of the batch context.
  void write_ubatch_data(kv_cache_context& ctx, const shadow_ubatch& sub, const shadow_slot& slot,
                         size_t k) {
    if (const std::string d = rows_.write_ubatch(ctx, kv_.layer_ids(), sh_, sub, slot);
        !d.empty()) {
      fail("data", "ubatch " + std::to_string(k) + ": " + d);
      return;
    }
    const uint32_t n_kv = sh_.n_kv(slot);
    for (const int32_t il : kv_.layer_ids()) {
      for (uint32_t s = 0; s < sh_.n_stream(); ++s) {
        for (const bool is_v : {false, true}) {
          const tensor_view v = is_v ? ctx.get_v(il, s) : ctx.get_k(il, s);
          if (const std::string d = diff_view(v, il, is_v, s, n_kv); !d.empty()) {
            fail("data", "ubatch " + std::to_string(k) + ": " + d);
            return;
          }
        }
      }
    }
  }

  // ---- isolation (P-ISO)
  // The sequence an op is about (-1: not a single-sequence op): a decode
  // whose tokens all belong to one sequence, seq_rm / seq_add / seq_div of a
  // sequence and the destination of seq_cp.
  [[nodiscard]] seq_id_t iso_target(const op& o) const {
    if (!opt_.check_isolation) {
      return -1;
    }
    switch (o.k) {
      case op::kind::decode: {
        seq_id_t a = -1;
        for (const token& t : o.tokens) {
          for (const seq_id_t q : t.seqs) {
            if (a == -1) {
              a = q;
            } else if (q != a) {
              return -1;
            }
          }
        }
        return sh_.valid_seq(a) ? a : -1;
      }
      case op::kind::seq_rm:
      case op::kind::seq_add:
      case op::kind::seq_div:
        return sh_.valid_seq(o.seq) ? o.seq : -1;
      case op::kind::seq_cp:
        return sh_.valid_seq(o.seq) && sh_.valid_seq(o.dst) && o.seq != o.dst ? o.dst : -1;
      case op::kind::state_rt:
        // a sequence state changes only its target (a whole state everything)
        return o.seq >= 0 && sh_.valid_seq(o.dst) ? o.dst : -1;
      case op::kind::checkpoint: {
        const shadow_state* st = sh_.checkpoint(o.arg);
        return o.restore && st != nullptr && st->seq >= 0 && sh_.valid_seq(o.dst) ? o.dst : -1;
      }
      default:
        return -1;
    }
  }

  // Next position of every sequence before the op: a cell is visible to B if
  // it is not SWA-masked for B's next token.
  [[nodiscard]] std::vector<pos_t> iso_reference() const {
    std::vector<pos_t> next(cfg_.n_seq_max);
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      next[static_cast<size_t>(q)] = kv_.seq_pos_max(q) + 1;
    }
    return next;
  }

  // Hash per sequence over (cell, pos, shift, K/V bytes of every layer) of
  // the cells it can see; 0 for the target and for sequences without such
  // cells.
  [[nodiscard]] std::vector<uint64_t> iso_hashes(const std::vector<pos_t>& next,
                                                 seq_id_t target) const {
    std::vector<uint64_t> h(cfg_.n_seq_max, 0);
    auto mix = [](uint64_t& acc, const void* p, size_t n) {
      const auto* b = static_cast<const unsigned char*>(p);
      for (size_t i = 0; i < n; ++i) {
        acc = (acc ^ b[i]) * 0x100000001B3ULL;
      }
    };
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      if (q == target) {
        continue;
      }
      const uint32_t s = kv_.seq_to_stream(q);
      const kv_cells& c = kv_.cells(s);
      uint64_t acc = 0xCBF29CE484222325ULL;
      bool any = false;
      for (uint32_t i = 0; i < c.size(); ++i) {
        if (c.is_empty(i) || !c.seq_has(i, q) ||
            shadow_kv::swa_masked(cfg_.swa, cfg_.n_swa, c.pos_get(i),
                                  next[static_cast<size_t>(q)])) {
          continue;
        }
        any = true;
        const pos_t p = c.pos_get(i);
        const pos_t sh = c.get_shift(i);
        mix(acc, &i, sizeof i);
        mix(acc, &p, sizeof p);
        mix(acc, &sh, sizeof sh);
        for (const int32_t il : kv_.layer_ids()) {
          for (const bool is_v : {false, true}) {
            const std::vector<std::byte> b = rows_.cell_bytes(kv_, il, is_v, s, i);
            mix(acc, b.data(), b.size());
          }
        }
      }
      h[static_cast<size_t>(q)] = any ? acc : 0;
    }
    return h;
  }

  void check_isolation(const op& o, seq_id_t target, const std::vector<pos_t>& next,
                       const std::vector<uint64_t>& before) {
    const std::vector<uint64_t> after = iso_hashes(next, target);
    bool counted = false;
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(cfg_.n_seq_max); ++q) {
      const auto qi = static_cast<size_t>(q);
      if (q == target) {
        continue;
      }
      if (before[qi] != after[qi]) {
        fail("isolation", o.describe() + " (about sequence " + std::to_string(target) +
                              ") changed what sequence " + std::to_string(q) + " sees");
        return;
      }
      if (before[qi] != 0 && !counted) {
        ++res_.stats.isolation_checks;
        counted = true;
      }
    }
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
    check_data("after the op: ");
    if (!res_.ok) {
      return;
    }
    // V5: state_write refuses while a shift is pending (checked whenever the
    // model's pending flag changes and on every 8th op while a shift is
    // pending: exceptions slow ASan's fake stack down considerably);
    // otherwise state_write runs after every op and state_size must match.
    const bool pending = sh_.pending_shift();
    const bool changed = pending != prev_pending_;
    prev_pending_ = pending;
    if (pending && !changed && index_ % 8 != 0) {
      return;
    }
    buffer_writer w;
    errc code = errc::ok;
    try {
      kv_.state_write(w);
    } catch (const error& e) {
      code = e.code();
    }
    if (pending != (code == errc::pending_update) || (!pending && code != errc::ok)) {
      fail("pending_shift", std::string("state_write gave ") + std::string(to_string(code)) +
                                " with a pending shift = " + (pending ? "yes" : "no"));
      return;
    }
    if (code == errc::ok && kv_.state_size() != w.n_bytes()) {
      fail("state", "state_size " + std::to_string(kv_.state_size()) +
                        " != " + std::to_string(w.n_bytes()) + " bytes written");
    }
  }

  // The payload state_write produces now (empty with a pending shift).
  [[nodiscard]] std::vector<std::byte> payload() const {
    if (kv_.has_pending_shift()) {
      return {};
    }
    buffer_writer w;
    kv_.state_write(w);
    return w.take();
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
        sh_.clear(o.data);
        return;
      case op::kind::state_rt:
      case op::kind::checkpoint:
        state_op(o);
        return;
    }
  }

  // ---- state I/O through the host envelope (M7, P-STATE)
  // save_state of (seq, flags); on a refusal nothing may be written (the
  // envelope waits for the payload) and nothing may change.
  errc save(seq_id_t seq, uint32_t flags, std::vector<std::byte>& blob) {
    const uint64_t d0 = kv_.state_digest();
    buffer_writer w;
    errc code = errc::ok;
    try {
      save_state(kv_, spec_, params_, w, seq, flags);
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
    const size_t want = saved_state_size(kv_, spec_, params_, seq, flags);
    if (blob.size() != want) {
      fail("state", "save_state wrote " + std::to_string(blob.size()) +
                        " bytes, saved_state_size says " + std::to_string(want));
    }
    ++res_.stats.state_saves;
    return code;
  }

  // load_state against the model's prediction (pred, model already updated
  // in `next` on ok); a refused load must leave the cache unchanged (S-44)
  void load(const std::vector<std::byte>& blob, seq_id_t dst, uint32_t flags, errc pred,
            shadow_kv next) {
    const uint64_t d0 = kv_.state_digest();
    buffer_reader r(blob);
    errc code = errc::ok;
    try {
      load_state(kv_, spec_, params_, r, dst, flags);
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
      expect_unchanged(d0, "a refused load_state");
      return;
    }
    if (r.n_remaining() != 0) {
      fail("state", "load_state left " + std::to_string(r.n_remaining()) + " bytes unread");
      return;
    }
    sh_ = std::move(next);
    ++res_.stats.state_loads;
  }

  void state_op(const op& o) {
    const uint32_t flags = o.partial ? state_partial_only : state_all;
    if (o.k == op::kind::checkpoint && o.restore) {
      const auto it = blobs_.find(o.arg);
      const shadow_state* st = sh_.checkpoint(o.arg);
      if ((it == blobs_.end()) != (st == nullptr)) {
        fail("state", "checkpoint slot " + std::to_string(o.arg) + ": runner and model disagree");
        return;
      }
      if (st == nullptr) {
        return;  // nothing saved in the slot
      }
      shadow_kv next = sh_;
      const errc pred = next.checkpoint_load(o.arg, o.dst);
      load(it->second, o.dst, st->partial ? state_partial_only : state_all, pred, std::move(next));
      return;
    }
    shadow_state st;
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
    // state_rt: corrupt the blob, then load it
    if (o.arg == 1) {
      blob.pop_back();
    } else if (o.arg == 2) {
      blob.back() ^= std::byte{0x10};
    }
    shadow_kv next = sh_;
    const errc pred = next.state_roundtrip(o.seq, o.dst, o.partial, o.arg);
    load(blob, o.dst, flags, pred, std::move(next));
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
        res_.stats.stream_copies +=
            o.seq != o.dst && sh_.seq_to_stream(o.seq) != sh_.seq_to_stream(o.dst) ? 1U : 0U;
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
    const batch_storage storage(o);
    const uint64_t d0 = kv_.state_digest();
    const std::vector<std::byte> p0 = payload();  // V1 from M7: byte-identical state_write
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
      if (res_.ok && payload() != p0) {
        fail("state", "state_write after a failed_prepare is not byte-identical (V1)");
      }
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
    if (opt_.check_data) {
      // no write before apply(): the slot cells are not occupied yet
      std::vector<float> probe(static_cast<size_t>(n_embd()) * sub.n_tokens(), 1.0F);
      const tensor_view pv = tensor_view::contiguous(
          probe.data(), dtype::f32, {n_embd(), static_cast<int64_t>(sub.n_tokens()), 1, 1});
      const int32_t il0 = kv_.layer_ids().front();
      if (ctx.cpy_k(il0, pv) || ctx.cpy_v(il0, pv) || ctx.get_k(il0, 0).data != nullptr) {
        fail("data", "ubatch " + std::to_string(k) + ": cpy / get worked before apply()");
        return;
      }
    }
    if (!ctx.apply()) {
      fail("apply", "apply() of ubatch " + std::to_string(k) + " returned false");
      return;
    }
    sh_.apply_ubatch(slot, sub);
    ++res_.stats.ubatches_applied;
    if (opt_.check_data) {
      write_ubatch_data(ctx, sub, slot, k);
      if (!res_.ok) {
        return;
      }
    }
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
    for (const int32_t il : kv_.layer_ids()) {
      if (ctx.get_n_kv(il) != n_kv) {
        fail("mask", "ubatch " + std::to_string(k) + ": n_kv " + std::to_string(ctx.get_n_kv(il)) +
                         ", model " + std::to_string(n_kv));
        return;
      }
    }
    if (const std::string d =
            check::diff_kv_mask(ctx, kv_.layer_ids().front(), sh_, sub, slot, true);
        !d.empty()) {
      fail("mask", "ubatch " + std::to_string(k) + ": " + d);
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
  model_memory_spec spec_;
  memory_params params_;
  std::map<int32_t, std::vector<std::byte>> blobs_;  // checkpoint slots (saved states)
  batch_allocr balloc_;
  shift_fn fn_;
  std::vector<shift_call> calls_;
  check::kv_rows rows_;
  run_result res_;
  size_t index_ = 0;
  bool verified_ = false;      // the state was compared after the last change
  bool prev_pending_ = false;  // model's pending-shift flag after the previous op
};

}  // namespace

run_result run_kv_case(const kv_case_config& cfg, std::span<const op> ops, const run_options& opt) {
  if (cfg.hybrid) {
    return run_hybr_case(cfg, ops, opt);
  }
  if (cfg.recurrent) {
    return run_recr_case(cfg, ops, opt);
  }
  if (cfg.iswa) {
    return run_iswa_case(cfg, ops, opt);
  }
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
