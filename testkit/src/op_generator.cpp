#include <babe_kv_testkit/op_generator.hpp>
#include <babe_kv_testkit/shadow_hybrid.hpp>
#include <babe_kv_testkit/shadow_iswa.hpp>
#include <babe_kv_testkit/shadow_recurrent.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace babe::kv::testkit {

namespace {

// Position arithmetic of the generator is done in int64_t and saturated
// here: a result above max_pos becomes max_pos + 1 (INT32_MAX, the first
// position that is not storable, S-28), so sequences that reached max_pos
// (e.g. through seq_add with shift = max_pos) produce deliberately invalid
// positions instead of signed overflow.
pos_t sat_pos(int64_t v) noexcept {
  return static_cast<pos_t>(
      std::clamp<int64_t>(v, std::numeric_limits<pos_t>::min(), int64_t{max_pos} + 1));
}

}  // namespace

kv_case_config random_config(rng& r, const config_space& sp) {
  kv_case_config c;
  c.kv_size = static_cast<uint32_t>(
      r.range(static_cast<int32_t>(sp.kv_min), static_cast<int32_t>(sp.kv_max)));
  c.n_seq_max = 1 + r.below(sp.seq_max);
  c.unified = r.percent(sp.pct_unified);
  c.n_ubatch = 1 + r.below(sp.ubatch_max);
  if (r.percent(sp.pct_swa)) {
    const std::array<swa_type, 3> types{swa_type::standard, swa_type::chunked, swa_type::symmetric};
    c.swa = types[r.below(3)];
    c.n_swa = 1 + r.below(sp.swa_max);
  }
  c.require_contiguous = r.percent(sp.pct_contiguous);
  c.rope = r.percent(sp.pct_rope);
  c.n_layer = 1 + r.below(2);
  if (r.percent(sp.pct_pad)) {
    c.n_kv_pad = r.percent(50) ? 4 : 256;
  }
  if (sp.pct_types > 0 && r.percent(sp.pct_types)) {
    const std::array<dtype, 3> types{dtype::f32, dtype::f16, dtype::q8_0};
    c.type_k = types[r.below(3)];
    c.type_v = types[r.below(3)];
    if (c.type_k == dtype::q8_0 || c.type_v == dtype::q8_0) {
      c.head_dim = 32;  // params.validate: q8_0 needs head_dim % 32 == 0 (S-14)
    }
  }
  if (sp.pct_v_trans > 0 && r.percent(sp.pct_v_trans) && c.type_v != dtype::q8_0) {
    c.v_trans = true;  // q8_0 V cannot be transposed (params.validate)
  }
  if (sp.pct_iswa > 0 && r.percent(sp.pct_iswa)) {
    c.iswa = true;
    c.n_layer = 2 + r.below(2);
    if (c.swa == swa_type::none) {
      const std::array<swa_type, 3> types{swa_type::standard, swa_type::chunked,
                                          swa_type::symmetric};
      c.swa = types[r.below(3)];
      c.n_swa = 1 + r.below(sp.swa_max);
    }
    c.swa_full = sp.pct_swa_full > 0 && r.percent(sp.pct_swa_full);
  }
  if (sp.pct_recurrent > 0 && r.percent(sp.pct_recurrent)) {
    // the attention knobs do not apply; reset them for a readable description
    c.recurrent = true;
    c.iswa = false;
    c.swa_full = false;
    c.swa = swa_type::none;
    c.n_swa = 0;
    c.type_k = dtype::f32;
    c.type_v = dtype::f32;
    c.v_trans = false;
    c.require_contiguous = false;
    c.n_kv_pad = 1;
    c.head_dim = 4;
    c.n_layer = 1 + r.below(2);
    c.rs_size = r.percent(30) ? c.n_seq_max + r.below(3) : 0;
  }
  if (sp.pct_hybrid > 0 && r.percent(sp.pct_hybrid)) {
    // the attention knobs drawn above describe the attention child (a
    // window makes every attention layer attn_swa)
    c.hybrid = true;
    c.recurrent = false;
    c.iswa = false;
    c.swa_full = false;
    c.n_layer = 2 + r.below(2);
    c.rs_size = r.percent(30) ? c.n_seq_max + r.below(3) : 0;
  }
  return c;
}

bool window_continuable(const kv_case_config& cfg, pos_t pos_min, pos_t pos_max) {
  if (pos_max < 0) {
    return true;  // nothing stored: starts over
  }
  if (pos_min < 0 || pos_min > pos_max) {
    return false;
  }
  const pos_t next = pos_max + 1;
  // the first position the next token sees (masking is monotone below it)
  pos_t lo = 0;
  pos_t hi = next;
  while (lo < hi) {
    const pos_t mid = lo + (hi - lo) / 2;
    if (shadow_kv::swa_masked(cfg.swa, cfg.n_swa, mid, next)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return pos_min <= lo;
}

void apply_to_model(shadow_kv& m, const op& o) {
  switch (o.k) {
    case op::kind::decode: {
      const shadow_decode_plan plan = m.plan_decode(o);
      if (plan.error != errc::ok || plan.status != memory_status::success) {
        return;
      }
      const size_t n = o.n_apply < 0 ? plan.slots.size()
                                     : std::min(plan.slots.size(), static_cast<size_t>(o.n_apply));
      for (size_t k = 0; k < n; ++k) {
        m.apply_ubatch(plan.slots[k], plan.ubatches[k]);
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

namespace {

template <class Model>
class generator {
 public:
  generator(const kv_case_config& cfg, uint64_t seed, const gen_options& opt)
      : cfg_(cfg), opt_(opt), r_(mix64(seed)), m_(cfg) {}

  std::vector<op> run() {
    while (out_.size() < opt_.n_ops) {
      if (opt_.ring) {
        ring_step();
      } else {
        random_step();
      }
    }
    out_.resize(opt_.n_ops);
    return std::move(out_);
  }

 private:
  // ---- helpers
  [[nodiscard]] seq_id_t n_seq() const { return static_cast<seq_id_t>(cfg_.n_seq_max); }
  seq_id_t any_seq() { return static_cast<seq_id_t>(r_.below(cfg_.n_seq_max)); }
  seq_id_t invalid_seq() {
    switch (r_.below(3)) {
      case 0:
        return n_seq();
      case 1:
        return -2;
      default:
        return n_seq() + static_cast<seq_id_t>(r_.below(5));
    }
  }
  /// A sequence that holds cells (if any), otherwise any.
  seq_id_t busy_seq() {
    std::vector<seq_id_t> busy;
    for (seq_id_t s = 0; s < n_seq(); ++s) {
      if (m_.seq_pos_max(s) >= 0) {
        busy.push_back(s);
      }
    }
    return busy.empty() ? any_seq() : busy[r_.below(static_cast<uint32_t>(busy.size()))];
  }
  [[nodiscard]] double fill() const {
    uint32_t used = 0;
    for (uint32_t s = 0; s < m_.n_stream(); ++s) {
      used += m_.used(s);
    }
    return static_cast<double>(used) / (static_cast<double>(m_.size()) * m_.n_stream());
  }
  void emit(const op& o) {
    apply_to_model(m_, o);
    out_.push_back(o);
  }
  // random range around the positions of s
  void pick_range(seq_id_t s, pos_t& p0, pos_t& p1) {
    pos_t lo = m_.seq_pos_min(s);
    pos_t hi = m_.seq_pos_max(s);
    if (lo < 0) {
      lo = 0;
      hi = 5;
    }
    if constexpr (std::is_same_v<Model, shadow_recurrent>) {
      // a state holds one position P (lo == hi): ranges around it cover the
      // seq_rm matrix (S-66): behind P, a cut at or before P, a prefix or
      // middle range before P, [0, P], the whole range
      lo = 0;
    }
    if constexpr (std::is_same_v<Model, shadow_hybrid>) {
      // the composite's pos_min is the state's position: the attention
      // child's positions give the ranges (suffix cuts through the state,
      // prefix and middle ranges of the attention child alone)
      if (m_.attn().seq_pos_min(s) >= 0) {
        lo = m_.attn().seq_pos_min(s);
      }
    }
    switch (r_.below(7)) {
      case 0:
      case 1:  // tail
        p0 = r_.range(lo, hi + 1);
        p1 = -1;
        break;
      case 2:  // head
        p0 = -1;
        p1 = r_.range(lo, hi + 1);
        break;
      case 3: {  // middle (makes holes)
        p0 = r_.range(lo, hi);
        p1 = r_.range(p0, hi + 1);
        break;
      }
      case 4:  // whole
        p0 = -1;
        p1 = -1;
        break;
      case 5:  // empty or reversed
        p0 = r_.range(lo, hi + 1);
        p1 = r_.percent(50) ? p0 : p0 - 1 - r_.range(0, 2);
        break;
      default:  // anything
        p0 = r_.range(-2, sat_pos(int64_t{hi} + 3));
        p1 = r_.range(-2, sat_pos(int64_t{hi} + 3));
        break;
    }
  }
  uint32_t batch_len() {
    const uint32_t r = r_.below(100);
    if (r < 60) {
      return 1 + r_.below(3);
    }
    if (r < 92) {
      return 1 + r_.below(std::max<uint32_t>(1, cfg_.kv_size / 2));
    }
    return 1 + r_.below(cfg_.kv_size + 4);
  }
  pos_t start_pos(seq_id_t s) {
    const pos_t x = m_.seq_pos_max(s);
    return x >= 0 ? x + 1 : r_.range(0, 4);
  }

  // ---- decode
  op make_decode(uint32_t max_len) {
    if (opt_.swa_engine) {
      // an engine re-processes a sequence whose window lost what the next
      // token needs (policies::can_reuse_prefix)
      for (seq_id_t s = 0; s < n_seq(); ++s) {
        bool lost = !window_continuable(cfg_, m_.seq_pos_min(s), m_.seq_pos_max(s));
        if constexpr (std::is_same_v<Model, shadow_iswa>) {
          // the window lost everything, the base child still holds positions
          lost = lost || (m_.seq_pos_max(s) < 0 && m_.base().seq_pos_max(s) >= 0);
        }
        if (lost) {
          emit(op::rm(s, -1, -1));
        }
      }
    }
    std::vector<std::vector<token>> runs;  // per sequence (or shared group), in order
    bool coupled = false;
    constexpr bool rec = std::is_same_v<Model, shadow_recurrent>;
    if ((cfg_.unified || rec) && cfg_.n_seq_max >= 2 && r_.percent(opt_.pct_shared)) {
      // shared tokens: sequences that are in sync (same stored range)
      const seq_id_t s0 = any_seq();
      std::vector<seq_id_t> group{s0};
      for (seq_id_t t = 0; t < n_seq(); ++t) {
        if (t != s0 && m_.seq_pos_min(t) == m_.seq_pos_min(s0) &&
            m_.seq_pos_max(t) == m_.seq_pos_max(s0) && r_.percent(60)) {
          group.push_back(t);
        }
      }
      if (group.size() > 1) {
        coupled = true;
        std::vector<seq_id_t> order = group;
        std::swap(order[0], order[r_.below(static_cast<uint32_t>(order.size()))]);
        const pos_t p = start_pos(s0);
        const uint32_t m = 1 + r_.below(max_len);
        std::vector<token> shared;
        for (uint32_t i = 0; i < m; ++i) {
          shared.push_back(token{sat_pos(int64_t{p} + i), order, false});
        }
        runs.push_back(std::move(shared));
        // individual continuations follow the shared run
        for (const seq_id_t t : group) {
          const uint32_t extra = r_.below(3);
          std::vector<token> run;
          for (uint32_t i = 0; i < extra; ++i) {
            run.push_back(token{sat_pos(int64_t{p} + m + i), {t}, false});
          }
          if (!run.empty()) {
            runs.push_back(std::move(run));
          }
        }
      }
    }
    if (!coupled) {
      const uint32_t k = 1 + r_.below(std::min<uint32_t>(cfg_.n_seq_max, 3));
      std::vector<seq_id_t> seqs;
      while (seqs.size() < k) {
        const seq_id_t s = r_.percent(70) ? busy_seq() : any_seq();
        if (std::find(seqs.begin(), seqs.end(), s) == seqs.end()) {
          seqs.push_back(s);
        } else if (r_.percent(30)) {
          break;
        }
      }
      for (const seq_id_t s : seqs) {
        const pos_t p = start_pos(s);
        const uint32_t n = 1 + r_.below(max_len);
        std::vector<token> run;
        for (uint32_t i = 0; i < n; ++i) {
          run.push_back(token{sat_pos(int64_t{p} + i), {s}, false});
        }
        runs.push_back(std::move(run));
      }
    }
    // interleave the runs; a shared run comes first entirely (its
    // continuations need it), the others in random order
    std::vector<token> toks;
    std::vector<size_t> next(runs.size(), 0);
    size_t first_open = coupled ? 1 : 0;
    if (coupled) {
      toks = runs[0];
      next[0] = runs[0].size();
    }
    while (true) {
      std::vector<size_t> open;
      for (size_t i = first_open; i < runs.size(); ++i) {
        if (next[i] < runs[i].size()) {
          open.push_back(i);
        }
      }
      if (open.empty()) {
        break;
      }
      const size_t i = open[r_.below(static_cast<uint32_t>(open.size()))];
      toks.push_back(runs[i][next[i]++]);
    }
    for (token& t : toks) {
      t.output = r_.percent(15);
    }
    toks.back().output = true;
    op o = op::decode(std::move(toks));
    if (!coupled && r_.percent(15)) {
      o = o.with_auto_pos();
    }
    const uint32_t u = r_.below(100);
    if (u < 28) {
      o = o.with_n_ubatch(1 + r_.below(cfg_.n_ubatch));
    } else if (u < 30) {
      o = o.with_n_ubatch(cfg_.n_ubatch + 1);  // invalid_arg
    }
    // a recurrent memory needs embd_all for tokens of several sequences
    // (split_seq); without it the batch is failed_prepare (the hybrid memory
    // splits shared tokens of one stream with split_equal(sequential = false))
    const uint32_t pct_embd_all = !coupled                                  ? 10
                                  : std::is_same_v<Model, shadow_recurrent> ? 75
                                  : std::is_same_v<Model, shadow_hybrid>    ? 30
                                                                            : 10;
    if (r_.percent(pct_embd_all)) {
      o = o.with_embd_all();
    }
    const uint32_t a = r_.below(100);
    if (a < 8) {
      o = o.with_n_apply(static_cast<int32_t>(1 + r_.below(2)));
    } else if (a < 12) {
      o = o.with_n_apply(0);
    }
    if (r_.percent(opt_.pct_invalid)) {
      corrupt(o);
    }
    return o;
  }

  void corrupt(op& o) {
    token& t = o.tokens[r_.below(static_cast<uint32_t>(o.tokens.size()))];
    switch (r_.below(4)) {
      case 0:  // gap or wrong start
        t.pos = sat_pos(int64_t{t.pos} + 1 + r_.below(2));
        o.auto_pos = false;
        break;
      case 1:  // repeated / decreasing position
        t.pos = std::max<pos_t>(0, t.pos - 1 - static_cast<pos_t>(r_.below(2)));
        o.auto_pos = false;
        break;
      case 2:  // invalid sequence id
        t.seqs[0] = r_.percent(50) ? n_seq() : -1;
        break;
      default:  // shared token (invalid with several streams), else bad id
        if (cfg_.n_seq_max >= 2 && t.seqs.size() == 1) {
          t.seqs.push_back(t.seqs[0] == 0 ? 1 : 0);
        } else {
          t.seqs.push_back(n_seq());
        }
        break;
    }
  }

  // ---- seq ops
  op make_rm() {
    const uint32_t u = r_.below(100);
    seq_id_t s = busy_seq();
    if (u < 7) {
      s = -1;
    } else if (u < 7 + opt_.pct_invalid) {
      s = invalid_seq();
    }
    pos_t p0 = -1;
    pos_t p1 = -1;
    pick_range(s >= 0 && s < n_seq() ? s : 0, p0, p1);
    if (opt_.swa_engine) {
      p1 = -1;  // tails and whole sequences only
    }
    return op::rm(s, p0, p1);
  }

  op make_cp() {
    const seq_id_t src = busy_seq();
    seq_id_t dst = any_seq();
    if (r_.percent(opt_.pct_invalid)) {
      if (r_.percent(50)) {
        dst = invalid_seq();
      } else {
        return op::cp(invalid_seq(), dst, -1, -1);
      }
    }
    pos_t p0 = -1;
    pos_t p1 = -1;
    if (!opt_.swa_engine && r_.percent(40)) {
      pick_range(src, p0, p1);  // partial: unsupported across streams
    }
    return op::cp(src, dst, p0, p1);
  }

  op make_add() {
    const seq_id_t s = r_.percent(opt_.pct_invalid) ? invalid_seq() : busy_seq();
    const seq_id_t sv = s >= 0 && s < n_seq() ? s : 0;
    const pos_t lo = std::max<pos_t>(m_.seq_pos_min(sv), 0);
    const pos_t hi = std::max<pos_t>(m_.seq_pos_max(sv), 4);
    pos_t p0 = -1;
    pos_t p1 = -1;
    pick_range(sv, p0, p1);
    pos_t shift = r_.range(-(hi - lo) - 2, 6);
    if (r_.percent(5)) {
      shift = 0;
    } else if (r_.percent(2)) {
      shift = max_pos;  // overflow -> invalid_arg
    }
    return op::add(s, p0, p1, shift);
  }

  op make_div() {
    seq_id_t s = busy_seq();
    int32_t d = r_.range(1, 4);
    if (r_.percent(opt_.pct_invalid)) {
      if (r_.percent(50)) {
        d = r_.range(-1, 0);
      } else {
        s = invalid_seq();
      }
    }
    pos_t p0 = -1;
    pos_t p1 = -1;
    pick_range(s >= 0 && s < n_seq() ? s : 0, p0, p1);
    return op::div(s, p0, p1, d);
  }

  // context shift as an engine does it: seq_rm + seq_add (+ update)
  void context_shift(seq_id_t s) {
    pos_t lo = m_.seq_pos_min(s);
    const pos_t hi = m_.seq_pos_max(s);
    if constexpr (std::is_same_v<Model, shadow_recurrent>) {
      lo = lo < 0 ? lo : 0;  // the state covers the positions 0..P
    }
    if constexpr (std::is_same_v<Model, shadow_hybrid>) {
      lo = lo < 0 ? lo : m_.attn().seq_pos_min(s);  // the attention child's positions
    }
    if (lo < 0 || hi - lo < 2) {
      return;
    }
    const pos_t n_keep = r_.range(lo, lo + (hi - lo) / 3);
    const pos_t n_left = hi + 1 - n_keep;
    const pos_t n_discard = std::max<pos_t>(1, n_left / 2);
    emit(op::rm(s, n_keep, n_keep + n_discard));
    emit(op::add(s, n_keep + n_discard, hi + 1, -n_discard));
    if (r_.percent(80)) {
      emit(op::update_op(true, true));
    }
  }

  // state_rt: whole (dst -1) or a sequence into itself or another one;
  // invalid: a bad id, or whole and sequence mixed up; some blobs corrupted
  op make_state_rt() {
    const bool partial = r_.percent(25);
    const int32_t corrupt = r_.percent(10) ? static_cast<int32_t>(1 + r_.below(2)) : 0;
    if (r_.percent(opt_.pct_invalid)) {
      if (r_.percent(50)) {
        return op::state_rt_op(invalid_seq(), any_seq(), partial, corrupt);
      }
      return op::state_rt_op(busy_seq(), r_.percent(50) ? invalid_seq() : -1, partial, corrupt);
    }
    if (r_.percent(30)) {
      return op::state_rt_op(-1, -1, partial, corrupt);
    }
    const seq_id_t s = busy_seq();
    return op::state_rt_op(s, r_.percent(50) ? s : any_seq(), partial, corrupt);
  }

  // checkpoint: save into one of 3 slots, or restore a slot
  op make_ckpt() {
    const auto slot = static_cast<int32_t>(r_.below(3));
    const auto* st = m_.checkpoint(slot);
    if (st == nullptr || r_.percent(50)) {
      // a hybrid checkpoint is mostly the partial state (the recurrent part,
      // restored atomically with a truncation of the attention part)
      const bool partial = r_.percent(std::is_same_v<Model, shadow_hybrid> ? 60 : 25);
      if (r_.percent(opt_.pct_invalid)) {
        return op::ckpt_save(invalid_seq(), slot, partial);
      }
      return op::ckpt_save(r_.percent(20) ? -1 : busy_seq(), slot, partial);
    }
    if (r_.percent(opt_.pct_invalid)) {
      return op::ckpt_load(slot, st->seq == -1 ? any_seq() : (r_.percent(50) ? -1 : invalid_seq()));
    }
    return op::ckpt_load(slot, st->seq == -1 ? -1 : (r_.percent(60) ? st->seq : any_seq()));
  }

  void random_step() {
    std::array<uint32_t, 10> w{opt_.w_decode, opt_.w_rm,  opt_.w_cp,     opt_.w_keep,
                               opt_.w_add,    opt_.w_div, opt_.w_update, opt_.w_clear,
                               opt_.w_state,  opt_.w_ckpt};
    if (fill() > 0.75) {
      w[1] *= 3;  // keep the cache from staying full
    }
    if (m_.pending_shift()) {
      w[6] *= 3;
    }
    switch (r_.weighted(w)) {
      case 0:
        emit(make_decode(batch_len()));
        return;
      case 1:
        emit(make_rm());
        return;
      case 2:
        emit(make_cp());
        return;
      case 3:
        emit(op::keep(r_.percent(opt_.pct_invalid) ? invalid_seq() : any_seq()));
        return;
      case 4:
        if (r_.percent(30)) {
          context_shift(busy_seq());
        } else {
          emit(make_add());
        }
        return;
      case 5:
        emit(make_div());
        return;
      case 6: {
        const bool with_fn = !r_.percent(10);  // separate statements: the
        const bool apply = !r_.percent(8);     // draw order must not depend on the compiler
        emit(op::update_op(with_fn, apply));
        return;
      }
      case 7:
        emit(op::clear_op(r_.percent(50)));
        return;
      case 8:
        emit(make_state_rt());
        return;
      default:
        emit(make_ckpt());
        return;
    }
  }

  // P-RING: a long conversation per sequence in a small cache
  void ring_step() {
    if (m_.pending_shift() && r_.percent(30)) {
      emit(op::update_op(true, true));  // an engine applies the shift before decoding
      return;
    }
    const uint32_t u = r_.below(100);
    if (u < 62) {
      emit(make_decode(1 + r_.below(3)));
    } else if (u < 82) {
      // drop the oldest positions of a sequence (sliding window by hand)
      const seq_id_t s = busy_seq();
      const pos_t lo = m_.seq_pos_min(s);
      if (lo >= 0) {
        emit(op::rm(s, -1, sat_pos(int64_t{lo} + 1 + r_.range(0, 3))));
      }
    } else if (u < 88) {
      emit(make_decode(1 + r_.below(cfg_.kv_size)));
    } else if (u < 90) {
      context_shift(busy_seq());
    } else if (u < 93) {
      // slide by shifting: positions below k become negative and are freed;
      // the head jumps to the first freed cell (not the lowest free one)
      const seq_id_t s = busy_seq();
      const pos_t lo = m_.seq_pos_min(s);
      if (lo >= 0) {
        emit(op::add(s, -1, -1, -sat_pos(int64_t{lo} + 1 + r_.range(0, 3))));
      }
    } else if (u < 96) {
      emit(make_rm());
    } else if (u < 98) {
      emit(op::update_op(true, true));
    } else {
      emit(op::rm(busy_seq(), -1, -1));
    }
  }

  kv_case_config cfg_;
  gen_options opt_;
  rng r_;
  Model m_;
  std::vector<op> out_;
};

}  // namespace

std::vector<op> generate_ops(const kv_case_config& cfg, uint64_t seed, const gen_options& opt) {
  if (cfg.hybrid) {
    generator<shadow_hybrid> g(cfg, seed, opt);
    return g.run();
  }
  if (cfg.recurrent) {
    generator<shadow_recurrent> g(cfg, seed, opt);
    return g.run();
  }
  if (cfg.iswa) {
    generator<shadow_iswa> g(cfg, seed, opt);
    return g.run();
  }
  generator<shadow_kv> g(cfg, seed, opt);
  return g.run();
}

}  // namespace babe::kv::testkit
