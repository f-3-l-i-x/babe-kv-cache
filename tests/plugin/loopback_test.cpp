// Loopback equivalence (docs/plan.md 11.4 "Loopback", 13.5): the built-in kv
// cache and the same cache through the C ABI v1 -- in-process
// (sdk::descriptor, no dlopen) and from the loopback .so -- must behave
// identically for the same operations: results, error codes, ubatches, slot
// cells, n_kv, masks, K/V bytes (via state_digest), positions and
// invariants, and the state_write payloads (PL-02 state part: byte-identical
// across the three paths). The ops come from the testkit generator (random
// configurations: unified / multi-stream, SWA, f16 / q8_0, v_trans, padding,
// RoPE; state roundtrips and checkpoints through the host envelope; invalid
// ops included). A built-in state loads into the loopback memory and back
// (same state_format_id).
#include "loopback.hpp"

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/plugin_sdk.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/state.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/op_generator.hpp>
#include <babe_kv_testkit/rng.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "plugin_util.hpp"

namespace babe::kv::test {
namespace {

using testkit::kv_case_config;
using testkit::op;

// Deterministic K-shift used by every path: adds delta to the first element
// of each shifted f32 row (other dtypes: metadata-only call).
void test_shift(int32_t /*il*/, uint32_t /*stream*/, tensor_view k, std::span<const pos_t> delta,
                const rope_spec& /*rope*/) {
  if (k.type != dtype::f32) {
    return;
  }
  for (size_t c = 0; c < delta.size(); ++c) {
    if (delta[c] != 0) {
      auto* row = reinterpret_cast<float*>(k.row(static_cast<int64_t>(c)));
      row[0] += static_cast<float>(delta[c]);
    }
  }
}

// Executes ops on one memory and records every observable outcome.
class tracer {
 public:
  tracer(memory_i& mem, const kv_case_config& cfg)
      : mem_(mem), cfg_(cfg), spec_(cfg.spec()), params_(cfg.params()) {}

  std::vector<std::string> run(const std::vector<op>& ops) {
    for (size_t i = 0; i < ops.size(); ++i) {
      out_.str({});
      out_ << "#" << i << " " << ops[i].describe() << " -> ";
      try {
        exec(ops[i]);
      } catch (const error& e) {
        out_ << " throws " << to_string(e.code());
      }
      observe();
      trace_.push_back(out_.str());
    }
    return trace_;
  }

 private:
  void exec(const op& o) {
    switch (o.k) {
      case op::kind::decode:
        decode(o);
        break;
      case op::kind::seq_rm: {
        const bool can = mem_.can_seq_rm(o.seq, o.p0, o.p1);
        const bool did = mem_.seq_rm(o.seq, o.p0, o.p1);
        out_ << "can=" << can << " rm=" << did;
        break;
      }
      case op::kind::seq_cp:
        mem_.seq_cp(o.seq, o.dst, o.p0, o.p1);
        break;
      case op::kind::seq_keep:
        mem_.seq_keep(o.seq);
        break;
      case op::kind::seq_add:
        mem_.seq_add(o.seq, o.p0, o.p1, o.arg);
        break;
      case op::kind::seq_div:
        mem_.seq_div(o.seq, o.p0, o.p1, o.arg);
        break;
      case op::kind::update: {
        const shift_fn fn = &test_shift;
        auto ctx = mem_.init_update(o.with_fn ? &fn : nullptr, false);
        out_ << "status=" << to_string(ctx->get_status());
        if (o.apply) {
          out_ << " apply=" << ctx->apply();
        }
        break;
      }
      case op::kind::clear:
        mem_.clear(o.data);
        break;
      case op::kind::state_rt:
      case op::kind::checkpoint:
        state_op(o);
        break;
    }
  }

  void state_op(const op& o) {
    const uint32_t flags = o.partial ? state_partial_only : state_all;
    if (o.k == op::kind::checkpoint && o.restore) {
      const auto it = slots_.find(o.arg);
      if (it == slots_.end()) {
        out_ << "empty slot";
        return;
      }
      buffer_reader r(it->second.first);
      load_state(mem_, spec_, params_, r, o.dst, it->second.second);
      out_ << "loaded";
      return;
    }
    buffer_writer w;
    save_state(mem_, spec_, params_, w, o.seq, flags);
    std::vector<std::byte> blob = w.take();
    out_ << "saved " << blob.size() << " B:" << hash_bytes(blob.data(), blob.size());
    if (o.k == op::kind::checkpoint) {
      slots_[o.arg] = {std::move(blob), flags};
      return;
    }
    if (o.arg == 1) {
      blob.pop_back();
    } else if (o.arg == 2) {
      blob.back() ^= std::byte{0x10};
    }
    buffer_reader r(blob);
    load_state(mem_, spec_, params_, r, o.dst, flags);
    out_ << " loaded";
  }

  void decode(const op& o) {
    std::vector<pos_t> pos;
    std::vector<int32_t> n_seq;
    std::vector<std::vector<seq_id_t>> seqs;
    std::vector<const seq_id_t*> seq_ptr;
    std::vector<int8_t> output;
    for (const testkit::token& t : o.tokens) {
      pos.push_back(t.pos);
      seqs.push_back(t.seqs);
      n_seq.push_back(static_cast<int32_t>(t.seqs.size()));
      output.push_back(t.output ? 1 : 0);
    }
    for (const auto& s : seqs) {
      seq_ptr.push_back(s.data());
    }
    batch_view v;
    v.n_tokens = static_cast<uint32_t>(o.tokens.size());
    v.pos = o.auto_pos ? nullptr : pos.data();
    v.n_seq_id = n_seq.data();
    v.seq_id = seq_ptr.data();
    v.output = output.data();
    balloc_.init(v, &mem_, cfg_.n_seq_max, false);
    const uint32_t n_ubatch = o.n_ubatch == 0 ? cfg_.n_ubatch : o.n_ubatch;
    auto ctx = mem_.init_batch(balloc_, n_ubatch, o.embd_all);
    out_ << "status=" << to_string(ctx->get_status());
    if (ctx->get_status() != memory_status::success) {
      return;
    }
    int32_t applied = 0;
    do {
      if (o.n_apply >= 0 && applied >= o.n_apply) {
        break;
      }
      const ubatch& u = ctx->get_ubatch();
      out_ << " | ub n=" << u.n_tokens << " seqs=" << u.n_seqs << "x" << u.n_seq_tokens << " pos";
      for (const pos_t p : u.pos) {
        out_ << " " << p;
      }
      const bool ok = ctx->apply();
      out_ << " apply=" << ok;
      if (!ok) {
        break;
      }
      ++applied;
      attn_context_i* a = ctx->attn();
      out_ << " streams=" << a->n_stream();
      for (uint32_t s = 0; s < a->n_stream(); ++s) {
        const auto toks = a->stream_tokens(s);
        if (toks.empty()) {
          continue;
        }
        out_ << " [s" << s << " tok";
        for (const uint32_t t : toks) {
          out_ << " " << t;
        }
        out_ << " cells";
        for (const uint32_t c : a->slot_indices(s)) {
          out_ << " " << c;
        }
        const uint32_t n_kv = a->get_n_kv(0);
        out_ << " n_kv=" << n_kv;
        // causal, non-causal (embedding models) and ALiBi: the flags must
        // cross the C ABI unchanged in both directions
        for (const mask_flags mf :
             {mask_flags{true, false}, mask_flags{false, false}, mask_flags{true, true}}) {
          std::vector<float> mask(toks.size() * n_kv);
          const bool m = a->set_input_kq_mask(0, s, mask.data(), n_kv, mf);
          out_ << " mask" << (mf.causal ? "c" : "n") << (mf.alibi ? "a" : "") << "=" << m << ":"
               << hash_bytes(mask.data(), mask.size() * sizeof(float));
        }
        out_ << "]";
      }
      out_ << " kv=" << write_kv(*ctx, spec_);
    } while (ctx->next());
  }

  static uint64_t hash_bytes(const void* p, size_t n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
      h = (h ^ b[i]) * 0x100000001B3ULL;
    }
    return h;
  }

  void observe() {
    // PL-02 state part: the same payload bytes on every path
    try {
      buffer_writer w;
      mem_.state_write(w);
      out_ << " || payload=" << w.n_bytes() << ":" << hash_bytes(w.data().data(), w.n_bytes());
    } catch (const error& e) {
      out_ << " || payload " << to_string(e.code());
    }
    out_ << " || digest=" << mem_.state_digest() << " can_shift=" << mem_.get_can_shift()
         << " used=" << mem_.get_breakdown().cells_used << " pos";
    for (seq_id_t s = 0; s < static_cast<seq_id_t>(cfg_.n_seq_max); ++s) {
      out_ << " " << mem_.seq_pos_min(s) << ".." << mem_.seq_pos_max(s);
    }
    try {
      mem_.check_invariants();
      out_ << " inv=ok";
    } catch (const error& e) {
      out_ << " inv=" << to_string(e.code());
    }
  }

  memory_i& mem_;
  kv_case_config cfg_;
  model_memory_spec spec_;
  memory_params params_;
  std::map<int32_t, std::pair<std::vector<std::byte>, uint32_t>> slots_;  // checkpoints
  batch_allocr balloc_;
  std::ostringstream out_;
  std::vector<std::string> trace_;
};

std::vector<std::string> trace(const memory_factory& f, const kv_case_config& cfg,
                               const std::vector<op>& ops) {
  const auto mem = f.create(cfg.spec(), cfg.params());
  return tracer(*mem, cfg).run(ops);
}

void expect_same(const std::vector<std::string>& a, const std::vector<std::string>& b,
                 const char* path, const std::string& cfg) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    ASSERT_EQ(a[i], b[i]) << path << " diverges at op " << i << " (" << cfg << ")";
  }
}

TEST(Loopback, DirectInProcessAndDlopenAgree) {
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN));
  const factory_ptr direct = reg->find("kv");
  const factory_ptr so = reg->find("babe.loopback.kv");
  ASSERT_NE(so, nullptr);
  const memory_factory inproc =
      make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process");

  testkit::config_space space;
  space.pct_types = 40;
  space.pct_v_trans = 20;
  testkit::gen_options gen;
  gen.n_ops = 60;
  gen.w_state = 4;
  gen.w_ckpt = 4;
  const char* env = std::getenv("BABE_KV_LOOPBACK_CASES");
  const uint32_t n_cases =
      env != nullptr ? static_cast<uint32_t>(std::strtoul(env, nullptr, 10)) : 100;
  testkit::rng r(testkit::hash_name("Loopback.DirectInProcessAndDlopenAgree"));
  uint64_t decodes_ok = 0;
  for (uint32_t c = 0; c < n_cases; ++c) {
    const kv_case_config cfg = testkit::random_config(r, space);
    const std::vector<op> ops = testkit::generate_ops(cfg, r.next(), gen);
    const auto t_direct = trace(*direct, cfg, ops);
    expect_same(t_direct, trace(inproc, cfg, ops), "in-process ABI", cfg.describe());
    expect_same(t_direct, trace(*so, cfg, ops), "dlopen loopback", cfg.describe());
    if (HasFatalFailure()) {
      return;
    }
    for (const std::string& line : t_direct) {
      decodes_ok += line.find("status=success | ub") != std::string::npos ? 1U : 0U;
    }
  }
  EXPECT_GT(decodes_ok, n_cases * 5);  // the cases do real work
}

// PL-02 state part: built-in and loopback share state_format_id "babe.kv.1",
// so a state of one loads into the other, in both directions and on both
// ABI paths, and the payloads are byte-identical.
TEST(Loopback, StatesMoveBetweenBuiltinAndLoopback) {
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN));
  const factory_ptr direct = reg->find("kv");
  const factory_ptr so = reg->find("babe.loopback.kv");
  ASSERT_NE(so, nullptr);
  EXPECT_EQ(so->state_format_id, direct->state_format_id);
  const memory_factory inproc =
      make_plugin_factory(sdk::descriptor<loopback::kv_def>(), nullptr, "in-process");

  kv_case_config cfg;
  cfg.kv_size = 24;
  cfg.n_seq_max = 2;
  cfg.unified = false;
  cfg.type_k = dtype::q8_0;
  cfg.type_v = dtype::f16;
  cfg.v_trans = true;
  cfg.head_dim = 32;
  const model_memory_spec spec = cfg.spec();
  const memory_params params = cfg.params();
  std::vector<op> ops;
  ops.push_back(op::decode({{0, {0}}, {1, {0}}, {2, {0}}, {3, {0}, true}}));
  ops.push_back(op::decode({{0, {1}}, {1, {1}}, {2, {1}, true}}));
  ops.push_back(op::rm(0, 1, 2));

  for (const memory_factory* from : {direct.get(), &inproc, so.get()}) {
    for (const memory_factory* to : {direct.get(), &inproc, so.get()}) {
      SCOPED_TRACE(from->name + " (" + from->origin + ") -> " + to->name + " (" + to->origin +
                   ")");
      const auto a = from->create(spec, params);
      static_cast<void>(tracer(*a, cfg).run(ops));
      buffer_writer whole;
      save_state(*a, spec, params, whole);
      buffer_writer one;
      save_state(*a, spec, params, one, 1);
      const auto b = to->create(spec, params);
      buffer_reader rw(whole.data());
      load_state(*b, spec, params, rw);
      buffer_writer pa;
      a->state_write(pa);
      buffer_writer pb;
      b->state_write(pb);
      EXPECT_EQ(pa.data(), pb.data());  // byte- and cell-identical
      const auto c = to->create(spec, params);
      buffer_reader ro(one.data());
      load_state(*c, spec, params, ro, 0);
      EXPECT_EQ(c->seq_pos_min(0), a->seq_pos_min(1));
      EXPECT_EQ(c->seq_pos_max(0), a->seq_pos_max(1));
      c->check_invariants();
      // a damaged state is refused on every path and changes nothing
      std::vector<std::byte> bad = one.data();
      bad[bad.size() / 2] ^= std::byte{0x01};
      const uint64_t d0 = c->state_digest();
      buffer_reader rb(bad);
      try {
        load_state(*c, spec, params, rb, 1);
        ADD_FAILURE() << "a damaged state was loaded";
      } catch (const error& e) {
        EXPECT_EQ(e.code(), errc::state_format) << e.what();
      }
      EXPECT_EQ(c->state_digest(), d0);
    }
  }
}

}  // namespace
}  // namespace babe::kv::test
