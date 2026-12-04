// Loopback equivalence (docs/plan.md 11.4 "Loopback", 13.5): the built-in kv
// cache and the same cache through the C ABI v1 -- in-process
// (sdk::descriptor, no dlopen) and from the loopback .so -- must behave
// identically for the same operations: results, error codes, ubatches, slot
// cells, n_kv, masks, K/V bytes (via state_digest), positions and
// invariants. The ops come from the testkit generator (random
// configurations: unified / multi-stream, SWA, f16 / q8_0, v_trans, padding,
// RoPE; invalid ops included).
#include "loopback.hpp"

#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/plugin_sdk.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/op_generator.hpp>
#include <babe_kv_testkit/rng.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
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
  tracer(memory_i& mem, const kv_case_config& cfg) : mem_(mem), cfg_(cfg), spec_(cfg.spec()) {}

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
    }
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

}  // namespace
}  // namespace babe::kv::test
