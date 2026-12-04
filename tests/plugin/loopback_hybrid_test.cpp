// Loopback equivalence for the hybrid memory (PL-02 for M10): the built-in
// memory_hybrid and the same memory through the C ABI v1 -- in-process
// (sdk::descriptor, no dlopen) and from the loopback .so
// (babe.loopback.hybrid) -- give the same results for one scripted session:
// statuses, slot cells and K/V views of the attention layers, recurrent
// cells, copy sources and the rows the engine updates through get_r /
// get_s, positions, seq_rm results (C3, D3), errors and the state_write
// payloads. A state of each path loads into each other path (same
// state_format_id). The C ABI v1 needed no change: a context exposes the
// attention and the recurrent hooks at the same time (docs/abi.md).
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/error.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/plugin_sdk.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/state.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "batch_builder.hpp"
#include "hybrid_test_util.hpp"
#include "loopback.hpp"

namespace babe::kv::test {
namespace {

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ULL) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    h = (h ^ b[i]) * 1099511628211ULL;
  }
  return h;
}

// Runs the session on one memory and records everything observable.
class hyb_tracer {
 public:
  hyb_tracer(memory_i& mem, const model_memory_spec& spec, const memory_params& params)
      : mem_(mem), spec_(spec), params_(params) {}

  std::vector<std::string> run() {
    step("decode 0", [&] { decode({{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}}, false); });
    step("decode 1", [&] { decode({{0, 1}, {1, 1}, {2, 1}}, false); });
    step("cp 0 2", [&] { mem_.seq_cp(0, 2, -1, -1); });
    step("cp partial", [&] { mem_.seq_cp(0, 1, 0, 2); });
    step("decode 2 (cow)", [&] { decode({{5, 2}}, false); });
    step("decode 1+2", [&] { decode({{3, 1}, {6, 2}}, false); });
    step("rm suffix", [&] { out_ << mem_.seq_rm(0, 2, -1); });
    step("rm middle", [&] { out_ << mem_.seq_rm(0, 1, 3); });
    step("rm behind", [&] { out_ << mem_.seq_rm(0, 50, -1); });
    step("rm big id", [&] { out_ << mem_.seq_rm(7, -1, -1); });
    step("rm -1 partial", [&] { out_ << mem_.seq_rm(-1, 3, -1); });
    step("rm -2 empty", [&] { out_ << mem_.seq_rm(-2, 4, 4); });
    step("rm 2 full", [&] { out_ << mem_.seq_rm(2, -1, -1); });
    step("add collide", [&] { mem_.seq_add(1, 3, -1, -2); });
    step("add + shift", [&] {
      mem_.seq_add(1, -1, -1, 3);
      const shift_fn fn = [](int32_t, uint32_t, tensor_view, std::span<const pos_t>,
                             const rope_spec&) {};
      memory_context_ptr up = mem_.init_update(&fn, false);
      out_ << to_string(up->get_status()) << ' ' << up->apply();
    });
    step("keep 0", [&] { mem_.seq_keep(0); });
    step("decode 1 new", [&] { decode({{0, 1}, {1, 1}}, false); });
    step("bad id", [&] { mem_.seq_cp(0, 7, -1, -1); });
    step("kept after L2", [&] { kept_after_l2(); });
    step("rm all", [&] { out_ << mem_.seq_rm(-1, -1, -1); });
    return trace_;
  }

  [[nodiscard]] std::vector<std::byte> payload(seq_id_t seq = -1,
                                               uint32_t flags = state_all) const {
    buffer_writer w;
    mem_.state_write(w, seq, flags);
    return w.data();
  }

 private:
  struct tok {
    pos_t pos;
    seq_id_t seq;
  };

  void decode(const std::vector<tok>& toks, bool embd_all) {
    batch_builder b;
    for (size_t i = 0; i < toks.size(); ++i) {
      b.add(toks[i].pos, {toks[i].seq}, i + 1 == toks.size());
    }
    batch_allocr balloc;
    balloc.init(b.view(), &mem_, params_.n_seq_max, false);
    memory_context_ptr ctx = mem_.init_batch(balloc, params_.n_ubatch, embd_all);
    out_ << "status " << to_string(ctx->get_status());
    if (ctx->get_status() != memory_status::success) {
      return;
    }
    do {
      out_ << " | apply " << ctx->apply();
      const ubatch& ub = ctx->get_ubatch();
      attn_context_i* a = ctx->attn();
      recr_context_i* r = ctx->recr();
      for (int32_t il = 0; il < static_cast<int32_t>(spec_.layers.size()); ++il) {
        if (!a->has_layer(il)) {
          continue;
        }
        const uint32_t n_embd = spec_.n_embd_k_gqa(il);
        std::vector<float> rows(static_cast<size_t>(n_embd) * ub.n_tokens);
        for (uint32_t t = 0; t < ub.n_tokens; ++t) {
          for (uint32_t e = 0; e < n_embd; ++e) {
            rows[t * n_embd + e] = static_cast<float>(ub.pos[t] * 10 + ub.seq_id[t][0]) +
                                   0.01F * static_cast<float>(e + static_cast<uint32_t>(il));
          }
        }
        const tensor_view cur =
            tensor_view::contiguous(rows.data(), dtype::f32, {n_embd, ub.n_tokens, 1, 1});
        out_ << " cpy " << a->cpy_k(il, cur) << a->cpy_v(il, cur);
        for (uint32_t s = 0; s < a->n_stream(); ++s) {
          out_ << " n_kv " << a->get_n_kv(il) << " slots";
          for (const uint32_t c : a->slot_indices(s)) {
            out_ << ' ' << c;
          }
          const tensor_view k = a->get_k(il, s);
          if (k.data != nullptr) {
            out_ << " k " << fnv(k.data, k.nb[2]);
          }
        }
      }
      for (uint32_t k = 0; k < r->n_seqs(); ++k) {
        const seq_id_t q = ub.seq_id_unq[k];
        const int32_t c = r->cell(k);
        out_ << " seq " << q << " cell " << c << " copy " << r->s_copy(k);
        pos_t last = -1;
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
          if (ub.seq_id[i][0] == q) {
            last = ub.pos[i];
          }
        }
        for (int32_t il = 0; il < static_cast<int32_t>(spec_.layers.size()); ++il) {
          if (!r->has_layer(il)) {
            continue;
          }
          for (const bool is_s : {false, true}) {
            const tensor_view t = is_s ? r->get_s(il) : r->get_r(il);
            auto* row = reinterpret_cast<float*>(t.row(c));
            for (int64_t d = 0; d < t.ne[0]; ++d) {
              row[d] = row[d] * 0.5F + static_cast<float>(q * 31 + last * 7 + il * 3 + d) * 0.25F;
            }
          }
        }
      }
    } while (ctx->next());
  }

  // A context kept beyond a re-initialisation of its allocator (L2): the
  // host refuses the views of both parts on every path, the C ABI included.
  void kept_after_l2() {
    batch_builder b;
    b.add(0, {2}, true);
    batch_allocr balloc;
    balloc.init(b.view(), &mem_, params_.n_seq_max, false);
    memory_context_ptr ctx = mem_.init_batch(balloc, params_.n_ubatch, false);
    out_ << "apply " << ctx->apply();
    attn_context_i* a = ctx->attn();
    recr_context_i* r = ctx->recr();
    const auto views = [&] {
      out_ << " cell " << r->cell(0) << " copy " << r->s_copy(0) << " r "
           << (r->get_r(1).data != nullptr) << " s " << (r->get_s(4).data != nullptr) << " k "
           << (a->get_k(0, a->n_stream() - 1).data != nullptr) << " ub "
           << ctx->get_ubatch().n_tokens;
    };
    views();
    batch_builder c;
    c.add(1, {2}, true);
    balloc.init(c.view(), &mem_, params_.n_seq_max, false);
    out_ << " | after L2";
    views();
    out_ << " apply " << ctx->apply();
  }

  void step(const char* what, const std::function<void()>& f) {
    out_.str({});
    out_ << what << " -> ";
    try {
      f();
    } catch (const error& e) {
      out_ << " throws " << to_string(e.code());
    }
    out_ << " | pos";
    for (seq_id_t q = 0; q < static_cast<seq_id_t>(params_.n_seq_max); ++q) {
      out_ << ' ' << mem_.seq_pos_min(q) << '/' << mem_.seq_pos_max(q);
    }
    out_ << " | can_shift " << mem_.get_can_shift() << " | digest " << mem_.state_digest();
    const std::vector<std::byte> p = payload();
    out_ << " | state " << p.size() << ' ' << fnv(p.data(), p.size());
    mem_.check_invariants();
    trace_.push_back(out_.str());
  }

  memory_i& mem_;
  const model_memory_spec& spec_;
  const memory_params& params_;
  std::ostringstream out_;
  std::vector<std::string> trace_;
};

TEST(LoopbackHybrid, DirectInProcessAndDlopenAgree) {
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN));
  const factory_ptr direct = reg->find("hybrid");
  const factory_ptr so = reg->find("babe.loopback.hybrid");
  ASSERT_NE(so, nullptr);
  EXPECT_EQ(so->state_format_id, direct->state_format_id);
  EXPECT_EQ(so->caps, direct->caps);
  const memory_factory inproc =
      make_plugin_factory(sdk::descriptor<loopback::hybrid_def>(), nullptr, "in-process");

  const model_memory_spec spec = hyb_spec();
  for (const bool unified : {false, true}) {
    memory_params params = hyb_params(32, 3, unified);
    params.rs_size = 4;
    const std::vector<const memory_factory*> paths = {direct.get(), &inproc, so.get()};
    std::vector<std::unique_ptr<memory_i>> mems;
    std::vector<std::vector<std::string>> traces;
    for (const memory_factory* f : paths) {
      mems.push_back(f->create(spec, params));
      EXPECT_EQ(mems.back()->info().kind, memory_kind::hybrid);
      hyb_tracer t(*mems.back(), spec, params);
      traces.push_back(t.run());
    }
    ASSERT_EQ(traces[0].size(), traces[1].size());
    ASSERT_EQ(traces[0].size(), traces[2].size());
    for (size_t i = 0; i < traces[0].size(); ++i) {
      EXPECT_EQ(traces[1][i], traces[0][i]) << "in-process ABI, step " << i;
      EXPECT_EQ(traces[2][i], traces[0][i]) << "dlopen loopback, step " << i;
    }
    // the session did real work: copy on write, refusals of C3 and of the
    // hybrid rules, the L2 refusal of both parts
    std::string all;
    for (const std::string& l : traces[0]) {
      all += l + "\n";
    }
    EXPECT_NE(all.find("cp partial ->  throws unsupported"), std::string::npos) << all;
    EXPECT_NE(all.find("rm suffix -> 0"), std::string::npos) << all;
    EXPECT_NE(all.find("rm middle -> 1"), std::string::npos) << all;
    EXPECT_NE(all.find("rm big id -> 0"), std::string::npos) << all;
    EXPECT_NE(all.find("rm -1 partial -> 0"), std::string::npos) << all;
    EXPECT_NE(all.find("rm -2 empty -> 1"), std::string::npos) << all;
    EXPECT_NE(all.find("add collide ->  throws unsupported"), std::string::npos) << all;
    EXPECT_NE(all.find("add + shift -> success 1"), std::string::npos) << all;
    EXPECT_NE(all.find("bad id ->  throws invalid_arg"), std::string::npos) << all;
    EXPECT_NE(all.find("after L2 cell -1 copy -1 r 0 s 0 k 0 ub 0 apply 0"), std::string::npos)
        << all;
    EXPECT_NE(all.find("rm all -> 1 | pos -1/-1 -1/-1 -1/-1"), std::string::npos) << all;
  }
}

TEST(LoopbackHybrid, StatesMoveBetweenAllPaths) {
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN));
  const memory_factory inproc =
      make_plugin_factory(sdk::descriptor<loopback::hybrid_def>(), nullptr, "in-process");
  const std::vector<const memory_factory*> paths = {reg->find("hybrid").get(), &inproc,
                                                    reg->find("babe.loopback.hybrid").get()};
  const model_memory_spec spec = hyb_spec();
  const memory_params params = hyb_params(32, 3, true);
  for (const memory_factory* from : paths) {
    const std::unique_ptr<memory_i> a = from->create(spec, params);
    hyb_engine ea(*a, spec, params);
    ASSERT_EQ(ea.run(1, 0, 6), memory_status::success);
    ASSERT_EQ(ea.run(0, 0, 3), memory_status::success);
    buffer_writer w;
    save_state(*a, spec, params, w);
    buffer_writer ws;
    save_state(*a, spec, params, ws, 1, state_partial_only);
    hyb_tracer ta(*a, spec, params);
    for (const memory_factory* to : paths) {
      const std::unique_ptr<memory_i> m = to->create(spec, params);
      buffer_reader r(w.data());
      load_state(*m, spec, params, r);
      hyb_tracer tm(*m, spec, params);
      EXPECT_EQ(tm.payload(), ta.payload()) << from->name << " -> " << to->name;
      // a checkpoint of sequence 1 at 5, restored after 4 more tokens: the
      // attention part is truncated in the same call on every path
      hyb_engine em(*m, spec, params);
      ASSERT_EQ(em.run(1, 6, 4), memory_status::success);
      buffer_reader rs(ws.data());
      load_state(*m, spec, params, rs, 1, state_partial_only);
      EXPECT_EQ(m->seq_pos_max(1), 5);
      EXPECT_EQ(tm.payload(1), ta.payload(1)) << from->name << " -> " << to->name;
      m->check_invariants();
    }
  }
}

}  // namespace
}  // namespace babe::kv::test
