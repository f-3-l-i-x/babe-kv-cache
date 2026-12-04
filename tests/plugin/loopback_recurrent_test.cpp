// Loopback equivalence for the recurrent memory (PL-02 for M9): the built-in
// memory_recurrent and the same memory through the C ABI v1 -- in-process
// (sdk::descriptor, no dlopen) and from the loopback .so
// (babe.loopback.recurrent) -- give the same results for one scripted
// session: statuses, placed cells and copy sources, the state rows the
// engine updates through get_r / get_s, positions, seq_rm results, errors
// and the state_write payloads. A state of each path loads into each other
// path (same state_format_id).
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
#include <sstream>
#include <string>
#include <vector>

#include "batch_builder.hpp"
#include "loopback.hpp"
#include "recurrent_test_util.hpp"

namespace babe::kv::test {
namespace {

// Runs the session on one memory and records everything observable.
class recr_tracer {
 public:
  recr_tracer(memory_i& mem, const model_memory_spec& spec, const memory_params& params)
      : mem_(mem), spec_(spec), params_(params) {}

  std::vector<std::string> run() {
    step("decode 0", [&] { decode({{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}}, false); });
    step("decode 1", [&] { decode({{0, 1}, {1, 1}, {2, 1}}, false); });
    step("cp 0 2", [&] { mem_.seq_cp(0, 2, -1, -1); });
    step("decode 2 (cow)", [&] { decode({{5, 2}}, false); });
    step("decode 1+2 (reorder)", [&] { decode({{3, 1}, {6, 2}}, false); });
    step("decode 0 again", [&] { decode({{5, 0}}, false); });
    step("rm partial", [&] { out_ << mem_.seq_rm(0, 2, -1); });
    step("rm behind", [&] { out_ << mem_.seq_rm(0, 50, -1); });
    step("rm -1 partial", [&] { out_ << mem_.seq_rm(-1, 3, -1); });
    step("rm 2 full", [&] { out_ << mem_.seq_rm(2, -1, -1); });
    step("add", [&] { mem_.seq_add(1, -1, -1, 3); });
    step("div", [&] { mem_.seq_div(1, 0, -1, 2); });
    step("cp 1 2", [&] { mem_.seq_cp(1, 2, -1, -1); });
    step("add shared", [&] { mem_.seq_add(2, -1, -1, 1); });
    step("keep 0", [&] { mem_.seq_keep(0); });
    step("decode 1 new", [&] { decode({{0, 1}, {1, 1}}, false); });
    step("bad id", [&] { mem_.seq_cp(0, 7, -1, -1); });
    step("kept after L2", [&] { kept_after_l2(); });
    step("rm all", [&] { out_ << mem_.seq_rm(-1, -1, -1); });
    return trace_;
  }

  [[nodiscard]] std::vector<std::byte> payload(seq_id_t seq = -1) const {
    buffer_writer w;
    mem_.state_write(w, seq);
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
      recr_context_i* r = ctx->recr();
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
              row[d] = row[d] * 0.5F + recr_val(q, last, il, static_cast<uint32_t>(d), is_s);
            }
          }
        }
      }
    } while (ctx->next());
  }

  // A context kept beyond a re-initialisation of its allocator (L2): the
  // host refuses its views on every path, the C ABI included.
  void kept_after_l2() {
    batch_builder b;
    b.add(0, {2}, true);
    batch_allocr balloc;
    balloc.init(b.view(), &mem_, params_.n_seq_max, false);
    memory_context_ptr ctx = mem_.init_batch(balloc, params_.n_ubatch, false);
    out_ << "apply " << ctx->apply();
    recr_context_i* r = ctx->recr();
    const auto views = [&] {
      out_ << " cell " << r->cell(0) << " copy " << r->s_copy(0) << " r "
           << (r->get_r(1).data != nullptr) << " s " << (r->get_s(1).data != nullptr) << " n_seqs "
           << r->n_seqs() << " ub " << ctx->get_ubatch().n_tokens;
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
    uint64_t h = 1469598103934665603ULL;
    for (const std::byte b : p) {
      h = (h ^ static_cast<uint8_t>(b)) * 1099511628211ULL;
    }
    out_ << " | state " << p.size() << ' ' << h;
    mem_.check_invariants();
    trace_.push_back(out_.str());
  }

  memory_i& mem_;
  const model_memory_spec& spec_;
  const memory_params& params_;
  std::ostringstream out_;
  std::vector<std::string> trace_;
};

TEST(LoopbackRecurrent, DirectInProcessAndDlopenAgree) {
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN));
  const factory_ptr direct = reg->find("recurrent");
  const factory_ptr so = reg->find("babe.loopback.recurrent");
  ASSERT_NE(so, nullptr);
  EXPECT_EQ(so->state_format_id, direct->state_format_id);
  EXPECT_EQ(so->caps, direct->caps);
  const memory_factory inproc =
      make_plugin_factory(sdk::descriptor<loopback::recurrent_def>(), nullptr, "in-process");

  const model_memory_spec spec = recr_spec();
  const memory_params params = recr_params(3, 4);
  const std::vector<const memory_factory*> paths = {direct.get(), &inproc, so.get()};
  std::vector<std::unique_ptr<memory_i>> mems;
  std::vector<std::vector<std::string>> traces;
  for (const memory_factory* f : paths) {
    mems.push_back(f->create(spec, params));
    EXPECT_EQ(mems.back()->info().kind, memory_kind::recurrent);
    ASSERT_NE(mems.back()->info().caps & cap_recurrent, 0u);
    recr_tracer t(*mems.back(), spec, params);
    traces.push_back(t.run());
  }
  ASSERT_EQ(traces[0].size(), traces[1].size());
  for (size_t i = 0; i < traces[0].size(); ++i) {
    EXPECT_EQ(traces[1][i], traces[0][i]) << "in-process ABI, step " << i;
    EXPECT_EQ(traces[2][i], traces[0][i]) << "dlopen loopback, step " << i;
  }
  // the session did real work: copies on write, a reorder, refusals
  const std::string all = [&] {
    std::string s;
    for (const std::string& l : traces[0]) {
      s += l + "\n";
    }
    return s;
  }();
  EXPECT_NE(all.find("decode 2 (cow) -> status success | apply 1 seq 2 cell 2 copy 0"),
            std::string::npos)
      << all;
  EXPECT_NE(all.find("rm partial -> 0"), std::string::npos) << all;
  EXPECT_NE(all.find("add shared ->  throws unsupported"), std::string::npos) << all;
  EXPECT_NE(all.find("kept after L2 -> apply 1 cell 2 copy -1 r 1 s 1 n_seqs 1 ub 1 | after L2 "
                     "cell -1 copy -1 r 0 s 0 n_seqs 0 ub 0 apply 0"),
            std::string::npos)
      << all;
}

TEST(LoopbackRecurrent, StatesMoveBetweenAllPaths) {
  const auto reg = memory_registry::with_builtins();
  static_cast<void>(reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN));
  const memory_factory inproc =
      make_plugin_factory(sdk::descriptor<loopback::recurrent_def>(), nullptr, "in-process");
  const std::vector<const memory_factory*> paths = {reg->find("recurrent").get(), &inproc,
                                                    reg->find("babe.loopback.recurrent").get()};
  const model_memory_spec spec = recr_spec();
  const memory_params params = recr_params(3);
  for (const memory_factory* from : paths) {
    const std::unique_ptr<memory_i> a = from->create(spec, params);
    recr_tracer ta(*a, spec, params);
    static_cast<void>(ta.run());
    // the last step cleared everything: refill
    batch_builder b;
    b.add_run(1, 0, 6, true);
    batch_allocr balloc;
    balloc.init(b.view(), a.get(), 3, false);
    memory_context_ptr ctx = a->init_batch(balloc, 16, false);
    ASSERT_TRUE(ctx->apply());
    buffer_writer w;
    save_state(*a, spec, params, w);
    buffer_writer ws;
    save_state(*a, spec, params, ws, 1);
    for (const memory_factory* to : paths) {
      const std::unique_ptr<memory_i> m = to->create(spec, params);
      buffer_reader r(w.data());
      load_state(*m, spec, params, r);
      recr_tracer tm(*m, spec, params);
      EXPECT_EQ(tm.payload(), ta.payload()) << from->name << " -> " << to->name;
      buffer_reader rs(ws.data());
      load_state(*m, spec, params, rs, 2);
      EXPECT_EQ(m->seq_pos_max(2), 5);
      EXPECT_EQ(tm.payload(2), ta.payload(1)) << from->name << " -> " << to->name;
      m->check_invariants();
    }
  }
}

}  // namespace
}  // namespace babe::kv::test
