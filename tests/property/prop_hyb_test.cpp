// P-HYB, and P-ATOM / P-STATE on the hybrid memory (docs/plan.md 13.4):
//
//   P-HYB     H1 (seq_pos_max(attn) == seq_pos_max(recr) for every sequence)
//             after every operation and every applied ubatch, including the
//             partial restore of a checkpoint; a rejection leaves BOTH parts
//             unchanged (digest and state_write of the composite, and the
//             attention child is never reached by a refused seq_rm, C3);
//             toy_hybrid equals forward_full in random sessions (several
//             sequences, seq_cp branches, whole-sequence removal, partial
//             restores, refused suffix cuts).
//   S-07      seq_rm(-1, p0, p1) through the composite: all or nothing (D3),
//             also for random contents.
//   model     random op sequences against memory_hybrid and shadow_hybrid
//             (run_hybr_case): the attention child cell by cell, the
//             recurrent child state by state, data, masks, V1-V5, L1 / L2.
//   P-ATOM    every failed_prepare and every refused or throwing operation
//             (also those that only one child or only H1 refuses) leaves
//             state_digest and state_write unchanged.
//   P-STATE   roundtrips and checkpoints through the host envelope (whole,
//             sequence and partial states, damaged blobs, wrong targets).
// The risky cases are counted and asserted: suffix cuts refused by the
// recurrent part, attention-only removals, shared states (copy-on-write),
// full attention caches, partial restores that truncate the attention part.
#include <gtest/gtest.h>

#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/io.hpp>
#include <babe_kv/memory_hybrid.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv_ref/toy_hybrid.hpp>
#include <babe_kv_testkit/env.hpp>
#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/property.hpp>
#include <babe_kv_testkit/rng.hpp>
#include <babe_kv_testkit/shadow_hybrid.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "prop_util.hpp"

namespace babe::kv::testkit {
namespace {

property_spec hyb_spec(const char* name) {
  property_spec spec;
  spec.name = name;
  spec.space.pct_hybrid = 100;
  spec.space.seq_max = 4;
  spec.space.kv_min = 6;
  spec.space.kv_max = 32;
  spec.space.pct_types = 15;
  spec.space.pct_v_trans = 10;
  spec.gen.n_ops = 80;
  spec.gen.pct_shared = 40;
  return spec;
}

std::vector<std::byte> payload_of(const memory_i& m, seq_id_t seq = -1,
                                  uint32_t flags = state_all) {
  buffer_writer w;
  m.state_write(w, seq, flags);
  return w.take();
}

float max_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return std::numeric_limits<float>::infinity();
  }
  float m = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    m = std::fmax(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

constexpr float tol = 1e-5F;  // S-32, f32

void expect_h1(const memory_hybrid& m, const std::string& where) {
  for (seq_id_t q = 0; q < static_cast<seq_id_t>(m.params().n_seq_max); ++q) {
    ASSERT_EQ(m.get_mem_attn()->seq_pos_max(q), m.get_mem_recr()->seq_pos_max(q))
        << where << ": H1 broken for sequence " << q;
  }
  m.check_invariants();
}

// --- model-based properties ---------------------------------------------------

TEST(PropHyb, ModelBased) {
  const property_report rep = check_property(hyb_spec("PropHyb_Model"));
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.decode_ok, 0U);
    EXPECT_GT(rep.stats.multi_ubatch, 0U);
    EXPECT_GT(rep.stats.partial_applies, 0U);
    EXPECT_GT(rep.stats.shared_tokens, 0U);  // shared tails of sequences in sync
    EXPECT_GT(rep.stats.rec_zeroed, 0U);
    EXPECT_GT(rep.stats.rec_copies, rep.cases / 2);  // copy-on-write of a shared state
    EXPECT_GT(rep.stats.rec_moved, 0U);
    EXPECT_GT(rep.stats.cache_full, rep.cases / 2);  // full attention caches
    EXPECT_GT(rep.stats.swa_evictions, 0U);
    EXPECT_GT(rep.stats.hyb_rm_cut_refused,
              2 * rep.cases);  // partial seq_rm refused by the recurrent part
    EXPECT_GT(rep.stats.hyb_rm_attn_only, rep.cases);  // prefix / middle ranges
    EXPECT_GT(rep.stats.hyb_rm_neg, 0U);
    EXPECT_GT(rep.stats.hyb_h1_refused, rep.cases / 4);
    EXPECT_GT(rep.stats.hyb_keep_streams, 0U);
    EXPECT_GT(rep.stats.updates_applied, 0U);
    EXPECT_GT(rep.stats.stale_refused, 0U);  // L1 / L2
    EXPECT_GT(rep.stats.data_checks, 0U);
    EXPECT_GT(rep.stats.h1_checks, rep.stats.ops);  // after every op and every ubatch
  }
}

TEST(PropHyb, AtomRefusalsChangeNeitherPart) {
  property_spec spec = hyb_spec("PropHyb_Atom");
  spec.gen.pct_invalid = 20;
  spec.gen.w_rm = 24;
  spec.gen.w_cp = 14;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.failed_prepare, 0U);
    EXPECT_GT(rep.stats.invalid_batch, 0U);
    EXPECT_GT(rep.stats.invalid_arg, 0U);
    EXPECT_GT(rep.stats.unsupported, 0U);
    EXPECT_GT(rep.stats.child_only_errors, 0U);          // refused by exactly one child
    EXPECT_GT(rep.stats.hyb_h1_refused, rep.cases / 4);  // refused by H1 alone
    EXPECT_GT(rep.stats.rec_rm_refused, 2 * rep.cases);
    EXPECT_GT(rep.stats.blocked_by_shift, 0U);  // V5
  }
}

TEST(PropHyb, StateRoundtripsAndPartialRestores) {
  property_spec spec = hyb_spec("PropHyb_State");
  spec.gen.w_state = 6;
  spec.gen.w_ckpt = 10;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.state_saves, 0U);
    EXPECT_GT(rep.stats.state_loads, 0U);
    EXPECT_GT(rep.stats.state_load_errors, 0U);            // mismatch, H1, bad ids, damaged blobs
    EXPECT_GT(rep.stats.partial_reads, rep.cases / 2);     // checkpoint restores
    EXPECT_GT(rep.stats.base_truncations, rep.cases / 4);  // ... truncating the attention part
  }
}

TEST(PropHyb, WindowedAttentionPart) {
  property_spec spec = hyb_spec("PropHyb_Window");
  spec.space.pct_swa = 100;
  spec.gen.w_ckpt = 6;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.swa_evictions, 0U);
    EXPECT_GT(rep.stats.partial_reads, 0U);  // a checkpoint holds the window (S-78)
    EXPECT_GT(rep.stats.hyb_rm_cut_refused, 0U);
  }
}

// S-07 row of P-HYB: seq_rm with a negative id through the composite is all
// or nothing (D3), whatever the memory holds
TEST(PropHyb, NegativeIdsAreAllOrNothing) {
  property_spec spec = hyb_spec("PropHyb_NegativeIds");
  spec.gen.w_rm = 30;
  const property_report rep = check_property(spec);
  if (enough_cases(rep)) {
    EXPECT_GT(rep.stats.hyb_rm_neg, rep.cases);
  }
  // every range against random contents, written from S-07 / S-69 (6)
  const uint32_t n_cases = std::min<uint32_t>(env_iters(), 100);
  uint32_t accepted = 0;
  uint32_t refused = 0;
  for (uint32_t c = 0; c < n_cases; ++c) {
    kv_case_config cfg;
    cfg.hybrid = true;
    cfg.n_layer = 2;
    cfg.kv_size = 32;
    cfg.n_seq_max = 3;
    cfg.unified = c % 2 == 0;
    cfg.n_ubatch = 8;
    rng r(env_seed() + c);
    for (const pos_t p0 : {-1, 0, 1, 3}) {
      for (const pos_t p1 : {-1, 0, 2, 3, 50}) {
        memory_hybrid m(cfg.spec(), cfg.params());
        batch_allocr balloc;
        for (seq_id_t s = 0; s < 3; ++s) {
          const uint32_t n = r.below(6);
          if (n == 0) {
            continue;
          }
          std::vector<pos_t> pos(n);
          std::vector<int32_t> n_seq(n, 1);
          std::vector<const seq_id_t*> ids(n, &s);
          std::vector<int8_t> out(n, 1);
          for (uint32_t i = 0; i < n; ++i) {
            pos[i] = static_cast<pos_t>(i);
          }
          const batch_view v{n, pos.data(), n_seq.data(), ids.data(), out.data()};
          balloc.init(v, &m, cfg.n_seq_max, false);
          memory_context_ptr ctx = m.init_batch(balloc, cfg.n_ubatch, false);
          ASSERT_EQ(ctx->get_status(), memory_status::success);
          do {
            ASSERT_TRUE(ctx->apply());
          } while (ctx->next());
        }
        const std::vector<std::byte> before = payload_of(m);
        const pos_t a = p0 < 0 ? 0 : p0;
        const pos_t b = p1 < 0 ? std::numeric_limits<pos_t>::max() : p1;
        const bool want = a == b || (a == 0 && b == std::numeric_limits<pos_t>::max());
        for (const seq_id_t neg : {-1, -2}) {
          ASSERT_EQ(m.can_seq_rm(neg, p0, p1), want) << neg << " " << p0 << " " << p1;
        }
        ASSERT_EQ(m.seq_rm(-1, p0, p1), want) << p0 << " " << p1;
        expect_h1(m, "seq_rm(-1, ...)");
        if (!want || a == b) {
          EXPECT_EQ(payload_of(m), before) << p0 << " " << p1;
          refused += want ? 0U : 1U;
        } else {
          ++accepted;
          EXPECT_EQ(m.get_breakdown().cells_used, 0U);
        }
      }
    }
  }
  EXPECT_GT(accepted, 0U);
  EXPECT_GT(refused, 0U);
}

// --- P-HYB: toy_hybrid == forward_full in random sessions -----------------------

TEST(PropHyb, ToyHybridEqualsForwardFull) {
  const uint32_t n_cases = std::max<uint32_t>(1, env_iters() / 4);
  uint64_t decodes = 0;
  uint64_t branches = 0;
  uint64_t removals = 0;
  uint64_t cuts_refused = 0;
  uint64_t restores = 0;
  uint64_t restores_refused = 0;
  for (uint32_t c = 0; c < n_cases; ++c) {
    const uint64_t seed = env_seed() + 0x48594252ULL + c;
    rng r(seed);
    ref::toy_hybrid_config tc;
    tc.n_embd = 32;
    tc.n_head = 2;
    tc.n_head_kv = 1;
    tc.head_dim = 16;
    tc.rope.n_rot = 16;
    tc.n_ff = 32;
    tc.recurrent =
        r.percent(50) ? std::vector<bool>{false, true} : std::vector<bool>{true, false, true};
    if (r.percent(30)) {
      tc.swa = swa_type::standard;
      tc.n_swa = 3 + r.below(6);
    }
    tc.seed = seed;
    const ref::toy_hybrid toy(tc);
    memory_params p;
    p.kv_size = 256;
    p.n_seq_max = 2 + r.below(2);
    p.unified = r.percent(50);
    p.n_ubatch = 1 + r.below(8);
    p.type_k = dtype::f32;
    p.type_v = dtype::f32;
    memory_hybrid mem(toy.spec(), p);
    batch_allocr balloc;
    ref::toy_hybrid_options opt;
    opt.n_seq_max = p.n_seq_max;
    opt.n_ubatch = p.n_ubatch;
    const std::string trace = "case " + std::to_string(c) + " seed " + hex(seed) + " (" +
                              (p.unified ? "unified" : "streams") + ", n_ubatch " +
                              std::to_string(p.n_ubatch) + ")";
    SCOPED_TRACE(trace);
    std::vector<std::vector<int32_t>> hist(p.n_seq_max);
    struct ckpt {
      std::vector<int32_t> hist;
      std::vector<std::byte> blob;
    };
    std::map<seq_id_t, ckpt> ckpts;
    for (int step = 0; step < 24; ++step) {
      const auto s = static_cast<seq_id_t>(r.below(p.n_seq_max));
      const uint32_t w = r.below(100);
      if (w < 45) {
        // decode one or two sequences, interleaved
        std::vector<ref::toy_hybrid_token> batch;
        std::vector<seq_id_t> who{s};
        if (r.percent(40)) {
          who.push_back(static_cast<seq_id_t>((s + 1) % static_cast<seq_id_t>(p.n_seq_max)));
        }
        std::vector<uint32_t> left;
        for (size_t k = 0; k < who.size(); ++k) {
          left.push_back(1 + r.below(6));
        }
        for (const seq_id_t q : who) {
          if (hist[static_cast<size_t>(q)].size() > 60) {
            // keep the sessions short: the sequence starts over
            ASSERT_TRUE(mem.seq_rm(q, -1, -1));
            hist[static_cast<size_t>(q)].clear();
          }
        }
        bool any = true;
        while (any) {
          any = false;
          for (size_t k = 0; k < who.size(); ++k) {
            if (left[k] == 0) {
              continue;
            }
            --left[k];
            any = true;
            auto& h = hist[static_cast<size_t>(who[k])];
            h.push_back(static_cast<int32_t>(r.below(64)));
            batch.push_back({h.back(), static_cast<pos_t>(h.size() - 1), {who[k]}, true});
          }
        }
        const ref::toy_hybrid_result res = toy.decode(mem, balloc, batch, opt);
        ASSERT_EQ(res.status, memory_status::success);
        for (size_t i = 0; i < batch.size(); ++i) {
          const auto& h = hist[static_cast<size_t>(batch[i].seqs[0])];
          const auto full = toy.forward_full(std::vector<int32_t>(
              h.begin(), h.begin() + static_cast<ptrdiff_t>(batch[i].pos) + 1));
          ASSERT_LE(max_err(res.out[i], full.back()), tol) << "token " << i << " step " << step;
        }
        ++decodes;
      } else if (w < 55) {
        // a branch: dst becomes a copy of src (copy-on-write of the state)
        const auto dst = static_cast<seq_id_t>(r.below(p.n_seq_max));
        mem.seq_cp(s, dst, -1, -1);
        hist[static_cast<size_t>(dst)] = hist[static_cast<size_t>(s)];
        branches += s != dst ? 1U : 0U;
      } else if (w < 63) {
        ASSERT_TRUE(mem.seq_rm(s, -1, -1));
        hist[static_cast<size_t>(s)].clear();
        ++removals;
      } else if (w < 73) {
        // a suffix cut through the state: refused, nothing changes
        const auto n = static_cast<pos_t>(hist[static_cast<size_t>(s)].size());
        if (n >= 2) {
          const std::vector<std::byte> before = payload_of(mem);
          const auto p0 = static_cast<pos_t>(1 + r.below(static_cast<uint32_t>(n - 1)));
          ASSERT_FALSE(mem.seq_rm(s, p0, -1));
          ASSERT_EQ(payload_of(mem), before);
          ++cuts_refused;
        }
      } else if (w < 85) {
        // a checkpoint of the partial state
        if (!hist[static_cast<size_t>(s)].empty()) {
          ckpts[s] = ckpt{hist[static_cast<size_t>(s)], payload_of(mem, s, state_partial_only)};
        }
      } else {
        // restore a checkpoint into its sequence (atomic: the attention part
        // is truncated in the same call) if the sequence still continues it
        const auto it = ckpts.find(s);
        if (it == ckpts.end()) {
          continue;
        }
        auto& h = hist[static_cast<size_t>(s)];
        const auto& ch = it->second.hist;
        const bool continues = h.size() >= ch.size() && std::equal(ch.begin(), ch.end(), h.begin());
        const std::vector<std::byte> before = payload_of(mem);
        buffer_reader rd(it->second.blob);
        bool ok = true;
        try {
          mem.state_read(rd, s, state_partial_only);
        } catch (const error& e) {
          ok = false;
          ASSERT_EQ(e.code(), errc::state_mismatch);
          ASSERT_EQ(payload_of(mem), before) << "a refused restore changed the memory";
          ++restores_refused;
        }
        // positions decide: the attention part must hold the restored
        // position; a windowed attention part is restored from the checkpoint
        // (S-78), so the read always succeeds
        const bool windowed = tc.swa != swa_type::none;
        ASSERT_EQ(ok, windowed || h.size() >= ch.size())
            << "restore of " << ch.size() << " into " << h.size();
        if (ok && windowed) {
          h = ch;
          ++restores;
        } else if (ok) {
          if (!continues) {
            // another history at the same positions: restore it fully again
            // (the engine only restores a checkpoint of its own prompt)
            ASSERT_TRUE(mem.seq_rm(s, -1, -1));
            h.clear();
          } else {
            h.resize(ch.size());
            ++restores;
          }
        }
      }
      expect_h1(mem, trace + " step " + std::to_string(step));
      for (seq_id_t q = 0; q < static_cast<seq_id_t>(p.n_seq_max); ++q) {
        ASSERT_EQ(mem.seq_pos_max(q), static_cast<pos_t>(hist[static_cast<size_t>(q)].size()) - 1)
            << "seq " << q << " step " << step;
      }
    }
  }
  if (n_cases >= 25) {
    EXPECT_GT(decodes, n_cases * 5U);
    EXPECT_GT(branches, n_cases / 2U);
    EXPECT_GT(removals, n_cases / 2U);
    EXPECT_GT(cuts_refused, n_cases / 2U);
    EXPECT_GT(restores, n_cases / 4U);
    EXPECT_GT(restores_refused, 0U);
  }
}

// --- harness ---------------------------------------------------------------------

// Every hybrid fault of the model must be found (otherwise the checks above
// would be vacuous), and the shrinker must reduce the failing case.
TEST(PropHybHarness, OracleFaultsAreDetected) {
  struct fault_case {
    shadow_fault fault;
    const char* name;
    bool streams;   // needs several streams
    bool restores;  // needs checkpoints
  };
  const std::vector<fault_case> faults{
      {shadow_fault::hyb_one_sided_rm, "hyb_one_sided_rm", false, false},
      {shadow_fault::hyb_keep_one_stream, "hyb_keep_one_stream", true, false},
      {shadow_fault::hyb_cp_partial, "hyb_cp_partial", false, false},
      {shadow_fault::hyb_no_truncate, "hyb_no_truncate", false, true},
  };
  for (const fault_case& f : faults) {
    SCOPED_TRACE(f.name);
    property_spec spec = hyb_spec("PropHybHarness");
    spec.n_cases = 200;
    spec.seed = 1;
    if (f.streams) {
      spec.space.pct_unified = 0;
      spec.gen.w_keep = 12;
    }
    if (f.restores) {
      spec.gen.w_ckpt = 12;
    }
    spec.run.fault = f.fault;
    const property_report rep = run_kv_property(spec);
    ASSERT_FALSE(rep.ok) << "the fault was not detected";
    EXPECT_LE(rep.shrunk.ops.size(), rep.ops.size());
    EXPECT_LE(rep.shrunk.ops.size(), 12U) << rep.describe();
    EXPECT_NE(rep.reproducer.find("cfg.hybrid = true;"), std::string::npos);
  }
}

TEST(PropHybHarness, ReproducerConfigRoundtrips) {
  kv_case_config cfg;
  cfg.hybrid = true;
  cfg.n_seq_max = 3;
  cfg.rs_size = 5;
  cfg.n_layer = 3;
  cfg.kv_size = 16;
  const std::string code = cfg.to_cpp("cfg");
  EXPECT_NE(code.find("cfg.hybrid = true;"), std::string::npos);
  EXPECT_NE(code.find("cfg.rs_size = 5;"), std::string::npos);
  EXPECT_NE(cfg.describe().find("hybrid=true rs_size=5"), std::string::npos);
  const model_memory_spec spec = cfg.spec();
  EXPECT_EQ(spec.classify(), memory_kind::hybrid);
  EXPECT_EQ(spec.layers[0].kind, layer_kind::attn_full);
  EXPECT_EQ(spec.layers[1].kind, layer_kind::recurrent);
  EXPECT_EQ(spec.layers[2].kind, layer_kind::attn_full);
  EXPECT_EQ(spec.layers[1].n_embd_r, 4U);
  // the plan's example in the model and the memory: after 10 tokens
  // seq_rm(0, 9, -1) is refused, a prefix range changes the attention part only
  const std::vector<op> ops{op::decode({{0, {0}, false},
                                        {1, {0}, false},
                                        {2, {0}, false},
                                        {3, {0}, false},
                                        {4, {0}, false},
                                        {5, {0}, false},
                                        {6, {0}, false},
                                        {7, {0}, false},
                                        {8, {0}, false},
                                        {9, {0}, true}}),
                            op::rm(0, 9, -1),
                            op::rm(0, 0, 3),
                            op::cp(0, 1, 2, 5),
                            op::cp(0, 1, -1, -1),
                            op::decode({{10, {1}, true}}),
                            op::rm(-1, 2, -1),
                            op::rm(-1, -1, -1)};
  const run_result r = run_kv_case(cfg, ops);
  EXPECT_TRUE(r.ok) << r.check << ": " << r.message;
  EXPECT_EQ(r.stats.hyb_rm_cut_refused, 1U);
  EXPECT_EQ(r.stats.hyb_rm_attn_only, 1U);
  EXPECT_EQ(r.stats.hyb_h1_refused, 1U);  // the partial seq_cp
  EXPECT_EQ(r.stats.rec_copies, 1U);
  EXPECT_EQ(r.stats.hyb_rm_neg, 2U);
}

}  // namespace
}  // namespace babe::kv::testkit
