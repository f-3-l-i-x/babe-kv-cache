// Parameterized conformance suite (docs/plan.md 13.5): every check C-01..C-15
// of tools/conformance against every target:
//   kv.builtin      the built-in kv_cache (registry "kv")
//   kv.inprocess    the same cache through the C ABI without dlopen
//                   (sdk::descriptor of the loopback definition)
//   kv.dlopen       babe.loopback.kv from the loopback plugin library
//   c_minimal_kv    the pure C11 plugin (PL-01: attention parts)
//   kv_iswa.*       the built-in kv_cache_iswa on the same three paths
//                   (registry "kv_iswa", in-process ABI, babe.loopback.kv_iswa)
//   recurrent.*     the built-in memory_recurrent on the same three paths
//                   (registry "recurrent", in-process ABI,
//                   babe.loopback.recurrent; expectations: semantics.md S-72)
//   hybrid.*        the built-in memory_hybrid on the same three paths
//                   (registry "hybrid", in-process ABI, babe.loopback.hybrid;
//                   expectations: semantics.md S-84)
// A check whose capability the target lacks is skipped with the reason
// (C-10 and C-14 for c_minimal_kv: no CAP_STATE_IO, CAP_SEQ_ADD, CAP_SHIFT).
#include <gtest/gtest.h>

#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/plugin_sdk.hpp>
#include <babe_kv/registry.hpp>

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "loopback.hpp"
#include <babe_kv_conformance/suite.hpp>

namespace babe::kv::test {
namespace {

using conformance::check_result;
using conformance::target;
using conformance::verdict;

const std::map<std::string, target>& targets() {
  static const std::map<std::string, target> all = [] {
    static const auto reg = memory_registry::with_builtins();
    static_cast<void>(reg->load_plugin(BABE_KV_LOOPBACK_PLUGIN));
    static_cast<void>(reg->load_plugin(BABE_KV_C_MINIMAL_PLUGIN));
    std::map<std::string, target> m;
    m["kv_builtin"] = target{"kv (builtin)", reg->find("kv")};
    m["kv_inprocess"] = target{"kv (in-process ABI)",
                               std::make_shared<const memory_factory>(make_plugin_factory(
                                   sdk::descriptor<loopback::kv_def>(), nullptr, "in-process"))};
    m["kv_dlopen"] = target{"babe.loopback.kv (dlopen)", reg->find("babe.loopback.kv")};
    m["c_minimal_kv"] = target{"babe.c_minimal_kv (dlopen)", reg->find("babe.c_minimal_kv")};
    m["kv_iswa_builtin"] = target{"kv_iswa (builtin)", reg->find("kv_iswa")};
    m["kv_iswa_inprocess"] =
        target{"kv_iswa (in-process ABI)",
               std::make_shared<const memory_factory>(make_plugin_factory(
                   sdk::descriptor<loopback::kv_iswa_def>(), nullptr, "in-process"))};
    m["kv_iswa_dlopen"] =
        target{"babe.loopback.kv_iswa (dlopen)", reg->find("babe.loopback.kv_iswa")};
    m["recurrent_builtin"] = target{"recurrent (builtin)", reg->find("recurrent")};
    m["recurrent_inprocess"] =
        target{"recurrent (in-process ABI)",
               std::make_shared<const memory_factory>(make_plugin_factory(
                   sdk::descriptor<loopback::recurrent_def>(), nullptr, "in-process"))};
    m["recurrent_dlopen"] =
        target{"babe.loopback.recurrent (dlopen)", reg->find("babe.loopback.recurrent")};
    m["hybrid_builtin"] = target{"hybrid (builtin)", reg->find("hybrid")};
    m["hybrid_inprocess"] =
        target{"hybrid (in-process ABI)",
               std::make_shared<const memory_factory>(make_plugin_factory(
                   sdk::descriptor<loopback::hybrid_def>(), nullptr, "in-process"))};
    m["hybrid_dlopen"] = target{"babe.loopback.hybrid (dlopen)", reg->find("babe.loopback.hybrid")};
    return m;
  }();
  return all;
}

std::vector<std::string> target_keys() {
  return {"kv_builtin",          "kv_inprocess",      "kv_dlopen",      "c_minimal_kv",
          "kv_iswa_builtin",     "kv_iswa_inprocess", "kv_iswa_dlopen", "recurrent_builtin",
          "recurrent_inprocess", "recurrent_dlopen",  "hybrid_builtin", "hybrid_inprocess",
          "hybrid_dlopen"};
}

std::vector<std::string> check_ids() {
  std::vector<std::string> ids;
  for (const conformance::check_info& c : conformance::checks()) {
    ids.push_back(c.id);
  }
  return ids;
}

class Conformance : public ::testing::TestWithParam<std::tuple<std::string, std::string>> {};

TEST_P(Conformance, Check) {
  const auto& [key, id] = GetParam();
  const target& t = targets().at(key);
  ASSERT_NE(t.factory, nullptr) << key;
  const check_result r = conformance::run_check(id, t);
  for (const std::string& n : r.notes) {
    RecordProperty("note", n);
  }
  if (r.result == verdict::skip) {
    GTEST_SKIP() << r.skip_reason;
  }
  std::string all;
  for (const std::string& f : r.failures) {
    all += "\n  - " + f;
  }
  EXPECT_EQ(r.result, verdict::pass) << t.label << " " << r.id << " " << r.title << all;
}

std::string param_name(const ::testing::TestParamInfo<std::tuple<std::string, std::string>>& info) {
  std::string id = std::get<1>(info.param);
  std::erase(id, '-');
  return std::get<0>(info.param) + "_" + id;
}

INSTANTIATE_TEST_SUITE_P(Matrix, Conformance,
                         ::testing::Combine(::testing::ValuesIn(target_keys()),
                                            ::testing::ValuesIn(check_ids())),
                         param_name);

// The expected skips are exactly the ones the capabilities explain: the
// built-in kv, kv_iswa, recurrent and hybrid on every path run everything
// (C-10 since M7);
// c_minimal_kv
// (no CAP_STATE_IO, CAP_SEQ_ADD, CAP_SHIFT) skips C-10 and C-14. Every check
// id is covered (C-01..C-15), so a check that starts skipping is caught.
TEST(ConformanceCoverage, SkipsAreExplainedByCapabilities) {
  for (const std::string& key : target_keys()) {
    const target& t = targets().at(key);
    for (const check_result& r : conformance::run_all(t)) {
      const bool expected_skip = key == "c_minimal_kv" && (r.id == "C-10" || r.id == "C-14");
      EXPECT_EQ(r.result == verdict::skip, expected_skip)
          << key << " " << r.id << ": " << r.skip_reason;
    }
  }
}

// Both stream layouts run where the check uses more than one sequence: one
// unified stream and one stream per sequence (S-42 (1)). A wrapper of the
// built-in kv records the layouts it was created with; c_minimal_kv (no
// CAP_MULTI_STREAM) reports the multi-stream layout as skipped.
TEST(ConformanceCoverage, MultiStreamLayoutRuns) {
  struct seen_layouts {
    bool unified = false;
    bool multi_stream = false;
    bool single_stream = false;
  };
  const auto seen = std::make_shared<seen_layouts>();
  const target& builtin = targets().at("kv_builtin");
  auto f = std::make_shared<memory_factory>(*builtin.factory);
  f->create = [inner = builtin.factory, seen](const model_memory_spec& spec,
                                              const memory_params& p) {
    if (p.unified) {
      seen->unified = true;
    } else if (p.n_seq_max > 1) {
      seen->multi_stream = true;
    } else {
      seen->single_stream = true;
    }
    return inner->create(spec, p);
  };
  const target recording{"kv (recording)", f};
  for (const char* id : {"C-03", "C-07", "C-13"}) {
    *seen = seen_layouts{};
    const check_result r = conformance::run_check(id, recording);
    EXPECT_EQ(r.result, verdict::pass) << id;
    EXPECT_TRUE(seen->unified) << id;
    EXPECT_TRUE(seen->multi_stream) << id;
  }
  const check_result c07 = conformance::run_check("C-07", targets().at("c_minimal_kv"));
  bool noted = false;
  for (const std::string& n : c07.notes) {
    noted = noted || n.find("layout skipped: multi-stream") != std::string::npos;
  }
  EXPECT_TRUE(noted) << "c_minimal_kv C-07 has no 'layout skipped: multi-stream' note";
}

}  // namespace
}  // namespace babe::kv::test
