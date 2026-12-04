// Parameterized conformance suite (docs/plan.md 13.5): every check C-01..C-14
// of tools/conformance against every target:
//   kv.builtin      the built-in kv_cache (registry "kv")
//   kv.inprocess    the same cache through the C ABI without dlopen
//                   (sdk::descriptor of the loopback definition)
//   kv.dlopen       babe.loopback.kv from the loopback plugin library
//   c_minimal_kv    the pure C11 plugin (PL-01: attention parts)
// A check whose capability the target lacks is skipped with the reason
// (e.g. C-14 for c_minimal_kv, C-10 until the state format of M7).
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
    return m;
  }();
  return all;
}

std::vector<std::string> target_keys() {
  return {"kv_builtin", "kv_inprocess", "kv_dlopen", "c_minimal_kv"};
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
// built-in kv on every path runs everything but C-10; c_minimal_kv (no
// CAP_SEQ_ADD / CAP_SHIFT) additionally skips C-14.
TEST(ConformanceCoverage, SkipsAreExplainedByCapabilities) {
  for (const std::string& key : target_keys()) {
    const target& t = targets().at(key);
    for (const check_result& r : conformance::run_all(t, "C-1")) {
      const bool expected_skip = r.id == "C-10" || (key == "c_minimal_kv" && r.id == "C-14");
      EXPECT_EQ(r.result == verdict::skip, expected_skip)
          << key << " " << r.id << ": " << r.skip_reason;
    }
  }
}

}  // namespace
}  // namespace babe::kv::test
