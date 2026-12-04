#include <babe_kv_testkit/shrinker.hpp>

#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

shrink_result shrink_kv_case(const kv_case_config& cfg, std::vector<op> ops,
                             const run_result& failure, const run_options& opt, size_t max_tests) {
  shrink_budget budget;
  budget.max_tests = max_tests;
  const std::string check = failure.check;
  auto fails = [&](const std::vector<op>& cand) {
    const run_result r = run_kv_case(cfg, cand, opt);
    return !r.ok && r.check == check;
  };

  // 1. drop ops (everything after the failing op is irrelevant)
  if (failure.op_index + 1 < ops.size()) {
    std::vector<op> head(ops.begin(),
                         ops.begin() + static_cast<std::ptrdiff_t>(failure.op_index + 1));
    ++budget.tests;
    if (fails(head)) {
      ops = std::move(head);
    }
  }
  const std::function<bool(const std::vector<op>&)> pred = fails;
  ops = ddmin(std::move(ops), pred, budget);

  // 2. drop tokens of decode ops
  for (size_t i = 0; i < ops.size() && !budget.exhausted(); ++i) {
    if (ops[i].k != op::kind::decode || ops[i].tokens.size() < 2) {
      continue;
    }
    const std::function<bool(const std::vector<token>&)> tok_fails =
        [&](const std::vector<token>& toks) {
          std::vector<op> cand = ops;
          cand[i].tokens = toks;
          return fails(cand);
        };
    ops[i].tokens = ddmin(ops[i].tokens, tok_fails, budget);
  }

  // 3. simplify the options of the remaining ops
  for (size_t i = 0; i < ops.size() && !budget.exhausted(); ++i) {
    auto try_variant = [&](const op& variant) {
      if (variant == ops[i] || budget.exhausted()) {
        return;
      }
      std::vector<op> cand = ops;
      cand[i] = variant;
      ++budget.tests;
      if (fails(cand)) {
        ops = std::move(cand);
      }
    };
    op v = ops[i];
    v.n_apply = -1;
    try_variant(v);
    v = ops[i];
    v.embd_all = false;
    try_variant(v);
    v = ops[i];
    v.n_ubatch = 0;
    try_variant(v);
    v = ops[i];
    v.auto_pos = false;
    try_variant(v);
    v = ops[i];
    for (token& t : v.tokens) {
      t.output = false;
    }
    try_variant(v);
  }

  shrink_result res;
  res.result = run_kv_case(cfg, ops, opt);
  res.ops = std::move(ops);
  res.tests = budget.tests;
  return res;
}

std::string kv_reproducer(const kv_case_config& cfg, const std::vector<op>& ops,
                          const std::string& test_name, const std::string& comment) {
  std::ostringstream os;
  if (!comment.empty()) {
    std::istringstream lines(comment);
    std::string line;
    while (std::getline(lines, line)) {
      os << "// " << line << '\n';
    }
  }
  os << "TEST(KvPropertyRepro, " << test_name << ") {\n";
  os << "  namespace tk = babe::kv::testkit;\n";
  os << cfg.to_cpp("cfg");
  os << "  const std::vector<tk::op> ops = {\n";
  for (const op& o : ops) {
    os << "      " << o.to_cpp() << ",\n";
  }
  os << "  };\n";
  os << "  const tk::run_result r = tk::run_kv_case(cfg, ops);\n";
  os << "  EXPECT_TRUE(r.ok) << \"op \" << r.op_index << \" [\" << r.check << \"] \" << "
        "r.message;\n";
  os << "}\n";
  return os.str();
}

}  // namespace babe::kv::testkit
