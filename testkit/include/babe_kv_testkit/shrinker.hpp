// shrinker: delta-debugging minimiser for failing op sequences and the C++
// reproducer printer (docs/plan.md 13.1 "shrinker").
//
// ddmin() is Zeller's ddmin over any element type: it returns a 1-minimal
// subsequence for which the predicate still holds (removing any single
// element makes it pass), within a budget of predicate calls.
// shrink_kv_case() applies it to the ops of a failing kv case (keeping the
// same check id, so the shrinker does not drift to another failure), then to
// the tokens of every decode op, then simplifies the remaining decode
// options. kv_reproducer() prints the result as a GoogleTest case that uses
// the testkit API.
#pragma once

#include <babe_kv_testkit/kv_runner.hpp>
#include <babe_kv_testkit/op.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace babe::kv::testkit {

/// Budget and counters of a minimisation.
struct shrink_budget {
  size_t max_tests = 4000;  // predicate calls
  size_t tests = 0;         // used so far
  [[nodiscard]] bool exhausted() const noexcept { return tests >= max_tests; }
};

/// 1-minimal subsequence of `items` for which `fails` is true. `fails(items)`
/// must hold on entry (otherwise `items` is returned unchanged).
template <class T>
std::vector<T> ddmin(std::vector<T> items, const std::function<bool(const std::vector<T>&)>& fails,
                     shrink_budget& budget) {
  size_t n = 2;
  while (items.size() >= 2 && !budget.exhausted()) {
    const size_t len = items.size();
    const size_t chunk = (len + n - 1) / n;
    bool reduced = false;
    // try each chunk alone, then each complement
    for (int pass = 0; pass < 2 && !reduced; ++pass) {
      for (size_t start = 0; start < len && !reduced && !budget.exhausted(); start += chunk) {
        const size_t stop = start + chunk < len ? start + chunk : len;
        std::vector<T> cand;
        if (pass == 0) {
          cand.assign(items.begin() + static_cast<std::ptrdiff_t>(start),
                      items.begin() + static_cast<std::ptrdiff_t>(stop));
        } else {
          cand.assign(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(start));
          cand.insert(cand.end(), items.begin() + static_cast<std::ptrdiff_t>(stop), items.end());
        }
        if (cand.empty() || cand.size() == len) {
          continue;
        }
        ++budget.tests;
        if (fails(cand)) {
          items = std::move(cand);
          n = pass == 0 ? 2 : (n > 2 ? n - 1 : 2);
          reduced = true;
        }
      }
    }
    if (!reduced) {
      if (n >= len) {
        break;  // 1-minimal: no single element can be removed
      }
      n = 2 * n < len ? 2 * n : len;
    }
  }
  return items;
}

struct shrink_result {
  std::vector<op> ops;
  run_result result;  // the failure of the minimised sequence
  size_t tests = 0;   // runner calls
};

/// Minimises a failing case; `failure` is the result of the full run.
[[nodiscard]] shrink_result shrink_kv_case(const kv_case_config& cfg, std::vector<op> ops,
                                           const run_result& failure, const run_options& opt = {},
                                           size_t max_tests = 4000);

/// A GoogleTest case that replays `ops` on `cfg` with the testkit runner.
[[nodiscard]] std::string kv_reproducer(const kv_case_config& cfg, const std::vector<op>& ops,
                                        const std::string& test_name,
                                        const std::string& comment = {});

}  // namespace babe::kv::testkit
