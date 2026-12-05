// Minimal benchmark harness of babe-kv-bench (docs/benchmarks.md).
//
// A suite sets up its data once and measures one or more cases with
// runner::measure: the iteration count of a sample is calibrated to a
// minimum sample time (or fixed, --iters / --smoke), then `warmup` samples
// are discarded and `reps` samples are kept; the result is the median and
// the minimum of the nanoseconds per operation over those samples, plus
// the derived rates (ns per item, GB/s). Results are printed as a table and
// optionally written as JSON. No third-party dependency.
#pragma once

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace babe::kv::bench {

struct options {
  std::vector<std::string> filters;  // substrings of "suite/case"; empty: all
  uint32_t reps = 5;                 // kept samples per case
  uint32_t warmup = 1;               // discarded samples per case
  double min_sample_ms = 20.0;       // calibration target per sample
  uint64_t iters = 0;                // fixed operations per sample (0: calibrate)
  uint32_t cells = 131072;           // cells of the "large cache" cases
  bool list = false;                 // print the suites and exit
  std::string json;                  // JSON output path (empty: none)
};

/// What one operation processes, for the derived rates.
struct case_info {
  uint64_t items = 0;     // e.g. tokens or mask elements per operation
  std::string item_name;  // e.g. "token", "elem"
  uint64_t bytes = 0;     // bytes per operation (GB/s), 0: no rate
  std::string note;       // free text (shape, dtype, fill level)
};

struct result {
  std::string name;  // "suite/case"
  uint64_t iters = 0;
  uint32_t reps = 0;
  double median_ns = 0.0;  // per operation
  double min_ns = 0.0;     // per operation
  case_info info;
};

class runner {
 public:
  explicit runner(options opts);

  [[nodiscard]] const options& opts() const noexcept { return opts_; }
  [[nodiscard]] const std::vector<result>& results() const noexcept { return results_; }

  /// true if any of the cases is selected; suites skip the setup that only
  /// those cases need otherwise.
  [[nodiscard]] bool any_selected(std::initializer_list<std::string_view> names) const;
  /// true if the case "suite/case" is selected (a filter is a substring).
  [[nodiscard]] bool selected(std::string_view name) const;

  /// Measures op (timed in batches of the sample's iteration count). With
  /// `reset`, every op is timed on its own and reset runs untimed after it
  /// (to restore the state the next op needs). Skipped unless selected.
  void measure(const std::string& name, const std::function<void()>& op,
               const std::function<void()>& reset, const case_info& info);
  void measure(const std::string& name, const std::function<void()>& op, const case_info& info) {
    measure(name, op, {}, info);
  }

  /// Prints the table header once (called by measure).
  void print_header(std::ostream& os) const;
  /// JSON document: machine, build and every result.
  void write_json(std::ostream& os) const;

 private:
  options opts_;
  std::vector<result> results_;
  mutable bool header_printed_ = false;
};

/// A suite: a name (the prefix of its cases) and a function that sets up
/// and measures its cases.
struct suite {
  std::string_view name;
  std::string_view description;
  void (*fn)(runner&);
};

/// Keeps the compiler from discarding a computed value.
template <class T>
inline void do_not_optimize(const T& value) {
  asm volatile("" : : "r,m"(value) : "memory");
}

/// Description of the machine and the build (also part of the JSON).
struct machine_info {
  std::string cpu;
  uint32_t n_cpu = 0;
  std::string compiler;
  std::string build_type;
  std::string version;
};
[[nodiscard]] machine_info get_machine_info();

}  // namespace babe::kv::bench
