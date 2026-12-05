// Benchmark harness of babe-kv-bench (see harness.hpp).
#include "harness.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <ostream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifndef BABE_KV_BENCH_BUILD_TYPE
#define BABE_KV_BENCH_BUILD_TYPE "unknown"
#endif
#ifndef BABE_KV_BENCH_VERSION
#define BABE_KV_BENCH_VERSION "unknown"
#endif

namespace babe::kv::bench {

namespace {

using clock_type = std::chrono::steady_clock;

double elapsed_ns(clock_type::time_point t0, clock_type::time_point t1) {
  return std::chrono::duration<double, std::nano>(t1 - t0).count();
}

// one sample: the measured time and the wall time of n operations
struct sample_time {
  double measured_ns = 0.0;
  double wall_ns = 0.0;
};

sample_time run_sample(uint64_t n, const std::function<void()>& op,
                       const std::function<void()>& reset) {
  sample_time s;
  const auto w0 = clock_type::now();
  if (!reset) {
    for (uint64_t i = 0; i < n; ++i) {
      op();
    }
    s.measured_ns = elapsed_ns(w0, clock_type::now());
  } else {
    for (uint64_t i = 0; i < n; ++i) {
      const auto t0 = clock_type::now();
      op();
      const auto t1 = clock_type::now();
      s.measured_ns += elapsed_ns(t0, t1);
      reset();
    }
  }
  s.wall_ns = elapsed_ns(w0, clock_type::now());
  return s;
}

std::string json_escape(std::string_view s) {
  std::string out;
  for (const char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

std::string format_ns(double ns) {
  char buf[32];
  if (ns < 1e3) {
    std::snprintf(buf, sizeof buf, "%.1f ns", ns);
  } else if (ns < 1e6) {
    std::snprintf(buf, sizeof buf, "%.2f us", ns / 1e3);
  } else if (ns < 1e9) {
    std::snprintf(buf, sizeof buf, "%.2f ms", ns / 1e6);
  } else {
    std::snprintf(buf, sizeof buf, "%.2f s", ns / 1e9);
  }
  return buf;
}

std::string rates(const result& r) {
  std::string out;
  char buf[64];
  if (r.info.items > 0) {
    std::snprintf(buf, sizeof buf, "%.3g ns/%s", r.median_ns / static_cast<double>(r.info.items),
                  r.info.item_name.empty() ? "item" : r.info.item_name.c_str());
    out += buf;
  }
  if (r.info.bytes > 0) {
    std::snprintf(buf, sizeof buf, "%s%.2f GB/s", out.empty() ? "" : ", ",
                  static_cast<double>(r.info.bytes) / r.median_ns);
    out += buf;
  }
  return out;
}

}  // namespace

runner::runner(options opts) : opts_(std::move(opts)) {}

bool runner::any_selected(std::initializer_list<std::string_view> names) const {
  return std::any_of(names.begin(), names.end(),
                     [&](std::string_view name) { return selected(name); });
}

bool runner::selected(std::string_view name) const {
  if (opts_.filters.empty()) {
    return true;
  }
  return std::any_of(opts_.filters.begin(), opts_.filters.end(),
                     [&](const std::string& f) { return name.find(f) != std::string_view::npos; });
}

void runner::print_header(std::ostream& os) const {
  if (header_printed_) {
    return;
  }
  header_printed_ = true;
  char buf[160];
  std::snprintf(buf, sizeof buf, "%-40s %10s %12s %12s  %s\n", "case", "iters", "median/op",
                "min/op", "rate (median)");
  os << buf << std::string(100, '-') << '\n';
}

void runner::measure(const std::string& name, const std::function<void()>& op,
                     const std::function<void()>& reset, const case_info& info) {
  if (!selected(name)) {
    return;
  }
  const double target_ns = opts_.min_sample_ms * 1e6;
  uint64_t n = opts_.iters;
  if (n == 0) {
    // calibration: grow n until a sample takes the target time (measured
    // or wall time, so that a slow reset also ends it)
    n = 1;
    constexpr uint64_t max_iters = uint64_t{1} << 30;
    for (;;) {
      const sample_time s = run_sample(n, op, reset);
      const double t = std::max(s.measured_ns, s.wall_ns);
      if (t >= target_ns || n >= max_iters) {
        break;
      }
      const double grow = t > 0.0 ? 1.2 * target_ns / t : 100.0;
      n = std::min(max_iters, std::max(n * 2, static_cast<uint64_t>(static_cast<double>(n) *
                                                                    std::min(grow, 100.0))));
    }
  }
  for (uint32_t i = 0; i < opts_.warmup; ++i) {
    (void)run_sample(n, op, reset);
  }
  std::vector<double> per_op;
  const uint32_t reps = std::max<uint32_t>(1, opts_.reps);
  per_op.reserve(reps);
  for (uint32_t i = 0; i < reps; ++i) {
    per_op.push_back(run_sample(n, op, reset).measured_ns / static_cast<double>(n));
  }
  std::sort(per_op.begin(), per_op.end());
  result r;
  r.name = name;
  r.iters = n;
  r.reps = reps;
  r.median_ns = per_op.size() % 2 == 1
                    ? per_op[per_op.size() / 2]
                    : 0.5 * (per_op[per_op.size() / 2 - 1] + per_op[per_op.size() / 2]);
  r.min_ns = per_op.front();
  r.info = info;

  print_header(std::cout);
  char buf[200];
  std::snprintf(buf, sizeof buf, "%-40s %10llu %12s %12s  %s\n", r.name.c_str(),
                static_cast<unsigned long long>(r.iters), format_ns(r.median_ns).c_str(),
                format_ns(r.min_ns).c_str(), rates(r).c_str());
  std::cout << buf << std::flush;
  results_.push_back(std::move(r));
}

void runner::write_json(std::ostream& os) const {
  const machine_info m = get_machine_info();
  os << "{\n";
  os << "  \"tool\": \"babe-kv-bench\",\n";
  os << "  \"version\": \"" << json_escape(m.version) << "\",\n";
  os << "  \"machine\": {\"cpu\": \"" << json_escape(m.cpu) << "\", \"n_cpu\": " << m.n_cpu
     << "},\n";
  os << "  \"build\": {\"compiler\": \"" << json_escape(m.compiler) << "\", \"build_type\": \""
     << json_escape(m.build_type) << "\"},\n";
  os << "  \"options\": {\"reps\": " << opts_.reps << ", \"warmup\": " << opts_.warmup
     << ", \"min_sample_ms\": " << opts_.min_sample_ms << ", \"iters\": " << opts_.iters
     << ", \"cells\": " << opts_.cells << "},\n";
  os << "  \"results\": [";
  for (size_t i = 0; i < results_.size(); ++i) {
    const result& r = results_[i];
    char num[256];
    std::snprintf(num, sizeof num,
                  "\"iters\": %llu, \"reps\": %u, \"median_ns_per_op\": %.3f, "
                  "\"min_ns_per_op\": %.3f, \"items_per_op\": %llu, \"bytes_per_op\": %llu",
                  static_cast<unsigned long long>(r.iters), r.reps, r.median_ns, r.min_ns,
                  static_cast<unsigned long long>(r.info.items),
                  static_cast<unsigned long long>(r.info.bytes));
    os << (i == 0 ? "\n" : ",\n") << "    {\"name\": \"" << json_escape(r.name) << "\", " << num;
    if (r.info.items > 0) {
      std::snprintf(num, sizeof num, ", \"item\": \"%s\", \"median_ns_per_item\": %.4f",
                    json_escape(r.info.item_name).c_str(),
                    r.median_ns / static_cast<double>(r.info.items));
      os << num;
    }
    if (r.info.bytes > 0) {
      std::snprintf(num, sizeof num, ", \"median_gb_per_s\": %.4f",
                    static_cast<double>(r.info.bytes) / r.median_ns);
      os << num;
    }
    os << ", \"note\": \"" << json_escape(r.info.note) << "\"}";
  }
  os << "\n  ]\n}\n";
}

machine_info get_machine_info() {
  machine_info m;
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line)) {
    if (line.starts_with("model name")) {
      const size_t colon = line.find(':');
      if (colon != std::string::npos) {
        m.cpu = line.substr(colon + 1);
        m.cpu.erase(0, m.cpu.find_first_not_of(' '));
      }
      break;
    }
  }
  if (m.cpu.empty()) {
    m.cpu = "unknown";
  }
  m.n_cpu = std::thread::hardware_concurrency();
#if defined(__clang__)
  m.compiler = std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  m.compiler = std::string("gcc ") + __VERSION__;
#else
  m.compiler = "unknown";
#endif
  m.build_type = BABE_KV_BENCH_BUILD_TYPE;
  m.version = BABE_KV_BENCH_VERSION;
  return m;
}

}  // namespace babe::kv::bench
