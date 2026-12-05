// babe-kv-bench: micro-benchmarks of babe_kv (docs/benchmarks.md).
//
//   babe-kv-bench [--filter <substr>]... [--reps N] [--warmup N]
//                 [--min-time-ms X] [--iters N] [--cells N] [--smoke]
//                 [--json <file>] [--list]
//
// --smoke runs every case once (reps 1, warm-up 0, 1 iteration) with 8192
// cells: a fast check that every case works (CI), not a measurement.
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <string_view>

#include "common.hpp"
#include "harness.hpp"

namespace {

using babe::kv::bench::options;
using babe::kv::bench::suite;

constexpr suite suites[] = {
    {"slot", "find_slot and init_batch + apply at 128k cells (fresh, near full, scan, SWA wrap)",
     babe::kv::bench::suite_slot},
    {"mask", "KQ mask construction, n_kv = 128k, causal and SWA, ubatch 1 / 32 / 512",
     babe::kv::bench::suite_mask},
    {"cpy", "cpy_k / cpy_v throughput, f32 / f16 / q8_0, v_trans", babe::kv::bench::suite_data},
    {"seq", "seq_cp / seq_rm / seq_add / seq_pos_max on a large cache, stream copy",
     babe::kv::bench::suite_seq},
    {"state", "state_write / state_read throughput (memory buffers)", babe::kv::bench::suite_state},
    {"prefill", "kv_iswa and kv prefill at 100k tokens: whole prefill, init_batch overhead",
     babe::kv::bench::suite_iswa},
};

void usage(std::ostream& os) {
  os << "usage: babe-kv-bench [--filter <substr>]... [--reps N] [--warmup N] [--min-time-ms X]\n"
        "                     [--iters N] [--cells N] [--smoke] [--json <file>] [--list]\n"
        "  --filter   run the cases whose name \"suite/case\" contains the substring\n"
        "             (repeatable; a substring of a suite name or a \"suite/case\" prefix)\n"
        "  --reps     kept samples per case (default 5); the median and min are reported\n"
        "  --warmup   discarded samples per case (default 1)\n"
        "  --min-time-ms  calibration target per sample (default 20)\n"
        "  --iters    fixed operations per sample instead of the calibration\n"
        "  --cells    cells of the large-cache cases (default 131072, minimum 8192)\n"
        "  --smoke    reps 1, warm-up 0, iters 1, cells 8192: checks that every case runs\n"
        "  --json     write the results as JSON\n"
        "  --list     list the suites\n";
}

bool parse_u64(std::string_view s, uint64_t& out) {
  if (s.empty()) {
    return false;
  }
  char* end = nullptr;
  const std::string str(s);
  const unsigned long long v = std::strtoull(str.c_str(), &end, 10);
  if (end == nullptr || *end != '\0') {
    return false;
  }
  out = v;
  return true;
}

// returns 0 on success, 2 on a usage error, -1 to exit 0 (help)
int parse(std::span<char*> args, options& o) {
  bool smoke = false;
  bool cells_set = false;
  for (size_t i = 1; i < args.size(); ++i) {
    const std::string_view a = args[i];
    const auto value = [&](std::string_view& out) {
      if (i + 1 >= args.size()) {
        std::cerr << "babe-kv-bench: " << a << " needs a value\n";
        return false;
      }
      out = args[++i];
      return true;
    };
    std::string_view v;
    uint64_t n = 0;
    if (a == "--help" || a == "-h") {
      usage(std::cout);
      return -1;
    }
    if (a == "--list") {
      o.list = true;
    } else if (a == "--smoke") {
      smoke = true;
    } else if (a == "--filter") {
      if (!value(v)) {
        return 2;
      }
      o.filters.emplace_back(v);
    } else if (a == "--json") {
      if (!value(v)) {
        return 2;
      }
      o.json = std::string(v);
    } else if (a == "--min-time-ms") {
      if (!value(v)) {
        return 2;
      }
      o.min_sample_ms = std::strtod(std::string(v).c_str(), nullptr);
      if (!(o.min_sample_ms > 0.0)) {
        std::cerr << "babe-kv-bench: --min-time-ms must be > 0\n";
        return 2;
      }
    } else if (a == "--reps" || a == "--warmup" || a == "--iters" || a == "--cells") {
      if (!value(v) || !parse_u64(v, n) || n > UINT32_MAX) {
        std::cerr << "babe-kv-bench: " << a << " needs a number\n";
        return 2;
      }
      if (a == "--reps") {
        o.reps = static_cast<uint32_t>(n);
      } else if (a == "--warmup") {
        o.warmup = static_cast<uint32_t>(n);
      } else if (a == "--iters") {
        o.iters = n;
      } else {
        o.cells = static_cast<uint32_t>(n);
        cells_set = true;
      }
    } else {
      std::cerr << "babe-kv-bench: unknown argument " << a << "\n";
      usage(std::cerr);
      return 2;
    }
  }
  if (smoke) {
    o.reps = 1;
    o.warmup = 0;
    o.iters = 1;
    if (!cells_set) {
      o.cells = 8192;
    }
  }
  if (o.reps == 0) {
    std::cerr << "babe-kv-bench: --reps must be >= 1\n";
    return 2;
  }
  if (o.cells < 8192) {
    std::cerr << "babe-kv-bench: --cells must be >= 8192\n";
    return 2;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  options opts;
  const int rc = parse(std::span<char*>(argv, static_cast<size_t>(argc)), opts);
  if (rc != 0) {
    return rc < 0 ? 0 : rc;
  }
  if (opts.list) {
    for (const suite& s : suites) {
      std::cout << s.name << ": " << s.description << '\n';
    }
    return 0;
  }
  const babe::kv::bench::machine_info m = babe::kv::bench::get_machine_info();
  std::cout << "babe-kv-bench " << m.version << " (" << m.build_type << ", " << m.compiler << ")\n"
            << "cpu: " << m.cpu << " (" << m.n_cpu << " logical)\n"
            << "reps " << opts.reps << ", warm-up " << opts.warmup << ", "
            << (opts.iters != 0 ? "iters " + std::to_string(opts.iters)
                                : "min sample " + std::to_string(opts.min_sample_ms) + " ms")
            << ", cells " << opts.cells << "\n\n";
  babe::kv::bench::runner r(opts);
  try {
    for (const suite& s : suites) {
      s.fn(r);
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  if (r.results().empty()) {
    std::cerr << "babe-kv-bench: no case matches the filter\n";
    return 2;
  }
  if (!opts.json.empty()) {
    std::ofstream f(opts.json);
    r.write_json(f);
    f.close();
    if (!f) {
      std::cerr << "babe-kv-bench: cannot write " << opts.json << '\n';
      return 1;
    }
  }
  return 0;
}
