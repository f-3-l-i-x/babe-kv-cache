// babe-kv-conformance (docs/plan.md 13.5, 14 "Tools"): runs the conformance
// suite C-01..C-14 against a built-in implementation or the implementations
// of a plugin library (loaded only from the explicit path, logged).
//
// Exit code: 0 if no check failed (passed or skipped), 1 if a check failed,
// 2 for usage or load errors.
#include <babe_kv/error.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/registry.hpp>

#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "../common/cli.hpp"
#include <babe_kv_conformance/suite.hpp>

namespace {

using namespace babe::kv;  // NOLINT(google-build-using-namespace): tool

void usage(std::ostream& os) {
  os << "usage: babe-kv-conformance [options] <target>...\n"
        "\n"
        "  <target>       a built-in implementation (kv, ...) or the path of a plugin\n"
        "                 library (contains '/' or ends in .so)\n"
        "  --impl NAME    with a plugin path: test only this implementation\n"
        "                 (default: every implementation of the library)\n"
        "  --check ID     run only the checks whose id starts with ID (e.g. C-13)\n"
        "  --list         list the checks and exit\n"
        "  -v             print notes and skip reasons\n"
        "  --quiet        do not print the log of plugin loads\n"
        "  -h, --help     this text\n"
        "\n"
        "BABE_KV_CONFORMANCE_OPS sets the number of operations of C-13 (default 200).\n"
        "Exit code: 0 no failure, 1 a check failed, 2 usage or load error.\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    tools::args a(argc, argv);
    std::vector<std::string> targets;
    std::string impl;
    std::string filter;
    bool verbose = false;
    bool quiet = false;
    while (!a.done()) {
      const std::string opt = a.next();
      if (opt == "-h" || opt == "--help") {
        usage(std::cout);
        return 0;
      }
      if (opt == "--list") {
        for (const conformance::check_info& c : conformance::checks()) {
          std::cout << c.id << "  " << c.title << "\n";
        }
        return 0;
      }
      if (opt == "--impl") {
        impl = a.value(opt);
      } else if (opt == "--check") {
        filter = a.value(opt);
      } else if (opt == "-v") {
        verbose = true;
      } else if (opt == "--quiet") {
        quiet = true;
      } else if (opt.starts_with("-")) {
        std::cerr << "babe-kv-conformance: unknown option " << opt << "\n";
        usage(std::cerr);
        return 2;
      } else {
        targets.push_back(opt);
      }
    }
    if (targets.empty()) {
      usage(std::cerr);
      return 2;
    }
    if (quiet) {
      static_cast<void>(set_log_callback([](log_level, std::string_view) {}));
    }
    const auto reg = memory_registry::with_builtins();
    std::vector<conformance::target> list;
    for (const std::string& t : targets) {
      if (!tools::is_path(t)) {
        const factory_ptr f = reg->find(t);
        if (!f) {
          std::cerr << "babe-kv-conformance: no implementation named '" << t << "'\n";
          return 2;
        }
        list.push_back({t + " (" + f->origin + ")", f});
        continue;
      }
      const std::vector<std::string> names = reg->load_plugin(t);
      for (const std::string& n : names) {
        if (impl.empty() || impl == n) {
          list.push_back({n + " (" + t + ")", reg->find(n)});
        }
      }
      if (!impl.empty() && list.empty()) {
        std::cerr << "babe-kv-conformance: " << t << " has no implementation '" << impl << "'\n";
        return 2;
      }
    }
    int failed = 0;
    for (const conformance::target& t : list) {
      std::cout << "== " << t.label << "\n";
      int n_pass = 0;
      int n_skip = 0;
      int n_fail = 0;
      for (const conformance::check_result& r : conformance::run_all(t, filter)) {
        std::cout << "  " << conformance::to_string(r.result) << "  " << r.id << "  " << r.title
                  << "\n";
        for (const std::string& f : r.failures) {
          std::cout << "        - " << f << "\n";
        }
        if (verbose && !r.skip_reason.empty()) {
          std::cout << "        skipped: " << r.skip_reason << "\n";
        }
        if (verbose) {
          for (const std::string& n : r.notes) {
            std::cout << "        note: " << n << "\n";
          }
        }
        n_pass += r.result == conformance::verdict::pass ? 1 : 0;
        n_skip += r.result == conformance::verdict::skip ? 1 : 0;
        n_fail += r.result == conformance::verdict::fail ? 1 : 0;
      }
      std::cout << "  " << n_pass << " passed, " << n_skip << " skipped, " << n_fail << " failed\n";
      failed += n_fail;
    }
    return failed == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "babe-kv-conformance: " << e.what() << "\n";
    return 2;
  }
}
