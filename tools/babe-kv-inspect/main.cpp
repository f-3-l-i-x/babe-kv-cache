// babe-kv-inspect (docs/plan.md 14 "Tools"): prints the registered memory
// implementations (built-ins and plugins loaded from explicit paths) with
// their metadata and capabilities, and for a model spec its classification,
// the required capabilities, the selection rule and every implementation's
// verdict (capabilities first, then supports(), as the registry does).
// Dumping a state file follows with the state format (M7).
#include <babe_kv/error.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/registry.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "../common/cli.hpp"

namespace {

using namespace babe::kv;  // NOLINT(google-build-using-namespace): tool

void usage(std::ostream& os) {
  os << "usage: babe-kv-inspect [--plugin PATH]... [--quiet] [spec options]\n"
        "\n"
        "Lists the memory implementations (built-ins and the plugins given with\n"
        "--plugin; plugins are loaded only from these explicit paths, every load\n"
        "is logged). With spec options it also classifies the model spec and shows\n"
        "which implementation the registry selects, and why the others are not.\n"
        "\n"
        "  --plugin PATH     load a plugin library (repeatable)\n"
        "  --quiet           do not print the log of plugin loads\n"
        "  -h, --help        this text\n"
        "\n"
     << tools::usage_spec();
}

void print_plugin(const std::string& path) {
  const auto lib = plugin_library::open(path);
  std::cout << "plugin " << lib->path().string() << ": " << lib->descriptors().size()
            << " implementation(s)\n";
  for (const babe_kv_plugin* d : lib->descriptors()) {
    std::cout << "  " << d->name << ": ABI " << d->abi_major << "." << d->abi_minor
              << ", descriptor " << d->struct_size << " bytes\n";
  }
}

void print_spec(const memory_registry& reg, const model_memory_spec& spec,
                const memory_params& params) {
  std::cout << "\nmodel spec: arch '" << spec.arch << "', " << spec.layers.size() << " layers";
  if (spec.swa != swa_type::none) {
    std::cout << ", swa " << to_string(spec.swa) << " " << spec.n_swa;
  }
  std::cout << "\n";
  const memory_kind kind = spec.classify();
  std::cout << "  class           " << to_string(kind) << " (built-in default '"
            << memory_registry::default_for(kind) << "')\n";
  const uint64_t need = memory_registry::required_caps(spec, params);
  std::cout << "  required caps   " << caps_to_string(need) << "\n";
  try {
    std::cout << "  estimate_bytes  " << spec.estimate_bytes(params) << "\n";
  } catch (const error& e) {
    std::cout << "  estimate_bytes  - (" << e.what() << ")\n";
  }
  const selection sel = reg.select(spec, params);
  std::cout << "  selection       " << sel.describe() << "\n";
  std::cout << "  per implementation:\n";
  for (const factory_ptr& f : reg.list()) {
    const uint64_t miss = need & ~f->caps;
    std::string verdict;
    if (miss != 0) {
      verdict = "rejected: missing capabilities " + caps_to_string(miss);
    } else if (f->supports) {
      std::string why;
      verdict = f->supports(spec, params, &why) ? "supported" : "not supported: " + why;
    } else {
      verdict = "supported (no supports())";
    }
    std::cout << "    " << f->name << ": " << verdict << "\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    tools::args a(argc, argv);
    tools::spec_builder sb;
    std::vector<std::string> plugins;
    bool quiet = false;
    while (!a.done()) {
      const std::string opt = a.next();
      if (opt == "-h" || opt == "--help") {
        usage(std::cout);
        return 0;
      }
      if (opt == "--plugin") {
        plugins.push_back(a.value(opt));
      } else if (opt == "--quiet") {
        quiet = true;
      } else if (!sb.parse(opt, a)) {
        std::cerr << "babe-kv-inspect: unknown option " << opt << "\n";
        usage(std::cerr);
        return 2;
      }
    }
    if (quiet) {
      static_cast<void>(set_log_callback([](log_level, std::string_view) {}));
    }
    const auto reg = memory_registry::with_builtins();
    for (const std::string& p : plugins) {
      static_cast<void>(reg->load_plugin(p));
      print_plugin(p);
    }
    std::cout << "implementations:\n";
    for (const factory_ptr& f : reg->list()) {
      tools::print_factory(std::cout, *f);
    }
    if (sb.given()) {
      print_spec(*reg, sb.spec(), sb.params());
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "babe-kv-inspect: " << e.what() << "\n";
    return 2;
  }
}
