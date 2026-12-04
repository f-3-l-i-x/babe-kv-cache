// babe-kv-inspect (docs/plan.md 14 "Tools"): prints the registered memory
// implementations (built-ins and plugins loaded from explicit paths) with
// their metadata and capabilities, and for a model spec its classification,
// the required capabilities, the selection rule and every implementation's
// verdict (capabilities first, then supports(), as the registry does).
// --state FILE checks a saved state (envelope: header, length, CRC-32;
// docs/state-format.md) and prints its header; with spec options it also
// says whether the state belongs to that model and cache layout.
#include <babe_kv/error.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/plugin_loader.hpp>
#include <babe_kv/registry.hpp>
#include <babe_kv/state.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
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
        "  --state FILE      check a saved state and print its header\n"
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

const char* dtype_name(dtype t) {
  return is_valid(t) ? traits(t).name : "?";
}

// Returns false if the file is not a valid state.
bool print_state(const std::string& path, const model_memory_spec* spec,
                 const memory_params* params) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::cout << "state " << path << ": cannot open\n";
    return false;
  }
  const std::vector<char> raw((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
  std::vector<std::byte> blob(raw.size());
  if (!raw.empty()) {
    std::memcpy(blob.data(), raw.data(), raw.size());
  }
  std::cout << "state " << path << ": " << blob.size() << " bytes\n";
  state_blob_info info;
  try {
    info = verify_state_blob(blob);
  } catch (const error& e) {
    std::cout << "  INVALID: " << e.what() << "\n";
    return false;
  }
  const state_header& h = info.header;
  std::cout << "  envelope        version " << h.version << ", header " << info.header_bytes
            << " B, payload " << info.payload_bytes << " B, CRC-32 0x" << std::hex << info.crc
            << std::dec << " (ok)\n"
            << "  format          " << h.state_format_id << "\n"
            << "  memory kind     " << to_string(h.kind) << "\n"
            << "  fingerprint     0x" << std::hex << h.spec_fingerprint << "\n"
            << "  params digest   0x" << h.params_digest << std::dec << "\n"
            << "  K / V           " << dtype_name(h.type_k) << " / " << dtype_name(h.type_v)
            << (h.v_trans ? " (V transposed)" : "") << "\n"
            << "  cache           kv_size " << h.kv_size << ", n_seq_max " << h.n_seq_max
            << ", n_stream " << h.n_stream << (h.unified ? ", unified" : "") << "\n"
            << "  content         "
            << (h.seq == -1 ? std::string("whole memory") : "sequence " + std::to_string(h.seq))
            << ((h.flags & state_partial_only) != 0 ? ", partial_only" : "") << "\n";
  if (spec != nullptr && params != nullptr) {
    const bool model = h.spec_fingerprint == spec->fingerprint();
    const bool layout = h.params_digest == state_params_digest(*params);
    std::cout << "  this spec       " << (model ? "same model" : "OTHER model (fingerprint)")
              << ", " << (layout ? "same K/V layout" : "OTHER K/V layout") << "\n";
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    tools::args a(argc, argv);
    tools::spec_builder sb;
    std::vector<std::string> plugins;
    std::vector<std::string> states;
    bool quiet = false;
    while (!a.done()) {
      const std::string opt = a.next();
      if (opt == "-h" || opt == "--help") {
        usage(std::cout);
        return 0;
      }
      if (opt == "--plugin") {
        plugins.push_back(a.value(opt));
      } else if (opt == "--state") {
        states.push_back(a.value(opt));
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
    bool states_ok = true;
    for (const std::string& path : states) {
      std::cout << "\n";
      const model_memory_spec spec = sb.spec();
      const memory_params& params = sb.params();
      states_ok = print_state(path, sb.given() ? &spec : nullptr, sb.given() ? &params : nullptr) &&
                  states_ok;
    }
    return states_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "babe-kv-inspect: " << e.what() << "\n";
    return 2;
  }
}
