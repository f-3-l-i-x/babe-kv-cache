// Negative plugin (PL-08): C++ exceptions inside a plugin built with the SDK.
// The SDK trampolines turn every exception into a status: std::bad_alloc ->
// E_OOM, babe::kv::error -> its code, std::exception -> E_INTERNAL with
// what(), anything else -> E_INTERNAL "unknown exception". The host maps the
// status back to babe::kv::error; the process keeps running.
//
// Injected failures (everything else is a kv_cache):
//   seq_keep          std::runtime_error("throws.cpp: seq_keep exploded")
//   seq_cp            throw 42 (not a std::exception)
//   clear             std::bad_alloc
//   check_invariants  babe::kv::error(internal, "throws.cpp: invariant I0 violated") with
//                     option babe_test.broken_invariants=1
//   create            babe::kv::error(invalid_arg) with option babe_test.create_throws=1
//   supports          std::logic_error for arch "throwing-arch"
#include <babe_kv/error.hpp>
#include <babe_kv/plugin_sdk.hpp>

#include <memory>
#include <new>
#include <stdexcept>
#include <string>

#include "kv_wrapper.hpp"

namespace {

using namespace babe::kv;  // NOLINT(google-build-using-namespace): test plugin

class throwing_memory final : public bad::kv_wrapper {
 public:
  throwing_memory(const model_memory_spec& spec, const memory_params& params)
      : kv_wrapper(spec, params), broken_(params.options.contains("babe_test.broken_invariants")) {}
  void seq_keep(seq_id_t /*s*/) override {
    throw std::runtime_error("throws.cpp: seq_keep exploded");
  }
  void seq_cp(seq_id_t /*a*/, seq_id_t /*b*/, pos_t /*p0*/, pos_t /*p1*/) override { throw 42; }
  void clear(bool /*data*/) override { throw std::bad_alloc(); }
  void check_invariants() const override {
    if (broken_) {
      throw error(errc::internal, "throws.cpp: invariant I0 violated");
    }
    kv_wrapper::check_invariants();
  }

 private:
  bool broken_;
};

std::unique_ptr<memory_i> create(const model_memory_spec& spec, const memory_params& params) {
  const auto it = params.options.find("babe_test.create_throws");
  if (it != params.options.end() && it->second == "1") {
    throw error(errc::invalid_arg, "throws.cpp: create refused");
  }
  return std::make_unique<throwing_memory>(spec, params);
}

bool supports(const model_memory_spec& spec, const memory_params& /*params*/,
              std::string* /*why*/) {
  if (spec.arch == "throwing-arch") {
    throw std::logic_error("throws.cpp: supports exploded");
  }
  return true;
}

constexpr sdk::plugin_def throws_def{
    .name = "babe_test.throws",
    .version = "1.0.0",
    .description = "kv_cache whose operations throw C++ exceptions",
    .caps = bad::kv_wrapper_caps,
    .supports = &supports,
    .create = &create,
};

}  // namespace

BABE_KV_DEFINE_PLUGINS(babe::kv::sdk::descriptor<throws_def>())
