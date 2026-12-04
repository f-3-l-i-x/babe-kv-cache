// Memory registry (docs/plan.md 11.1): built-in factories, plugin factories
// and the selection of an implementation for a model.
//
// Selection (select / create), in this order:
//   1. params.validate(spec) (error(invalid_arg) / error(unsupported));
//   2. the candidate:
//        a. params.impl set       -> that factory ("impl override", level 2);
//        b. a plugin binding      -> the factory bound to spec.arch, else the
//                                    one bound to the first vendor layer kind
//                                    of the spec (in layer order);
//        c. default_for(kind)     -> the built-in of the memory class;
//      a custom spec (vendor layer kinds) without a. or b. has no candidate;
//   3. the host checks the capabilities the spec and params require
//      (required_caps) before supports(): a candidate without them is
//      rejected even if supports() would agree;
//   4. supports(spec, params).
// There is no scoring and no fallback to a later rule: a rejected candidate
// is an error whose reason names the rule and the check that failed.
//
// Names: the built-in names ("kv", "kv_iswa", "recurrent", "hybrid") are
// reserved; plugin names need a vendor prefix ("acme.paged_kv"). Two
// factories with the same name, the same architecture binding or the same
// layer-kind binding are rejected by add().
//
// Thread-safe: every member function may be called concurrently. Factories
// are handed out as shared_ptr<const memory_factory>; a memory created from
// a plugin factory keeps the plugin library alive, so it may outlive the
// registry (PL-10).
#pragma once

#include <babe_kv/error.hpp>
#include <babe_kv/export.h>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace babe::kv {

class plugin_library;

struct memory_factory {
  std::string name;
  std::string version;
  std::string description;
  uint64_t caps = 0;   // capability bits the implementation can provide
  std::string origin;  // "builtin", the library path or "in-process"
  std::string state_format_id;
  std::vector<std::string> arch_bindings;     // architectures it is the default for
  std::vector<uint32_t> layer_kind_bindings;  // vendor layer kinds (>= layer_kind::vendor_begin)
  /// Optional; nullptr means "everything the caps allow". On false, *why
  /// (if not nullptr) holds the reason.
  std::function<bool(const model_memory_spec&, const memory_params&, std::string* why)> supports;
  std::function<std::unique_ptr<memory_i>(const model_memory_spec&, const memory_params&)> create;
  std::shared_ptr<plugin_library> lib;  // nullptr for builtins
};
using factory_ptr = std::shared_ptr<const memory_factory>;

/// Outcome of memory_registry::select.
struct selection {
  factory_ptr chosen;  // nullptr if no implementation is usable
  /// "impl override", "arch binding", "layer-kind binding", "builtin
  /// default" or "none".
  std::string rule;
  /// (candidate name, reason) for every rejected candidate.
  std::vector<std::pair<std::string, std::string>> rejected;
  /// errc::ok if chosen != nullptr; otherwise the code create() throws:
  /// invalid_arg (unknown impl name) or unsupported.
  errc code = errc::ok;

  /// One line: "kv (builtin default)" or the reasons of the rejection.
  [[nodiscard]] BABE_KV_EXPORT std::string describe() const;
};

class BABE_KV_EXPORT memory_registry {
 public:
  memory_registry();
  ~memory_registry();
  memory_registry(const memory_registry&) = delete;
  memory_registry& operator=(const memory_registry&) = delete;
  memory_registry(memory_registry&&) = delete;
  memory_registry& operator=(memory_registry&&) = delete;

  /// A registry with the built-in implementations (register_builtins).
  static std::unique_ptr<memory_registry> with_builtins();

  /// Registers a factory. error(invalid_arg): empty name, missing create, a
  /// reserved built-in name with an origin other than "builtin", a plugin
  /// name without vendor prefix, a duplicate name, a layer-kind binding below
  /// layer_kind::vendor_begin or a binding that another factory already has.
  void add(memory_factory f);

  /// Loads a plugin library from an explicit path (plugin_library::open: no
  /// search paths, process-wide cache, every load logged) and registers all
  /// of its implementations. All or nothing: if one descriptor cannot be
  /// registered, none is. Returns the registered names.
  std::vector<std::string> load_plugin(const std::filesystem::path& path);

  /// Only on explicit call: reads the variable with secure_getenv (unset or
  /// empty: nothing), splits it at ':' and loads every entry. Entries must
  /// be absolute paths (relative ones are rejected so that the working
  /// directory is never searched); empty entries are skipped. Returns the
  /// number of implementations registered; the first failure throws.
  size_t load_plugins_from_env(const char* var = "BABE_KV_PLUGIN_PATH");

  /// nullptr if no factory has this name.
  [[nodiscard]] factory_ptr find(std::string_view name) const;
  /// Snapshot of all factories, in registration order.
  [[nodiscard]] std::vector<factory_ptr> list() const;

  /// Selection rule above. Throws only for invalid params (validate) or an
  /// invalid spec; a rejected candidate is reported in the result.
  [[nodiscard]] selection select(const model_memory_spec& spec, const memory_params& params) const;
  /// select(), then create() of the chosen factory. Throws error(code) with
  /// the reasons if nothing is usable. The selection is logged (debug).
  [[nodiscard]] std::unique_ptr<memory_i> create(const model_memory_spec& spec,
                                                 const memory_params& params) const;

  /// Built-in name of a memory class: "kv" (attention), "kv_iswa",
  /// "recurrent", "hybrid"; "" for custom.
  static std::string_view default_for(memory_kind kind) noexcept;
  /// true for the reserved built-in names.
  static bool is_builtin_name(std::string_view name) noexcept;

  /// Capabilities an implementation needs for spec and params (plan 11.1
  /// rule 1): the memory class (attention: ATTN_FULL, plus ATTN_SWA with a
  /// sliding window; attention_swa: ATTN_FULL|ATTN_SWA; recurrent: RECURRENT;
  /// hybrid: ATTN_FULL (plus ATTN_SWA with a window)|RECURRENT; custom:
  /// none), for memories with attention layers the stream layout (unified:
  /// UNIFIED; more than one stream: MULTI_STREAM) and the K/V dtypes (f16:
  /// F16, q8_0: Q8_0; f32 is always supported).
  [[nodiscard]] static uint64_t required_caps(const model_memory_spec& spec,
                                              const memory_params& params);

 private:
  mutable std::mutex mu_;
  std::vector<factory_ptr> factories_;
};

/// Registers the built-in implementations: "kv" (M6) and "kv_iswa" (M8);
/// "recurrent" and "hybrid" arrive with M9-M10.
BABE_KV_EXPORT void register_builtins(memory_registry& reg);

/// Names of the capability bits set in caps ("attn_full|seq_cp|..."); unknown
/// bits as a hexadecimal rest.
BABE_KV_EXPORT std::string caps_to_string(uint64_t caps);

}  // namespace babe::kv
