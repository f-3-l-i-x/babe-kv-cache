// Plugin loader (docs/plan.md 11.4): dlopen of explicit paths, a process-wide
// library cache and the adapter factory for plugin descriptors.
//
// Trust model (decision "plugin trust"): plugins are loaded only from paths
// the caller passes explicitly; nothing is searched (no LD_LIBRARY_PATH, no
// working directory, no default directories) and every load attempt is
// logged with the canonical path and its outcome (babe::kv::log).
//
// plugin_library::open:
//   1. the path is made absolute (a relative path is resolved against the
//      working directory once, explicitly) and canonicalised;
//   2. the process-wide cache is keyed by the dlopen handle (the mapped
//      object), with a (st_dev, st_ino) fast path: the same file, also
//      through a symlink or from another registry, is opened once and its
//      entry runs exactly once. A file replaced at a path that is already
//      loaded is NOT loaded (dlopen returns the mapped object): the cached
//      library is returned with a warning, and its entry does not run again;
//   3. dlopen(RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE); a failure passes the
//      dlerror() text on (error(io));
//   4. dlsym("babe_kv_plugin_entry_v1"), missing -> error(abi) "not a v1
//      plugin";
//   5. the entry is called once with the host API; every descriptor is
//      checked (check_descriptor) -> error(abi) with the reason.
// A library whose entry ran stays in the cache (also after a failed check,
// which is then reported again on every open); libraries are never
// unloaded in v0.1.
#pragma once

#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/export.h>
#include <babe_kv/registry.hpp>

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace babe::kv {

class BABE_KV_EXPORT plugin_library : public std::enable_shared_from_this<plugin_library> {
 public:
  /// Opens the library or returns the cached one (see above). Thread-safe.
  static std::shared_ptr<plugin_library> open(const std::filesystem::path& path);

  plugin_library(const plugin_library&) = delete;
  plugin_library& operator=(const plugin_library&) = delete;
  ~plugin_library();

  /// Canonical path of the library.
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  /// The descriptors returned by the entry (all checked).
  [[nodiscard]] std::span<const babe_kv_plugin* const> descriptors() const noexcept {
    return descriptors_;
  }
  /// Factories for all descriptors (origin = path()).
  [[nodiscard]] std::vector<memory_factory> factories();

 private:
  plugin_library(std::filesystem::path path, void* handle,
                 std::vector<const babe_kv_plugin*> descriptors);

  std::filesystem::path path_;
  [[maybe_unused]] void* handle_ = nullptr;  // never closed (RTLD_NODELETE, v0.1)
  std::vector<const babe_kv_plugin*> descriptors_;
};

/// Checks a descriptor like the loader does (plan 11.4 step 5): abi_major,
/// struct sizes, required pointers, capability <-> pointer consistency in
/// both directions, strings and bindings. Throws error(abi) with the reason.
/// Unknown capability bits are ignored.
BABE_KV_EXPORT void check_descriptor(const babe_kv_plugin* desc);

/// Factory for a descriptor (checked first): create() returns a memory_i
/// adapter over the C vtables (cabi_memory) that holds `lib`. With lib ==
/// nullptr the descriptor must have static lifetime in this process; this is
/// the in-process ABI path (sdk::descriptor<Def>()) of the conformance
/// suite. origin is reported in memory_info::origin.
BABE_KV_EXPORT memory_factory make_plugin_factory(const babe_kv_plugin* desc,
                                                  std::shared_ptr<plugin_library> lib,
                                                  std::string origin);

}  // namespace babe::kv
