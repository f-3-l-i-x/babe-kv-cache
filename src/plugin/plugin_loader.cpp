// Plugin loader: explicit paths, process-wide library cache (docs/plan.md
// 11.4, include/babe_kv/plugin_loader.hpp).
#include <babe_kv/abi.hpp>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/error.hpp>
#include <babe_kv/log.hpp>
#include <babe_kv/plugin_loader.hpp>

#include <sys/stat.h>

#include <bit>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "dyn_lib.hpp"

namespace babe::kv {

namespace {

using file_key = std::pair<uint64_t, uint64_t>;  // (st_dev, st_ino)

struct cache_entry {
  std::shared_ptr<plugin_library> lib;  // nullptr: the entry ran, but the check failed
  errc code = errc::ok;
  std::string failure;
  file_key key{};  // the file the library was loaded from (as stat'ed)
};

// The cache is keyed by the dlopen handle, the identity of the mapped
// object: glibc's dlopen deduplicates by path name (and by inode), so a file
// replaced at a path that is already loaded yields the old handle, and the
// old library is returned without running its entry again. The (st_dev,
// st_ino) map is a fast path that avoids dlopen for a known file; it is only
// filled when the file did not change while it was being loaded.
struct lib_cache {
  std::mutex mu;
  std::map<void*, cache_entry> by_handle;
  std::map<file_key, void*> by_file;
};

lib_cache& cache() {
  static lib_cache c;  // NOLINT(bugprone-dynamic-static-initializers)
  return c;
}

bool key_of(const std::filesystem::path& p, file_key& key) noexcept {
  struct stat st {};
  if (::stat(p.c_str(), &st) != 0) {
    return false;
  }
  key = {static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino)};
  return true;
}

// Upper bound of descriptors per library (a sanity check of *n).
constexpr uint32_t k_max_descriptors = 1024;

}  // namespace

plugin_library::plugin_library(std::filesystem::path path, void* handle,
                               std::vector<const babe_kv_plugin*> descriptors)
    : path_(std::move(path)), handle_(handle), descriptors_(std::move(descriptors)) {}

plugin_library::~plugin_library() = default;  // never dlclose'd (v0.1)

std::shared_ptr<plugin_library> plugin_library::open(const std::filesystem::path& path) {
  if (path.empty()) {
    throw error(errc::invalid_arg, "plugin_library::open: empty path");
  }
  std::error_code ec;
  std::filesystem::path abs = std::filesystem::absolute(path, ec);
  if (ec) {
    abs = path;
  }
  abs = abs.lexically_normal();
  const std::filesystem::path canon = std::filesystem::canonical(abs, ec);
  const std::filesystem::path shown = ec ? abs : canon;

  lib_cache& c = cache();
  const std::lock_guard<std::mutex> lock(c.mu);

  const auto outcome = [](const cache_entry& e) -> std::shared_ptr<plugin_library> {
    if (e.lib == nullptr) {
      throw error(e.code, e.failure);
    }
    return e.lib;
  };

  file_key key{};
  const bool have_key = !ec && key_of(canon, key);
  if (have_key) {
    const auto it = c.by_file.find(key);
    if (it != c.by_file.end()) {
      log(log_level::debug, "plugin: '" + shown.string() + "' (requested as '" + path.string() +
                                "') is already loaded");
      return outcome(c.by_handle.at(it->second));
    }
  }

  log(log_level::info,
      "plugin: loading '" + shown.string() + "' (requested as '" + path.string() + "')");
  std::string err;
  // An absolute path: dlopen does not search (no LD_LIBRARY_PATH, no cwd).
  void* handle = plugin::dyn_lib::open(shown.string(), err);
  if (handle == nullptr) {
    const std::string msg = "cannot load plugin '" + shown.string() + "': " + err;
    log(log_level::warn, "plugin: " + msg);
    throw error(errc::io, msg);
  }
  {
    // the object is already mapped: the same file under another name (a
    // concurrent rename), or a file replaced at a path loaded before, for
    // which dlopen returns the old object; its entry never runs twice
    const auto it = c.by_handle.find(handle);
    if (it != c.by_handle.end()) {
      if (!have_key || it->second.key != key) {
        log(log_level::warn, "plugin: '" + shown.string() +
                                 "' resolves to a library mapped by an earlier load; the file "
                                 "on disk differs from it (replaced after that load) and is NOT "
                                 "loaded; the process keeps using the mapped library until it "
                                 "restarts");
      } else {
        log(log_level::debug, "plugin: '" + shown.string() + "' is already loaded");
      }
      return outcome(it->second);
    }
  }
  // the file may have been swapped between stat() and dlopen(): then it is
  // unknown which one is mapped, and the library is cached by handle only
  file_key after{};
  const bool have_after = key_of(shown, after);
  if (!have_key && !have_after) {
    const std::string msg = "cannot identify plugin file '" + shown.string() + "'";
    log(log_level::warn, "plugin: " + msg);
    throw error(errc::io, msg);
  }
  const bool file_known = have_key && have_after && after == key;
  if (!have_key) {
    key = after;
  } else if (!file_known) {
    log(log_level::warn, "plugin: '" + shown.string() +
                             "' changed while it was being loaded; the library is not cached "
                             "by file identity");
  }
  const auto remember = [&](cache_entry e) {
    e.key = key;
    c.by_handle[handle] = std::move(e);
    if (file_known || !have_key) {
      c.by_file[key] = handle;
    }
  };

  const auto remember_failure = [&](errc code, const std::string& msg) {
    log(log_level::warn, "plugin: " + msg);
    remember(cache_entry{nullptr, code, msg, {}});
    throw error(code, msg);
  };

  void* sym = plugin::dyn_lib::symbol(handle, BABE_KV_PLUGIN_ENTRY_V1_NAME, err);
  if (sym == nullptr) {
    remember_failure(errc::abi, "'" + shown.string() + "' is not a v1 plugin: " +
                                    BABE_KV_PLUGIN_ENTRY_V1_NAME + " not found (" + err + ")");
  }
  static_assert(sizeof(babe_kv_plugin_entry_v1_fn) == sizeof(sym));
  const auto entry = std::bit_cast<babe_kv_plugin_entry_v1_fn>(sym);

  uint32_t n = 0;
  const babe_kv_plugin* const* list = nullptr;
  try {
    list = entry(cabi::host_api(), &n);
  } catch (...) {
    cabi::detail::rethrow_if_forced_unwind();
    remember_failure(errc::abi, "'" + shown.string() + "': the entry point threw an exception");
  }
  if (list == nullptr) {
    remember_failure(errc::abi, "'" + shown.string() + "': the entry point returned NULL");
  }
  if (n == 0 || n > k_max_descriptors) {
    remember_failure(errc::abi, "'" + shown.string() + "': the entry point returned " +
                                    std::to_string(n) + " plugins (expected 1.." +
                                    std::to_string(k_max_descriptors) + ")");
  }
  std::vector<const babe_kv_plugin*> descs(list, list + n);
  std::set<std::string> names;
  std::string summary;
  for (uint32_t i = 0; i < n; ++i) {
    try {
      check_descriptor(descs[i]);
    } catch (const error& e) {
      remember_failure(
          e.code(), "'" + shown.string() + "': descriptor " + std::to_string(i) + ": " + e.what());
    }
    const std::string name = descs[i]->name;
    if (!names.insert(name).second) {
      remember_failure(errc::abi,
                       "'" + shown.string() + "': plugin name '" + name + "' appears twice");
    }
    summary += (i == 0 ? "" : ", ") + name;
  }

  std::shared_ptr<plugin_library> lib(new plugin_library(shown, handle, std::move(descs)));
  remember(cache_entry{lib, errc::ok, {}, {}});
  log(log_level::info, "plugin: loaded '" + shown.string() + "': " + std::to_string(n) +
                           " implementation(s): " + summary);
  return lib;
}

std::vector<memory_factory> plugin_library::factories() {
  std::vector<memory_factory> out;
  out.reserve(descriptors_.size());
  for (const babe_kv_plugin* d : descriptors_) {
    out.push_back(make_plugin_factory(d, shared_from_this(), path_.string()));
  }
  return out;
}

}  // namespace babe::kv
