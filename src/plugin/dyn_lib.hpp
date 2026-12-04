// dyn_lib: the platform layer of the plugin loader (docs/plan.md 1, "dlopen
// sits behind a dyn_lib abstraction"). Internal header; POSIX implementation
// in dyn_lib_posix.cpp.
#pragma once

#include <string>

namespace babe::kv::plugin {

struct dyn_lib {
  /// Opens the shared object at an absolute path with immediate binding,
  /// local symbols and no unloading (RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE).
  /// nullptr on failure, with the system's message (dlerror) in err.
  static void* open(const std::string& path, std::string& err) noexcept;
  /// Address of a symbol of the library, nullptr if it is missing (err set).
  static void* symbol(void* handle, const char* name, std::string& err) noexcept;
};

}  // namespace babe::kv::plugin
