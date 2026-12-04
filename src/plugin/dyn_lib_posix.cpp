// POSIX implementation of dyn_lib (dlopen / dlsym).
#include <dlfcn.h>

#include <string>

#include "dyn_lib.hpp"

namespace babe::kv::plugin {

namespace {
void take_dlerror(std::string& err, const char* fallback) noexcept {
  try {
    const char* e = dlerror();
    err = e != nullptr ? e : fallback;
  } catch (...) {  // NOLINT(bugprone-empty-catch): err keeps its old value
  }
}
}  // namespace

void* dyn_lib::open(const std::string& path, std::string& err) noexcept {
  dlerror();  // clear a stale error
  void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
  if (h == nullptr) {
    take_dlerror(err, "dlopen failed");
  }
  return h;
}

void* dyn_lib::symbol(void* handle, const char* name, std::string& err) noexcept {
  dlerror();
  void* s = dlsym(handle, name);
  if (s == nullptr) {
    take_dlerror(err, "symbol not found");
  }
  return s;
}

}  // namespace babe::kv::plugin
