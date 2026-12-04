#include <babe_kv/log.hpp>

#include <cstdio>
#include <mutex>
#include <string_view>
#include <utility>

namespace babe::kv {

namespace {

struct log_state {
  std::mutex mu;
  log_callback cb;
};

log_state& state() noexcept {
  static log_state s;  // NOLINT(bugprone-dynamic-static-initializers)
  return s;
}

}  // namespace

std::string_view to_string(log_level l) noexcept {
  switch (l) {
    case log_level::debug:
      return "debug";
    case log_level::info:
      return "info";
    case log_level::warn:
      return "warn";
    case log_level::error:
      return "error";
  }
  return "unknown";
}

log_callback set_log_callback(log_callback cb) {
  log_state& s = state();
  const std::lock_guard<std::mutex> lock(s.mu);
  std::swap(s.cb, cb);
  return cb;
}

void log(log_level level, std::string_view msg) noexcept {
  log_state& s = state();
  const std::lock_guard<std::mutex> lock(s.mu);
  if (s.cb) {
    try {
      s.cb(level, msg);
    } catch (...) {  // NOLINT(bugprone-empty-catch): a sink must not break the caller
    }
    return;
  }
  if (level >= log_level::info) {
    const std::string_view name = to_string(level);
    std::fprintf(stderr, "babe_kv [%.*s] %.*s\n", static_cast<int>(name.size()), name.data(),
                 static_cast<int>(msg.size()), msg.data());
  }
}

}  // namespace babe::kv
