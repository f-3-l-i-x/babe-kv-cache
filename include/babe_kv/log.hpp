// Process-wide log sink (docs/plan.md 11.4: every plugin load is logged).
//
// babe_kv logs rarely: plugin loads and their outcome, registry selections
// and messages that plugins send through babe_kv_host_api::log. The default
// sink writes messages of level info and above to stderr; an application
// installs its own sink with set_log_callback(). Thread-safe.
#pragma once

#include <babe_kv/export.h>

#include <cstdint>
#include <functional>
#include <string_view>

namespace babe::kv {

/// Same values as BABE_KV_LOG_* of the C ABI (babe_kv_types.h).
enum class log_level : int32_t {
  debug = 0,
  info = 1,
  warn = 2,
  error = 3,
};

/// Stable lower-case name ("debug", "info", "warn", "error"; "unknown").
BABE_KV_EXPORT std::string_view to_string(log_level l) noexcept;

/// Receives every message. Called with an internal lock held: the callback
/// must not call set_log_callback() or log(). Exceptions it throws are
/// swallowed.
using log_callback = std::function<void(log_level, std::string_view)>;

/// Installs a sink; an empty callback restores the default stderr sink.
/// Returns the previous callback (empty if the default sink was active).
BABE_KV_EXPORT log_callback set_log_callback(log_callback cb);

/// Sends one message to the current sink. Never throws.
BABE_KV_EXPORT void log(log_level level, std::string_view msg) noexcept;

}  // namespace babe::kv
