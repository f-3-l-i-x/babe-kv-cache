// Error codes and the exception type of the C++ API (docs/plan.md 4.1).
//
// Construction, control and contract violations throw babe::kv::error. The
// hot path (apply, cpy_*, get_*, mask, ops) is noexcept and reports failure
// through its return value instead.
#pragma once

#include <babe_kv/export.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace babe::kv {

enum class errc : int32_t {
  ok,
  invalid_arg,
  invalid_batch,
  no_slot,
  unsupported,
  refused,
  pending_update,
  state_format,
  state_mismatch,
  io,
  oom,
  abi,
  internal,
};

/// Stable lower-case name of an error code ("invalid_arg", ...); "unknown"
/// for values outside the enumeration.
BABE_KV_EXPORT std::string_view to_string(errc code) noexcept;

class BABE_KV_EXPORT error : public std::runtime_error {
 public:
  error(errc code, const std::string& msg);
  [[nodiscard]] errc code() const noexcept { return code_; }

 private:
  errc code_;
};

}  // namespace babe::kv
