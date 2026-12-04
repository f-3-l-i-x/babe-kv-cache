#include <babe_kv/error.hpp>

#include <string>
#include <string_view>
#include <utility>

namespace babe::kv {

std::string_view to_string(errc code) noexcept {
  switch (code) {
    case errc::ok:
      return "ok";
    case errc::invalid_arg:
      return "invalid_arg";
    case errc::invalid_batch:
      return "invalid_batch";
    case errc::no_slot:
      return "no_slot";
    case errc::unsupported:
      return "unsupported";
    case errc::refused:
      return "refused";
    case errc::pending_update:
      return "pending_update";
    case errc::state_format:
      return "state_format";
    case errc::state_mismatch:
      return "state_mismatch";
    case errc::io:
      return "io";
    case errc::oom:
      return "oom";
    case errc::abi:
      return "abi";
    case errc::internal:
      return "internal";
  }
  return "unknown";
}

error::error(errc code, std::string msg) : std::runtime_error(std::move(msg)), code_(code) {}

}  // namespace babe::kv
