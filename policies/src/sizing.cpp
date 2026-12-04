#include <babe_kv/error.hpp>
#include <babe_kv/policies/sizing.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <limits>
#include <string>

namespace babe::kv::policies {

namespace {

uint32_t round_up(uint32_t x, uint32_t pad) {
  const uint64_t r = (static_cast<uint64_t>(x) + pad - 1) / pad * pad;
  if (r > std::numeric_limits<uint32_t>::max()) {
    throw error(errc::invalid_arg, "kv_size_from_n_ctx: n_ctx = " + std::to_string(x) +
                                       " overflows when padded to " + std::to_string(pad));
  }
  return static_cast<uint32_t>(r);
}

}  // namespace

uint32_t kv_size_from_n_ctx(uint32_t n_ctx, uint32_t n_seq_max, bool unified, uint32_t pad) {
  if (pad == 0) {
    throw error(errc::invalid_arg, "kv_size_from_n_ctx: pad must be >= 1");
  }
  if (n_seq_max == 0 || n_seq_max > static_cast<uint32_t>(max_seq)) {
    throw error(errc::invalid_arg, "kv_size_from_n_ctx: n_seq_max = " + std::to_string(n_seq_max) +
                                       " is outside [1, " + std::to_string(max_seq) + "]");
  }
  const uint32_t n_ctx_padded = round_up(n_ctx, pad);
  const uint32_t kv_size = unified ? n_ctx_padded : round_up(n_ctx_padded / n_seq_max, pad);
  if (kv_size == 0) {
    throw error(errc::invalid_arg,
                "kv_size_from_n_ctx: n_ctx = " + std::to_string(n_ctx) +
                    " gives 0 cells per stream for n_seq_max = " + std::to_string(n_seq_max));
  }
  return kv_size;
}

}  // namespace babe::kv::policies
