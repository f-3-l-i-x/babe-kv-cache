#include <babe_kv/error.hpp>
#include <babe_kv/memory.hpp>

#include <memory>
#include <string>

namespace babe::kv {

// Out-of-line key functions: one vtable and typeinfo each, exported from babe_kv.
attn_context_i::~attn_context_i() = default;
recr_context_i::~recr_context_i() = default;
memory_context_i::~memory_context_i() = default;
memory_i::~memory_i() = default;
detail::composable_i::~composable_i() = default;
detail::state_stage::~state_stage() = default;

std::string_view to_string(memory_status s) noexcept {
  switch (s) {
    case memory_status::success:
      return "success";
    case memory_status::no_update:
      return "no_update";
    case memory_status::failed_prepare:
      return "failed_prepare";
    case memory_status::failed_compute:
      return "failed_compute";
  }
  return "unknown";
}

size_t memory_i::state_size(seq_id_t seq, uint32_t flags) const {
  counting_writer w;
  state_write(w, seq, flags);
  return w.n_bytes();
}

namespace detail {

void composable_i::validate_seq_op(const seq_op& op) const {
  const errc code = check_seq_op(op);
  if (code != errc::ok) {
    throw error(code, "sequence operation refused (" + std::string(to_string(code)) + ")");
  }
}

std::unique_ptr<state_stage> composable_i::stage_state_read(io_read_i& /*io*/, seq_id_t /*seq*/,
                                                            uint32_t /*flags*/) {
  throw error(errc::unsupported, "stage_state_read: the memory cannot stage a state read");
}

bool composable_i::commit_state_read(state_stage& /*stage*/) noexcept {
  return false;
}

}  // namespace detail

}  // namespace babe::kv
