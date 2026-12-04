#include <babe_kv/memory.hpp>

namespace babe::kv {

// Out-of-line key functions: one vtable and typeinfo each, exported from babe_kv.
attn_context_i::~attn_context_i() = default;
recr_context_i::~recr_context_i() = default;
memory_context_i::~memory_context_i() = default;
memory_i::~memory_i() = default;
detail::composable_i::~composable_i() = default;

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

}  // namespace babe::kv
