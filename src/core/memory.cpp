#include <babe_kv/memory.hpp>

namespace babe::kv {

// Out-of-line key function: one vtable and typeinfo, exported from babe_kv.
memory_i::~memory_i() = default;

}  // namespace babe::kv
