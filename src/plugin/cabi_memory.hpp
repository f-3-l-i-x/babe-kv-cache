// Host-side adapters over the C ABI v1 (docs/plan.md 11.4): a checked copy of
// a plugin descriptor (plugin_binding) and cabi_memory / cabi_mctx, which
// implement memory_i / memory_context_i over the plugin's C vtables.
//
// Error mapping (plan 11.4):
//   E_NO_SLOT in init_*                    -> context with failed_prepare
//   E_REFUSED in can_seq_rm / seq_rm       -> false
//   failure of cpy_kv / get_kv / mask      -> false / view with data == nullptr
//   any other failure                      -> error(to_errc(status),
//                                             "<plugin>: <op>: <message>")
// Internal header (not installed).
#pragma once

#include <babe_kv/abi.hpp>
#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/memory.hpp>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/params.hpp>
#include <babe_kv/plugin_loader.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace babe::kv::plugin {

/// Host copy of a checked descriptor: the descriptor and its vtables are
/// copied up to their struct_size (later fields read as NULL), strings are
/// copied, unknown capability bits are dropped.
struct plugin_binding {
  babe_kv_plugin desc{};
  babe_kv_memory_vtbl mvt{};
  babe_kv_mctx_vtbl cvt{};
  std::string name;
  std::string version;
  std::string description;
  std::string state_format_id;
  uint64_t caps = 0;
  std::vector<std::string> arch_bindings;
  std::vector<uint32_t> layer_kind_bindings;
  std::shared_ptr<plugin_library> lib;  // keeps the code alive (nullptr in-process)
  std::string origin;

  [[nodiscard]] bool has(uint64_t cap) const noexcept { return (caps & cap) != 0; }
};

/// Checks the descriptor (plan 11.4 step 5); throws error(abi) with the reason.
std::shared_ptr<const plugin_binding> bind_descriptor(const babe_kv_plugin* desc,
                                                      std::shared_ptr<plugin_library> lib,
                                                      std::string origin);

/// supports() of the plugin; false with *why on rejection or failure.
bool plugin_supports(const plugin_binding& b, const model_memory_spec& spec,
                     const memory_params& params, std::string* why);

/// Creates an instance through the plugin's create().
std::unique_ptr<memory_i> make_cabi_memory(std::shared_ptr<const plugin_binding> b,
                                           const model_memory_spec& spec,
                                           const memory_params& params);

}  // namespace babe::kv::plugin
