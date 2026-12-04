// Operator policies handed over when a memory is created (docs/plan.md 10.1).
//
// memory_params fixes everything for the whole lifetime of a memory; there
// are no runtime changes. validate() checks the generic rules against a
// model_memory_spec; implementations check their own option_bag keys.
#pragma once

#include <babe_kv/dtype.hpp>
#include <babe_kv/export.h>

#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>

namespace babe::kv {

class allocator_i;
struct model_memory_spec;

/// Free-form options for an implementation. Every key has the form
/// "<prefix>.<name>" with a non-empty prefix (e.g. "acme.page_size");
/// unprefixed keys are reserved for babe_kv and rejected by validate().
using option_bag = std::map<std::string, std::string>;

struct BABE_KV_EXPORT memory_params {
  uint32_t kv_size = 4096;  // cells PER STREAM (see policies::kv_size_from_n_ctx)
  uint32_t n_seq_max = 1;   // = server slots
  uint32_t n_ubatch = 512;  // upper bound for init_batch; SWA size and init_full
  dtype type_k = dtype::f16;
  dtype type_v = dtype::f16;
  bool unified = false;  // false: one stream per sequence (llama_context default)
  bool v_trans = false;
  bool swa_full = false;
  bool require_contiguous = false;
  uint32_t n_kv_pad = 1;  // 256 = llama.cpp fidelity
  uint32_t rs_size = 0;   // recurrent state cells; 0 -> max(1, n_seq_max)
  std::string impl;       // empty = architecture decides; otherwise override within the memory_kind
  option_bag options;     // passed through to the implementation
  allocator_i* alloc = nullptr;  // nullptr -> default_allocator()

  /// Number of KV streams: 1 if unified, otherwise n_seq_max.
  [[nodiscard]] uint32_t n_stream() const noexcept { return unified ? 1 : n_seq_max; }
  /// Recurrent state cells: rs_size, or max(1, n_seq_max) if rs_size == 0.
  [[nodiscard]] uint32_t rs_cells() const noexcept {
    return rs_size != 0 ? rs_size : (n_seq_max > 1 ? n_seq_max : 1);
  }

  /// Checks the params against the spec (plan 10.1); throws
  /// error(invalid_arg) for a violated rule and error(unsupported) for a
  /// feature that is reserved in v0.1 (n_pos_per_token > 1, kv_reuse_from).
  /// The rules are listed in docs/policies.md ("memory_params").
  void validate(const model_memory_spec& spec) const;
};

/// For implementations: throws error(invalid_arg) if `options` contains a key
/// "<prefix>.<name>" whose name is not in `known` (catches typos). Keys with
/// other prefixes are ignored.
BABE_KV_EXPORT void check_known_options(const option_bag& options, std::string_view prefix,
                                        std::initializer_list<std::string_view> known);

}  // namespace babe::kv
