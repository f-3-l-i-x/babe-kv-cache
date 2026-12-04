// Memory interface (docs/plan.md section 5) -- M2 subset.
//
// M2 needs only what batch_allocr::init asks of a memory: the position range
// of every sequence (the "Y = X + 1" continuity rule, coupled sequences, auto
// positions) and the stream count (tokens of several sequences are rejected
// when every sequence has its own stream). M3 completes memory_i with the
// batch, sequence, state and diagnostic operations of plan section 5 and adds
// memory_context_i, attn_context_i and recr_context_i.
#pragma once

#include <babe_kv/export.h>
#include <babe_kv/model_spec.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <string>

namespace babe::kv {

/// Description of a memory instance (plan section 5).
struct memory_info {
  std::string name;             // e.g. "kv", "kv_iswa", "recurrent", "hybrid"
  std::string version;          // implementation version
  std::string origin;           // "builtin" or the plugin path
  std::string state_format_id;  // identifies the state payload format
  memory_kind kind = memory_kind::attention;
  uint64_t caps = 0;      // capability bits (plan section 5, M3)
  uint32_t n_stream = 1;  // KV streams; 1 if unified or without KV streams
  bool unified = false;
  swa_type swa = swa_type::none;
  uint32_t n_swa = 0;
};

class BABE_KV_EXPORT memory_i {
 public:
  memory_i() = default;
  memory_i(const memory_i&) = delete;
  memory_i& operator=(const memory_i&) = delete;
  virtual ~memory_i();

  [[nodiscard]] virtual const memory_info& info() const = 0;

  /// Smallest / largest position stored for sequence s, -1 if s is empty
  /// (llama_memory_i::seq_pos_min/max).
  [[nodiscard]] virtual pos_t seq_pos_min(seq_id_t s) const = 0;
  [[nodiscard]] virtual pos_t seq_pos_max(seq_id_t s) const = 0;
};

}  // namespace babe::kv
