// Basic scalar types shared by the whole library (docs/plan.md section 4.1).
#pragma once

#include <cstdint>

namespace babe::kv {

/// Token position inside a sequence (llama_pos).
using pos_t = int32_t;
/// Sequence id (llama_seq_id).
using seq_id_t = int32_t;

/// Maximum number of sequences; equals LLAMA_MAX_SEQ (src/llama-cparams.h:8,
/// verified in docs/llama-verification.md, section 3.16).
inline constexpr int32_t max_seq = 256;

}  // namespace babe::kv
