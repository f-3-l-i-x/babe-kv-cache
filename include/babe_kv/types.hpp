// Basic scalar types shared by the whole library (docs/plan.md section 4.1).
#pragma once

#include <cstdint>
#include <limits>

namespace babe::kv {

/// Token position inside a sequence (llama_pos).
using pos_t = int32_t;
/// Sequence id (llama_seq_id).
using seq_id_t = int32_t;

/// Largest position a memory can store. INT32_MAX itself is reserved: it is
/// the open upper end of a position range (p1 < 0 means "infinity", i.e.
/// [p0, INT32_MAX)), so a stored INT32_MAX could never be removed by a
/// full-range operation and seq_pos_max + 1 would overflow (S-28).
inline constexpr pos_t max_pos = std::numeric_limits<pos_t>::max() - 1;

/// Maximum number of sequences; equals LLAMA_MAX_SEQ (src/llama-cparams.h:8,
/// verified in docs/llama-verification.md, section 3.16).
inline constexpr int32_t max_seq = 256;

}  // namespace babe::kv
