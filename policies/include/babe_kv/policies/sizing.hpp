// Sizing helpers of babe_kv_policies (docs/plan.md 10.2): engine bookkeeping,
// not part of the core library.
#pragma once

#include <cstdint>

namespace babe::kv::policies {

/// Padding llama.cpp applies to n_ctx and n_ctx_seq (src/llama-context.cpp:
/// 395-401, docs/llama-verification.md part 3, item 15).
inline constexpr uint32_t llama_n_ctx_pad = 256;

/// Cells per stream (memory_params::kv_size) for a context of n_ctx tokens,
/// like llama.cpp's n_ctx_seq:
///   n_ctx' = round_up(n_ctx, pad)
///   unified:     kv_size = n_ctx'
///   non-unified: kv_size = round_up(n_ctx' / n_seq_max, pad)   (floor division)
/// The default pad is llama.cpp's 256; pad = 1 gives the plain
/// unified ? n_ctx : n_ctx / n_seq_max. Board values (n_ctx 4096 / 8192 with 1
/// or 2 sequences) are identical for both. Throws error(invalid_arg) if
/// pad == 0, n_seq_max is outside [1, max_seq], the result is 0 or a value
/// overflows uint32_t.
uint32_t kv_size_from_n_ctx(uint32_t n_ctx, uint32_t n_seq_max, bool unified,
                            uint32_t pad = llama_n_ctx_pad);

}  // namespace babe::kv::policies
