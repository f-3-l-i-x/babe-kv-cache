// Context shift of babe_kv_policies (docs/plan.md 10.2, docs/policies.md
// "Context shift"), modelled on llama-server's context shift (tools/server at
// 32da68d, server-context.cpp:3769-3825; verified in
// docs/llama-verification.md part 3, item 14):
//   n_left    = n_tokens - n_keep
//   n_discard = n_discard ? n_discard : n_left / 2, clamped to [0, max(0, n_left - 1)]
//   seq_rm (seq, n_keep, n_keep + n_discard)
//   seq_add(seq, n_keep + n_discard, n_tokens, -n_discard)
// The server leaves the K-shift to the next llama_decode; context_shift
// applies it at once (init_update(fn).apply()), so the memory is ready for
// init_batch when it returns (V5).
#pragma once

#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>

namespace babe::kv::policies {

class checkpoint_store;

/// Effective number of discarded tokens for a sequence of n_tokens tokens
/// (the server's rule above; n_discard == 0 selects half of the tokens after
/// n_keep). Throws error(invalid_arg) for negative arguments.
[[nodiscard]] pos_t context_shift_discard(pos_t n_tokens, pos_t n_keep, pos_t n_discard);

/// Discards context_shift_discard(n_tokens, n_keep, n_discard) tokens of seq
/// after the first n_keep and moves the rest down, with n_tokens =
/// seq_pos_max(seq) + 1 (the sequence holds positions 0 .. n_tokens - 1).
/// n_keep is the value the engine already adjusted (the server adds 1 for
/// BOS and limits it to n_ctx - 4). Then the K-shift runs with fn
/// (init_update(&fn).apply()) and the checkpoints of seq in `ckpt` are
/// dropped (the server clears them with the prompt). Returns false, with the
/// memory unchanged, if get_can_shift() is false or the memory refuses the
/// seq_rm or the seq_add (e.g. a cell shared with another sequence, S-21);
/// true otherwise, also when nothing is discarded (empty sequence or
/// n_discard 0 after clamping). When it returns true no K-shift is pending
/// (a shift that was pending before is applied as well). Throws error(invalid_arg) for seq < 0 or
/// negative n_keep / n_discard, and error(internal) if the K-shift fails
/// after the positions moved (no fn for a RoPE model, or fn throws): the
/// shift is then pending (V5) until init_update succeeds.
bool context_shift(memory_i& mem, seq_id_t seq, pos_t n_keep, pos_t n_discard, const shift_fn& fn,
                   checkpoint_store* ckpt = nullptr);

}  // namespace babe::kv::policies
