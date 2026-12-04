// Prompt cache reuse of babe_kv_policies (docs/plan.md 10.2, docs/policies.md
// "Prompt cache reuse"): how much of a new prompt a sequence of the memory
// can keep, modelled on llama-server (tools/server at 32da68d; verified in
// docs/llama-verification.md part 3, items 9-12).
//
// Positions are token indices: the sequence holds prompt token i at
// position i (text prompts, as in the server).
#pragma once

#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace babe::kv::policies {

class checkpoint_store;

/// Length of the common prefix of the cached tokens and the prompt (server
/// get_common_prefix).
[[nodiscard]] size_t common_prefix(std::span<const int32_t> cached,
                                   std::span<const int32_t> prompt) noexcept;

/// n_common / n_prompt as float (the server's slot similarity, 9 / 21 =
/// 0.43 on the board); 0 for an empty prompt.
[[nodiscard]] float similarity(size_t n_common, size_t n_prompt) noexcept;

/// Smallest position a token at position p still attends to under the
/// window of `info` (kv_cache::is_masked_swa); 0 without a window, p if the
/// window masks every earlier cell.
[[nodiscard]] pos_t first_visible(const memory_info& info, pos_t p) noexcept;

/// Whether a sequence that holds the positions [pos_min, pos_max] (without
/// holes) can continue at n_past, i.e. keep positions [0, n_past) and
/// evaluate the next token at n_past:
///   n_past <= 0                -> true (nothing is kept);
///   recurrent / hybrid memory  -> pos_max + 1 == n_past (a recurrent state
///                                 cannot be rolled back);
///   otherwise (attention)      -> pos_max >= n_past - 1 and
///                                 pos_min <= first_visible(info, n_past),
///                                 so every cell the token at n_past attends
///                                 to is present (pos_min <= 0 without a
///                                 window).
/// An empty sequence (pos_min < 0) cannot continue at n_past > 0.
[[nodiscard]] bool can_continue_at(const memory_info& info, pos_t pos_min, pos_t pos_max,
                                   pos_t n_past) noexcept;

/// can_continue_at with the live state of `seq` (seq_pos_min / seq_pos_max).
/// For a sliding window this is the server's reuse rule with the clamp quirk
/// fixed (docs/semantics.md S-48): pos_min <= max(0, n_past - n_swa + 1).
[[nodiscard]] bool can_reuse_prefix(const memory_i& mem, seq_id_t seq, pos_t n_past);

/// Options of prompt_cache_reuse.
struct reuse_options {
  /// llama-server's n_cache_reuse: after the common prefix, chunks of at
  /// least this many cached tokens that reappear later in the prompt are
  /// moved to their new positions (seq_rm of the gap + seq_add, then the
  /// K-shift). 0 disables it. Needs `shift`, get_can_shift() and an
  /// attention memory; otherwise it is skipped.
  uint32_t n_cache_reuse = 0;
  /// K-shift for the moved chunks (applied before prompt_cache_reuse
  /// returns), e.g. babe::kv::rope_shift_fn(spec).
  const shift_fn* shift = nullptr;
};

struct reuse_result {
  /// Number of prompt tokens the sequence now holds (positions
  /// [0, n_past)); the engine evaluates prompt[n_past, ...). Always
  /// < prompt.size() for a non-empty prompt (one token is evaluated for the
  /// logits).
  pos_t n_past = 0;
  /// Common prefix of cached and prompt (before chunk reuse and the
  /// full-hit decrement).
  size_t n_prefix = 0;
  /// The live state could not be kept and a checkpoint was restored.
  bool from_checkpoint = false;
  /// Neither the live state nor a checkpoint could be used: the sequence was
  /// cleared ("forcing full prompt re-processing" in the server) although
  /// some prefix was shared.
  bool full_reprocess = false;
  /// Chunks and tokens moved by n_cache_reuse.
  uint32_t n_chunks = 0;
  uint32_t n_chunk_tokens = 0;
};

/// Reuses what `seq` already holds for a new prompt (plan 10.2):
///   1. n_past = common_prefix(cached, prompt); optional chunk reuse
///      (reuse_options::n_cache_reuse); a full hit keeps one token less, so
///      that at least one token is evaluated (server n_past--);
///   2. if can_reuse_prefix(seq, n_past) and seq_rm(seq, n_past, -1)
///      succeeds: the live state is kept;
///   3. otherwise ckpt->restore_at_or_before(seq, n_past), if a store is
///      given and holds a usable checkpoint;
///   4. otherwise seq_rm(seq, -1, -1): n_past = 0.
/// Checkpoints of seq that hold positions which are not shared any more are
/// dropped (server: pos_max > pos_next or n_tokens > n_prefix). `cached`
/// must be the tokens the sequence holds at positions 0, 1, ... Throws
/// error(invalid_arg) for seq < 0; error(internal) if the K-shift of moved
/// chunks fails (the shift then stays pending, V5).
reuse_result prompt_cache_reuse(memory_i& mem, seq_id_t seq, std::span<const int32_t> cached,
                                std::span<const int32_t> prompt, checkpoint_store* ckpt,
                                const reuse_options& opts);

/// Plan 10.2 signature: returns reuse_result::n_past.
pos_t prompt_cache_reuse(memory_i& mem, seq_id_t seq, std::span<const int32_t> cached,
                         std::span<const int32_t> prompt, checkpoint_store* ckpt = nullptr);

}  // namespace babe::kv::policies
