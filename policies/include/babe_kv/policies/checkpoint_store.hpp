// Context checkpoints of babe_kv_policies (docs/plan.md 10.2, docs/policies.md
// "Checkpoints"), modelled on llama-server's context checkpoints
// (n_ctx_checkpoints / checkpoint_min_step, tools/server at 32da68d; verified
// in docs/llama-verification.md part 3, item 9).
//
// A checkpoint is a snapshot of one sequence taken with
// memory_i::state_write(seq, state_partial_only): the part of the state that
// cannot be recomputed by trimming (the sliding-window or recurrent part).
// For a memory without such a part (a plain kv cache writes an empty
// partial state) the full sequence state is stored instead (state_all), so
// a checkpoint always restores what it claims (docs/semantics.md S-48).
// Restoring uses state_read with the same flags, which is atomic.
#pragma once

#include <babe_kv/memory.hpp>
#include <babe_kv/types.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace babe::kv::policies {

/// One stored snapshot of a sequence.
struct checkpoint {
  pos_t pos_min = -1;  // seq_pos_min / seq_pos_max of the sequence when it was taken
  pos_t pos_max = -1;
  uint32_t flags = state_partial_only;  // flags of state_write / state_read
  std::vector<std::byte> data;          // the state_write payload
};

class checkpoint_store {
 public:
  /// At most max_per_seq checkpoints per sequence (0 disables the store);
  /// a new checkpoint needs pos_max > last pos_max + min_interval_tokens
  /// (the server's n_tokens_start > last.n_tokens + checkpoint_min_step).
  /// The server defaults are 32 and 8192 (n_ctx_checkpoints,
  /// checkpoint_min_step); the plan's defaults are smaller.
  explicit checkpoint_store(uint32_t max_per_seq = 8, uint32_t min_interval_tokens = 512) noexcept
      : max_per_seq_(max_per_seq), min_interval_(min_interval_tokens) {}

  /// Takes a checkpoint of seq, to be called before the engine decodes the
  /// next batch (the server creates it before llama_decode, so it holds what
  /// is already in the memory). pos_max is the last position of seq in the
  /// memory (error(invalid_arg) otherwise). Stored unless the store is
  /// disabled, seq is empty, or pos_max <= p + min_interval_tokens, where p
  /// is the largest pos_max <= pos_max among the checkpoints of seq (with
  /// min_interval_tokens == 0 always). A checkpoint with the same pos_max is
  /// replaced; when seq has max_per_seq checkpoints, the oldest is dropped.
  /// Returns true if a checkpoint was stored. Errors of state_write
  /// propagate (error(pending_update) with a pending K-shift, V5).
  bool maybe_checkpoint(const memory_i& mem, seq_id_t seq, pos_t pos_max);

  /// Restores the newest usable checkpoint of seq for continuing at most at
  /// `target` (server get_reuse): a checkpoint [pos_min, pos_max] with
  /// pos_max <= target continues at n = min(target, max(pos_min + 1,
  /// pos_max)) (an attention or window checkpoint re-evaluates its last
  /// token, a recurrent one continues after it), and it is usable if
  /// can_continue_at(info, pos_min, pos_max, n) and n >= 1. The checkpoint is read with
  /// state_read(seq, flags) (atomic), then seq_rm(seq, n, -1) trims what the
  /// engine re-evaluates. A checkpoint that fails to load is skipped (the
  /// memory is unchanged) and the next older one is tried. Returns n, or
  /// nullopt if no checkpoint could be used (the memory is unchanged).
  std::optional<pos_t> restore_at_or_before(memory_i& mem, seq_id_t seq, pos_t target);

  /// Drops the checkpoints of seq that hold a position >= pos (pos_max >=
  /// pos); seq < 0: of every sequence.
  void invalidate_after(seq_id_t seq, pos_t pos);
  /// Drops every checkpoint of seq (seq < 0: all).
  void clear(seq_id_t seq = -1);

  /// Checkpoints of seq, oldest first.
  [[nodiscard]] const std::vector<checkpoint>& checkpoints(seq_id_t seq) const;
  /// Number of checkpoints of all sequences.
  [[nodiscard]] size_t size() const noexcept;
  /// Bytes held by all checkpoints.
  [[nodiscard]] size_t bytes() const noexcept;
  [[nodiscard]] uint32_t max_per_seq() const noexcept { return max_per_seq_; }
  [[nodiscard]] uint32_t min_interval_tokens() const noexcept { return min_interval_; }

 private:
  uint32_t max_per_seq_;
  uint32_t min_interval_;
  std::map<seq_id_t, std::vector<checkpoint>> by_seq_;
};

}  // namespace babe::kv::policies
