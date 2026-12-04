// Batch input and micro-batches (docs/plan.md 4.4).
//
// batch_view is what the engine hands in (llama_batch without token ids and
// embeddings: the cache never needs them). ubatch is one micro-batch of a
// split (llama_ubatch); its spans point into the arena of the batch_allocr
// that produced it and stay valid until that allocator's next init() /
// ubatch_reserve() or its destruction (split_reset() keeps them valid).
#pragma once

#include <babe_kv/types.hpp>

#include <cstdint>
#include <span>

namespace babe::kv {

/// Input batch from the engine. All arrays have n_tokens entries.
struct batch_view {
  uint32_t n_tokens = 0;
  const pos_t* pos = nullptr;         // nullptr -> continue at seq_pos_max(seq)+1 per first seq
  const int32_t* n_seq_id = nullptr;  // nullptr -> 1 sequence per token
  const seq_id_t* const* seq_id = nullptr;  // nullptr -> sequence 0
  const int8_t* output = nullptr;           // nullptr -> last token only (or all with output_all)
};

/// One micro-batch (== llama_ubatch). Tokens are stored in ubatch order;
/// batch_idx maps each back to its index in the batch_view.
///
/// Shapes (docs/llama-verification.md part 2, E3):
///   split_simple: equal_seqs = false, n_seq_tokens = 1, n_seqs = n_tokens
///   split_equal:  equal_seqs = true, n_tokens = n_seq_tokens * n_seqs, set-major
///                 layout [set0 x n_seq_tokens, set1 x n_seq_tokens, ...]
///   split_seq:    equal_seqs = true, n_seqs = 1, n_seq_tokens = n_tokens
/// n_seqs counts sequence *sets* (the seq ids of one token), so
/// n_seqs_unq >= n_seqs is possible when tokens belong to several sequences.
struct ubatch {
  uint32_t n_tokens = 0;      // n_seq_tokens * n_seqs
  uint32_t n_seq_tokens = 0;  // tokens per sequence set
  uint32_t n_seqs = 0;        // sequence sets in the ubatch
  uint32_t n_seqs_unq = 0;    // unique sequence ids in the ubatch
  bool equal_seqs = false;

  std::span<const pos_t> pos;               // [n_tokens]
  std::span<const int32_t> n_seq_id;        // [n_tokens]
  std::span<const seq_id_t* const> seq_id;  // [n_tokens], each with n_seq_id[i] entries
  std::span<const seq_id_t> seq_id_unq;     // [n_seqs_unq], ascending
  std::span<const int32_t> seq_idx;         // [max_seq]: seq -> index in seq_id_unq, otherwise -1
  std::span<const int8_t> output;           // [n_tokens], 0 or 1
  std::span<const uint32_t> batch_idx;      // [n_tokens], index in the batch_view

  /// An empty ubatch (n_tokens == 0) means: nothing left to split.
  [[nodiscard]] bool empty() const noexcept { return n_tokens == 0; }
};

}  // namespace babe::kv
