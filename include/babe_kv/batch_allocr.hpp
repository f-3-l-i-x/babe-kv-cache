// Batch validation and splitting into ubatches (docs/plan.md 4.4), the
// counterpart of llama_batch_allocr (src/llama-batch.{h,cpp}).
//
// init() copies and validates a batch_view (rules: docs/policies.md, "Batch
// validation"; deviations from llama.cpp: docs/semantics.md). The split_*
// functions then hand out the tokens in ubatches until an empty ubatch is
// returned. All ubatches live in an arena owned by the allocator.
//
// Lifetime: a ubatch stays valid until the next init() or ubatch_reserve(),
// or until the allocator is destroyed. split_reset() does not invalidate
// ubatches; neither does moving the allocator. The allocator must outlive
// every memory context created from it (plan section 5, L2); contexts take
// an epoch_token to refuse work once their ubatches are gone.
#pragma once

#include <babe_kv/batch.hpp>
#include <babe_kv/export.h>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace babe::kv {

class memory_i;

class BABE_KV_EXPORT batch_allocr {
 public:
  /// Observes the lifetime of the ubatches an allocator has handed out
  /// (contract L2). Taken with epoch(); expired() becomes true once those
  /// ubatches are invalidated by init(), ubatch_reserve() or the
  /// destruction of the allocator. The token stays safe to query after the
  /// allocator is gone. A default-constructed token observes nothing and
  /// never expires.
  class epoch_token {
   public:
    epoch_token() = default;
    [[nodiscard]] bool expired() const noexcept { return state_ && *state_ != epoch_; }
    /// true if the token observes an allocator.
    [[nodiscard]] bool tracking() const noexcept { return static_cast<bool>(state_); }

   private:
    friend class batch_allocr;
    epoch_token(std::shared_ptr<const uint64_t> state, uint64_t epoch) noexcept
        : state_(std::move(state)), epoch_(epoch) {}
    std::shared_ptr<const uint64_t> state_;
    uint64_t epoch_ = 0;
  };

  /// Source of ubatches for an allocator that does not own its batch: the
  /// plugin side of the C ABI forwards the split calls to the allocator of
  /// the host (babe_kv_splitter, see cabi::c_split_source in abi.hpp).
  class BABE_KV_EXPORT split_source {
   public:
    split_source() = default;
    split_source(const split_source&) = delete;
    split_source& operator=(const split_source&) = delete;
    virtual ~split_source();

    virtual void split_reset() noexcept = 0;
    virtual ubatch split_simple(uint32_t n_ubatch) = 0;
    virtual ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail) = 0;
    virtual ubatch split_seq(uint32_t n_ubatch) = 0;
    [[nodiscard]] virtual uint32_t n_tokens() const noexcept = 0;
    [[nodiscard]] virtual uint32_t n_used() const noexcept = 0;
  };

  batch_allocr();
  /// Forwarding allocator: split_reset(), split_*(), n_tokens() and n_used()
  /// go to `src`, which must outlive the allocator. init() and
  /// ubatch_reserve() throw error(unsupported); n_outputs(), out_ids() and
  /// seq_pos_min/max() report nothing (0, empty, -1); generation() is 0 and
  /// epoch() observes nothing (L2 is enforced by the owner of the real
  /// allocator). The split_* argument checks of this class still apply.
  explicit batch_allocr(split_source& src);
  ~batch_allocr();
  batch_allocr(const batch_allocr&) = delete;
  batch_allocr& operator=(const batch_allocr&) = delete;
  batch_allocr(batch_allocr&&) noexcept;
  batch_allocr& operator=(batch_allocr&&) noexcept;

  /// Copies and validates the batch (llama_batch_allocr::init), then calls
  /// split_reset(). `mem` (may be nullptr) supplies the stored positions per
  /// sequence and the stream count. n_seq_max must be in [1, max_seq],
  /// otherwise error(invalid_arg); an invalid batch throws
  /// error(invalid_batch). Invalidates all earlier ubatches; after a throw
  /// the allocator is empty (n_tokens() == 0).
  void init(const batch_view& batch, const memory_i* mem, uint32_t n_seq_max, bool output_all);

  /// Changes whenever the existing ubatches are invalidated (init(),
  /// ubatch_reserve()).
  [[nodiscard]] uint64_t generation() const noexcept;
  /// Token that observes the current ubatches (see epoch_token).
  [[nodiscard]] epoch_token epoch() const;

  [[nodiscard]] uint32_t n_tokens() const noexcept;
  [[nodiscard]] uint32_t n_outputs() const noexcept;
  /// Tokens handed out in ubatches since the last split_reset().
  [[nodiscard]] uint32_t n_used() const noexcept;
  /// Batch indices of the output tokens in the order they were handed out
  /// (llama_batch_allocr::get_out_ids); cleared by split_reset(). The span
  /// is invalidated by the next split call.
  [[nodiscard]] std::span<const uint32_t> out_ids() const noexcept;

  /// Smallest / largest position of sequence s in the whole input batch, -1
  /// if s has no token in it (or is outside [0, n_seq_max)).
  [[nodiscard]] pos_t seq_pos_min(seq_id_t s) const noexcept;
  [[nodiscard]] pos_t seq_pos_max(seq_id_t s) const noexcept;

  /// Marks every token as unused again; existing ubatches stay valid.
  void split_reset() noexcept;

  /// The next <= n_ubatch unused tokens in input order.
  /// n_ubatch == 0 -> error(invalid_arg) (also for the other splits).
  ubatch split_simple(uint32_t n_ubatch);

  /// Equal-length sequence sets: up to n_ubatch disjoint sequence sets (with
  /// `sequential`, their first seq ids must be consecutive), each with the
  /// same number of tokens. With `sequential` and a token that belongs to
  /// several sequences, an empty ubatch is returned (llama.cpp: "you may
  /// need to use the -kvu flag"). n_keep_tail > 0 keeps the trailing
  /// n_keep_tail tokens of every sequence in the same ubatch
  /// (n_ubatch > n_keep_tail required, otherwise error(invalid_arg)).
  ubatch split_equal(uint32_t n_ubatch, bool sequential, uint32_t n_keep_tail = 0);

  /// One sequence set per ubatch: starting at the first unused token, later
  /// tokens whose sequence set is a subset of the current one are appended.
  ubatch split_seq(uint32_t n_ubatch);

  /// A well-defined worst-case ubatch of n_seqs sequences (ids 0..n_seqs-1)
  /// with n_seq_tokens tokens each, for reservation (init_full). Clears the
  /// allocator like init() (earlier ubatches become invalid). Throws
  /// error(invalid_arg) if a count is 0, n_seqs > max_seq or the product
  /// overflows.
  ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);

 private:
  struct impl;
  std::unique_ptr<impl> impl_;
};

/// Engine helper: splits n tokens into chunks of at most `chunk` tokens
/// (n_batch rounds), e.g. chunk_sizes(5000, 2048) == {2048, 2048, 904}.
/// n == 0 gives an empty vector; chunk == 0 throws error(invalid_arg).
BABE_KV_EXPORT std::vector<uint32_t> chunk_sizes(uint32_t n, uint32_t chunk);

}  // namespace babe::kv
