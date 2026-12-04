// engine_sim: drives a memory_i like llama-server drives llama_context
// (docs/plan.md 13.1 "engine_sim", 13.3 G-14; llama-verification.md part 3,
// items 8-14). The memory bookkeeping goes through the helpers of
// babe_kv_policies (prompt_cache_reuse, checkpoint_store, context_shift,
// rollback_ubatch), so the tests of the engine flow test them as well.
//
// What it models (tools/server at 32da68d):
//   - slot selection: the idle, non-empty slot with the largest
//     lcp / prompt_size that is strictly above slot_prompt_similarity
//     (default 0.1); otherwise an idle slot, empty slots first, then the least
//     recently used one;
//   - context limit: a prompt of n_ctx_slot tokens or more is refused with
//     "request (N tokens) exceeds the available context size (M tokens), try
//     increasing it";
//   - prompt reuse: policies::prompt_cache_reuse (common prefix, optional
//     chunk reuse with n_cache_reuse, one token less on a full hit, the live
//     state if it can be kept, otherwise the newest usable checkpoint,
//     otherwise full re-processing);
//   - context checkpoints (n_ctx_checkpoints > 0): before every n_batch round
//     of a prompt, policies::checkpoint_store::maybe_checkpoint of what the
//     slot already holds (the server creates them before llama_decode; its
//     choice of batch boundaries near the prompt end is not modelled);
//   - prompt processing in n_batch rounds; a round that fails with "no
//     memory slot" first purges one idle slot (unified memory only), else
//     halves n_batch and retries; n_batch is restored after every successful
//     round; at n_batch == 1 the failure is "Context size has been
//     exceeded." and every processing slot is cleared;
//   - generation: when the slot is full (n_tokens + 1 >= n_ctx_slot), the
//     context shift of the server (policies::context_shift with n_keep /
//     n_discard) if ctx_shift is on, otherwise the error "context shift is
//     disabled" and the slot is released;
//   - decode as llama_context::decode: a pending update is applied first
//     (memory_update), batch_allocr::init with the memory, init_batch,
//     apply() and the (optional, simulated) computation of every ubatch; a
//     failing ubatch is rolled back with policies::rollback_ubatch and
//     decode returns -3 (GGML_STATUS_FAILED). The batch_allocr outlives the
//     context (L2).
//
// Slot i uses sequence id i. Token ids are opaque ints (the memory never sees
// them); positions are the token indices of the slot.
#pragma once

#include <babe_kv/batch.hpp>
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/memory.hpp>
#include <babe_kv/policies/checkpoint_store.hpp>
#include <babe_kv/types.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace babe::kv::testkit {

struct engine_config {
  uint32_t n_slots = 2;
  uint32_t n_ctx_slot = 4096;  // context of one slot (server slot.n_ctx)
  uint32_t n_batch = 2048;
  uint32_t n_ubatch = 512;
  float slot_prompt_similarity = 0.1f;
  bool unified = false;  // try_clear_idle_slots only purges with a unified memory
  // context checkpoints per slot (server n_ctx_checkpoints, 32 by default
  // there; 0 = off) and their minimum spacing (checkpoint_min_step)
  uint32_t n_ctx_checkpoints = 0;
  uint32_t checkpoint_min_step = 8192;
  uint32_t n_cache_reuse = 0;  // chunk reuse by KV shifting (server n_cache_reuse; 0 = off)
  bool ctx_shift = false;      // context shift when a generating slot is full (server default off)
  int32_t n_keep = 0;          // tokens kept by the context shift (< 0: the whole prompt)
  int32_t n_discard = 0;       // tokens discarded by the context shift (0: half of the rest)
};

/// One decode round of a prompt.
struct decode_attempt {
  uint32_t off = 0;      // first prompt token of the round
  uint32_t n_batch = 0;  // n_batch in effect
  uint32_t n_tokens = 0;
  int ret = 0;  // llama_decode result: 0 ok, 1 no memory slot, -1 invalid, -2 / -3 compute
  int cleared_slot = -1;  // idle slot purged after the failure, -1 if n_batch was halved
};

struct prompt_result {
  bool ok = false;
  std::string error;  // server error text
  int slot = -1;
  float similarity = 0.0f;  // lcp / prompt size of the chosen slot
  bool by_similarity = false;
  pos_t n_past = 0;              // reused prefix
  bool from_checkpoint = false;  // n_past comes from a restored checkpoint
  bool full_reprocess = false;   // a shared prefix could not be kept
  uint32_t n_chunks = 0;         // chunks moved by n_cache_reuse
  std::vector<decode_attempt> attempts;
};

/// Simulated computation of one applied ubatch (attention etc.); false =
/// the computation failed (llama_context::decode then rolls the ubatch back).
using compute_fn = std::function<bool(memory_context_i& ctx, const ubatch& ub)>;

class engine_sim {
 public:
  /// fn: K-shift callback for pending updates (nullptr: none).
  engine_sim(memory_i& mem, const engine_config& cfg, const shift_fn* fn = nullptr);

  [[nodiscard]] const engine_config& config() const noexcept { return cfg_; }

  /// Slot the server would pick for the prompt (-1 if every slot is busy);
  /// sim / by_sim report the similarity rule.
  [[nodiscard]] int select_slot(std::span<const int32_t> prompt, float* sim = nullptr,
                                bool* by_sim = nullptr) const;
  /// Full prompt flow; id_slot >= 0 forces a slot. The slot stays processing
  /// until release().
  prompt_result process_prompt(std::span<const int32_t> prompt, int id_slot = -1);
  /// Decodes one generated token at the slot's next position; returns the
  /// llama_decode code. A full slot is shifted first (ctx_shift) or, without
  /// ctx_shift or if the memory refuses the shift, the generation stops with
  /// ret_ctx_full and the slot is released.
  int generate(int slot, int32_t token);
  static constexpr int ret_ctx_full = -4;
  /// Ends the task of a slot (keeps its cached tokens).
  void release(int slot);
  /// Clears the cached tokens and the memory of a slot (seq_rm(slot, -1, -1)).
  void prompt_clear(int slot);
  /// Unified memory only: clears the first idle slot with cached tokens.
  bool try_clear_idle_slots();

  /// llama_decode of n tokens of `seq` at positions p0.. (output: last token
  /// if last_output). 0 ok, 1 no memory slot, -1 invalid batch, -2 the
  /// update failed, -3 apply() or the computation of a ubatch failed (that
  /// ubatch was rolled back).
  int decode(seq_id_t seq, pos_t p0, uint32_t n, bool last_output);

  /// Installs the simulated computation (empty: every ubatch succeeds).
  void set_compute(compute_fn fn) { compute_ = std::move(fn); }
  /// Sequences whose rollback the memory refused in the last failed decode.
  [[nodiscard]] const std::vector<seq_id_t>& last_rollback_refused() const noexcept {
    return rollback_refused_;
  }
  /// The checkpoints of the slots.
  [[nodiscard]] const policies::checkpoint_store& checkpoints() const noexcept { return ckpt_; }
  /// Context shifts done by generate().
  [[nodiscard]] uint64_t n_ctx_shifts() const noexcept { return n_shift_; }

  [[nodiscard]] const std::vector<int32_t>& tokens(int slot) const;
  [[nodiscard]] bool processing(int slot) const;
  [[nodiscard]] uint64_t n_decode_calls() const noexcept { return n_decode_; }

 private:
  struct slot_state {
    std::vector<int32_t> tokens;
    size_t n_prompt = 0;  // tokens of the current task's prompt
    bool processing = false;
    uint64_t t_last_used = 0;
  };

  memory_i& mem_;
  engine_config cfg_;
  std::optional<shift_fn> fn_;
  std::vector<slot_state> slots_;
  batch_allocr balloc_;  // outlives every context (L2)
  policies::checkpoint_store ckpt_;
  compute_fn compute_;
  std::vector<seq_id_t> rollback_refused_;
  uint64_t clock_ = 0;
  uint64_t n_decode_ = 0;
  uint64_t n_shift_ = 0;
};

}  // namespace babe::kv::testkit
