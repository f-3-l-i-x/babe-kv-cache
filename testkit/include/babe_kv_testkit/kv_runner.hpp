// kv_runner: executes an op sequence against a kv_cache and the shadow_kv
// oracle and checks the contracts after every step (docs/plan.md 13.4 P-MB
// metadata part, P-RING, P-ATOM for kv; contracts V1-V5 of section 5).
//
// Checks (the id is reported in run_result::check and used by the shrinker
// to keep a failure of the same kind):
//   exception        an op threw (or did not throw) differently from the model
//   batch_validation batch_allocr::init and the model disagree on a batch
//   status           init_batch / init_update status differs from the model
//   ubatch           the context's ubatch differs from the split
//   slot             cell placement differs from the reference ring search, or
//                    a cell is handed out twice / while in use (P-RING)
//   apply            apply() returned false for a valid context
//   state            cells / heads / used / shifts / seq_pos_* differ (P-MB)
//   invariants       check_invariants() threw (V4)
//   digest           a failed or dry-run operation changed state_digest
//                    (V1, V2, P-ATOM)
//   can_seq_rm       can_seq_rm != seq_rm (V3)
//   check_seq_op     the composite dry run disagrees with the operation
//   pending_shift    V5: state_write / init_batch with a pending shift
//   state            state I/O (state_rt / checkpoint ops through the host
//                    envelope): outcome differs from the model, a refused
//                    save wrote bytes, saved_state_size or state_size is
//                    not exact, a refused load changed state_digest (S-44),
//                    or state_write is not byte-identical after a
//                    failed_prepare (V1)
//   shift_fn         the K-shift callback got wrong layers, streams or deltas
//   mask             KQ mask / n_kv / stream maps differ from the model
//   capacity         P-RING: failed_prepare <=> not enough free cells
//   data             P-MB data part: cpy_k/cpy_v refused, or the K/V bytes of
//                    a cell (any cell, any layer, also freed ones) differ from
//                    the payload the model says it holds, read from the
//                    tensors and through get_k/get_v (batch context after
//                    every ubatch, init_full context after every op)
//   isolation        P-ISO: an op on sequence A changed position, shift or
//                    K/V bytes of a cell that another sequence B can still
//                    see (hash per sequence)
//   stale_context    iSWA (L1 / L2): a kept, partly applied context could
//                    be applied after the memory changed or the allocator
//                    was re-initialised
//   recurrent        recurrent (run_recr_case): a state's cell, sharing,
//                    s_copy or the rows a ubatch starts from differ from
//                    the model, or the cells of a ubatch are not one block
//   window           iSWA, P-SWA-1 (run_options::check_window): the SWA
//                    layers of a token see other positions than a full cache
//                    with the window
//   h1               hybrid (run_hybr_case): a sequence ends at different
//                    positions in the attention and the recurrent child
//
// Data: after every applied ubatch the runner writes, for every layer, the
// K/V rows h(payload) = payload_value(payload, il, K/V, d) of each token
// (f32 input, as {n_embd, n_tokens} or {head_dim, n_head_kv, n_tokens} in
// alternating layers) through cpy_k / cpy_v; the expected bytes are those
// values converted to the cache dtype (from_f32).
//
// The runner never uses gtest assertions, so it can be re-run by the
// shrinker; it returns the first failure.
#pragma once

#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/shadow_model.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace babe::kv::testkit {

struct run_options {
  shadow_fault fault = shadow_fault::none;  // mutation tests of the harness
  bool check_mask = true;
  bool check_data = true;       // P-MB data part (write via cpy, read via get)
  bool check_isolation = true;  // P-ISO (kv only)
  /// iSWA, P-SWA-1: for every token of an applied ubatch, the positions the
  /// SWA layers see equal those the base layers see filtered by the window
  /// (only for op sequences that continue a sequence only where
  /// policies::can_continue_at allows it, see gen_options::swa_engine).
  bool check_window = false;
};

/// Counters of what a run exercised (the property tests assert coverage).
struct run_stats {
  uint64_t ops = 0;
  uint64_t decodes = 0;
  uint64_t decode_ok = 0;
  uint64_t failed_prepare = 0;    // no room (not V5)
  uint64_t blocked_by_shift = 0;  // V5
  uint64_t invalid_batch = 0;
  uint64_t invalid_arg = 0;  // any op
  uint64_t unsupported = 0;  // any op
  uint64_t ubatches_applied = 0;
  uint64_t partial_applies = 0;  // decode with n_apply < #ubatches
  uint64_t multi_ubatch = 0;     // successful decodes with > 1 ubatch
  uint64_t shared_tokens = 0;    // tokens with several sequences placed
  uint64_t swa_evictions = 0;    // occupied cells reused
  uint64_t ring_wraps = 0;       // placements that wrapped around the end
  uint64_t head_restarts = 0;    // placements starting before the head
  uint64_t cache_full = 0;       // failed_prepare with every cell used
  uint64_t updates_applied = 0;
  uint64_t seq_ops_ok = 0;
  uint64_t stream_copies = 0;      // successful seq_cp across streams
  uint64_t data_checks = 0;        // full data comparisons
  uint64_t isolation_checks = 0;   // P-ISO comparisons with at least one other sequence
  uint64_t state_saves = 0;        // successful save_state (state_rt, checkpoint)
  uint64_t state_loads = 0;        // successful load_state
  uint64_t state_load_errors = 0;  // refused load_state (mismatch, no_slot, corrupt, bad id)
  // iSWA (M8)
  uint64_t child_only_errors = 0;  // seq ops refused by exactly one child (P-ATOM)
  uint64_t stale_refused = 0;      // stale contexts whose apply() was refused (L1 / L2)
  uint64_t attempt1_decodes = 0;   // unified batches placed only by split attempt 1
  uint64_t partial_reads = 0;      // state_partial_only reads (checkpoint restores)
  uint64_t base_truncations = 0;  // partial reads that truncated the base (hybrid: attention) child
  uint64_t swa_scattered = 0;     // ubatches placed in non-contiguous SWA cells
  uint64_t window_checks = 0;     // tokens compared for P-SWA-1
  // recurrent (M9)
  uint64_t rec_zeroed = 0;      // new states (zeroed in apply)
  uint64_t rec_copies = 0;      // copy-on-write of a shared state
  uint64_t rec_moved = 0;       // states moved by the reorder into a block
  uint64_t rec_rm_refused = 0;  // seq_rm refused (suffix cut, bad id, partial seq < 0)
  uint64_t rec_rm_dropped = 0;  // seq_rm calls that dropped at least one state
  // hybrid (M10)
  uint64_t hyb_rm_cut_refused = 0;  // seq_rm(s >= 0) refused: a suffix cut through the state
  uint64_t hyb_rm_attn_only = 0;    // accepted seq_rm that changed the attention child only
  uint64_t hyb_rm_neg = 0;          // seq_rm with a negative id (accepted or refused, D3)
  uint64_t hyb_h1_refused = 0;      // seq ops that both children accept and H1 refuses
  uint64_t hyb_keep_streams = 0;    // seq_keep that removed other streams' attention cells
  uint64_t h1_checks = 0;           // H1 comparisons of the children (after ops and ubatches)

  void add(const run_stats& o);
  [[nodiscard]] std::string describe() const;
};

struct run_result {
  bool ok = true;
  size_t op_index = 0;  // index of the failing op
  std::string check;    // check id (see above)
  std::string message;  // details incl. state dumps
  run_stats stats;
};

/// Runs the ops against a fresh kv_cache built from cfg (a kv_cache_iswa
/// with cfg.iswa, see run_iswa_case). Exceptions of the cache that the model
/// does not predict are reported as failures.
[[nodiscard]] run_result run_kv_case(const kv_case_config& cfg, std::span<const op> ops,
                                     const run_options& opt = {});

/// The same against a memory_recurrent and shadow_recurrent (cfg.recurrent;
/// run_kv_case dispatches to it): per sequence the state's presence,
/// position and sharing, one cell per state, the cells of every applied
/// ubatch form one contiguous block in set order (the reorder of B4), the
/// rows a ubatch starts from (zeroed, copied on write, kept or moved, as
/// s_copy reports), the r / s data of every state, seq_rm == can_seq_rm
/// (V3) and the seq_rm matrix, refused or throwing operations and
/// failed_prepare leave state_digest and state_write unchanged (V1, V2,
/// P-ATOM), init_update is no_update, state I/O through the host envelope,
/// V4, and contexts refused after a change (L1) or a new
/// batch_allocr::init (L2).
[[nodiscard]] run_result run_recr_case(const kv_case_config& cfg, std::span<const op> ops,
                                       const run_options& opt = {});

/// The same against a kv_cache_iswa and shadow_iswa (cfg.iswa): every child
/// is compared with its shadow child cell by cell (state, data, masks of a
/// base and a SWA layer through the composite context), the composite's
/// positions, breakdown, digests (V1, V2, P-ATOM for every sequence
/// operation, also those that only one child refuses), V3, V4, V5, the
/// split attempt, state I/O (S-55), the K-shift callbacks per child, and
/// that a context is refused once any child changed (L1) or the allocator
/// was re-initialised (L2). P-ISO is not checked for composites.
[[nodiscard]] run_result run_iswa_case(const kv_case_config& cfg, std::span<const op> ops,
                                       const run_options& opt = {});

/// The same against a memory_hybrid and shadow_hybrid (cfg.hybrid; run_kv_case
/// dispatches to it): the attention child cell by cell (state, data, the
/// mask of layer 0 through the composite context) and the recurrent child
/// state by state (presence, position, sharing, data, the block and s_copy
/// of every ubatch), the composite positions, H1 after every operation and
/// every applied ubatch (also after a partial restore), seq_rm in C3's order
/// with V2 (byte-identical refusals) and V3, the hybrid rules of seq_cp /
/// seq_keep / seq_add / seq_div (P-ATOM: refusals of one child or of H1
/// change no child), V1, V5, the K-shift callbacks, state I/O (sections,
/// the atomic checkpoint restore that truncates the attention child), and
/// L1 / L2 with kept contexts.
[[nodiscard]] run_result run_hybr_case(const kv_case_config& cfg, std::span<const op> ops,
                                       const run_options& opt = {});

}  // namespace babe::kv::testkit
