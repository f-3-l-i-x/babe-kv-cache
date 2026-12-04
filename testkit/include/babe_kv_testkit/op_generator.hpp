// op_generator: seeded random op sequences for the property tests
// (docs/plan.md 13.1 "op_generator", 13.4).
//
// The generator keeps its own shadow_kv while it generates, so batches
// continue the sequences at the right positions, coupled (shared) tokens are
// only generated for sequences that are in sync, and ranges of seq_* ops lie
// around the stored positions. A small share of ops is deliberately invalid
// (wrong positions, bad ids, cross-stream partial copies, seq_add on shared
// cells, n_ubatch too large) to exercise the error paths (V2, P-ATOM).
// Configurations cover unified and multi-stream caches, with and without SWA
// (standard / chunked / symmetric), with and without require_contiguous,
// and small kv_size so that caches fill up and the ring wraps.
#pragma once

#include <babe_kv_testkit/op.hpp>
#include <babe_kv_testkit/rng.hpp>
#include <babe_kv_testkit/shadow_model.hpp>

#include <cstdint>
#include <vector>

namespace babe::kv::testkit {

/// Ranges from which random_config draws a configuration.
struct config_space {
  uint32_t kv_min = 4;
  uint32_t kv_max = 40;
  uint32_t seq_max = 4;      // n_seq_max in [1, seq_max]
  uint32_t ubatch_max = 12;  // params.n_ubatch in [1, ubatch_max]
  uint32_t pct_unified = 50;
  uint32_t pct_swa = 35;         // standard / chunked / symmetric
  uint32_t swa_max = 6;          // n_swa in [1, swa_max]
  uint32_t pct_contiguous = 15;  // require_contiguous
  uint32_t pct_rope = 70;
  uint32_t pct_pad = 20;  // n_kv_pad in {4, 256} instead of 1
  // data layout (M5); 0 keeps the f32 default without consuming randomness,
  // so the configurations of the metadata properties stay as in M4
  uint32_t pct_types = 0;    // f16 / q8_0 K and V (q8_0 with head_dim 32)
  uint32_t pct_v_trans = 0;  // transposed V (only with a float type_v)
  // iSWA (M8); 0 keeps the configurations above unchanged
  uint32_t pct_iswa = 0;      // kv_cache_iswa (2 or 3 layers, always a window)
  uint32_t pct_swa_full = 0;  // of those: swa_full (the children can shift)
  // recurrent (M9); 0 keeps the configurations above unchanged
  uint32_t pct_recurrent = 0;  // memory_recurrent (1 or 2 layers, rs_size 0 or larger)
  // hybrid (M10); 0 keeps the configurations above unchanged
  uint32_t pct_hybrid = 0;  // memory_hybrid (2 or 3 layers, the attention knobs drawn above)
};

/// Mix of the generated ops.
struct gen_options {
  uint32_t n_ops = 80;
  // weights, in op::kind order
  uint32_t w_decode = 40;
  uint32_t w_rm = 16;
  uint32_t w_cp = 8;
  uint32_t w_keep = 3;
  uint32_t w_add = 8;
  uint32_t w_div = 4;
  uint32_t w_update = 9;
  uint32_t w_clear = 1;
  // state I/O (M7); 0 by default, so that the op sequences of the metadata
  // and data properties stay as before (P-STATE and the loopback test set them)
  uint32_t w_state = 0;      // state_rt
  uint32_t w_ckpt = 0;       // checkpoint save / load
  uint32_t pct_invalid = 4;  // share of deliberately invalid ops
  uint32_t pct_shared = 30;  // unified: share of decodes with shared tokens
  /// P-RING: short decodes, periodic removal of the oldest positions and
  /// context shifts, long runs.
  bool ring = false;
  /// P-SWA-1: an engine's use of a windowed memory. Before a sequence is
  /// continued, it is removed entirely if policies::can_continue_at says
  /// the window lost what the next token needs; seq_rm removes tails (or
  /// whole sequences) and seq_cp copies whole sequences only. Set w_add,
  /// w_div, w_state and w_ckpt to 0 (they move or restore positions).
  bool swa_engine = false;
};

[[nodiscard]] kv_case_config random_config(rng& r, const config_space& space);

/// Deterministic for (cfg, seed, opt). With cfg.iswa the generator keeps a
/// shadow_iswa (positions of the composite) instead of a shadow_kv, with
/// cfg.recurrent a shadow_recurrent: shared tokens for sequences in sync
/// (mostly with embd_all, which they need), seq_rm ranges around the state
/// position (the matrix of S-66), and context shifts that keep a prefix;
/// with cfg.hybrid a shadow_hybrid: ranges around the attention child's
/// positions (suffix cuts that the recurrent child refuses, prefix and
/// middle ranges that only the attention child loses), whole and partial
/// seq_cp, and mostly partial checkpoints.
[[nodiscard]] std::vector<op> generate_ops(const kv_case_config& cfg, uint64_t seed,
                                           const gen_options& opt);

/// policies::can_continue_at for a sequence with stored positions
/// [pos_min, pos_max] of a cache with the window of cfg (attention only):
/// the next token at pos_max + 1 sees nothing the cache has lost.
[[nodiscard]] bool window_continuable(const kv_case_config& cfg, pos_t pos_min, pos_t pos_max);

/// Applies an op to the model as the runner would (predicted outcome; the
/// model only changes where the op succeeds).
void apply_to_model(shadow_kv& m, const op& o);

}  // namespace babe::kv::testkit
