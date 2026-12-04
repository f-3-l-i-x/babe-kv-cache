# Policies and engine helpers

This document describes layer 2: the `memory_params` set by the operator and
the helpers of the `babe_kv_policies` library. It is based on `plan.md`,
section 10.

## `memory_params`

`include/babe_kv/params.hpp` (plan 10.1). The defaults match `llama_context`
(`kv_unified = false`); note that llama-server defaults to 4 slots with a
unified cache when `-np` is not given (llama-verification.md part 1, 3.8), so
server-like setups should use `unified = true, n_seq_max = 4`.

`n_stream()` is `unified ? 1 : n_seq_max`; `rs_cells()` is `rs_size`, or
`max(1, n_seq_max)` if `rs_size == 0`.

`validate(spec)` throws `error(invalid_arg)` unless stated otherwise:

| Rule | Error |
|---|---|
| `1 <= n_seq_max <= max_seq (256)`, `kv_size >= 1`, `n_ubatch >= 1`, `n_kv_pad >= 1` | `invalid_arg` |
| `rs_size == 0 \|\| rs_size >= n_seq_max` | `invalid_arg` |
| `type_k`, `type_v` are f32, f16 or q8_0 | `invalid_arg` |
| quantized `type_v` together with `v_trans` (llama.cpp: quantized V needs flash attention) | `invalid_arg` |
| q8_0 K: `head_dim_k % 32 == 0`; q8_0 V: `head_dim_v % 32 == 0`, per attention layer (S-14) | `invalid_arg` |
| `n_pos_per_token == 1` (0 is `invalid_arg`, > 1 is M-RoPE) | `unsupported` |
| `kv_reuse_from == -1` for every layer (layer sharing is reserved) | `unsupported` |
| the spec has at least one layer; every layer kind is known or a vendor kind | `invalid_arg` |
| attention layers: `n_head_kv`, `head_dim_k`, `head_dim_v >= 1`, `n_embd_{k,v}_gqa` fits `uint32_t` | `invalid_arg` |
| `swa` is a valid `swa_type`; `attn_swa` layers need `swa != none` and `n_swa >= 1` | `invalid_arg` |
| with `rope`: `n_rot` positive, even and `<= head_dim_k` of every attention layer; `freq_base`, `freq_scale` finite and `> 0` | `invalid_arg` |
| with `rope`: `mode` is NORM (0) or NEOX (2) | `unsupported` |
| every option key has the form `<prefix>.<name>` (unprefixed keys are reserved) | `invalid_arg` |

Implementations call `check_known_options(options, "<prefix>", {known names})`
to reject unknown keys with their own prefix (typos). `validate` does not look
at `impl` (the registry does, M6) and does not check memory-kind specific
combinations (e.g. hybrid with mixed full/SWA attention is rejected by the
registry).

`model_memory_spec::estimate_bytes(params)` calls `validate` and sums, without
allocating:

- attention layers: `row_bytes(type_k, n_embd_k_gqa) + row_bytes(type_v, n_embd_v_gqa)`
  per cell, `cells × n_stream()`; `cells = kv_size`, except for the SWA layers of an
  `attention_swa` model: `swa_full ? kv_size : min(kv_size, round_up(n_swa·(unified ? n_seq_max : 1) + n_ubatch, n_kv_pad))`;
- recurrent layers: `(n_embd_r + n_embd_s) · 4 B · rs_cells()` (f32);
- `custom`: `error(unsupported)` (the plugin defines its size).

## Converting `n_ctx` → `kv_size`

`policies::kv_size_from_n_ctx(n_ctx, n_seq_max, unified, pad = 256)` in
`babe_kv_policies` (`babe_kv/policies/sizing.hpp`) computes the cells per
stream like llama.cpp's `n_ctx_seq` (S-17):

```
n_ctx'  = round_up(n_ctx, pad)
kv_size = unified ? n_ctx' : round_up(n_ctx' / n_seq_max, pad)
```

The default `pad = 256` (`policies::llama_n_ctx_pad`) is llama.cpp's; `pad = 1`
gives the plain `unified ? n_ctx : n_ctx / n_seq_max` of the plan. Board
numbers are the same for both: `(4096, 2, false) = 2048`, `(4096, 2, true) =
4096`, `(8192, 2, false) = 4096`. A result of 0, `pad == 0`, an invalid
`n_seq_max` or a `uint32_t` overflow throw `error(invalid_arg)`.

## Prompt cache reuse (`prompt_cache_reuse`)

`babe_kv/policies/prompt_cache.hpp`, modelled on llama-server
(llama-verification.md part 3, items 9-12; deviations `semantics.md` S-48).
Positions are token indices: the sequence holds prompt token `i` at
position `i`.

- `common_prefix(cached, prompt)`, `similarity(n_common, n_prompt)` (the
  slot similarity, 9 / 21 = 0.43 on the board).
- `can_continue_at(info, pos_min, pos_max, n_past)`: can a sequence holding
  `[pos_min, pos_max]` keep `[0, n_past)` and evaluate the next token at
  `n_past`?

  | Memory | Rule |
  |---|---|
  | attention without a window | `pos_min <= 0` and `pos_max >= n_past - 1` |
  | attention with a window | `pos_min <= first_visible(n_past)` and `pos_max >= n_past - 1`; `first_visible` is the first position the window does not mask (standard: `n_past - n_swa + 1`, at least 0) |
  | recurrent, hybrid | `pos_max + 1 == n_past` (a recurrent state cannot be rolled back) |

  `n_past <= 0` is always possible. `can_reuse_prefix(mem, seq, n_past)`
  applies the rule to the live state.
- `prompt_cache_reuse(mem, seq, cached, prompt, ckpt, opts) -> reuse_result`:
  1. `n_past = common_prefix(cached, prompt)`;
  2. optional chunk reuse (`opts.n_cache_reuse > 0`, with `opts.shift`, an
     attention memory that holds every cached position and
     `get_can_shift()`): after the prefix, every chunk of at least
     `n_cache_reuse` cached tokens that appears at the current prompt
     position is moved there (`seq_rm` of the gap, `seq_add`), like
     llama-server; the K-shift is applied before the function returns;
  3. a full hit (`n_past == prompt.size()`) keeps one token less, so that the
     engine evaluates at least one token (logits);
  4. if the live state can continue at `n_past` and `seq_rm(seq, n_past, -1)`
     succeeds, it is kept;
  5. otherwise `ckpt->restore_at_or_before(seq, n_past)` if a store is given
     (`from_checkpoint`);
  6. otherwise `seq_rm(seq, -1, -1)` and `n_past = 0` (`full_reprocess`
     if some prefix was shared: the server's "forcing full prompt
     re-processing").

  Checkpoints of `seq` that hold positions that are no longer shared are
  dropped. The engine then evaluates `prompt[n_past, ...)`. The plan's
  signature `prompt_cache_reuse(mem, seq, cached, prompt, ckpt = nullptr)`
  returns `n_past`.

## Context shift (`context_shift`)

`babe_kv/policies/context_shift.hpp`, llama-server's context shift
(llama-verification.md part 3, item 14):

```
n_left    = n_tokens - n_keep                       (n_tokens = seq_pos_max + 1)
n_discard = n_discard ? n_discard : n_left / 2, clamped to [0, max(0, n_left - 1)]
seq_rm (seq, n_keep, n_keep + n_discard)
seq_add(seq, n_keep + n_discard, n_tokens, -n_discard)
```

`context_shift_discard(n_tokens, n_keep, n_discard)` computes the effective
value, so the engine can drop the same tokens from its list. `n_keep` is the
value the engine adjusted (the server adds 1 for BOS and limits it to
`n_ctx - 4`). `context_shift(mem, seq, n_keep, n_discard, fn, ckpt)` then
applies the K-shift at once (`init_update(&fn).apply()`, the server leaves it
to the next decode) and drops the checkpoints of `seq` (the server clears
them with the prompt). It returns `false` with the memory unchanged if
`get_can_shift()` is false or the memory refuses the removal or the move
(shared cells, S-21); it is atomic without a dry run of the memory (S-48).
A missing or failing `fn` after the move is `error(internal)` with the shift
pending (V5).

## Checkpoints (`checkpoint_store`)

`babe_kv/policies/checkpoint_store.hpp`, llama-server's context checkpoints
(llama-verification.md part 3, item 9).

- `checkpoint_store(max_per_seq = 8, min_interval_tokens = 512)`; the server
  uses 32 and 8192. `max_per_seq == 0` disables the store.
- `maybe_checkpoint(mem, seq, pos_max)`: called before the engine decodes the
  next batch, with the last position the sequence holds. It stores
  `state_write(seq, state_partial_only)` (the window or recurrent part) with
  `pos_min` / `pos_max`; a memory without a partial state (plain `kv`) stores
  the whole sequence (`state_all`). A new checkpoint needs more than
  `min_interval_tokens` positions after the newest earlier one
  (`pos_max > p + min_interval_tokens`, the server's
  `n_tokens_start > last.n_tokens + checkpoint_min_step`); with
  `min_interval_tokens == 0` every call stores, and one of the same length is
  replaced; the oldest is evicted when the sequence has `max_per_seq`.
- `restore_at_or_before(mem, seq, target)`: the newest checkpoint with
  `pos_max <= target` that can continue at
  `n = min(target, max(pos_min + 1, pos_max))` (a window checkpoint
  evaluates its last token again, a recurrent one continues after it) is
  read with `state_read` (atomic; a checkpoint that does not load is
  skipped), then `seq_rm(seq, n, -1)`. Returns `n` or `nullopt`.
- `invalidate_after(seq, pos)` drops checkpoints holding a position `>= pos`;
  `clear(seq)`, `checkpoints(seq)`, `size()`, `bytes()`.

## Rollback after a compute error (`rollback_batch`)

`babe_kv/policies/rollback.hpp`. `llama_context::decode` applies ubatch after
ubatch; when one fails, it removes, per sequence of that ubatch, the
positions from the smallest one in the ubatch on (llama-verification.md part
3, item 8).

- `rollback_ubatch(mem, ub)`: this rule for the failed ubatch, with every
  sequence id of a token (llama.cpp only uses the first, S-48).
- `rollback_batch(mem, balloc)` (plan 5): `seq_rm(s, balloc.seq_pos_min(s),
  -1)` for every sequence of the whole batch, also the ubatches computed
  before the failure.

Both return the sequences whose `seq_rm` was refused: recurrent and hybrid
memories cannot remove a partial range, and their state was already written
in place; the engine must call `seq_rm(s, -1, -1)` or restore a checkpoint
for them.

## Windowed composites (`kv_iswa`)

The helpers take any `memory_i`; for `kv_iswa` (S-59):

- the composite reports the SWA child's positions and the spec's window in
  `memory_info`, so `can_reuse_prefix` / `can_continue_at` tell whether the
  SWA child still holds the window of `n_past` (G-16: 60 tokens in a 12-cell
  SWA child leave 48..59, so a prefix of 9 cannot be kept; with `swa_full`
  it can). An identical prompt is always kept (the window of the last
  position is never evicted), unless the slot generated beyond it (G-17);
- `checkpoint_store` stores `state_partial_only`, i.e. the SWA section of the
  sequence (its window), and `restore_at_or_before` reads it atomically; the
  read truncates the base child behind the restored position;
- `context_shift` needs `get_can_shift()`, i.e. children of equal size
  (`swa_full`, or a window that needs every cell); otherwise it returns
  `false` and changes nothing;
- `rollback_ubatch` / `rollback_batch` remove the batch from both children,
  but cannot bring back what its placement evicted from the SWA child: call
  `can_reuse_prefix` before continuing;
- a sequence whose window is gone must be removed (`seq_rm(seq, -1, -1)`)
  before it starts over: a batch that does not continue behind the base
  child's positions is `invalid_batch` (S-58). `prompt_cache_reuse` does
  this when it re-processes.

## Recurrent memories (`recurrent`)

The helpers take a `memory_recurrent` unchanged (S-70). A recurrent state
holds one position, the last token folded into it (`seq_pos_min ==
seq_pos_max`), and cannot be cut back:

- `can_reuse_prefix(seq, n_past)` / `can_continue_at` are true only for
  `n_past == seq_pos_max + 1` (or `n_past <= 0`): a prompt that continues the
  state keeps it; a prompt that shares less, or the identical prompt (whose
  last token must be evaluated again for the logits), cannot;
- `prompt_cache_reuse` therefore restores a checkpoint or re-processes the
  prompt (`seq_rm(seq, -1, -1)`, `full_reprocess`), G-17;
- `checkpoint_store` stores `state_partial_only`, which for a recurrent
  memory is the full state; `restore_at_or_before(seq, target)` restores the
  newest checkpoint at `c <= target - 1` and returns `n_past = c + 1` (one at
  `target` itself is skipped: no token would be left to evaluate);
- `context_shift` succeeds (`get_can_shift()` is true, as in llama.cpp): the
  removal `seq_rm(n_keep, n_keep + n_discard)` changes nothing (the range lies
  before the state's position) and the move lowers the state's position by
  `n_discard`; the state keeps every token it has seen, so the next token
  continues the full history. The K-shift has nothing to rotate
  (`init_update` is `no_update`); the sequence's checkpoints are dropped.
  An engine that needs the discarded tokens out of the state must re-process
  the kept ones;
- `rollback_ubatch` / `rollback_batch` cannot remove what a batch added to a
  sequence it continued (a suffix cut through the state): such sequences are
  returned in `failed`, their state already holds the batch; sequences the
  batch started are removed. The engine calls `seq_rm(s, -1, -1)` or restores
  a checkpoint (`engine_sim::last_rollback_refused`).

## Hybrid memories (`hybrid`)

The helpers take a `memory_hybrid` unchanged (S-83). The memory reports the
composite positions of C4: `seq_pos_max` is the last position of both parts
(H1), `seq_pos_min` the state's position (the attention part holds more):

- `can_reuse_prefix` / `can_continue_at` treat it like a recurrent memory
  (memory kind `hybrid`): only `n_past == seq_pos_max + 1` keeps the live
  state. `seq_rm(seq, n_past, -1)` with a smaller `n_past` is refused by the
  recurrent part (the plan's `seq_rm(0, 9, -1)` after 60 tokens, G-15) and
  changes neither part;
- `prompt_cache_reuse` therefore restores a checkpoint or re-processes the
  prompt, as for `recurrent` (G-17);
- `checkpoint_store` stores `state_partial_only`: the recurrent section, plus
  the window of a pure-SWA attention part. `restore_at_or_before` reads it
  and the same read truncates the attention part behind the restored
  position, so both parts end at `c` and the engine continues at `c + 1`
  (G-15: a checkpoint at 8 restores 9). Without a window the attention part
  must still hold the sequence up to `c`, otherwise the read is refused
  (`state_mismatch`) and the next older checkpoint is tried; with a window the
  checkpoint brings its own attention part back;
- `context_shift` follows `get_can_shift()`, which is the attention part's
  (true for every v0.1 spec): `seq_rm(n_keep, n_keep + n_discard)` removes
  the range from the attention part only (it lies before the state), the
  moves shift the attention part (the K-shift rotates its keys through the
  `shift_fn`) and the state's position; the state keeps every token it has
  seen (llama.cpp), so the next token sees the kept attention cells and the
  full recurrent history (`toy_hybrid::forward_shifted` is the reference);
- `rollback_ubatch` / `rollback_batch` report the sequences a batch
  continued (the recurrent part refuses the cut, so the attention part keeps
  the batch too, H1) and remove the sequences it started from both parts;
  the engine then calls `seq_rm(s, -1, -1)` or restores a checkpoint;
- `engine_sim` runs unchanged with a `shift_fn` (the attention layers have
  RoPE).

## Chunking (`chunk_sizes`)

`chunk_sizes(n, chunk)` (core, `batch_allocr.hpp`) splits a prompt of `n`
tokens into `n_batch` rounds: `chunk_sizes(5000, 2048) == {2048, 2048, 904}`
(G-03). `n == 0` gives no chunk, `chunk == 0` throws `error(invalid_arg)`.

## Batch validation (`batch_allocr::init`)

The engine passes a `batch_view`; `nullptr` arrays mean: positions continue at
`mem.seq_pos_max(seq) + 1` per first sequence id, one sequence per token,
sequence 0, and only the last token is an output (all with `output_all`).
`init` throws `error(invalid_batch)` for (llama.cpp's order):

1. an empty batch, `n_seq_id[i] < 1`, a missing `seq_id` row;
2. a seq id outside `[0, n_seq_max)` (`n_seq_max` itself must be in
   `[1, max_seq]`, otherwise `invalid_arg`);
3. a token with several sequences if the memory has one stream per sequence
   (`info().n_stream > 1`);
4. a negative position or one above `max_pos = INT32_MAX - 1` (explicit or
   automatic, S-28);
5. `Y != X + 1`, where `X = mem.seq_pos_max(s)` if the memory holds `s` (an
   empty sequence may start at any position);
6. gaps in the positions of a sequence;
7. coupled sequences (sharing a token) whose position ranges in the memory differ;
8. decreasing or repeated positions of a sequence in batch order.

Deviations from llama.cpp: S-09, S-10, S-16, S-28 in `semantics.md`. The
memory checks the positions of the ubatches against its own state again
(S-29), so a batch initialised with `mem == nullptr` cannot corrupt it.

## Splits

| Split | Used by (llama.cpp) | Shape |
|---|---|---|
| `split_simple(n_ubatch)` | one KV stream; iSWA attempt 1 if unified | input order, `equal_seqs = false`, `n_seq_tokens = 1`, `n_seqs = n_tokens` |
| `split_equal(n_ubatch, sequential, n_keep_tail = 0)` | several streams (`sequential = true`); iSWA attempt 2 and hybrid (`sequential = !unified`); recurrent (`true`) | up to `n_ubatch` disjoint sequence sets with `n_seq_tokens` tokens each, set-major, `equal_seqs = true`; `sequential` refuses tokens with several sequences (empty ubatch) |
| `split_seq(n_ubatch)` | `embd_all` | one sequence set (plus subsets), `n_seqs = 1`, `equal_seqs = true` |
| `ubatch_reserve(n_seq_tokens, n_seqs)` | worst-case reservation | rectangular, sequences `0..n_seqs-1`, clears the allocator |

All ubatches live in the allocator's arena until the next `init` /
`ubatch_reserve` (S-11, S-12, S-15 for the deviations).
