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

## Context shift (`context_shift`)

## Checkpoints (`checkpoint_store`)

## Rollback after a compute error (`rollback_batch`)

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
