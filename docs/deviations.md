# Deviation audit: llama.cpp 32da68d against babe_kv (M11)

This document closes the verification of plan.md against llama.cpp
(milestone M11, "deviations documented in `semantics.md` or fixed"). It maps

- every item of [`llama-verification.md`](llama-verification.md) whose
  verdict is DEVIATES or NOT FOUND, and every CONFIRMED item on which babe
  deliberately differs (table 1), and
- every **(tbv)** marker of [`plan.md`](plan.md) (table 2)

to the behaviour of babe_kv, the entry in [`semantics.md`](semantics.md) and
the tests that guard it. "As llama.cpp" means that babe implements the
verified llama.cpp behaviour (the plan's assumption was corrected, D4); the
S-entry then records the correction. Every deliberate difference has an
S-entry with its rationale; evident llama.cpp bugs are fixed (D5).

Result of the audit: every item is either implemented as llama.cpp does or
named by an S-entry. The audit added S-91 (library defaults and v0.1 scope
items that had no entry: server defaults, mask modes, models without V, the
`n_ubatch` bound, recurrent rollback snapshots, architecture switches) with
the tests `G14ServerDefaults.FourSlotsShareOneUnifiedStream`,
`CheckpointStore.DefaultsAreThePlansNotTheServers` and
`KvCacheMask.NonCausalMaskKeepsTheWindow`, and S-92 (the crosscheck items of
plan 13.8: `ggml_quantize_chunk` is the reference path, not the SIMD path).
M11 part B added S-93: the results of crosscheck item 1 (the tests
`crosscheck.*`, label `crosscheck`, run locally only; the plan's "1 LSB
against the SIMD path" holds for blocks with a non-zero fp16 scale).
No undocumented and unintended deviation of the code was found, so no code
change was needed. All test names below exist (checked against `ctest -N`
and `tests/python`).

## 1. Items of llama-verification.md

Part 1: memory interface, `kv_cells`, `kv_cache`.

| Item | llama.cpp (32da68d) | babe_kv | S-ID | Tests |
|---|---|---|---|---|
| 1.2 context methods | `apply()` returns `bool`, not `noexcept` | `noexcept`, `[[nodiscard]]`; plus `attn()` / `recr()` (additions, plan 5) | — | `KvCacheContext.*` |
| 1.3 seq ids | only `seq_rm` takes a negative id (`-1`); the other operations assert `seq >= 0`; upper bound `LLAMA_MAX_SEQ` for a unified cache | same lower bounds, `error(invalid_arg)` instead of an abort; upper bound `n_seq_max` in both modes | S-22 | `KvCacheSeqRm.InvalidSequenceIds`, `KvCacheSeqRm.AllSequencesWithMinusOne` |
| 1.3 `init_update` | pending stream copies are taken when the update context is created | no pending copies: cross-stream `seq_cp` copies at once | S-20 | `KvCacheStreams.CrossStreamCopyIsImmediateAndWhole` |
| 1.5 pending shift | `decode` applies a pending K-shift before `init_batch` | V5: `init_batch` is `failed_prepare`, `state_write` `pending_update` until `init_update(fn).apply()` | S-23 | `KvCacheShift.PendingShiftBlocksInitBatchUntilUpdate` |
| 2.1 `seq_pos` | `set<pair<pos, cell>>`, a position may repeat in different cells | the same index; I6 with a merged-position mark for `seq_add` / `seq_div` | S-24 | `KvCells.MergedPositionsAreExemptFromI6`, `KvCellsInvariants.I6DuplicatePosition` |
| 2.1 `cell_ext` | `x, y, tok` (12 bytes) | reserved `cell_ext {x, y, tok}`, unused in v0.1 | S-27 (5) | (no behaviour in v0.1) |
| 2.4 shared cells | `seq_add` shifts (or clears) a cell for all owners | `error(unsupported)` before any change | S-21 | `KvCacheUnified.SeqAddOnSharedCellIsUnsupported` |
| 2.5 `pos_div` | accumulates `old - new` (sign bug since #13706); `d == 0` divides by zero | `new - old`; `d <= 0` is `error(invalid_arg)` (D5) | S-08 | `KvCells.PosDivShiftIsNewMinusOld`, `KvCacheSeqDiv.ShiftSignAndHeadUntouched` |
| 3.2 SWA reuse | a shared cell is reused when masked for every owner | as llama.cpp | S-27 (1) | `KvCacheUnified.SwaReusesSharedCellsMaskedForEveryOwner`, `KvCacheUnified.SwaSharedCellNotMaskedForOneOwnerIsKept` |
| 3.4 `prepare()` | restores only the slot cells (the SWA purge leaks); heads restored with the group index | restores everything exactly (V1, D5) | S-18 | `KvCachePrepare.SwaReuseIsRestoredExactly`, `KvCachePrepare.SuccessfulInitBatchChangesNothing` |
| 3.5 split | `n_stream > 1` with `embd_all` uses `split_seq` | as llama.cpp; in addition `n_ubatch` above `params.n_ubatch` is `invalid_arg` | S-27 (4), S-91 (4) | `KvCacheStreams.EmbdAllUsesSplitSeq`, `KvCachePrepare.InitBatchArguments` |
| 3.7 quantized K/V | FA with quantized K needs `head_dim % blck` per layer | `head_dim_k % 32` / `head_dim_v % 32` for q8_0; q8_0 V forbids `v_trans` | S-14, S-33 | `ParamsValidate.Q8_0NeedsHeadDimMultipleOf32`, `ParamsValidate.QuantizedVForbidsVTrans` |
| 3.7 V layout | transposed V has `n_embd_v_gqa_max` rows for every layer | as llama.cpp | S-35 | `KvData.TransposedVOfHeterogeneousLayersUsesTheWidestLayerLikeLlama` |
| 3.8 `n_ctx_seq` | `n_ctx` and `n_ctx_seq` padded to 256 | `kv_size_from_n_ctx(..., pad = 256)` | S-17 | `KvSizeFromNCtx.*` |
| 3.8 server default | llama-server: 4 slots on one unified stream | library default `unified = false` (`llama_context`); server-like tests set it | S-91 (1) | `G14ServerDefaults.FourSlotsShareOneUnifiedStream`, `CheckpointStore.DefaultsAreThePlansNotTheServers` |
| 3.10 `seq_cp`, one stream | no implicit `seq_rm(dst)`; `dst` may hold a position twice | removes the range from `dst` first (I6) | S-19 | `KvCacheUnified.SeqCpIntoNonEmptyDestinationReplacesTheRange` |
| 3.10 `seq_cp`, streams | cell-count based "full" rule, abort, data copied at the next `update()` | whole sequences, `error(unsupported)` otherwise, data copied at once, shift kept | S-20 | `KvCacheStreams.CrossStreamCopyIsImmediateAndWhole`, `KvCacheStreams.CrossStreamCopyKeepsPendingShift` |
| 3.12 head | `seq_add` resets the head, `seq_div` does not | as llama.cpp | S-27 (2) | `KvCacheSeqAdd.ShiftAndHeadReset`, `KvCacheSeqDiv.ShiftSignAndHeadUntouched` |
| 3.13 `get_can_shift` | true without RoPE (false only for M-RoPE / STEP35) | as llama.cpp: `n_pos_per_token == 1`; without RoPE the shift only moves positions | S-27 (3), S-91 (6) | `KvCacheShift.WithoutRopeTheShiftIsMetadataOnly` |
| 3.13 NoPE layers | the shift graph skips layers without RoPE | one global `rope_spec`; engines with NoPE layers pass their own `shift_fn` | S-50 (1), S-04 | `AllTypes/RopeShiftTest.*` |
| 3.13 Hadamard | quantized K/V are rotated before they are stored | never rotated | S-34 | `KvData.*`, `PropMB.DataAllTypesAndLayouts` |
| 3.14 `GGML_KQ_MASK_PAD` | NOT FOUND (removed upstream) | no row padding; `row_stride` from the caller | S-27 (6) | `KvCacheMask.RowStrideAndArguments` |
| 3.14 mask modes | non-causal `SWA_FULL` exception, `block_uniform`, 2D M-RoPE comparison | `causal` and `alibi` only; the window always applies | S-91 (2) | `KvCacheMask.NonCausalMaskKeepsTheWindow`, `KvCacheMask.CausalNonCausalAndAlibi` |
| 3.16 MLA | MLA models have no V tensor | every attention layer has K and V | S-91 (3) | `ParamsValidate.SpecShape` |
| 3.17 (1)-(3) state header | sequence states keep `n_seq_id` and the id; ext by cache property; `n_rot_k` / `n_rot_v` | the same layout; `has_ext` in the envelope (never set); `n_rot_*` written as 0 | S-45 (1) | `KvState.PayloadLayoutFollowsLlamaCpp` |
| 3.17 (4) `PARTIAL_ONLY` | a cache without SWA writes and reads nothing | as llama.cpp (empty payload) | S-45 (1) | `KvState.PartialOnlyWithoutSlidingWindowIsEmpty` |
| 3.17 (5) window | a sequence state skips SWA-masked cells | as llama.cpp | S-45 | `KvState.SlidingWindowSequenceStateKeepsTheWindow` |
| 3.17 read | applied while read; an empty sequence state leaves the target; errors clear the target | atomic (memory unchanged on error); the target is always cleared first | S-44 | `KvState.FailedReadsLeaveTheCacheUnchanged`, `KvState.EmptySequenceStateClearsTheTarget`, `KvState.CommitPointComesBeforeAnyChange` |
| 4 rollback | only the failed ubatch, only the first seq id of a token | `rollback_ubatch` (every seq id of a token, D5) and `rollback_batch` (whole batch, plan) | S-48 (5) | `Rollback.*` |
| 4 duplicates | batches may repeat a position of a sequence | rejected (`invalid_batch`) | S-09 | `BatchAllocrValidation.*` |

Part 2: iSWA, recurrent, hybrid, `batch_allocr`.

| Item | llama.cpp (32da68d) | babe_kv | S-ID | Tests |
|---|---|---|---|---|
| A1 SWA size | `GGML_PAD(min(kv_size, n_swa·k + n_ubatch), 256)` | `min(kv_size, round_up(n_swa·k + n_ubatch, n_kv_pad))` (plan formula) | S-30 | `ModelSpecEstimate.IswaUsesTheSwaCacheSize`, `ModelSpecEstimate.IswaSwaSizeMatchesLlamaWithPad256`, `KvIswa.SwaSizeFollowsThePlanFormula` |
| A2 split | attempt 2 uses `split_seq` with `embd_all` | as llama.cpp | S-56 | `KvIswa.SplitPolicyFollowsLlamaCpp` |
| A3 positions | the SWA child's | as llama.cpp | S-54 | `KvIswa.PositionsAreThoseOfTheSwaChild` |
| A4 `get_can_shift` | both children and equal sizes | as llama.cpp | S-54 | `KvIswa.CanShiftOnlyWithEqualSizes` |
| A6 partial read | no trim of the base, no cleanup across children | atomic read that trims the base (babe extension) | S-55 | `IswaState.PartialReadRestoresTheWindowAndTruncatesTheBase`, `IswaState.EveryFailedReadLeavesBothChildrenUnchanged` |
| A7 pure SWA | iSWA with an empty base child | one `kv_cache` with the window (plan 4.3) | S-13 | `ModelSpecClassify.PureSwaIsAttention`, `ModelSpecEstimate.PureSwaUsesKvSizeForEveryLayer` |
| B1 size | `max(1, n_seq_max)` | `rs_size` override `>= n_seq_max` (compatible extension) | S-69 (5) | `Recurrent.SizeTensorsAndInfo`, `ParamsValidate.RsSize` |
| B3 cell | rollback fields, `src0`, zero row `rs_z` | no rollback fields; `s_copy == -1` for a zeroed state | S-64, S-69 (4), S-91 (5) | `Recurrent.NewStateIsZeroedInApply` |
| B4 `find_slot` | reorder into a contiguous block, head heuristic, extra ids released | as llama.cpp; data moves in `apply()` | S-64 | `Recurrent.FindSlotReordersIntoAContiguousBlock`, `Recurrent.HeadHeuristicRestartsAtZero` |
| B5 `seq_rm` | new partial rule; every negative id returns false (regression) | the new rule; negative ids all-or-nothing (D3) | S-69 (1), S-07 | `RecurrentSeqRm.Matrix`, `RecurrentSeqRm.MinusOneDropsEveryStateAndTail` |
| B6 / B8 / B9 edge cases | ids out of range are silent no-ops; a shift may make a position negative; shared tails move for every sharer | `invalid_arg` for ids; shared tails `unsupported`; a negative position drops the state | S-66 | `RecurrentSeqOps.*` |
| B7 `seq_keep` | no range check on `seq_id` (an id outside the cells frees every other sequence's state) | `invalid_arg` for ids outside `[0, n_seq_max)` before any change; otherwise as llama.cpp | S-22, S-66 | `RecurrentSeqOps.SeqKeep`, `RecurrentSeqOps.SeqAddAndSeqDivMoveTheTailPosition` |
| B10 split | `split_equal(n_ubatch, sequential = true)` | as llama.cpp | S-69 (2) | `Recurrent.SequentialSplitTakesConsecutiveSequences` |
| C1 children | any window gives `hybrid_iswa`; layer filters may overlap | a pure-SWA attention part is one `kv_cache`; mixed windows and overlapping layers are v0.2 | S-75, S-81 (4) | `Hybrid.PureSwaAttentionGetsTheWindow`, `Hybrid.BuildsAnAttentionAndARecurrentChild` |
| C2 split | one attempt, `sequential = !unified`, recurrent child prepares first | as llama.cpp | S-81 (1), S-75 | `Hybrid.SplitFollowsLlamaCpp` |
| C5 partial read | no trim of the attention part | atomic read with trim (babe extension) | S-78 | `HybridState.EveryFailedReadLeavesBothChildrenUnchanged` |
| D `hybrid_iswa` | hybrid with a window and full attention | not in v0.1 (`unsupported`) | S-75 | `Hybrid.OnlyForHybridModels` |
| E1 validation | duplicates allowed, first position free for an empty sequence, coupled sequences, dead "incompatible sets" check | the llama.cpp rules plus stricter checks; dead check not ported | S-09, S-10, S-16 | `BatchAllocrValidation.*` |
| E3 `split_equal` | `n_ubatch + 1` sets possible (off by one); partially overlapping sets break the order | at most `n_ubatch` sets; per-sequence order kept (D5) | S-11, S-12 | `BatchAllocrSplit.EqualHasAtMostNUbatchSets`, `BatchAllocrSplit.EqualKeepsSequenceOrderWithPartiallyOverlappingSets` |
| E4 `ubatch_reserve` | `n_seq_id` / `seq_id` left unset | every field set | S-15 | `BatchAllocrReserve.Shape` |

Part 3: formats, numerics, RoPE / K-shift, decode rollback, server policies.

| Item | llama.cpp (32da68d) | babe_kv | S-ID | Tests |
|---|---|---|---|---|
| 3 q8_0 edge cases | undefined conversion for NaN / Inf / out-of-range quants | defined (gcc's scalar result) | S-01 | `Q8_0.NaNFollowsGgmlMaxSemantics`, `Q8_0Ref.RandomBitPatterns` |
| 3b SIMD path | cache writes use the SIMD quantizer (round half to even) | always the reference formula | S-02 | `Q8_0.HalfwayValuesRoundAwayFromZero`, `Q8_0.ExactFormulaIdFromUnroundedScale` |
| 5 fp16 NaN | software converter `sign \| 0x7E00`; F16C keeps the payload | the software converter | S-03 | `Fp16.ExhaustiveRoundTripHalfFloatHalf`, `Fp16.SelectedEdgeCases` |
| 6 RoPE | YaRN, `attn_factor`, `freq_factors`, a base per SWA layer | the reference without YaRN; engines pass their own `shift_fn` | S-04, S-50 | `RefRope.*`, `AllTypes/RopeShiftTest.*` |
| 6 / 7 rows with shift 0 | rotated (not a bitwise identity) | left unchanged | S-04 | `AllTypes/ShiftRowsTest.ShiftsOnlyRowsWithDelta` |
| 7 `get_can_shift` | true without RoPE | as llama.cpp | S-27 (3) | `KvCacheShift.WithoutRopeTheShiftIsMetadataOnly` |
| 7 pending shift | applied by `decode` | V5 | S-23 | `KvCacheShift.PendingShiftBlocksInitBatchUntilUpdate` |
| 8 rollback | failed ubatch, first seq id | see part 1, item 4 | S-48 (5) | `Rollback.*` |
| 8 ubatch storage | ubatches own their arrays (`shared_ptr`) | arena of the `batch_allocr` with an epoch check (L2) | S-29 | `BatchAllocrLifetime.EpochTokenExpiresWithTheUbatches`, `KvCacheContext.ContextRefusesWorkAfterTheAllocatorIsDestroyed` |
| 9 checkpoint defaults | 32 per slot, spacing 8192 | `checkpoint_store(8, 512)` (plan 10.2); server values passed explicitly | S-91 (1) | `CheckpointStore.DefaultsAreThePlansNotTheServers`, `G14Policies.BoardFlowWithServerCheckpoints` |
| 9 creation and restore | before `decode`, at chosen batch boundaries; restore continues at `min(pos_next, max(pos_min + 1, pos_max))`, trims later | the same continuation and trim; checkpoints before every `n_batch` round; a plain `kv` cache stores its full state | S-48 (2), (6) | `CheckpointStore.*`, `PromptCacheReuse.*` |
| 10 reuse rule | SWA: `pos_min < max(0, n_past - n_swa + 2)` (clamp quirk) | the same rule without the clamp quirk (D5); the plan's `n_past - n_swa` was off by one | S-48 (1) | `PoliciesPrefix.*`, `G16.*` |
| 14 context shift | `seq_rm` + `seq_add`, applied lazily | applied at once, atomic, drops the checkpoints | S-48 (4) | `ContextShift.*` |
| 15 `n_ctx_seq` | padded to 256 | `kv_size_from_n_ctx(..., pad)` | S-17 | `KvSizeFromNCtx.*` |
| 15 server `kv_unified` | 4 unified slots | see part 1, 3.8 | S-91 (1) | `G14ServerDefaults.FourSlotsShareOneUnifiedStream` |
| side finding 1 | bounded recurrent rollback with `n_rs_seq > 0` | not modelled (`n_rs_seq = 0`) | S-69 (4), S-91 (5) | `RecurrentSeqRm.Matrix` |

## 2. (tbv) markers of plan.md

Every (tbv) of the plan was checked (llama-verification.md); the
resolution of each is below. Plan line numbers refer to plan.md as of M11.

| Plan | (tbv) claim | Verification | Resolution | S-ID | Tests |
|---|---|---|---|---|---|
| 1, `kv_size` (l. 21) | `n_ctx / n_seq_max` per stream | p1 3.8, p3 15: DEVIATES (pad 256) | `kv_size_from_n_ctx` pads | S-17 | `KvSizeFromNCtx.*` |
| 1, `n_kv` padding (l. 22) | 256 as in llama.cpp | p1 3.6: CONFIRMED | configurable, default 1 | S-36 | `PEqLayout.P5_PaddingDoesNotChangeTheResult` |
| 1, `find_slot` (l. 24) | non-contiguous slots | p1 3.2: CONFIRMED | as llama.cpp | — | `KvCacheFindSlot.*` |
| 1, SWA old cells (l. 25) | lazy reuse, I7 purge | p1 3.2-3.3: CONFIRMED, shared cells too | as llama.cpp | S-27 (1) | `KvCacheUnified.SwaReusesSharedCellsMaskedForEveryOwner` |
| 1, `get_can_shift` (l. 28) | RoPE required; iSWA "only with `swa_full`" | p1 3.13, p2 A4: DEVIATES | as llama.cpp | S-27 (3), S-54 | `KvCacheShift.WithoutRopeTheShiftIsMetadataOnly`, `KvIswa.CanShiftOnlyWithEqualSizes` |
| 1, `seq_keep` (l. 33) | only the stream of `s` | p1 3.11: CONFIRMED | as llama.cpp | — | `KvCacheStreams.*` |
| 1, shared cells (l. 34) | llama.cpp shifts all owners | p1 2.4: CONFIRMED | babe rejects | S-21 | `KvCacheUnified.SeqAddOnSharedCellIsUnsupported` |
| 1, `max_seq` (l. 40); 4.1 (l. 181) | 256 | p1 3.16: CONFIRMED | as llama.cpp | — | `AbiLayout.CAndCppAgree` (`BABE_KV_MAX_SEQ == max_seq`) |
| 1, formats (l. 51); 4.1 (l. 187, 194, 196) | ggml type ids, `QK8_0`, `quantize_row_q8_0_ref` | p3 1-3: CONFIRMED | bit-identical with the reference | S-01, S-02 | `Q8_0Ref.*`, `python.test_q8_0` |
| 2, mapping table (l. 124-133) | interface, `slot_info`, batch types, `create_memory`, `set_rows`, K-shift graph, io, flags | p1 1.1-1.4, 3.1, p2 E2, p3 7 | as listed; `create_memory` is the registry | S-38 | `RegistrySelect.*` |
| 4.2 V layout (l. 238) | `[kv_size, n_embd_v_gqa, n_stream]` with `v_trans` | p1 3.7: CONFIRMED (widest layer) | as llama.cpp | S-35 | `KvData.TransposedVLayoutAndView` |
| 4.3 `swa_type` (l. 246, 259) | enum values; global window | p1 3.15: CONFIRMED | as llama.cpp; one window per cache | S-26 | `KvCacheMask.IsMaskedSwaBoundaries`, `KvCache.SwaConfiguration` |
| 4.3 `rope_spec` (l. 248) | modes 0 NORM, 2 NEOX | p3 6: CONFIRMED, YaRN not expressible | without YaRN | S-04 | `RefRope.*` |
| 4.3 `kv_reuse_from` (l. 254) | Gemma3n reuse | p1 1.3: callbacks exist | reserved, `!= -1` is `unsupported` | — | `ParamsValidate.ReservedFeaturesAreUnsupported` |
| 4.3 rule 5 (l. 276) | pure SWA: one `kv_cache` | p2 A7: DEVIATES | plan decision kept | S-13 | `ModelSpecClassify.PureSwaIsAttention` |
| 4.4 `ubatch`, `batch_allocr` (l. 288, 298) | as llama.cpp | p2 E2-E5: CONFIRMED | as llama.cpp, stricter splits | S-11, S-12, S-15 | `BatchAllocrSplit.*` |
| 4.4 lifetime (l. 315) | `batch_allocr` outlives its contexts | p3 8: CONFIRMED (shared ubatch storage) | arena + epoch (L2) | S-29 | `BatchAllocrLifetime.EpochTokenExpiresWithTheUbatches` |
| 4.4 split shapes (l. 317) | table of shapes | p2 E3: CONFIRMED | as llama.cpp | S-11, S-12 | `BatchAllocrSplit.RandomBatchesAllSplits` |
| 4.4 validation (l. 326) | rules of `llama_batch_allocr::init` | p2 E1: partly DEVIATES | corrected rules, stricter checks | S-09, S-10, S-16 | `BatchAllocrValidation.*` |
| 5 state flags (l. 342) | `PARTIAL_ONLY = 1` | p1 1.4: CONFIRMED | as llama.cpp | — | `KvState.PartialOnlyWithoutSlidingWindowIsEmpty` |
| 5 `shift_fn` (l. 359) | dequantize, rotate, requantize | p1 3.13, p3 7: CONFIRMED | as llama.cpp, without Hadamard | S-04, S-34 | `AllTypes/RopeShiftTest.*` |
| 5 rollback (l. 460) | `seq_rm(s, balloc.seq_pos_min(s), -1)` like `decode` | p3 8: DEVIATES | `rollback_ubatch` and `rollback_batch` | S-48 (5) | `Rollback.*` |
| 6.1 `pos_add` (l. 476) | negative position clears the cell | p1 2.4: CONFIRMED | as llama.cpp | — | `KvCells.*` |
| 6.1 `cell_ext` (l. 490) | `{x, y}` | p1 2.1: DEVIATES (`tok`) | `{x, y, tok}` | S-27 (5) | — |
| 6.1 `seq_pos_` (l. 494) | `map<pos, count>` like llama.cpp | p1 2.1: DEVIATES | `set<pair<pos, cell>>` | S-24 | `KvCells.MergedPositionsAreExemptFromI6` |
| 6.1 gaps (l. 506) | explicit `seq_rm` may leave gaps | p1 4: CONFIRMED | as llama.cpp | — | `KvCacheSeqRm.*` |
| 6.2 `slot_info` (l. 513) | as llama.cpp | p1 3.1: CONFIRMED | as llama.cpp | — | `KvCacheStreams.*` |
| 6.2 `init_batch` (l. 548) | split per stream count | p1 3.5: DEVIATES (`embd_all`) | as llama.cpp | S-27 (4) | `KvCacheStreams.EmbdAllUsesSplitSeq` |
| 6.2 `prepare` (l. 549) | restores like llama.cpp | p1 3.4: DEVIATES | exact restore | S-18 | `KvCachePrepare.SwaReuseIsRestoredExactly` |
| 6.2 `find_slot`, `apply_ubatch` (l. 550-551) | head heuristic, purge | p1 3.2-3.3: CONFIRMED | as llama.cpp | S-27 (1) | `KvCacheFindSlot.*`, `GoldenKv.*` |
| 6.2 `get_k` / `n_kv` (l. 553) | `n_kv` formula | p1 3.6: CONFIRMED | as llama.cpp with `n_kv_pad` | S-36 | `KvCacheMask.PaddedNKvMasksExtraCells` |
| 6.2 mask (l. 554) | first seq id of a token | p1 3.14: CONFIRMED | as llama.cpp | S-91 (2) | `KvCacheMask.*` |
| 6.2 `seq_rm` head (l. 555) | head jumps back | p1 3.9: CONFIRMED | as llama.cpp | — | `KvCacheSeqRm.*` |
| 6.2 `seq_cp` (l. 556) | implicit `seq_rm(dst)` (deliberate) | p1 3.10 | deliberate deviation | S-19, S-20 | `KvCacheUnified.SeqCpIntoNonEmptyDestinationReplacesTheRange` |
| 6.2 `seq_keep` (l. 557) | stream of `s` | p1 3.11: CONFIRMED | as llama.cpp | — | `KvCacheStreams.*` |
| 6.2 `seq_add` / `seq_div` (l. 558) | both reset the head | p1 3.12: DEVIATES for `seq_div` | as llama.cpp | S-27 (2) | `KvCacheSeqDiv.ShiftSignAndHeadUntouched` |
| 6.2 state payload (l. 562) | modelled on llama.cpp | p1 3.17: DEVIATES in details | llama.cpp's layout, atomic read | S-44, S-45 | `KvState.PayloadLayoutFollowsLlamaCpp` |
| 7 size, split, window, aggregation (l. 594-606) | plan formulas | p2 A1-A4: DEVIATES in details | size: plan formula; split, positions, shift: as llama.cpp | S-30, S-54, S-56 | `KvIswa.*` |
| 7 atomic read (l. 612) | trim the base | p2 A6: babe extension | deliberate | S-55 | `IswaState.*` |
| 7 full re-processing (l. 616) | server message | p3 9: CONFIRMED | as the server | S-48 | `G16.*`, `G17Iswa.*` |
| 8 size (l. 633) | `rs_size` or `max(1, n_seq_max)` | p2 B1: DEVIATES (no override) | compatible extension | S-69 (5) | `Recurrent.SizeTensorsAndInfo` |
| 8 tail (l. 639) | one state per sequence | p2 B3, B9: CONFIRMED | as llama.cpp | — | `RecurrentSeqOps.*` |
| 8 `init_batch` (l. 640) | `split_equal(n_ubatch, false)` | p2 B10: DEVIATES (`true`) | as llama.cpp | S-69 (2) | `Recurrent.SequentialSplitTakesConsecutiveSequences` |
| 8 `rs_z` (l. 643) | `s_copy = -1` for zeroed | p2 B3: `rs_z` in llama.cpp | `-1` | S-64 | `Recurrent.NewStateIsZeroedInApply` |
| 8 `seq_rm` (l. 647) | the old rule | p2 B5: DEVIATES | the new rule, D3 | S-69 (1), S-07 | `RecurrentSeqRm.Matrix` |
| 8 `seq_add` / `seq_div` (l. 657) | only the tail position | p2 B8: CONFIRMED | as llama.cpp plus checks | S-66 | `RecurrentSeqOps.*` |
| 8 `get_can_shift`, dtype (l. 658, 661) | true; f32 | p2 B2, B9: CONFIRMED | as llama.cpp | — | `Recurrent.*` |
| 9 split (l. 678) | `split_equal(n_ubatch, false)` | p2 C2: DEVIATES | as llama.cpp | S-81 (1) | `Hybrid.SplitFollowsLlamaCpp` |
| 9 `seq_rm` order (l. 680) | recurrent first | p2 C3: CONFIRMED | as llama.cpp | S-76 | `HybridSeqRm.Matrix` |
| 9 positions and shift (l. 682) | max / min, attention's shift | p2 C4: CONFIRMED | as llama.cpp | S-75 | `Hybrid.PositionsAndShiftFollowC4` |
| 10.1 `unified` (l. 705) | check the server default | p1 3.8, p3 15: server unified, 4 slots | library default `false` | S-91 (1) | `G14ServerDefaults.FourSlotsShareOneUnifiedStream` |
| 10.1 `n_kv_pad` (l. 709) | 256 for fidelity | p1 3.6: CONFIRMED | as stated | S-36 | `BoardFlow.G07_Prefill` |
| 10.1 q8_0 V (l. 721) | forbids `v_trans` | p1 3.7: CONFIRMED | as llama.cpp | S-14, S-33 | `ParamsValidate.QuantizedVForbidsVTrans` |
| 10.2 `kv_size_from_n_ctx` (l. 742) | no padding | p3 15: DEVIATES | `pad` parameter | S-17 | `KvSizeFromNCtx.*` |
| 10.2 reuse rule (l. 746) | `seq_pos_min <= max(0, n_past - n_swa)` | p3 10: DEVIATES (off by one) | the server's rule without its clamp quirk | S-48 (1) | `PoliciesPrefix.*` |
| 10.2 `n_past--` (l. 750) | on a full hit | p3 11: CONFIRMED | as the server | S-48 | `PromptCacheReuse.*` |
| 10.2 context shift (l. 755) | `seq_rm` + `seq_add` | p3 14: CONFIRMED | applied at once, atomic | S-48 (4) | `ContextShift.*` |
| 10.2 checkpoints (l. 757) | `n_ctx_checkpoints` | p3 9: DEVIATES (defaults 32 / 8192) | plan defaults 8 / 512 | S-91 (1), S-48 (2) | `CheckpointStore.*` |
| 13.1 reference RoPE (l. 1132) | NORM, NEOX, dequantize-rotate-requantize | p3 6-7: CONFIRMED | as llama.cpp without YaRN | S-04 | `RefRope.*` |
| 13.1 `engine_sim` (l. 1141, 1143) | similarity 0.1, `n_batch` halving | p3 12-13: CONFIRMED with details | as the server | S-31 | `G14.*`, `G14Halving.*` |
| 13.3 G-16 (l. 1184) | the exact `seq_pos_min` of the SWA child after 60 tokens, to be fixed after cross-checking | p2 A1, A3 | pinned at 48 (window 48..59); `can_reuse_prefix(.., 9)` false, true with `swa_full` | S-60 | `G16.*` |
| 13.8 numpy port (l. 1260) | of `quantize_row_q8_0_ref` | p3 3: CONFIRMED | as stated | S-02 | `python.test_q8_0` |
| 13.8 exports (l. 1263) | `ggml_fp32_to_fp16_row`, `quantize_row_q8_0_ref`, `ggml_quantize_chunk` | M11: exported by `libggml-base.so` | confirmed; f16 bit-identical for all 2^32 inputs, q8_0 bit-identical with `_ref` | S-92, S-93 | `crosscheck.test_xcheck_fp16`, `crosscheck.test_xcheck_q8_0` (local) |
| 13.8 SIMD path (l. 1267) | `ggml_quantize_chunk` / `set_rows` | M11: `ggml_quantize_chunk` is the reference path; `set_rows` uses `quantize_row_q8_0` of `libggml-cpu.so` | compared with `quantize_row_q8_0`: 1-LSB deviations counted (about 2-3 * 10^-6 of the quants of natural data); zero-scale and undefined blocks counted separately | S-92, S-93 | `crosscheck.test_xcheck_q8_0` (local), `test_set_rows_uses_the_cpu_converters` |
| 13.8 log line (l. 1269) | KV size from the log | M11: `llama_kv_cache: size = %7.2f MiB (...)` | compare to 0.01 MiB | S-92 | (crosscheck item 2, v0.2) |
| 13.8 operations (l. 1270) | `llama_memory_*` or `llama_kv_self_*` | M11: `llama_memory_*` exported | `llama_memory_*` | S-92 | (crosscheck item 2, v0.2) |
| 13.8 state data (l. 1272) | format of `llama_state_seq_get_data` | p1 3.17 | the payload reader of `babe.kv.1` | S-45, S-92 | (crosscheck item 2, v0.2) |
| Appendix (l. 1364-1392) | the list of all (tbv) items | llama-verification.md parts 1-3 | this document | — | — |
