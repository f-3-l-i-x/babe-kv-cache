# Semantics and deviations from llama.cpp

This document records how `babe_kv` behaves, where that deviates from llama.cpp
(commit `32da68d`) and which test guards the deviation. Every deliberate
deviation ("deliberate deviation" in the plan) gets an entry here. So does
every plan expectation that turns out to be wrong during implementation,
with a justification.

## Entry format

| Field | Content |
|---|---|
| Topic | affected operation or property |
| llama.cpp | behaviour in `32da68d` with a source reference |
| babe_kv | behaviour in this library |
| Rationale | why we deviate |
| Test | name of the guarding test |

## Deliberate deviations

### S-01 q8_0: non-finite or out-of-range quants (M1)

| Field | Content |
|---|---|
| Topic | `quantize_row_q8_0` with NaN/Inf in the block, with a tiny subnormal `amax` (`1/d == inf`) and with elements before a NaN that ggml's `MAX` "forgets" |
| llama.cpp | `quantize_row_q8_0_ref` (`ggml/src/ggml-quants.c:273-296`) stores `roundf(x*id)` via the implicit conversion `float → int8_t`. For NaN, ±Inf and values outside `int8_t` this is undefined in C; the result depends on the compiler and code generation. Scalar x86-64 code from gcc (`-O0` to `-O3 -march=native`) and clang `-O0` uses `cvttss2si`: `INT32_MIN` or the truncated int32 value, and the lowest byte is stored. clang `-O3` (without `-march`), in contrast, vectorizes the loop with saturating packs and stores `-128`/`127`. |
| babe_kv | babe_kv **defines** this behaviour itself, modelled on gcc's scalar `cvttss2si` code: truncate to `int32` (NaN, Inf and out of range → `INT32_MIN`), then take the lowest byte. This is not a property of the reference: with other compilers or vectorized code, llama.cpp may write saturated values for these inputs. For every finite block without NaN (`\|x·id\| ≤ 127.5`, i.e. every defined input) the result is bit-identical to the reference, without any special case and independent of the compiler. `amax` follows ggml's `MAX` macro including the order dependence with NaN (llama-verification.md part 3, item 3). |
| Rationale | No undefined behaviour in the core (UBSan runs with `-fno-sanitize-recover`) and a platform-independent, fixed result. The chosen result is what a gcc build of llama.cpp writes on x86-64. A crosscheck with non-finite blocks is bit-identical only against such a build; otherwise these blocks are excluded. |
| Test | `Q8_0.NaNFollowsGgmlMaxSemantics`, `Q8_0.InfinityGivesInfScaleAndZeroQuants`, `Q8_0.TinySubnormalAmaxIsDefined`, `Q8_0Ref.RandomBitPatterns`, `Q8_0Ref.DegenerateBlocks` |

### S-02 q8_0 bit-identical with `_ref`, not with the SIMD path (M1)

| Field | Content |
|---|---|
| Topic | Quantization of K/V rows to q8_0 |
| llama.cpp | Cache writes (`set_rows`, `cpy`) on the CPU use the SIMD quantizer `quantize_row_q8_0` (x86 AVX2: `id = 127/amax`, round half to even), not `quantize_row_q8_0_ref` (llama-verification.md part 3, item 3b). |
| babe_kv | Always the reference formula: `id = d ? 1/d : 0` from the unrounded f32 `d`, `roundf` (halves away from 0). `d` is identical in both paths; `qs` can differ by ±1 from the SIMD path. |
| Rationale | Plan 4.1: deterministic and platform-independent. The crosscheck (13.8) reports the deviation from the SIMD path separately. Independently of the rounding, llama.cpp rotates quantized K/V by a Hadamard matrix before storing them; babe does not (S-34), so q8_0 bytes are only comparable with `LLAMA_ATTN_ROT_DISABLE=1`. |
| Test | `Q8_0.HalfwayValuesRoundAwayFromZero`, `Q8_0.ExactFormulaIdFromUnroundedScale`, `Q8_0Ref.*` |

### S-03 fp16: NaN encoding like ggml's software converter (M1)

| Field | Content |
|---|---|
| Topic | `fp32_to_fp16` and `fp16_to_fp32` for NaN |
| llama.cpp | `GGML_FP32_TO_FP16` (`ggml/src/ggml-impl.h:462-486`) yields `sign \| 0x7E00` for every NaN. The CPU backend, in contrast, uses F16C (`_cvtss_sh`), which keeps the upper 10 payload bits. `GGML_FP16_TO_FP32` is exact and quiets a signalling NaN through the float multiplication. |
| babe_kv | `fp32_to_fp16(NaN) = sign \| 0x7E00` (bit-identical with the software reference and thus with `quantize_row_q8_0_ref`); `fp16_to_fp32` keeps sign and payload and sets the quiet bit. All other values: IEEE binary16, RNE, overflow (`\|x\| ≥ 65520`) → ±Inf. The implementation is pure integer arithmetic and does not depend on the rounding mode or FTZ/DAZ. |
| Rationale | Plan 4.1 requires bit-identical formats; the reference is authoritative. NaN bit patterns are not compared against the F16C backend in the crosscheck. |
| Test | `Fp16.ExhaustiveHalfToFloat`, `Fp16.ExhaustiveRoundTripHalfFloatHalf`, `Fp16.StridedSweepOverAllFloatBitPatterns`, `Fp16.SelectedEdgeCases` |

### S-04 Reference RoPE only without YaRN (M1, ahead of M7)

| Field | Content |
|---|---|
| Topic | `ref::rope_f32`, `ref::rope_shift_rows` |
| llama.cpp | `ggml_rope_ext` with `ext_factor`, `attn_factor`, `beta_fast/slow`, `n_ctx_orig` and optional `freq_factors`; SWA layers can have their own `freq_base` (llama-verification.md part 3, item 6). |
| babe_kv | The reference computes like ggml's CPU path for `ext_factor = 0`, `attn_factor = 1`, without `freq_factors` (iterated multiplication `theta *= theta_scale`, `cosf`/`sinf`, NORM pairs `(2k, 2k+1)`, NEOX pairs `(k, k + n_rot/2)`). The K-shift rotates f32 in place, f16 element-wise f16 → f32 → f16 on the `n_rot` dimensions only, and q8_0 as a whole row (dequantize → rotate → requantize). |
| Rationale | `rope_spec` (plan 4.3) does not know the YaRN parameters. M7 keeps this scope for the built-in K-shift (`rope_shift_fn`): YaRN, `freq_factors` and per-layer bases need an engine-provided `shift_fn` (S-50). |

**Rows with `delta == 0` (deliberate deviation).** During the K-shift, llama.cpp
rotates *every* cell of every stream (`get_size()·n_stream` rows,
`src/llama-kv-cache.cpp:2345`), including empty and unshifted cells with
shift 0 (`set_input_k_shift`, `:1681-1693`). A rotation by 0 is not a bitwise
identity in ggml's `rotate_pairs`: `x0·1 − x1·0` turns `x0 = −0` into
`+0` if the partner `x1` is negative, and an Inf/NaN partner turns
`x0` into NaN (f32 and f16). `ref::rope_shift_rows`, in contrast, leaves rows with
`delta == 0` unchanged, as the `shift_fn` contract in the plan specifies
(plan section 5, `shift_fn`: "0 = unchanged"). For finite values without `−0` the
result is identical; for q8_0, dequantize → rotate by 0 →
requantize of a reference-quantized row is idempotent anyway. Consequence
for the byte crosscheck (P-SHIFT, M7/M11): cells with shift 0 are excluded from the
bitwise comparison of the K data (or compared only numerically).
Test: `AllTypes/ShiftRowsTest.ShiftsOnlyRowsWithDelta`.
| Test | `RefRope.*`, `AllTypes/ShiftRowsTest.*` |

### S-05 Plugins: `--no-undefined` is dropped for Clang with sanitizers (M1)

| Field | Content |
|---|---|
| Topic | Link flags of `babe_kv_add_plugin` (`cmake/BabeKvPlugin.cmake`) |
| llama.cpp | not affected (plan requirement 11.4: plugins with `-Wl,--no-undefined`) |
| babe_kv | `-Wl,--no-undefined` is set, except when Clang (C or C++) builds with sanitizers (`BABE_KV_SANITIZE` or `-fsanitize=` in the flags or directory options). With gcc the check stays active under sanitizers as well. The cache option `BABE_KV_PLUGIN_NO_UNDEFINED` (default `ON`) disables it completely for other toolchains. |
| Rationale | Clang deliberately does not link the sanitizer runtimes into shared objects; `__asan_*`, `__tsan_*` and `__ubsan_*` come from the executable. With `--no-undefined`, every plugin therefore fails to link, and the TSan requirement for registry/loader (plan 13.7) could not be met with clang. gcc links `libasan.so`/`libtsan.so`/`libubsan.so` into shared objects, where the check remains useful. |
| Test | `PluginLinkSmoke.ModuleLinksLoadsAndRuns` (builds a module via `babe_kv_add_plugin` with the active compiler and sanitizer flags and loads it with `dlopen`) |

### S-06 Size computation of tensors and rows (M1)

| Field | Content |
|---|---|
| Topic | `row_bytes`, `try_row_bytes`, `tensor_view::contiguous`, `tensor` constructor |
| llama.cpp | `ggml_row_size` and `ggml_new_tensor` compute in `size_t` without overflow checks (`ggml/src/ggml.c`). |
| babe_kv | All strides and sizes are multiplied with overflow checks and limited to `PTRDIFF_MAX` (no object can be larger); in addition, element and row counts must fit in `int64_t`. On overflow: `try_row_bytes` → `nullopt`, `row_bytes` and `tensor` → `error(invalid_arg)`, `contiguous` → `data == nullptr`; the ops reject views with an overflowing row count. Identical to ggml for every representable size. |
| Rationale | A wrapped-around `bytes` (e.g. 0 for `{2^31, 2^31, 4, 1}` f32) passed the buffer check; subsequent ops read and wrote far outside the buffer. Cache tensors are created from M2/M5 on from user-supplied `n_embd`/`kv_size`/`n_stream`. |
| Test | `Dtype.RowBytesRejectsSizesAbovePtrdiffMax`, `Dtype.CheckedMul`, `TensorView.OverflowingShapesGiveNullData`, `Tensor.RejectsShapesWhoseSizeOverflows`, `Ops.ViewsWithOverflowingCountsAreRejected` |

### S-07 Recurrent `seq_rm` with `seq_id < 0` (decision D3, implemented in M9)

| Field | Content |
|---|---|
| Topic | `memory_recurrent::seq_rm(seq_id, p0, p1)` with `seq_id < 0`; also applies to `memory_hybrid` (and hybrid iSWA), whose `seq_rm` asks the recurrent child first |
| llama.cpp | `llama_memory_recurrent::seq_rm` (`src/llama-memory-recurrent.cpp:202-303`) normalizes `p0 < 0 → 0`, `p1 < 0 → INT32_MAX`, then checks `(uint32_t) seq_id >= n_seq_max` and returns `false`. Since commit b0539c43e (#26756) the cast makes every negative `seq_id` huge, so `seq_rm(-1, …)` **always** returns `false` and changes nothing; the `seq_id < 0` branch ("range must include everything or nothing") is dead code. Hybrid (`src/llama-memory-hybrid.cpp:146-153`) returns `false` as well, because the recurrent child refuses first (llama-verification.md part 2, B5 and C3). This is a regression: the dead branch shows the intended semantics. |
| babe_kv | After the same normalization of `p0`/`p1`, the `n_seq_max`/`size` range check applies only to `seq_id >= 0`. For `seq_id < 0`: an empty range (`p0 == p1`) → `true`, no change; the full range `[0, inf)` → all cells cleared, **all** tails reset to `-1`, `used = 0`, `head = 0`, `true`; any other range → `false`, state unchanged (V2), whatever positions are stored: also a finite `p1` beyond every stored position (`seq_rm(-1, 0, 100)` with positions `0..59`) and a non-empty range that touches no state (`seq_rm(-1, 60, -1)`). This is the rule of llama.cpp's unreachable branch, `p0 != p1 && (p0 != 0 || p1 != INT32_MAX) → false`, so the result of `can_seq_rm` / `seq_rm` with a negative id never depends on the state. It replaces the wording of plan section 8 ("`p0 ≤ 0` and `p1` infinite or beyond all `pos`", "or nothing"), see S-69 (6). Hybrid follows the recurrent result: on `false` nothing changes in either child; on `true` the attention child performs `seq_rm(-1, p0, p1)` as usual. |
| Rationale | Decision D3: fix the llama.cpp regression and restore the all-or-nothing intent of the unreachable branch instead of reproducing a guard that rejects every negative `seq_id`. Callers such as a whole-memory wipe via `seq_rm(-1, -1, -1)` keep working on recurrent and hybrid memories. |
| Test | `RecurrentSeqRm.Matrix` (`seq < 0`: empty / full / partial range, a finite `p1` beyond every position, a range behind every state, also `-2`), `RecurrentSeqRm.MinusOneDropsEveryStateAndTail`, `RecurrentSeqRm.DropAllResetsTheHead`, `HostFacade.RecurrentSelectionAndDecode`; P-REC: `RecMatrix.*`, `PropRec.*` and the fault `rec_neg_id_refused` (`PropRecHarness.OracleFaultsAreDetected`), conformance C-05 / C-13 on every recurrent path (S-72), `test_recurrent.py::test_seq_rm_rule`; through the hybrid composite (M10, S-76): `HybridSeqRm.Matrix`, `HybridSeqRm.MinusOneIsAllOrNothingThroughTheComposite`, `HostFacade.HybridSelectionAndDecode`, `test_hybrid.py::test_seq_rm_follows_the_recurrent_part`; as a P-HYB property in M10 part B |

### S-08 `pos_div`: sign of the accumulated K-shift (decision D5, to be implemented in M3)

| Field | Content |
|---|---|
| Topic | `kv_cells::pos_div` and the accumulated `shift` used by the K-shift after `seq_div` |
| llama.cpp | `llama_kv_cells::pos_div` (`src/llama-kv-cells.h:600-614`) does `pos[i] /= d; shift[i] += p_old - pos[i];`, i.e. it accumulates `old - new`, whereas `pos_add` accumulates `new - old`. The K-shift graph rotates by `shift`, so after `seq_div` llama.cpp rotates K in the wrong direction. Before the kv_cells rework the code was `delta += pos - p_old` (new - old); the sign flip came with #13706 and is still present at `32da68d` (llama-verification.md part 1, 2.5). |
| babe_kv | `pos_div` accumulates `shift += new - old`, consistent with `pos_add`. `d <= 0` is rejected with `error(invalid_arg)` (llama.cpp only short-circuits `d == 1`; `d == 0` is UB / SIGFPE there); `kv_cache::seq_div` checks it before any change. |
| Rationale | Decision D5: an evident llama.cpp bug is fixed, not reproduced. A shift must always rotate from the old to the new position. Consequence for the crosscheck: K data after `seq_div` + K-shift differs from llama.cpp and is excluded from the byte comparison. |
| Test | `KvCells.PosDivShiftIsNewMinusOld`, `KvCacheSeqDiv.ShiftSignAndHeadUntouched` (M3) |

### S-09 Batch validation is stricter than `llama_batch_allocr::init` (M2)

| Field | Content |
|---|---|
| Topic | `batch_allocr::init` |
| llama.cpp | `llama_batch_allocr::init` (`src/llama-batch.cpp:49-590`) and `llama_batch_compat::init` (`:1623ff`): `n_tokens == 0` is a `GGML_ASSERT`; positions per sequence are a `std::set`, so **duplicate positions pass** (only gaps and decreasing positions are rejected); negative positions are not checked; a token's seq ids are an `std::unordered_set` (repeats collapse, order not kept); `n_seq_id < 1` or `seq_id == nullptr` with `n_seq_id > 1` read out of bounds; a token with several sequences in a non-unified cache passes `init` and fails later (`split_equal(…, sequential = true)` → `FAILED_PREPARE`, or a `GGML_ASSERT` in `find_slot` with `embd_all`) (llama-verification.md part 2, E1). |
| babe_kv | Rejected with `error(invalid_batch)`: an empty batch; `n_seq_id[i] < 1`; `seq_id == nullptr` with `n_seq_id[i] != 1`; `seq_id[i] == nullptr`; a negative position; an automatic position beyond `INT32_MAX`; a **repeated position** of a sequence; a token with more than one sequence when the memory reports `info().n_stream > 1`. `n_seq_max` outside `[1, max_seq]` is `error(invalid_arg)`. Repeated seq ids of one token are dropped (as llama's set does), but the given order is kept, so `seq_id[i][0]` is the first id the engine passed. All llama.cpp rules are kept: seq id range, `Y = X + 1` only if `X = mem.seq_pos_max(s) >= 0`, no gaps, no decreasing positions, coupled sequences must not have diverged in the memory. |
| Rationale | Invariant I6 (no duplicate `(seq, pos)` in a cache) needs duplicate-free batches; undefined behaviour and late asserts become early, documented errors. The stream rule is the plan's (4.4); since `seq_to_stream[s] = s` for non-unified caches, "same stream" means "one sequence". |
| Test | `BatchAllocrValidation.*` (one test per rule), `BatchAllocr.RepeatedSeqIdsOfATokenAreDropped`, `BatchAllocr.AutoPositionOverflowIsRejected`, `BatchAllocr.AutoPositionsWithoutMemoryStartAtZeroPerFirstSequence` |

### S-10 "Incompatible sequence sets" check of llama.cpp is not ported (M2)

| Field | Content |
|---|---|
| Topic | `batch_allocr::init`, rule "disallow partial sequence sub-sets" |
| llama.cpp | `src/llama-batch.cpp:553-585` intersects, per sequence, the sequence sets of all its tokens (`cur_seq_set[seq_id] &= seq_set[i]`) and rejects the batch if the intersection becomes empty. Every token of `seq_id` contains `seq_id` itself, so the intersection always contains it and the check **can never fire**; the example in the source comment (`{0,1}`, `{0,1}`, `{1,2}`) is accepted. |
| babe_kv | Not ported. Such batches are accepted, exactly as llama.cpp accepts them; the splits handle them (see S-12). |
| Rationale | Fidelity to the observable behaviour (D4); dead code is not reproduced. The decreasing-position part of the same llama.cpp loop is ported. |
| Test | `BatchAllocrValidation.DifferingSequenceSetsAreAcceptedLikeLlama` |

### S-11 `split_equal` takes at most `n_ubatch` sequence sets (M2)

| Field | Content |
|---|---|
| Topic | `batch_allocr::split_equal` |
| llama.cpp | The selection loop breaks only when `cur_seq_set.size() > n_ubatch` (`src/llama-batch.cpp:757-761`), so `n_ubatch + 1` sets can be chosen and the first expansion round then yields a ubatch of `n_ubatch + 1` tokens (llama-verification.md part 2, E3). Reachable with more disjoint sequence sets in a batch than `n_ubatch`. |
| babe_kv | The loop stops at `n_ubatch` sets; every ubatch has at most `n_ubatch` tokens. |
| Rationale | Evident off-by-one (D5); `init_batch` callers rely on `n_tokens <= n_ubatch` (SWA cache size, `init_full`). |
| Test | `BatchAllocrSplit.EqualHasAtMostNUbatchSets`, `BatchAllocrSplit.RandomBatchesAllSplits` |

### S-12 `split_equal` / `split_seq` keep the position order of every sequence (M2)

| Field | Content |
|---|---|
| Topic | `batch_allocr::split_equal` (non-sequential) and `split_seq` with tokens that belong to several sequences |
| llama.cpp | `split_equal` (`src/llama-batch.cpp:724-893`) picks disjoint sequence sets and then takes the tokens of each set in order, ignoring tokens of *partially overlapping* sets in between. Example `t0 {0} p0, t1 {0,1} p1, t2 {0} p2`: ubatch 1 = `[t0, t2]`, ubatch 2 = `[t1]`, so sequence 0 receives position 2 before position 1 (the KV of position 2 is computed without position 1). Likewise a later set may be picked although an earlier skipped token shares a sequence with it, and `split_seq` (`:895-935`) appends a subset token behind a skipped token that shares a sequence with it. Reachable where llama.cpp uses these splits with coupled sequences: unified iSWA attempt 2 (`split_equal(…, false)`), unified hybrid, `embd_all`. |
| babe_kv | A set is not chosen if it partially overlaps the set of an earlier skipped (unused) token, and a chosen set is expanded only up to the first unused token whose set partially overlaps it. This limit also bounds the `n_keep_tail > 0` path that resolves the first set alone: llama.cpp extends that set "to completion" (`:845-856`) and would again hand out `t2` before `t1` in the example above; babe extends it only up to the limit (a blocked set is never complete in this ubatch, its tail is necessarily split by the overlapping token). `split_seq` does not take a token that shares a sequence with a token it skipped. Without tokens in several sequences (every set has one sequence) nothing changes: the result equals llama.cpp's. |
| Rationale | Evident bug (D5): the plan requires "splits preserve per-sequence order" (13.2); a cache would otherwise store positions out of order and attend without the missing position. |
| Test | `BatchAllocrSplit.EqualKeepsSequenceOrderWithPartiallyOverlappingSets`, `BatchAllocrSplit.EqualKeepTailKeepsSequenceOrderWithPartiallyOverlappingSets`, `BatchAllocrSplit.SeqKeepsSequenceOrderWithPartiallyOverlappingSets`, `BatchAllocrSplit.RandomBatchesAllSplits` (also with `n_keep_tail > 0`) |

### S-13 Pure-SWA models are classified as `attention` (M2; behaviour in M3/M8)

| Field | Content |
|---|---|
| Topic | `model_memory_spec::classify()` rule 5 when every attention layer is `attn_swa` |
| llama.cpp | `create_memory` (`src/llama-model.cpp:3558-3606`) builds `llama_kv_cache_iswa` for every model with `swa_type != NONE`; with only SWA layers the base child has no layers but still tracks cells. The SWA child has `min(kv_size, n_swa·k + n_ubatch)` (padded) cells, so `get_can_shift`, `seq_pos_min` and `failed_prepare` thresholds differ from a full-size cache (llama-verification.md part 2, A7). |
| babe_kv | `classify()` returns `attention`: a single `kv_cache` with `kv_size` cells and the SWA mask. It behaves like llama.cpp's iSWA with `swa_full = true`. `estimate_bytes` accordingly counts `kv_size` cells for every layer. |
| Rationale | Plan decision (4.3 rule 5, review "pure SWA models run through a single kv_cache"); no empty base child. The differences (`can_shift`, earlier pruning of `seq_pos_min`, size) are deliberate and will be tested with the cache in M3/M8. |
| Test | `ModelSpecClassify.PureSwaIsAttention`, `ModelSpecEstimate.PureSwaUsesKvSizeForEveryLayer` |

### S-14 q8_0 requires the head dimension to be a multiple of 32 (M2)

| Field | Content |
|---|---|
| Topic | `memory_params::validate` with `type_k` or `type_v == q8_0` |
| llama.cpp | With flash attention and a quantized K/V cache, `n_embd_head_{k,v} % blck_size == 0` is required for all layers (`src/llama-context.cpp:4585-4592`); quantized V always needs flash attention (llama-verification.md part 1, 3.7). |
| babe_kv | `head_dim_k % 32 == 0` (q8_0 K) and `head_dim_v % 32 == 0` (q8_0 V) for every attention layer, otherwise `error(invalid_arg)`. **Corrected plan expectation:** plan 10.1 asked for `n_embd_{k,v}_gqa % 32 == 0`, which is weaker (e.g. 2 heads × 16 = 32 passes) and would let q8_0 blocks straddle heads in the `get_k` view `{head_dim, n_head_kv, n_kv}`. |
| Rationale | Verified fact (D4) and the per-head view of the plan. |
| Test | `ParamsValidate.Q8_0NeedsHeadDimMultipleOf32` |

### S-15 `ubatch_reserve` fills every field (M2)

| Field | Content |
|---|---|
| Topic | `batch_allocr::ubatch_reserve(n_seq_tokens, n_seqs)` |
| llama.cpp | `src/llama-batch.cpp:592-643`: clears the allocator, sets `n_tokens = n_seq_tokens·n_seqs`, `equal_seqs`, `seq_id_unq = [0, n_seqs)`, `seq_idx[s] = s`; `pos` and `output` are zero, `n_seq_id`/`seq_id` are left 0/`nullptr` for the caller to fill (llama-verification.md part 2, E4). |
| babe_kv | Same shape and the same clearing of the allocator, but every field is defined: token `i` belongs to sequence `i / n_seq_tokens` (`n_seq_id = 1`), has position `i % n_seq_tokens`, `output = 0` and `batch_idx = i`. Invalid counts (`0`, `n_seqs > max_seq`, product overflow) throw `error(invalid_arg)`. |
| Rationale | ubatch spans are read-only for consumers; a reservation ubatch must be valid as it is (set-major, rectangular). |
| Test | `BatchAllocrReserve.Shape`, `BatchAllocrReserve.InvalidArguments` |

### S-18 `prepare()` is strictly side-effect free (M3)

| Field | Content |
|---|---|
| Topic | `kv_cache::prepare` / `init_batch` / `init_ubatches` (contract V1) |
| llama.cpp | `llama_kv_cache::prepare` (`src/llama-kv-cache.cpp:785-849`) snapshots only the slot cells (`cells.cp(idxs)`). Cells removed by the SWA purge of `apply_ubatch` outside the slot stay removed after `prepare`, on success and on failure. The heads are restored with the group index instead of the stream index (`head(strm[s]) = v_heads_old[s]`), so with several streams the wrong heads can be restored (llama-verification.md part 1, 3.4). |
| babe_kv | `prepare` restores cells, heads and the I7 bookkeeping exactly: a stream gets a full snapshot (`kv_cells::snapshot_all`) as soon as a ubatch reuses an occupied cell of it, otherwise only the slot cells are saved (`cp`/`set`); the whole head vector is saved once and restored once. `state_digest` is identical before and after every `init_batch`, also with SWA reuse and when a later ubatch fails. |
| Rationale | Plan contract V1 ("init changes nothing"); the llama.cpp behaviour is a leak (a failed `init_batch` can lose SWA cells) and an indexing bug (D5). Cell placement after a multi-stream `prepare` can therefore differ from llama.cpp in crosschecks. |
| Test | `KvCachePrepare.SwaReuseIsRestoredExactly`, `KvCachePrepare.SuccessfulInitBatchChangesNothing`, `KvCacheFindSlot.FullCacheFailsWithoutChange`, `GoldenKv.G13_CacheFull` |

### S-19 `seq_cp` within a stream first removes the range from `dst` (M3)

| Field | Content |
|---|---|
| Topic | `kv_cache::seq_cp(src, dst, p0, p1)` when both sequences live in the same stream (unified cache) |
| llama.cpp | `src/llama-kv-cache.cpp:494-530`: adds `dst` to every cell of `src` in `[p0, p1)` without touching `dst`'s own cells, so `dst` can hold two different cells with the same position; a cell that already has `dst` asserts in debug builds (llama-verification.md part 1, 3.10). |
| babe_kv | An implicit `seq_rm(dst, p0, p1)` (with the usual head rule) runs first, then `dst` is added to the cells of `src` in the range. The shared prefix is stored once; no `(seq, pos)` pair is duplicated (I6). A merged-position marker of `src` (S-24) is carried over to `dst`. |
| Rationale | Deliberate deviation of the plan (6.2): keeps invariant I6 and gives `seq_cp` overwrite semantics. |
| Test | `KvCacheUnified.SeqCpIntoNonEmptyDestinationReplacesTheRange`, `KvCacheUnified.SharedPrefixViaSeqCp` |

### S-20 `seq_cp` across streams: whole sequences only, immediate data copy (M3)

| Field | Content |
|---|---|
| Topic | `kv_cache::seq_cp` between two streams (non-unified cache) |
| llama.cpp | Aborts (`GGML_ASSERT`) unless each of `p0`, `p1` is `<= 0` or `>= size - 1` (a rule based on the cell count, not on positions); otherwise resets the whole `dst` stream, copies the cells of `src` to the same indices (pending shifts preserved), copies the head and defers the data copy (`sc_info`) to the next `update()` (llama-verification.md part 1, 3.10). |
| babe_kv | Accepted if the normalized range covers every position of `src` (`p0 <= seq_pos_min(src)` and `p1 > seq_pos_max(src)`; always true for `-1, -1`, and for an empty `src`); otherwise `error(unsupported)` before any change. Then like llama.cpp: the `dst` stream is reset, the cells of `src` are taken over at the same indices with their pending shift (`pos_set(pos - shift)`, `pos_add(shift)`), the head is copied, and the K/V data of every layer is copied **immediately** with `ops::copy_stream`. |
| Rationale | Plan decision ("copies between streams immediately"; no stale data, no deferred `sc_info`), and an error instead of an abort for partial ranges. |
| Test | `KvCacheStreams.CrossStreamCopyIsImmediateAndWhole`, `KvCacheStreams.CrossStreamCopyKeepsPendingShift` |

### S-21 `seq_add` / `seq_div` on shared cells are rejected (M3)

| Field | Content |
|---|---|
| Topic | `kv_cache::seq_add` / `seq_div` when a cell in the range also belongs to another sequence |
| llama.cpp | Shifts (or clears, if the position becomes negative) the cell for **all** owners (llama-verification.md part 1, 2.4). |
| babe_kv | `error(unsupported)` before anything is changed (V2). Positions or accumulated shifts that would overflow `int32` are `error(invalid_arg)`, also before any change. The early returns of llama.cpp (`shift == 0`, `d == 1`, `p0 == p1` after normalization) come first and do not throw. |
| Rationale | Plan decision: moving the positions of other sequences is surprising; overflow is undefined behaviour in llama.cpp. |
| Test | `KvCacheUnified.SeqAddOnSharedCellIsUnsupported`, `KvCacheSeqAdd.OverflowIsRejectedBeforeAnyChange` |

### S-22 Sequence ids of the sequence operations (M3)

| Field | Content |
|---|---|
| Topic | Valid `seq_id` arguments of `kv_cache` |
| llama.cpp | Only `seq_rm` accepts a negative id, and only `-1`; `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, `seq_pos_min/max` assert `seq_id >= 0`. The upper bound is `seq_to_stream.size()`, i.e. `LLAMA_MAX_SEQ` (256) for a unified cache and `n_seq_max` otherwise (llama-verification.md part 1, 1.3). |
| babe_kv | Same lower bounds, but violations are `error(invalid_arg)` instead of an abort (also `seq_rm(-2, …)`, `can_seq_rm`, `seq_pos_min(-1)`). The upper bound is `n_seq_max` in both modes. The plan's "seq < 0 means all" applies to `seq_rm` only. |
| Rationale | Errors instead of aborts; `batch_allocr` also validates against `n_seq_max` (S-16), so the cache and the batches agree. |
| Test | `KvCacheSeqRm.InvalidSequenceIds`, `KvCacheSeqRm.AllSequencesWithMinusOne` |

### S-23 A pending K-shift blocks `init_batch` and `state_write` (V5, M3)

| Field | Content |
|---|---|
| Topic | `init_batch` / `init_ubatches` / `state_write` while `seq_add`/`seq_div` left a shift pending |
| llama.cpp | `llama_context::decode` runs `memory_update(false)` before every `init_batch`, so a pending shift is never visible to the cache (llama-verification.md part 1, 1.5). |
| babe_kv | `init_batch` returns a `failed_prepare` context and `state_write` throws `error(pending_update)` until `init_update(fn).apply()` has run. `init_update`: `no_update` without a pending shift; `failed_compute` if `get_can_shift()` is false or the spec has RoPE (and the cache has layers) but no `shift_fn` is given; otherwise `apply()` calls `fn` per layer for every stream with a pending shift (delta 0 for empty cells) and then resets the shifts. Without RoPE no `fn` is needed: the shift only moves positions (llama.cpp behaves the same). |
| Rationale | Plan contract V5: babe has no graph that could apply the shift implicitly; silent miscalculation is ruled out. |
| Test | `KvCacheShift.PendingShiftBlocksInitBatchUntilUpdate`, `KvCacheShift.WithoutRopeTheShiftIsMetadataOnly` |

### S-24 I6 and positions merged by `seq_add` / `seq_div` (M3)

| Field | Content |
|---|---|
| Topic | Invariant I6 ("no `(seq, pos)` pair twice") |
| llama.cpp | Tolerates repeated positions of a sequence in different cells (`seq_pos` is a set of `(pos, cell)` pairs); they arise from `seq_cp` into a non-empty `dst`, from batches with repeated positions and from `seq_div`/`seq_add` merging positions (self-extend divides a range so that neighbouring positions coincide) (llama-verification.md part 1, 2.1). |
| babe_kv | Placement never duplicates a pair: batches with repeated positions are rejected (S-09), `seq_cp` removes the range first (S-19). `seq_add`/`seq_div` may merge positions like llama.cpp; `kv_cells` then marks the sequence as merged (`seq_merged`) until it loses its last cell, and `check_invariants` checks I6 only for unmarked sequences. `pos_add` / `pos_div` re-key the cell's index node in place (S-87), so a merged sequence keeps its mark also when its only remaining cell is shifted or divided (before the M10 review the node was erased and re-inserted, which cleared the mark of a sequence with one cell; the mark only lifts the I6 check, so both behaviours were valid, the current one follows the rule above). The per-sequence index is `std::set<std::pair<pos, cell>>` as in llama.cpp (the plan's `map<pos, count>` cannot remove a position range in O(log n + k)). |
| Rationale | The plan's I6 cannot hold for `seq_div` without breaking self-extend; the exemption is tracked precisely instead of dropping the check. |
| Test | `KvCells.MergedPositionsAreExemptFromI6`, `KvCells.ShiftingTheOnlyCellOfAMergedSequenceKeepsTheMark`, `KvCacheSeqAdd.ShiftingTheOnlyCellOfAMergedSequenceKeepsTheMark`, `KvCellsInvariants.I6DuplicatePosition`, `KvCacheSeqDiv.ShiftSignAndHeadUntouched` |

### S-25 Errors and guards instead of asserts in `kv_cells` / `kv_cache` (M3)

| Field | Content |
|---|---|
| Topic | Preconditions of the cell operations, degenerate SWA windows, stale contexts, malformed ubatches |
| llama.cpp | `GGML_ASSERT`/`assert` (e.g. `seq_add` on an empty cell or a cell that already has the sequence, `pos_set` on an occupied cell); `is_masked_swa` divides by zero for `chunked` with `n_swa == 0`; a memory context applied after the cache was modified uses stale slots; `find_slot` asserts the group layout of multi-stream ubatches. |
| babe_kv | `kv_cells` throws `error(invalid_arg)` for every violated precondition (index, sequence id, occupied/empty cell, missing sequence, overflow of position or shift). `is_masked_swa` with `n_swa == 0` masks everything for `standard` (like llama.cpp) and for `chunked` (instead of dividing by zero); the constructor rejects `swa != none` with `n_swa == 0` anyway. `kv_cache` counts mutations (`generation()`); a context whose cache changed since `init_*` refuses `apply()` (L1). `init_ubatches`/`prepare` validate every ubatch (seq ids in `[0, n_seq_max)`, positions in `[0, max_pos]` (S-28), positions continuing the cache (S-29), no repeated id in a token, multi-stream groups of exactly one sequence each) and throw `error(invalid_batch)`; the sequence of a group is taken from its first token, not from `seq_id_unq[g]`. The reservation context of `init_full` (n_kv = size, one reserve ubatch of `n_ubatch / n_stream` tokens per stream) cannot be applied. |
| Rationale | No undefined behaviour in the core; contract violations surface as errors. |
| Test | `KvCells.PreconditionsThrow`, `KvCacheMask.IsMaskedSwaBoundaries`, `KvCachePrepare.StaleContextRefusesApply`, `KvCachePrepare.MalformedUbatchIsRejected`, `KvCacheContext.InitFullIsAReservation` |

### S-26 One SWA window per `kv_cache` (M3)

| Field | Content |
|---|---|
| Topic | Construction of `kv_cache` with SWA layers |
| llama.cpp | Every `llama_kv_cache` gets `n_swa`/`swa_type` from its creator; the iSWA cache passes them to the SWA child only. |
| babe_kv | The window applies to every layer of a cache: `swa != none` requires `n_swa >= 1` and only `attn_swa` layers; `attn_full` and `attn_swa` layers mixed in one cache are `error(invalid_arg)` (that is `kv_cache_iswa`, M8). If no window is passed and every selected layer is `attn_swa` (a pure SWA model, S-13), the window of the spec is used. |
| Rationale | Prevents a full-attention layer from silently getting an SWA mask and vice versa. |
| Test | `KvCache.SwaConfiguration` |

### S-28 `INT32_MAX` is not a storable position (M3)

| Field | Content |
|---|---|
| Topic | Positions equal to `INT32_MAX` (= the "infinity" of position ranges) |
| llama.cpp | Accepts such a position from a batch or from `seq_add` (`llama_batch_allocr::init` only rejects negative positions, `llama_kv_cells::pos_add` has no bound). The cache cannot handle it: `find_slot` evaluates `seq_pos_max(s) + 1` in `int32` (signed overflow), the full range `p1 < 0 -> INT32_MAX` is exclusive, so `seq_rm(s, -1, -1)` reports success but keeps the cell, and a whole-sequence check such as babe's cross-stream `seq_cp` cannot cover the position. |
| babe_kv | `max_pos = INT32_MAX - 1` (`types.hpp`) is the largest position. `batch_allocr::init` rejects explicit positions above it and automatic positions that would exceed it (`error(invalid_batch)`), `kv_cache` rejects such ubatch positions (`init_ubatches`, `error(invalid_batch)`) and a `seq_add` whose result would exceed it (`error(invalid_arg)`, before any change, also in `check_seq_op`); `kv_cells::pos_set`/`pos_add` throw `error(invalid_arg)`. Every range `[p0, INT32_MAX)` therefore covers all stored positions. |
| Rationale | Evident bug (D5): undefined behaviour and full-range operations that silently miss a cell. Losing one position out of 2^31 costs nothing. |
| Test | `KvCachePositions.Int32MaxIsNotAStorablePosition`, `BatchAllocrValidation.Int32MaxPositionIsRejected` |

### S-29 `kv_cache` checks ubatch positions against its state; contexts check L2 (M3)

| Field | Content |
|---|---|
| Topic | `init_batch` / `init_ubatches` / `prepare` with ubatches whose positions repeat or precede stored ones; contexts used after their `batch_allocr` was re-initialised or destroyed (contract L2) |
| llama.cpp | `llama_kv_cache::prepare`/`apply_ubatch` trust the ubatches; the position rules live in `llama_batch_allocr::init` and only apply when it is given the memory. A `llama_ubatch` owns its arrays through a `shared_ptr`, so a context never reads freed memory. |
| babe_kv | Before any change, `prepare` (and with it `init_batch`, `init_ubatches`) requires for every sequence of every token that its positions increase strictly across the ubatches and that the first one is greater than the sequence's `seq_pos_max` in the cache; otherwise `error(invalid_batch)`. This also covers allocators initialised with `mem == nullptr` or against another memory. It is weaker than the allocator's rule (first position `== seq_pos_max + 1`, gap-free, S-16) and exactly what I6, I7 and V4 need. In every build (the plan asks for the debug build only; the check is one comparison) a context of `init_batch` holds a `batch_allocr::epoch_token`: once the allocator is re-initialised (`init`, `ubatch_reserve`) or destroyed, `apply()` and `set_input_kq_mask()` return false and `get_ubatch()` returns an empty ubatch. `split_reset()` and moving the allocator keep the context valid. Contexts of `init_ubatches` are not tracked (the composite that owns the allocator is responsible). |
| Rationale | V4 must hold after every public operation, and L2 violations must surface as refusals rather than heap use-after-free (`apply()` is `noexcept`). |
| Test | `KvCachePrepare.RepeatedPositionsAreRejectedWithoutMemoryInTheAllocator`, `KvCachePrepare.InitUbatchesChecksPositionsAgainstTheCache`, `KvCacheContext.ContextRefusesApplyAfterTheAllocatorIsReinitialised`, `KvCacheContext.ContextRefusesWorkAfterTheAllocatorIsDestroyed`, `BatchAllocrLifetime.EpochTokenExpiresWithTheUbatches` |

### S-30 Size of the SWA cache of an iSWA memory: plan formula (M2, used by `estimate_bytes`; cache in M8)

| Field | Content |
|---|---|
| Topic | Cells per stream of the SWA layers of an `attention_swa` memory without `swa_full` |
| llama.cpp | `GGML_PAD(min(size_base, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)` (`src/llama-kv-cache-iswa.cpp:69-81`): a fixed pad of 256, applied **after** the `min` (llama-verification.md part 2, A1). |
| babe_kv | `min(kv_size, round_up(n_swa * (unified ? n_seq_max : 1) + n_ubatch, n_kv_pad))`: padded by `n_kv_pad` **before** the `min`, so the SWA cache is never larger than `kv_size`. Both agree when `n_kv_pad == 256` and `kv_size % 256 == 0` (llama.cpp pads `n_ctx_seq` to 256 itself); with the default `n_kv_pad = 1` they differ, e.g. `n_swa 1000, n_ubatch 512, kv_size 4096`, one stream: babe 1512 cells, llama.cpp 1536. With llama.cpp's order, a `kv_size` of 64 would give an SWA cache of 256 cells, larger than the base cache. |
| Rationale | Plan formula, kept deliberately: it is the safe order, and `n_kv_pad` is babe's single padding knob (256 = llama.cpp fidelity). |
| Test | `ModelSpecEstimate.IswaUsesTheSwaCacheSize`, `ModelSpecEstimate.IswaSwaSizeMatchesLlamaWithPad256` |

### S-33 Data path of `kv_cache`: one view per stream, immediate writes (M5)

| Field | Content |
|---|---|
| Topic | `cpy_k` / `cpy_v` / `get_k` / `get_v` of `kv_cache_context` and the V layout |
| llama.cpp | Graph ops (`src/llama-kv-cache.cpp:1425-1575`): `cpy_k`/`cpy_v` take `k_cur`/`v_cur` as `[head_dim, n_head_kv, n_tokens]` (asserting packed heads) and `ggml_set_rows` them with global cell indices into the stream-merged tensor; on the CPU the f32 → q8_0 conversion is the SIMD `quantize_row_q8_0` (S-02) and f32 → f16 is F16C. `get_k`/`get_v` view the `ns = s1 - s0 + 1` consecutive streams of the ubatch (llama-verification.md part 1, 3.1); with `v_trans` the V tensor `[n_embd_v_gqa, kv_size, n_stream]` is read transposed and the view has `ne = {n_kv, n_head_kv, head_dim_v, ns}` (3.7). A quantized V needs flash attention, i.e. `v_trans = false` (3.7). |
| babe_kv | No graph: `cpy_*` writes immediately (`noexcept`, `ops::set_rows`, or `ops::set_cols` for transposed V) into the slot cells of every stream group, converting f32 or f16 input like M1 (f16 RNE, q8_0 with the reference formula, S-02/S-03), without llama.cpp's Hadamard rotation of quantized K/V (S-34). Accepted inputs: `{n_embd_gqa, n_tokens}` (plan 5) and llama.cpp's `{head_dim, n_head_kv, n_tokens}` with packed heads, any token stride. A refusal (`false`) writes nothing: before `apply()` of the current ubatch, on an `init_full` reservation, on a stale context (L1: the cache changed; L2: the allocator was re-initialised), for an unknown layer, a wrong shape or a source dtype other than f32/f16. `get_k(il, s)` / `get_v(il, s)` return **one stream**, any stream of the cache (also one without tokens in the ubatch), with the ubatch's `n_kv`: `ne = {head_dim, n_head_kv, n_kv, 1}`. Transposed V keeps this logical shape and expresses the transposition through the strides (`nb[0] = kv_size·es`, `nb[1] = head_dim·kv_size·es`, `nb[2] = es`); the bytes are the same as in llama.cpp (memory layout `[kv_size, n_embd_v_gqa_max, n_stream]`: element (j, c) of stream s at `s·kv_size·n_embd_v_gqa_max + j·kv_size + c`; every layer has the row count of the widest one, S-35). q8_0 V together with `v_trans` is `error(invalid_arg)` in `memory_params::validate` (the verified rule; a q8_0 block cannot be split across cells). `init_full` views all `kv_size` cells. The length `n_kv` of the views (and the mask width) depends on `n_kv_pad`, default 1 instead of llama.cpp's fixed 256 (S-36). |
| Rationale | Plan 2 and 6.2 (no graph, engines loop over the streams of `attn_context_i`); a single logical shape lets an attention kernel (`ref::attention`) read both V layouts through the strides. |
| Test | `KvData.*`, `GoldenKvData.G06_SeqRmKeepsTheBytesOfTheFreedCells`, `GoldenKvData.G11_*`, `PropMB.DataAllTypesAndLayouts`, `PropMB.DataMultiStreamCopies`, `PEqLayout.*` |

### S-34 No Hadamard rotation of quantized K/V (M5)

| Field | Content |
|---|---|
| Topic | Bytes stored by `cpy_k` / `cpy_v` for a quantized (q8_0) cache, and the K-shift of quantized K |
| llama.cpp | At `32da68d` the KV cache multiplies K and/or V by a Hadamard rotation **by default** when the cache type is quantized and the head dim is a multiple of 64 (`src/llama-kv-cache.cpp:300-344`: `attn_rot_k = !attn_rot_disable && ggml_is_quantized(type_k) && n_embd_head_k % 64 == 0`, likewise V; `model.attn_rot = true` in `src/llama-model.h:834`). Q and K (and V) are rotated before `cpy_k`/`cpy_v` and the attention output is rotated back (`src/llama-graph.cpp:3524-3530, 3574`), so llama.cpp stores rotated vectors as q8_0. The quantized K-shift wraps the RoPE in the inverse and forward rotation (`:2287-2290`). Disabled by `LLAMA_ATTN_ROT_DISABLE=1` or `llama_model_set_attn_rot(model, false)` (llama-verification.md part 1, 3.13). |
| babe_kv | Never rotates: q8_0 rows are the plain quantization of the f32/f16 input (S-02), and the reference K-shift (`ref::rope_shift_rows`, S-04) is dequantize → RoPE → requantize without inverse/forward rotation. The board model of G-02 (head dim 128, q8_0 K and V) meets llama.cpp's conditions, so its bytes and quantization error differ from a default llama.cpp run. Byte-level and numeric comparisons with llama.cpp (crosscheck, plan 13.8, v0.2) must run llama.cpp with `LLAMA_ATTN_ROT_DISABLE=1` or `llama_model_set_attn_rot(false)`. The P-EQ tolerances (S-32) and the q8_0 K-shift requantization refer to unrotated data. f32/f16 caches are not affected (the rotation only applies to quantized types). |
| Rationale | The rotation is a numeric improvement of the attention computation (it spreads outliers over a head before quantization) that belongs to the engine's graph (Q, K, V and the output are all rotated), not to the cache: babe's caller hands in `k_cur`/`v_cur` and can rotate them itself. Rotating inside the cache would change the values that `get_k`/`get_v` return relative to the input, which the plan's view contract does not allow. |
| Test | `KvData.*` and `PropMB.DataAllTypesAndLayouts` (stored q8_0 bytes equal the unrotated reference quantization) |

### S-36 `n_kv` padding: default `n_kv_pad = 1` instead of llama.cpp's 256 (M3/M5)

| Field | Content |
|---|---|
| Topic | `get_n_kv`, and with it the length of the `get_k` / `get_v` views and the width of the KQ mask |
| llama.cpp | `n_kv = min(size, max(n_pad, GGML_PAD(used_max_p1, n_pad)))` with a fixed `n_pad = 256` (`src/llama-kv-cache.cpp:1321-1326`). |
| babe_kv | The same formula with `n_pad = params.n_kv_pad`, **default 1** (plan section 1, "`n_kv` padding": exactly as on the board), so `n_kv = used_max_p1` of the ubatch's streams. `n_kv_pad = 256` reproduces llama.cpp. The extra cells of a larger pad are masked (`-inf`) and contribute nothing: P-EQ-5 shows bit-identical outputs for `n_kv_pad` 1 and 256, with the skipping and the dense reference attention. The iSWA SWA cache size also uses `n_kv_pad` (S-30). |
| Rationale | Deliberate plan decision: the board's numbers use no padding, and padding is only a kernel-efficiency concern of the engine. |
| Test | `PEqLayout.P5_PaddingDoesNotChangeTheResult`, `BoardFlow.G07_Prefill` (`get_n_kv` 21, with `n_kv_pad` 256: 256), `KvCacheMask.PaddedNKvMasksExtraCells` |

### S-38 Memory selection by layer kinds and bindings instead of the architecture switch (M6)

| Field | Content |
|---|---|
| Topic | Which memory implementation a model gets (`memory_registry::select` / `create`) |
| llama.cpp | `llama_model::create_memory` (`src/llama-model.cpp:3021-3600`) is a `switch` over the architecture: embedding architectures get no memory, a few architectures get special caches (MSA, DSA, hybrid-idx), `llm_arch_is_recurrent` → `llama_memory_recurrent`, `llm_arch_is_hybrid` → `llama_memory_hybrid` (`_iswa` with `swa_type != NONE`), otherwise `swa_type != NONE` → `llama_kv_cache_iswa`, else `llama_kv_cache`. New memories need a new case in this function. |
| babe_kv | The registry derives the memory class from the layer kinds (`model_memory_spec::classify`, plan 4.3) and selects (1) the explicit override `params.impl`, (2) a plugin bound to `spec.arch`, else one bound to the first vendor layer kind of the spec, (3) the built-in of the class (`kv`, `kv_iswa`, `recurrent`, `hybrid`). The capabilities the class, the stream layout and the K/V dtypes need are checked before `supports()`. A rejected candidate is an error with its reason; there is no fallback to a later rule. A pure-SWA model is `attention` and gets `kv` (S-13); a non-unified memory with `n_seq_max == 1` needs neither `cap_unified` nor `cap_multi_stream` (one stream either way). Since M8 `attention_swa` gets `kv_iswa`; until M9-M10, the classes `recurrent` and `hybrid` report `unsupported` ("not registered"). |
| Rationale | Plan 11.1 (level 1: the model decides, new model families come as plugins). The result for the architectures babe covers is the same as llama.cpp's switch: recurrent / hybrid by their layers, iSWA when full and sliding-window layers are mixed. |
| Test | `RegistrySelect.*`, `RegistryRequiredCaps.PerMemoryClassStreamsAndTypes`, `Registry.AddRejectsInvalidFactories` |

### S-52 Composites check every sequence operation on every child first (M8)

| Field | Content |
|---|---|
| Topic | `composite_memory` (base of `kv_cache_iswa`, later `memory_hybrid`): `seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, contexts and `init_batch` over several children |
| llama.cpp | `llama_kv_cache_iswa` forwards every sequence operation to the base cache, then to the SWA cache, without a check (`src/llama-kv-cache-iswa.cpp:103-140`); `seq_rm` returns `base & swa` with both calls made. The iSWA context applies and advances both child contexts (`llama_kv_cache_iswa_context::apply` / `next`), each of which only asserts its own state. |
| babe_kv | (1) `seq_rm` runs `can_seq_rm` on every child first and changes no child if one refuses (V2, V3). (2) `seq_cp` / `seq_keep` / `seq_add` / `seq_div` call `composable_i::validate_seq_op` (the dry run of `check_seq_op` with the child's message) on every child first; an error (cross-stream partial `seq_cp`, `seq_add` / `seq_div` on a shared cell, an invalid id or divisor, a partially applied K-shift) is thrown with the child's name before any child changes (P-ATOM). (3) A composite context records every child's generation counter (`composable_i::generation`) and refuses `apply()` (and its views after a re-initialised allocator, L2) once any child changed after the context was created or last applied, also through a child directly (`get_swa()->seq_rm`) and for contexts of `init_ubatches`; a stale child context can therefore never apply alone. (4) `init_batch` tries the policy's split attempts in order; an attempt applies only if every child places the same ubatches (`init_ubatches`), and a child that could place them stays unchanged when another one cannot (V1). (5) `attn()` forwards by the global layer index to the child that holds the layer; `stream_tokens`, `slot_indices` and `n_stream` (which have no layer index) are those of the first child with attention layers (the base cache of `kv_iswa`). |
| Rationale | Plan contracts V1-V3 and P-ATOM ("no half-modified state"); the open M6/M7 issue that contexts of `init_ubatches` were untracked. In llama.cpp the second child can assert after the first one changed. |
| Test | `Composite.RefusalOfTheSecondChildChangesNoChild`, `Composite.SeqRmIsCheckedOnEveryChildFirst`, `Composite.SplitFallsBackToTheNextAttempt`, `KvIswa.RefusedSequenceOperationsChangeNeitherChild`, `KvIswa.ContextsAreRefusedAfterAnyChildChanged`, `KvIswa.ContextForwardsByLayer`, conformance C-05 for `kv_iswa` |

### S-53 An iSWA memory that cannot shift reports `failed_compute` for a pending shift (M8)

| Field | Content |
|---|---|
| Topic | `init_update` of `kv_cache_iswa` when `get_can_shift()` is false and `seq_add` / `seq_div` left a shift pending |
| llama.cpp | `llama_kv_cache_iswa::init_update` builds both child update contexts with `llama_memory_status_combine`; each `llama_kv_cache` shifts if its own `get_can_shift()` holds (`src/llama-kv-cache.cpp:889-900`). The iSWA `get_can_shift()` (sizes equal) is only consulted by the callers (server context shift), so a shift requested anyway is applied to a SWA cache that has already dropped part of the window. |
| babe_kv | The composite combines the child update contexts in child order (`combine`); if the result is `success` but the composite's `get_can_shift()` is false, `init_update` returns a `failed_compute` context and the shift stays pending in both children: `init_batch` keeps returning `failed_prepare` and `state_write` throws `pending_update` (V5) for every sequence, until the memory is cleared (`clear`), a whole state is read, or every cell that the shift moved is removed: a pending shift that no longer moves an occupied cell (`composable_i::pending_shift_is_noop`) is performed by `init_update` / `apply()` like on a memory that can shift (S-63). When the shift is possible, `apply()` shifts every child whose update context is `success`; a child whose rotation fails (S-47) is resumed by a retry of the same context (which does not ask the children that completed their shift again) or by the next update, in which the other children report `no_update`. |
| Rationale | Plan 13.5 C-09 ("`seq_add` is allowed, `init_update` returns `failed_compute`") and V5: no silent miscalculation with a window that no longer matches the shifted positions. |
| Test | `KvIswa.PendingShiftWithoutCanShiftBlocksUntilCleared`, `KvIswa.ShiftRunsOnEveryChildWithAPendingShift`, `KvIswa.RemovingTheShiftedCellsUnblocksAMemoryThatCannotShift`, `KvIswa.RetryOfTheSameUpdateContextResumes`, conformance C-09 and C-14 for `kv_iswa` |

### S-55 Composite state: tagged sections, atomic reads, atomic checkpoint restore (M8)

| Field | Content |
|---|---|
| Topic | `state_write` / `state_read` / `state_size` of `kv_cache_iswa` (payload `babe.kv_iswa.1`, docs/state-format.md "Composite payload") |
| llama.cpp | `llama_kv_cache_iswa::state_write` / `state_read` call the base cache, then the SWA cache, with the same flags and no framing (`src/llama-kv-cache-iswa.cpp:257-265`); with `PARTIAL_ONLY` the base cache writes and reads nothing. Each child restores itself (`state_clear` of that child only) on its own error; a failure in the SWA cache leaves the already read base cache changed. Nothing truncates the base cache after a partial read; the server calls `seq_rm(slot.id, p0, -1)` afterwards (`tools/server/server-context.cpp` ~4336, llama-verification.md part 2, A6). |
| babe_kv | (1) The payload is `u32 n_sections`, then per child `u32 tag` (base 1, swa 2), `u64 n_bytes` and the child's own payload (`babe.kv.1` layout); `state_partial_only` writes only the SWA section. Every child's `state_size` is asked first, so a pending shift or an invalid id throws before the first byte (V5). (2) `state_read` stages every section (`composable_i::stage_state_read`: the child reads and checks its whole payload and simulates the placement without a change), checks section count, tags and lengths (`state_format`), announces the commit point once and only then commits every child (`commit_state_read`, which cannot fail). Any error, also a damaged second section after a valid first one or a refused commit point, leaves both children unchanged (S-44 for composites; the plan's "both children are cleared for `seq`" is replaced by "unchanged", like S-44 did for `kv`). (3) `state_partial_only` read: after the SWA section is staged, the base child is truncated behind the restored last position of every affected sequence (`seq_rm(seq, p_ckpt + 1, -1)`, `p_ckpt = -1` for an empty state) in the same call, after the commit point; with `seq = -1` every sequence is truncated behind its own position. The base child must hold every restored sequence up to its restored position, otherwise the read fails with `state_mismatch` and changes nothing (S-63). |
| Rationale | Plan section 7 ("reading is atomic", the base of context checkpoints) and contract V4; the framing makes a section boundary checkable and keeps the child payloads identical to the `kv` format. Deliberate babe extension of A6. |
| Test | `IswaState.*` (layout, roundtrips, `PartialReadRestoresTheWindowAndTruncatesTheBase`, `EveryFailedReadLeavesBothChildrenUnchanged` with truncation at every section boundary, a malformed second section and a refused commit point, `SectionErrorsAreStateFormat`), conformance C-10 and C-15 for `kv_iswa` |

### S-58 iSWA: a batch must continue behind the base child's positions (M8)

| Field | Content |
|---|---|
| Topic | `init_batch` of `kv_cache_iswa` when the SWA child has lost every position of a sequence that the base child still holds (after the window moved on and `seq_rm(seq, p, -1)` removed the rest, or after a rollback, S-59) |
| llama.cpp | The composite reports the SWA cache's positions (A3), so `llama_batch_allocr::init` sees an empty sequence and accepts any start position, e.g. 0. Each child's `apply_ubatch` places the tokens without a check; the base cache then holds the new position 0 next to the old positions of the same sequence, which a later token at those positions sees again: two histories are mixed (an evident bug). The server avoids it because it calls `seq_rm(slot, n_past, -1)` (`n_past = 0` here) before decoding. |
| babe_kv | The base child's `prepare` (S-29) refuses such a batch: `init_batch` throws `error(invalid_batch)` before any child changes. The engine removes the sequence first (`seq_rm(seq, -1, -1)`, which `prompt_cache_reuse` does when it re-processes) or continues behind the base child's last position. G-16 pins the window and the refusal: 60 tokens in the plan's setup leave the SWA child with exactly 48..59 (derived from `llama_kv_cache::find_slot` / `apply_ubatch` and confirmed by the library), so `can_reuse_prefix(.., 9)` is false. |
| Rationale | D5 (mixing histories is an evident bug) and V4 / S-29 (positions of a sequence increase beyond the stored ones in every child). |
| Test | `G16.SwaChildKeepsTheLastTwelvePositions`, the iSWA model of the testkit (`shadow_iswa`: `iswa_decode_plan::from_init_batch`) in `PropIswa.*` |

### S-59 Policies on kv_iswa: checkpoints, context shift and rollback (M8)

| Field | Content |
|---|---|
| Topic | `babe_kv_policies` (`can_reuse_prefix`, `can_continue_at`, `prompt_cache_reuse`, `checkpoint_store`, `context_shift`, `rollback_ubatch` / `rollback_batch`) on the windowed composite (plan 10.2, section 7 "Consequence for the prompt cache") |
| llama.cpp | llama-server uses the memory's `seq_pos_min` (the SWA cache's, A3) for its reuse rule, stores `PARTIAL_ONLY` checkpoints (the SWA cache), calls `seq_rm(slot, p0, -1)` after a restore, refuses the context shift when `llama_memory_can_shift` is false, and `llama_context::decode` rolls a failed ubatch back with `seq_rm`, which cannot bring back the cells that the ubatch's placement took over in the SWA cache (eviction and the I7 purge). |
| babe_kv | The same, with the rules of S-48: `can_continue_at` uses the composite's `memory_info` (`swa`, `n_swa` of the spec) and its positions (the SWA child's), so a moved window makes the live state unusable and `prompt_cache_reuse` restores a checkpoint (`state_partial_only`: the SWA section only, a fraction of the sequence state) or re-processes; the restore truncates the base child in the same `state_read` (S-55). `context_shift` works only with children of equal size (`swa_full`, A4) and otherwise returns `false` unchanged. A rollback removes the ubatch from both children; what its placement evicted from the SWA child stays lost, and the engine's next `can_reuse_prefix` decides whether to continue or re-process. |
| Rationale | D4 (the server's flow) with babe's atomic restore (S-55); the documentation of what a rollback cannot undo on a windowed memory. |
| Test | `PoliciesIswa.*`, `EngineSimIswa.*`, `G16.PromptCacheReuseFallsBackToACheckpoint`, `G17Iswa.*`, `PShiftIswa.*` |

### S-63 M8 review fixes: checkpoint coverage, child contexts, no-op shifts, update retries (M8)

| Field | Content |
|---|---|
| Topic | `composite_memory` (`kv_cache_iswa`): a `state_partial_only` read into a sequence that the base child does not cover; `composite_context::child_context`; a pending shift of a composite that cannot shift after the shifted cells were removed; a retry of the same update context |
| llama.cpp | `llama_kv_cache_iswa::state_read` with `PARTIAL_ONLY` reads the SWA cache only and leaves the base cache as it is, whatever it holds; the server restores a checkpoint only into the slot it was taken from. `llama_kv_cells::rm` never resets `has_shift`, so `seq_add` followed by `seq_rm` of the moved cells still runs a (no-op) K-shift; the iSWA context exposes no child contexts. |
| babe_kv | (1) A `state_partial_only` read requires that every non-partial child (the base cache) holds each restored sequence at least up to the restored last position (`seq_pos_max(seq) >= p_ckpt` for `p_ckpt >= 0`); otherwise, e.g. for a checkpoint read into an empty, another or a shortened sequence, it fails with `state_mismatch` before the commit point and changes no child. Without the check the read succeeded and the full-attention layers silently missed every earlier position of the next batch. (2) `child_context(i)` returns a `const` context (inspection only), so a child context can never apply alone (S-52 (3)); the composite hands its allocator epoch to the child contexts of built-in children, so their views and `get_ubatch()` are refused after a new `batch_allocr::init` (L2) also without the composite's own checks. (3) The children keep `has_shift` like llama.cpp, but a composite that cannot shift no longer refuses a pending shift that moves no occupied cell (`pending_shift_is_noop`): `init_update` returns `success` and `apply()` runs the children's update (`shift_fn` with zero deltas), which clears the flag. Before, one `seq_add` blocked `init_batch` and `state_write` of every sequence until `clear`, also after `seq_rm(-1, -1, -1)`. (4) A retry of the same composite update context after a failed rotation applies only the children that have not completed their shift and returns `true` once all of them have, like a `kv_cache` update context (S-47); before it returned `false` because the completed child had nothing left to do. |
| Rationale | (1) is what "a checkpoint restore leaves both children consistent" (docs/state-format.md) needs, D5; (2) contract L2 and P-ATOM across children; (3) V5 is about a shift that would move cells, not about the flag; (4) S-47. |
| Test | `IswaState.PartialReadNeedsTheBaseChildUpToTheRestoredPosition`, `KvIswa.ViewsAreRefusedAfterTheAllocatorWasReinitialised`, `KvIswa.RemovingTheShiftedCellsUnblocksAMemoryThatCannotShift`, `KvIswa.RetryOfTheSameUpdateContextResumes`; new coverage of the composite rules: `Composite.SeqRmRefusedByTheFirstChildChangesNoChild`, `Composite.ValidationNamesTheFirstChild`, `Composite.PositionsAggregateOverTheChildren`, `Composite.PartialReadTruncatesBehindTheSmallestRestoredPosition`, `Composite.PartialReadRefusedWhenTheOtherChildCannotBeTruncated`, `Composite.InitFullCombinesEveryChildStatus`, `Composite.StateWriteChecksTheSizeOfEverySection`, `Composite.ChildApplyFailureBreaksTheContext`, `IswaState.CommitRefusesAStaleStage` (also for `kv_cache`), the last-section case of `IswaState.SectionErrorsAreStateFormat`, and shared SWA cell reuse in `PSwa2.RandomSessionsEqualForwardFull` (common histories through `seq_cp` and shared tokens in unified caches, counted) |

### S-64 Recurrent memory: placement and data moves in `apply()` (M9)

| Field | Content |
|---|---|
| Topic | `memory_recurrent::find_slot` / `apply_ubatch`, `memory_recurrent_context` (`cell`, `s_copy`, `get_r`, `get_s`), `init_batch`, `init_full`, `init_update` |
| llama.cpp | `find_slot` (`src/llama-memory-recurrent.cpp:557-779`, llama-verification.md part 2, B4) releases the own state of the extra sequences of a token, reuses an own tail, takes the next empty cell (ring search from the head, after the head heuristic `head > used + 2*n_seqs -> 0`) for a sequence without a tail or with a shared one (copy-on-write: `pos` and `src` copied), reorders the cells of the ubatch into the block `[min, min + n_seqs)` in ubatch order (metadata swapped, tails fixed up), sets the last position and all sequences of the set, then stages `src0` for every cell of `[min, max]` (`src < 0 -> rs_z`, the first cell of the block that no `src` points to) and sets `src = i` for every cell of the block, empty ones included. The graph zeroes row `rs_z` and gathers the rows of the block from `src0` (`s_copy`). `GGML_ASSERT(equal_seqs)`; a non-consecutive position is only logged. `init_full` is a context over the whole memory, `init_update` is `no_update` and its `apply()` returns true. |
| babe_kv | The metadata steps are the same, including the head heuristic, the release of extra sequences and the reorder (the cell indices therefore match llama.cpp in a dump or a whole state). The data moves of the slot are made by `apply()` itself: the source rows of every moved state are copied into a scratch buffer first (the reorder may permute rows), then written to their cells, and new states are zeroed with `memset`; `s_copy(i)` reports the source row of `cell(i)`: the cell itself (kept), another cell (moved by the reorder or copied on write) or **-1 for a zeroed state** instead of llama.cpp's `rs_z`. Only occupied cells of the block take part: an empty cell inside `[min, max]` keeps `src = -1` and its (unobservable) bytes, where llama.cpp zeroes it and sets `src = i`; so outside `find_slot` an occupied cell always has `src == i` and an empty one `src == -1` (checked by `check_invariants`). The cell of a new state is reserved as soon as it is taken, so the search for the next empty cell cannot return it twice. A ubatch without `equal_seqs` makes `init_batch` / `init_ubatches` return `failed_prepare` (plan 4.4) instead of asserting; `prepare` restores cells, head and used exactly (V1); `apply()` is atomic (the scratch buffer is allocated before any row moves; on failure the metadata is restored). `cell(i)` is the cell of the i-th unique sequence of the ubatch (`seq_id_unq[i]`; the sequences of a multi-sequence token share it). `init_full` is a reservation context (`n_seq_max` sequences of `max(1, ceil(n_ubatch / n_seq_max))` tokens, i.e. `n_ubatch` rounded up to a multiple of `n_seq_max` as in `llama_context::graph_reserve`, so that the reservation is never smaller than a real ubatch; the cells `0..n_seq_max-1` with `s_copy(i) == i`, views of the whole tensors) whose `apply()` returns false, and the `no_update` context of `init_update` returns false from `apply()`, both like `kv_cache` contexts. |
| Rationale | Plan section 8 ("the library performs the physical copy-on-write copy and the zeroing in `apply()`"; the engine needs no `s_copy` gather) and the task of M9 (reorder as verified in B4); -1 is the plan's convention for "zeroed". |
| Test | `Recurrent.NewStateIsZeroedInApply`, `Recurrent.CopyOnWriteLeavesTheOriginalUntouched`, `Recurrent.FindSlotReordersIntoAContiguousBlock`, `Recurrent.HeadHeuristicAndCopyOnWriteIntoAFreeCell`, `Recurrent.HeadHeuristicRestartsAtZero`, `Recurrent.HeadHeuristicKeepsTheHead`, `RecurrentState.SequenceReadReusesTheFreedCell`, `Recurrent.MultiSequenceTokensShareACell`, `Recurrent.UbatchesWithoutEqualSplitAreFailedPrepare`, `RecurrentContext.InitFullIsAReservation`, `RecurrentInvariants.CorruptionIsDetected` |

### S-65 Recurrent memory: ubatches are validated against the stored states (M9)

| Field | Content |
|---|---|
| Topic | `memory_recurrent::init_batch` / `init_ubatches` with malformed ubatches or positions that do not follow the stored state |
| llama.cpp | `find_slot` trusts the ubatch (`GGML_ASSERT(equal_seqs)`, ids checked against `size` only) and only logs "non-consecutive token position" when a sequence's new last position is not `pos + n_seq_tokens`; the state then mixes the recurrence of two histories. |
| babe_kv | Like `kv_cache` (S-25, S-29), every ubatch is checked before any change and violations throw `error(invalid_batch)`: positions in `[0, max_pos]`, ids in `[0, n_seq_max)` without repeats in a token, `n_tokens == n_seq_tokens * n_seqs`, every token of a sequence set with the same sequences, no sequence in two sets, `seq_id_unq` listing exactly the sequences of the ubatch, and the positions of every sequence strictly increasing beyond its stored position and across the ubatches. Gaps are allowed (llama.cpp warns only). |
| Rationale | A recurrent state only moves forward; a batch that repeats or precedes stored positions would silently fold old tokens into the state again (D5). The check also covers allocators initialised without the memory and composites. |
| Test | `Recurrent.PositionsMustFollowTheState`, `Recurrent.MalformedUbatchesAreInvalidBatch` (one hand-built ubatch per rule), `RecurrentContext.StaleContextsAreRefused` |

### S-66 Recurrent memory: sequence operations (M9)

| Field | Content |
|---|---|
| Topic | `memory_recurrent::seq_rm`, `can_seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, `seq_pos_min/max` |
| llama.cpp | B5-B9 (`src/llama-memory-recurrent.cpp:202-460`): `seq_rm` returns false for `(uint32_t) seq >= n_seq_max` (every negative id, S-07) and for a suffix cut `0 < p0 <= P < p1` through the tail at `P` (also for a shared cell; without recurrent layers only `pos = p0 - 1`), drops the tail for `p0 <= P < p1`, and returns true without a change otherwise. `seq_cp` ignores the range, releases `dst`'s state and shares `src`'s cell; ids outside `size` are a silent no-op. `seq_keep` drops every other state and unshares the cell. `seq_add` / `seq_div` move the tail position if it lies in `[p0, p1)`, for every sharer of the cell, without a check (a negative position stays in an occupied cell and breaks the `used` count; an overflow is undefined behaviour); out-of-range ids are a no-op. `seq_pos_min/max` scan the cells (-1 for unknown ids). |
| babe_kv | `seq_rm` / `can_seq_rm` follow the verified rule (the plan's older formula of section 8 is replaced, S-69) with D3 for negative ids (S-07; every negative id, not only -1, means "all sequences"); `seq >= n_seq_max` (also `>= size`) returns false without a change, as in the plan. A successful `seq_rm` counts as a mutation (contexts and views end, L1) even without an effect. The other operations throw `error(invalid_arg)` for ids outside `[0, n_seq_max)` (S-22) before any change. `seq_cp` ignores the range like llama.cpp. `seq_add` / `seq_div` on a shared tail in the range are `error(unsupported)` (plan decision, as S-21 for `kv`), a result above `max_pos` is `error(invalid_arg)` (S-28), and a result below 0 drops the state like `kv_cells::pos_add` drops a cell (the composite of M10 then stays consistent with its attention child). Nothing is ever pending: `get_can_shift()` is true, `init_update` is `no_update`, `pending_shift_is_noop()` is true. |
| Rationale | D4 for the verified rules, D3 for negative ids, D5 / plan decisions for the unchecked edge cases; errors instead of silent no-ops (S-22). |
| Test | `RecurrentSeqRm.*`, `RecurrentSeqOps.*`, `LoopbackRecurrent.DirectInProcessAndDlopenAgree` |

### S-67 Recurrent memory: state payload `babe.recurrent.1` and atomic reads (M9)

| Field | Content |
|---|---|
| Topic | `memory_recurrent::state_write` / `state_read` / `stage_state_read` / `commit_state_read` (docs/state-format.md "`recurrent`") |
| llama.cpp | B11 (`src/llama-memory-recurrent.cpp:846-1206`): `u32 cell_count`, per cell `i32 pos`, `u32 n_seq_id` (0 for a sequence state) and the ids, then `u32 s_trans` (0), `u32 n_layer` (all layers of the model), the r rows of every layer with r, then the s rows of every layer with s, each with `i32 type` and `u64 row size`; the flags are ignored (`PARTIAL_ONLY` is the full state). A sequence read clears the target first (also for `cell_count == 0`), places the cell with `find_slot` of `ubatch_reserve(cell_count, 1)` and asserts the cell layout; a whole read runs `clear(true)` and restores the cells at `0..cell_count-1`. On a failure `state_clear` empties the target and the read throws; the payload is applied while it is read. |
| babe_kv | The same layout, field by field. `state_read` stages the whole payload (reads and checks every field, simulates the placement on a copy of the metadata) before anything changes, passes the commit point and only then commits (S-44); any error leaves the memory unchanged, and a composite (the hybrid memory of M10) can stage it like a `kv_cache`. Additional checks: a sequence state holds at most one cell (`state_format`; llama.cpp asserts), a cell of a whole state needs 1..`n_seq_max` distinct ids in `[0, n_seq_max)` and no sequence may have two states (`state_format`), positions are in `[0, max_pos]`; `cell_count > size` is `no_slot`, `s_trans != 0`, another layer count or another r/s type or row size `state_mismatch`. The host envelope names memory kind `recurrent`. |
| Rationale | Fidelity of the payload (the crosscheck can read llama.cpp's layout), atomic reads as for every babe memory (S-44, S-55). |
| Test | `RecurrentState.*` (`FailedReadsLeaveTheMemoryUnchanged` also with well-formed payloads that break exactly one rule: two cells in a sequence state, a whole-state cell without a sequence, a position of `INT32_MAX`; `WholeReadEqualsAFreshMemory`) |

### S-68 M9 part A: scope of the recurrent memory and its tests (M9)

| Field | Content |
|---|---|
| Topic | What M9 part A delivers against plan 13 and 15 (row M9) |
| llama.cpp | - |
| babe_kv | Part A: `memory_recurrent` and its context, the built-in registry entry `recurrent` (memory class `recurrent`, required cap `CAP_RECURRENT`), selection through the C facade, the loopback export `babe.loopback.recurrent` (the C ABI v1 needed no change: the recurrent hooks `has_recr_layer`, `recr_cell` and `get_rs` existed since M6), the composite hook for recurrent child contexts (allocator epoch, L2), unit tests (placement, zeroing, CoW, reorder, the `seq_rm` matrix, sequence operations, L1 / L2, invariants), state tests and the loopback equivalence on the built-in, in-process ABI and `dlopen` paths. `toy_recurrent`, P-REC, G-17 (recurrent), the testkit model of the recurrent memory and the conformance targets follow in part B (S-70 to S-73). |
| Rationale | Plan 15 (M9) split into an implementation and a verification part, like M6 to M8. |
| Test | `Recurrent*`, `RecurrentState.*`, `LoopbackRecurrent.*`, `HostFacade.RecurrentSelectionAndDecode`, `RegistrySelect.RecurrentModelSelectsRecurrent` |

### S-70 Policies on the recurrent memory: prompt reuse, checkpoints, context shift, rollback (M9)

| Field | Content |
|---|---|
| Topic | `babe_kv_policies` (`can_reuse_prefix`, `can_continue_at`, `prompt_cache_reuse`, `checkpoint_store`, `context_shift`, `rollback_ubatch` / `rollback_batch`) and `engine_sim` on `memory_recurrent` (plan 10.2, section 5 "Rollback", 13.3 G-17) |
| llama.cpp | llama-server keeps the live state of a recurrent slot only if the prompt continues it (`pos_min < pos_eval` with the tail position, llama-verification.md part 3, item 10), otherwise restores the newest `PARTIAL_ONLY` checkpoint with `pos_max <= pos_next` and continues at `pos_max + 1` (item 9; for a recurrent memory the partial state is the full state, B11), otherwise re-processes the prompt. The context shift runs when `llama_memory_can_shift` is true, which it is for a recurrent memory (B9): `seq_rm(n_keep, n_keep + n_discard)` returns true without a change (the range lies before the state's position, B5) and `seq_add` moves the position; the state keeps every token it has seen. The decode rollback's `seq_rm(s, pos_min, -1)` is refused for a sequence that the failed batch continued (a suffix cut) and removes the state of one that the batch started. |
| babe_kv | The same, through the helpers of S-48 unchanged: `can_continue_at` accepts a recurrent state only at `pos_max + 1` (an identical prompt therefore needs a checkpoint, G-17); `maybe_checkpoint` stores `state_partial_only` (the full state, `pos_min == pos_max`); `restore_at_or_before(target)` restores the newest checkpoint at `c <= target - 1` and returns `c + 1` (a checkpoint of the target's own position is skipped: no token would be left to evaluate); `context_shift` returns `true` and moves only the state's position by `-n_discard` (the K-shift has nothing to rotate, `init_update` is `no_update`) and drops the sequence's checkpoints, so the next token continues the **full** history (D4; an engine that needs the discarded tokens out of the state must re-process the kept tokens); `rollback_ubatch` / `rollback_batch` return the continued sequences in `failed` (their state was written in place) and remove the started ones; the engine then calls `seq_rm(s, -1, -1)` or restores a checkpoint, and `engine_sim` reports the refused sequences (`last_rollback_refused`). No code of `babe_kv_policies` changed for M9. |
| Rationale | D4 (the server's flow); plan 5 ("`rollback_batch` reports the sequence in `failed`") and plan 10.2 (recurrent: `seq_pos_max + 1 == n_past`). |
| Test | `PoliciesRecurrent.*`, `EngineSimRecurrent.*`, `G17Recurrent.*`, `G17RecurrentCheckpoint.*`, `G17RecurrentEngine.*`, `PRec.RollbackBatchReportsTheSequence`, `Matrix/Conformance.Check/recurrent_*_C15` |

### S-71 Testkit, toy_recurrent and properties of the recurrent memory (M9)

| Field | Content |
|---|---|
| Topic | Plan 13.1 (`toy_recurrent`, shadow model, op generator, runner, shrinker, engine_sim for every variant) and 13.4 P-REC, P-ATOM and P-STATE on `recurrent` |
| llama.cpp | - (babe test infrastructure) |
| babe_kv | (1) `ref::toy_recurrent` (`ref/include/babe_kv_ref/toy_recurrent.hpp`): per layer `u = W_in rmsnorm(x)`, a causal conv over the conv state (the last `d_conv - 1` inputs, `n_embd_r = (d_conv - 1) d_inner`) and the SSM state `s = a (.) s + B c` (`n_embd_s = d_inner d_state`), `y = C s + D c`, `x += W_out y`; `forward_full` is the oracle, `decode` updates the rows of `cell(i)` through `get_r` / `get_s` token by token. Both paths run the same float operations in the same order, so decode equals `forward_full` bit for bit (S-32's 1e-5 is the checked tolerance). (2) `kv_case_config::recurrent` / `rs_size` describe a `memory_recurrent` (layers with r / s widths `3 + il` / `5 + il`); `shadow_recurrent` models it without cells: per sequence the state it holds as a group (position, sharing sequences, data), with the rules of S-07 / S-66 written out. The decode split comes from the independent `split_by_sequence` for batches with one sequence per token and from `batch_allocr` for tokens of several sequences (verified on their own, as S-61 (1)). Placement is checked by rules that hold for any placement: one cell per state, the cells of every ubatch form one block in set order (B4's reorder), `s_copy` is `-1` exactly for new states, and the rows a ubatch starts from (zeroed, copied on write, kept, moved) equal the model's state before its tokens. (3) `run_recr_case` (reached through `run_kv_case`) checks the states and their data after every op and ubatch, V1 (digest and `state_write` bytes after `failed_prepare`), V2 (a refused `seq_rm` leaves `state_write` byte-identical), V3, the `seq_rm` matrix, `check_seq_op`, `init_update` = `no_update`, state I/O through the host envelope (`state_partial_only` equals the full state), V4, and L1 / L2 with kept contexts. (4) `generate_ops` keeps a `shadow_recurrent`: shared tokens for sequences in sync (75 % with `embd_all`, which they need), `seq_rm` ranges from 0 to behind the state, context shifts that keep a prefix. (5) Oracle faults `rec_old_rm_rule` (plan 8's pre-#17009 formula), `rec_shared_in_place` (no copy-on-write) and `rec_neg_id_refused` (llama.cpp's regression instead of D3) and `load_keeps_target` are all detected and shrunk. (6) `engine_sim` needed no change; it runs on the recurrent memory in `EngineSimRecurrent.*` and `G17RecurrentEngine.*`. |
| Rationale | Plan 13.4 P-REC and 15 (M9); the model must not reuse the implementation's cell bookkeeping, so it predicts the observable state per sequence and checks the placement through invariants that llama.cpp's `find_slot` guarantees. |
| Test | `ToyRecurrent.*`, `PropRec.*`, `PropRecHarness.*`, `RecMatrix.*`, `PRec.*` |

### S-72 Conformance C-01..C-15 for the recurrent memory (M9)

| Field | Content |
|---|---|
| Topic | Plan 13.5 for `recurrent` (built-in, in-process ABI, `dlopen` loopback `babe.loopback.recurrent`), and C-14 for a memory that cannot shift |
| llama.cpp | - (babe test infrastructure) |
| babe_kv | (1) A target that takes neither the transformer nor the iSWA model but a model of two recurrent layers (r / s widths 3 / 5 and 2 / 4) is tested as `recurrent`, with one configuration (no streams). The engine of the suite folds every token into the rows of its set's cell; the probe of a sequence is its sequence state (`state_write(s)`, read without a change), because a recurrent memory cannot remove a probe token. (2) Recurrent expectations, each from plan section 8 as verified: C-02 `n-1 / n-1`; C-04 `failed_prepare` comes from a token of two sequences without `embd_all` (there is always room); C-05 checks the `seq_rm` rule of S-66 / S-07 for every range; C-06 `seq_rm` / `can_seq_rm` of an id `>= n_seq_max` return false without a change (plan 8) instead of `invalid_arg`, negative ids mean every sequence (D3); C-07 `seq_keep` drops every other state (one state used); C-08 uses `toy_recurrent` (two sequences in one equal split, single tokens, a `seq_cp` branch, re-processing instead of a prompt-cache cut; no K-shift part); C-09 / C-14 `seq_add` moves the state's position and nothing is ever pending (`no_update`, `init_batch` and `state_write` go on); C-10 damages the last payload byte (the middle of a recurrent sequence state is a row size, which fails earlier with `state_mismatch`); C-11 / C-12 count one cell per state; C-13 runs a model of one state per sequence (positions, sharing, used cells, the `seq_rm` rule, `seq_add` / `seq_div` unsupported on a shared state, equal states of sharers); C-15 per S-70. (3) C-14 for a memory that cannot shift (`kv_iswa` without `swa_full`, the open issue of M8): after the blocked `init_batch`, removing the shifted cells (`seq_rm(0, 4, -1)`) makes `init_update` succeed with a no-op shift (S-63 (3)) and the sequence continues; a second pending shift then still blocks until `clear`. |
| Rationale | Plan 13.5 (every variant on every path) and 15 (M9 "conformance"). |
| Test | `Matrix/Conformance.Check/recurrent_*`, `Matrix/Conformance.Check/kv_iswa_*_C14`, `ConformanceCoverage.SkipsAreExplainedByCapabilities`, `ConformanceTool.builtin_and_plugins` |

### S-73 G-17 for the recurrent memory and its golden state files (M9)

| Field | Content |
|---|---|
| Topic | Plan 13.3 G-17 for `recurrent` ("without checkpoint: n_past = 0 (full recomputation); with checkpoint <= 20: restore, n_past = checkpoint position + 1; result == fresh run") and the golden state file of plan 10.3 for `babe.recurrent.1` |
| llama.cpp | Item 9 / 10 of llama-verification.md part 3: a full hit on a recurrent state always needs a checkpoint; B11 for the payload. |
| babe_kv | G-17 holds as planned; the checkpoint position `c` must be at most 19 for the 21-token prompt (a checkpoint at 20 leaves no token for the logits and is skipped, `G17Recurrent.ACheckpointOfTheWholePromptCannotBeUsed`); the recomputed outputs equal a fresh run bit for bit and `forward_full` within 1e-5. The golden files `tests/data/state_v1_recurrent.bin` (whole memory: a state at 6 and one shared by two sequences, a layer without memory in the model so that `n_layer` counts every layer) and `state_v1_recurrent_seq.bin` (a `state_partial_only` sequence state without ids) come from the independent encoder `tests/data/gen_state_v1.py` (which gained `fingerprint_layers` for specs without RoPE and with r / s widths); `save_state` reproduces them byte for byte and both load. |
| Rationale | Plan 13.3 and 10.3: the format is frozen against an independent encoder. |
| Test | `G17Recurrent.*`, `G17RecurrentCheckpoint.*`, `G17RecurrentEngine.*`, `G17StateRecurrent.*`, `InspectTool.RecurrentStateFile` |

### S-74 M9 review fixes: host-side C ABI lifetimes and recurrent contract tests (M9)

| Field | Content |
|---|---|
| Topic | The host adapter of the C ABI (`cabi_memory`, `cabi_mctx`) with recurrent contexts; tests of the recurrent L1 / L2 rules, placement, ubatch validation and state reads |
| llama.cpp | - (the C ABI is babe's own; the placement rules are B4, B5, B11) |
| babe_kv | (1) When the host cannot allocate the adapter of a context that `init_batch`, `init_ubatches`, `init_update` or `init_full` of a plugin returned, the plugin's context is destroyed before the host's splitter and shift adapter it may reference, and the error propagates; the memory stays unchanged (before: the whole plugin context leaked). `init_ubatches` copies the caller's ubatches before the plugin call, so nothing can throw between the call and the hand-over. (2) L2 for kept contexts is enforced by the host for every view, as for the built-in contexts: once the host's `batch_allocr` is re-initialised or destroyed, `get_k` / `get_v`, `get_r` / `get_s` are empty and `cell` / `s_copy` are -1 without calling the plugin (the plugin's context forwards to an allocator of its own, which never ends), in addition to `apply`, `cpy_*`, the mask and `get_ubatch()` (docs/abi.md). (3) `init_full` of `memory_recurrent` rounds the reservation up like llama.cpp (S-64). (4) Tests pin rules that were stated but not checked: applying a context ends the others, views end with the allocator (also for the recurrent child of a composite), the truncation without layers ends contexts, the head heuristic both ways, `seq_rm(-1, -1, -1)` resets the head, a sequence read reuses the freed cell, every ubatch rule of S-65, the single-rule state payloads of S-67, a whole read equals a fresh memory, `s_copy` of `init_full`, the exact buffer size. |
| Rationale | Contract L2 must hold on every path (loopback equivalence, plan 11.4); no resource may leak on an exception (plan 4.x, strong guarantee). The tests were each confirmed by a mutation of the code that they kill. |
| Test | `CabiOom.ContextsOfThePluginAreNotLeaked` (every allocation of the four calls failed in turn), `CabiContext.ViewsOfAKeptContextEndWithTheAllocator`, `LoopbackRecurrent.DirectInProcessAndDlopenAgree` (step `kept after L2`), `RecurrentContext.ApplyEndsOtherContexts`, `RecurrentContext.ViewsEndWithTheAllocator`, `RecurrentContext.CompositeChildViewsEndWithTheAllocator`, `RecurrentContext.TruncationEndsContexts`, the tests named in S-07, S-64, S-65, S-67 and S-69 |

### S-75 Hybrid memory: children, split, contexts and positions (M10)

| Field | Content |
|---|---|
| Topic | `memory_hybrid` (plan section 9): children, `init_batch`, contexts, `seq_pos_min/max`, `get_can_shift`, `memory_info` |
| llama.cpp | C1: `mem_attn` is a `llama_kv_cache` over the non-recurrent layers (`kv_size = n_ctx_seq`), `mem_recr` a `llama_memory_recurrent` over the recurrent layers (`rs_size = max(1, n_seq_max)`); plain `llama_memory_hybrid` exists only for `swa_type == NONE`, any window gives `llama_memory_hybrid_iswa` (an empty base cache if every attention layer has the window); the layer filters are per architecture and may overlap (FALCON_H1: a layer with attention and SSM). C2: a single attempt, `embd_all ? split_seq : split_equal(n_ubatch, sequential = !unified)` with `unified = (mem_attn->get_n_stream() == 1)`; `prepare` of the recurrent child first, then of the attention child; the context applies the attention child, then the recurrent child. C4: `seq_pos_min = max(attn, recr)`, `seq_pos_max = min(attn, recr)`, `get_can_shift = mem_attn->get_can_shift()`. |
| babe_kv | Children `attn` (a `kv_cache` over every attention layer, `params.kv_size` cells per stream) and `recr` (a `memory_recurrent` over every recurrent layer, `params.rs_cells()` cells, so `rs_size >= n_seq_max` may enlarge it as for `recurrent`, S-69 (5)). If every attention layer is `attn_swa`, the attention child is one `kv_cache` with the spec's window (plan 4.3 rule 5, S-13) instead of an iSWA with an empty base child; attention layers that mix `attn_full` and `attn_swa` are `error(unsupported)` and the registry's `supports` refuses them (`llama_memory_hybrid_iswa`, v0.2, plan section 7). Layer kinds are exclusive, so a layer with attention and SSM cannot be described (v0.2). The split is C2 exactly (one attempt; `failed_prepare` if it cannot take the whole batch or a child cannot place it, both children unchanged, V1). Both children place the same ubatches, the recurrent child first (C2), and it also applies first (S-79). `attn()` forwards by the global layer index to the attention child, `recr()` is the recurrent child's view; both child contexts share the composite's allocator epoch (L2), and a context is refused once any child changed (L1, S-52). Positions and `get_can_shift` as C4 (with a window, `seq_pos_min` is the recurrent position because the attention child's minimum is lower). `memory_info`: name `hybrid`, format `babe.hybrid.1`, kind `hybrid`, caps of the registry entry (without `CAP_PARTIAL_SEQ_RM`: a suffix cut is refused), `swa` / `n_swa` of the attention child. |
| Rationale | D4 for C1, C2 and C4; plan 4.3 / section 9 for a pure-SWA attention part (as S-13 for `kv`); the scope of v0.1 (plan 15). |
| Test | `Hybrid.BuildsAnAttentionAndARecurrentChild`, `Hybrid.OnlyForHybridModels`, `Hybrid.PureSwaAttentionGetsTheWindow`, `Hybrid.SplitFollowsLlamaCpp`, `Hybrid.ContextForwardsByLayer`, `Hybrid.BothChildrenGetTheSameUbatches`, `Hybrid.FailedPrepareChangesNeitherChild`, `Hybrid.InitFullAndInitUpdate`, `Hybrid.PositionsAndShiftFollowC4`, `HybridContext.*`, `RegistrySelect.HybridModelSelectsHybrid`, `RegistrySelect.MissingBuiltinsAreUnsupported` |

### S-76 Hybrid `seq_rm`: the recurrent child decides first, for every id (M10)

| Field | Content |
|---|---|
| Topic | `memory_hybrid::can_seq_rm` / `seq_rm` for every class of sequence id (open issue (i) of M8 / M9) and `seq_rm(-1, ...)` through the composite (open issue (iii), D3) |
| llama.cpp | C3 (`src/llama-memory-hybrid.cpp:146-153`): `if (!mem_recr->seq_rm(seq, p0, p1)) return false; return mem_attn->seq_rm(seq, p0, p1);`. The recurrent child returns false for every `(uint32_t) seq >= n_seq_max`, i.e. every negative id and every id `>= n_seq_max` (S-07), so the attention child, which asserts on `seq < -1` and on ids outside its streams, is never asked for them. |
| babe_kv | The composite's default (ask every child) is replaced by C3's order: `can_seq_rm` asks the recurrent child first and returns false without asking the attention child; `seq_rm` changes nothing unless the dry run of both children is true, then removes in the recurrent child, then in the attention child. Nothing is thrown for any id where the recurrent child decides (the attention child alone throws `invalid_arg` for `-2` or `seq >= n_seq_max`, S-22). Per id class: **`seq >= n_seq_max`**: false, no change (C3). **`seq < 0`** (any negative id): the recurrent rule of D3 (S-07): an empty range (`p0 == p1`) is true without a change, the whole range `[0, inf)` empties both children (the attention child is called with `-1`), every other range is false and changes nothing. **`0 <= seq < n_seq_max`**: the recurrent rule (S-66): a suffix cut through the state (`0 < p0 <= P < p1`) is false (the plan's example `seq_rm(0, 9, -1)` after 60 tokens: false, both children byte-identical); `p0 <= P < p1` with `p0 == 0` drops the state and the attention child removes the same range (the sequence is empty in both); a range behind the state changes nothing; a prefix or middle range (`p1 <= P`) leaves the state and its position and is removed from the attention child only (the context shift of #17009), so H1 holds after every accepted `seq_rm`. |
| Rationale | C3 / D4, D3 through the composite, and V2 / V3 without an exception from a child that llama.cpp never asks. |
| Test | `HybridSeqRm.Matrix` (every id class, prefix, middle, suffix and inverted ranges, V2 byte-identical refusals, V3), `HybridSeqRm.NineAfterSixtyTokensIsRefused`, `HybridSeqRm.MinusOneIsAllOrNothingThroughTheComposite`, `HybridSeqRm.RefusalDoesNotReachTheAttentionChild`, `LoopbackHybrid.DirectInProcessAndDlopenAgree`, `HostFacade.HybridSelectionAndDecode`, `test_hybrid.py::test_seq_rm_follows_the_recurrent_part` |

### S-77 Hybrid `seq_cp`, `seq_keep`, `seq_add`, `seq_div` keep H1 (M10)

| Field | Content |
|---|---|
| Topic | The other sequence operations of `memory_hybrid` and the invariant H1 (`seq_pos_max(attn) == seq_pos_max(recr)` for every sequence); open issue (ii) (`seq_cp` with a partial range) |
| llama.cpp | `src/llama-memory-hybrid.cpp:155-173`: attention child first, then recurrent child, without a check. `seq_cp`: the attention child copies `[p0, p1)` of `src` (babe: after removing that range from `dst`, S-19), the recurrent child ignores the range and shares the whole state (B6), so a partial range gives `dst` two different histories. `seq_keep`: the attention cache acts on the stream of the sequence only (part 1, 3.11), the recurrent child drops every other state (B7), so a non-unified cache keeps the other sequences without a state. `seq_add` / `seq_div`: both children move the positions in the range; a move that lands below kept positions (`seq_add(0, 50, 60, -20)` after 60 tokens: attention ends at 49, the state at 39) or a middle range moved past the state leaves different last positions. |
| babe_kv | `validate_seq_op` / `check_seq_op` run the children's checks first (S-52) and then the hybrid rules, all before any change (`error(unsupported)`): (1) `seq_cp` with `src != dst` needs a normalised range that covers every attention position of `src` **and** of `dst` (`p0 <= seq_pos_min`, `p1 > seq_pos_max` of each non-empty one), so `dst` becomes an exact copy of `src` in both children; `(-1, -1)`, what llama-server uses, always passes. Decision for issue (ii): refuse instead of copying the attention part whole, because widening the caller's range would silently copy positions the caller excluded, unlike both `kv` and llama.cpp. Across streams the attention child's own rule (S-20) refuses first. (2) `seq_keep` in a memory with several streams also removes the other sequences from the attention child (`seq_rm(t, -1, -1)`), as the recurrent child drops their states (D5: an evident H1 bug of llama.cpp); unified caches are unchanged. These removals cannot fail after the children changed, because `kv_cache::seq_rm` does not allocate (S-87). (3) `seq_add` / `seq_div` are refused if the attention child would end the sequence at another position than the recurrent state (computed from the attention cells: every position in `[p0, p1)` moved, a negative one dropped). The server's context shift (`seq_rm(n_keep, n_keep + n_discard)`, then `seq_add(n_keep + n_discard, inf, -n_discard)`) passes, and so does every operation without an effect (`shift == 0`, `d == 1`, an empty range). |
| Rationale | Plan section 9 (H1 after every public operation, V4) and P-ATOM; D5 for `seq_keep`. |
| Test | `HybridSeqOps.SeqCpNeedsTheWholeSequence`, `HybridSeqOps.SeqKeepDropsTheOtherSequencesInEveryStream`, `HybridSeqOps.ShiftsKeepH1`, `HybridSeqOps.RefusalsChangeNeitherChild`, `Hybrid.H1IsAnInvariant`, `OomHybrid.SequenceOperationsAreAtomic` (S-87) |

### S-78 Hybrid state: sections, checkpoints and the atomic restore (M10)

| Field | Content |
|---|---|
| Topic | `memory_hybrid::state_write` / `state_read` (payload `babe.hybrid.1`, docs/state-format.md "`hybrid`") |
| llama.cpp | C5 (`src/llama-memory-hybrid.cpp:193-209`): write = attention child, then recurrent child, with the same flags; with `PARTIAL_ONLY` the attention cache without a window writes nothing (A6), so a checkpoint is the recurrent state. Read = attention child (nothing for `PARTIAL_ONLY`), then recurrent child; if the recurrent read throws, `mem_attn->state_clear(seq)` empties the attention part and the error propagates. Nothing trims the attention part after a checkpoint read; the server calls `seq_rm(slot, p0, -1)` afterwards. `llama_memory_hybrid_iswa` (D) writes the SWA child and the recurrent state for `PARTIAL_ONLY`. |
| babe_kv | Composite payload (S-55) with the sections `attn` (tag 1) and `recr` (tag 2), in llama.cpp's order. `state_all` writes both; `state_partial_only` writes the recurrent section, and also the attention section if the attention child has a window (like the SWA child of `llama_memory_hybrid_iswa`, a checkpoint then holds the window). Reading stages every section, passes the commit point once and commits (S-55): any error, also a damaged second section or a refused commit point, leaves **both children unchanged** (llama.cpp and the plan's "both children are cleared for `seq`" empty them). A `state_partial_only` read restores the recurrent state at `p_ckpt` and, in the same call, truncates the attention child behind it (`seq_rm(seq, p_ckpt + 1, -1)`; `p_ckpt = -1` empties the sequence; with `seq = -1` every sequence behind its own position), so H1 holds at once (deliberate extension, plan section 9; `checkpoint_store` needs only this call). Before the commit point the hybrid checks H1 for the result and fails with `state_mismatch`, changing nothing, if a sequence would end at different positions: the attention child must hold the sequence up to `p_ckpt` (S-63) and must hold position `p_ckpt` itself (after a middle `seq_rm` it would end below the state), and the sections of a whole or sequence state must agree (in both directions: an attention section that ends behind or before the recurrent section). The truncation after the commit cannot fail: it was checked at stage time and `kv_cache::seq_rm` does not allocate (S-87). The host envelope names memory kind `hybrid`. |
| Rationale | Plan section 9 ("reading is atomic", H1 holds again immediately) and S-44 / S-55 (failed reads change nothing); the windowed checkpoint keeps a pure-SWA attention part usable after a restore, as in llama.cpp's hybrid iSWA. |
| Test | `HybridState.SectionsAreTheChildPayloads`, `HybridState.WindowedAttentionIsPartOfTheCheckpoint`, `HybridState.RoundtripsOfTheWholeMemoryAndOfSequences`, `HybridState.PartialReadRestoresTheRecurrentStateAndTruncatesTheAttention`, `HybridState.PartialReadNeedsTheAttentionChildAtTheRestoredPosition`, `HybridState.EveryFailedReadLeavesBothChildrenUnchanged` (truncation at every byte of whole, sequence and partial states, a refused commit point, a damaged second section, wrong tags and counts), `HybridState.SectionsThatDisagreeAreRefused` (sections spliced from two memories, both directions), `OomHybrid.StateReadsAreAtomic`, `HybridState.EnvelopeNamesTheHybridMemory`, `LoopbackHybrid.StatesMoveBetweenAllPaths`, `test_hybrid.py::test_checkpoint_restore_truncates_the_attention_part` |

### S-79 Hybrid batch order, an atomic composite apply and pending shifts (M10)

| Field | Content |
|---|---|
| Topic | The order in which the children of `memory_hybrid` prepare and apply a ubatch, a child `apply()` that fails after another child applied (open issue (v) of M8), and `composable_i::pending_shift_is_noop` of the children (open issue (iv)) |
| llama.cpp | C2: `prepare` of the recurrent child, then of the attention child; `llama_memory_hybrid_context::apply` applies the attention child, then the recurrent child; an allocation failure inside the second one propagates as an exception after the first one applied. `llama_kv_cache_iswa_context::apply` applies the base child, then the SWA child, likewise. |
| babe_kv | `composite_memory` has a batch order (`set_batch_order`, `batch_order()`; default: child order) for `init_ubatches` and `apply()`; state sections and sequence operations keep the child order. The hybrid uses recurrent first for both (C2). (v) **Made atomic (M10 review).** `composite_context::apply()` first lets every child reserve what its `apply()` of the current ubatch allocates (`composable_i::prepare_apply(ctx)`, the counterpart of `prepare_seq_op`, in the batch order) and only then applies the children: `kv_cache` reserves the index nodes of the ubatch's cells and its eviction bookkeeping (`kv_cache::reserve_ubatch`), `memory_recurrent` plans the whole slot on a copy of its metadata (the cells after `find_slot`, the slot, the scratch rows of the moved states and the views of the context; `memory_recurrent::plan_ubatch`); a prepared `apply()` of these children does not allocate (`OomContexts.ApplyAfterPrepareApplyDoesNotAllocate`). A failed allocation therefore changes no child of `kv_iswa` or `memory_hybrid`: every invariant (H1 included) holds and the same context applies on a retry; `kv_cache_context::next()` no longer allocates either, so the children of a composite context cannot fall out of lockstep. **Remaining exception:** a child whose memory does not implement the hook (the default prepares nothing and returns `true`: the C ABI adapter, i.e. a plugin child of a composite, which v0.1's built-in composites never have) can still fail in `apply()` after another child applied; that child stays unchanged, the children that applied stay applied, and the composite context is broken and refuses every further `apply()` (S-52, `Composite.ChildApplyFailureBreaksTheContext`); the batch order decides which children can be affected (`Composite.BatchOrderDecidesWhichChildAppliesFirst`). A preparation that fails changes no child (`Composite.FailedPreparationChangesNoChild`). Before the M10 review the hybrid applied the recurrent child first and accepted that a failure of the attention child after it broke H1 for the ubatch's sequences; the iSWA could leave its base child applied and its SWA child not, which `check_invariants` cannot notice (S-88). (iv) **No change needed.** The C ABI adapter answers `pending_shift_is_noop() == false` (unknown), but a hybrid's children are always built in (plugin children of composites are v0.2): the recurrent child answers true (nothing is ever pending), the attention child exactly; a hybrid exported through the C ABI (`babe.loopback.hybrid`) is never a child itself. Moreover the hybrid's `get_can_shift()` is the attention child's, which is true for every v0.1 spec (`n_pos_per_token == 1`), so the composite's path for a memory that cannot shift (S-53, S-63) is never taken; a pending shift of the attention child blocks `init_batch` and `state_write` until `init_update(fn).apply()` (V5). |
| Rationale | C2 for the prepare order; issue (v): V2 / plan section 7 ("no half-modified state") also when memory runs out, at the cost of reserving before applying what the apply allocated anyway (no extra work on the hot path); issue (iv): the default only matters for plugin children. |
| Test | `OomHybrid.FailedApplyChangesNothingAndCanBeRetried`, `OomIswa.FailedApplyChangesNothingAndCanBeRetried` (every allocation of every ubatch's `apply()` failed in turn: memory unchanged, invariants hold, the retry and the rest of the batch end where a run without a failure ends), `OomContexts.ApplyAfterPrepareApplyDoesNotAllocate`, `Composite.FailedPreparationChangesNoChild`, `Composite.BatchOrderDecidesWhichChildAppliesFirst`, `Composite.ChildApplyFailureBreaksTheContext`, `Hybrid.BuildsAnAttentionAndARecurrentChild` (order), `HybridContext.ApplyIsInLockstep`, `Hybrid.PendingShiftIsTheAttentionChilds`, `HybridSeqOps.ShiftsKeepH1` (V5) |

### S-80 M10 part A: scope of the hybrid memory and its tests (M10)

| Field | Content |
|---|---|
| Topic | What M10 part A delivers against plan 13 and 15 (row M10) |
| llama.cpp | - |
| babe_kv | Part A: `memory_hybrid` (S-75 to S-79) on `composite_memory` (new: the batch order and `staged_seq_pos_max`), the built-in registry entry `hybrid` (memory class `hybrid`, required caps `CAP_ATTN_FULL \| CAP_RECURRENT`, plus `CAP_ATTN_SWA` with a window), selection through the C facade, the loopback export `babe.loopback.hybrid` (the C ABI v1 needed no change: a context sets the attention and the recurrent hooks together, docs/abi.md), unit tests (construction and sizes, split, forwarding, the `seq_rm` matrix with every id class, the other sequence operations and H1, L1 / L2, invariants, the batch order), state tests (layout, roundtrips, the atomic checkpoint restore, failed reads at every byte, envelope), the loopback equivalence on the built-in, in-process ABI and `dlopen` paths, the C facade, Python and `babe-kv-inspect`. `toy_hybrid`, G-15, P-HYB (with `seq_rm(-1, ...)` through the composite as a property, open issue (iii); part A covers it in `HybridSeqRm.*`), G-17 (hybrid) and its golden state files, the testkit model of the hybrid memory, the policies on it and the conformance targets follow in part B (S-82 to S-86). |
| Rationale | Plan 15 (M10) split into an implementation and a verification part, like M6 to M9. |
| Test | `Hybrid*`, `HybridState.*`, `LoopbackHybrid.*`, `HostFacade.HybridSelectionAndDecode`, `RegistrySelect.HybridModelSelectsHybrid`, `InspectTool.HybridSelection`, `test_hybrid.py` |

### S-82 The attention child of a hybrid memory keeps each sequence's last position (M10)

| Field | Content |
|---|---|
| Topic | The SWA reuse of `kv_cache::find_slot` in the attention child of `memory_hybrid` (a pure-SWA attention part, plan section 9) and the invariant H1 |
| llama.cpp | `llama_kv_cache::find_slot` reuses a cell that is masked for the next token of each of its sequences (`is_masked_swa(pos, seq_pos_max + 1)`, llama-verification.md part 1, 3.2). With a standard or symmetric window below 2, or at every chunk boundary of a chunked window, even the last cell of a sequence is masked for its next token, so another sequence's placement can take every cell of it. In `llama_memory_hybrid_iswa` the hybrid's `seq_pos_max` (the minimum of the parts, C4) is then -1 while the recurrent state is still at `P`. |
| babe_kv | `kv_cache::set_keep_last_position(true)` excludes from the SWA reuse every cell that holds the last position of one of its sequences; `memory_hybrid` sets it for its attention child (a `kv_cache` alone and `kv_cache_iswa` keep llama.cpp's rule). The kept cell is masked for the next token anyway, so the attention computes the same; it costs at most one cell per sequence, and the I7 purge removes it once the next token of the sequence is placed. Both parts therefore end every sequence at the same position after every decode (H1), also for degenerate windows and chunked windows. The testkit model applies the same rule (`shadow_kv::set_keep_last`). |
| Rationale | H1 after every public operation (plan section 9, V4); D5: an evident inconsistency between the two parts (found by P-HYB: a window of 1 let one sequence's placement take the only cell of another). |
| Test | `Hybrid.TheWindowNeverTakesASequencesLastPosition` (chunked window at a boundary, window of 1; the plain `kv_cache` still reuses the cell), `PropHyb.WindowedAttentionPart`, `PropHyb.ModelBased` |

### S-83 Policies on the hybrid memory: prompt reuse, checkpoints, context shift, rollback (M10)

| Field | Content |
|---|---|
| Topic | `babe_kv_policies` (`can_reuse_prefix`, `can_continue_at`, `prompt_cache_reuse`, `checkpoint_store`, `context_shift`, `rollback_ubatch` / `rollback_batch`) and `engine_sim` on `memory_hybrid` (plan 10.2, section 9, 13.3 G-15 / G-17) |
| llama.cpp | llama-server treats a hybrid memory like a recurrent one for the prompt cache (`pos_min < pos_eval` with the composite's `seq_pos_min`, which is the state's position; part 3, items 9 and 10), restores the newest `PARTIAL_ONLY` checkpoint (the recurrent part, C5) and then calls `seq_rm(slot, pos_next, -1)` on the attention part; `llama_memory_can_shift` is the attention part's (C4), so the context shift removes `[n_keep, n_keep + n_discard)` from the attention part (the recurrent part returns true without a change, B5) and moves both. |
| babe_kv | The same through the helpers of S-48 unchanged (the memory kind `hybrid` is a recurrent kind for `can_continue_at`): an identical prompt needs a checkpoint (G-17); `maybe_checkpoint` stores `state_partial_only` (the recurrent section, and the window of a pure-SWA attention part) and `restore_at_or_before` reads it in one call that truncates the attention part behind the restored position (S-78), so the engine continues at `c + 1` with H1 (G-15: a checkpoint at 8 restores 9); `context_shift` shifts the attention part with the K-shift and moves the state's position, the state keeps every token (D4, as `recurrent`, S-70); `rollback_ubatch` / `rollback_batch` report the continued sequences (the recurrent part refuses the cut, so the attention part keeps the batch as well, H1) and remove the started ones from both parts. No code of `babe_kv_policies` or `engine_sim` changed for M10; `engine_sim` needs a `shift_fn` for the attention layers. |
| Rationale | D4 (the server's flow), plan 10.2 (hybrid: `seq_pos_max + 1 == n_past`) and section 9 (`checkpoint_store` calls only the atomic read). |
| Test | `PoliciesHybrid.*`, `EngineSimHybrid.*`, `G15Hybrid.*`, `G17Hybrid.*`, `G17HybridCheckpoint.*`, `G17HybridEngine.*`, `Matrix/Conformance.Check/hybrid_*_C15` |

### S-84 Conformance C-01..C-15 for the hybrid memory (M10)

| Field | Content |
|---|---|
| Topic | Plan 13.5 for `hybrid` (built-in, in-process ABI, `dlopen` loopback `babe.loopback.hybrid`) |
| llama.cpp | - (babe test infrastructure) |
| babe_kv | (1) A target that takes none of the attention, iSWA and recurrent models but the hybrid model (attn_full with 2 KV heads of 8, recurrent 3 / 5, attn_full, recurrent 2 / 4, RoPE) is tested as `hybrid`, in both stream layouts. The suite's engine writes the K/V rows of the attention layers and folds the states of the recurrent layers; the probe of a sequence is its sequence state (`state_write(s)`: its attention cells with their rows and its state), because the probe token cannot be removed (the recurrent part refuses the cut). (2) Hybrid expectations: C-02 `n-1 / n-1`; C-04 `failed_prepare` from a full attention part; C-05 the recurrent rule decides (S-76) and the composite positions are the state's; C-06 `seq_rm` of an id `>= n_seq_max` is false without a change; C-07 `seq_keep` drops the other sequences from both parts in every stream (S-77); C-11 / C-12 count one attention cell per token plus one state per sequence; C-08 uses `toy_hybrid` (two sequences in one equal split, single tokens, a `seq_cp` branch, a checkpoint restore that truncates the attention part, re-processing instead of a prompt-cache cut, the built-in K-shift of the whole sequence); C-09 / C-14 `seq_add` moves the attention part and the state (a pending K-shift blocks `init_batch` and `state_write` until `init_update`), bounded ranges leave the state outside them, so `pos_min` is the state's position; C-13 runs a model of the attention cells and one state per sequence with the hybrid rules (refused suffix cuts, attention-only removals, partial `seq_cp` and `seq_add` / `seq_div` refused for H1, context shifts); C-15 per S-83, with `toy_hybrid::forward_shifted` as the oracle after the context shift. |
| Rationale | Plan 13.5 (every variant on every path) and 15 (M10 "conformance"). |
| Test | `Matrix/Conformance.Check/hybrid_*`, `ConformanceCoverage.SkipsAreExplainedByCapabilities`, `ConformanceTool.builtin_and_plugins` |

### S-85 Testkit, toy_hybrid and the properties of the hybrid memory (M10)

| Field | Content |
|---|---|
| Topic | Plan 13.1 (`toy_hybrid`, shadow model, op generator, runner, shrinker, `engine_sim`) and 13.4 P-HYB, P-ATOM and P-STATE on `hybrid`, the S-07 row through the composite |
| llama.cpp | - (babe test infrastructure) |
| babe_kv | (1) `ref::toy_hybrid` (`ref/include/babe_kv_ref/toy_hybrid.hpp`) takes its attention layers from a `toy_transformer` and its recurrent layers from a `toy_recurrent` (their per-token pieces, through a friend declaration), sharing the residual stream; `forward_full` is the cache-free oracle (layer by layer over all tokens), `forward_shifted` an independent token-by-token reference of the server's context shift, `decode` drives a `memory_i` through `attn()` and `recr()`. (2) `kv_case_config::hybrid` describes a `memory_hybrid` whose even layers are attention layers (with the spec's window if `swa != none`) and whose odd layers are recurrent; `shadow_hybrid` is built from `shadow_kv` (attention child, with S-82) and `shadow_recurrent` (recurrent child) plus the hybrid rules written as plain code (C3, C4, S-77, S-78). (3) `run_hybr_case` (reached through `run_kv_case`) compares the attention child cell by cell (state, data, the mask of layer 0) and the recurrent child state by state (presence, position, sharing, data, the block and `s_copy` of every ubatch), checks H1 on the memory after every operation and every applied ubatch (also right after a partial restore), `seq_rm` in C3's order with byte-identical refusals that never reach the attention child, the dry runs of the composite and both children, V1, V5, the K-shift callbacks, the state I/O and L1 / L2. (4) `generate_ops` keeps a `shadow_hybrid`: ranges around the attention child's positions (suffix cuts, prefix and middle ranges), mostly partial checkpoints; `random_config` draws hybrid cases with `config_space::pct_hybrid`. (5) Oracle faults `hyb_one_sided_rm`, `hyb_keep_one_stream` (llama.cpp's `seq_keep`), `hyb_cp_partial` and `hyb_no_truncate` are all detected and shrunk. (6) The properties assert that the risky cases occur often (refused suffix cuts, attention-only removals, copy-on-write of shared states, full attention parts, H1 refusals, partial restores that truncate the attention part, `seq_keep` across streams). |
| Rationale | Plan 13.4 P-HYB ("H1 after every operation, including partial restore; rejection leaves both parts unchanged; toy_hybrid == forward_full") and 15 (M10). |
| Test | `ToyHybrid.*`, `PropHyb.*`, `PropHybHarness.*` |

### S-86 G-15 and G-17 for the hybrid memory and its golden state files (M10)

| Field | Content |
|---|---|
| Topic | Plan 13.3 G-15 ("hybrid (2 attn + 2 recr layers), 60 tokens: `seq_rm(0,9,-1)` == false, both parts byte-identical; `kv` returns true; `seq_rm(0,-1,-1)` == true; with checkpoint at pos 8: `restore_at_or_before(0, 9)` = 9, `check_invariants` ok (H1), decode == `forward_full`"), the hybrid row of G-17 and the golden state files of `babe.hybrid.1` |
| llama.cpp | C3 (the recurrent part refuses the suffix cut), C5 and part 3, items 9 / 10 (a full hit on a hybrid state needs a checkpoint). |
| babe_kv | G-15 holds as planned: "`kv` returns true" is checked on a `kv_cache` over the same attention layers (the attention part alone), "both parts byte-identical" on the `state_write` bytes of each child and the composite digest; after the restore the attention part holds 0..8 and the state is at 8; the decode of the same and of another continuation equals `forward_full` (1e-5). G-17 holds as for `recurrent` (S-73): without a checkpoint `n_past = 0`, with a checkpoint at `c <= 19` `n_past = c + 1` and the attention part is truncated behind `c` in the same call; the outputs equal a fresh run and `forward_full` within 1e-5. The golden files `tests/data/state_v1_hybrid.bin` (whole memory: the attention section with a run of sequence 0 and the cells shared by sequences 1 and 2, the recurrent section with `n_layer` 4) and `state_v1_hybrid_partial.bin` (a checkpoint: the recurrent section of sequence 1 only) come from the independent encoder `tests/data/gen_state_v1.py`; `save_state` reproduces them byte for byte, both load, and the partial file restores into a longer sequence (truncating its attention part) but not into a shorter one. |
| Rationale | Plan 13.3 and 10.3: the board statement and the frozen format. |
| Test | `G15Hybrid.*`, `G17Hybrid.*`, `G17HybridCheckpoint.*`, `G17HybridEngine.*`, `G17StateHybrid.*`, `InspectTool.HybridStateFile`, `test_hybrid.py::test_g15_through_the_facade` |

### S-87 Allocation failures leave the memory unchanged (M10 review)

| Field | Content |
|---|---|
| Topic | V2 ("a `seq_*` that throws leaves the state unchanged") and the atomic `apply()`, `init_batch` and `state_read` when an allocation fails (`std::bad_alloc`) inside `kv_cache`, the composites and `batch_allocr` |
| llama.cpp | - (llama.cpp does not recover from a failed allocation in its cell bookkeeping; babe's contract V2 / plan 4.x) |
| babe_kv | Found by injecting a failure at every allocation of every operation (review M10): `kv_cells::seq_rm(s, p0, p1)` built a list of the cells, so `memory_hybrid::seq_keep` across streams and the truncation of a checkpoint restore could fail after the recurrent child changed (H1 broken; the commit's catch block called it unreachable); `kv_cache::apply_ubatch` set a position and then failed to insert the sequence (I1 / I3, not repairable by `seq_rm`); `seq_cp`, `seq_add` and `seq_div` failed half-way (I3, H1), and through `kv_iswa` the second child could fail after the first one changed; the undo of the dry run in `prepare()` copied a stream snapshot back, which allocates when the dry run freed index nodes (SWA reuse of another sequence's cells); `batch_allocr::impl::split_reset()` is `noexcept` but resized its flags, so a larger batch could terminate the process. Now: (1) `kv_cells` removals only erase index nodes (`seq_rm` of a range iterates and erases in place), `pos_add` / `pos_div` re-key their nodes in place (node handles; a merged sequence keeps its mark, S-24), so none of them allocates; `pos_set` / `seq_add` insert first and change the cell afterwards (unchanged if they throw) and can take their node from a `node_pool` reserved in advance (`kv_cells::reserve`). (2) `kv_cache::apply_ubatch` reserves the nodes of the ubatch before its first change (`reserve_ubatch`; a context can reserve in advance, `prepare_apply`, S-79): a failed `apply()` leaves the cache unchanged and the same context applies on a retry. `prepare()` undoes its dry run without allocating: its undo log holds the earlier state of every cell a placement changes (the slot cells and, after SWA reuse, the cells of the I7 purge) and the stream flags (`has_shift`, merge marks), and reserves the index nodes of those states before each placement (`kv_cells::cell_get` / `restore_cell` / `flags_set`); the last ubatch is only searched, not placed (since the second M10 review; before, a slot that reused an occupied cell snapshotted and restored the whole stream, design.md "Dry run"). `seq_cp`, `seq_add` and `seq_div` compute a plan first (the cells, the nodes, or the new cells of the dst stream built aside and moved in); `validate_op` does not allocate. (3) `composable_i::prepare_seq_op(op)` (default: nothing) lets a composite allocate the plans of every child before the first child changes (`kv_cache` keeps the plan for exactly that operation on exactly that state, generation-checked), so a sequence operation of `kv_iswa` or `memory_hybrid` is atomic across its children; the trims of a checkpoint restore and the extra removals of the hybrid `seq_keep` cannot fail. (4) `batch_allocr::init` sizes the flags and `split_reset()` only clears them. The exception that reaches the caller stays `std::bad_alloc` (the C ABI maps it to `E_OOM`, plan 11). (5) Composite `apply()` (second M10 review): every child reserves before the first child applies (`composable_i::prepare_apply`), so a ubatch is applied by all children or by none (S-79). Deliberately not atomic: a K-shift whose allocation fails between two layers keeps the layers it rotated and resumes with the others (S-47, `OomHybrid.FailedShiftIsResumed`); a composite `apply()` with a child that cannot prepare (a C ABI plugin child) can still break the context (S-79). |
| Rationale | V2, the strong guarantee of every public operation (plan 4.x), H1 after every operation (plan section 9) and S-78 ("any error ... leaves both children unchanged"), also for errors that are allocation failures. The cost is one plan object per sequence operation and a pool of the nodes a ubatch inserts anyway. |
| Test | `OomKvCache.*`, `OomHybrid.*`, `OomIswa.*`, `OomContexts.*`, `OomBatchAllocr.InitOfALargerBatchReportsTheFailure`, `KvCachePrepare.DryRunRestoresEveryCellAndFlagExactly`, `KvCells.RestoreCellPutsBackEveryCellWithoutAllocating` (every allocation of the operation failed in turn; the memory must be unchanged with every invariant intact), `KvCacheSeqOps.PreparedOperationIsOnlyUsedUnchanged`, `CabiOom.ContextsOfThePluginAreNotLeaked` (shares the injection, `tests/support/alloc_failure.hpp`) |

### S-88 `kv_iswa`: the children need not agree on a sequence's last position (M10 review)

| Field | Content |
|---|---|
| Topic | A cross-child invariant for `kv_cache_iswa::check_invariants` ("equal `seq_pos_max` on the base and the SWA child where both hold the sequence"), proposed by the second M10 review |
| llama.cpp | `llama_kv_cache_iswa` has no such check; each child only asserts its own state. Its `seq_add` / `seq_div` shift whatever cells each child holds in the range, and its `state_read` with `PARTIAL_ONLY` reads the SWA child alone. |
| babe_kv | **Not an invariant, so not checked.** The SWA child holds a suffix of the base child's cells, but two legal operation sequences separate the last positions: (a) a `seq_add` on a range that only the base child still holds (e.g. `seq_add(0, 0, 5, 100)` after the window moved past position 4) moves base cells behind the SWA child's last position (base 104, SWA 19); (b) a checkpoint restore (S-55) after the checkpoint's last position was removed (`seq_rm(0, 11, 12)` behind a checkpoint at 11): the base child still holds the sequence beyond 11, so the restore is accepted, and its truncation leaves the base at 10 while the SWA child holds 11. In both cases every operation that follows stays defined: the composite reports the SWA child's positions (S-54), batches continue behind both children (S-29, S-58). The atomicity of `apply()` that the check was meant to guard is now guaranteed directly (S-79), and `kv_cache_iswa::check_invariants` stays the composite's (every child's invariants). |
| Rationale | V4 only holds for true invariants; a check that legal operations violate would turn valid states into `error(internal)`. |
| Test | `KvIswa.ChildrenNeedNotAgreeOnTheLastPosition`, `OomIswa.FailedApplyChangesNothingAndCanBeRetried` |

## Corrected plan expectations

### S-16 Batch validation rules of plan 4.4 (M2)

| Field | Content |
|---|---|
| Topic | Plan 4.4, "Validation in `init`" |
| llama.cpp | Verified rules (llama-verification.md part 2, E1). |
| babe_kv | Corrected list: (1) seq ids in `[0, n_seq_max)`; (2) the first position of a sequence must be `mem.seq_pos_max(s) + 1` **only if the memory holds the sequence** (`X >= 0`), an empty sequence may start anywhere; (3) positions per sequence are gap-free and strictly increasing in batch order (duplicates rejected, S-09); (4) **coupled sequences** (a token carries `{s0, s1, …}`) must have identical `seq_pos_min`/`seq_pos_max` in the memory; (5) non-unified: one sequence per token (babe, S-09); (6) `n_pos_per_token > 1` is rejected by `memory_params::validate` (`error(unsupported)`), the batch has one position per token. The plan's text ("the first position is always `seq_pos_max + 1`") would forbid starting a sequence at a position > 0, which llama.cpp allows. |
| Test | `BatchAllocrValidation.EmptySequenceMayStartAnywhere`, `BatchAllocrValidation.CoupledSequencesMustNotHaveDiverged` |

### S-17 `kv_size_from_n_ctx` pads like llama.cpp (M2)

| Field | Content |
|---|---|
| Topic | `policies::kv_size_from_n_ctx(n_ctx, n_seq_max, unified, pad = 256)` |
| llama.cpp | `src/llama-context.cpp:395-410`: `n_ctx = GGML_PAD(n_ctx, 256)`; unified `n_ctx_seq = n_ctx`, otherwise `n_ctx_seq = GGML_PAD(n_ctx / n_seq_max, 256)` (llama-verification.md part 1, 3.8; part 3, 15). |
| babe_kv | Plan 10.2 had `unified ? n_ctx : n_ctx / n_seq_max`. The helper now takes a `pad` parameter with llama.cpp's 256 as the default (`policies::llama_n_ctx_pad`); `pad = 1` gives the plan formula. Board values (`n_ctx` 4096/8192, 1 or 2 sequences) are identical for both; e.g. `(4096, 3, false)` gives 1536 with the default and 1365 with `pad = 1`. A result of 0 cells is `error(invalid_arg)` (llama.cpp throws as well). |
| Test | `KvSizeFromNCtx.*` |

### S-27 Verified corrections of plan 6.1 / 6.2 (M3)

| Field | Content |
|---|---|
| Topic | Plan statements on `kv_cells` / `kv_cache` that verification against `32da68d` showed to be wrong (D4) |
| llama.cpp | llama-verification.md part 1, sections 2 and 3 |
| babe_kv | (1) **SWA reuse of shared cells:** a cell with several sequences is reusable when it is SWA-masked for **every** owner (each with its own `seq_pos_max + 1`); the I7 purge then runs for all owners. The plan's "known limitation" (shared cells are never reused) is dropped. (2) **`seq_div` does not move the head**; only `seq_add` resets it (first freed cell, else 0), and only after the early returns for `shift == 0` and `p0 == p1`. (3) **`get_can_shift() = (n_pos_per_token == 1)`**, no RoPE requirement. (4) **`init_batch` split:** `n_stream == 1` → `split_simple`; otherwise `split_seq` with `embd_all`, else `split_equal(n_ubatch, true)`. (5) The reserved `cell_ext` has the fields `x, y, tok` (12 bytes). (6) `GGML_KQ_MASK_PAD` no longer exists; the mask has no padding rows and `row_stride` is chosen by the caller. (7) `prepare()` side-effect free is a babe deviation, not llama.cpp behaviour (S-18). |
| Test | `KvCacheUnified.SwaReusesSharedCellsMaskedForEveryOwner`, `KvCacheUnified.SwaSharedCellNotMaskedForOneOwnerIsKept`, `KvCacheSeqDiv.ShiftSignAndHeadUntouched`, `KvCacheSeqAdd.ShiftAndHeadReset`, `KvCacheShift.WithoutRopeTheShiftIsMetadataOnly`, `KvCacheStreams.EmbdAllUsesSplitSeq`, `KvCacheMask.RowStrideAndArguments` |

### S-31 Testkit: engine_sim server rules, G-14 text and the P-RING statement (M4)

| Field | Content |
|---|---|
| Topic | Plan 13.1 (`engine_sim`), 13.3 G-14 and 13.4 P-RING, as implemented by the testkit |
| llama.cpp | `tools/server` at `32da68d` (llama-verification.md part 3, items 11-13): slot selection skips busy and empty slots and takes the strictly largest `lcp / prompt size` above `slot_prompt_similarity` (0.1), otherwise an idle slot with empty slots first, then the least recently used; a prompt with `n_tokens >= n_ctx` of the slot is refused with `"request (%d tokens) exceeds the available context size (%d tokens), try increasing it"`; after `llama_decode` returns 1 ("failed to find a memory slot") the server first purges one idle slot (only with a unified KV cache) and halves `n_batch` only if nothing was purged; `n_batch` is restored after every successful round; at `n_batch == 1` the failure is "Context size has been exceeded." and all processing slots are released and cleared. |
| babe_kv | `engine_sim` follows these rules exactly (the plan's "halves `n_batch` and retries" is the case without an idle slot to purge). G-14 checks the plan's text as a prefix and the full server text. P-RING: the plan's "full ⇔ `used == kv_size`" holds for caches without SWA and without `require_contiguous` only; the property is checked as "a batch fails exactly when a stream has fewer free cells than tokens for it" for those caches, while with SWA (masked cells are usable although occupied) and with `require_contiguous` (free cells may be too fragmented) the exact placement and failure are checked against the reference ring search of `shadow_kv`. The reference search also shows that the head does not keep every cell below it occupied: `seq_add` sets the head to the first cell it freed (or 0) even if lower cells are free (verified part 1, 3.12), so placements without SWA can wrap around the end of the ring. |
| Rationale | The tests must model the verified server behaviour (D4); the plan statements were shorthand. |
| Test | `G14.SlotChosenBySimilarityAndPrefixReused`, `G14.PromptLongerThanTheContextIsRefused`, `G14Halving.*`, `EngineSimSlots.*`, `PropRing.*` |

### S-32 Tolerances of P-EQ for f16 and q8_0 caches (M5, recalibrated in the M5 review)

| Field | Content |
|---|---|
| Topic | Plan 13.4 P-EQ-1: "Tolerance f32 ≤ 1e-5, f16 ≤ 2e-3, q8_0 ≤ 2e-2 (calibrated in M5, then fixed)" |
| llama.cpp | not applicable (property of the toy model and the cache dtypes); all data is unrotated (S-34) |
| babe_kv | Metric: maximum of `|incremental − forward_full|` over all output elements (outputs are RMS-normalised to 1) of `ref::toy_transformer` (n_embd 64, 4 query heads, 2 KV heads × 32, RoPE NORM). NaN propagates through the maxima (`max_err`), so a NaN output never passes. Calibration protocol (`PEq1.ToleranceCalibration` with `BABE_KV_PEQ_CALIB_SEEDS=1000`; by default the test runs the same protocol with 8 seeds): model seeds 1..1000 with 2, 3 and 4 layers; per seed, layer count and layout (a) the incremental session (55 tokens as a 32-token prompt, 16 single tokens and a 7-token chunk in ubatches of 3) with two token streams and (b) a pure-SWA ring session (window 6, 2 sequences, 20 cells, interleaved decodes that wrap the ring). Measured maxima (6000 incremental and 3000 ring sessions per layout): f32 **0** incremental (the cells are visited in position order, so the summation order equals `forward_full`'s) and **2.8e-6** in the ring; f16 **2.0e-3** / **2.3e-3**; q8_0 K and V **5.2e-2** / **5.6e-2**; q8_0 K + f16 V 3.6e-2 / 3.6e-2; f16 K + q8_0 V **5.6e-2** / 4.6e-2. The re-run of each of these sessions with an f32 cache stays at the f32 level, so the excess is quantisation noise. Fixed tolerances: f32 **1e-5** as planned, f16 **3e-3** instead of 2e-3, q8_0 **7.5e-2** instead of 2e-2 (a cache with both types uses the larger one). |
| Rationale | The plan's values were estimates. q8_0 rounds every element by up to `d/2 = amax/254` (0.4 % of the block maximum); a q8_0 K moves the attention scores, a q8_0 V the attended values, and both add up over the layers; f16 rounds by 2^-11 relative. The metric is a maximum over 64 elements per output and has a heavy tail: the first M5 calibration (64 seeds, 3 and 4 layers: f16 1.5e-3, q8_0 3.9e-2, tolerances 2e-3 / 5e-2) was too small a sample, and other seeds exceeded both values. The tolerances now keep a margin of about 1.3 over the maximum of the large sample. P-MB checks the stored f16 / q8_0 bytes bit-exactly against the transcribed ggml reference converters (`babe_kv_testkit/ggml_oracle.hpp`, independent of babe's converters), so the cache itself adds no error beyond the conversion. |
| Test | `PEq1.ToleranceCalibration` (prints the measured maxima), `PEq1.NanOutputIsNotHiddenByTheErrorMetric`, `PEqLayout.*`, `PEqSwa.*`, `PEqRandom.SessionsEqualForwardFull` |

### S-35 Transposed V tensors have the row count of the widest layer (M5 review)

| Field | Content |
|---|---|
| Topic | Allocation, layout and size of the V tensors with `v_trans` for specs whose layers have different `n_embd_v_gqa` (per-layer `n_head_kv` / `head_dim_v`, accepted by `memory_params::validate`) |
| llama.cpp | With `v_trans` every V tensor is `[n_embd_v_gqa_max(), kv_size, n_stream]`, `n_embd_v_gqa_max()` being the maximum over all model layers (`src/llama-kv-cache.cpp:208-210`, `[TAG_V_CACHE_VARIABLE]`); `cpy_v` pads `v_cur` with zeros to that width (`:1573-1575`) and the dim / stream strides use it (`:1665-1676`). Without `v_trans` each layer has its own `n_embd_v_gqa(il)`. The state format writes `n_embd_v_gqa(il)` rows per layer (`:2619`). |
| babe_kv | The same: `model_memory_spec::n_embd_v_gqa_max()` (over all attention layers of the spec) is the row count of every transposed V, `estimate_bytes` and `get_breakdown` count it, a layer writes its first `n_embd_v_gqa(il)` rows and the others stay zero (the buffer is zeroed and nothing else writes them), and the stream stride is `kv_size·n_embd_v_gqa_max`. The `get_v` view keeps the logical shape `{head_dim_v, n_head_kv(il), n_kv, 1}`. **Corrected plan expectation:** plan 6.2 "Memory size" (`row_bytes(type_v, n_embd_v_gqa)·kv_size` per layer) holds without `v_trans` or with a uniform V width; llama-verification.md part 1, 3.7 called the difference irrelevant, which was wrong. |
| Rationale | D4: follow the verified llama.cpp layout, so sizes and bytes agree for every spec. |
| Test | `KvData.TransposedVOfHeterogeneousLayersUsesTheWidestLayerLikeLlama`, `KvData.TransposedVLayoutAndView` |

### S-37 G-01c: the board's cell example is `n_ctx` 8192, not the board's 512 MiB (M5)

| Field | Content |
|---|---|
| Topic | Plan 13.3 G-01c ("deviation from the board justified in `semantics.md`") |
| llama.cpp | not applicable (board numbers) |
| babe_kv | The board states 512 MiB for its model (32 layers, 8 KV heads × 128, f16: 128 KiB per token) and draws cells up to 4095 **per slot** for 2 slots. Both cannot hold at once: 512 MiB = 536 870 912 B are 4096 cells **in total** (`n_ctx` 4096: G-01a unified, G-01b two streams of 2048), while two streams of 4096 cells (`n_ctx` 8192) take 2 × 536 870 912 = 1 073 741 824 B (1 GiB). G-01c uses the cell example (`kv_size` 4096 per stream, the base setup of 13.3) and expects 1 GiB; G-01a/b check the 512 MiB. |
| Rationale | `kv_size` counts cells per stream (plan section 1); the board mixes the per-slot cell picture with the total size of `n_ctx` 4096. Both readings are tested. |
| Test | `GoldenKv.G01a_SizeUnified`, `GoldenKv.G01b_SizeNonUnified`, `GoldenKv.G01c_BoardCellExample` |

### S-39 C ABI v1 and registry: refinements of the plan sketch (M6)

| Field | Content |
|---|---|
| Topic | Plan 11.1 (registry), 11.3 (header sketch) and 11.4 (loader, adapters) as implemented |
| llama.cpp | not applicable (babe's plugin interface); `split_equal(n_ubatch, sequential, n_keep_tail)` is verified in `src/llama-batch.cpp:724` and used by the hybrid memories (`src/llama-memory-hybrid-iswa.cpp:90`) |
| babe_kv | (1) `babe_kv_splitter::split_equal` takes `n_keep_tail` (the sketch had only `sequential`), so hybrid memories can split through the ABI like llama.cpp. (2) Three status codes extend the sketch, `E_IO` (-10), `E_INVALID_BATCH` (-11) and `E_STATE_MISMATCH` (-12), so that every `errc` maps one-to-one (the sketch's codes keep their values). (3) Every struct has explicit `reserved` padding; in `babe_kv_plugin` the two binding counts are adjacent (`n_arch_bindings`, `n_layer_kind_bindings`, then `layer_kind_bindings`) to avoid padding. (4) Named constants for the model flags (`BABE_KV_MODEL_*`), mask flags (`BABE_KV_MASK_*`), state flags, `which` values, swa types and log levels; `BABE_KV_<STRUCT>_V1_0_SIZE` macros define the minimum `struct_size`. (5) `babe_kv_host_api::alloc` returns zero-filled memory. (6) `memory_registry::create` returns `std::unique_ptr<memory_i>` as in the plan (it converts to `shared_ptr`); the plugin library is kept alive by the instance, not by the pointer type. `select` does not throw for a rejected candidate: `selection::code` holds the error that `create` throws (`invalid_arg` for an unknown `impl`, otherwise `unsupported`). (7) The library cache is keyed by `(st_dev, st_ino)` as in plan 11.4 (also hard links); `dlopen` failures are `error(io)` with the `dlerror()` text, a missing entry is `error(abi)`. `load_plugins_from_env` rejects relative entries. (8) Through the ABI, `get_breakdown()` knows only the total bytes (reported in `k_bytes`) and the used cells; `check_seq_op` of the adapter reports `unsupported` (no dry run in the ABI; plugin children of composites are v0.2); `init_update` of a plugin without `CAP_SHIFT` returns a `no_update` context; the reservation ubatch of `init_full` stays inside the plugin (`get_ubatch()` is empty). (9) State I/O is wired through the ABI (host and SDK adapters, PL-15), but the loopback `kv` has no `CAP_STATE_IO` until the state format of M7, like the built-in. |
| Rationale | Fidelity to the verified split interface, lossless error codes, a layout without compiler-dependent padding, and the plan's v0.1 scope cut. |
| Test | `AbiLayout.CAndCppAgree` (with the `static_assert`s of `abi_layout.h`), `AbiStatus.*`, `AbiSplitter.*`, `AbiHostApi.*`, `CabiErrors.*`, `CabiContext.*`, `PluginLoader.*`, `RegistrySelect.*` |

### S-40 Host C facade: refinements of the plan sketch (M6)

| Field | Content |
|---|---|
| Topic | Plan 11.5 (`babe_kv_host.h`) as implemented in `src/cfacade/host.cpp` |
| llama.cpp | not applicable (babe's host interface) |
| babe_kv | (1) `babe_kv_create(reg, spec, params, impl, out, err)` takes the level-2 override `impl` (NULL or `""` = the architecture decides), because `babe_kv_params` has no `impl` field (it is not part of the plugin ABI). (2) `babe_kv_create_from_plugin(path, name, ...)` loads a plugin from an explicit path into a private registry and creates `name`, which must be one of the library's implementations (a built-in name is `E_INVALID`, S-43), or the library's only implementation; the instance keeps the library alive. (3) `babe_kv_registry_load_plugin` reports the number of registered implementations; `babe_kv_registry_count` / `_info` / `_select` expose the registry (metadata, capabilities, bindings and the selection rule with the rejection reasons) for tools and Python. (4) `babe_kv_decode_begin` returns `E_NO_SLOT` for `failed_prepare` (no room or a pending K-shift) and leaves `*out` NULL; the decode copies the batch and positions itself on the first, not yet applied ubatch. A decode holds the memory (`shared_ptr`), so `babe_kv_destroy` before `babe_kv_decode_end` is safe; views of a live decode still follow L1. (5) `babe_kv_update(handle, shift_cb, optimize, &status)` combines `init_update` and `apply`; the K-shift callback is the ABI's `babe_kv_shift_cb`. (6) Additions: `babe_kv_info` (`babe_kv_memory_info`), `babe_kv_breakdown_get`, `babe_kv_spec_classify`, `babe_kv_estimate_bytes`, `babe_kv_required_caps`, `babe_kv_set_log_callback`, `babe_kv_version`, `babe_kv_abi_version`, `babe_kv_status_name`, the fp16 / q8_0 row conversions in both directions. (7) Besides `babe_kv` (which contains the facade), `libbabe_kv_host.so` exports only the `babe_kv_*` functions over the static PIC core, so that `ctypes` and other C hosts can use it whatever `BABE_KV_SHARED` is. |
| Rationale | The sketch listed the operations only; the additions are what the Python tests, the tools and a C host need without C++. |
| Test | `HostFacade.*`, `HostFacade.UsableFromC11` (C11 caller, `host_facade_c.c`), `tests/python/*`, `PluginExports.babe_kv_host` |

### S-41 An exception escaping a plugin through the C ABI terminates the process (M6)

| Field | Content |
|---|---|
| Topic | A plugin that does not use the SDK and lets a C++ exception escape from a C ABI function (plan 11.2 rule 1 forbids it) |
| llama.cpp | not applicable |
| babe_kv | Every host call into a plugin goes through `plugin::plugin_call` (`src/plugin/cabi_memory.hpp`): an exception that arrives there is logged ("a C++ exception escaped through the C ABI v1; terminating the process") and `std::terminate` ends the process. Only `abi::__forced_unwind` (thread cancellation) passes. The SDK trampolines never let an exception escape (PL-08: `E_INTERNAL` with the message). A plugin that crashes (e.g. `abort()`) takes the host process down: plugins run in-process without isolation in v0.1. The loader keeps its existing rule for the entry point (an exception thrown by `babe_kv_plugin_entry_v1` is a load error). |
| Rationale | Unwinding through frames of a foreign C ABI is undefined; letting the exception reach the engine as if it came from babe would hide the ABI violation. A deterministic, logged termination is testable. |
| Test | `RawThrowDeathTest.ExceptionEscapingTheCAbiTerminatesTheProcess`, `RawThrowDeathTest.AbortInsideAPluginEndsTheProcess`, `ThrowingPlugin.*` |

### S-42 Conformance suite and plugin tests: scope and refined expectations (M6)

| Field | Content |
|---|---|
| Topic | Plan 13.5 (C-01..C-14) and 13.6 (PL-01..PL-16) as implemented in M6 (`tools/conformance`, `tests/conformance`, `tests/plugin`) |
| llama.cpp | not applicable (test design); the behaviour checked is that of `S-19`..`S-23` and the verified KV rules |
| babe_kv | The suite uses only `memory_i` and the target's factory, so it runs against any implementation (also `babe-kv-conformance <plugin.so>`); a check whose capability or configuration the target lacks is skipped with the reason. Refinements: (1) every check runs for each supported stream layout (one unified stream, one stream per sequence; with `n_seq_max == 1` the single stream only, see S-43); (2) C-02 expects `pos_min == 0` only without SWA (pure-SWA `kv` keeps `0 <= pos_min <= n-1`; the `kv_iswa` bound follows with M8); (3) C-05 checks V3 for every case and V2 (digest unchanged) for refused `seq_rm` and for every throwing operation, if the target has a `state_digest`; (4) C-09 without `CAP_SEQ_ADD` expects `unsupported` from `seq_add`/`seq_div`; (5) C-11 compares the total of the breakdown with `estimate_bytes` (through the ABI only the total exists, S-39 (8)); (6) C-12 checks isolation through what a probe token of B can see: the visible cells in the mask and their K/V rows (sorted, hashed) must not change through operations on A; (7) C-13 runs 200 operations (`BABE_KV_CONFORMANCE_OPS`) against a cell model without placement (positions and owners per stream: `seq_cp` overwrite semantics S-19, whole-stream copies S-20, stream scope of `seq_keep`, `seq_add` on shared cells rejected S-21) for attention memories without SWA, and checks positions, used cells, invariants, the capacity rule (`failed_prepare` exactly when the stream has fewer free cells than the batch, including the exact boundary) and the visible cells of probe tokens; (8) C-14's `state_write` part needs `CAP_STATE_IO` (M7); (9) C-10 is skipped until M7. PL-04: the frozen copy of the v1.0 headers (`plugins/bad/frozen_v1_0`) is identical to the current headers while the ABI is 1.0, so the dlopen test proves that a plugin built against it loads and works and that its layout matches `abi_layout.h`; reading a smaller `struct_size` (new pointers as NULL) is covered in-process (`CabiDescriptor.StructSizes`) until a 1.1 exists. PL-13 is not registered for sanitizer and coverage builds (the installed static libraries would need the instrumentation flags); CI runs it in a plain build. PL-12 (TSan) is unchanged from part A. |
| Rationale | The plan's table names the checks; these are the concrete, implementation-independent expectations, chosen so that the same suite can certify third-party plugins. |
| Test | `Matrix/Conformance.Check/*`, `ConformanceCoverage.SkipsAreExplainedByCapabilities`, `ConformanceTool.*`, `CMinimalKv.*`, `BadPlugins.*`, `AbiVersions.*`, `HostCallbacks.*`, `PluginInstall.ExternalProjectBuildsAndLoadsAPlugin` |

### S-43 M6 review fixes: plugin loading, host API reads, allocator bounds, conformance coverage (M6)

| Field | Content |
|---|---|
| Topic | Corrections from the M6 review of the plugin layer (`src/plugin`, `src/cfacade`, `src/core/allocator.cpp`, `tools/conformance`) |
| llama.cpp | not applicable (babe_kv plugin layer and test suite) |
| babe_kv | (1) Descriptor check: only `struct_size`, `abi_major` and `abi_minor` are common to every ABI major; `abi_major != 1` is rejected ("ABI major mismatch", plugin name shown as `?`) before any other field, including `name`, is read (a non-v1 layout crashed the host before). (2) Loader cache: keyed by the `dlopen` handle with a `(st_dev, st_ino)` fast path. glibc's `dlopen` deduplicates by path name, so after a file is replaced at a loaded path, `dlopen` returns the old object; the loader now returns the cached library, logs a warning that the file on disk is NOT loaded, and never runs the entry twice (before, it ran the old entry again and logged the new file as loaded). A file swapped between `stat` and `dlopen` is cached by handle only (with a warning). (3) The SDK's `host_allocator` copies the host API only up to the host's `struct_size` (`cabi::read_prefix`), as docs/abi.md requires; it read `sizeof(babe_kv_host_api)` bytes before, which would overread a 1.0 host once the struct grows. (4) `allocator_i::allocate` rejects alignments above `max_alignment` (1 GiB) with `error(invalid_arg)` before any size arithmetic; `babe_kv_host_api::alloc` returns NULL for such alignments. Before, an alignment of 2^62 or 2^63 from a plugin wrapped the over-allocation size and aborted under ASan. (5) `babe_kv_create_from_plugin(path, name)` requires `name` to be an implementation of that library (`E_INVALID` otherwise); a built-in name created a built-in silently. (6) `stream_tokens` / `slot_indices` of the attention view call the plugin through `plugin_call` like every other host call (S-41 log line). (7) Conformance: the multi-stream layout now runs for every check with `n_seq_max > 1` (the layout guard skipped it, contrary to S-42 (1)); C-09 also checks a bounded `seq_add` (`p1 >= 0`) and `seq_div` with `d = 3` over a bounded range, so an adapter that drops `p1` or the divisor fails the suite; `ConformanceCoverage.SkipsAreExplainedByCapabilities` covers every check id. (8) The mask flags (causal, non-causal, ALiBi) are checked across the C ABI in both directions. |
| Rationale | Review findings: crash on a foreign ABI major, a broken "entry runs exactly once" contract, an ABI rule violation in the SDK, an allocation path that aborts instead of failing, a facade that silently created the wrong implementation, and conformance checks that did not test what S-42 claims. |
| Test | `BadPlugins.AbiMajor2WithAnotherLayoutIsRejectedWithoutReadingIt`, `CabiDescriptor.AbiMajorMismatch`, `PluginLoader.FileReplacedAtALoadedPathIsNotLoadedAndTheEntryRunsOnce`, `AbiStructSize.ReadPrefixReadsOnlyUpToTheSendersStructSize`, `Allocators/AllocatorTest.BadAlignmentIsInvalidArg/*`, `AbiHostApi.*`, `HostCallbacks.ThrowingOrFailingHostCallbacksBecomeStatuses`, `HostFacade.CreateFromPluginAndLifetimes`, `RawThrowDeathTest.ExceptionEscapingAnAttentionListTerminatesWithTheLog`, `ConformanceCoverage.MultiStreamLayoutRuns`, `ConformanceCoverage.SkipsAreExplainedByCapabilities`, `Matrix/Conformance.Check/*_C09`, `CabiContext.ViewsMasksAndDump`, `Loopback.DirectInProcessAndDlopenAgree` |

### S-44 `state_read` is atomic; an empty sequence state clears the target (M7)

| Field | Content |
|---|---|
| Topic | `state_read` / `load_state` on any error; reading a sequence state without cells; error codes of the state paths |
| llama.cpp | `llama_kv_cache::state_read` changes the cache while it reads: a whole-cache read runs `clear(true)` first, a sequence read runs `seq_rm(dest)` per non-empty stream block. On a failure in meta or data it calls `state_clear` (whole: `clear(true)`; sequence: `seq_rm(dest)` and zeroed K/V of the slot cells) and throws "failed to restore kv cache"; an exception of `io.read` inside `state_read_meta` is not caught, so a whole read can leave half-set cells. A stream block with `cell_count == 0` is skipped before `seq_rm`, so an empty sequence state leaves the target unchanged (llama-verification.md part 1, 3.17). |
| babe_kv | `kv_cache::state_read` reads and checks the **complete** payload (stream count, cell counts against `kv_size`, positions in `[0, max_pos]`, sequence ids, data headers, every K/V row) into a staging area before anything changes; then it places the cells (whole: new cell tables, cells from index 0 of every stream, heads 0, like llama.cpp; sequence: `seq_rm(dest)`, then `find_slot` + `apply_ubatch` of one ubatch, undone on failure), passes the **commit point** (`io_read_i::commit_point`, where the host envelope checks its trailer), and only then commits and copies the data. Every failure (truncated or malformed payload, mismatch, no room, a refused commit point) leaves the memory unchanged: `state_digest` and `state_write` are equal before and after. On success the target sequence is always cleared first, also by a sequence state without cells. Codes: malformed payload `state_format`, other layout (stream count of a whole state, layer count, `v_trans`, K/V type or row size, K/V rotation) `state_mismatch`, more cells than fit (`cell_count > kv_size`, or no free cells after clearing the target) `no_slot`, a short read of a raw payload `io` (through the envelope: `state_format`, "truncated"). Through the envelope, damage inside the payload can therefore surface as any of these codes; only damage that still parses is `state_format` from the trailer (S-51 (3)). |
| Rationale | The task of M7 requires atomic reads; it is the stronger contract (V2 for state reads) and lets `checkpoint_store::restore_at_or_before` and composites (M8-M10) build on a read that either succeeds or changes nothing. The plan's expectation "on an error the target sequence is empty" (plan 5, 10.3, P-STATE) is replaced by "on an error the memory is unchanged". The unconditional clear makes "read a sequence" mean "the sequence is now the saved one" also for empty saves. |
| Test | `KvState.FailedReadsLeaveTheCacheUnchanged`, `KvState.CommitPointComesBeforeAnyChange`, `KvState.NoRoomForASequenceStateIsNoSlot`, `KvState.EmptySequenceStateClearsTheTarget`, `StateEnvelope.TruncationAndDamageLeaveTheMemoryUnchanged`, `PropState.*`, `Matrix/Conformance.Check/*_C10` |

### S-45 State payload and host envelope: refinements of the plan (M7)

| Field | Content |
|---|---|
| Topic | Payload `babe.kv.1` (plan 6.2 "State payload") and the host envelope (plan 10.3); docs/state-format.md |
| llama.cpp | Payload as in llama-verification.md part 1, 3.17: `n_stream`, per stream `cell_count`, cells (`pos`, `n_seq_id`, seq ids, ext if the cache has ext), data header `v_trans`, `n_layer`, `n_rot_k`, `n_rot_v`, K rows and V rows (transposed: element size, `n_embd_v_gqa(il)`, elements per dimension). Sequence states skip SWA-masked cells (`is_masked_swa(pos, seq_pos_max(seq))`, no +1) and still write `n_seq_id = 1` and the id; `PARTIAL_ONLY` on a cache without SWA writes and reads nothing. A sequence read requires the writer's `n_stream`; a second non-empty stream block replaces the first. `llama_context` wraps sequence states in its own magic and seq id; there is no CRC. |
| babe_kv | (1) The payload follows llama.cpp's layout field by field (so plan 6.2 is corrected: single-sequence states do contain `n_seq_id` and the id; `n_rot_k`/`n_rot_v` are written as 0 and must read 0, S-34; there is no `has_ext` in the payload, the envelope header carries it and v0.1 never sets it; `state_partial_only` on a cache without a window writes an empty payload and reads nothing, instead of "full state" in plan 6.2 item 4). The transposed V writes `n_embd_v_gqa(il)` rows per layer, not the padded maximum of the tensor (S-35). (2) A sequence state may be read into a cache with another stream count (unified <-> one stream per sequence, another `kv_size`); a whole state needs the same stream count (`state_mismatch`). A sequence state with cells in more than one stream block is `state_format`. (3) A whole read validates what llama.cpp asserts or ignores: every cell has 1..`n_seq_max` distinct ids in `[0, n_seq_max)` that live in that stream (I5). Positions merged by `seq_add`/`seq_div` (S-24) come back marked as merged. (4) The envelope is written by the host (`save_state` / `load_state`, `include/babe_kv/state.hpp`; the C facade uses it for `babe_kv_state_*`): header (magic `BABEKV`, version, `state_format_id`, spec fingerprint, memory kind, params digest over `type_k`/`type_v`/`v_trans`, informational `kv_size`/`n_seq_max`/`n_stream`/`unified`, `has_ext`, flags, seq), payload, trailer (payload length, CRC-32 over header and payload). It is checked before the payload: format id, kind, fingerprint, params digest, `has_ext`, flags and "whole state <-> sequence" are `state_mismatch`; a wrong magic, a malformed header, truncation anywhere and a wrong trailer are `state_format`. The header is written only when the payload starts, so `save_state` with a pending shift (V5) writes nothing. (5) Commit point through the C ABI: a `read` of 0 bytes with `dst == NULL` (`c_io_reader::commit_point`); a plugin that never calls it gets its trailer checked after `state_read` returns, and if that fails the host clears the target (sequence, or the whole memory) before throwing `state_format`: atomicity then depends on the plugin. |
| Rationale | Fidelity where the format is shared knowledge (the crosscheck can parse llama.cpp's payload with the same reader), babe's own envelope for safety (wrong model, wrong layout, damaged files), streaming writes without seek or buffering (plan 10.3). |
| Test | `KvState.PayloadLayoutFollowsLlamaCpp`, `KvState.TransposedVWritesTheLayerWidthNotThePaddedMaximum`, `KvState.SequenceStatesMoveBetweenStreamLayouts`, `KvState.PartialOnlyWithoutSlidingWindowIsEmpty`, `KvState.SlidingWindowSequenceStateKeepsTheWindow`, `KvState.MergedPositionsSurviveARoundtrip`, `StateEnvelope.*`, `G17State.*`, `HostFacade.StateIoThroughCStreams`, `python.test_state` |

### S-46 M7 part A tests: G-17 (kv) golden state file, conformance and testkit (M7)

| Field | Content |
|---|---|
| Topic | Scope of the tests of M7 part A (state I/O) against plan 13.3-13.6 |
| llama.cpp | not applicable (test design) |
| babe_kv | (1) G-17 (kv) is the golden state file of plan 10.3 (`tests/data/state_v1.bin`: 2 layers, 4 cells, one stream with a shared cell, K f16, V f32, whole memory with envelope). It is produced by `tests/data/gen_state_v1.py`, an encoder written independently from docs/state-format.md; `G17State.SaveReproducesTheGoldenFile` requires `save_state` to reproduce it byte for byte and `G17State.TheGoldenFileLoads` loads it. Plan 13.3's row G-17 ("identical prompt", `prompt_cache_reuse` for all variants) needs the policy helpers of M7 part B and the composites. (2) C-10 runs the state roundtrip through the host envelope on every target with `CAP_STATE_IO` (built-in, in-process ABI, dlopen loopback): `state_size` and `saved_state_size` exact, deterministic bytes, a whole state into a second instance writes the same payload and its probe tokens attend to the same K/V, a sequence into another sequence, refused loads (truncated, damaged, whole into a sequence, another model) change nothing. C-04 additionally checks that `state_write` is byte-identical after `failed_prepare` (V1 from M7), C-14 the `state_write` part of V5. `c_minimal_kv` has no `CAP_STATE_IO` and skips C-10 (and C-14 as before). (3) PL-02 state part: the loopback equivalence test compares the `state_write` payload after every op on the three paths, the op mix includes state roundtrips and checkpoints, and a state of each path loads into each other path. (4) Testkit: op kinds `state_rt` (save, optionally truncate or damage the blob, load into the same or another sequence) and `checkpoint` (save into a slot, restore later); the shadow model predicts saved cells (window filter), restored placement (ring search, SWA eviction, I7 purge), carried K/V payloads, `no_slot`/`state_mismatch`/`invalid_arg`/`pending_update`, and the runner checks that refused saves write nothing and refused loads change nothing. The generator weights of the new ops are 0 by default, so the op sequences of the earlier properties stay unchanged; P-STATE (`PropState.*`) and the loopback test enable them. The runner's V5 check now runs the real `state_write` after every op (without a pending shift) and compares `state_size`. Two new oracle faults (`state_no_window`, `load_keeps_target`) show in `PropHarness` that these checks are not vacuous. |
| Rationale | The golden file freezes the format against an independent encoder instead of against the implementation itself; the conformance and model-based checks cover what the plan's P-STATE lists (roundtrip whole / per sequence, all dtypes, other sequence, determinism, size, corruption). |
| Test | `G17State.*`, `Files/G17Layout.*` (S-51), `GoldenKv.G13_CacheFull`, `Faults/PropHarness.DetectsOracleFaultAndShrinks/StateNoWindow`, `.../LoadKeepsTarget`, `Matrix/Conformance.Check/*_C04`, `*_C10`, `*_C14`, `ConformanceCoverage.SkipsAreExplainedByCapabilities`, `Loopback.*`, `PropState.*`, `InspectTool.StateFile` |

### S-47 A failed K-shift is undone per layer and resumed (M7)

| Field | Content |
|---|---|
| Topic | `kv_cache::update` / `init_update(fn).apply()` when the `shift_fn` throws (or a C shift callback returns an error) |
| llama.cpp | The K-shift is one graph (`build_graph_shift`) computed by the backend; a failed compute leaves the shifts set, and the next `memory_update` builds and computes the whole graph again (llama-verification.md part 1, 3.13). With in-place RoPE a partly computed graph would rotate some layers twice. |
| babe_kv | `update` calls `fn` per (stream, layer). Before each call it copies the K rows of that layer and stream; if `fn` throws, the copy is restored and `apply()` returns `false` with the shift still pending (V5). The (stream, layer) pairs that were rotated are remembered: the next update skips them, so every layer is rotated exactly once. While such a partial shift exists (`kv_cache::shift_partial()`), `seq_add`, `seq_div`, `seq_cp` between streams and `state_read` throw `error(pending_update)` (also in `check_seq_op`), because they would change shifts or place data whose rotation state is unknown; `seq_rm`, `seq_keep` and `seq_cp` within a stream are safe; `clear` ends the partial state. A `shift_fn` must therefore change only the rows of the view it is given and either finish or throw (a callback that modified rows and then fails is undone). |
| Rationale | V5 promises no silent miscalculation; a retry after a partial failure must not rotate a layer twice. One layer's K of one stream is the only extra memory. |
| Test | `KvData.FailedShiftIsResumedWithoutRotatingALayerTwice`, `OomHybrid.FailedShiftIsResumed` (an allocation failure between two layers, S-87), `HostCallbacks.ThrowingOrFailingHostCallbacksBecomeStatuses`, `CabiErrors.ThrowingShiftFunction`, `HostFacade.SequenceOperationsAndKShiftWithACCallback` |

### S-48 Engine policies: verified server rules and their refinements (M7)

| Field | Content |
|---|---|
| Topic | `babe_kv_policies` (plan 10.2): `can_reuse_prefix`, `prompt_cache_reuse`, `checkpoint_store`, `context_shift`, `rollback_batch` / `rollback_ubatch` |
| llama.cpp | llama-server and `llama_context` at `32da68d` (llama-verification.md part 3, items 8-14): reuse of the live state iff `pos_min < max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval)`; checkpoints (32 per slot, spacing 8192) hold `state_seq_get_data(PARTIAL_ONLY)` taken before the batch is decoded, restore picks the newest with `pos_max <= pos_next` and continues at `min(pos_next, max(pos_min + 1, pos_max))`, checkpoints with `pos_max > pos_next` or `n_tokens > n_prefix` are erased; `n_cache_reuse` moves cached chunks with `seq_rm` + `seq_add`; the context shift is `seq_rm(n_keep, n_keep + n_discard)` + `seq_add(n_keep + n_discard, n_tokens, -n_discard)` with `n_discard = n_left / 2` by default, clamped to `[0, n_left - 1]`, applied by the next decode; the decode rollback removes, per first sequence id of every token of the failed ubatch, the positions from the smallest one on. |
| babe_kv | (1) **Reuse rule** (`can_continue_at`): attention `pos_max >= n_past - 1` and `pos_min <= first_visible(n_past)` (plan: `pos_min <= 0` without a window); recurrent / hybrid `pos_max + 1 == n_past`. For a window this is the server's rule without its clamp quirk: when `n_past - n_swa + 2 <= 0` the server never reuses (`pos_min < 0` is impossible), babe reuses a state that starts at 0 (decision D5; the plan's `n_past - n_swa` was off by one, llama-verification.md part 3, item 10). `first_visible` uses `kv_cache::is_masked_swa`, so chunked and symmetric windows follow the mask. (2) **Checkpoints:** a memory without a partial state (a plain `kv` cache writes an empty `PARTIAL_ONLY` payload, S-45) stores the full sequence state (`state_all`) instead of an empty checkpoint that would restore nothing; the server never checkpoints such a cache. The spacing is measured from the newest checkpoint at or before the new one (positions the sequence lost do not block) and must exceed `min_interval_tokens`, like the server's `n_tokens_start > last.n_tokens + checkpoint_min_step` (S-51 (4)). `restore_at_or_before` requires, besides `pos_max <= target`, that `can_continue_at` holds for the checkpoint, skips a checkpoint that does not load (the read is atomic, S-44) instead of aborting, and trims with `seq_rm(n, -1)` itself. `prompt_cache_reuse` drops the checkpoints that hold unshared positions (`pos_max >= min(n_past + 1, n_prefix)`, with `n_prefix` before chunk reuse). (3) **Chunk reuse** (`reuse_options::n_cache_reuse`) runs only for attention memories that hold every cached position and with a `shift_fn`, and applies the K-shift before returning; a refused `seq_add` (shared cells) ends it. (4) **Context shift** applies the K-shift at once and drops the sequence's checkpoints; it is atomic without a dry run: the tail is first lifted above the last position (`seq_add(+n_tokens)`), so a refused move changes nothing, then `seq_rm` and a second `seq_add` move it to its place (accumulated shift `-n_discard` per cell). It returns `false`, unchanged, if `get_can_shift()` is false or the memory refuses `seq_rm` / `seq_add`. (5) **Rollback:** `rollback_ubatch` is llama.cpp's rollback but rolls back every sequence id of a token (llama.cpp leaves the cells of the other sequences of a shared token in place although their data was never computed, an evident bug, D5); `rollback_batch` (plan signature) rolls back the whole batch, also the ubatches that were computed. Both return the sequences whose `seq_rm` was refused (recurrent / hybrid). (6) `engine_sim` creates checkpoints before every `n_batch` round instead of at the server's batch boundaries near the prompt end. |
| Rationale | Decisions D4/D5: follow the verified server rules, fix evident bugs, and make every helper either succeed or leave the memory unchanged. |
| Test | `PoliciesPrefix.*`, `PromptCacheReuse.*`, `PromptCacheReuseRecurrent.FullHitNeedsACheckpoint`, `PromptCacheReuseChunks.*`, `CheckpointStore.*`, `ContextShift.*`, `Rollback.*`, `EngineSimPolicies.*`, `G14Policies.BoardFlowWithServerCheckpoints`, `Matrix/Conformance.Check/*_C15` |

### S-49 P-SHIFT: oracles and tolerances (M7)

| Field | Content |
|---|---|
| Topic | Plan 13.4 P-SHIFT: "`context_shift` + `init_update(ref::rope_shift_rows)` => K = K at new position, for f32 (<= 1e-5), f16 and q8_0 (own tolerances, calibrated in M7)" |
| llama.cpp | not applicable (property of the K-shift; llama.cpp rotates by the same angles, S-04) |
| babe_kv | (1) **Outputs:** after a K-shift the toy transformer on the cache is compared with the cache-free oracle at the new positions. A shift of a whole sequence keeps all relative positions, so a model with several layers equals `forward_full`. A shift that changes relative positions (part of a sequence, `seq_div`, the context shift) changes what the later layers of the cached tokens would have computed; no cache-free oracle exists for it, so these cases use a one-layer model, whose K and V depend only on token and position, and `toy_transformer::forward_at` (positions may repeat after `seq_div`). The output tolerances of S-32 hold: measured maxima over 1000 model seeds (`PShift.ToleranceCalibration` with `BABE_KV_PSHIFT_CALIB_SEEDS=1000`) f32 3.1e-6 (tolerance 1e-5), f16 1.6e-3 (3e-3), q8_0 4.9e-2 (7.5e-2). (2) **K rows:** the stored K of layer 0 is compared with the K a fresh cache stores for the same token at the new position. Measured maxima: f32 8.7e-6 (tolerance 1e-5, the plan's value), f16 3.9e-3 = 2^-8 (tolerance 8e-3: the rotated value is rounded to f16 a second time, one ulp at the K magnitudes of the toy model), q8_0 4.1e-2 (tolerance 6e-2: dequantize, rotate and requantize the whole row adds one quantization step of the new block scale). |
| Rationale | The plan's "K at new position" is exact only for layer 0 and for one-layer models; the property is checked where an exact oracle exists, with tolerances measured like S-32. |
| Test | `AllTypes/PShift.*`, `PShiftRandom.OpsOnOneLayerEqualForwardAt`, `PShiftShared.ShiftOfSharedCellsIsRejected`, `PShift.ToleranceCalibration`, `Matrix/Conformance.Check/*_C08` |

### S-50 Built-in K-shift, facade and conformance additions (M7)

| Field | Content |
|---|---|
| Topic | Plan 5 (`shift_fn`), 6.2 "K-shift", 13.5 (conformance list), 11.5 (C facade); S-04 (YaRN) |
| llama.cpp | `build_rope_shift` rotates K with the model's full RoPE parameters (`ext_factor`, `attn_factor`, `freq_factors`, a per-layer base for SWA layers) and skips layers without RoPE (llama-verification.md part 1, 3.13 and part 3, items 6-7). |
| babe_kv | (1) The default `shift_fn` is part of the core: `babe::kv::rope_shift_fn(spec)` / `rope_shift_rows` (`rope_shift.hpp`), so that the C facade and plugin hosts can use it; it is bit-identical to the separately implemented test oracle `ref::rope_shift_rows`. It covers `ext_factor = 0`, `attn_factor = 1`, no `freq_factors` and one base for all layers, i.e. what `rope_spec` can express (S-04: YaRN is not added in v0.1; `validate` cannot reject what the spec cannot express). Engines with YaRN, per-layer bases or NoPE layers pass their own `shift_fn`, which receives the global layer index. (2) C facade: `babe_kv_update_rope` (the update with `rope_shift_fn` of the handle's spec) and `babe_kv_rope_shift_rows` (numerics for tests). Through the C ABI the built-in function reaches a plugin as the host's shift callback. (3) Conformance: C-08 additionally decodes a prompt at positions 10.., moves it to 0.. with `seq_add` and the built-in shift and compares the next tokens with `forward_full`; C-15 (engine policies: prompt cache reuse, full hit, checkpoint restore, `rollback_batch`, context shift with a one-layer oracle) extends the plan's list C-01..C-14; parts need `CAP_STATE_IO` or `CAP_SEQ_ADD` + `CAP_SHIFT` and are noted as skipped otherwise, so `c_minimal_kv` passes C-15. (4) G-17 (kv, identical prompt) is `G17Prompt.*` next to the golden state file of the same id (S-46); G-14 runs through the policy helpers (`engine_sim`). |
| Rationale | A default that every host can use without the test library; the conformance suite checks the K data path through the ABI and the helpers on every target. |
| Test | `AllTypes/RopeShiftTest.*`, `HostFacade.UpdateRopeRotatesTheStoredK`, `python.test_shift`, `Matrix/Conformance.Check/*_C08`, `*_C15`, `CMinimalKv.PassesTheAttentionPartsOfTheConformanceSuite`, `AllTypes/G17Prompt.*`, `G17PromptEngine.IdenticalPromptRecomputesOneToken`, `G14*` |

### S-51 M7 review fixes: golden layout files, format id rule, damage error codes, checkpoint spacing (M7)

| Field | Content |
|---|---|
| Topic | Review findings on M7: golden coverage of the `babe.kv.1` layout, `state_format_id` validation, the error contract of `load_state` for a damaged payload, the checkpoint spacing rule, and tests that did not pin S-48 |
| llama.cpp | `llama_kv_cache::state_write_data` writes the transposed V per dimension `j < n_embd_v_gqa(il)` and, within it, per cell range; a sequence state writes `n_seq_id = 1` and the sequence id. llama-server creates a checkpoint only if `n_tokens_start > last.n_tokens + checkpoint_min_step` (`tools/server/server-context.cpp:4562`, `n_tokens = pos_max + 1`), i.e. strictly more than the minimum spacing; it bypasses the spacing for the last user message and near the prompt end. llama.cpp state files have no CRC and no format id. |
| babe_kv | (1) **Golden layout files:** besides `state_v1.bin`, `tests/data/gen_state_v1.py` (independent encoder) writes `state_v1_vtrans.bin` (transposed f16 V, layer widths 8 and 4, a hole, so two cell runs), `state_v1_seq.bin` (a sequence state with the saved id and three runs) and `state_v1_streams.bin` (three stream blocks, an empty one, q8_0 rows). `save_state` must reproduce each byte for byte, and each must load with the expected cells and every K/V element (also a sequence state into another sequence). Reader and writer are symmetric, so roundtrip tests cannot see a layout drift such as a reversed V dimension order or a wrong saved id; these files do. (2) **Format id rule:** `is_valid_state_format_id` (1..255 bytes, printable ASCII 0x20..0x7E) is applied on both sides: `write_state_header` / `save_state` (before `state_write` runs) throw `invalid_arg`, the header reader `state_format`, and `memory_registry::add` (`invalid_arg`) and the plugin descriptor check (`error(abi)`, also for the default `<name>/1`) refuse such an id at registration. Before, a memory with a non-ASCII id saved states that no memory could load. (3) **Damaged payloads:** the CRC is compared at the commit point, after the implementation has parsed the payload, so damage that does not parse is reported by the implementation's own checks: `state_format`, `state_mismatch` (kv: a flipped `v_trans` gives "V layout differs") or `no_slot` (a damaged cell count); only damage that parses is `state_format` from the trailer. The contract in `state.hpp` and docs/state-format.md now says so (it claimed `state_format` for every damaged state); atomicity (S-44) is unchanged. (4) **Checkpoint spacing** follows the server: a new checkpoint needs `pos_max > p + min_interval_tokens` (p = the newest checkpoint at or before it); before, babe also stored one at exactly the minimum spacing. `min_interval_tokens == 0` still stores on every call (the server's "0 = no minimum"; a same-length checkpoint is replaced, which the server reaches through its spacing bypasses). (5) New tests pin S-48: the rollback of every sequence id of a token (S-48 (5); the shared token's second id is now a sequence with no other token in the ubatch, so llama.cpp's first-id rule fails the test), the `pos_max <= target` rule of `restore_at_or_before` for a sliding-window cache, and the `n_prefix` bound of `prompt_cache_reuse`'s checkpoint invalidation. |
| Rationale | D4 (follow the server's spacing), defects found by mutation testing (layout and S-48 changes that no test failed on), and one rule for format ids so that an incompatible id shows when a plugin loads, not when a state is saved or read. |
| Test | `Files/G17Layout.*`, `StateEnvelope.FormatIdsFollowOneRuleOnBothSides`, `StateEnvelope.PayloadDamageIsReportedByTheFirstCheckThatSeesIt`, `CabiDescriptor.RequiredPointersAndCapConsistency`, `Registry.AddRejectsInvalidFactories`, `CheckpointStore.SpacingEvictionAndReplacement`, `CheckpointStore.SlidingWindowRestoreSkipsACheckpointAfterTheTarget`, `PromptCacheReuse.CheckpointHoldingTheFirstUnsharedTokenIsDropped`, `Rollback.UbatchRemovesEverySequenceFromItsSmallestPosition` |

### S-54 `kv_iswa`: positions, `get_can_shift` and breakdown as verified (M8)

| Field | Content |
|---|---|
| Topic | Plan section 7 "Aggregation" and "Size" of `kv_cache_iswa` |
| llama.cpp | `seq_pos_min` / `seq_pos_max` return the SWA cache's values ("the base cache is a superset of the SWA cache", `src/llama-kv-cache-iswa.cpp:142-149`); `get_can_shift = base.get_can_shift() && swa.get_can_shift() && base.get_size() == swa.get_size()` (`:251-255`); the SWA size is `GGML_PAD(min(kv_size, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)` or `kv_size` with `swa_full` (`:69-81`); `memory_breakdown` adds both caches' bytes. (llama-verification.md part 2, A1, A3, A4.) |
| babe_kv | Positions are those of the SWA child, like llama.cpp (the plan's `max` / `min` over the children is the default of `composite_memory` and stays for M10's hybrid, C4). `get_can_shift` is the llama.cpp expression; the sizes are also equal without `swa_full` when the window needs every cell (`n_swa * k + n_ubatch >= kv_size`). The SWA size is the plan formula of S-30 (`kv_cache_iswa::swa_size`, equal to `estimate_bytes`). `get_breakdown` sums the children: K/V bytes, `cells_used` and `cells_total` over both children (a token in both caches counts twice), `per_layer` in global layer order, `head_per_stream` base streams first. `init_batch` rejects `n_ubatch > params.n_ubatch` (`invalid_arg`), because the SWA size depends on it. |
| Rationale | D4 (verified behaviour over the plan's (tbv) items); the plan's aggregation and its "only with `swa_full`" are corrected by A3 / A4. |
| Test | `KvIswa.PositionsAreThoseOfTheSwaChild`, `KvIswa.CanShiftOnlyWithEqualSizes`, `KvIswa.SwaSizeFollowsThePlanFormula`, `KvIswa.BuildsABaseAndASwaChild`, `KvIswa.NUbatchMustNotExceedTheParams`, conformance C-02 and C-11 for `kv_iswa` |

### S-56 `kv_iswa` split attempts include `split_seq` for `embd_all` (M8)

| Field | Content |
|---|---|
| Topic | Plan section 7 "Split" |
| llama.cpp | Attempt 1 (only with a unified cache): `split_simple(n_ubatch)` until empty, regardless of `embd_all`. Attempt 2: `embd_all ? split_seq(n_ubatch) : split_equal(n_ubatch, !unified, 0)`. An attempt fails if the split leaves tokens unused or the base or SWA `prepare` fails; then `FAILED_PREPARE` (`src/llama-kv-cache-iswa.cpp:159-241`, A2). |
| babe_kv | The same two attempts (the plan omits `split_seq` for `embd_all`). Both children must place the ubatches of an attempt (base first, then SWA); each child's `prepare` is side-effect free (S-18). The masks of the three window kinds are those of `llama_hparams::is_masked_swa` (pinned for every cell and token position below 24 and windows 1..8, S-26 / part 1, 3.15) and apply to the SWA layers only. |
| Rationale | D4; the plan section 7 split was incomplete. |
| Test | `KvIswa.SplitPolicyFollowsLlamaCpp`, `Composite.SplitFallsBackToTheNextAttempt`, `KvIswa.WindowBoundariesOfAllThreeKinds` |

### S-57 Conformance and plugins for `kv_iswa` (M8)

| Field | Content |
|---|---|
| Topic | Conformance suite C-01..C-15 for `kv_iswa` (plan 13.5), loopback plugin and C facade |
| llama.cpp | - (babe test infrastructure) |
| babe_kv | (1) A target that takes no transformer but an iSWA model gets the suite's models with layer 1 as a standard sliding-window layer (window 4; 8 in the toy models, and C-15 uses two layers). Targets: `kv_iswa` built-in, in-process ABI and `babe.loopback.kv_iswa` (the loopback plugin now exports two implementations). (2) Refined expectations, each following from plan section 7: C-02 `n - swa_size <= pos_min <= n - n_swa`; C-07 / C-11 count one cell per child and token; C-08 and C-15 re-process or restore a checkpoint when `can_reuse_prefix` says the window lost what the next token needs; a sequence state holds only the window (C-10); after operations on A, B can continue (`can_reuse_prefix`) instead of `pos_min == 0` (C-12); C-13 models the base child exactly (decode success, probe of layer 0) and the SWA child by bounds, and re-processes a sequence whose window was lost, like an engine; C-14 checks that a pending shift that cannot be performed stays blocking until `clear` (S-53). (3) The C facade selects `kv_iswa` for a model with mixed full and sliding-window layers, and `babe_kv_create_from_plugin` with the loopback needs the name now. |
| Rationale | Plan 13.5 (conformance for every variant and path) and 15 (M8 "conformance for `kv_iswa`"). |
| Test | `Matrix/Conformance.Check/kv_iswa_*`, `ConformanceCoverage.SkipsAreExplainedByCapabilities`, `HostFacade.IswaThroughTheRegistryAndTheLoopback`, `PluginLoader.LoopbackRegistersUnderItsName`, `RegistrySelect.MixedFullAndSlidingWindowSelectsKvIswa` |

### S-60 G-16 and G-17 for kv_iswa: pinned values and the checkpoint path (M8)

| Field | Content |
|---|---|
| Topic | Plan 13.3 G-16 ("the exact `seq_pos_min` will be fixed after cross-checking") and G-17 for `kv_iswa` (identical prompt, "with `swa_full`") |
| llama.cpp | `find_slot` takes, from the head in ring order, the first cells that are empty or masked for their sequence's next position; `apply_ubatch` purges every position up to the largest overwritten one (I7). For a 12-cell SWA cache, window 4, and 60 tokens in ubatches of 8 (also 1 or 5) this leaves positions 48..59. |
| babe_kv | G-16: `seq_pos_min = 48` (the C-02 bound `n - swa_size` is reached exactly), `can_reuse_prefix(.., 9)` false (48 > `first_visible(9)` = 6), true with `swa_full`; `prompt_cache_reuse` re-processes without a checkpoint and restores a checkpoint at pos 8 (window 5..8) to continue at 8. G-17: an identical prompt keeps `n_past = 20` also **without** `swa_full`, because the SWA child always holds the window of the last position (17..20 here); the checkpoint path appears when the slot generated beyond the prompt and the same prompt comes again: then the window moved on, the live state cannot be kept and the checkpoint at pos 15 (window 12..15) is restored (`n_past = 15`). In every case the recomputed output equals a fresh run within the S-32 tolerances. |
| Rationale | Plan 13.3 asks to pin the value after verification; the plan's "`kv_iswa` (with `swa_full`)" for G-17 would suggest that the small SWA cache cannot keep an identical prompt, which the verified rules contradict. |
| Test | `G16.*`, `G17Iswa.*`, `G17IswaEngine.IdenticalPromptRecomputesOneToken` |

### S-61 Testkit and properties for kv_iswa (M8)

| Field | Content |
|---|---|
| Topic | Plan 13.1 (shadow model, op generator, runner, shrinker, engine_sim for every variant) and 13.4 P-SWA-1/2, P-SWA-ATOM, P-ATOM (composite), P-STATE / P-SHIFT on `kv_iswa` |
| llama.cpp | - (babe test infrastructure) |
| babe_kv | (1) `shadow_iswa` models the composite with two `shadow_kv` children and the composite rules written out (S-52 to S-56, S-58); the unified split attempt 1 (sequence sets of shared tokens) takes its ubatches from `batch_allocr`, whose splits are verified separately, every other split is the independent reference. (2) `run_iswa_case` (reached through `run_kv_case` with `kv_case_config::iswa`) compares both children cell by cell, their K/V bytes, the masks of a full and a SWA layer through the composite context, the composite's positions and breakdown, digests after every refused or prepared operation (P-ATOM also when only one child refuses, P-SWA-ATOM with scattered SWA slots), the split attempt, the state I/O of S-55, the K-shift callbacks per child, and that kept contexts are refused after any change (L1) or a new `batch_allocr::init` (L2). P-ISO is not checked for composites (a sequence's visible cells differ per layer). (3) **P-SWA-1** is stated for an engine's use of the memory: "the SWA layers see exactly what a full cache with the window would see" holds only while a sequence is continued where `can_continue_at` allows (after a tail removal behind the window, nothing can restore what the SWA child evicted, G-16); the generator's `swa_engine` mode re-processes such a sequence, and the runner's `check_window` compares, for every token, the SWA child's visible positions with the base child's filtered by the window. That reuse never takes a visible cell is checked for every placement in every mode. (4) **P-SWA-2** compares a toy transformer with mixed layers on `kv_cache_iswa` with `forward_full` (window on the SWA layers) within S-32's tolerances, and checks that the SWA child holds per sequence a gap-free range (I7) of at most its size. (5) **P-SHIFT** on `kv_iswa` uses `swa_full`: a whole-sequence shift equals `forward_full` at the new positions; the context shift is checked through the SWA layer's K (layer 0, which depends only on token and position) against a fresh run, since the later full layer's K/V depend on the dropped context. |
| Rationale | Plan 13.4 and 15 (M8); the oracle must not depend on the order of `kv_cache_iswa`'s own code. |
| Test | `PropIswa.*`, `PropIswaHarness.*` (every iSWA oracle fault is found), `PSwa2.*`, `AllTypes/PShiftIswa.*` |

### S-62 Conformance C-13: bounded `seq_add` and `seq_div` (M8)

| Field | Content |
|---|---|
| Topic | Conformance check C-13 (200 model-based operations); open issue of M6: `seq_add` was only issued with `p1 = -1`, `seq_div` never |
| llama.cpp | - |
| babe_kv | C-13 issues `seq_add(s, p0, p1, d)` with a random end (`-1` or a bounded range, chosen so that no shifted position lands on a kept one) and `seq_div(s, p0, p1, d)` with random ranges and divisors 2..4 (positions may merge, S-24); both are rejected as `unsupported` on shared cells (S-21) and otherwise followed by `init_update` (`no_update` when the range holds no cell of the sequence). The cell model applies the same moves, so wrong `p0` / `p1` / `d` handling in an implementation (also through the C ABI) shows up as wrong positions, used cells or probe results. Memories that cannot shift (`kv_iswa` without equal child sizes) skip both. |
| Rationale | Plan 13.5 C-13 ("model-based operations") should cover every sequence operation an implementation exports. |
| Test | `Matrix/Conformance.Check/*_C13` |

### S-69 Verified corrections of plan section 8 (M9)

| Field | Content |
|---|---|
| Topic | Plan section 8 (`recurrent`): `seq_rm` rule, split of `init_batch`, `seq_keep`, cell fields, size |
| llama.cpp | llama-verification.md part 2, B1, B3, B5, B7, B10. |
| babe_kv | (1) `seq_rm` for `seq >= 0` with a tail at `P`: `0 < p0 <= P < p1` is the refused partial case (plan: `(0 < p0 && p0 < P) \|\| (0 < p1 && p1 <= P)`, the formula before llama.cpp #17009 / #19849); so `seq_rm(s, P, -1)` is false, and prefix or middle ranges (`p1 <= P`) return true without a change. The plan example `seq_rm(0, 9, -1)` after 60 tokens stays false. (2) `init_batch` uses `split_equal(n_ubatch, sequential = true)` (plan: `false`) and `split_seq` with `embd_all`; a token of several sequences therefore needs `embd_all` (otherwise `failed_prepare`). (3) `seq_keep` is spelled out as in B7 (every other state dropped, the kept cell unshared, the head moves back to the first cell without the sequence). (4) The cell has no rollback fields (`rs_*`, `src0`; `n_rs_seq = 0` in llama.cpp's default) and `s_copy` uses -1 for zeroed (S-64). (5) The size `rs_size ? rs_size : max(1, n_seq_max)` with `rs_size >= n_seq_max` is a compatible extension; llama.cpp always uses `max(1, n_seq_max)`. (6) `seq_rm` with `seq < 0` (D3, S-07): the plan's "the range must cover all or nothing (`p0 ≤ 0` and `p1` infinite or beyond all `pos`)" is replaced by the rule of llama.cpp's unreachable branch: only the empty range `p0 == p1` (true, no change) and the whole range `[0, inf)` after normalisation (true, everything dropped) are accepted; a finite `p1` beyond every stored position (`seq_rm(-1, 0, 100)` after 60 tokens) and a non-empty range that covers no state (`seq_rm(-1, 60, -1)`) return false without a change. |
| Rationale | D4: the verified facts override the (tbv) assumptions of the plan. For (6), D3 asks to fix the regression, i.e. to restore the intended semantics that the dead branch of llama.cpp spells out, not to define a new rule: its result does not depend on the stored positions (a caller cannot be surprised by a state that grew in the meantime, and `can_seq_rm` stays a pure function of the arguments), and a whole wipe is `seq_rm(-1, -1, -1)` or `clear()`. |
| Test | `RecurrentSeqRm.Matrix`, `Recurrent.MultiSequenceTokensShareACell`, `Recurrent.SequentialSplitTakesConsecutiveSequences`, `RecurrentSeqOps.SeqKeep`, `Recurrent.SizeTensorsAndInfo`, `Recurrent.BufferHoldsExactlyTheAlignedTensors` |

### S-81 Verified corrections of plan section 9 (M10)

| Field | Content |
|---|---|
| Topic | Plan section 9 (`hybrid`): split, child sizes, failed reads, pure-SWA attention |
| llama.cpp | llama-verification.md part 2, C1, C2, C5, D. |
| babe_kv | (1) The split is `split_equal(n_ubatch, sequential = !unified)` (plan: `false`) with `unified` = one attention stream, `split_seq` with `embd_all`, a single attempt (C2). (2) The recurrent child has `params.rs_cells()` cells like `recurrent` (S-69 (5)). (3) "On an error, both children are cleared for `seq`" is replaced by "both children are unchanged" (S-78, as S-44 / S-55 did for `kv` and `kv_iswa`). (4) A pure-SWA attention part stays one `kv_cache` with the window as the plan says (llama.cpp: `llama_memory_hybrid_iswa` with an empty base, C1 / A7); its window is part of a checkpoint (S-78). |
| Rationale | D4: the verified facts override the (tbv) assumptions of the plan; (3) and (4) are the plan's own decisions (atomicity, plan 4.3). |
| Test | `Hybrid.SplitFollowsLlamaCpp`, `Hybrid.BuildsAnAttentionAndARecurrentChild`, `HybridState.EveryFailedReadLeavesBothChildrenUnchanged`, `HybridState.WindowedAttentionIsPartOfTheCheckpoint` |
