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
| Rationale | Plan 4.1: deterministic and platform-independent. The crosscheck (13.8) reports the deviation from the SIMD path separately. |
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
| Rationale | `rope_spec` (plan 4.3) does not know the YaRN parameters. Whether they are added or rejected in `validate` is decided in M7; until then the scope is recorded here. |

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

### S-07 Recurrent `seq_rm` with `seq_id < 0` (decision D3, to be implemented in M9)

| Field | Content |
|---|---|
| Topic | `memory_recurrent::seq_rm(seq_id, p0, p1)` with `seq_id < 0`; also applies to `memory_hybrid` (and hybrid iSWA), whose `seq_rm` asks the recurrent child first |
| llama.cpp | `llama_memory_recurrent::seq_rm` (`src/llama-memory-recurrent.cpp:202-303`) normalizes `p0 < 0 → 0`, `p1 < 0 → INT32_MAX`, then checks `(uint32_t) seq_id >= n_seq_max` and returns `false`. Since commit b0539c43e (#26756) the cast makes every negative `seq_id` huge, so `seq_rm(-1, …)` **always** returns `false` and changes nothing; the `seq_id < 0` branch ("range must include everything or nothing") is dead code. Hybrid (`src/llama-memory-hybrid.cpp:146-153`) returns `false` as well, because the recurrent child refuses first (llama-verification.md part 2, B5 and C3). This is a regression: the dead branch shows the intended semantics. |
| babe_kv | After the same normalization of `p0`/`p1`, the `n_seq_max`/`size` range check applies only to `seq_id >= 0`. For `seq_id < 0`: an empty range (`p0 == p1`) → `true`, no change; the full range `[0, inf)` → all cells cleared, **all** tails reset to `-1`, `used = 0`, `head = 0`, `true`; any other range → `false`, state unchanged (V2). Hybrid follows the recurrent result: on `false` nothing changes in either child; on `true` the attention child performs `seq_rm(-1, p0, p1)` as usual. |
| Rationale | Decision D3: fix the llama.cpp regression and restore the all-or-nothing intent of the unreachable branch instead of reproducing a guard that rejects every negative `seq_id`. Callers such as a whole-memory wipe via `seq_rm(-1, -1, -1)` keep working on recurrent and hybrid memories. |
| Test | to be added in M9 (recurrent `seq_rm` matrix, P-REC: `seq<0` empty / full / partial range; hybrid `seq_rm(-1, …)` in P-HYB) |

### S-08 `pos_div`: sign of the accumulated K-shift (decision D5, to be implemented in M3)

| Field | Content |
|---|---|
| Topic | `kv_cells::pos_div` and the accumulated `shift` used by the K-shift after `seq_div` |
| llama.cpp | `llama_kv_cells::pos_div` (`src/llama-kv-cells.h:600-614`) does `pos[i] /= d; shift[i] += p_old - pos[i];`, i.e. it accumulates `old - new`, whereas `pos_add` accumulates `new - old`. The K-shift graph rotates by `shift`, so after `seq_div` llama.cpp rotates K in the wrong direction. Before the kv_cells rework the code was `delta += pos - p_old` (new - old); the sign flip came with #13706 and is still present at `32da68d` (llama-verification.md part 1, 2.5). |
| babe_kv | `pos_div` accumulates `shift += new - old`, consistent with `pos_add`. `d <= 0` is rejected with `error(invalid_arg)` (llama.cpp only short-circuits `d == 1`; `d == 0` is UB / SIGFPE there). |
| Rationale | Decision D5: an evident llama.cpp bug is fixed, not reproduced. A shift must always rotate from the old to the new position. Consequence for the crosscheck: K data after `seq_div` + K-shift differs from llama.cpp and is excluded from the byte comparison. |
| Test | to be added in M3 (`kv_cells` unit tests: shift after `pos_div` equals `new - old`; `seq_div` with `d <= 0` throws) |

## Corrected plan expectations

No entries yet (M1).
