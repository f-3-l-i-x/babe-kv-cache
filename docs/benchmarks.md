# Benchmarks (M11)

`babe-kv-bench` measures the hot paths that plan section 15 (row M11) names
(`find_slot` at 128k cells, KQ mask construction, `cpy_k` throughput) plus the
other large-cache operations an engine calls per batch or per request:
`init_batch` + `apply` (fresh, steady decode, SWA wrap-around), the sequence
operations, state I/O and the `kv_iswa` prefill whose dry run keeps a
per-cell undo log (docs/design.md, implementation notes M10 (second review)).
The numbers are single-threaded (babe_kv has no threads).

## Building and running

```sh
cmake --preset dev-release -DBABE_KV_BENCHMARKS=ON
cmake --build --preset dev-release --target babe-kv-bench
build/dev-release/bench/babe-kv-bench --json bench.json    # all cases, about 15 seconds
build/dev-release/bench/babe-kv-bench --filter mask/ --filter cpy/k_f16
build/dev-release/bench/babe-kv-bench --list
build/dev-release/bench/babe-kv-bench --smoke              # every case once (CI)
```

Option `BABE_KV_BENCHMARKS` (default off); measure in a Release build. The
CI job `bench-smoke` builds the benchmarks (gcc 13, Release) and runs
`--smoke`: every case once with 8192 cells and the JSON output checked for
results. It does not compare timings (shared runners are too noisy); the
lint job compiles and checks the sources with clang-tidy.

Options: `--filter <substr>` (repeatable) selects the cases whose name
`suite/case` contains the substring; `--reps N` kept samples per case
(default 5); `--warmup N` discarded samples (default 1); `--min-time-ms X`
calibration target per sample (default 20 ms); `--iters N` a fixed number of
operations per sample instead of the calibration; `--cells N` the cell count
of the large-cache cases (default 131072, minimum 8192); `--json <file>`.

## Harness

A small in-repo harness (`bench/harness.{hpp,cpp}`, no third-party
dependency). A suite sets up its cache once and measures its cases with
`runner::measure(name, op[, reset], info)`:

- **Calibration:** the operations per sample grow until a sample takes the
  target time (measured or wall time, so that a slow reset also stops it).
- **Warm-up and repetitions:** `warmup` samples are discarded, `reps`
  samples are kept; the result is the **median** and the **minimum** of the
  nanoseconds per operation over the kept samples.
- **Reset:** an operation that changes the state it needs (a decode, a
  `seq_cp`) has a reset that restores it (`seq_rm`, `clear`); then every
  operation is timed on its own (`steady_clock` around it) and the reset
  runs untimed.
- **Rates:** per case the items of one operation (tokens, cells, mask
  elements) give ns per item, and the bytes give GB/s (`bytes / ns`).
- **Output:** a table on stdout and, with `--json`, a document with the
  machine (CPU model, logical CPUs), the build (compiler, build type), the
  options and per case `iters`, `reps`, `median_ns_per_op`, `min_ns_per_op`,
  `items_per_op`, `bytes_per_op`, `median_ns_per_item`, `median_gb_per_s`
  and a note (shape, dtype, fill level).

## Cases

Metadata-heavy cases use 2 layers with one KV head of dim 32 (f16), so that
the cell count dominates; data-heavy cases use 8 KV heads of dim 128
(`n_embd_gqa` 1024, a Llama-3-8B-like layer). Decodes go through
`batch_allocr::init` + `init_batch` + `apply` of every ubatch (what
`llama_context::decode` does without the graph); prefills use batches of
2048 tokens and `n_ubatch` 512.

| Suite | Cases |
|---|---|
| `slot` | `find_slot` on an empty cache (1 and 512 tokens), behind 131 008 used cells, and over a fragmented full cache (2 free cells a quarter of the stream apart: the ring search walks 32k cells); decode of 512 tokens into an empty cache; a full 128k prefill; steady 1-token decode with 131 008 of 131 072 cells used; a pure-SWA cache (window 4096) that wrapped around, 1 and 512 tokens per decode (every token reuses a masked cell) |
| `mask` | `set_input_kq_mask` with `n_kv` = 131 072 for ubatches of 1, 32 and 512 tokens, causal and SWA (window 4096) |
| `cpy` | `cpy_k` into f32, f16 and q8_0 caches, `cpy_v` into f16 rows, transposed f16 and f32 (`v_trans`), 512 tokens and 1 token, f32 input |
| `seq` | unified cache of 131 072 cells with 131 056 used: `seq_cp` of every cell, `seq_add` of every cell, `seq_rm` of a sequence on every cell, `seq_rm` of the upper half, `seq_pos_max`, `can_seq_rm`; `seq_cp` between two streams of 16 384 cells (all K/V bytes of 2 layers) |
| `state` | `state_write` / `state_read` of 16 384 cells (2 layers, f16 and q8_0) into a new `buffer_writer`, into a preallocated sink, from memory; `state_size` |
| `prefill` | `kv_iswa` (one full and one SWA layer, window 4096, SWA child of 4608 cells) and plain `kv` at 131 072 cells: a whole prefill of 98 304 tokens, `init_batch` alone for a 2048-token batch at 98 304 tokens (the dry run), `init_batch` + `apply` of that batch, a 1-token decode there |

## Baseline (v0.1.0)

Machine: Intel Xeon @ 2.30 GHz (KVM guest, 4 vCPUs, 2 MB L2 per core,
AVX-512 available but not used: no `-march`), 15 GB RAM, Linux 6.18.
Build: gcc 13.3.0, preset `dev-release` (Release, `-O3`), default options
(5 kept samples, 1 warm-up, 20 ms per sample). Medians and minima per
operation; the rate is computed from the median.

| Case | Median | Min | Rate | Setup |
|---|---|---|---|---|
| `slot/find_slot_fresh_ub1` | 38.5 ns | 38.3 ns | 38.5 ns/token | 131 072 cells, 0 used |
| `slot/find_slot_fresh_ub512` | 931.6 ns | 929.2 ns | 1.82 ns/token | 131 072 cells, 0 used |
| `slot/find_slot_near_full_ub1` | 38.4 ns | 38.3 ns | 38.4 ns/token | 131 008 used, head behind the used cells |
| `slot/find_slot_scan_ub2` | 45.05 us | 45.02 us | 1.4 ns per scanned cell | 131 070 used, free cells 32 768 and 65 536, head 32 768 |
| `slot/decode_fresh_ub512` | 80.47 us | 77.80 us | 157 ns/token | 0 used |
| `slot/prefill_full` | 59.22 ms | 59.00 ms | 452 ns/token | 131 072 tokens |
| `slot/decode_near_full_1tok` | 1.05 us | 1.04 us | | 131 008 used |
| `slot/swa_wrap_1tok` | 1.29 us | 1.24 us | | pure SWA, window 4096, stream full |
| `slot/swa_wrap_ub512` | 203.91 us | 197.88 us | 398 ns/token | pure SWA, window 4096, stream full |
| `mask/causal_ub1` | 274.46 us | 274.18 us | 2.09 ns/elem, 1.91 GB/s | n_kv 131 072, 1 token |
| `mask/causal_ub32` | 2.10 ms | 2.06 ms | 0.50 ns/elem, 7.98 GB/s | 32 tokens |
| `mask/causal_ub512` | 56.24 ms | 56.03 ms | 0.84 ns/elem, 4.77 GB/s | 512 tokens (256 MiB mask) |
| `mask/swa_ub1` | 266.61 us | 266.40 us | 2.03 ns/elem, 1.97 GB/s | window 4096, 1 token |
| `mask/swa_ub32` | 1.78 ms | 1.76 ms | 0.43 ns/elem, 9.41 GB/s | 32 tokens |
| `mask/swa_ub512` | 55.29 ms | 54.42 ms | 0.82 ns/elem, 4.85 GB/s | 512 tokens |
| `cpy/k_f32_ub512` | 173.73 us | 172.61 us | 12.07 GB/s | f32 input [1024, 512] |
| `cpy/k_f32_ub1` | 83.9 ns | 83.6 ns | 48.81 GB/s | [1024, 1] |
| `cpy/k_f16_ub512` | 587.50 us | 586.83 us | 3.57 GB/s | into f16 |
| `cpy/k_f16_ub1` | 1.09 us | 1.07 us | 3.77 GB/s | |
| `cpy/k_q8_0_ub512` | 1.43 ms | 1.40 ms | 1.46 GB/s | into q8_0 |
| `cpy/k_q8_0_ub1` | 2.71 us | 2.70 us | 1.51 GB/s | |
| `cpy/v_f16_ub512` | 586.76 us | 584.05 us | 3.57 GB/s | V rows, f16 |
| `cpy/v_f16_ub1` | 1.07 us | 1.07 us | 3.83 GB/s | |
| `cpy/v_trans_f16_ub512` | 796.31 us | 790.87 us | 2.63 GB/s | transposed V, f16 |
| `cpy/v_trans_f16_ub1` | 13.5-32.2 us (*) | | 0.30-0.13 GB/s | range over separate runs |
| `cpy/v_trans_f32_ub512` | 530.78 us | 519.86 us | 3.95 GB/s | transposed V, f32 |
| `cpy/v_trans_f32_ub1` | 5.6-12.7 us (*) | | 0.73-0.32 GB/s | range over separate runs |
| `seq/cp_all` | 17.60 ms | 17.34 ms | 134 ns/cell | unified, 131 056 used |
| `seq/add_all` | 19.10 ms | 19.08 ms | 146 ns/cell | |
| `seq/rm_all` | 2.26 ms | 2.20 ms | 17.2 ns/cell | |
| `seq/rm_tail_half` | 2.02 ms | 2.01 ms | 30.9 ns/cell | 65 528 cells removed |
| `seq/pos_max` | 4.9 ns | 4.8 ns | | |
| `seq/can_seq_rm_tail_half` | 2.5 ns | 2.4 ns | | one call; O(1) for `kv_cache` (checks the id only) |
| `seq/cp_stream` | 25.15 ms | 24.77 ms | 5.34 GB/s | 16 384 cells, 2 layers f16 (134 MB) |
| `state/write_f16` | 103.19 ms | 101.10 ms | 1.30 GB/s | 134 414 408 bytes, new `buffer_writer` |
| `state/write_prealloc_f16` | 21.68 ms | 21.42 ms | 6.20 GB/s | preallocated sink |
| `state/read_f16` | 106.63 ms | 105.98 ms | 1.26 GB/s | from memory |
| `state/size_f16` | 202.83 us | 202.22 us | | counting writer |
| `state/write_q8_0` | 49.58 ms | 49.12 ms | 1.44 GB/s | 71 499 848 bytes |
| `state/write_prealloc_q8_0` | 6.95 ms | 6.72 ms | 10.29 GB/s | |
| `state/read_q8_0` | 55.61 ms | 54.59 ms | 1.29 GB/s | |
| `state/size_q8_0` | 208.75 us | 207.66 us | | |
| `prefill/iswa_full` | 104.04 ms | 104.01 ms | 1058 ns/token | 98 304 tokens |
| `prefill/iswa_batch_init_2048` | 1.49 ms | 1.48 ms | 726 ns/token | at 98 304 tokens, dry run only |
| `prefill/iswa_batch_apply_2048` | 1.61 ms | 1.59 ms | 786 ns/token | `init_batch` + `apply` |
| `prefill/iswa_decode_1tok` | 1.68 us | 1.67 us | | |
| `prefill/kv_full` | 40.83 ms | 40.23 ms | 415 ns/token | 98 304 tokens |
| `prefill/kv_batch_init_2048` | 541.12 us | 533.82 us | 264 ns/token | dry run only |
| `prefill/kv_batch_apply_2048` | 867.21 us | 865.86 us | 423 ns/token | `init_batch` + `apply` |
| `prefill/kv_decode_1tok` | 986.4 ns | 980.7 ns | | |

(*) The single-token transposed-V cases do not reproduce across process
runs: the median of one run ranged from 13.5 to 32.2 us (f16) and from 5.6
to 12.7 us (f32) over 9 separate runs of the same binary, while within each
run median and minimum differ by less than 1 %. The table gives that range,
not one run. The likely cause is the power-of-two row stride
(`kv_size * es` = 8 or 16 KiB at 4096 cells): the 1024 stores of a token
land in a few sets of the physically indexed L2, so the cost depends on
where the pages are placed in physical memory, which changes from run to
run. Compare these cases only over several separate runs.

Reading the numbers: a 1-token decode at 128k cells costs about 1 us of
cache bookkeeping (`kv`) and 1.7 us (`kv_iswa`); the KQ mask of a decode
token over 128k cells 0.27 ms; writing one token's K of a 1024-wide f16
layer 1.1 us. A 2048-token prefill batch spends most of its cache time in
the dry run of `init_batch` (below).

## Hot-path fixes found by the benchmarks

Measured with the same harness and options against the library before the
fix (same machine and build; `before` = commit 8710088). The results are
unchanged, the tests named guard them.

| Case | Before | After | Speed-up | Change |
|---|---|---|---|---|
| `mask/causal_ub1` | 1.01 ms | 274.46 us | 3.7x | mask (1) |
| `mask/causal_ub32` | 34.11 ms | 2.10 ms | 16x | mask (1) |
| `mask/causal_ub512` | 543.90 ms | 56.24 ms | 9.7x | mask (1) |
| `mask/swa_ub1` | 1.05 ms | 266.61 us | 3.9x | mask (1) |
| `mask/swa_ub32` | 34.03 ms | 1.78 ms | 19x | mask (1) |
| `mask/swa_ub512` | 544.77 ms | 55.29 ms | 9.9x | mask (1) |
| `cpy/k_f16_ub512` | 2.60 ms | 587.50 us | 4.4x | fp16 (2) |
| `cpy/k_f16_ub1` | 1.61 us | 1.09 us | 1.5x | fp16 (2) |
| `cpy/v_f16_ub512` | 2.59 ms | 586.76 us | 4.4x | fp16 (2) |
| `cpy/k_q8_0_ub512` | 2.21 ms | 1.43 ms | 1.5x | q8_0 (3) |
| `cpy/k_q8_0_ub1` | 3.96 us | 2.71 us | 1.5x | q8_0 (3) |
| `cpy/v_trans_f16_ub512` | 31.28 ms | 796.31 us | 39x | set_cols (4), fp16 (2) |
| `cpy/v_trans_f32_ub512` | 21.97 ms | 530.78 us | 41x | set_cols (4) |
| `slot/find_slot_scan_ub2` | 623.49 us | 45.05 us | 14x | find_slot (5) |
| `slot/find_slot_fresh_ub512` | 1.66 us | 931.6 ns | 1.8x | find_slot (5) |

1. **KQ mask** (`kv_cache_context::set_input_kq_mask`): per element it
   called the out-of-line, index-checking `kv_cells` accessors
   (`is_empty`, `seq_has`, `pos_get`) and `is_masked_swa` (7-8 ns per
   element). Now it walks the columns in blocks of 256: per block and
   sequence it gathers the positions of the cells that hold the sequence
   (`kv_cells::positions()` / `seq_sets()`, new `noexcept` span accessors),
   and per row it compares them with the token's visible window, the causal
   rule and every SWA type folded into one interval `[lo, hi]`, a loop the
   compiler vectorises. Test: `KvCacheMask.MatchesTheCellwiseDefinition`
   (random states over three column blocks, shared cells, holes,
   interleaved sequences, padded `n_kv`, all window types and flags, bit for
   bit against the cell-wise definition) and the existing `KvCacheMask.*`,
   golden and P-EQ tests.
2. **fp16** (`fp32_to_fp16`): the round-to-nearest-even step of the normal
   range was a data-dependent branch, mispredicted on about half of all
   random inputs. It is now branch-free (`(ax - 0x38000000 + 0xFFF + lsb) >>
   13`). Tests: `Fp16.*` (two oracles), the crosscheck against ggml for all
   2^32 inputs.
3. **q8_0** (`quantize_row_q8_0`): `roundf` was a libm call per element (no
   SSE4.1 at the baseline ISA). It is now an exact inline rounding (the
   truncation and the fraction `x - trunc(x)` are exact for `|x| < 2^31`),
   with the same out-of-range result as before (S-01). Tests: `Q8_0.*`,
   `Q8_0Ref.*` (the ggml transcription), `python.test_q8_0`, the
   crosscheck (268M values bit-identical with `quantize_row_q8_0_ref`).
4. **Transposed V** (`ops::set_cols`): one store per element with the row
   stride `kv_size * es` between consecutive elements of a token (a new
   cache line, and at 4096 cells a new page, per element). Now it writes a
   block of 64 tokens dimension by dimension, so that consecutive slot
   cells give consecutive stores. The 1-token case keeps the strided
   stores (inherent to the layout, as in llama.cpp): for one token the old
   and the new code make the same sequence of stores, so the table has no
   `*_ub1` row for this change (its timings vary between runs, see the
   baseline note). Test:
   `SetColsTest.ManyTokensInBlocksAndAnyCellOrder` (150 tokens, cells out of
   order in two streams) and the existing `SetCols*`, `KvData.*`, `PEqLayout.*`.
5. **find_slot**: the ring search called `kv_cells::is_empty`,
   `seq_count`, `seq_get`, `seq_pos_max` and `is_masked_swa` for every
   occupied cell, also in a cache without a window, where an occupied cell
   is never reusable. It now reads the positions span and checks reuse only
   with a window (20 ns -> 1.4 ns per scanned cell). Tests: every
   `KvCache*`, `GoldenKv*`, P-MB, P-SWA and conformance test.

## Known costs (v0.2 work)

- **Dry run of `init_batch`** (`kv_cache::prepare`): placing and undoing
  the ubatches before the last one costs more than applying all of them
  (2048-token batch at 98k tokens: 1.49 ms of 1.61 ms for `kv_iswa`, 0.54
  of 0.87 ms for `kv`). callgrind attributes most of it to the red-black
  trees of the cell index (`std::set` per sequence and the used set: insert,
  erase, rebalance), the node pool (`malloc` / `free` of index nodes for
  every dry run) and `__popcountdi2` (`seq_set::count` without `popcnt` at
  the baseline ISA). Options: keep the node pool between dry runs, a flat
  index (sorted vectors or a bitmap per sequence), skip the undo log when
  the placements cannot interact (no SWA reuse, no eviction).
- **`seq_cp` / `seq_add` of every cell** (134-146 ns per cell): the same
  index maintenance per cell.
- **State I/O** through `buffer_writer` / `state_read`: the library writes
  at 6-10 GB/s into a preallocated sink; a new `buffer_writer` (vector
  growth, page faults) and the staging of `state_read` (every payload is
  read into staging vectors first for the atomic read, S-44, with a vector
  of sequence ids per cell) bring it to 1.3 GB/s. Options: a size hint
  (`state_size()` then reserve), staging without zero-fill and without a
  per-cell vector.
- **q8_0 quantization** (1.5 GB/s): the `amax` reduction follows ggml's
  `MAX` order with NaN (S-01), which keeps the compiler from vectorising it;
  a vectorised version must keep that order.
- **Mask of a single token** (2 ns per cell): gathering the cells of the
  sequence dominates; a per-sequence bitmap of the cells would make it a
  sequential read.
- **Transposed V of a single token** (about 6-32 us for 1024 elements,
  varying between runs): one cache line per element, inherent to the
  layout; engines that can use flash attention keep V in rows
  (`v_trans = false`).
