# Design

This document summarizes the design of `babe_kv`. The plan in
[`plan.md`](plan.md) is binding; this document records decisions made during
implementation, with a reference to the relevant plan section.

## Overview

See `plan.md`, section 2 (architecture overview).

## Core types

See `plan.md`, section 4, and the M1 implementation notes below.

## Interface `memory_i`

See `plan.md`, section 5 (including contracts V1–V5, L1, L2).

## Implementations

- `kv` (section 6)
- `kv_iswa` (section 7)
- `recurrent` (section 8)
- `hybrid` (section 9)

## Registry and plugins

See `plan.md`, section 11, and [`abi.md`](abi.md).

## Build and tooling

See `plan.md`, section 14.

### Implementation notes M0

- The CMake minimum is 3.25 instead of 3.24, because `FetchContent_Declare(... SYSTEM)`
  keeps the GoogleTest headers out of the strict warning set.
- The presets are called `dev-debug`/`dev-release` (with `-Werror`); `debug` and
  `release` from the plan also exist, without `-Werror`.
- Sanitizer and coverage flags are set globally so that GoogleTest is
  instrumented too (required for TSan).
- Installation and `babe_kvTargets.cmake` come with the first installable
  target (from M1); the config template is already generated in the build tree.

### Implementation notes M1

Core types in `include/babe_kv/` and `src/core/`, reference math in
`ref/` (`babe_kv_ref`). Verified facts on the (tbv) items are in
`llama-verification.md`; deviations in `semantics.md` (S-01 to S-06).

- **Export:** `GenerateExportHeader` generates `babe_kv/export.h` in the build tree
  (`BABE_KV_EXPORT`, empty with `BABE_KV_STATIC_DEFINE`). `babe_kv_static_pic`
  is built from the same sources. Installation and `babe_kvTargets.cmake`
  are now active; `babe_kv_ref` is installed only with `BABE_KV_INSTALL_REF`.
- **Numerics without FMA contraction:** `babe_kv` and `babe_kv_ref` are built with
  `-ffp-contract=off` so that gcc and clang produce the same bits.
- **`fp16.hpp`** is header-only and `constexpr` (integer arithmetic, see
  S-03); the hot-path ops inline the conversion.
- **`dtype.hpp`:** additionally `find_traits` (pointer or `nullptr`),
  `is_valid` and `try_row_bytes` (`std::optional`) as `noexcept` variants
  for the hot path; `traits` and `row_bytes` throw as in the plan.
- **`error`:** The constructor takes `const std::string&`, because
  `std::runtime_error` copies the message anyway. Plus `to_string(errc)`.
- **`allocator_i::release`** is `noexcept`. The heap allocator stores the
  alignment in a prefix, because `release` does not receive it and the
  aligned `operator delete` (checked by ASan) needs it.
  Zero-byte requests return unique pointers. Requests above
  `PTRDIFF_MAX` are `error(oom)`.
- **`buffer`** has a third parameter `buffer_init` (default `zero`).
  `buffer_init::as_allocated` keeps the allocator's contents; this is
  needed by the `poison_allocator` (M4, plan 13.7), whose NaN pattern would
  otherwise be overwritten by the `memset`.
- **`tensor_view`** has default values and helpers (`contiguous`,
  `has_dense_rows`, `nelements`, `nrows`, `row`, `flat_row`).
  `tensor::stream(s)` slices `ne[2]` and returns a view with
  `data == nullptr` for an invalid `s` (the hot path does not throw). All sizes
  are multiplied with overflow checks (`detail::checked_mul`, limit `PTRDIFF_MAX`);
  element and row counts must fit in `int64_t` (`detail::element_counts_fit`);
  see S-06. `is_contiguous` matches `ggml_is_contiguous` exactly (`nb[0]`
  does not matter either if `ne[0]` is exactly one block).
- **`ops`** return `[[nodiscard]] bool` instead of `void`: all shapes and indices
  are checked first; on `false`, `dst` is unchanged. Rows are addressed flatly via
  `ne[1..3]` (row `r = i1 + ne1·(i2 + ne2·i3)`), so that both views of a single
  stream and indices across all streams work.
  Element accesses go through `memcpy`, so views need not be naturally
  aligned. q8_0 destinations are quantized block by block via a local block.
  `set_cols` (transposed V) supports only f32/f16 as the destination.
- **`ref::attention`** takes K/V as a `tensor_view` in the `get_k` shape
  `{head_dim, n_head_kv, n_kv}`. V may be transposed via strides
  (f32/f16). `dense` reads all entries (0·NaN = NaN as proof of the
  zeroing), `skipping` never touches masked entries. A fully masked row
  yields NaN in `dense` and 0 in `skipping`.
- **Config package:** `babe_kvTargets.cmake` is included without `OPTIONAL`
  (if the file is missing, `find_package` fails); `find_dependency(Threads)`
  only comes with the first target that links Threads (M6).
- **Plugin link flags:** `babe_kv_add_plugin` omits `--no-undefined` for Clang
  with sanitizers (S-05). `tests/plugin` already builds a smoke module
  via `babe_kv_add_plugin` and loads it with `dlopen`, so that link problems with
  the plugin flags show up before M6.
- **`ref::rope`** is already included in M1 (parameters as a separate struct
  `ref::rope_params`); the overload with `rope_spec` as a `shift_fn` follows in M7.
- **G-12** compares against `tests/data/g12_attention.bin`, which
  `tests/data/gen_g12_attention.py` generates with numpy (float64). The inputs
  are exact in f32 and therefore reproducible.
- **Local sanitizers:** clang ASan needs `libclang-rt-18-dev`, which is missing
  locally; locally gcc ASan/UBSan and clang without sanitizers run, CI covers clang ASan.

### Implementation notes M2

Model description, params, batches and splits: `model_spec.hpp`,
`params.hpp`, `memory.hpp` (subset), `batch.hpp`, `batch_allocr.hpp` in
`include/babe_kv/`, sources in `src/core/` and `src/batch/`; the
`babe_kv_policies` library starts with `policies/include/babe_kv/policies/sizing.hpp`.
Deviations: `semantics.md` S-09 to S-17. Rules in detail: `policies.md`.

- **`memory_i` subset (`memory.hpp`):** `batch_allocr::init` takes a
  `const memory_i*`, as in the plan. M2 declares `memory_info` (complete, plan
  section 5) and `memory_i` with only `info()`, `seq_pos_min` and
  `seq_pos_max` (pure virtual, out-of-line destructor as the key function).
  `info().n_stream` drives the "one sequence per token" rule for non-unified
  memories. M3 adds the remaining members; the only implementation in M2 is
  the test fake `tests/support/fake_memory.hpp`, which M3 has to extend.
- **`batch_allocr`** is a pimpl (`std::unique_ptr<impl>`), non-copyable and
  movable; moving keeps ubatches valid, a moved-from allocator is empty and
  can be `init`ed again. The arena is a `std::pmr::monotonic_buffer_resource`;
  every ubatch array (including the `seq_id` pointer array and the seq id
  data it points to, and `seq_idx` with `max_seq` entries) is allocated
  there and released only by `init`/`ubatch_reserve`. Repeated
  `split_reset` + splitting therefore grows the arena until the next `init`.
- **`init` copies the batch** (positions, seq ids, outputs), so the engine's
  arrays need not outlive the call. Errors: `invalid_arg` for `n_seq_max`
  outside `[1, max_seq]`, `invalid_batch` for the batch content; after a throw
  the allocator is empty.
- **`out_ids()`** exposes llama's `get_out_ids` (batch indices of the outputs
  in ubatch order).
- **Splits** are ports of llama.cpp's algorithms including `n_keep_tail`
  (`split_equal(n_ubatch, sequential, n_keep_tail = 0)`), with the two fixes
  S-11 (at most `n_ubatch` sets) and S-12 (per-sequence order with partially
  overlapping sequence sets). `n_ubatch == 0` is `invalid_arg`.
  `split_simple` skips used tokens (llama.cpp assumes they are a prefix).
- **`model_memory_spec`:** `classify()` throws `invalid_arg` for a layer kind
  between `recurrent` and `vendor_begin`; layers of kind `none` are ignored.
  `fingerprint()` is documented in `state-format.md` ("Model fingerprint").
  `estimate_bytes()` validates first and throws `unsupported` for `custom`.
  `transformer()` sets `arch = "transformer"` and no RoPE.
- **`memory_params::validate`** uses `unsupported` (not `invalid_arg`) for the
  reserved v0.1 features (`n_pos_per_token > 1`, `kv_reuse_from`, RoPE modes
  other than NORM/NEOX), matching the decision table of the plan. Extra checks
  beyond plan 10.1: `n_kv_pad >= 1`, valid dtypes, attention shapes, SWA
  window present for `attn_swa` layers, RoPE parameters, option key format.
  Helpers: `n_stream()`, `rs_cells()`, `check_known_options()`.
- **`chunk_sizes`** lives in the core (`batch_allocr.hpp`) as in plan 4.4.
- **Header check:** `tests/unit` builds one generated translation unit per
  public header (`babe_kv_header_check`), so every header must be
  self-contained.

### Implementation notes M3

Memory interface (`memory.hpp`, `io.hpp`), `kv_cells` and the metadata side of
`kv_cache` in `src/kv/`. Deviations and verified corrections: `semantics.md`
S-18 to S-27 (and S-08, now implemented).

- **`memory.hpp`** follows plan section 5. Additions: `combine()`/`is_fail()`
  (llama's status helpers, for composites), `to_string(memory_status)`;
  `state_size` has a default implementation (`counting_writer`); the
  interfaces are non-copyable. `detail::seq_op`/`composable_i` live at the end
  of `memory.hpp` (no separate `detail/composable.hpp`).
- **`io.hpp`:** `io_write_i`/`io_read_i` with `buffer_writer`,
  `buffer_reader` and `counting_writer`; file streams come with the state
  format (M7).
- **`kv_cells`:** the sequence bitset is `seq_set` (4 × `uint64_t` with
  `popcount`/`countr_zero` iteration); per-sequence positions are
  `std::set<std::pair<pos, cell>>` like llama.cpp (S-24). Preconditions throw
  instead of asserting (S-25). A friend `test::kv_cells_access` lets the unit
  tests corrupt internals to prove that every invariant check fires.
- **`kv_cache`:** one 64-byte aligned buffer holds all K/V tensors
  (`cache_k_l<il>`, `cache_v_l<il>`); `get_breakdown()` reports the tensor
  bytes without alignment padding, so it equals `estimate_bytes`.
  `prepare()` keeps an undo log (slot cells, or a full stream snapshot as
  soon as a slot reuses an occupied cell) and restores heads and the I7
  bookkeeping, so `init_batch` never changes `state_digest` (S-18).
  I7 is checked through a per-sequence "SWA floor" (highest evicted
  position); it is reset when the sequence is emptied, shifted or copied
  into. A mutation counter (`generation()`) makes stale contexts refuse
  `apply()`.
- **`kv_cache_context`:** batch, update (K-shift through `kv_cache::update`)
  and reservation (`init_full`, which owns its `ubatch_reserve` allocator)
  contexts. `stream_tokens`/`slot_indices`/`get_n_kv`/`set_input_kq_mask` are
  complete; `cpy_k`/`cpy_v`/`get_k`/`get_v` return failure until M5, the
  state I/O throws `error(unsupported)` until M7 (`state_write` already
  throws `pending_update` first, V5).
- **`state_digest`:** a word-wise 64-bit hash (FNV-style multiply plus a
  splitmix finaliser) over cell metadata, heads, SWA floors and all tensor
  bytes; only compared within one process.

