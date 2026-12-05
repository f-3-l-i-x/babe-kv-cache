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
  `ref::rope_params`). The `shift_fn` of M7 is `babe::kv::rope_shift_fn` in
  the core (see the M7 notes), checked against this oracle.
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
  `buffer_reader`, `file_writer`, `file_reader` and `counting_writer`;
  `io_read_i::commit_point()` marks the point of `state_read` after which the
  memory changes (the envelope checks its trailer there, S-44).
- **`state.hpp`** (M7): the host envelope (`save_state`, `load_state`,
  `saved_state_size`, `verify_state_blob`, header encoding, CRC-32, params
  digest); `state-format.md`, S-45.
- **`kv_cells`:** the sequence bitset is `seq_set` (4 × `uint64_t` with
  `popcount`/`countr_zero` iteration); per-sequence positions are
  `std::set<std::pair<pos, cell>>` like llama.cpp (S-24). Preconditions throw
  instead of asserting (S-25). A friend `test::kv_cells_access` lets the unit
  tests corrupt internals to prove that every invariant check fires.
  Removals only erase index nodes and `pos_add` / `pos_div` re-key them in
  place, so none of them allocates; `pos_set` / `seq_add` can take their
  node from a `node_pool` reserved in advance (S-87).
- **`kv_cache`:** one 64-byte aligned buffer holds all K/V tensors
  (`cache_k_l<il>`, `cache_v_l<il>`); `get_breakdown()` reports the tensor
  bytes without alignment padding, so it equals `estimate_bytes`.
  `prepare()` keeps an undo log of the cells its dry run changes (see "Dry
  run" in the M10 review notes) and restores cells, flags, heads and the I7
  bookkeeping without allocating, so `init_batch` never changes
  `state_digest` (S-18), also when it runs out of memory. `apply_ubatch`
  and the sequence operations allocate everything before their first
  change (a `node_pool`, a plan of the operation), so a failed allocation
  leaves the cache unchanged (S-87).
  I7 is checked through a per-sequence "SWA floor" (highest evicted
  position); it is reset when the sequence is emptied, shifted or copied
  into. A mutation counter (`generation()`) makes stale contexts refuse
  `apply()`.
- **`kv_cache_context`:** batch, update (K-shift through `kv_cache::update`)
  and reservation (`init_full`, which owns its `ubatch_reserve` allocator)
  contexts. `stream_tokens`/`slot_indices`/`get_n_kv`/`set_input_kq_mask` are
  complete; `cpy_k`/`cpy_v`/`get_k`/`get_v` returned failure until M5.
- **State I/O of `kv_cache`** (M7): the payload `babe.kv.1` follows
  llama.cpp's layout; `state_read` stages the whole payload (cells and K/V
  rows), places the cells on the live tables with an undo snapshot, passes
  the commit point and only then commits, so every failure leaves the cache
  unchanged (S-44). `state_write` throws `pending_update` with a pending
  shift (V5).
- **`state_digest`:** a word-wise 64-bit hash (FNV-style multiply plus a
  splitmix finaliser) over cell metadata, heads, SWA floors and all tensor
  bytes; only compared within one process.


### Implementation notes M4

The testkit lives in `testkit/` (headers `babe_kv_testkit/*.hpp`, target
`babe_kv_testkit`, built only with the tests and never installed). Property
tests are in `tests/property/` (ctest label `property`), G-14 in
`tests/golden/`, unit tests of the testkit in `tests/unit/testkit_test.cpp`.
Corrected plan expectations: `semantics.md` S-31.

- **`shadow_kv`** (`shadow_model.hpp`) is the reference model of the kv
  metadata: per stream a plain array of cells (position, sorted sequence
  list, accumulated shift, payload id), the heads and the pending-shift flag.
  Every operation is a direct loop over the cells written from the documented
  semantics (plan 6.2, S-08, S-18 .. S-29); it predicts the error code or
  status of every operation, the split-independent batch validation (S-09,
  S-16) and the exact placement of every ubatch with a reference ring search
  (start at the head, or 0 if `head > used + 2n`; first `n` usable cells in
  ring order, or the first non-wrapping block with `require_contiguous`;
  usable = empty or SWA-masked for every owner). The model resolves
  automatic positions itself and splits the batch with its own reference
  split (`reference_split`, plain loops written from plan 4.4, S-11 and
  S-27: `split_simple` with one stream, `split_seq` with `embd_all`,
  otherwise `split_equal(n_ubatch, sequential)`); `batch_allocr` is used only
  on the implementation side, and the runner compares every ubatch of the
  context with the model's (batch index, output flag, position and sequence
  ids of every token, `n_seqs`, `n_seqs_unq`, `equal_seqs`). The oracle fault
  `split_short` proves that the comparison is not vacuous. The payload ids
  are carried for the K/V checks of M5 (`h(payload, il, d)`).
- **`kv_runner`** executes an op sequence against a `kv_cache` and the model
  and compares, after every op and every applied ubatch, every cell, head,
  used count, shift and `seq_pos_min/max`, the stream maps, `n_kv` and the
  complete KQ mask (causal and non-causal, `row_stride > n_kv`), plus V1
  (digest unchanged by `init_batch`), V2 / P-ATOM (digest unchanged by every
  failing op), V3, V4, V5 (`state_write` throws `pending_update` exactly
  while a shift is pending; otherwise the real `state_write` runs after every
  op and must match `state_size`; after `failed_prepare` its bytes must be
  unchanged, V1), the `shift_fn` deltas of `init_update`, the
  composite dry run `check_seq_op` and, for P-RING, "failed_prepare ⇔ some
  stream has fewer free cells than tokens" (without SWA / contiguity). It
  returns the first failure with a check id instead of using gtest, so the
  shrinker can re-run it.
- **`op_generator`** keeps its own `shadow_kv` while generating: batches
  continue every sequence, shared tokens are only generated for sequences in
  sync, ranges lie around the stored positions; context shifts (seq_rm +
  seq_add + update) and a share of deliberately invalid ops (bad ids,
  positions, partial cross-stream copies, seq_add on shared cells,
  `n_ubatch` too large) exercise the error paths. Random numbers come from a
  splitmix64 generator with integer-only helpers, so a seed reproduces the
  same ops with every compiler and standard library. Position arithmetic is
  done in 64 bits and saturates at `max_pos + 1` (a deliberately invalid
  position) instead of overflowing. Since M7 the op kinds `state_rt`
  (save, optionally truncate or damage, load into the same or another
  sequence) and `checkpoint` (save into a slot, restore later) run through
  the host envelope; their generator weights are 0 by default (the earlier
  properties keep their op sequences), P-STATE and the loopback test enable
  them (S-46).
- **`shrinker`**: Zeller's ddmin over the ops (keeping the same check id),
  then over the tokens of every decode, then simplification of the decode
  options; `kv_reproducer()` prints a GoogleTest case in terms of the testkit
  API (the printer's output is itself compiled in `testkit_test.cpp`).
- **Property driver** (`property.hpp`): case `i` uses seed
  `BABE_KV_SEED + i` (default fixed), `BABE_KV_PROP_ITERS` cases per test
  (default 200; nightly 20 000). A failure reports the case seed with a rerun
  hint (`BABE_KV_SEED=<case seed> BABE_KV_PROP_ITERS=1`), the configuration,
  the minimised ops and the reproducer. Coverage counters (`run_stats`) are
  asserted when at least 100 cases ran. `PropHarness.*` runs the properties
  with deliberately wrong oracles (`shadow_fault`) and requires detection
  and a reproducer of at most 8 ops.
- **`engine_sim`** drives a `memory_i` like llama-server (S-31): slot
  selection by similarity, prompt reuse (until the M7 policy helpers:
  `seq_rm(slot, n_past, -1)`, clear on refusal), `n_batch` rounds with the
  server's retry rule, and `llama_context::decode` (pending update first,
  then `init_batch` and `apply()` of every ubatch).
- **`poison_allocator`** fills fresh memory with `0xFF` (NaN in f32, f16 and
  as a q8_0 scale), reports `returns_zeroed() == false`, zeroes on
  `discard()`, counts allocations and injects OOM (`fail_after`,
  `fail_above`). A cache on it must show no poison after construction.

### Implementation notes M5

The tensor data of the standard cache, the toy transformer and the data
properties. Deviations: `semantics.md` S-32 (P-EQ tolerances), S-33 (data
path and V layout), S-34 (no Hadamard rotation of quantized K/V), S-35
(transposed V with the widest layer's row count), S-36 (`n_kv_pad` default)
and S-37 (G-01c).

- **Data path (`kv_cache_context`):** `cpy_k`/`cpy_v` write the K/V rows of
  the current ubatch right away. Group `g` of a slot holds the ubatch tokens
  `[g·n, (g+1)·n)`, so every group is one `ops::set_rows` (or `ops::set_cols`
  for transposed V) of a row range of the input into its stream; the shapes
  of all groups are equal, so a refused write never leaves a partial one
  behind. Inputs: `{n_embd_gqa, n_tokens}` or `{head_dim, n_head_kv,
  n_tokens}` with packed heads, f32 or f16, any token stride. `get_k`/`get_v`
  (`kv_cache::k_view`/`v_view`) describe the cells `[0, n_kv)` of one stream
  with ggml strides; transposed V keeps the logical shape `{head_dim,
  n_head_kv, n_kv}` with permuted strides. Writes and views need an applied,
  current context (`data_ready()`: not stale by `generation()`, allocator
  epoch alive); `init_full` gives read-only views of all cells. Copies
  between streams (`seq_cp`) copy the whole stream of every layer at once
  (since M3); `clear(true)` zeroes through `allocator_i::discard`.
- **`ref::toy_transformer`** (`babe_kv_ref`): pre-norm attention + tanh-MLP
  blocks with RoPE and GQA, weights from a splitmix64 stream.
  `forward_full()` is the cache-free oracle (all tokens of one sequence per
  layer, causal and optional SWA mask written from the definition);
  `decode()` drives any `memory_i` like `llama_context::decode`
  (`batch_allocr::init`, `init_batch`, then per ubatch `apply()`, per layer
  Q/K/V, `cpy_k`/`cpy_v`, and per stream `set_input_kq_mask`, `get_k`/`get_v`
  and `ref::attention`). Both paths share the per-token code, so an f32 cache
  gives exactly `forward_full`'s result whenever the visible cells are in
  position order.
- **Numerics:** the P-EQ tolerances were calibrated with
  `PEq1.ToleranceCalibration` (max |incremental − forward_full| of the
  RMS-normalised outputs) over 1000 model seeds with 2, 3 and 4 layers,
  incremental sessions and pure-SWA ring sessions (`BABE_KV_PEQ_CALIB_SEEDS=
  1000`; the test runs 8 seeds by default): f32 0 (2.8e-6 in the ring),
  f16 2.3e-3, q8_0 5.6e-2; the tests use f32 1e-5, f16 3e-3, q8_0 7.5e-2
  (S-32). The error maxima propagate NaN (`max_err`), so a NaN output fails.
  Zeroing and NaN poison (plan 13.7) are tested in `kv_poison_test.cpp`: NaN
  in never-written cells leaves the skipping attention finite and correct but
  turns the dense one into NaN once `n_kv` covers such cells (`n_kv_pad`
  256); on zeroed buffers dense and skipping attention agree bit for bit.
- **Testkit, data part of P-MB and P-ISO:** `shadow_kv` tracks, per stream
  and cell, the payload whose bytes the cell holds (`data()`), which survives
  `seq_rm`/`seq_keep`/SWA purges and changes only by a placement, a copy
  between streams (whole stream) and `clear(true)`. After every applied
  ubatch the `kv_runner` writes `payload_value(payload, il, K/V, d)` through
  `cpy_k`/`cpy_v` (alternating 2-D and 3-D inputs), and it compares the bytes
  (expected bytes from the transcribed ggml reference converters in
  `babe_kv_testkit/ggml_oracle.hpp`, not from babe's own `from_f32`)
  of every cell of every layer with the model after every ubatch (through the
  batch context's `get_k`/`get_v`) and after every op (raw tensors and an
  `init_full` context), for f32/f16/q8_0 and transposed V
  (`kv_case_config::type_k/type_v/v_trans/head_dim`, `config_space::
  pct_types/pct_v_trans`). P-ISO hashes, per sequence, position, shift and
  K/V bytes of the cells the sequence can see (not SWA-masked for its next
  token) around every single-sequence op. New oracle faults
  `no_stream_data_copy` and `rm_zeroes_data` prove that the data checks
  catch missing copies and wrongly cleared data.
- **P-EQ** (`tests/property/prop_eq_test.cpp`, `eq_session.hpp`): sessions of
  the toy transformer on a `kv_cache` whose outputs are compared with
  `forward_full` of each sequence's history (tail removal, whole copies and
  `seq_keep` only, so the history is exact): P-EQ-1 for seven dtype/layout
  combinations, P-EQ-2 prompt cache (bit-identical to a fresh run), P-EQ-3
  branching (unified: `cells_used` unchanged by `seq_cp`), P-EQ-4 unified ≡
  per stream for `n_ubatch` 1, 3, 512, P-EQ-5 `n_kv_pad` 1 ≡ 256 bit for bit
  (skipping and dense), a pure-SWA toy model and random sessions
  (`BABE_KV_PROP_ITERS / 8` cases).

### Implementation notes M6 (part A)

Registry, C ABI v1, SDK, loader and the loopback plugin. Interface details:
`abi.md`; deviations: `semantics.md` S-38 (selection by layer kinds) and S-39
(refinements of the ABI sketch).

- **Registry** (`include/babe_kv/registry.hpp`, `src/registry/`):
  `memory_registry::with_builtins()` registers `kv` (`register_builtins`);
  `kv_iswa` (M8), `recurrent` and `hybrid` join with M8-M10 and report
  "not registered" until then. `select` returns the rule, the rejected
  candidates with their reasons and the error code `create` throws; the
  selection is logged at debug level.
- **C ABI** (`include/babe_kv/c/`): plain C11 headers, fixed-width fields,
  explicit padding, `struct_size` everywhere, v1.0 size macros.
  `include/babe_kv/abi.hpp` holds the C++ helpers of both sides
  (status mapping, struct_size rules, conversions, host trampolines for the
  splitter, io, shift, log and alloc, and their plugin-side counterparts).
- **Forwarding `batch_allocr`:** `batch_allocr(split_source&)` forwards the
  split calls, so a plugin's C++ memory splits through the host's allocator
  (`babe_kv_splitter`) with its own split strategy, as in llama.cpp.
- **Host adapters** (`src/plugin/cabi_memory.cpp`): `cabi_memory`
  (`memory_i`, `detail::composable_i`) and `cabi_mctx` (with separate
  attention and recurrent views, because both interfaces have a
  `has_layer`). The adapter keeps the plugin library alive, checks L2 against
  the host's `batch_allocr` and maps statuses (abi.md).
- **Loader** (`src/plugin/plugin_loader.cpp`, `dyn_lib_posix.cpp`): explicit
  paths, process cache by `dlopen` handle with a `(st_dev, st_ino)` fast path
  (S-43), `RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE`, every load logged
  (`include/babe_kv/log.hpp`, a process-wide log sink with a default stderr
  sink for info and above).
- **SDK** (`include/babe_kv/plugin_sdk.hpp`, target `babe_kv::plugin_sdk`):
  `plugin_def`, `sdk::descriptor<Def>()`, `BABE_KV_DEFINE_PLUGINS`; instances
  allocate through the host's allocator.
- **Loopback** (`plugins/loopback`): `babe.loopback.kv`; the tests use the
  same definition in-process. `tests/plugin` adds a counter plugin (PL-11)
  and uses the link smoke module as a plugin whose entry returns NULL.
- **Tests:** unit (`abi_test.cpp`, `registry_test.cpp`) and plugin
  (`tests/plugin`: layout freeze in C and C++, export check with `nm`,
  descriptor checks, error mapping, loader, process cache, threads and the
  three-path loopback equivalence). PL-01, PL-06 (unresolved symbol), PL-13
  and the `bad/` plugins of PL-03/04/05/08/15/16 follow with part B; their
  checks run in-process with modified descriptors here.

### Implementation notes M6 (part B)

The pure C plugin, the negative plugins, the host C facade, the tools and the
conformance suite. Interface details: `abi.md`; deviations and refined
expectations: `semantics.md` S-40 (facade), S-41 (an exception escaping a
plugin terminates the process) and S-42 (conformance suite and plugin tests).

- **`c_minimal_kv`** (`plugins/c_minimal_kv`): C11 against the ABI headers
  only; the implementation lives in `c_minimal_kv_impl.h` so that the ABI
  test plugins `frozen_v1_0` and `future_v1_1` reuse it.
  `babe_kv_add_plugin(... C_ONLY ...)` links only `babe_kv::c_abi`.
- **Test plugins** (`plugins/bad`, built with the tests): one shared object
  per negative case (PL-03/05/06/08), the host-callback plugin (PL-15), the
  frozen and future ABI versions (PL-04/16). `no_entry` and `undefined_sym`
  are linked without the plugin flags on purpose.
- **Host calls into plugins** go through `plugin_call` (terminates on an
  escaping exception, S-41).
- **C facade** (`include/babe_kv/c/babe_kv_host.h`, `src/cfacade/host.cpp`):
  part of `babe_kv` and of `libbabe_kv_host.so` (only `babe_kv_*` exported,
  `cmake/host.version.map`). Opaque registry / handle / decode objects; a
  decode owns its batch copy, `batch_allocr` and context and shares the
  memory.
- **Conformance suite** (`tools/conformance`, library
  `babe_kv_conformance`): framework-free checks over `memory_i` and a
  `memory_factory`; GoogleTest instantiates the matrix
  {built-in, in-process ABI, dlopen loopback, c_minimal_kv} x C-01..C-14
  (C-15 since M7)
  (`tests/conformance`), the tool runs it for any plugin. C-08 uses
  `ref::toy_transformer`, C-13 a placement-free cell model.
- **Tools** (`tools/`): `babe-kv-inspect` and `babe-kv-conformance` share
  `tools/common/cli.hpp` (spec presets and options); both are installed.
- **Python** (`tests/python`, `BABE_KV_PYTHON_TESTS`): `ctypes` bindings
  (`babe_kv_ctypes.py`), fp16 against numpy (10^6 values), q8_0 against a
  numpy port of `quantize_row_q8_0_ref`, the board attention through the
  loopback and `c_minimal_kv` against numpy softmax with GQA, facade errors.
- **Install test** (PL-13, `examples/plugin_example`): an external project
  with `find_package(babe_kv)` builds a plugin with `babe_kv_add_plugin` and a
  host that loads it (C++ registry and C facade).
- **Header checks** now also compile every C header as C11 and C++.

### Implementation notes M7 (part B)

K-shift and engine policies. The state I/O of part A is described in
`state-format.md` and `semantics.md` S-44 to S-46; deviations of part B:
S-47 to S-50; the helpers: `policies.md`.

- **K-shift** (`kv_cache::update`, plan 6.2): `init_update(fn)` returns an
  update context whose `apply()` calls `fn(il, stream, k_rows, delta, rope)`
  per shifted stream and layer (`delta` = accumulated shift, 0 for empty
  cells) and then resets the shifts, which lifts V5. Without RoPE in the spec
  no `fn` is needed. A failing call is undone from a backup of that layer's
  K rows and the rotated layers are remembered, so a retry completes the
  shift without rotating a layer twice (S-47).
- **Built-in shift** (`include/babe_kv/rope_shift.hpp`,
  `src/core/rope_shift.cpp`): `rope_shift_rows` and `rope_shift_fn(spec)`,
  bit-identical to the oracle `ref::rope_shift_rows` (implemented
  separately in `babe_kv_ref`): f32 in place, f16 per rotated element, q8_0
  dequantize -> rotate -> requantize of the whole row. In the core so that
  the C facade (`babe_kv_update_rope`, `babe_kv_rope_shift_rows`) and plugin
  hosts can use it; through the C ABI it reaches a plugin as the host's
  shift callback.
- **`babe_kv_policies`** (`policies/`): `prompt_cache.hpp`
  (`common_prefix`, `similarity`, `first_visible`, `can_continue_at`,
  `can_reuse_prefix`, `prompt_cache_reuse` with `reuse_options` /
  `reuse_result`), `checkpoint_store.hpp`, `context_shift.hpp`
  (`context_shift_discard`, `context_shift`), `rollback.hpp`
  (`rollback_ubatch`, `rollback_batch`), the umbrella `policies.hpp`. They
  use only `memory_i` (and `kv_cache::is_masked_swa`), so they work on every
  implementation, plugins included; every helper either succeeds or leaves
  the memory unchanged (the context shift without a dry run, S-48).
- **Testkit:** `engine_sim` drives prompts and generation through the
  policies (reuse, checkpoints, context shift, rollback of a failed ubatch
  with a simulated computation, `set_compute`); `testkit::common_prefix` is
  replaced by `policies::common_prefix`.
- **Oracle:** `ref::toy_transformer::forward_at` accepts repeated and
  unordered positions (mask by position, like the cache), the oracle of the
  one-layer P-SHIFT cases (S-49).
- **Tests:** P-SHIFT (`tests/property/prop_shift_test.cpp`), the built-in
  shift against the oracle (`tests/numeric/rope_shift_test.cpp`), unit tests
  of every policy (`tests/unit/policies_test.cpp`), `engine_sim` with the
  policies (`tests/unit/testkit_test.cpp`), G-17 identical prompt for `kv`
  (`tests/golden/g17_prompt_test.cpp`), G-14 with server checkpoints, the
  conformance additions (C-08 K-shift part, C-15), the facade in C++ and
  Python (`tests/python/test_shift.py`).

### Implementation notes M8 (part A)

`composite_memory` and `kv_cache_iswa` (plan section 7). Deviations and
corrected expectations: `semantics.md` S-52 to S-57; the payload:
`state-format.md` "Composite payload".

- **`composite_memory`** (`include/babe_kv/composite_memory.hpp`,
  `src/kv/composite_memory.cpp`): owns built-in children (each a `memory_i`
  and `detail::composable_i`, with a layer filter, a name, a state tag and a
  "partial" flag) and a split policy (attempt number -> ubatches, `nullopt`
  when there is no further attempt). `init_batch` tries the attempts until
  every child places the same ubatches (`init_ubatches`); sequence operations
  are checked on every child first (`can_seq_rm`, `validate_seq_op`), then
  every child allocates what its operation needs (`prepare_seq_op`), so that
  no child changes unless all of them can (also when memory runs out,
  semantics.md S-87);
  `seq_pos_min` / `seq_pos_max` default to max / min over the children;
  `init_update` combines the child update contexts and refuses a shift that
  `get_can_shift()` forbids; the breakdown sums the children and keeps the
  global layer order.
- **`composite_context`**: batch (child contexts in lockstep), full
  (reservation) or update context. It records the generation of every child
  (`composable_i::generation`) and the allocator epoch of `init_batch`, and
  refuses `apply()` once any child changed (also through a child directly) or
  the allocator was re-initialised; this closes the L2 gap of contexts made
  by `init_ubatches` (S-29). `attn()` forwards by global layer index.
- **Staged state reads** (`composable_i::stage_state_read` /
  `commit_state_read`, `detail::state_stage`): `kv_cache::state_read` is now
  "stage (read, check, simulate the placement), commit point, commit"; the
  commit cannot fail. A composite stages every section, then announces the
  commit point once and commits all children, and for `state_partial_only`
  truncates the other children behind the staged last positions
  (`state_stage::seq_pos_max`).
- **`kv_cache_iswa`** (`include/babe_kv/kv_cache_iswa.hpp`,
  `src/kv/kv_cache_iswa.cpp`): a base `kv_cache` over the `attn_full` layers
  (`kv_size` cells, no window) and a SWA `kv_cache` over the `attn_swa`
  layers (`swa_size(spec, params)` cells, the window of the spec); the split
  policy, positions, `get_can_shift` and state as in llama.cpp (S-54 to
  S-56). Registered as the built-in `kv_iswa` (memory class
  `attention_swa`) and exported by the loopback plugin as
  `babe.loopback.kv_iswa`.
- **Tests:** `tests/unit/kv_iswa_test.cpp` (construction and sizes, split
  policy and fallback, masks of the three window kinds, aggregation,
  composite pre-checks with children that differ, stale contexts, the
  K-shift across children), `tests/state/iswa_state_test.cpp` (payload,
  roundtrips, atomic partial and whole reads under injected failures,
  envelope), the conformance suite for `kv_iswa` on the built-in, in-process
  ABI and `dlopen` paths, the C facade and the Python registry listing.

### Implementation notes M8 (part B)

Verification and integration of `kv_iswa` (plan 13.3 G-16/G-17, 13.4
P-SWA-1/2, P-SWA-ATOM, P-ATOM for composites, 13.5, 10.2). Deviations and
corrected expectations: `semantics.md` S-58 to S-63.

- **Testkit for composites.** `kv_case_config::iswa` (layers alternate
  `attn_full` / `attn_swa`, `swa_full`) and `iswa_child()` describe a
  `kv_cache_iswa` and the configuration each child behaves like.
  `shadow_iswa` (`shadow_iswa.hpp`) is the model: two `shadow_kv` children
  and the composite rules (positions of the SWA child, sequence operations
  checked on both children, the split attempts, update statuses combined,
  tagged and partial states with the base truncation, S-58's refusal).
  `run_kv_case` dispatches to `run_iswa_case` (`src/iswa_runner.cpp`), which
  shares the per-cache comparisons with the kv runner (`src/kv_check.hpp`:
  cells, data, views, writes, masks) and adds the composite checks (digests
  of refused and prepared operations, `check_seq_op` of the composite and of
  each child, the split attempt, kept contexts refused after any change or a
  new `batch_allocr::init` (L1 / L2), the K-shift calls per child, the
  P-SWA-1 window comparison). `generate_ops` keeps a `shadow_iswa` for such
  configurations; `gen_options::swa_engine` generates an engine's use of a
  window (lost windows are re-processed, tail removals, whole copies).
  `config_space::pct_iswa` / `pct_swa_full` draw iSWA configurations, and the
  shrinker and reproducer work unchanged (the printed configuration sets
  `iswa`). New oracle faults (`iswa_base_positions`, `iswa_no_truncate`,
  `iswa_no_precheck`) prove that the checks are not vacuous.
- **Toy model.** The toy transformer already had per-layer windows
  (`toy_config::swa_layers`); `eq_session` now creates a `kv_cache_iswa` for a
  model with mixed layers and exposes `continuable()` (`can_reuse_prefix`).
- **Tests.** `tests/property/prop_swa_test.cpp` (P-ATOM for the composite,
  P-SWA-1, P-SWA-ATOM, all data layouts, P-STATE, harness),
  `prop_swa_eq_test.cpp` (P-SWA-2), `PShiftIswa` in `prop_shift_test.cpp`,
  `tests/golden/g16_g17_iswa_test.cpp` (G-16 with the pinned `seq_pos_min`
  48, G-17 for `kv_iswa` with and without `swa_full`, engine flow),
  `g17_state_iswa_test.cpp` (golden files `state_v1_iswa.bin` and
  `state_v1_iswa_partial.bin` from the independent encoder
  `tests/data/gen_state_v1.py`), `tests/unit/policies_iswa_test.cpp`
  (policies and `engine_sim` on `kv_iswa`), `tests/python/test_iswa.py`
  (selection, G-16, sections parsed in Python, partial restore, loopback
  bytes), and C-13 with bounded `seq_add` and `seq_div` (S-62).

### Implementation notes M9 (part A)

`memory_recurrent` (plan section 8). Deviations and corrected expectations:
`semantics.md` S-07, S-64 to S-69; the payload: `state-format.md`
"`recurrent`".

- **`memory_recurrent`** (`include/babe_kv/memory_recurrent.hpp`,
  `src/kv/memory_recurrent.cpp`): `params.rs_cells()` cells (`rs_size`, or
  `max(1, n_seq_max)`), one f32 r tensor `[n_embd_r, size]` and s tensor
  `[n_embd_s, size]` per recurrent layer (a layer filter selects them, as for
  `kv_cache`; the hybrid memory of M10 passes its recurrent layers). The cell
  vector doubles as the sequence table (`cells_[s].tail`), as in llama.cpp.
  `find_slot` is a step-by-step port (head heuristic, release of the extra
  sequences of a token, own tail, next empty cell for new and shared states,
  reorder into `[min, min + n_seqs)`, positions and sequences, staged
  sources); `apply_ubatch` adds the data moves the graph makes in llama.cpp
  (the sources of moved and copied states go through a scratch buffer, new
  states are zeroed), so the engine updates the rows of `cell(i)` in place.
  `prepare` saves and restores the whole metadata (it is small).
- **`memory_recurrent_context`** (`memory_context_i`, `recr_context_i`):
  batch contexts apply their ubatches in order and expose `cell` / `s_copy`
  per unique sequence and the whole tensors through `get_r` / `get_s` while
  the memory is unchanged (generation counter, L1) and the allocator still
  holds the ubatches (epoch token, L2); `composite_context::set_epoch`
  forwards the epoch to recurrent child contexts as well. `init_full` is a
  reservation context, `init_update` a `no_update` context.
- **Sequence operations** follow B5-B9 with D3 for negative ids; a mutation
  increments the generation. Errors are thrown before any change, so
  `check_seq_op` / `validate_seq_op` (the composite pre-check) are the dry
  runs of `seq_cp` / `seq_keep` / `seq_add` / `seq_div`, and `can_seq_rm` is
  the dry run of `seq_rm`.
- **State:** `state_read` = `stage_state_read` (read and check everything,
  place the cell on a copy of the metadata), commit point,
  `commit_state_read` (cannot fail). The stage reports the staged positions
  (`state_stage::seq_pos_max`) for the atomic checkpoint restore of a hybrid
  composite.
- **Registry and plugins:** built-in factory `recurrent` (memory class
  `recurrent`), loopback export `babe.loopback.recurrent`; the C ABI v1 and
  the C facade already had the recurrent views.
- **Tests:** `tests/unit/recurrent_test.cpp` (sizes, zeroing, CoW, reorder,
  multi-sequence tokens, splits, positions, the `seq_rm` matrix, the other
  sequence operations, L1 / L2, `init_full`, invariants),
  `tests/state/recurrent_state_test.cpp` (layout, roundtrips, failed reads,
  commit point, stage / commit, envelope),
  `tests/plugin/loopback_recurrent_test.cpp` (built-in, in-process ABI and
  `dlopen` agree; states move between them), `HostFacade.RecurrentSelectionAndDecode`
  and the registry and Python listings. The shared helper
  `tests/support/recurrent_test_util.hpp` has a toy engine that folds every
  ubatch into the state rows and an independent model of the expected rows
  of every sequence.

### Implementation notes M9 (part B)

Verification and integration of `recurrent` (plan 13.1 toy models, 13.3
G-17, 13.4 P-REC / P-STATE / P-ATOM, 13.5, 10.2). Deviations and corrected
expectations: `semantics.md` S-70 to S-73.

- **Toy model.** `ref::toy_recurrent` (`ref/include/babe_kv_ref/toy_recurrent.hpp`)
  has Mamba's state shapes: per layer a conv state of the last `d_conv - 1`
  inputs (`n_embd_r`) and an SSM state `s = a (.) s + B c` (`n_embd_s`).
  `forward_full` is the cache-free oracle of one sequence; `decode` drives a
  `memory_i` like an engine (`init_batch`, `apply`, then per layer and
  sequence set the rows of `cell(i)` through `get_r` / `get_s`, token by
  token). Both paths execute the same float operations in the same order.
- **Testkit.** `kv_case_config::recurrent` / `rs_size` select a
  `memory_recurrent`; `shadow_recurrent` (`shadow_recurrent.hpp`) models one
  state per sequence as a group (position, sharers, data) instead of cells,
  so it does not copy the implementation's bookkeeping; `run_recr_case`
  (`src/recr_runner.cpp`, reached through `run_kv_case`) checks the
  placement through invariants (one cell per state, one block per ubatch in
  set order, `s_copy`, the rows a ubatch starts from) and the data of every
  state after every op and ubatch, besides V1-V5, L1 / L2 and the state I/O.
  The batch rules and the split by sequence of `shadow_kv` became free
  functions (`check_batch`, `split_by_sequence`) that both models use.
  `generate_ops` and `random_config` (`config_space::pct_recurrent`) produce
  recurrent cases; the shrinker and the reproducer work unchanged. New
  oracle faults: `rec_old_rm_rule`, `rec_shared_in_place`,
  `rec_neg_id_refused`. `engine_sim` and `babe_kv_policies` needed no change.
- **Conformance.** The suite gained a recurrent configuration (two recurrent
  layers, one layout), an engine that writes the recurrent states, a probe
  through the sequence state, recurrent variants of C-08 (toy_recurrent),
  C-13 (a model of one state per sequence) and C-15, and per-check recurrent
  expectations (S-72). The parameterized test runs `recurrent` built-in,
  through the in-process ABI and as `babe.loopback.recurrent`; C-14 also
  checks that removing the shifted cells unblocks a memory that cannot
  shift.
- **Tests.** `tests/numeric/toy_recurrent_test.cpp`,
  `tests/property/prop_rec_test.cpp` (P-REC: the `seq_rm` matrix, CoW,
  `toy_recurrent` == `forward_full` in random sessions, `rollback_batch`; the
  model-based P-ATOM / P-STATE runs; the harness), `tests/golden/g17_recurrent_test.cpp`
  (G-17 with and without checkpoints, the engine flow, the golden files
  `state_v1_recurrent.bin` / `state_v1_recurrent_seq.bin`),
  `tests/unit/policies_recurrent_test.cpp` (policies and `engine_sim`),
  `tests/python/test_recurrent.py` (selection, an engine and a model of the
  states in Python, the `seq_rm` rule, the payload parsed independently,
  loopback bytes).

### Implementation notes M10 (part A)

`memory_hybrid` (plan section 9). Deviations, decisions on the open issues
of M8 / M9 and corrected expectations: `semantics.md` S-75 to S-81; the
payload: `state-format.md` "`hybrid`".

- **`memory_hybrid`** (`include/babe_kv/memory_hybrid.hpp`,
  `src/kv/memory_hybrid.cpp`) is a `composite_memory` with two built-in
  children: `attn` (a `kv_cache` over every attention layer; a pure-SWA
  attention part gets the spec's window) and `recr` (a `memory_recurrent`
  over every recurrent layer). The split policy is C2's single attempt. The
  composite gained a **batch order** (`set_batch_order`): the children
  prepare and apply a ubatch in that order (the hybrid: recurrent first),
  while state sections and sequence operations keep the child order.
- **Sequence operations.** `can_seq_rm` / `seq_rm` override the composite's
  "ask every child" with C3's order, so the recurrent child decides every id
  class without the attention child throwing. `validate_seq_op` adds the
  hybrid rules (H1) to the children's checks: a `seq_cp` range must cover
  `src` and `dst`, a `seq_add` / `seq_div` must leave both children at the
  same last position (computed from the attention cells). `seq_keep` also
  removes the other sequences from the attention streams.
- **State.** The composite's staged read (S-55) does the work; the hybrid
  overrides `stage_state_read` to check H1 for the result before the commit
  point, using the composite's new `staged_seq_pos_max` (the position a
  staged child will hold) and the attention cells (the position a truncated
  attention child will hold). A windowed attention child is marked
  `partial`, so its window is part of a checkpoint.
- **Invariants and diagnostics.** `check_invariants` adds H1 to the
  children's invariants; `dump` prints the last positions of both children.
- **Registry and plugins:** built-in factory `hybrid` (memory class
  `hybrid`; mixed full / sliding-window attention is refused by `supports`),
  loopback export `babe.loopback.hybrid`; the C ABI v1 and the C facade
  already carried a context with both views.
- **Tests:** `tests/unit/hybrid_test.cpp` (construction and sizes, the
  split of C2, forwarding by layer, lockstep, the `seq_rm` matrix with every
  id class, the other sequence operations and H1, positions, pending
  shifts, L1 / L2, invariants), `Composite.BatchOrderDecidesWhichChildAppliesFirst`,
  `tests/state/hybrid_state_test.cpp` (sections, roundtrips, the atomic
  checkpoint restore, failed reads truncated at every byte, envelope),
  `tests/plugin/loopback_hybrid_test.cpp` (built-in, in-process ABI and
  `dlopen` agree; states move between them),
  `HostFacade.HybridSelectionAndDecode`, `tests/python/test_hybrid.py`,
  `InspectTool.HybridSelection` and the registry listings. The shared helper
  `tests/support/hybrid_test_util.hpp` has a toy engine that writes K/V rows
  and folds the recurrent rows of every ubatch.

### Implementation notes M10 (part B)

Verification and integration of `hybrid` (plan 13.1 toy models, 13.3 G-15 /
G-17, 13.4 P-HYB / P-STATE / P-ATOM, 13.5, 10.2). Deviations and corrected
expectations: `semantics.md` S-82 to S-86.

- **Keep the last position.** P-HYB found that a window which masks a
  sequence's last cell for its next token (a window of 1, a chunk boundary)
  let another sequence take every cell of it, breaking H1. `kv_cache` gained
  `set_keep_last_position`: its SWA reuse skips cells that hold the last
  position of an owner; `memory_hybrid` sets it for its attention child
  (S-82). A plain `kv_cache` and `kv_cache_iswa` keep llama.cpp's rule.
- **Toy model.** `ref::toy_hybrid` (`ref/include/babe_kv_ref/toy_hybrid.hpp`)
  reuses the per-token pieces of `toy_transformer` (embedding, QKV with RoPE,
  attention block with MLP, output norm) and of `toy_recurrent` (the conv /
  SSM step) through a friend declaration; layer `il` is recurrent if
  `config.recurrent[il]`. `forward_full` is the cache-free oracle,
  `forward_shifted` a token-by-token reference of the context shift (the
  attention layers drop and rotate, the states keep everything), `decode`
  drives a `memory_i` through `attn()` / `recr()`.
- **Testkit.** `kv_case_config::hybrid` selects a `memory_hybrid` (even
  layers attention, odd layers recurrent). `shadow_hybrid`
  (`shadow_hybrid.hpp`) composes the existing `shadow_kv` and
  `shadow_recurrent` with the hybrid rules (C3 order, C4 positions, the H1
  rules of `seq_cp` / `seq_keep` / `seq_add` / `seq_div`, the staged state
  read with the truncation); `run_hybr_case` (`src/hybr_runner.cpp`, reached
  through `run_kv_case`) reuses the attention comparisons of `kv_check` and
  the recurrent placement checks, and checks H1 on the memory after every
  operation and applied ubatch. `generate_ops` / `random_config`
  (`config_space::pct_hybrid`) produce hybrid cases; the shrinker and the
  reproducer work unchanged. New oracle faults `hyb_one_sided_rm`,
  `hyb_keep_one_stream`, `hyb_cp_partial`, `hyb_no_truncate`; new counters
  in `run_stats` for the risky cases. `engine_sim` and `babe_kv_policies`
  needed no change.
- **Conformance.** A hybrid configuration (2 attention + 2 recurrent layers,
  both stream layouts), the sequence-state probe for every memory with a
  state, hybrid variants of C-08 (`toy_hybrid`, checkpoint restore and
  K-shift), C-13 (attention cells plus one state per sequence with the
  hybrid rules) and C-15 (`forward_shifted` after the context shift), and
  per-check expectations (S-84). The parameterized test runs `hybrid`
  built-in, through the in-process ABI and as `babe.loopback.hybrid`.
- **Tests.** `tests/numeric/toy_hybrid_test.cpp`,
  `tests/property/prop_hyb_test.cpp` (P-HYB, the S-07 row, P-ATOM, P-STATE,
  `toy_hybrid` == `forward_full` in random sessions, the harness),
  `tests/golden/g15_g17_hybrid_test.cpp` (G-15, G-17 with and without
  checkpoints, the engine flow, the golden files `state_v1_hybrid.bin` /
  `state_v1_hybrid_partial.bin`), `tests/unit/policies_hybrid_test.cpp`
  (policies and `engine_sim`), `Hybrid.TheWindowNeverTakesASequencesLastPosition`,
  `tests/python/test_hybrid.py` (an engine in Python that writes the K/V
  rows and folds the states through the facade, G-15 with the payload parsed
  independently, `seq_keep` across streams), `InspectTool.HybridStateFile`.

### Implementation notes M10 (second review)

Follow-up of the review of "M10: apply review fixes". Semantics: S-24,
S-79, S-87, S-88, S-89.

- **Atomic composite `apply()`.** `detail::composable_i::prepare_apply(ctx)`
  is the context-level counterpart of `prepare_seq_op`: the memory reserves
  everything the next `apply()` of its batch context `ctx` allocates,
  without changing anything. `composite_context::apply()` prepares every
  child in the batch order and applies them only once all are prepared.
  `kv_cache_context` keeps a `kv_cache::ubatch_reserve` (the `node_pool` of
  the ubatch's cells and the per-sequence eviction maxima) that
  `apply_ubatch(sinfo, ub, res)` uses up; `memory_recurrent_context` keeps a
  `memory_recurrent::ubatch_plan` (the metadata after `find_slot`, swapped in
  by the apply, the slot, the row moves and their scratch rows) and the
  views of the ubatch; a composite context prepares its children. A
  prepared `apply()` of the built-in contexts does not allocate. The
  default of the hook prepares nothing (the C ABI adapter): such a child can
  still fail after another child applied and breaks the composite context,
  as before. `kv_cache_context::next()` no longer allocates (the stream maps
  are sized in the constructor), so `next()` of a composite cannot leave
  its children at different ubatches.
- **Retry-safe preparations (S-89).** A kept preparation is a cache of
  work on one state for one ubatch: `memory_recurrent_context` clears the
  readiness of its plan before it prepares, allocates the views first and
  takes the plan as ready (with the ubatch index) only once everything was
  allocated; the readiness is checked against the ubatch index and the
  generation. The `kv_cache_context` reservation has no flag (it counts
  its nodes). `memory_recurrent::find_slot` advances the generation.
- **Dry run.** `kv_cache::prepare()` places every ubatch but the last one
  and undoes the placements. The undo log is per cell: before a placement
  it records the state of every slot cell and, if the slot reuses occupied
  cells, of every cell that the I7 purge can touch (the cells of an evicted
  sequence up to its highest evicted position, without the slot cells), the
  stream flags (`has_shift`, merge marks) of every touched stream, and
  reserves the index nodes those states need; the restore runs backwards
  (`kv_cells::restore_cell`, `flags_set`) and does not allocate. The last
  ubatch is only searched (`find_slot`): nothing follows that would see its
  cells. Before, a stream whose slot reused an occupied cell was copied whole
  (`snapshot_all`) and moved back, and every other ubatch kept a
  default-constructed `kv_cells` (12.5 KB, zero-filled) in its undo entry,
  so a single-token decode paid for a stream-sized copy as soon as a SWA
  window was full and for the zero-fill otherwise.
- **Measurements** (gcc 13, Release, `-O3`; 128k cells, f32, 2 layers, one
  sequence, prefill in batches of 2048 with `n_ubatch` 512, then decode
  steps; instructions per step from callgrind over 1000 steps, times on
  this machine; before = `d3d06a7~1`, review = `d3d06a7`):

  | case | before | review | now |
  |---|---|---|---|
  | `kv`, 120k prefill, 1-token decode | 44.3 k instr, 2.9 us | 57.1 k instr, 3.0 us | 18.9 k instr, 1.7 us |
  | `kv_iswa` (window 4096), 120k prefill, 1-token decode | 4.82 M instr, 450 us | 4.15 M instr, 320 us | 30.5 k instr, 2.7 us |
  | pure SWA `kv` (window 4096), stream full, 1-token decode | 18-23 ms | 10-12 ms | 1.8 us |
  | pure SWA `kv`, stream full, 2048-token batches | 18-23 ms | 12 ms | 2.0-2.5 ms |
  | `kv_iswa`, 100k prefill, 2048-token batches | 2.4 ms | 29.1 M instr, 2.7 ms | 25.8 M instr, 2.7 ms |

  The last row is the least favourable case of the per-cell log: a small
  SWA stream (4608 cells) whose three placed ubatches touch about as many
  cells as a stream copy holds. The micro-benchmark is an M11 benchmark
  candidate (plan 15); it is `prefill/iswa_*` of `babe-kv-bench` since M11
  (docs/benchmarks.md).
- **Tests.** `OomIswa.FailedApplyChangesNothingAndCanBeRetried` and
  `OomHybrid.FailedApplyChangesNothingAndCanBeRetried` (every allocation of
  every ubatch's `apply()` failed in turn), `OomContexts.ApplyAfterPrepareApplyDoesNotAllocate`,
  `Composite.FailedPreparationChangesNoChild`,
  `KvCachePrepare.DryRunRestoresEveryCellAndFlagExactly` (the dry run
  empties a merged sequence through the I7 purge),
  `KvCells.RestoreCellPutsBackEveryCellWithoutAllocating`, the merge mark of
  a sequence with one cell (`*.ShiftingTheOnlyCellOfAMergedSequenceKeepsTheMark`,
  S-24) and `KvIswa.ChildrenNeedNotAgreeOnTheLastPosition` (S-88: why
  `kv_cache_iswa::check_invariants` has no cross-child position check).

### Implementation notes M11 (part B)

Crosscheck item 1 of plan 13.8 and the benchmarks of plan 15. Semantics:
S-92, S-93.

- **Crosscheck (`tests/crosscheck`, option `BABE_KV_CROSSCHECK`, label
  `crosscheck`, local only).** pytest over ctypes, like `tests/python`:
  `xcheck.py` loads babe through the host C facade and llama-cpp-python's
  `libggml-base.so` and `libggml-cpu.so` (found in the `llama_cpp` package
  without importing it, or `BABE_KV_GGML_LIB_DIR` as an environment or CMake
  cache variable); nothing from the llama.cpp sources is built. A run in
  which every test was skipped exits with 77 (`SKIP_RETURN_CODE`), so
  missing libraries show as "skipped", not "passed". The Python environment
  of the sanitizer builds (preloaded runtime) moved from `tests/python` into
  `babe_kv_python_test_env` / `babe_kv_find_pytest` in `tests/CMakeLists.txt`
  and is shared by both. fp16 is compared for all 2^32 inputs (about 45 s),
  q8_0 for 268M values in 9 classes; the results and how to run it are in
  `tests/crosscheck/README.md`.
- **Benchmarks (`bench/`, option `BABE_KV_BENCHMARKS`, `babe-kv-bench`).** An
  in-repo harness (calibration, warm-up, repetitions, median / min, ns per
  operation and item, GB/s, JSON) and six suites; docs/benchmarks.md has the
  cases, the baseline and the v0.2 list. CI: the `bench-smoke` job runs every
  case once (`--smoke`, 8192 cells) and does not gate on timing; the lint job
  configures with the benchmarks so that clang-tidy sees their sources.
- **Hot-path fixes** (before / after in docs/benchmarks.md; results
  unchanged): the KQ mask works on column blocks with the positions of the
  row's sequence gathered once per block and the causal rule and every SWA
  type as one interval (`mask_window`), through the new `noexcept` span
  accessors `kv_cells::positions()` / `seq_sets()`; `fp32_to_fp16` rounds
  the normal range without a branch; `quantize_row_q8_0` rounds inline
  instead of calling `roundf` (exact for `|x| < 2^31`, the out-of-range
  result of S-01 unchanged); `ops::set_cols` writes transposed V dimension
  by dimension over blocks of 64 tokens; `find_slot` reads the positions
  span and checks the reuse of an occupied cell only with a window.
- **Tests.** `KvCacheMask.MatchesTheCellwiseDefinition` (the blocked mask
  against the cell-wise definition, bit for bit) and
  `SetColsTest.ManyTokensInBlocksAndAnyCellOrder` (four dtype
  combinations); the fp16 and q8_0 changes are covered by the existing
  oracle tests and the crosscheck.

### Implementation notes M11 (part C)

Release preparation for v0.1.0. Semantics: S-94.

- **Version.** `project(babe_kv VERSION 0.1.0)` is the only definition.
  `cmake/version.hpp.in` generates `babe_kv/version.hpp` into the build
  tree's `include/` (next to `export.h`, both installed); the C facade's
  `babe_kv_version()`, the built-in factories, the implementations'
  `memory_info::version` and the loopback plugin use
  `BABE_KV_VERSION_STRING`. `Version.*` (tests/plugin/version_test.cpp)
  compares them with the CMake value passed as a compile definition.
- **Examples.** `examples/` is one CMake project that works in-tree
  (`BABE_KV_BUILD_EXAMPLES`; it detects the in-tree targets and registers
  CTest runs with the label `example`) and as a consumer of an installed
  package (`find_package(babe_kv 0.1 REQUIRED)`, plus a compile check of
  every installed header). `examples/plugin_example` stays a separate
  project (a plugin and its host). The install test (PL-13) and the CI job
  install-test build both against a fresh prefix.
- **Packaging.** `babe_kv::babe_kv_host` carries the C headers through
  `babe_kv::c_abi`; `LICENSE`, `NOTICE`, `README.md` and `CHANGELOG.md` go to
  `share/doc/babe_kv`. `NOTICE` lists every file ported from or derived from
  llama.cpp / ggml with its upstream source.
- **Docs.** `CHANGELOG.md` (Keep a Changelog) with the features per
  milestone, the deviation summary, the known limitations and the v0.2 list;
  the README has the status, a quick start (build, install, CMake consumer,
  C facade, plugins), the supported memories and the test / CI matrix.
