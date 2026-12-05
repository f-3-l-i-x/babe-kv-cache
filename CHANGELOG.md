# Changelog

All notable changes to babe-kv-cache are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The C ABI (plugin ABI and host C facade) has its own version, `BABE_KV_ABI_MAJOR`
/ `BABE_KV_ABI_MINOR`, with the evolution rules of [`docs/abi.md`](docs/abi.md).

## [Unreleased]

## [0.1.0] - 2026-12-05

First release: a standalone C++20 re-implementation of the memory subsystem
of llama.cpp (KV cache, sliding-window cache, recurrent and hybrid memory)
with a plugin architecture, checked against llama.cpp commit `32da68d`
([`docs/llama-verification.md`](docs/llama-verification.md)). Milestones
M0 to M11 of [`docs/plan.md`](docs/plan.md), section 15.

### Added

- **M0, scaffold:** CMake (≥ 3.25) with the presets `dev-debug`, `dev-release`,
  `asan-ubsan`, `tsan`, `coverage`, `debug`, `release`; GoogleTest through
  `find_package` or FetchContent (v1.15.2, offline with
  `FETCHCONTENT_SOURCE_DIR_GOOGLETEST`); the strict warning set with
  `BABE_KV_WERROR`; global sanitizer and coverage instrumentation;
  clang-format and clang-tidy configurations; GitHub Actions CI; MIT license
  with the llama.cpp attribution in `NOTICE`.
- **M1, core types and numerics:** `dtype` (f32, f16, q8_0 with ggml's type
  ids), fp16 conversion bit-identical with ggml's software converter, q8_0
  bit-identical with `quantize_row_q8_0_ref` (exact formula), zeroing host
  allocators, `buffer`, `tensor` / `tensor_view` with ggml strides, the data
  movement `ops`, the reference attention and RoPE of `babe_kv_ref` (G-12).
- **M2, model description and batches:** `model_memory_spec` (level 1, layer
  kinds and `classify`), `memory_params` with `validate` (level 2),
  `batch_view` / `ubatch`, `batch_allocr` (a port of `llama_batch_allocr`:
  validation, `split_simple`, `split_equal`, `split_seq`, `ubatch_reserve`),
  `kv_size_from_n_ctx` and the sizing helpers.
- **M3, standard KV cache (metadata):** the `memory_i` / `memory_context_i`
  interface with `state_digest`, `kv_cells` with the invariants I1-I7, and
  `kv_cache` (`kv`): `prepare` with a side-effect-free dry run, `find_slot`
  with llama.cpp's head heuristic, `apply`, all sequence operations, the KQ
  mask (causal, ALiBi, every SWA type), unified and per-sequence streams.
- **M4, testkit:** `shadow_model`, the operation generator, the shrinker
  with a minimised C++ reproducer, `engine_sim` (llama-server's slot and
  cache rules), the poison allocator; property tests P-MB, P-RING, P-ATOM.
- **M5, KV cache data:** `cpy_k` / `cpy_v` / `get_k` / `get_v`, transposed V,
  `n_kv_pad`, immediate stream copies, the toy transformer with a cache-free
  reference and the calibrated P-EQ tolerances for f16 and q8_0.
- **M6, plugin architecture:** the memory registry (selection by layer kinds,
  architecture bindings and an explicit override, with the rejection
  reasons), the plugin C ABI v1 (`babe_kv_types.h`, `babe_kv_plugin.h`), the
  C++ plugin SDK and `babe_kv_add_plugin()`, the `dlopen` loader (explicit
  paths only, every load logged, process-wide library cache), the loopback
  plugin, the plain-C plugin `c_minimal_kv`, negative and ABI-compatibility
  test plugins, the host C facade `babe_kv_host.h` (also as
  `libbabe_kv_host.so`, which exports only the facade), the Python tests over
  `ctypes`, the conformance suite C-01..C-15 and the tools `babe-kv-inspect`
  and `babe-kv-conformance`.
- **M7, state I/O, K-shift and engine policies:** `state_write` /
  `state_read` with llama.cpp's payload layout (whole memory or one
  sequence, also into another sequence, atomic reads), the host envelope
  `save_state` / `load_state` (model fingerprint, params digest, CRC-32,
  [`docs/state-format.md`](docs/state-format.md)) with golden state files;
  the K-shift through `init_update(shift_fn)` with the built-in RoPE rotation
  `rope_shift_fn` for f32, f16 and q8_0 K; `babe_kv_policies`: prompt cache
  reuse (common prefix and llama-server's chunk reuse), context shift,
  context checkpoints and the decode rollback
  ([`docs/policies.md`](docs/policies.md)).
- **M8, sliding-window cache:** `composite_memory` (children that place the
  same ubatches, every sequence operation checked on every child first,
  atomic state reads) and `kv_cache_iswa` (`kv_iswa`, as
  `llama_kv_cache_iswa`), with P-SWA-1/2, P-SWA-ATOM, G-16 and G-17.
- **M9, recurrent memory:** `memory_recurrent` (`recurrent`, as
  `llama_memory_recurrent`): llama.cpp's slot search and reorder,
  copy-on-write after `seq_cp`, zeroing of new states, the verified `seq_rm`
  rule; the toy recurrent model, P-REC, G-17 and golden state files.
- **M10, hybrid memory:** `memory_hybrid` (`hybrid`, as
  `llama_memory_hybrid`): an attention cache and a recurrent memory over the
  same sequences with invariant H1 (both parts end every sequence at the
  same position), checkpoints of the recurrent part whose restore truncates
  the attention part in the same call; an atomic composite `apply()`
  (every child reserves before any child applies) and retry-safe failed
  preparations; allocation-failure sweeps over every operation of every
  built-in memory; the toy hybrid model, P-HYB, G-15 and G-17.
- **M11, release:** the ABI 1.0 freeze of the plugin ABI and the host C facade
  (frozen headers, complete freeze tables checked by static assertions in C11
  and C++, SHA-256 pins; the SONAME of `libbabe_kv_host.so` follows the ABI
  major, `libbabe_kv_host.so.1`, so binaries linked against it keep working
  with every 1.x release; [`docs/abi.md`](docs/abi.md)); the deviation audit
  ([`docs/deviations.md`](docs/deviations.md)); crosscheck item 1 against
  llama-cpp-python's ggml (fp16 bit-identical for all 2^32 inputs, q8_0
  bit-identical with `quantize_row_q8_0_ref`; local only,
  [`tests/crosscheck/README.md`](tests/crosscheck/README.md)); the
  benchmarks `babe-kv-bench` with a baseline and hot-path fixes
  ([`docs/benchmarks.md`](docs/benchmarks.md)); the generated version header
  `babe_kv/version.hpp` (one version source, `project(VERSION)`); the
  examples `running_example` (the board example of plan section 12) and
  `c_host_example` (the C facade from C11 for every built-in memory), built
  in-tree and as a `find_package(babe_kv 0.1 REQUIRED)` consumer of an
  installed package that also compiles every installed header on its own;
  this changelog.

### Fixed

- Packaging: the exported target `babe_kv::babe_kv_host` now carries the
  include directory of the C headers (through `babe_kv::c_abi`), so a
  consumer that links only the facade library finds `babe_kv_host.h`.

### Deviations from llama.cpp

Every deliberate deviation from llama.cpp `32da68d` is documented with its
rationale and the guarding tests in [`docs/semantics.md`](docs/semantics.md);
[`docs/deviations.md`](docs/deviations.md) maps every verified item and every
(tbv) marker of the plan to babe's behaviour. The main ones:

- Numerics: q8_0 follows `quantize_row_q8_0_ref`, not the SIMD path, and
  defines the result for non-finite and out-of-range blocks (S-01, S-02);
  fp16 NaN encoding as ggml's software converter (S-03); no Hadamard rotation
  of quantized K/V (S-34).
- Fixed llama.cpp bugs (decision D5): the sign of the accumulated K-shift in
  `pos_div` (S-08); recurrent `seq_rm` with `seq_id < 0` is all-or-nothing
  (decision D3, S-07).
- Stricter contracts: batch validation (S-09 to S-12, S-16), errors instead
  of asserts (S-25), `prepare()` is free of side effects (S-18), a pending
  K-shift blocks `init_batch` and `state_write` (S-23), `seq_add` / `seq_div`
  on shared cells are rejected (S-21), `INT32_MAX` is not a storable position
  (S-28).
- Atomicity: `state_read` is atomic and leaves the memory unchanged on an
  error (S-44, S-55, S-67, S-78); composite sequence operations are checked
  on every child first (S-52); a composite `apply()` and every allocation
  failure leave the memory unchanged (S-79, S-87, S-89).
- Defaults and scope: `n_kv_pad = 1` instead of 256 (S-36); selection by
  layer kinds and bindings instead of llama.cpp's architecture switch
  (S-38); one SWA window per `kv_cache` (S-26); a pure-SWA model is one
  windowed `kv` (S-13) and a pure-SWA attention part of a hybrid is one
  windowed `kv_cache` (S-75, S-81); the library defaults of `llama_context`,
  not of llama-server (S-91).

### Known limitations

- Linux (LP64) only; host memory only (`buffer_kind` 0; GPU buffers are
  reserved).
- The built-in K-shift (`rope_shift_fn`) covers plain RoPE (NORM and NEOX,
  one base for all layers, `ext_factor = 0`, `attn_factor = 1`, no
  `freq_factors`). YaRN, LongRoPE frequency factors, per-layer bases and NoPE
  layers need an engine-provided `shift_fn` (S-04, S-50).
- `hybrid_iswa` is not implemented: a hybrid model whose attention layers mix
  full and sliding-window attention is `unsupported` (llama.cpp:
  `llama_memory_hybrid_iswa`; S-75, S-81, docs/llama-mapping.md).
- Parallel hybrid layers (one layer with attention and an SSM, e.g.
  Falcon-H1) cannot be described: a layer has exactly one `layer_kind`
  (llama-verification.md part 2, C1).
- Plugin implementations cannot be children of the built-in composites; the
  C ABI v1 has no counterpart of the preparation hooks (`prepare_seq_op`,
  `prepare_apply`), so a plugin child could still fail in `apply()` after
  another child applied (docs/abi.md, S-79).
- Not modelled: M-RoPE (`n_pos_per_token > 1`), MLA models without V, the
  non-causal `SWA_FULL` mask exception and `block_uniform` masks, recurrent
  rollback snapshots (`n_rs_seq > 0`), defragmentation, layer sharing
  (`kv_reuse_from`) (S-16, S-91).
- Plugins cannot be unloaded (`allow_unload` / `shutdown` are reserved).
- Crosscheck item 2 (operations and state bytes against `libllama` with
  GGUF models) is not done; item 1 runs locally only.
- Known costs: the dry run of `init_batch`, per-cell sequence operations,
  the staging of `state_read` and the transposed V of single tokens
  (docs/benchmarks.md, "Known costs").

### Planned for v0.2

Fuzzing (`BABE_KV_FUZZ`, fuzz smoke and nightly), an `abidiff` baseline,
`allow_unload` / `shutdown`, session files, crosscheck item 2 with small GGUF
models, `babe-kv-sim`, hard coverage limits, defragmentation, M-RoPE,
`hybrid_iswa` (hybrid models with mixed full and sliding-window attention),
parallel hybrid layers, plugin children in composites (a C ABI 1.x
preparation hook), YaRN and other RoPE variants in the built-in K-shift, and
the performance work listed in docs/benchmarks.md.

[Unreleased]: https://github.com/f-3-l-i-x/babe-kv-cache/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/f-3-l-i-x/babe-kv-cache/releases/tag/v0.1.0
