# babe-kv-cache

A standalone C++20 library (`babe_kv`) that re-implements the memory subsystem
of [llama.cpp](https://github.com/ggml-org/llama.cpp): KV cache,
sliding-window cache (iSWA), recurrent memory and hybrid memory. On top of that
it provides a plugin architecture with a built-in registry and `dlopen` plugins
through a stable C ABI, frozen as ABI 1.0.

## Goals

- Rebuild llama.cpp's memory management (`llama_memory_i`, `llama_kv_cells`,
  `llama_kv_cache`, `_iswa`, `llama_memory_recurrent`, `llama_memory_hybrid`,
  `llama_batch_allocr`) without depending on llama.cpp or GGML.
- Behaviour is checked against llama.cpp (commit `32da68d`). Every deliberate
  deviation is documented, with a test, in [`docs/semantics.md`](docs/semantics.md);
  [`docs/deviations.md`](docs/deviations.md) maps every verified llama.cpp
  item to babe's behaviour, its entry and its tests.
- **Level 1:** the model architecture (`model_memory_spec`) picks the
  implementation. **Level 2:** the operator configures policies (`memory_params`).
- New model families get their memory through a plugin, without changing the core.
- Out of scope: model graph, GGUF loader, tokenizer, sampler, GPU buffers.

## Status

Milestones **M0 to M10** are done:
scaffold and CI, core types and numerics, batch allocator, the standard KV cache
(metadata and tensor data), the testkit with the property tests, a toy
transformer that checks decoding through the cache against a cache-free
reference, the plugin architecture of M6, the state I/O, K-shift and
engine policies of M7, the composite base and the sliding-window cache
of M8, the recurrent memory of M9 and the hybrid memory of M10:

- the memory registry, the plugin C ABI v1 with the SDK and
  `babe_kv_add_plugin()`, the `dlopen` loader and the loopback plugin (the
  built-in `kv` through the C ABI);
- `c_minimal_kv`, a KV memory written in plain C11 against the ABI header
  only, and negative / ABI-compatibility test plugins (`plugins/bad`);
- the host C facade `babe_kv_host.h` (also as `libbabe_kv_host.so`) with
  Python tests through `ctypes`;
- the conformance suite C-01..C-15 and the tools `babe-kv-inspect` and
  `babe-kv-conformance`;
- state I/O of the KV cache (M7): `state_write` / `state_read` with
  llama.cpp's payload layout, whole memory or one sequence (also into
  another sequence), atomic reads, and the host envelope `save_state` /
  `load_state` (model fingerprint, params digest, CRC-32) used by the C
  facade; the format is described in
  [`docs/state-format.md`](docs/state-format.md) and frozen by the golden
  files `tests/data/state_v1*.bin`;
- the K-shift (M7): `init_update(shift_fn)` rotates K of every layer by the
  accumulated shifts (`seq_add` / `seq_div`), with the built-in RoPE rotation
  `babe::kv::rope_shift_fn(spec)` for f32, f16 and q8_0 K (also through the
  C ABI and as `babe_kv_update_rope` in the C facade);
- `babe_kv_policies` (M7): prompt cache reuse (common prefix, llama-server's
  chunk reuse `n_cache_reuse`), context shift, context checkpoints and the
  decode rollback, as described in [`docs/policies.md`](docs/policies.md).

- the sliding-window cache `kv_iswa` (M8): `composite_memory` (children
  that place the same ubatches, every sequence operation checked on every
  child first, atomic state reads across children) and `kv_cache_iswa` (a
  base cache for the full-attention layers and a SWA cache for the
  sliding-window layers, as `llama_kv_cache_iswa`), selected for models that
  mix both layer kinds, also through the loopback plugin and the C facade;
  verified against a model of the composite in the testkit (P-ATOM,
  P-SWA-1/2, P-SWA-ATOM, P-STATE, P-SHIFT), the golden tests G-16 / G-17 and
  golden state files, with the engine policies (checkpoints of the window,
  context shift with `swa_full`, rollback) and the conformance suite.

- the recurrent memory `recurrent` (M9, `memory_recurrent`, as
  `llama_memory_recurrent`): one state per sequence in f32 r/s rows,
  llama.cpp's slot search with the reorder into a contiguous block,
  copy-on-write after `seq_cp` and zeroing of new states done by `apply()`,
  the verified `seq_rm` rule (with `seq_rm(-1, ...)` all-or-nothing, decision
  D3), atomic state I/O with llama.cpp's payload layout, selected for models
  whose layers are all recurrent, also through the loopback plugin and the C
  facade; verified with a toy recurrent model (Mamba's state shapes) against
  its cache-free reference, a model of the memory in the testkit (P-REC,
  P-ATOM, P-STATE), G-17 with and without checkpoints, golden state files,
  the engine policies (checkpoints of the full state, the context shift that
  moves only the position, rollbacks reported as refused) and the
  conformance suite on every path.

- the hybrid memory `hybrid` (M10, `memory_hybrid`, as
  `llama_memory_hybrid`): an attention cache and a recurrent memory over
  the same sequences and ubatches, llama.cpp's split, `seq_rm` decided by
  the recurrent part first (a suffix cut such as `seq_rm(0, 9, -1)` after 60
  tokens is refused and changes neither part; `seq_rm(-1, ...)`
  all-or-nothing, D3), the other sequence operations checked so that both
  parts always end every sequence at the same position (H1), checkpoints of
  the recurrent part whose restore truncates the attention part in the same
  call, atomic state reads; selected for models that mix attention and
  recurrent layers, also through the loopback plugin and the C facade;
  verified with a toy hybrid model (layers of the toy transformer and the
  toy recurrent model) against its cache-free reference, a model of the
  memory in the testkit (P-HYB with H1 after every operation, P-ATOM,
  P-STATE), the board statement G-15, G-17 with and without checkpoints,
  golden state files, the engine policies (checkpoints of the recurrent
  part, the context shift of the attention part, rollbacks reported as
  refused) and the conformance suite on every path.

M11 (part of the release v0.1.0) adds the ABI 1.0 freeze of the C ABI and
the host facade ([`docs/abi.md`](docs/abi.md)), the deviation audit
([`docs/deviations.md`](docs/deviations.md)), crosscheck item 1 against
llama-cpp-python's ggml (fp16 bit-identical for all 2^32 inputs, q8_0
bit-identical with `quantize_row_q8_0_ref`; local only,
[`tests/crosscheck/README.md`](tests/crosscheck/README.md)) and the
benchmarks `babe-kv-bench` with a baseline
([`docs/benchmarks.md`](docs/benchmarks.md)).

The release v0.1.0 completes M11 ([`docs/plan.md`](docs/plan.md), section 15).

## Build

Requirements: Linux, CMake ≥ 3.25, Ninja, gcc ≥ 12 or clang ≥ 18.
GoogleTest is first looked up with `find_package(GTest)` and otherwise fetched
with FetchContent (tag `v1.15.2`).

```sh
cmake --preset dev-debug
cmake --build --preset dev-debug
ctest --preset dev-debug
```

Presets (build directory is always `build/<preset>`):

| Preset | Purpose |
|---|---|
| `dev-debug`, `dev-release` | development, warnings as errors (`BABE_KV_WERROR=ON`) |
| `asan-ubsan` | AddressSanitizer + UndefinedBehaviorSanitizer (`-fno-sanitize-recover`) |
| `tsan` | ThreadSanitizer |
| `coverage` | gcov instrumentation for a gcovr report |
| `debug`, `release` | as above, but without `-Werror` |

With clang: `CC=clang CXX=clang++ cmake --preset dev-debug -B build/clang-dev-debug`.

Offline: `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<path-to-googletest>`.

Property tests (ctest label `property`) run `BABE_KV_PROP_ITERS` random cases
per test (default 200) from the base seed `BABE_KV_SEED`; a failure prints the
case seed and a minimised C++ reproducer:

```sh
ctest --preset dev-release -L property
BABE_KV_PROP_ITERS=20000 ctest --preset dev-release -L property   # nightly
BABE_KV_PROP_ITERS=1000 BABE_KV_SEED=0x5EED5EED ctest --preset asan-ubsan -L property  # nightly
```

The P-EQ tolerance calibration (docs/semantics.md S-32) runs 8 model seeds by
default; `BABE_KV_PEQ_CALIB_SEEDS=1000` repeats the full measurement:

```sh
BABE_KV_PEQ_CALIB_SEEDS=1000 build/dev-release/tests/property/babe_kv_property \
    --gtest_filter=PEq1.ToleranceCalibration
```

Python tests (ctest label `python`, pytest over the C facade via `ctypes`;
numpy-based tests skip themselves without numpy):

```sh
cmake --preset dev-debug -DBABE_KV_PYTHON_TESTS=ON -DPython3_EXECUTABLE=/path/to/venv/bin/python
cmake --build --preset dev-debug
ctest --preset dev-debug -L python
```

In sanitizer builds the Python tests preload the sanitizer runtime
(`LD_PRELOAD`, see [`docs/abi.md`](docs/abi.md), "Sanitizers and plugins").

## Tools and plugins

```sh
# list implementations (built-ins and explicitly loaded plugins) and show
# which one the registry selects for a model, and why the others are not
build/dev-debug/tools/babe-kv-inspect --plugin build/dev-debug/plugins/babe_kv_c_minimal_kv.so \
    --model iswa --kv-size 4096 --n-seq-max 2
# run the conformance suite against a built-in or every implementation of a plugin
build/dev-debug/tools/babe-kv-conformance -v kv build/dev-debug/plugins/babe_kv_c_minimal_kv.so
```

A plugin is a shared object whose only export is `babe_kv_plugin_entry_v1`.
C++ plugins use the SDK (`include/babe_kv/plugin_sdk.hpp`), C plugins only the
headers (`plugins/c_minimal_kv`); both are built with `babe_kv_add_plugin()`
from the installed package (`find_package(babe_kv)`, example in
[`examples/plugin_example`](examples/plugin_example)). Plugins are loaded only
from explicit paths and every load is logged.

Important CMake options: `BABE_KV_BUILD_TESTS`, `BABE_KV_WERROR`,
`BABE_KV_SANITIZE` (`address;undefined` or `thread`), `BABE_KV_COVERAGE`,
`BABE_KV_SHARED`, `BABE_KV_BUILD_TOOLS`, `BABE_KV_INSTALL_REF`,
`BABE_KV_PYTHON_TESTS`, `BABE_KV_CROSSCHECK` (local crosscheck against
llama-cpp-python's ggml, [`tests/crosscheck/README.md`](tests/crosscheck/README.md)),
`BABE_KV_BENCHMARKS` (`babe-kv-bench`, [`docs/benchmarks.md`](docs/benchmarks.md)).

## Architecture overview

- **Core `babe_kv`:** base types, dtypes (f32, f16, q8_0), tensor storage,
  `batch_allocr`, the interfaces `memory_i`/`memory_context_i` and the four
  built-in implementations `kv`, `kv_iswa`, `recurrent`, `hybrid`.
- **Registry and plugins:** `memory_registry` selects the implementation by
  architecture, plugin binding or explicit override. Plugins are `.so` files
  whose only export is `babe_kv_plugin_entry_v1` (C ABI v1, frozen as 1.0
  together with the C facade; details and evolution rules in
  [`docs/abi.md`](docs/abi.md)).
- **`babe_kv_policies`:** engine-side helpers (prompt cache reuse, context
  shift, checkpoints, rollback).
- **`babe_kv_ref`:** reference attention, RoPE and toy models used as test oracles.
- **C facade `babe_kv_host.h`:** for Python tests and a future engine; also
  built as `libbabe_kv_host.so`, which exports only the facade.
- **Tools:** `babe-kv-inspect` (plugin metadata, capabilities, selection) and
  `babe-kv-conformance` (conformance suite against any implementation).

Further documents:

- [`docs/plan.md`](docs/plan.md): binding implementation plan
- [`docs/design.md`](docs/design.md): design overview
- [`docs/llama-mapping.md`](docs/llama-mapping.md): mapping llama.cpp → babe_kv
- [`docs/abi.md`](docs/abi.md): plugin C ABI and host C facade (ABI 1.0 freeze)
- [`docs/state-format.md`](docs/state-format.md): state format
- [`docs/semantics.md`](docs/semantics.md): semantics and deviations from llama.cpp
- [`docs/deviations.md`](docs/deviations.md): deviation audit (verification items and plan (tbv) markers → S-IDs → tests)
- [`docs/llama-verification.md`](docs/llama-verification.md): verified llama.cpp facts
- [`docs/policies.md`](docs/policies.md): policies and engine helpers
- [`docs/benchmarks.md`](docs/benchmarks.md): `babe-kv-bench`, baseline results and known costs
- [`tests/crosscheck/README.md`](tests/crosscheck/README.md): crosscheck against llama.cpp's ggml (results)

## License

MIT, see [`LICENSE`](LICENSE). The logic closely follows llama.cpp / ggml (MIT);
attribution is in [`NOTICE`](NOTICE).
