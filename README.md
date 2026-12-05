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

**v0.1.0** (see [`CHANGELOG.md`](CHANGELOG.md)): milestones **M0 to M11** of
[`docs/plan.md`](docs/plan.md) (section 15) are done.

- M0-M5: scaffold and CI, core types and numerics (f32, f16, q8_0
  bit-identical with ggml's reference), the batch allocator, the standard KV
  cache (metadata and tensor data), the testkit with the property tests and
  a toy transformer that checks decoding through the cache against a
  cache-free reference;
- M6: the memory registry, the plugin C ABI v1 with the SDK and
  `babe_kv_add_plugin()`, the `dlopen` loader, the loopback plugin, the
  plain-C plugin `c_minimal_kv`, the host C facade `babe_kv_host.h` (also as
  `libbabe_kv_host.so`) with Python tests through `ctypes`, the conformance
  suite C-01..C-15 and the tools `babe-kv-inspect` and `babe-kv-conformance`;
- M7: state I/O with llama.cpp's payload layout and the host envelope
  ([`docs/state-format.md`](docs/state-format.md)), the K-shift with the
  built-in RoPE rotation, and `babe_kv_policies` (prompt cache reuse,
  context shift, checkpoints, rollback; [`docs/policies.md`](docs/policies.md));
- M8: `composite_memory` and the sliding-window cache `kv_iswa`;
- M9: the recurrent memory `recurrent`;
- M10: the hybrid memory `hybrid` with an atomic composite `apply()`;
- M11: the ABI 1.0 freeze of the C ABI and the host facade
  ([`docs/abi.md`](docs/abi.md)), the deviation audit
  ([`docs/deviations.md`](docs/deviations.md)), crosscheck item 1 against
  llama-cpp-python's ggml ([`tests/crosscheck/README.md`](tests/crosscheck/README.md)),
  the benchmarks ([`docs/benchmarks.md`](docs/benchmarks.md)) and the
  release preparation (version header, examples, install check, changelog).

Known limitations and the v0.2 list are in [`CHANGELOG.md`](CHANGELOG.md).

## Supported memories

| Name | Class (`model_memory_spec::classify`) | llama.cpp counterpart | Notes |
|---|---|---|---|
| `kv` | `attention`: only full attention layers, or only SWA layers | `llama_kv_cache` | unified or one stream per sequence; f32 / f16 / q8_0 K and V; rows or transposed V; K-shift; state I/O |
| `kv_iswa` | `attention_swa`: full and sliding-window attention layers mixed | `llama_kv_cache_iswa` | a base cache and a SWA cache; `swa_full`; checkpoints of the window |
| `recurrent` | `recurrent`: only recurrent layers | `llama_memory_recurrent` | one f32 r/s state per sequence; copy-on-write `seq_cp`; suffix cuts are refused |
| `hybrid` | `hybrid`: attention and recurrent layers mixed | `llama_memory_hybrid` | an attention cache and a recurrent memory that always end every sequence at the same position |
| plugins | `custom` (vendor layer kinds) or any class | - | `.so` files with the C ABI v1, loaded from explicit paths only |

The registry selects the implementation from the layer kinds of the model
(level 1); `memory_params::impl` overrides it within the class (level 2).
Every deliberate deviation from llama.cpp `32da68d` is documented with its
tests in [`docs/semantics.md`](docs/semantics.md).

## Quick start

### Build and test

Requirements: Linux (x86-64 or another LP64 target), CMake ≥ 3.25, Ninja,
gcc ≥ 12 or clang ≥ 18. GoogleTest is first looked up with
`find_package(GTest)` and otherwise fetched with FetchContent (tag
`v1.15.2`); offline, pass `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<path>`.

```sh
cmake --preset dev-debug
cmake --build --preset dev-debug
ctest --preset dev-debug
```

Presets (the build directory is always `build/<preset>`):

| Preset | Purpose |
|---|---|
| `dev-debug`, `dev-release` | development, warnings as errors (`BABE_KV_WERROR=ON`) |
| `asan-ubsan` | AddressSanitizer + UndefinedBehaviorSanitizer (`-fno-sanitize-recover`) |
| `tsan` | ThreadSanitizer (RelWithDebInfo) |
| `coverage` | gcov instrumentation for a gcovr report |
| `debug`, `release` | as above, but without `-Werror` |

Another compiler: `CC=clang-18 CXX=clang++-18 cmake --preset dev-debug -B build/clang-debug`,
then `cmake --build build/clang-debug` and `ctest --test-dir build/clang-debug`.

The running example (the board example of plan section 12 on a small model,
with the cell table after every step) and the C facade example are built
with the library:

```sh
build/dev-debug/examples/running_example
build/dev-debug/examples/c_host_example
```

### Install and use from CMake

```sh
cmake --preset dev-release
cmake --build --preset dev-release
cmake --install build/dev-release --prefix "$HOME/.local/babe_kv"
```

This installs the headers (`include/babe_kv`), the static libraries,
`libbabe_kv_host.so`, the tools, the package configuration
(`lib/cmake/babe_kv`) and `LICENSE`, `NOTICE` and this file
(`share/doc/babe_kv`). A consumer:

```cmake
cmake_minimum_required(VERSION 3.25)
project(my_engine LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(babe_kv 0.1 REQUIRED)
add_executable(my_engine main.cpp)
target_link_libraries(my_engine PRIVATE babe_kv::babe_kv babe_kv::babe_kv_policies)
```

```cpp
#include <babe_kv/batch_allocr.hpp>
#include <babe_kv/registry.hpp>

#include <numeric>
#include <vector>

int main() {
  using namespace babe::kv;
  auto reg = memory_registry::with_builtins();  // plugins only from explicit paths
  auto spec = model_memory_spec::transformer(/*n_layer*/ 2, /*n_head_kv*/ 2, /*head_dim*/ 64);
  memory_params mp;
  mp.kv_size = 256;   // cells per stream
  mp.n_seq_max = 2;   // one stream per sequence (unified = false)
  auto mem = reg->create(spec, mp);  // classify -> attention -> "kv"

  std::vector<pos_t> pos(16);
  std::iota(pos.begin(), pos.end(), 0);
  batch_view bv;  // sequence 0, output of the last token
  bv.n_tokens = 16;
  bv.pos = pos.data();
  batch_allocr balloc;  // must outlive the context
  balloc.init(bv, mem.get(), mp.n_seq_max, /*output_all*/ false);
  auto ctx = mem->init_batch(balloc, /*n_ubatch*/ 512, /*embd_all*/ false);
  if (ctx->get_status() != memory_status::success) return 1;  // no memory slot
  do {
    if (!ctx->apply()) return 1;
    // per layer: ctx->attn()->cpy_k / cpy_v, set_input_kq_mask, get_k / get_v
  } while (ctx->next());
  return mem->seq_pos_max(0) == 15 ? 0 : 1;
}
```

[`examples/`](examples) is such a consumer (`cmake -S examples -B build/examples
-DCMAKE_PREFIX_PATH="$HOME/.local/babe_kv"`): it builds the running example
and the C facade example and compiles every installed header on its own.

Exported targets: `babe_kv::babe_kv` (the core with the C facade),
`babe_kv::babe_kv_policies`, `babe_kv::babe_kv_host` (`libbabe_kv_host.so`,
only the C facade), `babe_kv::plugin_sdk`, `babe_kv::c_abi` (the C headers
only), `babe_kv::babe_kv_static_pic` and, with `BABE_KV_INSTALL_REF=ON`,
`babe_kv::babe_kv_ref`. The version is in `babe_kv/version.hpp`
(`BABE_KV_VERSION_STRING`, `babe::kv::version_string`); the library reports
its own with `babe_kv_version()`.

### The C facade

[`babe_kv_host.h`](include/babe_kv/c/babe_kv_host.h) is a C11 interface for
hosts in other languages (Python through `ctypes`, Go through cgo): opaque
registry, memory and decode handles, status codes and an optional error
buffer, no exceptions. Link `babe_kv::babe_kv_host`:

```c
#include <babe_kv/c/babe_kv_host.h>

babe_kv_error err = {.struct_size = sizeof(err)};
babe_kv_registry* reg = NULL;
babe_kv_handle* h = NULL;
babe_kv_registry_create(&reg, &err);
babe_kv_create(reg, &spec, &params, NULL, &h, &err);    /* the registry selects */
babe_kv_decode* d = NULL;
if (babe_kv_decode_begin(h, n, pos, NULL, NULL, NULL, 512, &d, &err) == BABE_KV_OK) {
  do {
    babe_kv_decode_apply(d, &err);
    /* babe_kv_decode_cpy_kv, babe_kv_decode_set_input_kq_mask, babe_kv_decode_get_kv */
  } while (babe_kv_decode_next(d) == 1);
  babe_kv_decode_end(d);
}
babe_kv_destroy(h);
babe_kv_registry_destroy(reg);
```

A complete program (model descriptions, sequence operations, state save and
load for every built-in memory) is
[`examples/c_host_example.c`](examples/c_host_example.c); the Python
bindings of the tests are in [`tests/python/babe_kv_ctypes.py`](tests/python/babe_kv_ctypes.py).

### Writing a plugin

A plugin is a shared object whose only export is `babe_kv_plugin_entry_v1`
(C ABI v1, frozen as 1.0, [`docs/abi.md`](docs/abi.md)). In C++ the SDK
wraps any `memory_i`:

```cpp
#include <babe_kv/kv_cache.hpp>
#include <babe_kv/plugin_sdk.hpp>

#include <memory>

namespace {
std::unique_ptr<babe::kv::memory_i> create(const babe::kv::model_memory_spec& spec,
                                           const babe::kv::memory_params& params) {
  return std::make_unique<babe::kv::kv_cache>(spec, params);
}
constexpr const char* arch[] = {"acme-arch"};
constexpr babe::kv::sdk::plugin_def ring_def{
    .name = "acme.ring_kv",
    .version = "1.0.0",
    .description = "example plugin",
    .caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_MULTI_STREAM |
            BABE_KV_CAP_SEQ_CP | BABE_KV_CAP_F16,
    .arch_bindings = arch,  // the default implementation for this architecture
    .create = &create,
};
}  // namespace

BABE_KV_DEFINE_PLUGINS(babe::kv::sdk::descriptor<ring_def>())
```

```cmake
find_package(babe_kv 0.1 REQUIRED)
babe_kv_add_plugin(acme_ring_kv SOURCES acme_ring_kv.cpp)   # C plugins: C_ONLY
```

`babe_kv_add_plugin()` builds a `MODULE` with hidden visibility, a version
script that exports only the entry point, `--exclude-libs,ALL` and
`--no-undefined`. A host loads it from an explicit path
(`memory_registry::load_plugin`, `babe_kv_registry_load_plugin`); every load
is logged. The complete example with its host is
[`examples/plugin_example`](examples/plugin_example); a plugin in plain C11 is
[`plugins/c_minimal_kv`](plugins/c_minimal_kv). Check a plugin with the
installed tools:

```sh
"$HOME/.local/babe_kv/bin/babe-kv-inspect" --plugin build/example/acme_ring_kv.so --model transformer --arch acme-arch
"$HOME/.local/babe_kv/bin/babe-kv-conformance" build/example/acme_ring_kv.so
```

### Tools

```sh
# list implementations (built-ins and explicitly loaded plugins) and show
# which one the registry selects for a model, and why the others are not
build/dev-debug/tools/babe-kv-inspect --plugin build/dev-debug/plugins/babe_kv_c_minimal_kv.so \
    --model iswa --kv-size 4096 --n-seq-max 2
# run the conformance suite against a built-in or every implementation of a plugin
build/dev-debug/tools/babe-kv-conformance -v kv build/dev-debug/plugins/babe_kv_c_minimal_kv.so
```

## Tests and CI

CTest labels:

| Label | Content |
|---|---|
| `unit` | unit tests of every component, the testkit and the policies; every public header compiles on its own |
| `numeric` | fp16 (exhaustive), q8_0, RoPE against transcriptions of ggml's reference code |
| `golden` | the board numbers of plan 13.3 (G-01..G-17) |
| `property` | random operation sequences against the testkit's models, with a shrinker |
| `state` | state I/O, golden state files, damaged inputs |
| `conformance` | C-01..C-15 for every implementation on every path (built-in, loopback plugin, in-process SDK) |
| `plugin` | loader, ABI freeze and compatibility, negative plugins, C facade, exports, install test (PL-01..PL-16) |
| `python` | pytest over the C facade through `ctypes` (`BABE_KV_PYTHON_TESTS=ON`) |
| `example` | the programs of `examples/` |
| `crosscheck` | against llama-cpp-python's ggml (`BABE_KV_CROSSCHECK=ON`, local only) |

Property tests run `BABE_KV_PROP_ITERS` random cases per test (default 200)
from the base seed `BABE_KV_SEED`; a failure prints the case seed and a
minimised C++ reproducer:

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

Python tests (numpy-based tests skip themselves without numpy):

```sh
cmake --preset dev-debug -DBABE_KV_PYTHON_TESTS=ON -DPython3_EXECUTABLE=/path/to/venv/bin/python
cmake --build --preset dev-debug
ctest --preset dev-debug -L python
```

In sanitizer builds the Python tests preload the sanitizer runtime
(`LD_PRELOAD`, see [`docs/abi.md`](docs/abi.md), "Sanitizers and plugins").
On kernels with a large `vm.mmap_rnd_bits` the sanitizer runtimes need less
address space randomisation: `sudo sysctl -w vm.mmap_rnd_bits=28` (as in CI)
or, without root, `setarch -R ctest --preset tsan`.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), ubuntu-24.04):

| Job | Content |
|---|---|
| build-test | gcc-12, gcc-13, gcc-14, clang-18 × Debug, Release: build and all tests |
| sanitizers | ASan + UBSan with gcc-13 and clang-18 (with `-fsanitize=function`), TSan with clang-18 |
| lint | clang-format-18 and clang-tidy-18 over every C and C++ source |
| coverage | gcovr report (no threshold in v0.1) |
| abi | the ABI freeze, plugins built against the frozen 1.0 and a future 1.1 header, `nm -D` export checks |
| install-test | `cmake --install`, then `examples/plugin_example` and `examples/` against the installed package |
| python | Python 3.13 with numpy and pytest |
| bench-smoke | every benchmark case once (`babe-kv-bench --smoke`) |

## CMake options

`BABE_KV_BUILD_TESTS`, `BABE_KV_BUILD_TOOLS`, `BABE_KV_BUILD_EXAMPLES` (ON for
a top-level build), `BABE_KV_WERROR`, `BABE_KV_SANITIZE` (`address;undefined`
or `thread`), `BABE_KV_COVERAGE`, `BABE_KV_SHARED` (`babe_kv` as a shared
library), `BABE_KV_INSTALL_REF`, `BABE_KV_PYTHON_TESTS`, `BABE_KV_CROSSCHECK`
(local crosscheck against llama-cpp-python's ggml,
[`tests/crosscheck/README.md`](tests/crosscheck/README.md)),
`BABE_KV_BENCHMARKS` (`babe-kv-bench`, [`docs/benchmarks.md`](docs/benchmarks.md)),
`BABE_KV_PLUGIN_NO_UNDEFINED` (`--no-undefined` for plugins).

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
- [`CHANGELOG.md`](CHANGELOG.md): releases, known limitations, the v0.2 list

## License

MIT, see [`LICENSE`](LICENSE). The logic closely follows llama.cpp / ggml (MIT);
the attribution and the list of ported files are in [`NOTICE`](NOTICE), which
is installed with the package.
