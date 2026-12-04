# babe-kv-cache

Eine eigenständige C++20-Bibliothek (`babe_kv`), die das Speicher-Subsystem von
[llama.cpp](https://github.com/ggml-org/llama.cpp) nachbildet: KV-Cache,
Sliding-Window-Cache (iSWA), rekurrenten Speicher und Hybrid. Dazu kommt eine
Plugin-Architektur mit eingebauter Registry und `dlopen`-Plugins über eine
stabile C-ABI v1.

## Ziel

- Die Speicherverwaltung von llama.cpp (`llama_memory_i`, `llama_kv_cells`,
  `llama_kv_cache`, `_iswa`, `llama_memory_recurrent`, `llama_memory_hybrid`,
  `llama_batch_allocr`) ohne llama.cpp und ohne GGML nachbauen.
- Das Verhalten wird gegen llama.cpp (Commit `32da68d`) geprüft. Jede bewusste
  Abweichung steht mit Test in [`docs/semantics.md`](docs/semantics.md).
- **Ebene 1:** Die Modellarchitektur (`model_memory_spec`) wählt die
  Implementierung. **Ebene 2:** Der Betreiber setzt Policies (`memory_params`).
- Neue Modellfamilien bekommen ihren Speicher per Plugin, ohne den Kern zu ändern.
- Nicht enthalten: Modellgraph, GGUF-Loader, Tokenizer, Sampler, GPU-Puffer.

## Status

Meilenstein **M0** (Repository-Gerüst, Build, CI) ist umgesetzt. Es gibt noch
keinen Bibliothekscode, nur einen Smoke-Test. Die Reihenfolge der weiteren
Meilensteine (M1 bis M11, Schnittlinie v0.1) steht in
[`docs/plan.md`](docs/plan.md), Abschnitt 15.

## Build

Voraussetzungen: Linux, CMake ≥ 3.25, Ninja, gcc ≥ 12 oder clang ≥ 18.
GoogleTest wird zuerst per `find_package(GTest)` gesucht und sonst per
FetchContent (Tag `v1.15.2`) geladen.

```sh
cmake --preset dev-debug
cmake --build --preset dev-debug
ctest --preset dev-debug
```

Presets (Build-Verzeichnis jeweils `build/<preset>`):

| Preset | Inhalt |
|---|---|
| `dev-debug`, `dev-release` | Entwicklung, Warnungen als Fehler (`BABE_KV_WERROR=ON`) |
| `asan-ubsan` | AddressSanitizer + UndefinedBehaviorSanitizer (`-fno-sanitize-recover`) |
| `tsan` | ThreadSanitizer |
| `coverage` | gcov-Instrumentierung für einen gcovr-Bericht |
| `debug`, `release` | wie oben, aber ohne `-Werror` |

Mit clang: `CC=clang CXX=clang++ cmake --preset dev-debug -B build/clang-dev-debug`.

Ohne Netz: `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<pfad-zu-googletest>`.

Wichtige CMake-Optionen: `BABE_KV_BUILD_TESTS`, `BABE_KV_WERROR`,
`BABE_KV_SANITIZE` (`address;undefined` oder `thread`), `BABE_KV_COVERAGE`,
`BABE_KV_SHARED`, `BABE_KV_INSTALL_REF`, `BABE_KV_PYTHON_TESTS`,
`BABE_KV_CROSSCHECK`.

## Architekturüberblick

- **Kern `babe_kv`:** Basistypen, dtypes (f32, f16, q8_0), Tensorablage,
  `batch_allocr`, die Schnittstellen `memory_i`/`memory_context_i` und die vier
  eingebauten Implementierungen `kv`, `kv_iswa`, `recurrent`, `hybrid`.
- **Registry und Plugins:** `memory_registry` wählt die Implementierung nach
  Architektur, Plugin-Bindung oder explizitem Override. Plugins sind `.so`-Dateien
  mit dem einzigen Export `babe_kv_plugin_entry_v1` (C-ABI v1, Details in
  [`docs/abi.md`](docs/abi.md)).
- **`babe_kv_policies`:** engine-nahe Helfer (Prompt-Cache-Wiederverwendung,
  Context-Shift, Checkpoints, Rollback).
- **`babe_kv_ref`:** Referenz-Attention, RoPE und Spielmodelle als Test-Orakel.
- **C-Fassade `babe_kv_host.h`:** für Python-Tests und eine spätere Engine.

Weitere Dokumente:

- [`docs/plan.md`](docs/plan.md): verbindlicher Plan
- [`docs/design.md`](docs/design.md): Designübersicht
- [`docs/llama-mapping.md`](docs/llama-mapping.md): Abbildung llama.cpp → babe_kv
- [`docs/abi.md`](docs/abi.md): Plugin-C-ABI v1
- [`docs/state-format.md`](docs/state-format.md): State-Format
- [`docs/semantics.md`](docs/semantics.md): Semantik und Abweichungen von llama.cpp
- [`docs/policies.md`](docs/policies.md): Policies und Engine-Helfer

## Lizenz

MIT, siehe [`LICENSE`](LICENSE). Die Logik ist eng an llama.cpp / ggml (MIT)
angelehnt; die Attribution steht in [`NOTICE`](NOTICE).
