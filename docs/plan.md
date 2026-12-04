# Plan: babe-kv-cache

Dies ist ein Plan, kein Code. Er enthält Deklarationen und Struktur-Layouts, aber keine Funktionsrümpfe. Der Text ist auf Deutsch, Bezeichner sind auf Englisch.

**(zv)** steht im ganzen Dokument für **„(aus llama.cpp, zu verifizieren)“**. Gemeint ist Wissen über llama.cpp-Interna, das nicht auf dem Miro-Board steht (Board-Stand: Commit 32da68d).

Der Plan führt drei Entwürfe zusammen und berücksichtigt zwei Reviews:
- **Fidelity-Entwurf:** Abbildung auf llama.cpp und Klassenstruktur.
- **Plugin-Entwurf:** ABI-Regeln, Fähigkeiten (Capabilities), Loopback und Lebensdauer.
- **Test-Entwurf:** Verträge, Testkit, Property-Tests, Composite-Basis und das Nullen der Puffer.

### Getroffene Entscheidungen

| Thema | Entscheidung | Begründung |
|---|---|---|
| Namensraum, Präfix | `babe::kv`, C-Präfix `babe_kv_`, Header unter `include/babe_kv/` | eindeutig und passend zum Repo-Namen |
| Stil | snake_case-Typen wie in llama.cpp (`memory_i`, `kv_cells`, `kv_cache`) | Durch die 1:1-Abbildung auf den Quelltext lässt sich leichter gegen llama.cpp prüfen. |
| Sprachstandard | C++20 ohne Extensions, C11 für die C-Header. Minimum sind **gcc 12** und clang 18. | Gründe: `std::span` und `_Float16` als fp16-Orakel. M0 prüft die lokale gcc-Version. |
| Fehler | **C++:** Exceptions bei Konstruktion, Steuerung und Vertragsbruch. Der Hot Path (`apply`, `cpy_*`, `get_*`, Maske) ist `noexcept`; `cpy_*` liefert `[[nodiscard]] bool`. **C-ABI:** Statuscodes plus ein optionaler `babe_kv_error`-Puffer des Aufrufers (`NULL` ist erlaubt). | Den Hot Path setzt der Compiler durch. Die Besitzfrage für Fehlertexte entfällt. |
| Wer splittet | Die Speicher-Implementierung wählt die Split-Strategie in `init_batch`, wie llama.cpp. Composites geben dieselben UBatches über das interne `detail::composable_i::init_ubatches` an ihre Kinder. In der ABI ruft das Plugin Split-Callbacks des Hosts auf. Die UBatches liegen in einer Arena des `batch_allocr`. | Treue zu llama.cpp, und es gibt eine klare Lebensdauer (siehe 4.4). |
| `kv_size` | `kv_size` zählt immer die **Zellen pro Stream**; gesamt sind es `kv_size × n_stream`. Umrechnung über `policies::kv_size_from_n_ctx(n_ctx, n_seq_max, unified)`: bei unified `n_ctx`, sonst `n_ctx / n_seq_max` **(zv: `n_ctx_seq`)**. | Eindeutig. Die 512 MiB auf dem Board entsprechen `n_ctx = 4096` insgesamt. Das Zellbeispiel auf dem Board (Zellen bis 4095 pro Slot) entspricht `n_ctx = 8192` und bekommt einen eigenen Golden-Test (G-01c). |
| `n_kv`-Padding | Policy `n_kv_pad`, Standardwert **1** (genau wie das Board). 256 wie in llama.cpp **(zv)** ist einstellbar. | Ein Test zeigt, dass beide Werte dasselbe Ergebnis liefern. |
| V-Layout | Standard sind Zeilen (`v_trans = false`). `v_trans = true` ist erlaubt, aber nicht zusammen mit q8_0. | Damit funktioniert q8_0 für V ohne die Flash-Attention-Bedingung. |
| `find_slot` | Nicht zusammenhängende Slots sind erlaubt (Indexliste). Die Policy `require_contiguous` dient Treuetests. | Ohne Graph kostet das nichts. Neueres llama.cpp verhält sich ebenso **(zv)**. |
| SWA: alte Zellen | Zellen außerhalb des Fensters werden lazy in `find_slot` wiederverwendet. `apply_ubatch` entfernt danach ältere Positionen der Sequenz (Invariante I7) **(zv)**. | Gleiches Verhalten wie llama.cpp, und es entstehen keine Löcher. |
| Kopien zwischen Streams | `seq_cp` kopiert **sofort** per `memcpy`. Es gibt kein aufgeschobenes `sc_info`. | Ohne Graph gibt es keinen Grund zum Aufschieben; veraltete Daten sind damit ausgeschlossen. |
| Ausstehender K-Shift | Vertrag V5: Solange ein Shift aussteht, liefert `init_batch` `failed_prepare` und `state_write` wirft `error(pending_update)`. Das gilt bis `init_update().apply()`. | Sonst rechnet die Attention unbemerkt falsch. |
| `get_can_shift` | Werte wie in llama.cpp **(zv)**: `kv` = RoPE vorhanden und `n_pos_per_token == 1`; `kv_iswa` = `base.size == swa.size` (nur mit `swa_full`); `recurrent` = `true` (`init_update` liefert `no_update`); `hybrid` = Wert des Attention-Kinds. | Treue zu llama.cpp |
| Rekurrentes `seq_cp` | Die Metadaten werden geteilt, wie in llama.cpp. Die physische Copy-on-Write-Kopie und das Nullen macht die Bibliothek in `apply()` per `memcpy`. | Die Engine braucht kein `s_copy`-Gather. |
| Hybrid `seq_rm(0,9,-1)` | Wie llama.cpp: Der rekurrente Teil lehnt ab. Das Ergebnis ist `false`, der Zustand bleibt unverändert. | Eine Rekurrenz lässt sich nicht zurückrechnen. Die Board-Aussage gilt nur für den Attention-Teil (siehe Frage 3). |
| Atomarität | Verträge V1–V3. Composites prüfen **alle** `seq_*` vorher bei allen Kindern und führen erst dann aus. | Es bleibt kein halber Zustand zurück. |
| Checkpoints | `state_read(seq, state_partial_only)` ist bei Composites **atomar**: Das andere Kind wird im selben Aufruf gekürzt. `checkpoint_store` ruft nur diese Operation auf. | H1 und V4 gelten nach jeder öffentlichen Operation. |
| `seq_keep` | Wie in llama.cpp wirkt es nur auf den Stream von `s` **(zv)**. Beide Modi werden getestet. | Treue. Bei unified ist das Ergebnis identisch. |
| `seq_add`/`seq_div` auf geteilten Zellen | Abgelehnt mit `error(unsupported)`, bevor irgendetwas geändert wird. | llama.cpp würde die Positionen aller Besitzer verschieben **(zv)**; das ist eine überraschende Semantik. |
| Plugin-Auswahl | Reihenfolge: (1) expliziter Override `params.impl`, nur innerhalb derselben Speicherklasse; (2) Architektur- bzw. Layer-Kind-Bindung eines Plugins; (3) eingebauter Default. Der Host prüft die Caps **vor** `supports()`. Es gibt kein Scoring. | Das Modell entscheidet. Neue Modellfamilien bekommen ihren Speicher per Plugin (Board-Begründung). |
| Registry | `memory_registry::with_builtins()` liefert `std::unique_ptr`. Factories werden als `shared_ptr<const memory_factory>` gespeichert und herausgegeben. Es gibt keine statischen Initialisierer. | Thread-sicher und testbar. |
| `dlclose` | In v0.1 wird nie entladen. `allow_unload` kommt in v0.2; die ABI-Felder sind reserviert. | Probleme mit `thread_local` und `atexit` in Plugins |
| Mehrere Implementierungen pro `.so` | ja, als **Array von Zeigern** | sicher gegenüber wachsenden Deskriptoren |
| GPU später | `buffer_kind` in `babe_kv_tensor_view` ist reserviert. Ein v1-Host lehnt `!= 0` ab. | vermeidet einen Major-Bruch |
| `max_seq` | 256 (`LLAMA_MAX_SEQ` **(zv)**). Das Bitset ist intern; die ABI nennt das Limit über `n_seq_idx`. | |
| Reserviert, in v0.1 nicht unterstützt | M-RoPE (`n_pos > 1`), das Zellfeld `ext`, Layer-Sharing (Gemma3n), Defrag: Felder in Struktur, State und ABI sind reserviert. In v0.1 gibt es `unsupported` bzw. ein No-Op. | begrenzt den Umfang ohne späteren Formatbruch |
| Testframework | GoogleTest: zuerst `find_package`, sonst FetchContent mit fester Version und `FETCHCONTENT_TRY_FIND_PACKAGE_MODE`. Offline-Fallback über `FETCHCONTENT_SOURCE_DIR_GOOGLETEST`. | `TEST_P`/`TYPED_TEST` für die Conformance-Suite |
| Umfang v0.1 | Feste Schnittlinie (Abschnitt 15). Fuzzing, `abidiff`, `allow_unload`, Session-Dateien, Crosscheck mit Modellen, `babe-kv-sim` und harte Coverage-Grenzen kommen in v0.2. | „erstmal“ heißt: zuerst die vier Varianten und Plugins solide |

---

## 1. Ziel und Abgrenzung

**In v0.1 enthalten**
1. Eine eigenständige C++20-Bibliothek `babe_kv` ohne llama.cpp und ohne GGML. Sie bildet das Speicher-Subsystem von llama.cpp nach: `llama_memory_i`, `llama_memory_context_i`, `llama_kv_cells`, `llama_kv_cache`, `_iswa`, `llama_memory_recurrent`, `llama_memory_hybrid` und `llama_batch_allocr`.
2. Eine eigene Tensorablage mit f32, f16 und q8_0. Die Formate sind bitgleich zu ggml **(zv)**.
3. Alle vier Varianten: `kv`, `kv_iswa`, `recurrent`, `hybrid`.
4. **Ebene 1:** Die Architektur (`model_memory_spec`) wählt die Implementierung. **Ebene 2:** Der Betreiber setzt Policies (`memory_params`).
5. **Plugins:** eine eingebaute Registry plus `.so`-Dateien über `dlopen` mit stabiler C-ABI v1, dazu ein SDK (Header und CMake-Funktion).
6. Eine schmale **Host-C-Fassade** (`babe_kv_host.h`). Python-Tests nutzen sie, später auch die Engine (z. B. über cgo).
7. **Entkopplung vom Modell,** wie es das TODO im llama.cpp-Header verlangt: Die Bibliothek bekommt Layer-Dimensionen, kein Modellobjekt.
8. **Engine-nahe Helfer** in der eigenen Bibliothek `babe_kv_policies`: Wiederverwendung des Prompt-Cache, Context-Shift, Checkpoints, Rollback und Umrechnung von `n_ctx`.

**Nicht enthalten**
- Modellgraph, GGUF-Loader, Tokenizer, Sampler, Server.
- Matmul- oder Attention-Kernels im Kern.
- GPU-Puffer.
- Kompatibilität mit dem Dateiformat von llama.cpp-Sessions.
- Andere Plattformen als Linux. `dlopen` sitzt hinter einer `dyn_lib`-Abstraktion.
- Thread-Sicherheit einer einzelnen Instanz: Eine Speicherinstanz wird von außen serialisiert. Verschiedene Instanzen dürfen parallel laufen. Registry und Loader sind thread-sicher.
- Erst in v0.2: Session-Dateien, Fuzzing, `abidiff`, `allow_unload`, Crosscheck mit GGUF-Modellen, `babe-kv-sim`, Defrag, M-RoPE.

**Entscheidung zur Referenz-Attention:** Ja, aber getrennt vom Kern. Die Bibliothek `babe_kv_ref` enthält:
- eine naive f32-Attention mit GQA,
- RoPE (NORM/NEOX) für den K-Shift,
- drei Spielmodelle als Orakel: `toy_transformer`, `toy_recurrent`, `toy_hybrid`.

Begründung:
- Die Kernaussage des Boards ist: Der Cache macht Token 1000 so billig wie Token 1, bei gleichem Ergebnis. Das lässt sich nur mit echter Rechnung prüfen: inkrementell mit Cache muss dasselbe herauskommen wie eine volle Neuberechnung.
- Ohne Rechnung testet man nur die Buchhaltung.
- `babe_kv_ref` wird optional installiert (`BABE_KV_INSTALL_REF`).

---

## 2. Architektur-Überblick

```mermaid
flowchart TD
  subgraph Engine["Engine (später) / engine_sim (Tests)"]
    SLOT[Slot-Wahl, common prefix, n_batch-Runden]
    GRAPH[Modellrechnung: QKV, RoPE, Attention]
  end
  subgraph L1["Ebene 1: festes Interface, Architektur entscheidet"]
    SPEC[model_memory_spec.classify]
    REG[memory_registry.select / create]
    MI[[memory_i / memory_context_i]]
    KV[kv_cache]
    ISWA[kv_cache_iswa = composite base + swa]
    REC[memory_recurrent]
    HYB[memory_hybrid = composite attn + recr]
  end
  subgraph L2["Ebene 2: Policies, Betreiber konfiguriert"]
    MP[memory_params: dtype, unified, v_trans, swa_full, n_kv_pad, impl-Override, options]
    POL[babe_kv_policies: prompt_cache_reuse, context_shift, checkpoint_store, rollback_batch]
  end
  subgraph PLUG["Plugins"]
    LDR[plugin_loader dlopen + Prozess-Cache]
    CABI[cabi_memory Adapter]
    SO[(.so mit babe_kv_plugin_entry_v1)]
  end
  CFAC[babe_kv_host.h C-Fassade] --> MI
  SLOT --> POL --> MI
  GRAPH -->|cpy_k, get_k, set_input_kq_mask, get_r/get_s| MI
  SPEC --> REG
  MP --> REG
  REG -->|attn_full, evtl. nur SWA| KV
  REG -->|attn_full und attn_swa| ISWA
  REG -->|nur recurrent| REC
  REG -->|attn und recurrent| HYB
  REG -.->|Arch-/Layer-Kind-Bindung oder impl-Override, Caps + supports ok| CABI
  LDR --> SO --> CABI
  KV & ISWA & REC & HYB & CABI --> MI
```

**Abbildung llama.cpp → babe_kv** (wird als Tabelle in `docs/llama-mapping.md` mit Commit-Referenz gepflegt):

| llama.cpp | babe_kv |
|---|---|
| `llama_memory_i`, `llama_memory_context_i`, `llama_memory_status` **(zv)** | `memory_i`, `memory_context_i`, `memory_status` |
| `llama_kv_cells` | `kv_cells` |
| `llama_kv_cache`, `slot_info`, `llama_kv_cache_context` **(zv)** | `kv_cache`, `kv_cache::slot_info`, `kv_cache_context` |
| `llama_kv_cache_iswa`, `llama_memory_recurrent`, `llama_memory_hybrid` | `kv_cache_iswa`, `memory_recurrent`, `memory_hybrid` |
| `llama_batch`, `llama_ubatch`, `llama_batch_allocr` **(zv)** | `batch_view`, `ubatch`, `batch_allocr` |
| `llama_hparams` (Layer-Teil), `llama_cparams` (Speicher-Teil) | `model_memory_spec`, `memory_params` |
| `llama_model::create_memory` **(zv)** | `memory_registry::create` |
| `ggml_set_rows` in `cpy_k/cpy_v` **(zv)** | `ops::set_rows` |
| K-Shift-Graph mit `ggml_rope_ext` **(zv)** | `shift_fn` (Engine-Callback), Referenz in `babe_kv_ref` |
| `llama_io_write_i/read_i` **(zv)**, `LLAMA_STATE_SEQ_FLAGS_*PARTIAL_ONLY` **(zv)** | `io_write_i/io_read_i`, `state_partial_only` |

---

## 3. Verzeichnisstruktur

```
babe-kv-cache/
├── CMakeLists.txt  CMakePresets.json  LICENSE  NOTICE  README.md  .clang-format  .clang-tidy
├── cmake/                 Warnings.cmake Sanitizers.cmake Coverage.cmake babe_kvConfig.cmake.in
│                          BabeKvPlugin.cmake (babe_kv_add_plugin) plugin.version.map
├── include/babe_kv/
│   ├── c/babe_kv_types.h      # C11: Basistypen, Status, dtype, tensor_view, error
│   ├── c/babe_kv_plugin.h     # C11: Plugin-ABI v1 (Deskriptor, vtables, Entry)
│   ├── c/babe_kv_host.h       # C11: Host-Fassade (Registry, create, decode, seq_*, state_*)
│   ├── types.hpp  error.hpp  dtype.hpp  fp16.hpp  q8_0.hpp  allocator.hpp  buffer.hpp  tensor.hpp  ops.hpp
│   ├── model_spec.hpp  params.hpp  batch.hpp  batch_allocr.hpp  io.hpp
│   ├── memory.hpp             # memory_i, memory_context_i, attn_context_i, recr_context_i, shift_fn
│   ├── kv_cells.hpp  kv_cache.hpp  composite_memory.hpp  kv_cache_iswa.hpp
│   ├── memory_recurrent.hpp  memory_hybrid.hpp
│   ├── registry.hpp  plugin_loader.hpp  plugin_sdk.hpp   # SDK: header-only
│   └── detail/composable.hpp  # internes Interface (init_ubatches, check_seq_op)
├── src/  core/ batch/ kv/ iswa/ recurrent/ hybrid/ composite/ state/ registry/ cfacade/
│         plugin/ (dyn_lib_posix, lib_cache, cabi_memory, cabi_mctx, host_trampolines)
├── policies/  include/babe_kv/policies/*.hpp  src/   # prompt_cache, context_shift, checkpoint_store, rollback, chunking, sizing
├── ref/       include/babe_kv_ref/{attention,rope,toy_transformer,toy_recurrent,toy_hybrid}.hpp  src/
├── testkit/   shadow_model, op_generator, shrinker, engine_sim, poison_allocator, board_fixture
├── plugins/
│   ├── loopback/          # alle 4 Builtins über plugin_sdk.hpp als .so, Namen babe.loopback.*
│   ├── c_minimal_kv/      # reines C11: einfacher Ring-KV (attn_full, unified, f32)
│   └── bad/               # abi_major_2.c, no_entry.c, null_vtbl.c, caps_mismatch.c, throws.cpp,
│                          # undefined_sym.c, frozen_v1_0/, future_v1_1/, host_cb_throws.cpp
├── tools/     babe-kv-inspect (Plugin-/State-Dump), babe-kv-conformance (<plugin.so>)
├── tests/     unit/ golden/ property/ conformance/ plugin/ state/ numeric/ python/ crosscheck/ data/
├── examples/  running_example.cpp   plugin_example/ (eigenes CMake-Projekt, find_package(babe_kv))
├── docs/      design.md llama-mapping.md abi.md state-format.md semantics.md policies.md
└── .github/workflows/ ci.yml nightly.yml
```

---

## 4. Kerntypen

### 4.1 Basistypen, dtype, f16, q8_0

```cpp
namespace babe::kv {
using pos_t = int32_t; using seq_id_t = int32_t;
inline constexpr int32_t max_seq = 256;                   // LLAMA_MAX_SEQ (zv)

enum class errc : int32_t { ok, invalid_arg, invalid_batch, no_slot, unsupported, refused,
                            pending_update, state_format, state_mismatch, io, oom, abi, internal };
class error : public std::runtime_error { public: error(errc, std::string msg); errc code() const; };

enum class dtype : uint32_t { f32 = 0, f16 = 1, q8_0 = 8 };   // gleiche IDs wie ggml_type (zv)
struct dtype_traits { const char* name; uint32_t block_elems; uint32_t block_bytes; bool quantized; };
const dtype_traits& traits(dtype);
size_t row_bytes(dtype, int64_t n_elems);                    // q8_0: n % 32 == 0, sonst error

uint16_t fp32_to_fp16(float);       // IEEE binary16, round-to-nearest-even, Overflow -> inf, NaN bleibt NaN
float    fp16_to_fp32(uint16_t);
struct block_q8_0 { uint16_t d; int8_t qs[32]; };            // QK8_0 = 32 (zv)
static_assert(sizeof(block_q8_0) == 34);
// exakt wie quantize_row_q8_0_ref (zv): amax in f32; d = amax/127; id = d ? 1/d : 0;
// qs[j] = roundf(x[j]*id) (Rundung weg von 0); gespeichert wird fp32_to_fp16(d)
void quantize_row_q8_0  (const float* x, block_q8_0* y, int64_t n);
void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t n);
void from_f32(dtype, const float* src, void* dst, int64_t n);
void to_f32  (dtype, const void* src, float* dst, int64_t n);
}
```

### 4.2 Speicher, Tensor, Views

```cpp
class allocator_i { public: virtual ~allocator_i();
  virtual void* allocate(size_t bytes, size_t align) = 0;
  virtual void  release(void*, size_t bytes) = 0;
  virtual bool  returns_zeroed() const = 0;           // true -> buffer spart sich das memset
  virtual void  discard(void*, size_t bytes);         // Default memset 0; mmap: madvise(MADV_DONTNEED)
};
allocator_i& default_allocator();      // 64-Byte-aligned, genullt (calloc-artig)
allocator_i& lazy_mmap_allocator();    // mmap MAP_NORESERVE, returns_zeroed = true: große Caches ohne RSS-Kosten

class buffer { public: buffer(size_t bytes, allocator_i&); std::byte* data(); size_t size() const; void zero(); };

struct tensor_view {                   // nicht besitzend, ggml-Konvention: ne[0] innen, nb = Byte-Strides
  void* data; dtype type; std::array<int64_t,4> ne; std::array<size_t,4> nb;
  bool is_contiguous() const;
};
class tensor { public:
  tensor(std::string name, dtype, std::array<int64_t,4> ne, buffer&, size_t offset);
  tensor_view view() const; tensor_view stream(uint32_t s) const; const std::string& name() const; size_t bytes() const; };

namespace ops {                        // reine Speicherbewegung plus Typkonvertierung, alle noexcept
  void set_rows (tensor_view dst, const tensor_view& src /*f32|f16*/, std::span<const uint32_t> dst_rows) noexcept;  // = ggml_set_rows
  void set_cols (tensor_view dst_vtrans, const tensor_view& src, std::span<const uint32_t> dst_cells) noexcept;      // transponiertes V
  void get_rows_f32(const tensor_view& src, std::span<const uint32_t> rows, float* dst) noexcept;
  void copy_stream(tensor_view dst, const tensor_view& src) noexcept;                                                // Kopie zwischen Streams
}
```

- **Nullen:** Alle Cache-Puffer sind beim Anlegen genullt. Grund: Maskierte Zellen haben das Gewicht 0, und `0·NaN = NaN`. Mit `returns_zeroed()` entfällt das `memset`. `clear(true)` ruft `discard` auf.
- **Layout pro Layer** (Board):
  - K: `[n_embd_k_gqa, kv_size, n_stream]`.
  - V: gleiche Form, bei `v_trans` dagegen `[kv_size, n_embd_v_gqa, n_stream]` **(zv)**.
  - Alles wird einmal im Konstruktor angelegt; danach wächst nichts mehr.

### 4.3 Layer-Beschreibung der Architektur (Ebene 1)

```cpp
enum class layer_kind : uint32_t { none = 0, attn_full = 1, attn_swa = 2, recurrent = 3,
                                   vendor_begin = 0x10000 };   // >= vendor_begin: nur per Plugin-Bindung
enum class swa_type   : uint32_t { none = 0, standard = 1, chunked = 2, symmetric = 3 };   // (zv)
enum class memory_kind: uint32_t { attention, attention_swa, recurrent, hybrid, custom };
struct rope_spec { int32_t n_rot; int32_t mode; /*0 NORM, 2 NEOX (zv)*/ float freq_base, freq_scale; };

struct layer_spec {
  layer_kind kind = layer_kind::attn_full;
  uint32_t n_head_kv = 0, head_dim_k = 0, head_dim_v = 0;   // n_embd_k_gqa = n_head_kv * head_dim_k
  uint32_t n_embd_r = 0, n_embd_s = 0;                      // rekurrent: Conv- und SSM-State pro Sequenz (flach)
  int32_t  kv_reuse_from = -1;                              // reserviert (Gemma3n (zv)); v0.1: != -1 -> unsupported
};
struct model_memory_spec {
  std::string arch;                                         // Info und Schlüssel für Plugin-Bindungen
  std::vector<layer_spec> layers;
  swa_type swa = swa_type::none; uint32_t n_swa = 0;        // global wie llama_hparams (zv)
  uint32_t n_pos_per_token = 1;                             // v0.1: nur 1 (M-RoPE reserviert)
  bool causal = true; bool alibi = false;
  std::optional<rope_spec> rope;                            // nötig für K-Shift
  memory_kind classify() const;
  uint32_t n_embd_k_gqa(int32_t il) const; uint32_t n_embd_v_gqa(int32_t il) const;
  uint64_t fingerprint() const;     // FNV-1a über alle Felder, für State-Kompatibilität
  uint64_t estimate_bytes(const struct memory_params&) const;   // ohne Allokation
  static model_memory_spec transformer(uint32_t n_layer, uint32_t n_head_kv, uint32_t head_dim);
};
```

`classify()` arbeitet die Regeln von oben nach unten ab:
1. Ein Layer-Kind `≥ vendor_begin` → `custom`.
2. Attention- und rekurrente Layer gemischt → `hybrid`.
3. Nur rekurrente Layer → `recurrent`.
4. `attn_full` **und** `attn_swa` gemischt → `attention_swa`.
5. Sonst → `attention`. Das gilt auch, wenn **alle** Attention-Layer SWA sind: Dann gibt es einen einzelnen `kv_cache` mit SWA-Maske statt einem iSWA mit leerem Basis-Kind. llama.cpp nimmt hier evtl. iSWA mit leerem Basis-Kind, das Verhalten wäre gleichwertig **(zv)**.

### 4.4 Batch und UBatch

```cpp
struct batch_view {                    // Eingabe der Engine; Token-IDs braucht der Cache nicht
  uint32_t n_tokens;
  const pos_t* pos = nullptr;          // nullptr -> ab seq_pos_max(seq)+1
  const int32_t* n_seq_id = nullptr;   // nullptr -> 1
  const seq_id_t* const* seq_id = nullptr;  // nullptr -> Sequenz 0
  const int8_t* output = nullptr;      // nullptr -> nur letzter Token (oder alle bei output_all)
};
struct ubatch {                        // == llama_ubatch (zv); Speicher in der Arena des batch_allocr
  uint32_t n_tokens = 0, n_seq_tokens = 0, n_seqs = 0, n_seqs_unq = 0; bool equal_seqs = false;
  std::span<const pos_t> pos;
  std::span<const int32_t> n_seq_id;
  std::span<const seq_id_t* const> seq_id;
  std::span<const seq_id_t> seq_id_unq;
  std::span<const int32_t> seq_idx;    // Länge n_seq_idx (= max_seq): seq -> Index in seq_id_unq, sonst -1
  std::span<const int8_t>  output;
  std::span<const uint32_t> batch_idx; // Rückabbildung auf den Index im batch_view
};
class batch_allocr {                   // == llama_batch_allocr (zv)
public:
  void init(const batch_view&, const class memory_i* mem, uint32_t n_seq_max, bool output_all);  // wirft error(invalid_batch)
  uint32_t n_tokens() const; uint32_t n_outputs() const; uint32_t n_used() const;
  pos_t seq_pos_min(seq_id_t) const; pos_t seq_pos_max(seq_id_t) const;   // innerhalb des Batches
  void   split_reset();
  ubatch split_simple(uint32_t n_ubatch);                   // Eingabereihenfolge
  ubatch split_equal (uint32_t n_ubatch, bool sequential);  // je Sequenz gleich viele Token
  ubatch split_seq   (uint32_t n_ubatch);                   // eine Sequenz pro UBatch
  ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);
};
std::vector<uint32_t> chunk_sizes(uint32_t n, uint32_t chunk);   // Engine-Helfer: 5000/2048 -> 2048,2048,904
```

**Lebensdauer:**
- Alle UBatches liegen in einer Arena, die dem `batch_allocr` gehört.
- Sie bleiben gültig bis zum nächsten `init()` oder bis zur Zerstörung des `batch_allocr`. `split_reset` macht sie nicht ungültig.
- Vertrag: Der `batch_allocr` überlebt jeden Kontext, der aus ihm entsteht. So ist es auch in `llama_context::decode` **(zv)**.

**Form je Split-Art** **(zv)**:

| Split | Form |
|---|---|
| `split_simple` | `equal_seqs = false`, `n_seq_tokens = 1`, `n_seqs = n_tokens` |
| `split_equal` / `split_seq` | `equal_seqs = true`, rechteckig `n_tokens = n_seq_tokens × n_seqs` |

`memory_recurrent` und der rekurrente Teil von Hybrid weisen UBatches mit `equal_seqs == false` mit `failed_prepare` zurück.

**Validierung in `init`** **(zv: Regeln wie `llama_batch_allocr::init`)**:
- `seq_id` liegt in `[0, n_seq_max)`.
- Positionen pro Sequenz sind lückenlos steigend.
- Die erste Position einer Sequenz ist `mem->seq_pos_max(s) + 1`.
- Bei nicht-unified gehören alle Sequenzen eines Tokens zum selben Stream.
- `n_pos_per_token > 1` wird abgelehnt.

Ein leerer Rückgabewert (`n_tokens == 0`) bedeutet: Es gibt nichts mehr zu splitten.

---

## 5. Schnittstelle `memory_i` und `memory_context_i`

```cpp
namespace babe::kv {
enum class memory_status { success, no_update, failed_prepare /* "failed to find a memory slot" */, failed_compute };
enum state_flags : uint32_t { state_all = 0, state_partial_only = 1 };   // SWA- bzw. rekurrenter Anteil (zv)
enum capability : uint64_t { cap_attn_full = 1, cap_attn_swa = 2, cap_recurrent = 4, cap_seq_cp = 8,
  cap_shift = 16 /* K-Shift/Context-Shift über init_update */, cap_partial_seq_rm = 32, cap_state_io = 64,
  cap_unified = 128, cap_multi_stream = 256, cap_f16 = 512, cap_q8_0 = 1024,
  cap_seq_add = 2048 /* seq_add/seq_div (Metadaten) */, cap_composable = 4096 /* init_ubatches */ };
struct mask_flags { bool causal = true; bool alibi = false; };

struct memory_info { std::string name, version, origin /*"builtin" | Pfad*/, state_format_id; memory_kind kind;
                     uint64_t caps; uint32_t n_stream; bool unified; swa_type swa; uint32_t n_swa; };
struct memory_breakdown { size_t k_bytes, v_bytes, r_bytes, s_bytes; std::vector<size_t> per_layer;
                          uint32_t cells_used, cells_total; std::vector<uint32_t> head_per_stream; };

class io_write_i { public: virtual ~io_write_i(); virtual void write(const void*, size_t) = 0; virtual size_t n_bytes() const = 0; };
class io_read_i  { public: virtual ~io_read_i();  virtual void read_to(void*, size_t) = 0;     virtual size_t n_bytes() const = 0; };
// Implementierungen: buffer_writer, buffer_reader, file_writer, file_reader, counting_writer (io.hpp)

// K-Shift: Engine (oder ref::rope_shift_rows) rotiert die K-Zeilen eines Streams um delta[cell] (0 = unverändert).
// k_rows hat den dtype type_k; bei f16/q8_0 gilt: dequantisieren -> rotieren -> neu quantisieren (zv).
using shift_fn = std::function<void(int32_t il, uint32_t stream, tensor_view k_rows /*alle kv_size Zellen*/,
                                    std::span<const pos_t> delta, const rope_spec&)>;

class attn_context_i {                 // Attention-Sicht des aktuellen UBatch; il = globaler Layer-Index
public:
  virtual ~attn_context_i();
  virtual bool     has_layer(int32_t il) const noexcept = 0;
  virtual uint32_t n_stream() const noexcept = 0;
  virtual std::span<const uint32_t> stream_tokens(uint32_t s) const noexcept = 0;  // UBatch-Token-Indizes in Stream s
  virtual std::span<const uint32_t> slot_indices(uint32_t s) const noexcept = 0;   // Zielzellen
  virtual uint32_t get_n_kv(int32_t il) const noexcept = 0;                         // sichtbare Zellen [0, n_kv), gepaddet
  [[nodiscard]] virtual bool cpy_k(int32_t il, const tensor_view& k_cur) noexcept = 0;  // f32|f16, ne={n_embd_k_gqa, n_tokens}
  [[nodiscard]] virtual bool cpy_v(int32_t il, const tensor_view& v_cur) noexcept = 0;
  virtual tensor_view get_k(int32_t il, uint32_t s) const noexcept = 0;   // ne={head_dim_k, n_head_kv, n_kv, 1}; data==nullptr bei Fehler
  virtual tensor_view get_v(int32_t il, uint32_t s) const noexcept = 0;   // Zeilen oder transponiert
  [[nodiscard]] virtual bool set_input_kq_mask(int32_t il, uint32_t s, float* dst,
                                 size_t row_stride /*in Elementen*/, mask_flags) const noexcept = 0;
                                 // [n_tokens_in_stream][n_kv], 0 oder -INFINITY
};
class recr_context_i {
public:
  virtual ~recr_context_i();
  virtual bool        has_layer(int32_t il) const noexcept = 0;
  virtual uint32_t    n_seqs() const noexcept = 0;              // = ubatch.n_seqs_unq
  virtual int32_t     cell(uint32_t i_seq) const noexcept = 0;  // Zeile im State-Tensor für Sequenz i des UBatch
  virtual tensor_view get_r(int32_t il) const noexcept = 0;     // [n_embd_r, mem_size], schreibbar (in-place)
  virtual tensor_view get_s(int32_t il) const noexcept = 0;     // [n_embd_s, mem_size]
  virtual int32_t     s_copy(uint32_t i_seq) const noexcept = 0; // Diagnose: Quelle der CoW-Kopie, -1 = genullt
};

class memory_context_i {
public:
  virtual ~memory_context_i();
  virtual memory_status get_status() const = 0;
  [[nodiscard]] virtual bool apply() noexcept = 0;   // belegt die Zellen des aktuellen UBatch (+ CoW/Nullen bzw. Shift)
  virtual bool next() = 0;                           // false = Ende
  virtual const ubatch& get_ubatch() const = 0;
  virtual attn_context_i* attn() { return nullptr; }
  virtual recr_context_i* recr() { return nullptr; }
};
using memory_context_ptr = std::unique_ptr<memory_context_i>;

class memory_i {
public:
  virtual ~memory_i();
  virtual const memory_info& info() const = 0;
  // Batch (Board Schritt 2). Zwei Phasen: init_* simuliert (keine Mutation), apply() schreibt.
  // n_ubatch > params.n_ubatch -> error(invalid_arg); ausstehender Shift -> failed_prepare (V5)
  virtual memory_context_ptr init_batch(batch_allocr&, uint32_t n_ubatch, bool embd_all) = 0;
  virtual memory_context_ptr init_full() = 0;                                 // Worst-Case-Reservierung
  virtual memory_context_ptr init_update(const shift_fn*, bool optimize) = 0; // nur K-Shift; optimize (Defrag) = No-Op
  virtual bool get_can_shift() const = 0;
  // Sequenzen (llama-Semantik: seq<0 alle; p0<0 -> 0; p1<0 -> inf; Bereich [p0, p1))
  virtual void  clear(bool data) = 0;
  virtual bool  can_seq_rm(seq_id_t, pos_t p0, pos_t p1) const = 0;  // Trockenlauf; == seq_rm-Ergebnis
  virtual bool  seq_rm  (seq_id_t, pos_t p0, pos_t p1) = 0;          // false => Zustand unverändert
  virtual void  seq_cp  (seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) = 0;   // Fehler: wirft, Zustand unverändert
  virtual void  seq_keep(seq_id_t) = 0;
  virtual void  seq_add (seq_id_t, pos_t p0, pos_t p1, pos_t shift) = 0;        // ohne cap_seq_add: error(unsupported)
  virtual void  seq_div (seq_id_t, pos_t p0, pos_t p1, int d) = 0;
  virtual pos_t seq_pos_min(seq_id_t) const = 0;                      // -1 wenn leer
  virtual pos_t seq_pos_max(seq_id_t) const = 0;
  // Zustand
  virtual size_t state_size (seq_id_t seq = -1, uint32_t flags = state_all) const = 0;   // Default: counting_writer
  virtual void   state_write(io_write_i&, seq_id_t seq = -1, uint32_t flags = state_all) const = 0; // ausstehender Shift: error(pending_update)
  virtual void   state_read (io_read_i&,  seq_id_t seq = -1, uint32_t flags = state_all) = 0;
                 // leert zuerst die Ziel-Sequenz; Fehler: wirft, Ziel-Seq leer (in allen Kindern)
  // Diagnose (babe-Erweiterung)
  virtual uint64_t         state_digest() const = 0;  // Hash über Metadaten, Heads, Tensorbytes; für V1/V2 vor M7
  virtual memory_breakdown get_breakdown() const = 0;
  virtual void check_invariants() const = 0;          // wirft error(internal) mit Beschreibung
  virtual void dump(std::ostream&) const = 0;
};

namespace detail {                     // intern: Builtins und cabi_memory (mit cap_composable)
  struct seq_op { enum kind_t { cp, keep, add, div } kind; seq_id_t seq, dst; pos_t p0, p1; int32_t arg; };
  class composable_i {
  public:
    virtual ~composable_i();
    virtual memory_context_ptr init_ubatches(std::span<const ubatch>) = 0;  // Debug-Build: UBatches werden validiert
    virtual errc check_seq_op(const seq_op&) const = 0;                     // Trockenlauf für Composite-Atomarität
  };
}
}
```

`init_ubatches` ist bewusst **nicht** öffentlich, damit die Engine die Validierung im `batch_allocr` nicht umgehen kann.

**Verträge, die in jedem Test und in der Conformance-Suite geprüft werden**

| Vertrag | Inhalt |
|---|---|
| V1 | `init_batch`/`init_ubatches` ändern nichts. Bei `failed_prepare` ist `state_digest` vorher und nachher gleich, ab M7 zusätzlich `state_write` bytegleich. |
| V2 | `seq_rm == false` ⇒ der Zustand ist unverändert. Das gilt genauso für jedes `seq_*`, das wirft. |
| V3 | `can_seq_rm(a) == seq_rm(a)` für jeden Zustand. |
| V4 | Nach jeder öffentlichen Operation wirft `check_invariants()` nicht. Bei Hybrid gilt das einschließlich H1. |
| V5 | Hat ein `seq_add`/`seq_div` einen K-Shift ausstehen, liefert `init_batch` `failed_prepare` und `state_write` wirft `pending_update`, bis `init_update(fn).apply()` gelaufen ist. Es gibt keine stillen Falschrechnungen. |
| L1 | Views gelten bis zum nächsten mutierenden Aufruf: `apply`, `seq_*`, `clear`, `state_read`, `init_update().apply()`. |
| L2 | Ein Kontext darf weder seine `memory_i` noch seinen `batch_allocr` überleben. Im Debug-Build wird das per Generationszähler geprüft. |

**Rollback nach Rechenfehler mitten im Batch:** `policies::rollback_batch(mem, balloc)` ruft für jede Sequenz `s` im Batch `seq_rm(s, balloc.seq_pos_min(s), -1)` auf, so wie `llama_context::decode` **(zv)**. Rückgabe: `std::vector<seq_id_t> failed`. Bei `recurrent`/`hybrid` ist der Aufruf eine teilweise Überschneidung und wird abgelehnt, und der Zustand ist bereits in-place geschrieben. Für diese Sequenzen muss die Engine `seq_rm(s,-1,-1)` aufrufen oder einen Checkpoint laden. Das ist in `policies.md` dokumentiert und in P-REC getestet.

---

## 6. Standard-KV-Cache (`kv`)

### 6.1 `kv_cells` (Metadaten, eine Instanz pro Stream; Board Abschnitt 3)

```cpp
class kv_cells {
public:
  void resize(uint32_t n); void reset(); void reset_shift();
  uint32_t size() const; uint32_t get_used() const; uint32_t used_max_p1() const;
  bool  is_empty(uint32_t i) const;
  pos_t pos_get(uint32_t i) const; void pos_set(uint32_t i, pos_t);
  bool  pos_in(uint32_t i, pos_t p0, pos_t p1) const;         // [p0, p1)
  bool  pos_add(uint32_t i, pos_t d);                          // akkumuliert shift; true => pos<0, Zelle geleert (zv)
  void  pos_div(uint32_t i, int d);
  pos_t get_shift(uint32_t i) const; bool get_has_shift() const;
  bool  seq_has(uint32_t i, seq_id_t) const; int seq_count(uint32_t i) const; seq_id_t seq_get(uint32_t i) const; // nur count==1
  void  seq_add(uint32_t i, seq_id_t);
  bool  seq_rm (uint32_t i, seq_id_t);                         // true => Zelle danach leer
  bool  seq_keep(uint32_t i, seq_id_t);
  void  rm(uint32_t i);
  pos_t seq_pos_min(seq_id_t) const; pos_t seq_pos_max(seq_id_t) const;   // O(log n)
  kv_cells cp(std::span<const uint32_t> idxs) const;           // Snapshot für prepare/restore
  void     set(std::span<const uint32_t> idxs, const kv_cells&);
  kv_cells snapshot_all() const; void restore_all(const kv_cells&);   // bei SWA-Wiederverwendung in prepare
  void check_invariants() const;
private:
  struct cell_ext { int32_t x = 0, y = 0; };                   // reserviert (M-RoPE, Board "ext" (zv)); v0.1 ungenutzt
  std::vector<pos_t> pos_, shift_; std::vector<cell_ext> ext_; bool has_shift_ = false;
  std::vector<std::bitset<max_seq>> seq_;
  std::set<uint32_t> used_;                                    // -> used_max_p1
  std::array<std::map<pos_t,int>, max_seq> seq_pos_;           // pos -> Anzahl (zv: wie llama_kv_cells)
};
```

**Invarianten von `kv_cells`:**
- **I1:** `pos == -1` ⇔ `seq` ist leer.
- **I2:** `used` = Anzahl der belegten Zellen.
- **I3:** `seq_pos_[s]` = Multimenge der Positionen aller Zellen, die `s` enthalten.
- **I4:** `used_max_p1` ist größer als jeder belegte Index.
- **I5:** Bei nicht-unified liegt eine Sequenz nur in ihrem eigenen Stream.
- **I6:** Kein Paar (seq, pos) kommt doppelt vor.
- **I7** (nur Caches mit `n_swa > 0`): Wurde für Sequenz `s` eine Zelle mit Position `p` wiederverwendet, besitzt `s` danach keine Zelle mit Position `≤ p` mehr. Wiederverwendung erzeugt also keine Löcher, und `seq_pos_min` steigt monoton.
  - Lücken durch ein explizites `seq_rm(s, p0, p1)` mitten in einer Sequenz sind dagegen erlaubt, wie in llama.cpp **(zv)**.

### 6.2 `kv_cache`

```cpp
class kv_cache final : public memory_i, public detail::composable_i {
public:
  struct slot_info {                                   // (zv)
    uint32_t s0 = 0, s1 = 0;                           // Sequenzbereich im UBatch
    std::vector<uint32_t> strm;                        // Stream je Sequenz-Gruppe
    std::vector<std::vector<uint32_t>> idxs;           // Zellindizes je Stream, in Token-Reihenfolge
    bool empty() const; size_t size() const;
  };
  using layer_filter = std::function<bool(int32_t il)>;

  kv_cache(const model_memory_spec&, const memory_params&, layer_filter filter = {},
           uint32_t kv_size_override = 0, uint32_t n_swa = 0, swa_type = swa_type::none);
  // memory_i + composable_i ...
  // llama-nahe Interna (öffentlich für Contexts, Composites, White-Box-Tests)
  std::vector<slot_info> prepare(std::span<const ubatch>);          // simulieren, danach zurücksetzen; leer = Fehler
  slot_info find_slot(const ubatch&, bool cont) const;
  void      apply_ubatch(const slot_info&, const ubatch&);
  bool      update(const shift_fn*);
  bool      has_pending_shift() const;
  uint32_t  get_n_kv(const slot_info&) const;
  uint32_t  get_size() const;
  uint32_t  head(uint32_t stream) const; uint32_t seq_to_stream(seq_id_t) const; uint32_t n_stream() const;
  static bool is_masked_swa(uint32_t n_swa, swa_type, pos_t p_cell, pos_t p_token);
private:
  struct layer { int32_t il; tensor k, v; };
  std::vector<layer> layers_; std::unordered_map<int32_t, size_t> map_layer_ids_;
  std::vector<kv_cells> v_cells_; std::vector<uint32_t> v_heads_; std::vector<uint32_t> seq_to_stream_;
  buffer buf_;
};
class kv_cache_context final : public memory_context_i, public attn_context_i { /* sinfos, ubatches, i_cur, n_kv */ };
```

**Verhalten, geordnet nach Board-Abschnitten**

| Aspekt | Festlegung |
|---|---|
| Streams (Board 4) | `n_stream = unified ? 1 : n_seq_max`. Erzwungen wird `n_stream == 1 \|\| n_stream == n_seq_max`. `seq_to_stream[s] = unified ? 0 : s`. |
| `init_batch` **(zv)** | 1. `n_ubatch > params.n_ubatch` → `error(invalid_arg)`; ausstehender Shift → `failed_prepare` (V5). 2. `split_reset`, dann alle UBatches holen: bei `n_stream == 1` mit `split_simple`, sonst mit `split_equal(n_ubatch, true)`. 3. Ist `n_used < n_tokens`, folgt `failed_prepare`. 4. `prepare`; ist das Ergebnis leer, folgt `failed_prepare`, sonst ein Kontext. |
| `prepare` | Für jeden UBatch: `find_slot`, alle betroffenen Zellen sichern, `apply_ubatch`. Am Ende Zellen und Heads in umgekehrter Reihenfolge zurücksetzen (V1) **(zv)**. Gesichert werden **alle** berührten Zellen, auch die bei der I7-Bereinigung geleerten. Einfache Umsetzung: Sobald ein UBatch SWA-Wiederverwendung auslöst, wird der ganze Stream per `snapshot_all()` gesichert. |
| `find_slot` (Board 5.1) | Start bei `v_heads[strm]`. Heuristik: Ist `head > used + 2·n_tokens`, beginnt die Suche bei 0 **(zv)**. Die Suche läuft als Ring. Nutzbar ist eine Zelle, wenn sie leer ist oder (bei SWA) genau einer Sequenz gehört und `is_masked_swa(pos_cell, seq_pos_max(seq)+1)` gilt **(zv)**. Es werden n Zellen gesammelt, auch nicht zusammenhängend. `cont = true` oder `require_contiguous` verlangen einen Block. Reicht es nicht, wird `slot_info{}` zurückgegeben. Bekannte Grenze: Zellen mit `seq_count > 1` (geteilter Präfix bei unified) werden nie wiederverwendet. Ein geteilter Präfix kann den SWA-Cache also bis „failed to find a memory slot“ füllen **(zv)**. Das steht in `semantics.md` und wird getestet. |
| `apply_ubatch` (Board 5.2) | 1. Eine belegte Zelle (SWA-Wiederverwendung) zuerst räumen und `seq_pos_max_rm[s]` merken. 2. `pos` setzen und `seq` hinzufügen. 3. Bereinigung für I7: `seq_rm(s, seq_pos_min(s), seq_pos_max_rm[s]+1)` für jede betroffene Sequenz **(zv)**. 4. `v_heads[strm] = idxs.back() + 1` **(zv)**. |
| `cpy_k`/`cpy_v` (Board 5.3) | `ops::set_rows` auf `slot_indices`, mit Konvertierung von f32/f16 nach `type_k`. Bei `v_trans` elementweise per `set_cols`. Rückgabe `false` bei falschem Layer, falscher Form oder falschem dtype. |
| `get_k`/`get_v` (Board 5.4) | View auf die Zellen `[0, n_kv)` des Streams, `ne = {head_dim, n_head_kv, n_kv, 1}`. `n_kv = min(size, max(n_kv_pad, round_up(used_max_p1, n_kv_pad)))` **(zv)**. Bei UBatches über mehrere Streams ist `n_kv` das Maximum der beteiligten Streams. |
| Maske (Board 5.5, 8) | Für Token i (erste Sequenz `s_i` (zv), Position `p_i`) und Zelle j in seinem Stream gilt `-INFINITY`, wenn j leer ist, wenn `!seq_has(j, s_i)`, wenn `causal && pos_j > p_i` oder wenn `is_masked_swa(n_swa, type, pos_j, p_i)`. Sonst 0, bei ALiBi `-\|p_i − pos_j\|` **(zv)**. Andere Streams erscheinen nie. `row_stride` wird in Elementen gezählt. Kein Zeilen-Padding; das ist Sache der Engine (`GGML_KQ_MASK_PAD` **(zv)**). |
| `seq_rm` (Board 6) | Ändert nur Metadaten: Zellen im Bereich verlieren `seq`. Wird eine Zelle leer und liegt sie vor `head`, springt `head` auf die erste frei gewordene Zelle **(zv)**. Die Tensordaten bleiben stehen. Rückgabe ist immer `true`. `clear(true)` nullt zusätzlich die Daten (`discard`). |
| `seq_cp` | **Im selben Stream:** zuerst implizit `seq_rm(dst, p0, p1)`, um I6 zu schützen, dann `dst` zu jeder Zelle von `src` im Bereich hinzufügen. Der Präfix ist also nur einmal gespeichert. Das ist eine bewusste Abweichung, denn llama.cpp duldet doppelte Paare über die Multimenge **(zv)**. Sie steht in `semantics.md` und wird im Crosscheck mit „`dst` nicht leer“ belegt. **Über Streams hinweg:** nur ganze Sequenzen (sonst `error(unsupported)`, vor jeder Änderung). Dann wird der `dst`-Stream geleert, Metadaten und Head werden übernommen und die Daten **sofort** per `ops::copy_stream` für alle Layer kopiert. |
| `seq_keep` | Entfernt alle anderen Sequenzen aus den Zellen **im Stream von `s`**, wie in llama.cpp **(zv)**. Bei nicht-unified bleiben andere Streams unberührt. `head` wird wie bei `seq_rm` behandelt. |
| `seq_add`/`seq_div` | `pos_add`/`pos_div`, wobei sich die Verschiebung in `shift` aufsummiert. Wird eine Position negativ, wird die Zelle geleert **(zv)**. Danach gilt `head = (eine Zelle frei geworden) ? erste freie : 0` **(zv)**. Betrifft der Bereich eine Zelle mit `seq_count > 1`, folgt `error(unsupported)`, bevor irgendetwas geändert wird. |
| K-Shift | `get_can_shift() = spec.rope.has_value() && n_pos_per_token == 1`. `init_update(fn, _)`: Steht nichts aus, `no_update`. Bei ausstehendem Shift ohne `fn` oder ohne Shift-Fähigkeit `failed_compute`. Sonst ruft `apply()` für jeden Layer und Stream `fn(il, s, k_view_all, shift[], rope)` auf und danach `reset_shift`. `optimize` (Defrag) ist ein No-Op. |
| Speichergröße | Pro Layer und Stream: `row_bytes(type_k, n_embd_k_gqa)·kv_size + row_bytes(type_v, n_embd_v_gqa)·kv_size`. Board: 32·2·1024·2 B = 128 KiB pro Token, 512 MiB bei 4096 Zellen insgesamt. |

**State-Nutzdaten** (innerhalb des Host-Envelopes, siehe 10.3), angelehnt an llama.cpp **(zv)**, aber eigenständig:
1. **Zellen, pro Stream:** `cell_count`, dann pro Zelle `pos`, `n_seq` und die `seq_ids`. Bei `seq ≥ 0` nur die Zellen dieser Sequenz, ohne `seq_ids`. Ein Header-Flag `has_ext` ist in v0.1 immer 0; ist es gesetzt, folgen pro Zelle die `ext`-Felder.
2. **Daten:** `v_trans`, `n_layer`. Pro Layer: dtype von K, `row_bytes`, dann die Zeilen der geschriebenen Zellen. Danach V als Zeilen bzw. bei transponiertem V elementweise je Dimension.
3. **`state_read(seq)`:** Leert zuerst die Ziel-Sequenz, platziert die Zellen dann über `find_slot` neu (auch nicht zusammenhängend) und benennt sie auf die Ziel-`seq` um. Bei einem Fehler (Format, abgeschnitten, Typ) ist die Ziel-Sequenz leer, und es wird `error` geworfen.
4. `state_partial_only` ist beim Standard-Cache wirkungslos; geschrieben wird der volle Zustand.

---

## 7. Sliding-Window-Cache (`kv_iswa`)

```cpp
class composite_memory : public memory_i, public detail::composable_i {   // Basis für kv_cache_iswa und memory_hybrid
protected:
  struct child { std::unique_ptr<memory_i> mem; detail::composable_i* comp; kv_cache::layer_filter layers; };
  using split_policy = std::function<std::vector<ubatch>(batch_allocr&, uint32_t n_ubatch, bool embd_all, int attempt)>;
  composite_memory(std::vector<child>, split_policy);
  // init_batch: splitten -> init_ubatches an alle Kinder; alle success -> composite_context;
  //             sonst nächster split-Versuch (falls die Policy einen hat), danach failed_prepare
  // seq_rm: can_seq_rm auf allen Kindern -> nur wenn alle true, ausführen
  // seq_cp/keep/add/div: check_seq_op auf allen Kindern -> nur wenn alle errc::ok, ausführen, sonst error
  // state_write/read: getaggte Abschnitte {tag, len, payload}; partial_only-Read atomar (siehe unten)
};
class kv_cache_iswa final : public composite_memory {
public:
  kv_cache_iswa(const model_memory_spec&, const memory_params&);
  kv_cache* get_base() const; kv_cache* get_swa() const;
};
```

- **Einsatz:** nur wenn `classify() == attention_swa`, also bei gemischten `attn_full`- und `attn_swa`-Layern. Reine SWA-Modelle bekommen einen einzelnen `kv_cache` mit SWA-Maske (siehe 4.3).
- **Kinder sind immer eingebaut.** Plugin-Kinder gibt es in v0.1 nicht.
  - `base` bekommt alle Layer mit `attn_full`, `kv_size` Zellen, `n_swa = 0`.
  - `swa` bekommt alle Layer mit `attn_swa`. Größe: `swa_full ? kv_size : min(kv_size, round_up(n_swa·(unified ? n_seq_max : 1) + n_ubatch, n_kv_pad))` **(zv)**. Dabei ist `n_ubatch = params.n_ubatch`; `init_batch` lehnt größere Werte ab.
- **Split** **(zv)**:
  - Versuch 0 nutzt `split_simple`, aber nur bei unified (`n_stream == 1`).
  - Scheitert die Vorbereitung oder ist der Modus nicht unified, folgt `split_equal(n_ubatch, sequential = !unified)`.
  - Beide Kinder bekommen dieselben UBatches; `next` und `apply` laufen synchron.
- **`attn()` des Kontexts** leitet per `il` an das zuständige Kind weiter. `get_n_kv(il)` unterscheidet sich pro Kind.
- **Fenster** in `is_masked_swa` **(zv)**:
  - `standard`: maskiert, wenn `p_tok − p_cell ≥ n_swa`.
  - `chunked`: maskiert, wenn `p_cell < (p_tok / n_swa)·n_swa`.
  - `symmetric`: maskiert, wenn `|p_tok − p_cell| > n_swa/2`.
  - Die genauen Grenzen werden in M8 gegen llama.cpp festgelegt.
- **Wiederverwendung** maskierter Zellen läuft lazy in `find_slot`, mit I7-Bereinigung in `apply_ubatch` (6.2). Dadurch steigt `seq_pos_min` des SWA-Kinds.
- **Aggregation** **(zv)**:
  - `seq_pos_min = max(Kinder)`, `seq_pos_max = min(Kinder)`.
  - `get_can_shift = (base.get_size() == swa.get_size())`, also nur mit `swa_full`.
  - `seq_rm` liefert immer `true` (beide Kinder).
- **`state_partial_only`:**
  - Schreiben: nur das SWA-Kind.
  - Lesen ist **atomar**: SWA-Kind lesen und dann im Basis-Kind `seq_rm(seq, p_ckpt+1, -1)` aufrufen, mit `p_ckpt = seq_pos_max` des gelesenen SWA-Teils. Bei einem Fehler werden beide Kinder für `seq` geleert. Das ist die Grundlage für Context-Checkpoints **(zv)**.
- **Folge für den Prompt-Cache:**
  - `seq_rm(0, 9, -1)` gelingt formal.
  - Fehlen im SWA-Kind Positionen, die die neuen Tokens im Fenster brauchen, meldet `policies::can_reuse_prefix(mem, 0, 9)` `false`.
  - Die Engine lädt dann einen Checkpoint oder rechnet alles neu („forcing full prompt re-processing …“ **(zv)**).
- **Hybrid mit gemischten full- und SWA-Attention-Layern** wird in v0.1 abgelehnt (`supports` liefert `false`).

---

## 8. Rekurrenter Speicher (`recurrent`)

```cpp
class memory_recurrent final : public memory_i, public detail::composable_i {
public:
  memory_recurrent(const model_memory_spec&, const memory_params&, kv_cache::layer_filter = {});
  struct cell { pos_t pos = -1; int32_t src = -1; int32_t tail = -1; std::bitset<max_seq> seq;
                bool is_empty() const; bool has_seq(seq_id_t) const; };
  bool prepare(std::span<const ubatch>);   // simulieren + zurücksetzen
  bool find_slot(const ubatch&);
private:
  uint32_t head_ = 0, size_ = 0, used_ = 0;
  std::vector<cell> cells_;                // size_ = rs_size ? rs_size : max(1, n_seq_max) (zv); validate: size_ >= n_seq_max
  std::vector<tensor> r_l_, s_l_;          // pro rekurrentem Layer: [n_embd_r, size_], [n_embd_s, size_], f32
};
class memory_recurrent_context final : public memory_context_i, public recr_context_i { /* ubatches, cell map, s_copy */ };
```

- **Ein Zustand pro Sequenz.** `cells_[s].tail` zeigt auf die Zustandszelle von Sequenz `s` **(zv)**. Daraus folgt **`seq_pos_min(s) == seq_pos_max(s) == tail.pos`**, bzw. −1, wenn kein Tail existiert.
- **`init_batch`** **(zv)**: bei `embd_all` mit `split_seq(n_ubatch)`, sonst mit `split_equal(n_ubatch, false)`. UBatches mit `equal_seqs == false` führen zu `failed_prepare`.
- **`find_slot`/`apply`:** Für jede Sequenz im UBatch wird die Zielzelle bestimmt:
  1. Ein eigener, nicht geteilter Tail wird weiterverwendet.
  2. Ohne Tail: eine leere Zelle nehmen und **in `apply` nullen** (`s_copy = -1`, entspricht `rs_z` **(zv)**).
  3. Ist der Tail geteilt (`seq_count > 1`, nach `seq_cp`): Copy-on-Write in eine leere Zelle. Die r/s-Zeilen werden in `apply` per `memcpy` kopiert, `s_copy = src`.

  Im Fall 3 gibt es immer eine leere Zelle, weil höchstens `n_seq_max` verschiedene Tails existieren und `size_ ≥ n_seq_max` gilt. Nach `apply` ist `pos` die letzte Position der Sequenz im UBatch. Die Engine schreibt den Zustand in-place in `get_r`/`get_s` an Zeile `cell(i)`.
- **`seq_rm`** folgt der Regel aus llama.cpp **(zv)**:
  - `seq ≥ size_` → `false`.
  - **`seq ≥ 0`, Tail-Zelle mit `pos = P`:**
    - `(0 < p0 && p0 < P) || (0 < p1 && p1 <= P)` ist eine teilweise Überschneidung → `false`, der Zustand bleibt unverändert.
    - Liegt `P` in `[p0, p1)`, wird der Tail ungültig und die Zelle frei → `true`.
    - Liegt der Bereich hinter `P` → keine Änderung, `true`.
  - **`seq < 0`:** Der Bereich muss alles oder nichts umfassen (`p0 ≤ 0` und `p1` unendlich bzw. hinter allen `pos`). Sonst `false`. Bei `true` werden alle betroffenen Zellen entfernt.
  - Beispiel: Nach 60 Tokens liefert `seq_rm(0, 9, -1)` `false`.
- **`seq_cp`:** `dst` übernimmt den Tail von `src` (geteilte Zelle). Die physische Kopie passiert beim nächsten `apply` (Copy-on-Write).
- **`seq_keep`:** analog.
- **`seq_add`/`seq_div`:** ändern nur `pos` der Tail-Zelle **(zv)**.
- **`get_can_shift() = true`** **(zv)**. `init_update` liefert `no_update`, denn es gibt nichts zu rotieren.
- **State:** Zellen (pos, seq, tail) plus r/s-Zeilen. `state_partial_only` bedeutet hier den vollen rekurrenten Zustand.
- **Speicher:** `Σ über rekurrente Layer (n_embd_r + n_embd_s)·4 B · size_`.
- **dtype:** In v0.1 nur f32; llama.cpp nutzt für r/s ebenfalls f32 **(zv)**.

---

## 9. Hybrid (`hybrid`)

```cpp
class memory_hybrid final : public composite_memory {
public:
  memory_hybrid(const model_memory_spec&, const memory_params&);
  kv_cache* get_mem_attn() const; memory_recurrent* get_mem_recr() const;
};
```

- **Kinder** (immer eingebaut):
  - ein `kv_cache` für alle `attn_*`-Layer. Sind alle Attention-Layer SWA, bekommt er `n_swa`/`swa_type` als Maske.
  - ein `memory_recurrent` für alle `recurrent`-Layer.
- **Split** **(zv)**: `split_seq` bei `embd_all`, sonst `split_equal(n_ubatch, false)`. Beide Kinder bekommen dieselben UBatches.
- **Kontext:** `attn()` und `recr()` leiten je nach `il` an das zuständige Kind weiter.
- **`seq_rm`:** zuerst `can_seq_rm` auf beiden Kindern, dann ausführen. Das Ergebnis entspricht der Reihenfolge in llama.cpp („rekurrent zuerst, bei `false` abbrechen, dann Attention“ **(zv)**). Folge: `seq_rm(0, 9, -1)` nach 60 Tokens liefert `false`, und beide Teile bleiben unverändert.
- **Übrige `seq_*`:** werden über `check_seq_op` auf beiden Kindern vorgeprüft, dann ausgeführt.
- **Positionen und Shift** **(zv)**:
  - `seq_pos_min = max(attn, recr)`, `seq_pos_max = min(attn, recr)`.
  - `get_can_shift = mem_attn->get_can_shift()`.
- **Invariante H1:** Nach jeder öffentlichen Operation gilt `seq_pos_max(attn) == seq_pos_max(recr)`. `check_invariants` prüft das.
- **State:** getaggte Abschnitte.
  - `state_partial_only` schreibt nur den rekurrenten Teil.
  - Das **Lesen ist atomar:** den rekurrenten Teil lesen (`p_ckpt = tail.pos`) und im selben Aufruf im Attention-Teil `seq_rm(seq, p_ckpt+1, -1)` aufrufen. Damit gilt H1 sofort wieder.
  - Bei einem Fehler werden beide Kinder für `seq` geleert.
  - `checkpoint_store` ruft nur diese eine Operation auf.

---

## 10. Ebene 2: Policies

### 10.1 Übergabe

```cpp
using option_bag = std::map<std::string, std::string>;     // Schlüssel mit Präfix ("acme.page_size"); ohne Präfix reserviert
struct memory_params {
  uint32_t kv_size   = 4096;       // Zellen PRO STREAM (siehe policies::kv_size_from_n_ctx)
  uint32_t n_seq_max = 1;          // = Server-Slots
  uint32_t n_ubatch  = 512;        // Obergrenze für init_batch; SWA-Größe und init_full
  dtype    type_k = dtype::f16, type_v = dtype::f16;
  bool     unified = false;        // false: ein Stream pro Sequenz (Server-Standard prüfen (zv))
  bool     v_trans = false;
  bool     swa_full = false;
  bool     require_contiguous = false;
  uint32_t n_kv_pad = 1;           // 256 = llama.cpp-Treue (zv)
  uint32_t rs_size = 0;            // 0 -> max(1, n_seq_max)
  std::string impl;                // leer = Architektur entscheidet; sonst Override innerhalb derselben memory_kind
  option_bag options;              // an die Implementierung durchgereicht
  allocator_i* alloc = nullptr;    // nullptr -> default_allocator()
  void validate(const model_memory_spec&) const;   // wirft error(invalid_arg)
};
```

**Was `validate` prüft:**
- `1 ≤ n_seq_max ≤ max_seq`, `kv_size ≥ 1`, `n_ubatch ≥ 1`.
- q8_0 verlangt `n_embd_{k,v}_gqa % 32 == 0`.
- `type_v == q8_0 && v_trans` ist verboten **(zv: llama.cpp verlangt dafür Flash-Attention)**.
- `rs_size == 0 || rs_size ≥ n_seq_max`.
- `n_pos_per_token == 1` und `kv_reuse_from == -1`.
- Unbekannte Schlüssel mit eigenem Präfix lehnt die Implementierung ab, damit Tippfehler auffallen.

Policies gelten für die ganze Lebenszeit; Änderungen zur Laufzeit gibt es nicht.

| Policy | kv | kv_iswa | recurrent | hybrid |
|---|---|---|---|---|
| `type_k/type_v` | ja | ja | – (f32) | Attention-Teil |
| `unified` / Streams | ja | ja | – | Attention-Teil |
| `kv_size`, `n_kv_pad`, `v_trans`, `require_contiguous` | ja | ja (base; swa abgeleitet) | – | Attention-Teil |
| `swa_full` | – | ja | – | – (v0.1) |
| `rs_size` | – | – | ja | rekurrenter Teil |
| Checkpoints (`checkpoint_store`) | selten nötig | wichtig | wichtig | wichtig |
| Speichern/Laden (`state_*`) | ja | ja | ja | ja |

### 10.2 Helfer in `babe_kv_policies` (Buchhaltung der Engine, nicht Teil des Kerns)

```cpp
namespace babe::kv::policies {
uint32_t kv_size_from_n_ctx(uint32_t n_ctx, uint32_t n_seq_max, bool unified);   // unified ? n_ctx : n_ctx / n_seq_max (zv)
size_t common_prefix(std::span<const int32_t> cached, std::span<const int32_t> prompt);   // get_common_prefix
float  similarity(size_t n_common, size_t n_prompt);                                       // 9/21 = 0.43
bool   can_reuse_prefix(const memory_i&, seq_id_t, pos_t n_past);
       // attention: pos_min <= 0 und pos_max >= n_past-1; swa: zusätzlich seq_pos_min <= max(0, n_past - n_swa) (zv);
       // recurrent/hybrid: seq_pos_max + 1 == n_past
pos_t  prompt_cache_reuse(memory_i&, seq_id_t, std::span<const int32_t> cached, std::span<const int32_t> prompt,
                          checkpoint_store* ckpt = nullptr);
       // 1. n_past = common_prefix; n_past == prompt.size() -> n_past-- (mind. ein Token für Logits) (zv: Server)
       // 2. can_reuse_prefix && seq_rm(seq, n_past, -1) -> return n_past
       // 3. sonst ckpt->restore_at_or_before(seq, n_past) -> return neues n_past
       // 4. sonst seq_rm(seq, -1, -1), return 0
bool   context_shift(memory_i&, seq_id_t, pos_t n_keep, pos_t n_discard, const shift_fn&);
       // seq_rm + seq_add, danach init_update(fn).apply() (zv: Server); false wenn !get_can_shift()
std::vector<seq_id_t> rollback_batch(memory_i&, const batch_allocr&);   // Sequenzen, deren Rollback abgelehnt wurde
class checkpoint_store {                                                     // (zv: n_ctx_checkpoints im Server)
public:
  checkpoint_store(uint32_t max_per_seq = 8, uint32_t min_interval_tokens = 512);
  bool  maybe_checkpoint(const memory_i&, seq_id_t, pos_t pos_max);         // state_write(seq, partial_only)
  std::optional<pos_t> restore_at_or_before(memory_i&, seq_id_t, pos_t target);  // atomares state_read(partial_only)
  void  invalidate_after(seq_id_t, pos_t);
};
}
```

Session-Dateien (`save_session`/`load_session`) kommen in v0.2. Bis dahin reicht `state_write`/`state_read` mit `file_writer`/`file_reader`.

### 10.3 Envelope für Speichern und Laden (schreibt immer der Host)

- **Header:**
  - Magic `"BABEKV"`, `format_version` (u32).
  - **`state_format_id`** (z. B. `"babe.kv/1"`, `"babe.iswa/1"`, `"babe.recurrent/1"`, `"babe.hybrid/1"`) statt des Implementierungsnamens. Builtin und Loopback-Plugin teilen sich die ID, also lassen sich ihre States austauschen.
  - `spec.fingerprint()`.
  - Typen K/V, `kv_size`, `n_seq_max`, `unified`, `v_trans`, `has_ext`.
  - `flags`, `seq`.
- **Danach:** die Nutzdaten der Implementierung, im Streaming geschrieben.
- **Trailer:** Länge der Nutzdaten (u64) und CRC32. Dadurch braucht der Writer weder `seek` noch einen zweiten Durchgang und muss nichts puffern.
- Alles ist little-endian.
- **Prüfung beim Lesen:**
  - Abweichung bei Format-ID, Fingerprint oder Typ → `error(state_mismatch)` schon vor dem Lesen der Nutzdaten.
  - Abgeschnittene Daten, falsche Länge oder falsche CRC im Trailer → `error(state_format)`.
  - In beiden Fällen ist die Ziel-Sequenz leer (bei `seq = -1` der ganze Speicher), und die Invarianten gelten.
- **`state_size()`** liefert die genaue Größe (zählender Trockenlauf).
- Eine Golden-State-Datei (`tests/data/state_v1.bin`, 2 Layer, 4 Zellen) friert das Format ein.

---

## 11. Plugin-Mechanismus

### 11.1 Registry (eingebaut, Auswahl durch die Architektur)

```cpp
struct memory_factory {
  std::string name, version, description; uint64_t caps; std::string origin;
  std::vector<std::string> arch_bindings;           // Architekturnamen, für die das Plugin Default ist
  std::vector<uint32_t>    layer_kind_bindings;     // Hersteller-layer_kind (>= vendor_begin)
  std::function<bool(const model_memory_spec&, const memory_params&, std::string* why)> supports;
  std::function<std::unique_ptr<memory_i>(const model_memory_spec&, const memory_params&)> create;
  std::shared_ptr<class plugin_library> lib;        // nullptr bei Builtins
};
using factory_ptr = std::shared_ptr<const memory_factory>;
struct selection { factory_ptr chosen; std::string rule; std::vector<std::pair<std::string,std::string>> rejected; };
class memory_registry {                              // thread-sicher (std::mutex), nicht kopier-/verschiebbar
public:
  static std::unique_ptr<memory_registry> with_builtins();   // ruft register_builtins(*this)
  void add(memory_factory);                          // Duplikat oder Bindungskonflikt -> error(invalid_arg)
  std::vector<std::string> load_plugin(const std::filesystem::path&);
  size_t load_plugins_from_env(const char* var = "BABE_KV_PLUGIN_PATH");   // nur auf expliziten Aufruf; secure_getenv
  factory_ptr find(std::string_view) const;
  std::vector<factory_ptr> list() const;             // Snapshot
  selection select(const model_memory_spec&, const memory_params&) const;
  std::unique_ptr<memory_i> create(const model_memory_spec&, const memory_params&) const;
  static std::string_view default_for(memory_kind);  // "kv" | "kv_iswa" | "recurrent" | "hybrid" | "" (custom)
};
void register_builtins(memory_registry&);
```

**Auswahlregel** (`select`)
1. **Benötigte Caps aus `classify()`:**

   | Klasse | benötigte Caps |
   |---|---|
   | attention | `ATTN_FULL`, zusätzlich `ATTN_SWA` bei SWA-Maske |
   | attention_swa | `ATTN_FULL\|ATTN_SWA` |
   | recurrent | `RECURRENT` |
   | hybrid | `ATTN_*\|RECURRENT` |
   | custom | nur über eine Bindung |

   Zusätzlich müssen `cap_unified`/`cap_multi_stream` zu `params.unified` passen und `cap_f16`/`cap_q8_0` zu `type_k/v`. Unbekannte Cap-Bits werden ignoriert.
2. **Kandidat bestimmen:**
   1. `params.impl` gesetzt → `find(impl)`. Das ist ein Override auf Ebene 2, nur innerhalb derselben Klasse.
   2. Sonst eine Plugin-Bindung über `spec.arch` oder ein Hersteller-`layer_kind`.
   3. Sonst `default_for(kind)`.
3. Der Host prüft die **Caps vor `supports()`**. Passen sie nicht, wird abgelehnt, auch wenn `supports()` zustimmen würde. Beispiel für die Begründung: „recurrent memory under a transformer cannot work“.
4. Danach `supports(spec, params)`. Bei Ablehnung folgt `error` mit Begründung.
5. Für `custom` ohne Bindung: `error(unsupported)` „no memory implementation for layer kind …“.

**Weitere Regeln:**
- Builtin-Namen sind reserviert. Plugin-Namen brauchen einen Punkt mit Herstellerpräfix (`acme.paged_kv`).
- Zwei Plugins mit derselben Bindung lösen beim Laden einen Fehler aus.
- `select` liefert Regel und Begründungsliste. Beides wird geloggt und ist in `babe-kv-inspect` sichtbar.

### 11.2 C-ABI v1: Regeln

1. **Typen:** Nur feste Breiten. Keine `bool`, keine `enum`-Feldtypen (stattdessen `uint32_t`), keine C++-Typen und keine Exceptions über die Grenze, **in beide Richtungen**.
2. **`struct_size`:** **Jede** Struktur beginnt mit `uint32_t struct_size`. Felder werden nur angehängt (Minor-Bump). Ein Empfänger liest nur Felder innerhalb von `struct_size`. Ein fehlendes Feld oder ein `NULL`-Zeiger bedeutet „nicht unterstützt“. Arrays von Strukturen haben immer einen expliziten Stride (`layer_spec_size`, `option_size`). Deskriptoren werden als **Array von Zeigern** übergeben.
3. **Out-Parameter:** Der Aufrufer setzt `out->struct_size`. Der Callee schreibt höchstens `min(Aufrufer, eigene)` Bytes und lässt alles dahinter unberührt. `babe_kv_error*` darf `NULL` sein.
4. **Version:** `abi_major` muss gleich sein. Das Entry-Symbol trägt den Major im Namen (`..._v1`). Ein Plugin liest `host_api` nur bis `host->struct_size`. Der Host ignoriert unbekannte Cap-Bits und unbekannte Deskriptor-Felder.
5. **Besitz:** Wer erzeugt, zerstört.
   - UBatches aus dem Splitter liegen in der Arena des Host-`batch_allocr` und gelten bis `mctx_destroy` (Vertrag L2).
   - `ubatch_index` bezieht sich auf die Reihenfolge seit dem letzten `split_reset` des Plugins.
   - Cache-Tensoren gehören dem Plugin; Views gelten nach L1.
   - Alle übrigen Eingabezeiger gelten nur während des Aufrufs.
   - Fehlertexte schreibt das Plugin in den Puffer des Aufrufers.
6. **Strings** sind UTF-8, nullterminiert und haben im Deskriptor statische Lebensdauer.
7. **Threads:** Eine einzelne Instanz ist nicht thread-sicher; der Host serialisiert pro Instanz. **Verschiedene Instanzen dürfen parallel laufen.** Entry, `supports` und `create` müssen reentrant sein, und globaler Zustand im Plugin muss synchronisiert sein.
8. **Host-Callbacks** (Splitter, IO, Shift, Log, Alloc) sind `noexcept`-Trampoline. Sie übersetzen Exceptions in Statuscodes; Split-Funktionen liefern im Fehlerfall einen negativen Wert.
9. **Views:** `buffer_kind != 0` lehnt ein v1-Host ab. `row_stride` der Maske wird in Elementen gezählt.
10. **Export:** Nur `babe_kv_plugin_entry_v1` wird exportiert. Durchgesetzt wird das über ein Version-Script, `-fvisibility=hidden -fvisibility-inlines-hidden` und `-Wl,--exclude-libs,ALL`.

### 11.3 Header-Skizze (`babe_kv_types.h` + `babe_kv_plugin.h`, C11)

```c
#define BABE_KV_ABI_MAJOR 1
#define BABE_KV_ABI_MINOR 0
#define BABE_KV_MAX_SEQ   256
/* BABE_KV_PLUGIN_EXPORT: nur für den Entry, getrennt vom Export-Makro der Host-Bibliothek */
#define BABE_KV_PLUGIN_EXPORT __attribute__((visibility("default")))
typedef int32_t babe_kv_pos; typedef int32_t babe_kv_seq_id; typedef int32_t babe_kv_status;
enum { BABE_KV_OK = 0, BABE_KV_E_INVALID = -1, BABE_KV_E_NO_SLOT = -2, BABE_KV_E_UNSUPPORTED = -3,
       BABE_KV_E_REFUSED = -4, BABE_KV_E_OOM = -5, BABE_KV_E_STATE = -6, BABE_KV_E_ABI = -7, BABE_KV_E_INTERNAL = -8,
       BABE_KV_E_PENDING = -9 };
enum { BABE_KV_MS_SUCCESS = 0, BABE_KV_MS_NO_UPDATE = 1, BABE_KV_MS_FAILED_PREPARE = 2, BABE_KV_MS_FAILED_COMPUTE = 3 };
enum { BABE_KV_DTYPE_F32 = 0, BABE_KV_DTYPE_F16 = 1, BABE_KV_DTYPE_Q8_0 = 8 };
enum { BABE_KV_LAYER_NONE = 0, BABE_KV_LAYER_ATTN_FULL = 1, BABE_KV_LAYER_ATTN_SWA = 2, BABE_KV_LAYER_RECURRENT = 3,
       BABE_KV_LAYER_VENDOR_BEGIN = 0x10000 };
/* BABE_KV_CAP_* (uint64_t) = Bits wie babe::kv::capability, inkl. CAP_SEQ_ADD (2048), CAP_COMPOSABLE (4096) */
#define BABE_KV_PARAM_UNIFIED 1u
#define BABE_KV_PARAM_V_TRANS 2u
#define BABE_KV_PARAM_SWA_FULL 4u
#define BABE_KV_PARAM_REQUIRE_CONTIG 8u

typedef struct babe_kv_error { uint32_t struct_size; int32_t code; char message[256]; } babe_kv_error;
typedef struct babe_kv_tensor_view {
  uint32_t struct_size; uint32_t dtype; uint32_t buffer_kind; /* 0 = Host; Rest reserviert, v1-Host lehnt ab */ uint32_t reserved;
  void* data; int64_t ne[4]; uint64_t nb[4];
} babe_kv_tensor_view;
typedef struct babe_kv_layer_spec {
  uint32_t struct_size, kind, n_head_kv, head_dim_k, head_dim_v, n_embd_r, n_embd_s; int32_t kv_reuse_from;
} babe_kv_layer_spec;
typedef struct babe_kv_model_spec {
  uint32_t struct_size; const char* arch; uint32_t n_layer; uint32_t layer_spec_size; /* Stride */
  const babe_kv_layer_spec* layers; uint32_t swa_type, n_swa, n_pos_per_token, flags; /* CAUSAL=1, ALIBI=2, HAS_ROPE=4 */
  int32_t rope_n_rot, rope_mode; float rope_freq_base, rope_freq_scale; uint64_t fingerprint;
} babe_kv_model_spec;
typedef struct babe_kv_option { uint32_t struct_size; const char* key; const char* value; } babe_kv_option;
typedef struct babe_kv_params {
  uint32_t struct_size, kv_size, n_seq_max, n_ubatch, type_k, type_v, flags, n_kv_pad, rs_size;
  uint32_t n_options, option_size; /* Stride */ const babe_kv_option* options;   /* ohne host-reservierte Schlüssel */
} babe_kv_params;
typedef struct babe_kv_ubatch {                         /* Spiegel von ubatch; Speicher in der Host-Arena */
  uint32_t struct_size, n_tokens, n_seq_tokens, n_seqs, n_seqs_unq, equal_seqs, n_seq_idx;
  const babe_kv_pos* pos; const int32_t* n_seq_id; const babe_kv_seq_id* const* seq_id;
  const babe_kv_seq_id* seq_id_unq; const int32_t* seq_idx /* Länge n_seq_idx */; const int8_t* output; const uint32_t* batch_idx;
} babe_kv_ubatch;
typedef struct babe_kv_splitter {                       /* Host-batch_allocr als Callback-Objekt, noexcept */
  uint32_t struct_size; void* self;
  void        (*split_reset)(void* self);
  int32_t     (*split_simple)(void* self, uint32_t n_ubatch, babe_kv_ubatch* out);   /* 1 = UBatch, 0 = leer, <0 = Fehler */
  int32_t     (*split_equal)(void* self, uint32_t n_ubatch, uint32_t sequential, babe_kv_ubatch* out);
  int32_t     (*split_seq)(void* self, uint32_t n_ubatch, babe_kv_ubatch* out);
  uint32_t    (*n_tokens)(void* self); uint32_t (*n_used)(void* self);
} babe_kv_splitter;
typedef struct babe_kv_io { uint32_t struct_size; void* user;
  babe_kv_status (*write)(void*, const void*, uint64_t);
  babe_kv_status (*read)(void*, void*, uint64_t); } babe_kv_io;
typedef struct babe_kv_shift_cb { uint32_t struct_size; void* user;
  babe_kv_status (*shift_k)(void* user, int32_t il, uint32_t stream, const babe_kv_tensor_view* k_rows,
                            const babe_kv_pos* delta, uint32_t n_cells); } babe_kv_shift_cb;
typedef struct babe_kv_host_api {                       /* statisches Prozessobjekt, lebt bis Prozessende */
  uint32_t struct_size, abi_major, abi_minor;
  void  (*log)(void* user, int32_t level, const char* msg); void* log_user;
  void* (*alloc)(void* user, uint64_t bytes, uint64_t align); void (*free)(void* user, void* p, uint64_t bytes); void* alloc_user;
} babe_kv_host_api;
typedef struct babe_kv_memory babe_kv_memory;   /* opak */
typedef struct babe_kv_mctx   babe_kv_mctx;     /* opak */

typedef struct babe_kv_memory_vtbl {
  uint32_t struct_size;
  /* Pflicht */
  void           (*destroy)(babe_kv_memory*);
  babe_kv_status (*init_batch)(babe_kv_memory*, const babe_kv_splitter*, uint32_t n_ubatch, uint32_t embd_all, babe_kv_mctx** out, babe_kv_error*);
  babe_kv_status (*clear)(babe_kv_memory*, uint32_t data, babe_kv_error*);
  babe_kv_status (*can_seq_rm)(const babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos); /* OK | E_REFUSED */
  babe_kv_status (*seq_rm)(babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos, babe_kv_error*); /* OK | E_REFUSED */
  babe_kv_status (*seq_keep)(babe_kv_memory*, babe_kv_seq_id, babe_kv_error*);
  babe_kv_status (*seq_pos_range)(const babe_kv_memory*, babe_kv_seq_id, babe_kv_pos* pmin, babe_kv_pos* pmax);
  babe_kv_status (*get_info)(const babe_kv_memory*, uint32_t* n_stream, uint64_t* bytes_total, uint32_t* cells_used);
  /* an Caps gebunden (NULL <=> Cap fehlt) */
  babe_kv_status (*init_ubatches)(babe_kv_memory*, const babe_kv_ubatch*, uint32_t n, babe_kv_mctx** out, babe_kv_error*); /* CAP_COMPOSABLE */
  babe_kv_status (*seq_cp)(babe_kv_memory*, babe_kv_seq_id, babe_kv_seq_id, babe_kv_pos, babe_kv_pos, babe_kv_error*);    /* CAP_SEQ_CP */
  babe_kv_status (*seq_add)(babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos, babe_kv_pos, babe_kv_error*);      /* CAP_SEQ_ADD */
  babe_kv_status (*seq_div)(babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos, int32_t, babe_kv_error*);          /* CAP_SEQ_ADD */
  babe_kv_status (*init_update)(babe_kv_memory*, const babe_kv_shift_cb*, uint32_t optimize, babe_kv_mctx** out, babe_kv_error*); /* CAP_SHIFT */
  uint32_t       (*get_can_shift)(const babe_kv_memory*);                                                                 /* CAP_SHIFT */
  babe_kv_status (*state_write)(const babe_kv_memory*, const babe_kv_io*, babe_kv_seq_id, uint32_t flags, babe_kv_error*); /* CAP_STATE_IO */
  babe_kv_status (*state_read)(babe_kv_memory*, const babe_kv_io*, babe_kv_seq_id, uint32_t flags, babe_kv_error*);       /* CAP_STATE_IO */
  /* optional */
  babe_kv_status (*init_full)(babe_kv_memory*, babe_kv_mctx** out, babe_kv_error*);
  babe_kv_status (*state_size)(const babe_kv_memory*, babe_kv_seq_id, uint32_t flags, uint64_t* out);
  babe_kv_status (*state_digest)(const babe_kv_memory*, uint64_t* out);   /* NULL: Host hasht state_write, falls vorhanden */
  babe_kv_status (*check_invariants)(const babe_kv_memory*, babe_kv_error*);
} babe_kv_memory_vtbl;

typedef struct babe_kv_mctx_vtbl {
  uint32_t struct_size;
  void           (*destroy)(babe_kv_mctx*);
  int32_t        (*status)(const babe_kv_mctx*);                  /* BABE_KV_MS_* */
  babe_kv_status (*apply)(babe_kv_mctx*, babe_kv_error*);
  int32_t        (*next)(babe_kv_mctx*);                          /* 1 = weiterer UBatch */
  int32_t        (*ubatch_index)(const babe_kv_mctx*);            /* Index seit letztem split_reset bzw. in init_ubatches-Array */
  /* Attention (NULL ohne CAP_ATTN_*) */
  uint32_t       (*has_attn_layer)(const babe_kv_mctx*, int32_t il);
  uint32_t       (*n_stream)(const babe_kv_mctx*);
  babe_kv_status (*stream_tokens)(const babe_kv_mctx*, uint32_t s, const uint32_t** idx, uint32_t* n);
  babe_kv_status (*slot_indices)(const babe_kv_mctx*, uint32_t s, const uint32_t** idx, uint32_t* n);
  uint32_t       (*get_n_kv)(const babe_kv_mctx*, int32_t il);
  babe_kv_status (*cpy_kv)(babe_kv_mctx*, int32_t il, uint32_t which /*0=K,1=V*/, const babe_kv_tensor_view* src);
  babe_kv_status (*get_kv)(const babe_kv_mctx*, int32_t il, uint32_t which, uint32_t s, babe_kv_tensor_view* out);
  babe_kv_status (*set_input_kq_mask)(const babe_kv_mctx*, int32_t il, uint32_t s, float* dst,
                                      uint64_t row_stride /*Elemente*/, uint32_t flags);
  /* Rekurrent (NULL ohne CAP_RECURRENT) */
  uint32_t       (*has_recr_layer)(const babe_kv_mctx*, int32_t il);
  babe_kv_status (*recr_cell)(const babe_kv_mctx*, uint32_t i_seq, int32_t* cell, int32_t* s_copy);
  babe_kv_status (*get_rs)(const babe_kv_mctx*, int32_t il, uint32_t which /*0=R,1=S*/, babe_kv_tensor_view* out);
} babe_kv_mctx_vtbl;

typedef struct babe_kv_plugin {
  uint32_t struct_size, abi_major, abi_minor;
  const char* name; const char* version; const char* description; uint64_t caps;
  const char* state_format_id;                                     /* NULL = eigenes Format "<name>/1" */
  const char* const* arch_bindings; uint32_t n_arch_bindings;      /* Architekturnamen */
  const uint32_t* layer_kind_bindings; uint32_t n_layer_kind_bindings;   /* >= BABE_KV_LAYER_VENDOR_BEGIN */
  int32_t        (*supports)(const babe_kv_model_spec*, const babe_kv_params*, char* why, uint32_t why_len); /* 1 = ja */
  babe_kv_status (*create)(const babe_kv_model_spec*, const babe_kv_params*, babe_kv_memory** out, babe_kv_error*);
  const babe_kv_memory_vtbl* memory_vtbl;
  const babe_kv_mctx_vtbl*   mctx_vtbl;
  void           (*shutdown)(void);                                /* reserviert für allow_unload (v0.2) */
} babe_kv_plugin;

/* einziges exportiertes Symbol; liefert Array von *n Zeigern, statische Lebensdauer; wird pro Bibliothek genau einmal gerufen */
BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(const babe_kv_host_api* host, uint32_t* n);
```

### 11.4 Laden, Lebenszyklus, Fehler

**Ablauf von `load_plugin`**
1. **Pfade:** nur explizit übergebene Pfade. Die Umgebungsvariable wird nur gelesen, wenn `load_plugins_from_env()` ausdrücklich aufgerufen wird (`secure_getenv`). Das aktuelle Verzeichnis wird nie durchsucht. Jeder Ladevorgang wird geloggt.
2. **Prozessweiter Bibliotheks-Cache** mit dem Schlüssel `(st_dev, st_ino)`. Dieselbe `.so` (auch über Symlink oder eine zweite Registry) wird nur einmal geöffnet, und der Entry läuft nur einmal. Die Deskriptoren werden im Cache gehalten. `babe_kv_host_api` ist ein statisches Objekt des Prozesses.
3. `dlopen(RTLD_NOW | RTLD_LOCAL)`. Bei einem Fehler wird der Text von `dlerror()` weitergereicht.
4. `dlsym("babe_kv_plugin_entry_v1")`. Fehlt das Symbol → `error(abi)` „kein v1-Plugin“.
5. **Prüfung jedes Deskriptors:**
   - `abi_major == 1`.
   - `struct_size` ist mindestens die Größe von v1.0.
   - Die Pflichtzeiger sind nicht NULL: `supports`, `create`, `destroy`, `init_batch`, `clear`, `can_seq_rm`, `seq_rm`, `seq_keep`, `seq_pos_range`, `get_info`, `status`, `apply`, `next`, `ubatch_index`.
   - Caps und Zeiger passen zusammen, in beide Richtungen: `CAP_SEQ_CP` ↔ `seq_cp`, `CAP_SEQ_ADD` ↔ `seq_add`/`seq_div`, `CAP_SHIFT` ↔ `init_update`/`get_can_shift`, `CAP_STATE_IO` ↔ `state_*`, `CAP_COMPOSABLE` ↔ `init_ubatches`, `CAP_ATTN_*` ↔ Attention-Zeiger, `CAP_RECURRENT` ↔ `recr_*`.
   - Der Name ist eindeutig, hat ein Herstellerpräfix und ist kein Builtin-Name. Bindungen kollidieren nicht.
6. **Registrierung** als `memory_factory` mit `shared_ptr<plugin_library>`. Jede erzeugte `cabi_memory` hält diesen Zeiger ebenfalls; die Instanz überlebt also die Registry.
7. **Entladen:** In v0.1 nie (`RTLD_NODELETE`). `allow_unload` mit `shutdown()` kommt in v0.2.

**Adapter `cabi_memory : memory_i, detail::composable_i` und `cabi_mctx : memory_context_i, attn_context_i, recr_context_i`**
- Übersetzen `batch_allocr` in `babe_kv_splitter` (mit `noexcept`-Trampolinen) und die Views in beide Richtungen. Views mit `buffer_kind != 0` werden abgelehnt.
- **Fehlerabbildung:**

  | ABI-Status | C++-Ergebnis |
  |---|---|
  | `E_NO_SLOT` in `init_*` | `memory_status::failed_prepare` |
  | `E_REFUSED` | `false` |
  | `E_UNSUPPORTED` | `error(unsupported)` |
  | Fehler in `cpy_kv`/`get_kv`/Maske | `false` bzw. View mit `data == nullptr`; es wird nicht geworfen |
  | sonst | `error(code, plugin_name + message)` |

**SDK `plugin_sdk.hpp`** (header-only) und **`BabeKvPlugin.cmake`**
- `template<class Impl> const babe_kv_memory_vtbl* make_memory_vtbl()` plus Gegenstück für mctx. Die vtables werden aus den Caps von `Impl` abgeleitet.
- Makro `BABE_KV_DEFINE_PLUGINS({ name, version, caps, &supports_fn, &create_fn, bindings }, …)`. Es erzeugt ein statisches Zeiger-Array.
- **Trampoline:** Jedes Trampolin fängt alle Exceptions: `bad_alloc` → `E_OOM`, `babe::kv::error` → passender Code, sonst `E_INTERNAL` mit `what()` im Fehlerpuffer. `abi::__forced_unwind` wird erneut geworfen.
- Konvertiert `babe_kv_model_spec`/`babe_kv_params` mit Prüfung von `struct_size` und Strides.
- **CMake-Funktion `babe_kv_add_plugin(<target> SOURCES …)`:**
  - `MODULE`-Bibliothek, `-fvisibility=hidden -fvisibility-inlines-hidden`.
  - Version-Script `{ global: babe_kv_plugin_entry_v1; local: *; }`, dazu `-Wl,--no-undefined -Wl,--exclude-libs,ALL`.
  - Linkt `babe_kv_static_pic` (mit `BABE_KV_STATIC_DEFINE`, das Export-Makro des Hosts ist dann leer).

**Loopback:** `plugins/loopback` exportiert die vier Builtins über das SDK unter den Namen `babe.loopback.kv`, `babe.loopback.kv_iswa`, `babe.loopback.recurrent` und `babe.loopback.hybrid`, mit derselben `state_format_id` wie die Builtins. Die Conformance-Suite läuft über drei Wege: direkt, über `as_c_vtable(builtin)` im Prozess und über `dlopen`. `c_minimal_kv` (reines C11, ohne SDK) beweist, dass die ABI keine C++-Annahmen enthält.

### 11.5 Host-C-Fassade (`babe_kv_host.h`)

Eine schmale C11-Schnittstelle zur Host-Seite, für Python (ctypes) und die spätere Engine (cgo). Sie hat dieselben ABI-Regeln (`struct_size`, Status, Fehlerpuffer).

```c
typedef struct babe_kv_registry babe_kv_registry; typedef struct babe_kv_handle babe_kv_handle;
typedef struct babe_kv_decode babe_kv_decode;   /* besitzt batch_allocr + Kontext */
babe_kv_status babe_kv_registry_create(babe_kv_registry** out, babe_kv_error*);   /* mit Builtins */
babe_kv_status babe_kv_registry_load_plugin(babe_kv_registry*, const char* path, babe_kv_error*);
void           babe_kv_registry_destroy(babe_kv_registry*);
babe_kv_status babe_kv_create(const babe_kv_registry*, const babe_kv_model_spec*, const babe_kv_params*, babe_kv_handle** out, babe_kv_error*);
void           babe_kv_destroy(babe_kv_handle*);
babe_kv_status babe_kv_decode_begin(babe_kv_handle*, uint32_t n_tokens, const babe_kv_pos* pos, const int32_t* n_seq_id,
                                    const babe_kv_seq_id* const* seq_id, const int8_t* output, uint32_t n_ubatch,
                                    babe_kv_decode** out, babe_kv_error*);   /* E_NO_SLOT = failed_prepare */
babe_kv_status babe_kv_decode_apply(babe_kv_decode*, babe_kv_error*);
int32_t        babe_kv_decode_next(babe_kv_decode*);
/* cpy_kv, get_kv, set_input_kq_mask, recr_cell, get_rs: wie mctx_vtbl, mit babe_kv_decode* */
void           babe_kv_decode_end(babe_kv_decode*);
/* seq_rm, can_seq_rm, seq_cp, seq_keep, seq_add, seq_div, seq_pos_range, clear, state_write/read, state_size, state_digest */
/* Diagnose: babe_kv_fp32_to_fp16_row, babe_kv_quantize_row_q8_0 (für Python-Tests) */
```

---

## 12. Nutzung: das Board-Beispiel end-to-end (Pseudo-Code)

```cpp
using namespace babe::kv;
auto reg = memory_registry::with_builtins();                      // unique_ptr; Plugins nur explizit laden

auto spec = model_memory_spec::transformer(/*n_layer*/32, /*n_head_kv*/8, /*head_dim*/128);  // n_embd_k_gqa = 1024
spec.rope = rope_spec{128, 0, 10000.f, 1.f};
memory_params mp; mp.n_seq_max = 2; mp.unified = false; mp.n_ubatch = 512;
mp.kv_size = 4096;     // Board-Zellbeispiel: 4096 Zellen pro Slot (= kv_size_from_n_ctx(8192, 2, false))
mp.type_k = mp.type_v = dtype::f16; mp.n_kv_pad = 1;              // Board-genau
auto mem = reg->create(spec, mp);                                 // classify -> attention -> "kv"
// mem->get_breakdown(): 2 Streams x 536'870'912 B  (Board "512 MiB" = n_ctx 4096 insgesamt, siehe G-01a/b)

// --- Vorgeschichte: Slot 0 = seq 0 mit 60 Tokens (pos 0..59), Slot 1 = seq 1 mit 30 Tokens (Stream 1)
decode_tokens(*mem, /*seq*/0, /*pos*/0, /*n*/60);                 // Testkit-Helfer: batch -> init_batch -> apply/cpy_k/cpy_v
decode_tokens(*mem, /*seq*/1, 0, 30);
// Zustand Stream 0: Zellen 0..59 pos 0..59 seq{0}, head = 60

// --- Engine: Slot-Wahl (engine_sim): common_prefix = 9, similarity 9/21 = 0.43 >= Schwelle -> Slot 0
pos_t n_past = policies::prompt_cache_reuse(*mem, 0, slot0_tokens, prompt21);   // = 9
// intern: can_reuse_prefix(*mem,0,9) == true; mem->seq_rm(0, 9, -1) == true
// -> Zellen 0..8 bleiben, 9..4095 leer, head = 9 (K/V-Bytes in 9..59 unverändert)

// --- Prefill: Tokens 9..20 (12 Stück), Logits nur für Token 20
std::vector<pos_t> pos(12); std::iota(pos.begin(), pos.end(), 9);
std::vector<int8_t> out(12, 0); out.back() = 1;
batch_view bv{12, pos.data(), nullptr, nullptr, out.data()};      // seq 0
batch_allocr balloc; balloc.init(bv, mem.get(), mp.n_seq_max, /*output_all*/false);
auto mctx = mem->init_batch(balloc, mp.n_ubatch, /*embd_all*/false);   // balloc lebt länger als mctx (L2)
if (mctx->get_status() != memory_status::success) fail("failed to find a memory slot");
do {
  if (!mctx->apply()) fail("apply");                              // Zellen 9..20 <- pos 9..20, seq{0}; head = 21
  const ubatch& ub = mctx->get_ubatch();                          // n_tokens = 12 (ein UBatch)
  attn_context_i* kv = mctx->attn();
  for (int32_t il = 0; il < 32; ++il) {
    // Engine: RMSNorm, Q/K/V, RoPE auf Q und K -> q_cur [128x32x12], k_cur/v_cur [1024x12] f32
    if (!kv->cpy_k(il, k_cur) || !kv->cpy_v(il, v_cur)) fail("cpy"); // in Zellen 9..20
    for (uint32_t s = 0; s < kv->n_stream(); ++s) {               // hier nur Stream 0
      uint32_t n_kv = kv->get_n_kv(il);                           // 21
      std::vector<float> mask(kv->stream_tokens(s).size() * n_kv);
      (void)kv->set_input_kq_mask(il, s, mask.data(), /*row_stride, Elemente*/ n_kv, {.causal = true});
                                                                  // 12x21; pos 9 sieht 10, pos 20 sieht 21
      ref::attention(q_cur, kv->get_k(il, s), kv->get_v(il, s), mask,
                     /*scale*/ 1.0f / std::sqrt(128.f) /*0.0884*/, /*n_head*/32, /*n_head_kv*/8, attn_out);
    }
  }
} while (mctx->next());

// --- Decode: erstes generiertes Token, pos 21
pos_t p21 = 21; int8_t o1 = 1;
balloc.init(batch_view{1, &p21, nullptr, nullptr, &o1}, mem.get(), mp.n_seq_max, false);   // erst nach Ende von mctx
auto dctx = mem->init_batch(balloc, mp.n_ubatch, false);          // find_slot -> Zelle 21
(void)dctx->apply();                                              // head = 22; get_n_kv = 22 -> Query sieht 22 Keys
// gleiche Layer-Schleife mit 1 Token; Zellen von Slot 1 (Stream 1) erscheinen nie

// --- Speichern/Laden des Slots
buffer_writer w; mem->state_write(w, 0);                          // Envelope mit Trailer (Länge, CRC)
mem->seq_rm(0, -1, -1);
buffer_reader r(w.bytes()); mem->state_read(r, 0);               // seq_pos_max(0) == 21
```

---

## 13. Teststrategie

### 13.1 Infrastruktur (`testkit`, `babe_kv_ref`)

- **`ref::attention`:** f32, dequantisiert jeden dtype, GQA mit `kv_head = q_head / (n_head / n_head_kv)`. Es gibt zwei Varianten:
  - **dicht:** multipliziert alle Einträge;
  - **überspringend:** lässt maskierte Einträge aus.
- **`ref::rope`, `ref::rope_shift_rows`:** NORM und NEOX **(zv)**, für f32, f16 und q8_0 (dequantisieren → rotieren → neu quantisieren **(zv)**).
- **Spielmodelle,** jeweils mit `forward_full` als Orakel ohne Cache:
  - `toy_transformer`: 2–4 Layer, deterministische Gewichte aus einem Seed.
  - `toy_recurrent`: `s_t = a ⊙ s_{t−1} + B·x_t`; der Conv-State sind die letzten `d_conv−1` Eingaben.
  - `toy_hybrid`: wechselnde Layer.
- **`shadow_model`:** `map<seq, map<pos, payload_id>>` mit den babe-Semantiken (Stream-Bezug von `seq_keep`, Ablehnung von `seq_add` auf geteilten Zellen, I7). K/V-Nutzdaten sind deterministisch: `h(payload_id, il, d)`.
- **`op_generator`:** gewichtete Zufallsfolgen aus decode, seq_rm, seq_cp, seq_keep, seq_add (+ `init_update`), clear, state_roundtrip und checkpoint. Gesteuert über `BABE_KV_SEED` und `BABE_KV_PROP_ITERS` (CI 200, nightly 20 000).
- **`shrinker`:** minimiert eine fehlschlagende Folge und gibt einen C++-Testfall aus.
- **`engine_sim`:**
  - Slot-Wahl: längster gemeinsamer Präfix mit Schwelle `slot_prompt_similarity` (Standard 0.1 **(zv)**), sonst LRU.
  - `n_batch`-Runden.
  - **Halbiert `n_batch` und versucht es erneut,** wenn `failed_prepare` auftritt **(zv)**.
  - Kontextlimit mit Fehlertext.
- **`poison_allocator`:** füllt Speicher mit Mustern bzw. NaN (`returns_zeroed = false`, ohne Nullen) und injiziert OOM.

### 13.2 Unit-Tests (Auswahl)

| Bereich | Prüfungen |
|---|---|
| fp16 | Erschöpfend alle 65 536 Bitmuster f16→f32→f16 (die NaN-Klasse bleibt erhalten). f32→f16 mit RNE, Subnormalen, ±0, >65504 → inf. Orakel ist `_Float16`. |
| q8_0 | Nullblock → `d=0`, kein NaN. Exakte Formel (`id = d ? 1/d : 0`, `roundf`, Halbwerte weg von 0). `\|x − x̂\| ≤ d/2 + ε_f16`. Clamp ±127. `n%32≠0` → Fehler. 1024 Werte = 32 Blöcke = 1088 B. |
| tensor/ops | Strides, Stream-Views, Alignment 64, Nullinitialisierung, `returns_zeroed`. `set_rows`/`set_cols`/`get_rows_f32` für alle dtypes. |
| batch_allocr | Auto-pos ab `seq_pos_max+1`. Lücke, falsche Startposition, `seq_id ≥ n_seq_max` und Token über Streams → Fehler. Nur der letzte Token ist Output. Splits erhalten die Reihenfolge pro Sequenz, Größe ≤ n_ubatch. Form je Split-Art (4.4). Arena-Lebensdauer über `split_reset` hinaus. |
| kv_cells | I1–I7 nach jeder Mutation; `pos_add` ins Negative leert; Rollback mit `cp`/`set` und `snapshot_all`; `seq_pos_min/max`. |
| kv_cache | `find_slot` leer/voll/Ring/fragmentiert/`require_contiguous`; Head-Heuristik; Head nach `seq_rm` und nach `seq_add` (Rücksetzen); `n_kv_pad=256` → Zusatzzellen `-inf`; `init_batch` mit `n_ubatch > params.n_ubatch` → `invalid_arg`; Stream-`seq_cp` kopiert sofort; `seq_add` auf geteilter Zelle → `unsupported`, Zustand gleich; `seq_keep` unified und nicht-unified. |
| registry | Duplikat; Auswahlmatrix (attention, nur-SWA → `kv`, gemischt → `kv_iswa`, recurrent, hybrid, custom ohne Bindung → Fehler); `impl="recurrent"` auf Transformer → Fehler mit Grund; Plugin mit falschen Caps, aber `supports()==1` → vom Host abgelehnt; Arch-Bindung schlägt Builtin-Default; Bindungskonflikt → Ladefehler; `find` während parallelem `add` gibt stabile `shared_ptr`. |
| params.validate | q8_0 und `n_embd%32`; q8_0-V + `v_trans`; `n_seq_max > 256`; `rs_size < n_seq_max`. |
| policies | `kv_size_from_n_ctx(4096, 2, false) == 2048`, `(4096, 2, true) == 4096`. |

### 13.3 Golden-Tests mit Board-Zahlen

Grund-Setup: 32 Layer, 8×128, 2 Slots, F16, `n_kv_pad = 1`. Wenn nicht anders angegeben: nicht-unified, `kv_size` 4096 pro Stream (Board-Zellbeispiel).

| ID | Aufbau | Erwartung |
|---|---|---|
| G-01a Größe unified | unified, `kv_size` 4096 (`n_ctx` 4096), `estimate_bytes`, `get_breakdown` (lazy_mmap) | 131 072 B pro Token, **536 870 912 B** gesamt = Board-Wert „512 MiB“ |
| G-01b Größe nicht-unified | `kv_size_from_n_ctx(4096, 2, false)` = 2048 pro Stream | 2 × 268 435 456 = 536 870 912 B gesamt |
| G-01c Board-Zellbeispiel | 2 Streams × 4096 (= `n_ctx` 8192) | 536 870 912 B pro Stream, 1 073 741 824 B gesamt; Abweichung zum Board in `semantics.md` begründet |
| G-02 Größe q8_0/f32 | wie G-01a | q8_0: 69 632 B pro Token, 285 212 672 B (≈53 %); f32: 1 073 741 824 B |
| G-03 n_batch-Runden | `chunk_sizes(5000, 2048)` | {2048, 2048, 904} |
| G-04 UBatches | 12 bzw. 1200 Tokens, `n_ubatch` 512 | {12}; {512, 512, 176} |
| G-05 Vorzustand | 60 Tokens seq 0, 30 Tokens seq 1 | Stream 0: Zellen 0..59 seq{0}, head 60, used 60, pos_min 0, pos_max 59; Stream 1 unberührt |
| G-06 `seq_rm(0,9,-1)` | nach G-05 | `true`; Zellen 0..8 bleiben; 9..4095 leer; head 9; used 9; pos_max 8; **K/V-Bytes der Zellen 9..59 unverändert** (ab M5) |
| G-07 Prefill | pos 9..20, Output nur Token 20 | 1 UBatch; `slot_indices` = 9..20; head 21; `get_n_kv` = 21 (bei `n_kv_pad` 256: 256); `n_outputs` = 1 |
| G-08 Maske 12×21 | nach G-07 | Zeile r (pos 9+r) ist sichtbar für Zellen 0..9+r, also 10+r Einträge. Summe sichtbar **186**, maskiert **66**. Bei Pad 256 ebenfalls 186 sichtbar. |
| G-09 Decode | pos 21 | Zelle 21; head 22; `n_kv` 22; 22 sichtbare Einträge |
| G-10 Board Abschnitt 8 | Cache pos 0..8, Batch pos 9, 10, 11 | sichtbar 0..9 / 0..10 / 0..11, Rest `-inf` |
| G-11 Streams | wie G-05 (ab M5) | Views von Stream 0 enthalten keine Daten von seq 1; im unified-Modus sind seq-1-Zellen in seq-0-Zeilen `-inf` |
| G-12 Attention | `ref::attention` gegen numpy | scale 0.08838834764831845; 12×21 Scores pro Kopf; Q-Köpfe 0..3 → KV-Kopf 0, 28..31 → 7 |
| G-13 Cache voll | `kv_size` 16 belegt, +1 Token | `failed_prepare`; `state_digest` gleich (ab M7 auch `state_write` bytegleich) |
| G-14 EngineSim | Board-Ablauf | Slot 0 gewählt (0.43 > Schwelle), n_past 9; 5000-Token-Prompt → „request (5000 tokens) exceeds the available context size (4096 tokens)“; bei künstlich vollem Cache halbiert sich `n_batch` |
| G-15 Hybrid-Board-Aussage | hybrid (2 attn + 2 recr Layer), 60 Tokens | `seq_rm(0,9,-1)` == `false`, beide Teile bytegleich; `kv` liefert `true`; `seq_rm(0,-1,-1)` == `true`; mit Checkpoint bei pos 8: `restore_at_or_before(0, 9)` = 9, danach `check_invariants` ok (H1) und Decode ≡ `forward_full` |
| G-16 iSWA-Prompt-Cache | n_swa 4, standard, n_ubatch 8, kv_size 64, Pad 1, je 2 full- und SWA-Layer | SWA-Größe = 12; nach 60 Tokens gilt `seq_pos_min(swa) > max(0, 9−4)`, also `can_reuse_prefix(…, 9) == false`; mit `swa_full` `true`. Der exakte `seq_pos_min` wird nach Abgleich festgeschrieben **(zv)**. |
| G-17 Identischer Prompt | alle 4 Varianten, Prompt = Slot-Inhalt (21 Tokens) | `kv`/`kv_iswa` (mit `swa_full`): n_past = 20, genau ein Token wird neu gerechnet. `recurrent`/`hybrid` ohne Checkpoint: n_past = 0 (volle Neuberechnung). Mit Checkpoint ≤ 20: Restore, n_past = Checkpoint-Position + 1. Ergebnis jeweils ≡ frischer Lauf. |

### 13.4 Property-Tests

| ID | Aussage |
|---|---|
| P-EQ-1 | `toy_transformer` mit `kv`: inkrementell ≡ `forward_full`. Toleranz f32 ≤ 1e-5, f16 ≤ 2e-3, q8_0 ≤ 2e-2 (in M5 kalibriert, dann festgelegt) |
| P-EQ-2..5 | Prompt-Cache (`seq_rm(n_past)` + Rest) ≡ frischer Lauf; Verzweigung per `seq_cp` ≡ zwei frische Läufe (unified: `used` steigt nicht); unified ≡ pro Stream; `n_ubatch` ∈ {1, 3, 512} ≡; `n_kv_pad` 1 ≡ 256 |
| P-MB | Zufallsfolgen gegen `shadow_model`: Invarianten, sichtbare (seq, pos)-Mengen, `seq_pos_*`, V2/V3/V5 (M4). Ab M5 zusätzlich: gelesenes K/V = `h(payload)` |
| P-RING | kleiner `kv_size` (8–32), lange Folgen: nie Doppelvergabe; voll ⇔ `used == kv_size` |
| P-ISO | Operationen auf seq A ändern weder Bytes noch Metadaten von seq B (Hash pro Sequenz) |
| P-ATOM | Jedes `failed_prepare` lässt `state_digest` unverändert. Bei Composites gilt für **jedes** `seq_*`, das in einem Kind scheitern würde (stream-übergreifendes Teil-`seq_cp`, `seq_add` auf geteilter Zelle, ungültige seq): Fehler ⇒ beide Kinder unverändert |
| P-SWA-1/2 | Wiederverwendung entfernt nie eine sichtbare Zelle (Maske ≡ voller Cache mit Fenster); iSWA-Ausgabe ≡ `forward_full` mit SWA-Maske; belegte SWA-Zellen pro Sequenz ≤ Cachegröße; I7 gilt |
| P-SWA-ATOM | SWA-Cache mit Wiederverwendung und I7-Bereinigung: `init_batch` ohne `apply` lässt `state_digest` unverändert, auch bei nicht zusammenhängenden Slots |
| P-REC | `seq_rm`-Matrix (voll / hinter P / teilweise / `seq<0` alles-oder-nichts / `seq ≥ size`) gegen die Regel aus Abschnitt 8; `false` ⇒ bytegleich; CoW: Änderung an der Kopie lässt das Original unberührt; `toy_recurrent` ≡ `forward_full`, auch mit mehreren Sequenzen im Equal-Split; `rollback_batch` meldet die Sequenz in `failed` |
| P-HYB | H1 nach jeder Operation, einschließlich partiellem Restore; Ablehnung lässt **beide** Teile unverändert; `toy_hybrid` ≡ `forward_full` |
| P-SHIFT | `context_shift` + `init_update(ref::rope_shift_rows)` ⇒ K ≡ K an neuer Position, für f32 (≤ 1e-5), f16 und q8_0 (eigene, in M7 kalibrierte Toleranzen); ohne `init_update` liefert `init_batch` `failed_prepare` (V5) |
| P-STATE | Roundtrip voll und pro Sequenz, alle Varianten und dtypes; Laden in eine andere Sequenz; Determinismus (bytegleiche Blobs); `state_size` == geschriebene Bytes; Korruption (abgeschnitten, Fingerprint, dtype, Bitflip im Payload oder Trailer) ⇒ Fehler, Invarianten ok, Ziel leer (bei Composites in beiden Kindern) |

### 13.5 Conformance-Suite (parametrisiert)

Matrix: {kv, kv_iswa, recurrent, hybrid} × {direkt, ABI im Prozess (`as_c_vtable`), dlopen-Loopback}, dazu `c_minimal_kv`. Fehlt eine Capability, wird der Test übersprungen.

| ID | Prüfung |
|---|---|
| C-01 | Frisch gilt `pos_min/max = −1`. |
| C-02 | Nach n Tokens, **pro Variante:** `kv`: 0 / n−1; `recurrent`/`hybrid`: n−1 / n−1; `kv_iswa`: `pos_min ≥ n − Größe des SWA-Caches`, `pos_max = n−1`. |
| C-03 | Volles `seq_rm` und `clear`. |
| C-04 | V1, über `state_digest`. |
| C-05 | V2/V3. |
| C-06 | Ungültige seq → Fehler, kein Absturz. |
| C-07 | `seq_keep`, unified und nicht-unified (Stream-Bezug). |
| C-08 | Äquivalenz-Orakel (verkürzt). |
| C-09 | `seq_add` ohne `cap_seq_add` → `unsupported`. Mit `cap_seq_add`, aber `get_can_shift() == false` (z. B. iSWA ohne `swa_full`): `seq_add` ist erlaubt, `init_update` liefert `failed_compute`. `recurrent`: `init_update` liefert `no_update`. |
| C-10 | State-Roundtrip (ab M7). |
| C-11 | Breakdown = `estimate_bytes`. |
| C-12 | Isolation. |
| C-13 | 200 modellbasierte Operationen. |
| C-14 | V5: ausstehender Shift blockiert `init_batch` und `state_write`. |

### 13.6 Plugin-Tests

| ID | Fall | Erwartung |
|---|---|---|
| PL-01 | `c_minimal_kv` (C11) | lädt und besteht die Attention-Teile der Conformance-Suite |
| PL-02 | Loopback (4 Implementierungen in einer `.so`, Namen `babe.loopback.*`) | Alle werden registriert, Suite grün. Die **Nutzdaten** von `state_write` sind byte- und zellgleich zur eingebauten Variante. Ein Builtin-State lässt sich in die Loopback-Variante laden (gleiche `state_format_id`). State-Teil ab M7. |
| PL-03 | `abi_major = 2` | „ABI major mismatch“, kein Absturz |
| PL-04 | eingefrorener v1.0-Header, kleineres `struct_size` (alter Plugin, neuer Host) | lädt; neue Zeiger gelten als NULL |
| PL-05 | Entry fehlt / liefert NULL / Pflichtzeiger NULL / Cap ohne Funktion / Funktion ohne Cap | Fehler mit Grund |
| PL-06/07 | ungelöstes Symbol; Datei fehlt oder ist kein ELF | `dlerror`-Text |
| PL-08 | `throws.cpp` | `E_INTERNAL` + Meldung, Prozess läuft weiter |
| PL-09 | Name `kv`, Name ohne Präfix, doppelter Name, Bindungskonflikt | abgelehnt |
| PL-10 | Registry vor der Instanz zerstört | Instanz funktioniert, ASan sauber |
| PL-11 | dieselbe `.so` zweimal (direkt und über Symlink, zwei Registries) | Entry wird genau einmal aufgerufen, beide Registries funktionieren |
| PL-12 | paralleles Laden, Erzeugen und Betreiben verschiedener Instanzen | TSan sauber (Thread-Vertrag aus 11.2 Regel 7) |
| PL-13 | Install-Test: externes Projekt baut ein Plugin mit `babe_kv_add_plugin` gegen die installierten Header | lädt |
| PL-14 | Layout-Freeze | `static_assert(sizeof/offsetof)` in C **und** C++; `nm -D --defined-only` zeigt bei Loopback (C++) und `c_minimal_kv` nur `babe_kv_plugin_entry_v1` |
| PL-15 | Host-Callback wirft (Splitter, IO, Shift, Log, Alloc) | Status `< 0` bzw. Fehlercode im Plugin, keine Exception durch C-Frames, ASan sauber |
| PL-16 | Plugin aus `future_v1_1/` (Minor 1, größere Strukturen, neue Cap-Bits) gegen einen v1.0-Host | lädt; der Host ignoriert unbekannte Felder und Bits; das Plugin liest `host_api` nur bis `struct_size` |

### 13.7 Numerik und Sanitizer

- **Nullen:** Nach der Allokation und nach `clear(true)` sind alle Puffer 0 (auch mit `lazy_mmap_allocator`).
- **NaN-Gift:**
  - Der `poison_allocator` ohne Nullen füllt nie geschriebene Zellen mit NaN.
  - Die **überspringende** `ref::attention` muss mit korrekter Maske endlich bleiben (prüft die Maske).
  - Die **dichte** Variante liefert auf vergiftetem Speicher erwartungsgemäß NaN. Das ist der Nachweis, warum genullt werden muss.
  - Auf genullten Puffern bleibt auch die dichte Variante endlich, auch mit `n_kv_pad` 256 (prüft das Nullen).
- **Sanitizer:** Alle Tests laufen unter ASan+UBSan (`-fno-sanitize-recover`). Registry, Loader und parallele Instanzen laufen zusätzlich unter TSan.
- **Fuzzing** (`fuzz_state_read`, `fuzz_ops`, `fuzz_batch_init`, libFuzzer/clang) kommt in v0.2. Die Golden-Dateien dienen schon jetzt als künftiger Startkorpus.

### 13.8 Python und optionaler Abgleich mit llama.cpp

- **`tests/python`** (ctest-Label `python`; wird ohne numpy übersprungen), läuft über die C-Fassade `babe_kv_host.h` per ctypes:
  - fp16 bitgleich gegen `np.float16` (10⁶ Werte).
  - q8_0 gegen einen numpy-Port von `quantize_row_q8_0_ref` **(zv)**.
  - Board-Attention: create → decode_begin/apply → cpy/get_kv/Maske über das Loopback-Plugin, verglichen mit numpy-Softmax mit GQA.
- **`tests/crosscheck`:** Option `BABE_KV_CROSSCHECK`, Standard aus, **nur lokal, nicht in CI**.
  1. **Ohne Modell (v0.1):** `libggml-base.so` aus llama-cpp-python per ctypes, mit `ggml_fp32_to_fp16_row`, `quantize_row_q8_0_ref` und `ggml_quantize_chunk` **(zv: Export und Namen)**.
     - f16 muss bitgleich sein.
     - Bei q8_0 werden zwei Ergebnisse **getrennt** ausgewiesen:
       - gegen `_ref`: soll bitgleich sein;
       - gegen den SIMD-Pfad (`ggml_quantize_chunk`/`set_rows` **(zv)**): Abweichungen von 1 LSB werden gezählt und dokumentiert.
  2. **Mit lokalem kleinem GGUF (v0.2):** Llama-artig, SWA, Mamba, Hybrid.
     - KV-Größe aus dem Log gegen `estimate_bytes` **(zv: Format der Logzeile)**.
     - Dieselbe Operationsfolge über `llama_memory_seq_rm/…/seq_pos_min/max` (bzw. ältere `llama_kv_self_*` **(zv)**); verglichen werden Rückgabewerte und Positionen.
     - Geklärt werden damit: Hybrid-Regel, SWA-Grenze `≥`/`>`, SWA-Größenformel, der exakte Wert in G-16, Head-Heuristik, `seq_keep`-Stream-Bezug, `seq_cp` mit nicht leerem `dst`, `get_can_shift`-Werte.
     - `llama_state_seq_get_data` parsen und q8_0-Zeilen gegen unsere Quantisierung prüfen **(zv: Format)**.
  3. **Nicht vergleichbar:** Logits mit unserem Cache (kein Modellgraph) und Byte-Identität der State-Formate (absichtlich verschieden).

---

## 14. Build, CI, Tooling

- **CMake:**
  - Version ≥ 3.24, `project(babe_kv VERSION 0.1.0 LANGUAGES C CXX)`, C++20 ohne Extensions, C11, PIC.
  - `-fvisibility=hidden`; Export über `GenerateExportHeader` (`BABE_KV_EXPORT`, mit `BABE_KV_STATIC_DEFINE` leer).
  - Targets:

    | Target | Art |
    |---|---|
    | `babe_kv` | static/shared, Option `BABE_KV_SHARED`; enthält die C-Fassade |
    | `babe_kv_static_pic` | statisch, PIC, `BABE_KV_STATIC_DEFINE`; nur für Plugins |
    | `babe_kv_policies` | Bibliothek |
    | `babe_kv_ref` | Bibliothek |
    | `babe_kv_testkit` | nur Tests |
    | `babe_kv::plugin_sdk` | INTERFACE, plus CMake-Funktion `babe_kv_add_plugin` |
    | Plugins | über `babe_kv_add_plugin` (MODULE, Version-Script, `--exclude-libs,ALL`, `--no-undefined`) |
    | Tools | `babe-kv-inspect`, `babe-kv-conformance` |

  - Plugin-Pfade kommen über `$<TARGET_FILE:…>` in die Testumgebung.
- **Optionen:** `BABE_KV_BUILD_TESTS`, `BABE_KV_WERROR`, `BABE_KV_SANITIZE=address;undefined|thread`, `BABE_KV_COVERAGE`, `BABE_KV_PYTHON_TESTS`, `BABE_KV_CROSSCHECK`, `BABE_KV_INSTALL_REF`; in v0.2 kommt `BABE_KV_FUZZ` dazu.
- **Warnungen:** `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wnon-virtual-dtor -Wold-style-cast`. In Debug zusätzlich `-D_GLIBCXX_ASSERTIONS -fno-omit-frame-pointer`.
- **Tests:** GoogleTest. Erst `find_package(GTest)`, sonst FetchContent mit fester Version und `FETCHCONTENT_TRY_FIND_PACKAGE_MODE`. Offline: `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<pfad>`. CTest-Labels: `unit golden property conformance plugin python crosscheck`.
- **Presets:** `debug`, `release`, `asan-ubsan`, `tsan`, `coverage`.
- **GitHub Actions (v0.1):**

  | Job | Inhalt |
  |---|---|
  | build-test | ubuntu-24.04 × {gcc-12, gcc-13, gcc-14, clang-18} × {Debug, Release} |
  | sanitizers | ASan+UBSan (gcc und clang), TSan (clang) |
  | lint | clang-format `--dry-run -Werror`, clang-tidy (bugprone, Auswahl aus cppcoreguidelines) |
  | coverage | gcovr als **Bericht** (Ziel ≥ 90 % in `src/kv`, `src/core`, `src/composite`; harte Grenze erst ab v0.2) |
  | abi | Plugins aus `frozen_v1_0/` und `future_v1_1/` bauen und laden; `nm -D`-Prüfung |
  | install-test | `cmake --install`, danach `examples/plugin_example` per `find_package` |
  | python | Python 3.13, numpy, pytest |
  | nightly | Property-Tests mit 20 000 Iterationen |

  Der Crosscheck läuft nur lokal (Label `crosscheck`). In v0.2 kommen `abidiff`, Fuzz-Smoke und nächtliches Fuzzing dazu.
- **Tools:**
  - `babe-kv-inspect`: Plugin-Deskriptor, Caps, Bindungen, `supports`-Grund, Auswahlregel; State-Datei dumpen.
  - `babe-kv-conformance <plugin.so>`.
  - `babe-kv-sim` (Board-Ablauf mit Zell-Tabelle) kommt in v0.2; bis dahin deckt `examples/running_example.cpp` das ab.
- **Doku:** `design.md` (dieser Plan), `llama-mapping.md`, `abi.md` (einschließlich Zeiger-Array-, Stride- und Out-Parameter-Regeln), `state-format.md`, `semantics.md` (jede bewusste Abweichung von llama.cpp mit zugehörigem Test), `policies.md`.

---

## 15. Meilensteine in Umsetzungsreihenfolge

**Schnittlinie v0.1:** M0–M11 mit Golden-, Property- und Conformance-Tests, PL-01…PL-16 und Crosscheck Punkt 1.

| M | Inhalt | Fertig, wenn |
|---|---|---|
| M0 | Repo `f-3-l-i-x/babe-kv-cache` (erst nach deiner Freigabe), CMake, Presets, CI, Lint, Lizenz/NOTICE, Doku-Gerüst; lokale gcc-Version prüfen (≥ 12), GTest-Quelle klären | CI grün mit leerem Test, alle Sanitizer-Jobs laufen |
| M1 | `types`, `error`, `dtype`, fp16, q8_0 (exakte Formel), Allokatoren (`returns_zeroed`, `discard`), `buffer`, `tensor`, `ops`; `babe_kv_ref::attention` (dicht + überspringend) | fp16 erschöpfend, q8_0, G-12 |
| M2 | `model_memory_spec` (`classify` inkl. nur-SWA/custom), `memory_params` + `validate`, `batch_view`, `ubatch`, `batch_allocr` (Arena, Split-Formen), `chunk_sizes`, `kv_size_from_n_ctx` | G-03, G-04, Unit-Batch |
| M3 | `memory_i`-Header (inkl. `state_digest`, `detail::composable_i`), `kv_cells` (I1–I7), `kv_cache`-Metadaten (prepare, find_slot, apply, seq_*, Maske, Streams, Head-Regeln) | G-05…G-10, G-13 (Digest), Unit kv_cells/kv_cache |
| M4 | Testkit: `shadow_model`, `op_generator`, `shrinker`, `engine_sim`, `poison_allocator` | G-14, P-MB (Metadaten), P-RING, P-ATOM (kv) |
| M5 | `kv_cache`-Daten: `cpy`/`get`, `v_trans`, `n_kv_pad`, sofortige Stream-Kopien, `toy_transformer`, Toleranzkalibrierung | G-01a/b/c, G-02, G-06 (Bytes), G-11, P-EQ-1…5, P-ISO, P-MB (Daten), NaN-Gift/Nullen |
| M6 | Registry (Bindungen, Cap-Prüfung, `shared_ptr`), C-ABI v1 (Entwurf), SDK + `babe_kv_add_plugin`, `cabi_memory/mctx`, Host-Trampoline, Loader mit Prozess-Cache, Loopback, `c_minimal_kv`, Negativ-Plugins, C-Fassade, `babe-kv-inspect`, `babe-kv-conformance`, Python-Tests | Conformance (ohne C-10) für `kv` auf allen Wegen, PL-01…PL-16 (PL-02 ohne State-Teil) |
| M7 | State-I/O mit Envelope und Trailer, `state_size`, K-Shift (`init_update`, `ref::rope_shift_rows` für alle dtypes, V5), `babe_kv_policies` (prompt_cache_reuse, context_shift, checkpoint_store, rollback_batch), Golden-State-Datei | P-STATE, P-SHIFT, C-10, C-14, PL-02 (State), G-17 (`kv`) |
| M8 | `composite_memory` (Vorprüfung aller `seq_*`, atomares partielles `state_read`), `kv_cache_iswa` (Split-Fallback, `get_can_shift`) | P-SWA-1/2, P-SWA-ATOM, P-ATOM (Composite), G-16, G-17 (iSWA), Conformance für `kv_iswa` |
| M9 | `memory_recurrent` (CoW, Nullen, vollständige `seq_rm`-Regel), `toy_recurrent` | P-REC, G-17 (recurrent), Conformance |
| M10 | `memory_hybrid` (H1, atomarer Restore), `toy_hybrid` | G-15, P-HYB, G-17 (hybrid), Conformance |
| M11 | Crosscheck Punkt 1, Abweichungen in `semantics.md` dokumentiert oder behoben, Benchmarks (`find_slot` bei 128k Zellen, Maskenaufbau, `cpy_k`-Durchsatz), ABI 1.0 eingefroren (eingefrorener Header + `static_assert`), Release v0.1.0 | alle Jobs grün, 13.8 Punkt 1 lokal grün |

**Begründung der Reihenfolge:**
- Interface und Standard-Cache kommen zuerst, weil iSWA und Hybrid darauf aufbauen.
- Das Testkit ist ein eigener Meilenstein (M4), damit M3 schlank bleibt.
- Die Tests jedes Meilensteins hängen nur von bereits Gebautem ab: Vor M7 wird V1 über `state_digest` geprüft statt über `state_write`.
- Die ABI kommt direkt nach dem ersten vollständigen Cache (M6). Damit laufen alle weiteren Varianten von Anfang an durch Loopback und Conformance-Suite.
- Bis zum Tag v0.1.0 gilt die ABI als Entwurf.

**v0.2 (danach):** Fuzzing, `abidiff`-Basis, `allow_unload`/`shutdown`, Session-Dateien, Crosscheck Punkt 2 mit GGUF-Modellen, `babe-kv-sim`, harte Coverage-Grenzen, Defrag, M-RoPE (`ext`), Plugin-Kinder in Composites, Hybrid mit gemischter full/SWA-Attention.

---

## 16. Offene Fragen an dich (nur echte Entscheidungen)

1. **Repo:** Soll `f-3-l-i-x/babe-kv-cache` öffentlich oder privat sein? Darf ich es in M0 anlegen?
2. **Lizenz:** MIT mit NOTICE-Attribution an llama.cpp, weil die Logik eng portiert wird?
3. **Board-Korrekturen:** Bist du einverstanden, dass wir (a) für Hybrid und rekurrente Modelle das llama.cpp-Verhalten übernehmen? Dann liefert `seq_rm(0, 9, -1)` `false`, und Prompt-Caching braucht Checkpoints oder eine volle Neuberechnung. Und (b) dass die „512 MiB“ auf dem Board als `n_ctx = 4096` insgesamt gelesen werden, das Zellbeispiel dagegen als 4096 Zellen pro Slot (`n_ctx` 8192)?
4. **Testframework und Build-Netz:** Ist `libgtest-dev` lokal installiert, oder darf CMake GoogleTest per FetchContent herunterladen? Ohne beides legen wir eine GoogleTest-Quelle lokal ab (`FETCHCONTENT_SOURCE_DIR_GOOGLETEST`) oder nehmen doctest als Single-Header.
5. **Testmodelle:** Gibt es lokal kleine GGUF-Modelle (Llama-artig, SWA wie Gemma, Mamba, Hybrid wie Granite/Jamba)? Sie werden erst für v0.2 gebraucht.
6. **Plugin-Vertrauen:** Reichen explizite Pfade plus Logging, oder willst du Hash-Pinning bzw. Signaturen für `.so`-Dateien?
7. **Namen und Umfang:** Sind `babe::kv`, `babe_kv_`, die Builtin-Namen `kv`, `kv_iswa`, `recurrent`, `hybrid` und die Schnittlinie v0.1/v0.2 (Abschnitt 15) in Ordnung?

---

### Anhang: Vor oder während der Umsetzung gegen llama.cpp 32da68d zu verifizieren (zv)

- **Schnittstelle:** Methodenliste und Statuswerte von `llama_memory_i` und `llama_memory_context_i`.
- **`find_slot` und `apply_ubatch`:**
  - `slot_info`, Head-Heuristik in `find_slot`, nicht zusammenhängende Slots.
  - SWA-Bereinigung in `apply_ubatch` (`seq_pos_max_rm`) und ob `prepare` sie zurücksetzt.
- **Split:** `prepare` mit Sicherung und Wiederherstellung; Split-Strategie je Variante; Split-Fallback bei iSWA (`sequential = !unified`); Form von `n_seq_tokens`/`n_seqs` beim simple-Split.
- **`n_kv` und V-Layout:** `n_kv`-Padding; `v_trans = !flash_attn`; quantisiertes V nur mit Flash-Attention.
- **Größe:** `kv_size` pro Stream gegenüber `n_ctx_seq = n_ctx / n_seq_max`; Standardwert von `kv_unified` im llama-server.
- **Sequenz-Operationen:**
  - Kopien zwischen Streams.
  - Head-Rücksprung in `seq_rm`; Head-Rücksetzung nach `seq_add`.
  - `pos_add` ins Negative; `pos_add` auf geteilten Zellen.
  - `seq_keep` nur im Stream von `s`.
  - `seq_cp` mit nicht leerem `dst`.
- **Limits:** `LLAMA_MAX_SEQ`.
- **SWA:** Größenformel, Grenzen der Fenster-Typen, Wiederverwendung in `find_slot` (nur `seq_count == 1`), Behandlung reiner SWA-Modelle, Aggregation von `seq_pos_min/max` in iSWA und Hybrid.
- **`get_can_shift`:** iSWA (Größengleichheit), recurrent (`true`), hybrid (Attention-Kind).
- **Rekurrent:** `mem_size`, `seq_rm`-Regel einschließlich `seq < 0` und `seq ≥ size`, `seq_cp`/`s_copy`/`rs_z`, `seq_add` nur auf `tail.pos`, `seq_pos_min == seq_pos_max`, nur f32.
- **Hybrid:** Reihenfolge in `seq_rm`.
- **State:** State-Format, `PARTIAL_ONLY`, `state_read` leert die Ziel-Sequenz.
- **Server:** Checkpoints und die Erkennung „full prompt re-processing“; `n_past--` bei vollem Treffer; Halbieren von `n_batch` nach einem Fehlschlag; `slot_prompt_similarity` (Standard 0.1).
- **Decode:** Rollback in `decode`; `balloc` überlebt den Speicher-Kontext.
- **Formate und Numerik:** ggml-Typ-IDs (F32 0, F16 1, Q8_0 8); q8_0-Rundung (`roundf`, `id = d ? 1/d : 0`) und Unterschiede des SIMD-Pfads; K-Shift für f16/quantisiertes K (dequantisieren → rotieren → neu quantisieren); RoPE-Modi NORM/NEOX.
- **Maske:** erste `seq_id` eines Tokens, ALiBi-Wert, `GGML_KQ_MASK_PAD`.

---

## Änderungen nach Review

- **Korrektheit des SWA-Cache:** neue Invariante I7 mit Bereinigung älterer Positionen in `apply_ubatch`; `prepare` sichert alle berührten Zellen (P-SWA-ATOM); Split-Fallback; reine SWA-Modelle laufen über einen einzelnen `kv_cache`.
- **Ausstehende Arbeit wird sichtbar:** Kopien zwischen Streams passieren sofort in `seq_cp`. Ein ausstehender K-Shift blockiert `init_batch` und `state_write` (neuer Vertrag V5). `get_can_shift` und die Caps (`cap_seq_add` getrennt von `cap_shift`) folgen llama.cpp; C-02 und C-09 sind je Variante korrigiert.
- **Atomarität von Composites:** Alle `seq_*` werden vorher geprüft. `state_read(partial_only)` kürzt das andere Kind im selben Aufruf, sodass H1/V4 immer gelten. Bei Fehlern werden beide Kinder geleert. `rollback_batch` meldet abgelehnte Sequenzen, `prompt_cache_reuse` behandelt den vollen Treffer und versucht vor dem Leeren einen Checkpoint (G-17).
- **Größen passend zum Board:** `kv_size_from_n_ctx` und die Aufteilung von G-01 in a/b/c (512 MiB = `n_ctx` 4096 insgesamt; das Zellbeispiel entspricht `n_ctx` 8192).
- **Robustere C-ABI:** Deskriptoren als Zeiger-Array, `struct_size` in allen Strukturen, Strides und Regeln für Out-Parameter; Pflicht- und Cap-gebundene Zeiger vollständig; `noexcept`-Host-Trampoline; klare UBatch-Lebensdauer über die Arena des `batch_allocr`; `free` mit Größe; `buffer_kind` wird geprüft; Tests PL-15 und PL-16.
- **Plugins für neue Modellfamilien:** Hersteller-`layer_kind` und Architektur-Bindungen; der Host prüft die Caps vor `supports()`. Die Registry gibt `shared_ptr` heraus und liefert `unique_ptr`. Ein prozessweiter Bibliotheks-Cache sorgt dafür, dass der Entry nur einmal läuft. Ein verbindlicher Thread-Vertrag, Exportkontrolle per Version-Script und `babe_kv_add_plugin`, Loopback-Namen `babe.loopback.*` mit gemeinsamer `state_format_id`.
- **State und Host-Anbindung:** Länge und CRC stehen im Trailer (Streaming ohne Puffer), dazu `state_size`. Eine neue C-Fassade `babe_kv_host.h` für Python und die spätere Engine. `init_ubatches` ist intern statt öffentlich.
- **Umfang und Plan geschärft:** feste Schnittlinie v0.1/v0.2 (Fuzzing, `abidiff`, `allow_unload`, Session-Dateien, Crosscheck mit Modellen und `babe-kv-sim` kommen später). Das Testkit ist ein eigener Meilenstein, und die Tests jedes Meilensteins passen zu dem, was bis dahin gebaut ist (`state_digest` vor M7). gcc 12 ist das Minimum in der CI-Matrix, der Crosscheck läuft nur lokal, und die NaN-Gift- und q8_0-Spezifikation sind präzisiert.
