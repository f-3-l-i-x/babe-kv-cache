# Plan: babe-kv-cache

This is a plan, not code. It contains declarations and struct layouts, but no function bodies. The text is in English, as are the identifiers.

Throughout the document, **(tbv)** stands for **"(from llama.cpp, to be verified)"**. It refers to knowledge about llama.cpp internals that is not on the Miro board (board state: commit 32da68d).

The plan merges three drafts and takes two reviews into account:
- **Fidelity draft:** mapping onto llama.cpp and class structure.
- **Plugin draft:** ABI rules, capabilities, loopback and lifetime.
- **Test draft:** contracts, test kit, property tests, composite base and zeroing of buffers.

### Decisions

| Topic | Decision | Rationale |
|---|---|---|
| Namespace, prefix | `babe::kv`, C prefix `babe_kv_`, headers under `include/babe_kv/` | unambiguous and matching the repo name |
| Style | snake_case types as in llama.cpp (`memory_i`, `kv_cells`, `kv_cache`) | The 1:1 mapping onto the source code makes it easier to check against llama.cpp. |
| Language standard | C++20 without extensions, C11 for the C headers. Minimum is **gcc 12** and clang 18. | Reasons: `std::span` and `_Float16` as the fp16 oracle. M0 checks the local gcc version. |
| Errors | **C++:** exceptions on construction, control operations and contract violation. The hot path (`apply`, `cpy_*`, `get_*`, mask) is `noexcept`; `cpy_*` returns `[[nodiscard]] bool`. **C ABI:** status codes plus an optional caller-provided `babe_kv_error` buffer (`NULL` is allowed). | The compiler enforces the hot path. The ownership question for error texts disappears. |
| Who splits | The memory implementation chooses the split strategy in `init_batch`, as in llama.cpp. Composites pass the same ubatches to their children via the internal `detail::composable_i::init_ubatches`. In the ABI, the plugin calls split callbacks of the host. The ubatches live in an arena of the `batch_allocr`. | Fidelity to llama.cpp, and there is a clear lifetime (see 4.4). |
| `kv_size` | `kv_size` always counts **cells per stream**; the total is `kv_size × n_stream`. Conversion via `policies::kv_size_from_n_ctx(n_ctx, n_seq_max, unified)`: for unified `n_ctx`, otherwise `n_ctx / n_seq_max` **(tbv: `n_ctx_seq`)**. | Unambiguous. The 512 MiB on the board correspond to `n_ctx = 4096` in total. The cell example on the board (cells up to 4095 per slot) corresponds to `n_ctx = 8192` and gets its own golden test (G-01c). |
| `n_kv` padding | Policy `n_kv_pad`, default value **1** (exactly as on the board). 256 as in llama.cpp **(tbv)** is configurable. | A test shows that both values produce the same result. |
| V layout | Default is rows (`v_trans = false`). `v_trans = true` is allowed, but not together with q8_0. | This makes q8_0 work for V without the flash-attention condition. |
| `find_slot` | Non-contiguous slots are allowed (index list). The policy `require_contiguous` serves fidelity tests. | Without a graph this costs nothing. Newer llama.cpp behaves the same way **(tbv)**. |
| SWA: old cells | Cells outside the window are reused lazily in `find_slot`. `apply_ubatch` then removes older positions of the sequence (invariant I7) **(tbv)**. | Same behavior as llama.cpp, and no holes arise. |
| Copies between streams | `seq_cp` copies **immediately** via `memcpy`. There is no deferred `sc_info`. | Without a graph there is no reason to defer; stale data is thereby ruled out. |
| Pending K-shift | Contract V5: while a shift is pending, `init_batch` returns `failed_prepare` and `state_write` throws `error(pending_update)`. This holds until `init_update().apply()`. | Otherwise the attention silently computes wrong results. |
| `get_can_shift` | Values as in llama.cpp **(tbv)**: `kv` = RoPE present and `n_pos_per_token == 1`; `kv_iswa` = `base.size == swa.size` (only with `swa_full`); `recurrent` = `true` (`init_update` returns `no_update`); `hybrid` = value of the attention child. | Fidelity to llama.cpp |
| Recurrent `seq_cp` | The metadata is shared, as in llama.cpp. The library performs the physical copy-on-write copy and the zeroing in `apply()` via `memcpy`. | The engine does not need an `s_copy` gather. |
| Hybrid `seq_rm(0,9,-1)` | As in llama.cpp: the recurrent part refuses. The result is `false`, the state remains unchanged. | A recurrence cannot be computed backwards. The board statement applies only to the attention part (see question 3). |
| Atomicity | Contracts V1–V3. Composites check **all** `seq_*` beforehand on all children and only then execute. | No half-modified state is left behind. |
| Checkpoints | `state_read(seq, state_partial_only)` is **atomic** for composites: the other child is truncated in the same call. `checkpoint_store` calls only this operation. | H1 and V4 hold after every public operation. |
| `seq_keep` | As in llama.cpp, it acts only on the stream of `s` **(tbv)**. Both modes are tested. | Fidelity. With unified the result is identical. |
| `seq_add`/`seq_div` on shared cells | Rejected with `error(unsupported)` before anything is changed. | llama.cpp would shift the positions of all owners **(tbv)**; that is surprising semantics. |
| Plugin selection | Order: (1) explicit override `params.impl`, only within the same memory class; (2) architecture or layer-kind binding of a plugin; (3) built-in default. The host checks the caps **before** `supports()`. There is no scoring. | The model decides. New model families get their memory via plugin (board rationale). |
| Registry | `memory_registry::with_builtins()` returns `std::unique_ptr`. Factories are stored and handed out as `shared_ptr<const memory_factory>`. There are no static initializers. | Thread-safe and testable. |
| `dlclose` | In v0.1 nothing is ever unloaded. `allow_unload` comes in v0.2; the ABI fields are reserved. | Problems with `thread_local` and `atexit` in plugins |
| Multiple implementations per `.so` | yes, as an **array of pointers** | safe against growing descriptors |
| GPU later | `buffer_kind` in `babe_kv_tensor_view` is reserved. A v1 host rejects `!= 0`. | avoids a major break |
| `max_seq` | 256 (`LLAMA_MAX_SEQ` **(tbv)**). The bitset is internal; the ABI exposes the limit via `n_seq_idx`. | |
| Reserved, not supported in v0.1 | M-RoPE (`n_pos > 1`), the cell field `ext`, layer sharing (Gemma3n), defrag: fields in struct, state and ABI are reserved. In v0.1 there is `unsupported` or a no-op, respectively. | limits scope without a later format break |
| Test framework | GoogleTest: first `find_package`, otherwise FetchContent with a pinned version and `FETCHCONTENT_TRY_FIND_PACKAGE_MODE`. Offline fallback via `FETCHCONTENT_SOURCE_DIR_GOOGLETEST`. | `TEST_P`/`TYPED_TEST` for the conformance suite |
| Scope v0.1 | Fixed scope cut (section 15). Fuzzing, `abidiff`, `allow_unload`, session files, crosscheck against models, `babe-kv-sim` and hard coverage thresholds come in v0.2. | "for now" means: first get the four variants and plugins solid |

---

## 1. Goal and scope

**Included in v0.1**
1. A standalone C++20 library `babe_kv` without llama.cpp and without GGML. It replicates the memory subsystem of llama.cpp: `llama_memory_i`, `llama_memory_context_i`, `llama_kv_cells`, `llama_kv_cache`, `_iswa`, `llama_memory_recurrent`, `llama_memory_hybrid` and `llama_batch_allocr`.
2. Its own tensor storage with f32, f16 and q8_0. The formats are bit-identical to ggml **(tbv)**.
3. All four variants: `kv`, `kv_iswa`, `recurrent`, `hybrid`.
4. **Level 1:** The architecture (`model_memory_spec`) selects the implementation. **Level 2:** The operator sets policies (`memory_params`).
5. **Plugins:** a built-in registry plus `.so` files via `dlopen` with a stable C ABI v1, along with an SDK (header and CMake function).
6. A narrow **host C facade** (`babe_kv_host.h`). Python tests use it, and later the engine as well (e.g. via cgo).
7. **Decoupling from the model,** as the TODO in the llama.cpp header demands: The library receives layer dimensions, not a model object.
8. **Engine-adjacent helpers** in a separate library `babe_kv_policies`: prompt cache reuse, context shift, checkpoints, rollback and conversion of `n_ctx`.

**Not included**
- Model graph, GGUF loader, tokenizer, sampler, server.
- Matmul or attention kernels in the core.
- GPU buffers.
- Compatibility with the file format of llama.cpp sessions.
- Platforms other than Linux. `dlopen` sits behind a `dyn_lib` abstraction.
- Thread safety of a single instance: A memory instance is serialized externally. Different instances may run in parallel. Registry and loader are thread-safe.
- Only in v0.2: session files, fuzzing, `abidiff`, `allow_unload`, crosscheck against GGUF models, `babe-kv-sim`, defrag, M-RoPE.

**Decision on the reference attention:** Yes, but separate from the core. The library `babe_kv_ref` contains:
- a naive f32 attention with GQA,
- RoPE (NORM/NEOX) for the K-shift,
- three toy models as oracles: `toy_transformer`, `toy_recurrent`, `toy_hybrid`.

Rationale:
- The core message of the board is: The cache makes token 1000 as cheap as token 1, with the same result. This can only be checked with real computation: incremental computation with the cache must produce the same result as a full recomputation.
- Without computation, you only test the bookkeeping.
- `babe_kv_ref` is installed optionally (`BABE_KV_INSTALL_REF`).

---

## 2. Architecture overview

```mermaid
flowchart TD
  subgraph Engine["Engine (later) / engine_sim (tests)"]
    SLOT[Slot selection, common prefix, n_batch rounds]
    GRAPH[Model computation: QKV, RoPE, Attention]
  end
  subgraph L1["Level 1: fixed interface, architecture decides"]
    SPEC[model_memory_spec.classify]
    REG[memory_registry.select / create]
    MI[[memory_i / memory_context_i]]
    KV[kv_cache]
    ISWA[kv_cache_iswa = composite base + swa]
    REC[memory_recurrent]
    HYB[memory_hybrid = composite attn + recr]
  end
  subgraph L2["Level 2: policies, operator configures"]
    MP[memory_params: dtype, unified, v_trans, swa_full, n_kv_pad, impl override, options]
    POL[babe_kv_policies: prompt_cache_reuse, context_shift, checkpoint_store, rollback_batch]
  end
  subgraph PLUG["Plugins"]
    LDR[plugin_loader dlopen + process cache]
    CABI[cabi_memory adapter]
    SO[(.so with babe_kv_plugin_entry_v1)]
  end
  CFAC[babe_kv_host.h C facade] --> MI
  SLOT --> POL --> MI
  GRAPH -->|cpy_k, get_k, set_input_kq_mask, get_r/get_s| MI
  SPEC --> REG
  MP --> REG
  REG -->|attn_full, possibly SWA only| KV
  REG -->|attn_full and attn_swa| ISWA
  REG -->|recurrent only| REC
  REG -->|attn and recurrent| HYB
  REG -.->|arch/layer-kind binding or impl override, caps + supports ok| CABI
  LDR --> SO --> CABI
  KV & ISWA & REC & HYB & CABI --> MI
```

**Mapping llama.cpp → babe_kv** (maintained as a table in `docs/llama-mapping.md` with a commit reference):

| llama.cpp | babe_kv |
|---|---|
| `llama_memory_i`, `llama_memory_context_i`, `llama_memory_status` **(tbv)** | `memory_i`, `memory_context_i`, `memory_status` |
| `llama_kv_cells` | `kv_cells` |
| `llama_kv_cache`, `slot_info`, `llama_kv_cache_context` **(tbv)** | `kv_cache`, `kv_cache::slot_info`, `kv_cache_context` |
| `llama_kv_cache_iswa`, `llama_memory_recurrent`, `llama_memory_hybrid` | `kv_cache_iswa`, `memory_recurrent`, `memory_hybrid` |
| `llama_batch`, `llama_ubatch`, `llama_batch_allocr` **(tbv)** | `batch_view`, `ubatch`, `batch_allocr` |
| `llama_hparams` (layer part), `llama_cparams` (memory part) | `model_memory_spec`, `memory_params` |
| `llama_model::create_memory` **(tbv)** | `memory_registry::create` |
| `ggml_set_rows` in `cpy_k/cpy_v` **(tbv)** | `ops::set_rows` |
| K-shift graph with `ggml_rope_ext` **(tbv)** | `shift_fn` (engine callback), reference in `babe_kv_ref` |
| `llama_io_write_i/read_i` **(tbv)**, `LLAMA_STATE_SEQ_FLAGS_*PARTIAL_ONLY` **(tbv)** | `io_write_i/io_read_i`, `state_partial_only` |

---

## 3. Directory structure

```
babe-kv-cache/
├── CMakeLists.txt  CMakePresets.json  LICENSE  NOTICE  README.md  .clang-format  .clang-tidy
├── cmake/                 Warnings.cmake Sanitizers.cmake Coverage.cmake babe_kvConfig.cmake.in
│                          BabeKvPlugin.cmake (babe_kv_add_plugin) plugin.version.map
├── include/babe_kv/
│   ├── c/babe_kv_types.h      # C11: base types, status, dtype, tensor_view, error
│   ├── c/babe_kv_plugin.h     # C11: plugin ABI v1 (descriptor, vtables, entry)
│   ├── c/babe_kv_host.h       # C11: host facade (registry, create, decode, seq_*, state_*)
│   ├── types.hpp  error.hpp  dtype.hpp  fp16.hpp  q8_0.hpp  allocator.hpp  buffer.hpp  tensor.hpp  ops.hpp
│   ├── model_spec.hpp  params.hpp  batch.hpp  batch_allocr.hpp  io.hpp
│   ├── memory.hpp             # memory_i, memory_context_i, attn_context_i, recr_context_i, shift_fn
│   ├── kv_cells.hpp  kv_cache.hpp  composite_memory.hpp  kv_cache_iswa.hpp
│   ├── memory_recurrent.hpp  memory_hybrid.hpp
│   ├── registry.hpp  plugin_loader.hpp  plugin_sdk.hpp   # SDK: header-only
│   └── detail/composable.hpp  # internal interface (init_ubatches, check_seq_op)
├── src/  core/ batch/ kv/ iswa/ recurrent/ hybrid/ composite/ state/ registry/ cfacade/
│         plugin/ (dyn_lib_posix, lib_cache, cabi_memory, cabi_mctx, host_trampolines)
├── policies/  include/babe_kv/policies/*.hpp  src/   # prompt_cache, context_shift, checkpoint_store, rollback, chunking, sizing
├── ref/       include/babe_kv_ref/{attention,rope,toy_transformer,toy_recurrent,toy_hybrid}.hpp  src/
├── testkit/   shadow_model, op_generator, shrinker, engine_sim, poison_allocator, board_fixture
├── plugins/
│   ├── loopback/          # all 4 builtins via plugin_sdk.hpp as .so, names babe.loopback.*
│   ├── c_minimal_kv/      # pure C11: simple ring KV (attn_full, unified, f32)
│   └── bad/               # abi_major_2.c, no_entry.c, null_vtbl.c, caps_mismatch.c, throws.cpp,
│                          # undefined_sym.c, frozen_v1_0/, future_v1_1/, host_cb_throws.cpp
├── tools/     babe-kv-inspect (plugin/state dump), babe-kv-conformance (<plugin.so>)
├── tests/     unit/ golden/ property/ conformance/ plugin/ state/ numeric/ python/ crosscheck/ data/
├── examples/  running_example.cpp   plugin_example/ (separate CMake project, find_package(babe_kv))
├── docs/      design.md llama-mapping.md abi.md state-format.md semantics.md policies.md
└── .github/workflows/ ci.yml nightly.yml
```

---

## 4. Core types

### 4.1 Base types, dtype, f16, q8_0

```cpp
namespace babe::kv {
using pos_t = int32_t; using seq_id_t = int32_t;
inline constexpr int32_t max_seq = 256;                   // LLAMA_MAX_SEQ (tbv)

enum class errc : int32_t { ok, invalid_arg, invalid_batch, no_slot, unsupported, refused,
                            pending_update, state_format, state_mismatch, io, oom, abi, internal };
class error : public std::runtime_error { public: error(errc, std::string msg); errc code() const; };

enum class dtype : uint32_t { f32 = 0, f16 = 1, q8_0 = 8 };   // same IDs as ggml_type (tbv)
struct dtype_traits { const char* name; uint32_t block_elems; uint32_t block_bytes; bool quantized; };
const dtype_traits& traits(dtype);
size_t row_bytes(dtype, int64_t n_elems);                    // q8_0: n % 32 == 0, otherwise error

uint16_t fp32_to_fp16(float);       // IEEE binary16, round-to-nearest-even, overflow -> inf, NaN stays NaN
float    fp16_to_fp32(uint16_t);
struct block_q8_0 { uint16_t d; int8_t qs[32]; };            // QK8_0 = 32 (tbv)
static_assert(sizeof(block_q8_0) == 34);
// exactly like quantize_row_q8_0_ref (tbv): amax in f32; d = amax/127; id = d ? 1/d : 0;
// qs[j] = roundf(x[j]*id) (rounding away from 0); fp32_to_fp16(d) is stored
void quantize_row_q8_0  (const float* x, block_q8_0* y, int64_t n);
void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t n);
void from_f32(dtype, const float* src, void* dst, int64_t n);
void to_f32  (dtype, const void* src, float* dst, int64_t n);
}
```

### 4.2 Memory, tensor, views

```cpp
class allocator_i { public: virtual ~allocator_i();
  virtual void* allocate(size_t bytes, size_t align) = 0;
  virtual void  release(void*, size_t bytes) = 0;
  virtual bool  returns_zeroed() const = 0;           // true -> buffer skips the memset
  virtual void  discard(void*, size_t bytes);         // default memset 0; mmap: madvise(MADV_DONTNEED)
};
allocator_i& default_allocator();      // 64-byte aligned, zeroed (calloc-like)
allocator_i& lazy_mmap_allocator();    // mmap MAP_NORESERVE, returns_zeroed = true: large caches without RSS cost

class buffer { public: buffer(size_t bytes, allocator_i&); std::byte* data(); size_t size() const; void zero(); };

struct tensor_view {                   // non-owning, ggml convention: ne[0] innermost, nb = byte strides
  void* data; dtype type; std::array<int64_t,4> ne; std::array<size_t,4> nb;
  bool is_contiguous() const;
};
class tensor { public:
  tensor(std::string name, dtype, std::array<int64_t,4> ne, buffer&, size_t offset);
  tensor_view view() const; tensor_view stream(uint32_t s) const; const std::string& name() const; size_t bytes() const; };

namespace ops {                        // pure data movement plus type conversion, all noexcept
  void set_rows (tensor_view dst, const tensor_view& src /*f32|f16*/, std::span<const uint32_t> dst_rows) noexcept;  // = ggml_set_rows
  void set_cols (tensor_view dst_vtrans, const tensor_view& src, std::span<const uint32_t> dst_cells) noexcept;      // transposed V
  void get_rows_f32(const tensor_view& src, std::span<const uint32_t> rows, float* dst) noexcept;
  void copy_stream(tensor_view dst, const tensor_view& src) noexcept;                                                // copy between streams
}
```

- **Zeroing:** All cache buffers are zeroed on creation. Reason: Masked cells have weight 0, and `0·NaN = NaN`. With `returns_zeroed()` the `memset` is skipped. `clear(true)` calls `discard`.
- **Layout per layer** (board):
  - K: `[n_embd_k_gqa, kv_size, n_stream]`.
  - V: same shape, but with `v_trans` it is `[kv_size, n_embd_v_gqa, n_stream]` **(tbv)**.
  - Everything is allocated once in the constructor; nothing grows afterwards.

### 4.3 Layer description of the architecture (Level 1)

```cpp
enum class layer_kind : uint32_t { none = 0, attn_full = 1, attn_swa = 2, recurrent = 3,
                                   vendor_begin = 0x10000 };   // >= vendor_begin: only via plugin binding
enum class swa_type   : uint32_t { none = 0, standard = 1, chunked = 2, symmetric = 3 };   // (tbv)
enum class memory_kind: uint32_t { attention, attention_swa, recurrent, hybrid, custom };
struct rope_spec { int32_t n_rot; int32_t mode; /*0 NORM, 2 NEOX (tbv)*/ float freq_base, freq_scale; };

struct layer_spec {
  layer_kind kind = layer_kind::attn_full;
  uint32_t n_head_kv = 0, head_dim_k = 0, head_dim_v = 0;   // n_embd_k_gqa = n_head_kv * head_dim_k
  uint32_t n_embd_r = 0, n_embd_s = 0;                      // recurrent: conv and SSM state per sequence (flat)
  int32_t  kv_reuse_from = -1;                              // reserved (Gemma3n (tbv)); v0.1: != -1 -> unsupported
};
struct model_memory_spec {
  std::string arch;                                         // info and key for plugin bindings
  std::vector<layer_spec> layers;
  swa_type swa = swa_type::none; uint32_t n_swa = 0;        // global like llama_hparams (tbv)
  uint32_t n_pos_per_token = 1;                             // v0.1: only 1 (M-RoPE reserved)
  bool causal = true; bool alibi = false;
  std::optional<rope_spec> rope;                            // required for K-shift
  memory_kind classify() const;
  uint32_t n_embd_k_gqa(int32_t il) const; uint32_t n_embd_v_gqa(int32_t il) const;
  uint64_t fingerprint() const;     // FNV-1a over all fields, for state compatibility
  uint64_t estimate_bytes(const struct memory_params&) const;   // without allocation
  static model_memory_spec transformer(uint32_t n_layer, uint32_t n_head_kv, uint32_t head_dim);
};
```

`classify()` applies the rules from top to bottom:
1. A layer kind `≥ vendor_begin` → `custom`.
2. Attention and recurrent layers mixed → `hybrid`.
3. Only recurrent layers → `recurrent`.
4. `attn_full` **and** `attn_swa` mixed → `attention_swa`.
5. Otherwise → `attention`. This also applies when **all** attention layers are SWA: In that case there is a single `kv_cache` with an SWA mask instead of an iSWA with an empty base child. llama.cpp may use iSWA with an empty base child here; the behavior would be equivalent **(tbv)**.

### 4.4 Batch and UBatch

```cpp
struct batch_view {                    // input from the engine; the cache does not need token IDs
  uint32_t n_tokens;
  const pos_t* pos = nullptr;          // nullptr -> starting at seq_pos_max(seq)+1
  const int32_t* n_seq_id = nullptr;   // nullptr -> 1
  const seq_id_t* const* seq_id = nullptr;  // nullptr -> sequence 0
  const int8_t* output = nullptr;      // nullptr -> last token only (or all with output_all)
};
struct ubatch {                        // == llama_ubatch (tbv); storage in the arena of the batch_allocr
  uint32_t n_tokens = 0, n_seq_tokens = 0, n_seqs = 0, n_seqs_unq = 0; bool equal_seqs = false;
  std::span<const pos_t> pos;
  std::span<const int32_t> n_seq_id;
  std::span<const seq_id_t* const> seq_id;
  std::span<const seq_id_t> seq_id_unq;
  std::span<const int32_t> seq_idx;    // length n_seq_idx (= max_seq): seq -> index in seq_id_unq, otherwise -1
  std::span<const int8_t>  output;
  std::span<const uint32_t> batch_idx; // back-mapping to the index in the batch_view
};
class batch_allocr {                   // == llama_batch_allocr (tbv)
public:
  void init(const batch_view&, const class memory_i* mem, uint32_t n_seq_max, bool output_all);  // throws error(invalid_batch)
  uint32_t n_tokens() const; uint32_t n_outputs() const; uint32_t n_used() const;
  pos_t seq_pos_min(seq_id_t) const; pos_t seq_pos_max(seq_id_t) const;   // within the batch
  void   split_reset();
  ubatch split_simple(uint32_t n_ubatch);                   // input order
  ubatch split_equal (uint32_t n_ubatch, bool sequential);  // same number of tokens per sequence
  ubatch split_seq   (uint32_t n_ubatch);                   // one sequence per UBatch
  ubatch ubatch_reserve(uint32_t n_seq_tokens, uint32_t n_seqs);
};
std::vector<uint32_t> chunk_sizes(uint32_t n, uint32_t chunk);   // engine helper: 5000/2048 -> 2048,2048,904
```

**Lifetime:**
- All UBatches live in an arena owned by the `batch_allocr`.
- They remain valid until the next `init()` or until the `batch_allocr` is destroyed. `split_reset` does not invalidate them.
- Contract: The `batch_allocr` outlives every context created from it. This is also how it works in `llama_context::decode` **(tbv)**.

**Shape per split type** **(tbv)**:

| Split | Shape |
|---|---|
| `split_simple` | `equal_seqs = false`, `n_seq_tokens = 1`, `n_seqs = n_tokens` |
| `split_equal` / `split_seq` | `equal_seqs = true`, rectangular `n_tokens = n_seq_tokens × n_seqs` |

`memory_recurrent` and the recurrent part of hybrid reject UBatches with `equal_seqs == false` with `failed_prepare`.

**Validation in `init`** **(tbv: rules as in `llama_batch_allocr::init`)**:
- `seq_id` lies in `[0, n_seq_max)`.
- Positions per sequence are strictly increasing without gaps.
- The first position of a sequence is `mem->seq_pos_max(s) + 1`.
- For non-unified, all sequences of a token belong to the same stream.
- `n_pos_per_token > 1` is rejected.

An empty return value (`n_tokens == 0`) means: There is nothing left to split.

---

## 5. Interface `memory_i` and `memory_context_i`

```cpp
namespace babe::kv {
enum class memory_status { success, no_update, failed_prepare /* "failed to find a memory slot" */, failed_compute };
enum state_flags : uint32_t { state_all = 0, state_partial_only = 1 };   // SWA or recurrent part, respectively (tbv)
enum capability : uint64_t { cap_attn_full = 1, cap_attn_swa = 2, cap_recurrent = 4, cap_seq_cp = 8,
  cap_shift = 16 /* K-shift/context shift via init_update */, cap_partial_seq_rm = 32, cap_state_io = 64,
  cap_unified = 128, cap_multi_stream = 256, cap_f16 = 512, cap_q8_0 = 1024,
  cap_seq_add = 2048 /* seq_add/seq_div (metadata) */, cap_composable = 4096 /* init_ubatches */ };
struct mask_flags { bool causal = true; bool alibi = false; };

struct memory_info { std::string name, version, origin /*"builtin" | path*/, state_format_id; memory_kind kind;
                     uint64_t caps; uint32_t n_stream; bool unified; swa_type swa; uint32_t n_swa; };
struct memory_breakdown { size_t k_bytes, v_bytes, r_bytes, s_bytes; std::vector<size_t> per_layer;
                          uint32_t cells_used, cells_total; std::vector<uint32_t> head_per_stream; };

class io_write_i { public: virtual ~io_write_i(); virtual void write(const void*, size_t) = 0; virtual size_t n_bytes() const = 0; };
class io_read_i  { public: virtual ~io_read_i();  virtual void read_to(void*, size_t) = 0;     virtual size_t n_bytes() const = 0; };
// Implementations: buffer_writer, buffer_reader, file_writer, file_reader, counting_writer (io.hpp)

// K-shift: the engine (or ref::rope_shift_rows) rotates the K rows of a stream by delta[cell] (0 = unchanged).
// k_rows has the dtype type_k; for f16/q8_0: dequantize -> rotate -> requantize (tbv).
using shift_fn = std::function<void(int32_t il, uint32_t stream, tensor_view k_rows /*all kv_size cells*/,
                                    std::span<const pos_t> delta, const rope_spec&)>;

class attn_context_i {                 // attention view of the current ubatch; il = global layer index
public:
  virtual ~attn_context_i();
  virtual bool     has_layer(int32_t il) const noexcept = 0;
  virtual uint32_t n_stream() const noexcept = 0;
  virtual std::span<const uint32_t> stream_tokens(uint32_t s) const noexcept = 0;  // ubatch token indices in stream s
  virtual std::span<const uint32_t> slot_indices(uint32_t s) const noexcept = 0;   // target cells
  virtual uint32_t get_n_kv(int32_t il) const noexcept = 0;                         // visible cells [0, n_kv), padded
  [[nodiscard]] virtual bool cpy_k(int32_t il, const tensor_view& k_cur) noexcept = 0;  // f32|f16, ne={n_embd_k_gqa, n_tokens}
  [[nodiscard]] virtual bool cpy_v(int32_t il, const tensor_view& v_cur) noexcept = 0;
  virtual tensor_view get_k(int32_t il, uint32_t s) const noexcept = 0;   // ne={head_dim_k, n_head_kv, n_kv, 1}; data==nullptr on error
  virtual tensor_view get_v(int32_t il, uint32_t s) const noexcept = 0;   // rows or transposed
  [[nodiscard]] virtual bool set_input_kq_mask(int32_t il, uint32_t s, float* dst,
                                 size_t row_stride /*in elements*/, mask_flags) const noexcept = 0;
                                 // [n_tokens_in_stream][n_kv], 0 or -INFINITY
};
class recr_context_i {
public:
  virtual ~recr_context_i();
  virtual bool        has_layer(int32_t il) const noexcept = 0;
  virtual uint32_t    n_seqs() const noexcept = 0;              // = ubatch.n_seqs_unq
  virtual int32_t     cell(uint32_t i_seq) const noexcept = 0;  // row in the state tensor for sequence i of the ubatch
  virtual tensor_view get_r(int32_t il) const noexcept = 0;     // [n_embd_r, mem_size], writable (in-place)
  virtual tensor_view get_s(int32_t il) const noexcept = 0;     // [n_embd_s, mem_size]
  virtual int32_t     s_copy(uint32_t i_seq) const noexcept = 0; // diagnostics: source of the CoW copy, -1 = zeroed
};

class memory_context_i {
public:
  virtual ~memory_context_i();
  virtual memory_status get_status() const = 0;
  [[nodiscard]] virtual bool apply() noexcept = 0;   // occupies the cells of the current ubatch (+ CoW/zeroing or shift, respectively)
  virtual bool next() = 0;                           // false = end
  virtual const ubatch& get_ubatch() const = 0;
  virtual attn_context_i* attn() { return nullptr; }
  virtual recr_context_i* recr() { return nullptr; }
};
using memory_context_ptr = std::unique_ptr<memory_context_i>;

class memory_i {
public:
  virtual ~memory_i();
  virtual const memory_info& info() const = 0;
  // Batch (board step 2). Two phases: init_* simulates (no mutation), apply() writes.
  // n_ubatch > params.n_ubatch -> error(invalid_arg); pending shift -> failed_prepare (V5)
  virtual memory_context_ptr init_batch(batch_allocr&, uint32_t n_ubatch, bool embd_all) = 0;
  virtual memory_context_ptr init_full() = 0;                                 // worst-case reservation
  virtual memory_context_ptr init_update(const shift_fn*, bool optimize) = 0; // K-shift only; optimize (defrag) = no-op
  virtual bool get_can_shift() const = 0;
  // Sequences (llama semantics: seq<0 all; p0<0 -> 0; p1<0 -> inf; range [p0, p1))
  virtual void  clear(bool data) = 0;
  virtual bool  can_seq_rm(seq_id_t, pos_t p0, pos_t p1) const = 0;  // dry run; == seq_rm result
  virtual bool  seq_rm  (seq_id_t, pos_t p0, pos_t p1) = 0;          // false => state unchanged
  virtual void  seq_cp  (seq_id_t src, seq_id_t dst, pos_t p0, pos_t p1) = 0;   // error: throws, state unchanged
  virtual void  seq_keep(seq_id_t) = 0;
  virtual void  seq_add (seq_id_t, pos_t p0, pos_t p1, pos_t shift) = 0;        // without cap_seq_add: error(unsupported)
  virtual void  seq_div (seq_id_t, pos_t p0, pos_t p1, int d) = 0;
  virtual pos_t seq_pos_min(seq_id_t) const = 0;                      // -1 if empty
  virtual pos_t seq_pos_max(seq_id_t) const = 0;
  // State
  virtual size_t state_size (seq_id_t seq = -1, uint32_t flags = state_all) const = 0;   // default: counting_writer
  virtual void   state_write(io_write_i&, seq_id_t seq = -1, uint32_t flags = state_all) const = 0; // pending shift: error(pending_update)
  virtual void   state_read (io_read_i&,  seq_id_t seq = -1, uint32_t flags = state_all) = 0;
                 // first clears the target sequence; error: throws, target seq empty (in all children)
  // Diagnostics (babe extension)
  virtual uint64_t         state_digest() const = 0;  // hash over metadata, heads, tensor bytes; for V1/V2 before M7
  virtual memory_breakdown get_breakdown() const = 0;
  virtual void check_invariants() const = 0;          // throws error(internal) with a description
  virtual void dump(std::ostream&) const = 0;
};

namespace detail {                     // internal: builtins and cabi_memory (with cap_composable)
  struct seq_op { enum kind_t { cp, keep, add, div } kind; seq_id_t seq, dst; pos_t p0, p1; int32_t arg; };
  class composable_i {
  public:
    virtual ~composable_i();
    virtual memory_context_ptr init_ubatches(std::span<const ubatch>) = 0;  // debug build: ubatches are validated
    virtual errc check_seq_op(const seq_op&) const = 0;                     // dry run for composite atomicity
  };
}
}
```

`init_ubatches` is deliberately **not** public, so that the engine cannot bypass the validation in `batch_allocr`.

**Contracts that are checked in every test and in the conformance suite**

| Contract | Content |
|---|---|
| V1 | `init_batch`/`init_ubatches` change nothing. On `failed_prepare`, `state_digest` is the same before and after; from M7 on, `state_write` is additionally byte-identical. |
| V2 | `seq_rm == false` ⇒ the state is unchanged. The same applies to every `seq_*` that throws. |
| V3 | `can_seq_rm(a) == seq_rm(a)` for every state. |
| V4 | After every public operation, `check_invariants()` does not throw. For hybrid, this includes H1. |
| V5 | If a `seq_add`/`seq_div` has left a K-shift pending, `init_batch` returns `failed_prepare` and `state_write` throws `pending_update` until `init_update(fn).apply()` has run. There are no silent miscalculations. |
| L1 | Views are valid until the next mutating call: `apply`, `seq_*`, `clear`, `state_read`, `init_update().apply()`. |
| L2 | A context must outlive neither its `memory_i` nor its `batch_allocr`. In the debug build this is checked via a generation counter. |

**Rollback after a compute error in the middle of a batch:** `policies::rollback_batch(mem, balloc)` calls `seq_rm(s, balloc.seq_pos_min(s), -1)` for every sequence `s` in the batch, just like `llama_context::decode` **(tbv)**. Return value: `std::vector<seq_id_t> failed`. For `recurrent`/`hybrid`, the call is a partial overlap and is rejected, and the state has already been written in-place. For these sequences the engine must call `seq_rm(s,-1,-1)` or load a checkpoint. This is documented in `policies.md` and tested in P-REC.

---

## 6. Standard KV cache (`kv`)

### 6.1 `kv_cells` (metadata, one instance per stream; board section 3)

```cpp
class kv_cells {
public:
  void resize(uint32_t n); void reset(); void reset_shift();
  uint32_t size() const; uint32_t get_used() const; uint32_t used_max_p1() const;
  bool  is_empty(uint32_t i) const;
  pos_t pos_get(uint32_t i) const; void pos_set(uint32_t i, pos_t);
  bool  pos_in(uint32_t i, pos_t p0, pos_t p1) const;         // [p0, p1)
  bool  pos_add(uint32_t i, pos_t d);                          // accumulates shift; true => pos<0, cell cleared (tbv)
  void  pos_div(uint32_t i, int d);
  pos_t get_shift(uint32_t i) const; bool get_has_shift() const;
  bool  seq_has(uint32_t i, seq_id_t) const; int seq_count(uint32_t i) const; seq_id_t seq_get(uint32_t i) const; // only count==1
  void  seq_add(uint32_t i, seq_id_t);
  bool  seq_rm (uint32_t i, seq_id_t);                         // true => cell empty afterwards
  bool  seq_keep(uint32_t i, seq_id_t);
  void  rm(uint32_t i);
  pos_t seq_pos_min(seq_id_t) const; pos_t seq_pos_max(seq_id_t) const;   // O(log n)
  kv_cells cp(std::span<const uint32_t> idxs) const;           // snapshot for prepare/restore
  void     set(std::span<const uint32_t> idxs, const kv_cells&);
  kv_cells snapshot_all() const; void restore_all(const kv_cells&);   // for SWA reuse in prepare
  void check_invariants() const;
private:
  struct cell_ext { int32_t x = 0, y = 0; };                   // reserved (M-RoPE, board "ext" (tbv)); unused in v0.1
  std::vector<pos_t> pos_, shift_; std::vector<cell_ext> ext_; bool has_shift_ = false;
  std::vector<std::bitset<max_seq>> seq_;
  std::set<uint32_t> used_;                                    // -> used_max_p1
  std::array<std::map<pos_t,int>, max_seq> seq_pos_;           // pos -> count (tbv: like llama_kv_cells)
};
```

**Invariants of `kv_cells`:**
- **I1:** `pos == -1` ⇔ `seq` is empty.
- **I2:** `used` = number of occupied cells.
- **I3:** `seq_pos_[s]` = multiset of the positions of all cells that contain `s`.
- **I4:** `used_max_p1` is greater than every occupied index.
- **I5:** For non-unified, a sequence lives only in its own stream.
- **I6:** No (seq, pos) pair occurs twice.
- **I7** (only caches with `n_swa > 0`): If a cell with position `p` was reused for sequence `s`, then `s` afterwards no longer owns any cell with position `≤ p`. Reuse therefore creates no holes, and `seq_pos_min` increases monotonically.
  - Gaps caused by an explicit `seq_rm(s, p0, p1)` in the middle of a sequence, on the other hand, are allowed, as in llama.cpp **(tbv)**.

### 6.2 `kv_cache`

```cpp
class kv_cache final : public memory_i, public detail::composable_i {
public:
  struct slot_info {                                   // (tbv)
    uint32_t s0 = 0, s1 = 0;                           // sequence range in the ubatch
    std::vector<uint32_t> strm;                        // stream per sequence group
    std::vector<std::vector<uint32_t>> idxs;           // cell indices per stream, in token order
    bool empty() const; size_t size() const;
  };
  using layer_filter = std::function<bool(int32_t il)>;

  kv_cache(const model_memory_spec&, const memory_params&, layer_filter filter = {},
           uint32_t kv_size_override = 0, uint32_t n_swa = 0, swa_type = swa_type::none);
  // memory_i + composable_i ...
  // llama-like internals (public for contexts, composites, white-box tests)
  std::vector<slot_info> prepare(std::span<const ubatch>);          // simulate, then reset; empty = error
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

**Behavior, ordered by board section**

| Aspect | Specification |
|---|---|
| Streams (board 4) | `n_stream = unified ? 1 : n_seq_max`. `n_stream == 1 \|\| n_stream == n_seq_max` is enforced. `seq_to_stream[s] = unified ? 0 : s`. |
| `init_batch` **(tbv)** | 1. `n_ubatch > params.n_ubatch` → `error(invalid_arg)`; pending shift → `failed_prepare` (V5). 2. `split_reset`, then fetch all ubatches: with `split_simple` if `n_stream == 1`, otherwise with `split_equal(n_ubatch, true)`. 3. If `n_used < n_tokens`, `failed_prepare` follows. 4. `prepare`; if the result is empty, `failed_prepare` follows, otherwise a context. |
| `prepare` | For each ubatch: `find_slot`, save all affected cells, `apply_ubatch`. At the end, reset cells and heads in reverse order (V1) **(tbv)**. **All** touched cells are saved, including those cleared during the I7 cleanup. Simple implementation: as soon as a ubatch triggers SWA reuse, the whole stream is saved via `snapshot_all()`. |
| `find_slot` (board 5.1) | Starts at `v_heads[strm]`. Heuristic: if `head > used + 2·n_tokens`, the search starts at 0 **(tbv)**. The search runs as a ring. A cell is usable if it is empty or (with SWA) belongs to exactly one sequence and `is_masked_swa(pos_cell, seq_pos_max(seq)+1)` holds **(tbv)**. n cells are collected, also non-contiguous ones. `cont = true` or `require_contiguous` require a block. If there are not enough, `slot_info{}` is returned. Cells with `seq_count > 1` (shared prefix with unified) are reused when they are SWA-masked for **every** owner (verified against 32da68d; the earlier "known limitation" does not exist, see `semantics.md` S-27). |
| `apply_ubatch` (board 5.2) | 1. First evict an occupied cell (SWA reuse) and remember `seq_pos_max_rm[s]`. 2. Set `pos` and add `seq`. 3. Cleanup for I7: `seq_rm(s, seq_pos_min(s), seq_pos_max_rm[s]+1)` for every affected sequence **(tbv)**. 4. `v_heads[strm] = idxs.back() + 1` **(tbv)**. |
| `cpy_k`/`cpy_v` (board 5.3) | `ops::set_rows` on `slot_indices`, with conversion from f32/f16 to `type_k`. With `v_trans`, element-wise via `set_cols`. Returns `false` on wrong layer, wrong shape or wrong dtype. |
| `get_k`/`get_v` (board 5.4) | View onto the cells `[0, n_kv)` of the stream, `ne = {head_dim, n_head_kv, n_kv, 1}`. `n_kv = min(size, max(n_kv_pad, round_up(used_max_p1, n_kv_pad)))` **(tbv)**. For ubatches spanning multiple streams, `n_kv` is the maximum over the involved streams. |
| Mask (board 5.5, 8) | For token i (first sequence `s_i` (tbv), position `p_i`) and cell j in its stream, the value is `-INFINITY` if j is empty, if `!seq_has(j, s_i)`, if `causal && pos_j > p_i`, or if `is_masked_swa(n_swa, type, pos_j, p_i)`. Otherwise 0, with ALiBi `-\|p_i − pos_j\|` **(tbv)**. Other streams never appear. `row_stride` is counted in elements. No row padding; that is the engine's job (`GGML_KQ_MASK_PAD` **(tbv)**). |
| `seq_rm` (board 6) | Changes only metadata: cells in the range lose `seq`. If a cell becomes empty and lies before `head`, `head` jumps to the first freed cell **(tbv)**. The tensor data stays in place. The return value is always `true`. `clear(true)` additionally zeroes the data (`discard`). |
| `seq_cp` | **Within the same stream:** first an implicit `seq_rm(dst, p0, p1)` to protect I6, then add `dst` to every cell of `src` in the range. The prefix is thus stored only once. This is a deliberate deviation, because llama.cpp tolerates duplicate pairs via the multiset **(tbv)**. It is stated in `semantics.md` and demonstrated in the crosscheck with "`dst` not empty". **Across streams:** whole sequences only (otherwise `error(unsupported)`, before any change). Then the `dst` stream is cleared, metadata and head are taken over, and the data is copied **immediately** via `ops::copy_stream` for all layers. |
| `seq_keep` | Removes all other sequences from the cells **in the stream of `s`**, as in llama.cpp **(tbv)**. For non-unified, other streams remain untouched. `head` is handled as with `seq_rm`. |
| `seq_add`/`seq_div` | `pos_add`/`pos_div`, with the displacement accumulating in `shift`. If a position becomes negative, the cell is cleared **(tbv)**. Afterwards `head = (a cell was freed) ? first free : 0` **(tbv)**. If the range affects a cell with `seq_count > 1`, `error(unsupported)` follows before anything is changed. |
| K-shift | `get_can_shift() = spec.rope.has_value() && n_pos_per_token == 1`. `init_update(fn, _)`: if nothing is pending, `no_update`. With a pending shift but no `fn` or no shift capability, `failed_compute`. Otherwise `apply()` calls `fn(il, s, k_view_all, shift[], rope)` for every layer and stream, followed by `reset_shift`. `optimize` (defrag) is a no-op. |
| Memory size | Per layer and stream: `row_bytes(type_k, n_embd_k_gqa)·kv_size + row_bytes(type_v, n_embd_v_gqa)·kv_size`. Board: 32·2·1024·2 B = 128 KiB per token, 512 MiB in total for 4096 cells. |

**State payload** (inside the host envelope, see 10.3), modeled on llama.cpp **(tbv)**, but independent:
1. **Cells, per stream:** `cell_count`, then per cell `pos`, `n_seq` and the `seq_ids`. With `seq ≥ 0`, only the cells of that sequence, without `seq_ids`. A header flag `has_ext` is always 0 in v0.1; if it is set, the `ext` fields follow per cell.
2. **Data:** `v_trans`, `n_layer`. Per layer: dtype of K, `row_bytes`, then the rows of the written cells. After that V as rows, or for transposed V element-wise per dimension.
3. **`state_read(seq)`:** First clears the target sequence, then re-places the cells via `find_slot` (also non-contiguously) and renames them to the target `seq`. On an error (format, truncated, type), the target sequence is empty and `error` is thrown.
4. `state_partial_only` has no effect for the standard cache; the full state is written.

---

## 7. Sliding-window cache (`kv_iswa`)

```cpp
class composite_memory : public memory_i, public detail::composable_i {   // base for kv_cache_iswa and memory_hybrid
protected:
  struct child { std::unique_ptr<memory_i> mem; detail::composable_i* comp; kv_cache::layer_filter layers; };
  using split_policy = std::function<std::vector<ubatch>(batch_allocr&, uint32_t n_ubatch, bool embd_all, int attempt)>;
  composite_memory(std::vector<child>, split_policy);
  // init_batch: split -> init_ubatches on all children; all success -> composite_context;
  //             otherwise next split attempt (if the policy has one), then failed_prepare
  // seq_rm: can_seq_rm on all children -> execute only if all true
  // seq_cp/keep/add/div: check_seq_op on all children -> execute only if all errc::ok, otherwise error
  // state_write/read: tagged sections {tag, len, payload}; partial_only read atomic (see below)
};
class kv_cache_iswa final : public composite_memory {
public:
  kv_cache_iswa(const model_memory_spec&, const memory_params&);
  kv_cache* get_base() const; kv_cache* get_swa() const;
};
```

- **Use:** only when `classify() == attention_swa`, i.e. with mixed `attn_full` and `attn_swa` layers. Pure SWA models get a single `kv_cache` with an SWA mask (see 4.3).
- **Children are always built in.** Plugin children do not exist in v0.1.
  - `base` gets all layers with `attn_full`, `kv_size` cells, `n_swa = 0`.
  - `swa` gets all layers with `attn_swa`. Size: `swa_full ? kv_size : min(kv_size, round_up(n_swa·(unified ? n_seq_max : 1) + n_ubatch, n_kv_pad))` **(tbv)**. Here `n_ubatch = params.n_ubatch`; `init_batch` rejects larger values.
- **Split** **(tbv)**:
  - Attempt 0 uses `split_simple`, but only when unified (`n_stream == 1`).
  - If preparation fails or the mode is not unified, `split_equal(n_ubatch, sequential = !unified)` follows.
  - Both children get the same ubatches; `next` and `apply` run in lockstep.
- **`attn()` of the context** forwards by `il` to the responsible child. `get_n_kv(il)` differs per child.
- **Window** in `is_masked_swa` **(tbv)**:
  - `standard`: masked if `p_tok − p_cell ≥ n_swa`.
  - `chunked`: masked if `p_cell < (p_tok / n_swa)·n_swa`.
  - `symmetric`: masked if `|p_tok − p_cell| > n_swa/2`.
  - The exact boundaries are pinned down against llama.cpp in M8.
- **Reuse** of masked cells happens lazily in `find_slot`, with I7 cleanup in `apply_ubatch` (6.2). As a result, `seq_pos_min` of the SWA child increases.
- **Aggregation** **(tbv)**:
  - `seq_pos_min = max(children)`, `seq_pos_max = min(children)`.
  - `get_can_shift = (base.get_size() == swa.get_size())`, i.e. only with `swa_full`.
  - `seq_rm` always returns `true` (both children).
- **`state_partial_only`:**
  - Writing: only the SWA child.
  - Reading is **atomic**: read the SWA child and then call `seq_rm(seq, p_ckpt+1, -1)` on the base child, with `p_ckpt = seq_pos_max` of the SWA part that was read. On an error, both children are cleared for `seq`. This is the basis for context checkpoints **(tbv)**.
- **Consequence for the prompt cache:**
  - `seq_rm(0, 9, -1)` formally succeeds.
  - If the SWA child is missing positions that the new tokens need within the window, `policies::can_reuse_prefix(mem, 0, 9)` reports `false`.
  - The engine then loads a checkpoint or recomputes everything ("forcing full prompt re-processing …" **(tbv)**).
- **Hybrid with mixed full and SWA attention layers** is rejected in v0.1 (`supports` returns `false`).

---

## 8. Recurrent memory (`recurrent`)

```cpp
class memory_recurrent final : public memory_i, public detail::composable_i {
public:
  memory_recurrent(const model_memory_spec&, const memory_params&, kv_cache::layer_filter = {});
  struct cell { pos_t pos = -1; int32_t src = -1; int32_t tail = -1; std::bitset<max_seq> seq;
                bool is_empty() const; bool has_seq(seq_id_t) const; };
  bool prepare(std::span<const ubatch>);   // simulate + reset
  bool find_slot(const ubatch&);
private:
  uint32_t head_ = 0, size_ = 0, used_ = 0;
  std::vector<cell> cells_;                // size_ = rs_size ? rs_size : max(1, n_seq_max) (tbv); validate: size_ >= n_seq_max
  std::vector<tensor> r_l_, s_l_;          // per recurrent layer: [n_embd_r, size_], [n_embd_s, size_], f32
};
class memory_recurrent_context final : public memory_context_i, public recr_context_i { /* ubatches, cell map, s_copy */ };
```

- **One state per sequence.** `cells_[s].tail` points to the state cell of sequence `s` **(tbv)**. It follows that **`seq_pos_min(s) == seq_pos_max(s) == tail.pos`**, or −1 if no tail exists.
- **`init_batch`** **(tbv)**: with `embd_all` using `split_seq(n_ubatch)`, otherwise using `split_equal(n_ubatch, false)`. Ubatches with `equal_seqs == false` lead to `failed_prepare`.
- **`find_slot`/`apply`:** For each sequence in the ubatch, the target cell is determined:
  1. An own, non-shared tail is reused.
  2. Without a tail: take an empty cell and **zero it in `apply`** (`s_copy = -1`, corresponds to `rs_z` **(tbv)**).
  3. If the tail is shared (`seq_count > 1`, after `seq_cp`): copy-on-write into an empty cell. The r/s rows are copied in `apply` via `memcpy`, `s_copy = src`.

  In case 3 there is always an empty cell, because at most `n_seq_max` distinct tails exist and `size_ ≥ n_seq_max` holds. After `apply`, `pos` is the last position of the sequence in the ubatch. The engine writes the state in place into `get_r`/`get_s` at row `cell(i)`.
- **`seq_rm`** follows the rule from llama.cpp **(tbv)**:
  - `seq ≥ size_` → `false`.
  - **`seq ≥ 0`, tail cell with `pos = P`:**
    - `(0 < p0 && p0 < P) || (0 < p1 && p1 <= P)` is a partial overlap → `false`, the state remains unchanged.
    - If `P` lies in `[p0, p1)`, the tail becomes invalid and the cell is freed → `true`.
    - If the range lies after `P` → no change, `true`.
  - **`seq < 0`:** The range must cover all or nothing (`p0 ≤ 0` and `p1` infinite or beyond all `pos`). Otherwise `false`. On `true`, all affected cells are removed.
  - Example: after 60 tokens, `seq_rm(0, 9, -1)` returns `false`.
- **`seq_cp`:** `dst` takes over the tail of `src` (shared cell). The physical copy happens at the next `apply` (copy-on-write).
- **`seq_keep`:** analogous.
- **`seq_add`/`seq_div`:** change only `pos` of the tail cell **(tbv)**.
- **`get_can_shift() = true`** **(tbv)**. `init_update` returns `no_update`, because there is nothing to rotate.
- **State:** cells (pos, seq, tail) plus r/s rows. Here, `state_partial_only` means the full recurrent state.
- **Memory:** `Σ over recurrent layers (n_embd_r + n_embd_s)·4 B · size_`.
- **dtype:** f32 only in v0.1; llama.cpp also uses f32 for r/s **(tbv)**.

---

## 9. Hybrid (`hybrid`)

```cpp
class memory_hybrid final : public composite_memory {
public:
  memory_hybrid(const model_memory_spec&, const memory_params&);
  kv_cache* get_mem_attn() const; memory_recurrent* get_mem_recr() const;
};
```

- **Children** (always built in):
  - one `kv_cache` for all `attn_*` layers. If all attention layers are SWA, it gets `n_swa`/`swa_type` as its mask.
  - one `memory_recurrent` for all `recurrent` layers.
- **Split** **(tbv)**: `split_seq` with `embd_all`, otherwise `split_equal(n_ubatch, false)`. Both children get the same ubatches.
- **Context:** `attn()` and `recr()` forward to the responsible child depending on `il`.
- **`seq_rm`:** first `can_seq_rm` on both children, then execute. The result matches the order in llama.cpp ("recurrent first, abort on `false`, then attention" **(tbv)**). Consequence: `seq_rm(0, 9, -1)` after 60 tokens returns `false`, and both parts remain unchanged.
- **Remaining `seq_*`:** are pre-checked via `check_seq_op` on both children, then executed.
- **Positions and shift** **(tbv)**:
  - `seq_pos_min = max(attn, recr)`, `seq_pos_max = min(attn, recr)`.
  - `get_can_shift = mem_attn->get_can_shift()`.
- **Invariant H1:** After every public operation, `seq_pos_max(attn) == seq_pos_max(recr)` holds. `check_invariants` checks this.
- **State:** tagged sections.
  - `state_partial_only` writes only the recurrent part.
  - **Reading is atomic:** read the recurrent part (`p_ckpt = tail.pos`) and, in the same call, call `seq_rm(seq, p_ckpt+1, -1)` on the attention part. This makes H1 hold again immediately.
  - On an error, both children are cleared for `seq`.
  - `checkpoint_store` calls only this one operation.

---

## 10. Level 2: Policies

### 10.1 Handover

```cpp
using option_bag = std::map<std::string, std::string>;     // keys with prefix ("acme.page_size"); unprefixed reserved
struct memory_params {
  uint32_t kv_size   = 4096;       // cells PER STREAM (see policies::kv_size_from_n_ctx)
  uint32_t n_seq_max = 1;          // = server slots
  uint32_t n_ubatch  = 512;        // upper bound for init_batch; SWA size and init_full
  dtype    type_k = dtype::f16, type_v = dtype::f16;
  bool     unified = false;        // false: one stream per sequence (check server default (tbv))
  bool     v_trans = false;
  bool     swa_full = false;
  bool     require_contiguous = false;
  uint32_t n_kv_pad = 1;           // 256 = llama.cpp fidelity (tbv)
  uint32_t rs_size = 0;            // 0 -> max(1, n_seq_max)
  std::string impl;                // empty = architecture decides; otherwise override within the same memory_kind
  option_bag options;              // passed through to the implementation
  allocator_i* alloc = nullptr;    // nullptr -> default_allocator()
  void validate(const model_memory_spec&) const;   // throws error(invalid_arg)
};
```

**What `validate` checks:**
- `1 ≤ n_seq_max ≤ max_seq`, `kv_size ≥ 1`, `n_ubatch ≥ 1`.
- q8_0 requires `n_embd_{k,v}_gqa % 32 == 0`.
- `type_v == q8_0 && v_trans` is forbidden **(tbv: llama.cpp requires flash attention for this)**.
- `rs_size == 0 || rs_size ≥ n_seq_max`.
- `n_pos_per_token == 1` and `kv_reuse_from == -1`.
- The implementation rejects unknown keys with its own prefix, so that typos are noticed.

Policies apply for the entire lifetime; there are no changes at runtime.

| Policy | kv | kv_iswa | recurrent | hybrid |
|---|---|---|---|---|
| `type_k/type_v` | yes | yes | – (f32) | attention part |
| `unified` / streams | yes | yes | – | attention part |
| `kv_size`, `n_kv_pad`, `v_trans`, `require_contiguous` | yes | yes (base; swa derived) | – | attention part |
| `swa_full` | – | yes | – | – (v0.1) |
| `rs_size` | – | – | yes | recurrent part |
| Checkpoints (`checkpoint_store`) | rarely needed | important | important | important |
| Save/load (`state_*`) | yes | yes | yes | yes |

### 10.2 Helpers in `babe_kv_policies` (engine bookkeeping, not part of the core)

```cpp
namespace babe::kv::policies {
uint32_t kv_size_from_n_ctx(uint32_t n_ctx, uint32_t n_seq_max, bool unified);   // unified ? n_ctx : n_ctx / n_seq_max (tbv)
size_t common_prefix(std::span<const int32_t> cached, std::span<const int32_t> prompt);   // get_common_prefix
float  similarity(size_t n_common, size_t n_prompt);                                       // 9/21 = 0.43
bool   can_reuse_prefix(const memory_i&, seq_id_t, pos_t n_past);
       // attention: pos_min <= 0 and pos_max >= n_past-1; swa: additionally seq_pos_min <= max(0, n_past - n_swa) (tbv);
       // recurrent/hybrid: seq_pos_max + 1 == n_past
pos_t  prompt_cache_reuse(memory_i&, seq_id_t, std::span<const int32_t> cached, std::span<const int32_t> prompt,
                          checkpoint_store* ckpt = nullptr);
       // 1. n_past = common_prefix; n_past == prompt.size() -> n_past-- (at least one token for logits) (tbv: server)
       // 2. can_reuse_prefix && seq_rm(seq, n_past, -1) -> return n_past
       // 3. otherwise ckpt->restore_at_or_before(seq, n_past) -> return new n_past
       // 4. otherwise seq_rm(seq, -1, -1), return 0
bool   context_shift(memory_i&, seq_id_t, pos_t n_keep, pos_t n_discard, const shift_fn&);
       // seq_rm + seq_add, then init_update(fn).apply() (tbv: server); false if !get_can_shift()
std::vector<seq_id_t> rollback_batch(memory_i&, const batch_allocr&);   // sequences whose rollback was rejected
class checkpoint_store {                                                     // (tbv: n_ctx_checkpoints in the server)
public:
  checkpoint_store(uint32_t max_per_seq = 8, uint32_t min_interval_tokens = 512);
  bool  maybe_checkpoint(const memory_i&, seq_id_t, pos_t pos_max);         // state_write(seq, partial_only)
  std::optional<pos_t> restore_at_or_before(memory_i&, seq_id_t, pos_t target);  // atomic state_read(partial_only)
  void  invalidate_after(seq_id_t, pos_t);
};
}
```

Session files (`save_session`/`load_session`) come in v0.2. Until then, `state_write`/`state_read` with `file_writer`/`file_reader` suffice.

### 10.3 Envelope for saving and loading (always written by the host)

- **Header:**
  - Magic `"BABEKV"`, `format_version` (u32).
  - **`state_format_id`** (e.g. `"babe.kv/1"`, `"babe.iswa/1"`, `"babe.recurrent/1"`, `"babe.hybrid/1"`) instead of the implementation name. Builtin and loopback plugin share the ID, so their states are interchangeable.
  - `spec.fingerprint()`.
  - Types K/V, `kv_size`, `n_seq_max`, `unified`, `v_trans`, `has_ext`.
  - `flags`, `seq`.
- **After that:** the implementation's payload, written in streaming fashion.
- **Trailer:** payload length (u64) and CRC32. This way the writer needs neither `seek` nor a second pass and does not have to buffer anything.
- Everything is little-endian.
- **Check on read:**
  - A deviation in format ID, fingerprint or type → `error(state_mismatch)` before the payload is even read.
  - Truncated data, wrong length or wrong CRC in the trailer → `error(state_format)`.
  - In both cases the target sequence is empty (with `seq = -1`, the whole memory), and the invariants hold.
- **`state_size()`** returns the exact size (counting dry run).
- A golden state file (`tests/data/state_v1.bin`, 2 layers, 4 cells) freezes the format.

---

## 11. Plugin mechanism

### 11.1 Registry (built in, selection by architecture)

```cpp
struct memory_factory {
  std::string name, version, description; uint64_t caps; std::string origin;
  std::vector<std::string> arch_bindings;           // architecture names for which the plugin is the default
  std::vector<uint32_t>    layer_kind_bindings;     // vendor layer_kind (>= vendor_begin)
  std::function<bool(const model_memory_spec&, const memory_params&, std::string* why)> supports;
  std::function<std::unique_ptr<memory_i>(const model_memory_spec&, const memory_params&)> create;
  std::shared_ptr<class plugin_library> lib;        // nullptr for builtins
};
using factory_ptr = std::shared_ptr<const memory_factory>;
struct selection { factory_ptr chosen; std::string rule; std::vector<std::pair<std::string,std::string>> rejected; };
class memory_registry {                              // thread-safe (std::mutex), not copyable/movable
public:
  static std::unique_ptr<memory_registry> with_builtins();   // calls register_builtins(*this)
  void add(memory_factory);                          // duplicate or binding conflict -> error(invalid_arg)
  std::vector<std::string> load_plugin(const std::filesystem::path&);
  size_t load_plugins_from_env(const char* var = "BABE_KV_PLUGIN_PATH");   // only on explicit call; secure_getenv
  factory_ptr find(std::string_view) const;
  std::vector<factory_ptr> list() const;             // snapshot
  selection select(const model_memory_spec&, const memory_params&) const;
  std::unique_ptr<memory_i> create(const model_memory_spec&, const memory_params&) const;
  static std::string_view default_for(memory_kind);  // "kv" | "kv_iswa" | "recurrent" | "hybrid" | "" (custom)
};
void register_builtins(memory_registry&);
```

**Selection rule** (`select`)
1. **Required caps from `classify()`:**

   | Class | required caps |
   |---|---|
   | attention | `ATTN_FULL`, plus `ATTN_SWA` with an SWA mask |
   | attention_swa | `ATTN_FULL\|ATTN_SWA` |
   | recurrent | `RECURRENT` |
   | hybrid | `ATTN_*\|RECURRENT` |
   | custom | only via a binding |

   In addition, `cap_unified`/`cap_multi_stream` must match `params.unified`, and `cap_f16`/`cap_q8_0` must match `type_k/v`. Unknown cap bits are ignored.
2. **Determine the candidate:**
   1. `params.impl` set → `find(impl)`. This is a Level 2 override, only within the same class.
   2. Otherwise a plugin binding via `spec.arch` or a vendor `layer_kind`.
   3. Otherwise `default_for(kind)`.
3. The host checks the **caps before `supports()`**. If they do not match, the candidate is rejected, even if `supports()` would agree. Example of the reason: "recurrent memory under a transformer cannot work".
4. Then `supports(spec, params)`. On rejection, an `error` with the reason follows.
5. For `custom` without a binding: `error(unsupported)` "no memory implementation for layer kind …".

**Further rules:**
- Builtin names are reserved. Plugin names need a dot with a vendor prefix (`acme.paged_kv`).
- Two plugins with the same binding raise an error at load time.
- `select` returns the rule and the list of reasons. Both are logged and visible in `babe-kv-inspect`.

### 11.2 C ABI v1: rules

1. **Types:** Fixed widths only. No `bool`, no `enum` field types (use `uint32_t` instead), no C++ types and no exceptions across the boundary, **in both directions**.
2. **`struct_size`:** **Every** struct begins with `uint32_t struct_size`. Fields are only appended (minor bump). A receiver reads only fields within `struct_size`. A missing field or a `NULL` pointer means "not supported". Arrays of structs always have an explicit stride (`layer_spec_size`, `option_size`). Descriptors are passed as an **array of pointers**.
3. **Out parameters:** The caller sets `out->struct_size`. The callee writes at most `min(caller, own)` bytes and leaves everything beyond that untouched. `babe_kv_error*` may be `NULL`.
4. **Version:** `abi_major` must be equal. The entry symbol carries the major in its name (`..._v1`). A plugin reads `host_api` only up to `host->struct_size`. The host ignores unknown cap bits and unknown descriptor fields.
5. **Ownership:** Whoever creates, destroys.
   - UBatches from the splitter live in the arena of the host `batch_allocr` and remain valid until `mctx_destroy` (contract L2).
   - `ubatch_index` refers to the order since the plugin's last `split_reset`.
   - Cache tensors belong to the plugin; views are valid according to L1.
   - All other input pointers are valid only during the call.
   - The plugin writes error texts into the caller's buffer.
6. **Strings** are UTF-8, null-terminated, and have static lifetime in the descriptor.
7. **Threads:** A single instance is not thread-safe; the host serializes per instance. **Different instances may run in parallel.** Entry, `supports` and `create` must be reentrant, and global state in the plugin must be synchronized.
8. **Host callbacks** (splitter, IO, shift, log, alloc) are `noexcept` trampolines. They translate exceptions into status codes; split functions return a negative value on error.
9. **Views:** A v1 host rejects `buffer_kind != 0`. The mask's `row_stride` is counted in elements.
10. **Export:** Only `babe_kv_plugin_entry_v1` is exported. This is enforced via a version script, `-fvisibility=hidden -fvisibility-inlines-hidden` and `-Wl,--exclude-libs,ALL`.

### 11.3 Header sketch (`babe_kv_types.h` + `babe_kv_plugin.h`, C11)

```c
#define BABE_KV_ABI_MAJOR 1
#define BABE_KV_ABI_MINOR 0
#define BABE_KV_MAX_SEQ   256
/* BABE_KV_PLUGIN_EXPORT: only for the entry, separate from the host library's export macro */
#define BABE_KV_PLUGIN_EXPORT __attribute__((visibility("default")))
typedef int32_t babe_kv_pos; typedef int32_t babe_kv_seq_id; typedef int32_t babe_kv_status;
enum { BABE_KV_OK = 0, BABE_KV_E_INVALID = -1, BABE_KV_E_NO_SLOT = -2, BABE_KV_E_UNSUPPORTED = -3,
       BABE_KV_E_REFUSED = -4, BABE_KV_E_OOM = -5, BABE_KV_E_STATE = -6, BABE_KV_E_ABI = -7, BABE_KV_E_INTERNAL = -8,
       BABE_KV_E_PENDING = -9 };
enum { BABE_KV_MS_SUCCESS = 0, BABE_KV_MS_NO_UPDATE = 1, BABE_KV_MS_FAILED_PREPARE = 2, BABE_KV_MS_FAILED_COMPUTE = 3 };
enum { BABE_KV_DTYPE_F32 = 0, BABE_KV_DTYPE_F16 = 1, BABE_KV_DTYPE_Q8_0 = 8 };
enum { BABE_KV_LAYER_NONE = 0, BABE_KV_LAYER_ATTN_FULL = 1, BABE_KV_LAYER_ATTN_SWA = 2, BABE_KV_LAYER_RECURRENT = 3,
       BABE_KV_LAYER_VENDOR_BEGIN = 0x10000 };
/* BABE_KV_CAP_* (uint64_t) = bits as in babe::kv::capability, incl. CAP_SEQ_ADD (2048), CAP_COMPOSABLE (4096) */
#define BABE_KV_PARAM_UNIFIED 1u
#define BABE_KV_PARAM_V_TRANS 2u
#define BABE_KV_PARAM_SWA_FULL 4u
#define BABE_KV_PARAM_REQUIRE_CONTIG 8u

typedef struct babe_kv_error { uint32_t struct_size; int32_t code; char message[256]; } babe_kv_error;
typedef struct babe_kv_tensor_view {
  uint32_t struct_size; uint32_t dtype; uint32_t buffer_kind; /* 0 = host; rest reserved, v1 host rejects */ uint32_t reserved;
  void* data; int64_t ne[4]; uint64_t nb[4];
} babe_kv_tensor_view;
typedef struct babe_kv_layer_spec {
  uint32_t struct_size, kind, n_head_kv, head_dim_k, head_dim_v, n_embd_r, n_embd_s; int32_t kv_reuse_from;
} babe_kv_layer_spec;
typedef struct babe_kv_model_spec {
  uint32_t struct_size; const char* arch; uint32_t n_layer; uint32_t layer_spec_size; /* stride */
  const babe_kv_layer_spec* layers; uint32_t swa_type, n_swa, n_pos_per_token, flags; /* CAUSAL=1, ALIBI=2, HAS_ROPE=4 */
  int32_t rope_n_rot, rope_mode; float rope_freq_base, rope_freq_scale; uint64_t fingerprint;
} babe_kv_model_spec;
typedef struct babe_kv_option { uint32_t struct_size; const char* key; const char* value; } babe_kv_option;
typedef struct babe_kv_params {
  uint32_t struct_size, kv_size, n_seq_max, n_ubatch, type_k, type_v, flags, n_kv_pad, rs_size;
  uint32_t n_options, option_size; /* stride */ const babe_kv_option* options;   /* without host-reserved keys */
} babe_kv_params;
typedef struct babe_kv_ubatch {                         /* mirror of ubatch; memory in the host arena */
  uint32_t struct_size, n_tokens, n_seq_tokens, n_seqs, n_seqs_unq, equal_seqs, n_seq_idx;
  const babe_kv_pos* pos; const int32_t* n_seq_id; const babe_kv_seq_id* const* seq_id;
  const babe_kv_seq_id* seq_id_unq; const int32_t* seq_idx /* length n_seq_idx */; const int8_t* output; const uint32_t* batch_idx;
} babe_kv_ubatch;
typedef struct babe_kv_splitter {                       /* host batch_allocr as a callback object, noexcept */
  uint32_t struct_size; void* self;
  void        (*split_reset)(void* self);
  int32_t     (*split_simple)(void* self, uint32_t n_ubatch, babe_kv_ubatch* out);   /* 1 = UBatch, 0 = empty, <0 = error */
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
typedef struct babe_kv_host_api {                       /* static process object, lives until process exit */
  uint32_t struct_size, abi_major, abi_minor;
  void  (*log)(void* user, int32_t level, const char* msg); void* log_user;
  void* (*alloc)(void* user, uint64_t bytes, uint64_t align); void (*free)(void* user, void* p, uint64_t bytes); void* alloc_user;
} babe_kv_host_api;
typedef struct babe_kv_memory babe_kv_memory;   /* opaque */
typedef struct babe_kv_mctx   babe_kv_mctx;     /* opaque */

typedef struct babe_kv_memory_vtbl {
  uint32_t struct_size;
  /* required */
  void           (*destroy)(babe_kv_memory*);
  babe_kv_status (*init_batch)(babe_kv_memory*, const babe_kv_splitter*, uint32_t n_ubatch, uint32_t embd_all, babe_kv_mctx** out, babe_kv_error*);
  babe_kv_status (*clear)(babe_kv_memory*, uint32_t data, babe_kv_error*);
  babe_kv_status (*can_seq_rm)(const babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos); /* OK | E_REFUSED */
  babe_kv_status (*seq_rm)(babe_kv_memory*, babe_kv_seq_id, babe_kv_pos, babe_kv_pos, babe_kv_error*); /* OK | E_REFUSED */
  babe_kv_status (*seq_keep)(babe_kv_memory*, babe_kv_seq_id, babe_kv_error*);
  babe_kv_status (*seq_pos_range)(const babe_kv_memory*, babe_kv_seq_id, babe_kv_pos* pmin, babe_kv_pos* pmax);
  babe_kv_status (*get_info)(const babe_kv_memory*, uint32_t* n_stream, uint64_t* bytes_total, uint32_t* cells_used);
  /* tied to caps (NULL <=> cap missing) */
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
  babe_kv_status (*state_digest)(const babe_kv_memory*, uint64_t* out);   /* NULL: host hashes state_write, if present */
  babe_kv_status (*check_invariants)(const babe_kv_memory*, babe_kv_error*);
} babe_kv_memory_vtbl;

typedef struct babe_kv_mctx_vtbl {
  uint32_t struct_size;
  void           (*destroy)(babe_kv_mctx*);
  int32_t        (*status)(const babe_kv_mctx*);                  /* BABE_KV_MS_* */
  babe_kv_status (*apply)(babe_kv_mctx*, babe_kv_error*);
  int32_t        (*next)(babe_kv_mctx*);                          /* 1 = another UBatch */
  int32_t        (*ubatch_index)(const babe_kv_mctx*);            /* index since last split_reset, or into the init_ubatches array */
  /* attention (NULL without CAP_ATTN_*) */
  uint32_t       (*has_attn_layer)(const babe_kv_mctx*, int32_t il);
  uint32_t       (*n_stream)(const babe_kv_mctx*);
  babe_kv_status (*stream_tokens)(const babe_kv_mctx*, uint32_t s, const uint32_t** idx, uint32_t* n);
  babe_kv_status (*slot_indices)(const babe_kv_mctx*, uint32_t s, const uint32_t** idx, uint32_t* n);
  uint32_t       (*get_n_kv)(const babe_kv_mctx*, int32_t il);
  babe_kv_status (*cpy_kv)(babe_kv_mctx*, int32_t il, uint32_t which /*0=K,1=V*/, const babe_kv_tensor_view* src);
  babe_kv_status (*get_kv)(const babe_kv_mctx*, int32_t il, uint32_t which, uint32_t s, babe_kv_tensor_view* out);
  babe_kv_status (*set_input_kq_mask)(const babe_kv_mctx*, int32_t il, uint32_t s, float* dst,
                                      uint64_t row_stride /*elements*/, uint32_t flags);
  /* recurrent (NULL without CAP_RECURRENT) */
  uint32_t       (*has_recr_layer)(const babe_kv_mctx*, int32_t il);
  babe_kv_status (*recr_cell)(const babe_kv_mctx*, uint32_t i_seq, int32_t* cell, int32_t* s_copy);
  babe_kv_status (*get_rs)(const babe_kv_mctx*, int32_t il, uint32_t which /*0=R,1=S*/, babe_kv_tensor_view* out);
} babe_kv_mctx_vtbl;

typedef struct babe_kv_plugin {
  uint32_t struct_size, abi_major, abi_minor;
  const char* name; const char* version; const char* description; uint64_t caps;
  const char* state_format_id;                                     /* NULL = own format "<name>/1" */
  const char* const* arch_bindings; uint32_t n_arch_bindings;      /* architecture names */
  const uint32_t* layer_kind_bindings; uint32_t n_layer_kind_bindings;   /* >= BABE_KV_LAYER_VENDOR_BEGIN */
  int32_t        (*supports)(const babe_kv_model_spec*, const babe_kv_params*, char* why, uint32_t why_len); /* 1 = yes */
  babe_kv_status (*create)(const babe_kv_model_spec*, const babe_kv_params*, babe_kv_memory** out, babe_kv_error*);
  const babe_kv_memory_vtbl* memory_vtbl;
  const babe_kv_mctx_vtbl*   mctx_vtbl;
  void           (*shutdown)(void);                                /* reserved for allow_unload (v0.2) */
} babe_kv_plugin;

/* only exported symbol; returns an array of *n pointers, static lifetime; called exactly once per library */
BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(const babe_kv_host_api* host, uint32_t* n);
```

### 11.4 Loading, lifecycle, errors

**Flow of `load_plugin`**
1. **Paths:** only explicitly passed paths. The environment variable is read only when `load_plugins_from_env()` is called explicitly (`secure_getenv`). The current directory is never searched. Every load is logged.
2. **Process-wide library cache** keyed by `(st_dev, st_ino)`. The same `.so` (also via a symlink or a second registry) is opened only once, and the entry runs only once. The descriptors are held in the cache. `babe_kv_host_api` is a static object of the process.
3. `dlopen(RTLD_NOW | RTLD_LOCAL)`. On failure, the text from `dlerror()` is passed on.
4. `dlsym("babe_kv_plugin_entry_v1")`. If the symbol is missing → `error(abi)` "not a v1 plugin".
5. **Check of each descriptor:**
   - `abi_major == 1`.
   - `struct_size` is at least the size of v1.0.
   - The required pointers are not NULL: `supports`, `create`, `destroy`, `init_batch`, `clear`, `can_seq_rm`, `seq_rm`, `seq_keep`, `seq_pos_range`, `get_info`, `status`, `apply`, `next`, `ubatch_index`.
   - Caps and pointers match, in both directions: `CAP_SEQ_CP` ↔ `seq_cp`, `CAP_SEQ_ADD` ↔ `seq_add`/`seq_div`, `CAP_SHIFT` ↔ `init_update`/`get_can_shift`, `CAP_STATE_IO` ↔ `state_*`, `CAP_COMPOSABLE` ↔ `init_ubatches`, `CAP_ATTN_*` ↔ attention pointers, `CAP_RECURRENT` ↔ `recr_*`.
   - The name is unique, has a vendor prefix and is not a builtin name. Bindings do not collide.
6. **Registration** as a `memory_factory` with `shared_ptr<plugin_library>`. Every created `cabi_memory` also holds this pointer; the instance therefore outlives the registry.
7. **Unloading:** Never in v0.1 (`RTLD_NODELETE`). `allow_unload` with `shutdown()` comes in v0.2.

**Adapters `cabi_memory : memory_i, detail::composable_i` and `cabi_mctx : memory_context_i, attn_context_i, recr_context_i`**
- Translate `batch_allocr` into `babe_kv_splitter` (with `noexcept` trampolines) and the views in both directions. Views with `buffer_kind != 0` are rejected.
- **Error mapping:**

  | ABI status | C++ result |
  |---|---|
  | `E_NO_SLOT` in `init_*` | `memory_status::failed_prepare` |
  | `E_REFUSED` | `false` |
  | `E_UNSUPPORTED` | `error(unsupported)` |
  | Error in `cpy_kv`/`get_kv`/mask | `false` or a view with `data == nullptr`; nothing is thrown |
  | otherwise | `error(code, plugin_name + message)` |

**SDK `plugin_sdk.hpp`** (header-only) and **`BabeKvPlugin.cmake`**
- `template<class Impl> const babe_kv_memory_vtbl* make_memory_vtbl()` plus a counterpart for mctx. The vtables are derived from the caps of `Impl`.
- Macro `BABE_KV_DEFINE_PLUGINS({ name, version, caps, &supports_fn, &create_fn, bindings }, …)`. It generates a static pointer array.
- **Trampolines:** Every trampoline catches all exceptions: `bad_alloc` → `E_OOM`, `babe::kv::error` → the matching code, otherwise `E_INTERNAL` with `what()` in the error buffer. `abi::__forced_unwind` is rethrown.
- Converts `babe_kv_model_spec`/`babe_kv_params` with checks of `struct_size` and strides.
- **CMake function `babe_kv_add_plugin(<target> SOURCES …)`:**
  - `MODULE` library, `-fvisibility=hidden -fvisibility-inlines-hidden`.
  - Version script `{ global: babe_kv_plugin_entry_v1; local: *; }`, plus `-Wl,--no-undefined -Wl,--exclude-libs,ALL`.
  - Links `babe_kv_static_pic` (with `BABE_KV_STATIC_DEFINE`; the host's export macro is then empty).

**Loopback:** `plugins/loopback` exports the four builtins via the SDK under the names `babe.loopback.kv`, `babe.loopback.kv_iswa`, `babe.loopback.recurrent` and `babe.loopback.hybrid`, with the same `state_format_id` as the builtins. The conformance suite runs over three paths: directly, via `as_c_vtable(builtin)` in-process, and via `dlopen`. `c_minimal_kv` (pure C11, without the SDK) proves that the ABI contains no C++ assumptions.

### 11.5 Host C facade (`babe_kv_host.h`)

A narrow C11 interface to the host side, for Python (ctypes) and the later engine (cgo). It follows the same ABI rules (`struct_size`, status, error buffer).

```c
typedef struct babe_kv_registry babe_kv_registry; typedef struct babe_kv_handle babe_kv_handle;
typedef struct babe_kv_decode babe_kv_decode;   /* owns batch_allocr + context */
babe_kv_status babe_kv_registry_create(babe_kv_registry** out, babe_kv_error*);   /* with builtins */
babe_kv_status babe_kv_registry_load_plugin(babe_kv_registry*, const char* path, babe_kv_error*);
void           babe_kv_registry_destroy(babe_kv_registry*);
babe_kv_status babe_kv_create(const babe_kv_registry*, const babe_kv_model_spec*, const babe_kv_params*, babe_kv_handle** out, babe_kv_error*);
void           babe_kv_destroy(babe_kv_handle*);
babe_kv_status babe_kv_decode_begin(babe_kv_handle*, uint32_t n_tokens, const babe_kv_pos* pos, const int32_t* n_seq_id,
                                    const babe_kv_seq_id* const* seq_id, const int8_t* output, uint32_t n_ubatch,
                                    babe_kv_decode** out, babe_kv_error*);   /* E_NO_SLOT = failed_prepare */
babe_kv_status babe_kv_decode_apply(babe_kv_decode*, babe_kv_error*);
int32_t        babe_kv_decode_next(babe_kv_decode*);
/* cpy_kv, get_kv, set_input_kq_mask, recr_cell, get_rs: as in mctx_vtbl, with babe_kv_decode* */
void           babe_kv_decode_end(babe_kv_decode*);
/* seq_rm, can_seq_rm, seq_cp, seq_keep, seq_add, seq_div, seq_pos_range, clear, state_write/read, state_size, state_digest */
/* diagnostics: babe_kv_fp32_to_fp16_row, babe_kv_quantize_row_q8_0 (for Python tests) */
```

---

## 12. Usage: the board example end-to-end (pseudo-code)

```cpp
using namespace babe::kv;
auto reg = memory_registry::with_builtins();                      // unique_ptr; load plugins only explicitly

auto spec = model_memory_spec::transformer(/*n_layer*/32, /*n_head_kv*/8, /*head_dim*/128);  // n_embd_k_gqa = 1024
spec.rope = rope_spec{128, 0, 10000.f, 1.f};
memory_params mp; mp.n_seq_max = 2; mp.unified = false; mp.n_ubatch = 512;
mp.kv_size = 4096;     // board cell example: 4096 cells per slot (= kv_size_from_n_ctx(8192, 2, false))
mp.type_k = mp.type_v = dtype::f16; mp.n_kv_pad = 1;              // board-exact
auto mem = reg->create(spec, mp);                                 // classify -> attention -> "kv"
// mem->get_breakdown(): 2 streams x 536'870'912 B  (board "512 MiB" = n_ctx 4096 in total, see G-01a/b)

// --- History: slot 0 = seq 0 with 60 tokens (pos 0..59), slot 1 = seq 1 with 30 tokens (stream 1)
decode_tokens(*mem, /*seq*/0, /*pos*/0, /*n*/60);                 // test-kit helper: batch -> init_batch -> apply/cpy_k/cpy_v
decode_tokens(*mem, /*seq*/1, 0, 30);
// state of stream 0: cells 0..59 pos 0..59 seq{0}, head = 60

// --- Engine: slot choice (engine_sim): common_prefix = 9, similarity 9/21 = 0.43 >= threshold -> slot 0
pos_t n_past = policies::prompt_cache_reuse(*mem, 0, slot0_tokens, prompt21);   // = 9
// internally: can_reuse_prefix(*mem,0,9) == true; mem->seq_rm(0, 9, -1) == true
// -> cells 0..8 remain, 9..4095 empty, head = 9 (K/V bytes in 9..59 unchanged)

// --- Prefill: tokens 9..20 (12 of them), logits only for token 20
std::vector<pos_t> pos(12); std::iota(pos.begin(), pos.end(), 9);
std::vector<int8_t> out(12, 0); out.back() = 1;
batch_view bv{12, pos.data(), nullptr, nullptr, out.data()};      // seq 0
batch_allocr balloc; balloc.init(bv, mem.get(), mp.n_seq_max, /*output_all*/false);
auto mctx = mem->init_batch(balloc, mp.n_ubatch, /*embd_all*/false);   // balloc outlives mctx (L2)
if (mctx->get_status() != memory_status::success) fail("failed to find a memory slot");
do {
  if (!mctx->apply()) fail("apply");                              // cells 9..20 <- pos 9..20, seq{0}; head = 21
  const ubatch& ub = mctx->get_ubatch();                          // n_tokens = 12 (one UBatch)
  attn_context_i* kv = mctx->attn();
  for (int32_t il = 0; il < 32; ++il) {
    // engine: RMSNorm, Q/K/V, RoPE on Q and K -> q_cur [128x32x12], k_cur/v_cur [1024x12] f32
    if (!kv->cpy_k(il, k_cur) || !kv->cpy_v(il, v_cur)) fail("cpy"); // into cells 9..20
    for (uint32_t s = 0; s < kv->n_stream(); ++s) {               // here only stream 0
      uint32_t n_kv = kv->get_n_kv(il);                           // 21
      std::vector<float> mask(kv->stream_tokens(s).size() * n_kv);
      (void)kv->set_input_kq_mask(il, s, mask.data(), /*row_stride, elements*/ n_kv, {.causal = true});
                                                                  // 12x21; pos 9 sees 10, pos 20 sees 21
      ref::attention(q_cur, kv->get_k(il, s), kv->get_v(il, s), mask,
                     /*scale*/ 1.0f / std::sqrt(128.f) /*0.0884*/, /*n_head*/32, /*n_head_kv*/8, attn_out);
    }
  }
} while (mctx->next());

// --- Decode: first generated token, pos 21
pos_t p21 = 21; int8_t o1 = 1;
balloc.init(batch_view{1, &p21, nullptr, nullptr, &o1}, mem.get(), mp.n_seq_max, false);   // only after mctx has ended
auto dctx = mem->init_batch(balloc, mp.n_ubatch, false);          // find_slot -> cell 21
(void)dctx->apply();                                              // head = 22; get_n_kv = 22 -> query sees 22 keys
// same layer loop with 1 token; cells of slot 1 (stream 1) never appear

// --- Saving/loading the slot
buffer_writer w; mem->state_write(w, 0);                          // envelope with trailer (length, CRC)
mem->seq_rm(0, -1, -1);
buffer_reader r(w.bytes()); mem->state_read(r, 0);               // seq_pos_max(0) == 21
```

---

## 13. Test strategy

### 13.1 Infrastructure (`testkit`, `babe_kv_ref`)

- **`ref::attention`:** f32, dequantizes every dtype, GQA with `kv_head = q_head / (n_head / n_head_kv)`. There are two variants:
  - **dense:** multiplies all entries;
  - **skipping:** leaves out masked entries.
- **`ref::rope`, `ref::rope_shift_rows`:** NORM and NEOX **(tbv)**, for f32, f16 and q8_0 (dequantize → rotate → requantize **(tbv)**).
- **Toy models,** each with `forward_full` as a cache-free oracle:
  - `toy_transformer`: 2–4 layers, deterministic weights from a seed.
  - `toy_recurrent`: `s_t = a ⊙ s_{t−1} + B·x_t`; the conv state is the last `d_conv−1` inputs.
  - `toy_hybrid`: alternating layers.
- **`shadow_model`:** `map<seq, map<pos, payload_id>>` with the babe semantics (stream scope of `seq_keep`, rejection of `seq_add` on shared cells, I7). K/V payloads are deterministic: `h(payload_id, il, d)`.
- **`op_generator`:** weighted random sequences of decode, seq_rm, seq_cp, seq_keep, seq_add (+ `init_update`), clear, state_roundtrip and checkpoint. Controlled via `BABE_KV_SEED` and `BABE_KV_PROP_ITERS` (CI 200, nightly 20 000).
- **`shrinker`:** minimizes a failing sequence and emits a C++ test case.
- **`engine_sim`:**
  - Slot selection: longest common prefix with threshold `slot_prompt_similarity` (default 0.1 **(tbv)**), otherwise LRU.
  - `n_batch` rounds.
  - **Halves `n_batch` and retries** when `failed_prepare` occurs **(tbv)**.
  - Context limit with error text.
- **`poison_allocator`:** fills memory with patterns or NaN (`returns_zeroed = false`, without zeroing) and injects OOM.

### 13.2 Unit tests (selection)

| Area | Checks |
|---|---|
| fp16 | Exhaustively all 65 536 bit patterns f16→f32→f16 (the NaN class is preserved). f32→f16 with RNE, subnormals, ±0, >65504 → inf. The oracle is `_Float16`. |
| q8_0 | Zero block → `d=0`, no NaN. Exact formula (`id = d ? 1/d : 0`, `roundf`, halves away from 0). `\|x − x̂\| ≤ d/2 + ε_f16`. Clamp ±127. `n%32≠0` → error. 1024 values = 32 blocks = 1088 B. |
| tensor/ops | Strides, stream views, alignment 64, zero initialization, `returns_zeroed`. `set_rows`/`set_cols`/`get_rows_f32` for all dtypes. |
| batch_allocr | Auto-pos from `seq_pos_max+1`. Gap, wrong start position, `seq_id ≥ n_seq_max` and tokens across streams → error. Only the last token is an output. Splits preserve per-sequence order, size ≤ n_ubatch. Shape per split kind (4.4). Arena lifetime beyond `split_reset`. |
| kv_cells | I1–I7 after every mutation; `pos_add` into negative clears; rollback with `cp`/`set` and `snapshot_all`; `seq_pos_min/max`. |
| kv_cache | `find_slot` empty/full/ring/fragmented/`require_contiguous`; head heuristic; head after `seq_rm` and after `seq_add` (reset); `n_kv_pad=256` → extra cells `-inf`; `init_batch` with `n_ubatch > params.n_ubatch` → `invalid_arg`; stream `seq_cp` copies immediately; `seq_add` on a shared cell → `unsupported`, state unchanged; `seq_keep` unified and non-unified. |
| registry | Duplicate; selection matrix (attention, SWA-only → `kv`, mixed → `kv_iswa`, recurrent, hybrid, custom without binding → error); `impl="recurrent"` on a transformer → error with reason; plugin with wrong caps but `supports()==1` → rejected by the host; arch binding beats builtin default; binding conflict → load error; `find` during a parallel `add` returns a stable `shared_ptr`. |
| params.validate | q8_0 and `n_embd%32`; q8_0 V + `v_trans`; `n_seq_max > 256`; `rs_size < n_seq_max`. |
| policies | `kv_size_from_n_ctx(4096, 2, false) == 2048`, `(4096, 2, true) == 4096`. |

### 13.3 Golden tests with board numbers

Base setup: 32 layers, 8×128, 2 slots, F16, `n_kv_pad = 1`. Unless stated otherwise: non-unified, `kv_size` 4096 per stream (board cell example).

| ID | Setup | Expectation |
|---|---|---|
| G-01a Size unified | unified, `kv_size` 4096 (`n_ctx` 4096), `estimate_bytes`, `get_breakdown` (lazy_mmap) | 131 072 B per token, **536 870 912 B** total = board value "512 MiB" |
| G-01b Size non-unified | `kv_size_from_n_ctx(4096, 2, false)` = 2048 per stream | 2 × 268 435 456 = 536 870 912 B total |
| G-01c Board cell example | 2 streams × 4096 (= `n_ctx` 8192) | 536 870 912 B per stream, 1 073 741 824 B total; deviation from the board justified in `semantics.md` |
| G-02 Size q8_0/f32 | as G-01a | q8_0: 69 632 B per token, 285 212 672 B (≈53 %); f32: 1 073 741 824 B |
| G-03 n_batch rounds | `chunk_sizes(5000, 2048)` | {2048, 2048, 904} |
| G-04 UBatches | 12 and 1200 tokens respectively, `n_ubatch` 512 | {12}; {512, 512, 176} |
| G-05 Initial state | 60 tokens seq 0, 30 tokens seq 1 | Stream 0: cells 0..59 seq{0}, head 60, used 60, pos_min 0, pos_max 59; stream 1 untouched |
| G-06 `seq_rm(0,9,-1)` | after G-05 | `true`; cells 0..8 remain; 9..4095 empty; head 9; used 9; pos_max 8; **K/V bytes of cells 9..59 unchanged** (from M5) |
| G-07 Prefill | pos 9..20, output only token 20 | 1 UBatch; `slot_indices` = 9..20; head 21; `get_n_kv` = 21 (with `n_kv_pad` 256: 256); `n_outputs` = 1 |
| G-08 Mask 12×21 | after G-07 | Row r (pos 9+r) is visible for cells 0..9+r, i.e. 10+r entries. Total visible **186**, masked **66**. With pad 256 likewise 186 visible. |
| G-09 Decode | pos 21 | Cell 21; head 22; `n_kv` 22; 22 visible entries |
| G-10 Board section 8 | Cache pos 0..8, batch pos 9, 10, 11 | visible 0..9 / 0..10 / 0..11, rest `-inf` |
| G-11 Streams | as G-05 (from M5) | Views of stream 0 contain no data of seq 1; in unified mode, seq-1 cells are `-inf` in seq-0 rows |
| G-12 Attention | `ref::attention` against numpy | scale 0.08838834764831845; 12×21 scores per head; Q heads 0..3 → KV head 0, 28..31 → 7 |
| G-13 Cache full | `kv_size` 16 occupied, +1 token | `failed_prepare`; `state_digest` equal (from M7 also `state_write` byte-identical) |
| G-14 EngineSim | Board flow | Slot 0 chosen (0.43 > threshold), n_past 9; 5000-token prompt → "request (5000 tokens) exceeds the available context size (4096 tokens)"; with an artificially full cache, `n_batch` is halved |
| G-15 Hybrid board statement | hybrid (2 attn + 2 recr layers), 60 tokens | `seq_rm(0,9,-1)` == `false`, both parts byte-identical; `kv` returns `true`; `seq_rm(0,-1,-1)` == `true`; with checkpoint at pos 8: `restore_at_or_before(0, 9)` = 9, then `check_invariants` ok (H1) and decode ≡ `forward_full` |
| G-16 iSWA prompt cache | n_swa 4, standard, n_ubatch 8, kv_size 64, pad 1, 2 full and 2 SWA layers each | SWA size = 12; after 60 tokens, `seq_pos_min(swa) > max(0, 9−4)` holds, hence `can_reuse_prefix(…, 9) == false`; with `swa_full` `true`. The exact `seq_pos_min` will be fixed after cross-checking **(tbv)**. |
| G-17 Identical prompt | all 4 variants, prompt = slot content (21 tokens) | `kv`/`kv_iswa` (with `swa_full`): n_past = 20, exactly one token is recomputed. `recurrent`/`hybrid` without checkpoint: n_past = 0 (full recomputation). With checkpoint ≤ 20: restore, n_past = checkpoint position + 1. Result in each case ≡ fresh run. |

### 13.4 Property tests

| ID | Statement |
|---|---|
| P-EQ-1 | `toy_transformer` with `kv`: incremental ≡ `forward_full`. Tolerance f32 ≤ 1e-5, f16 ≤ 2e-3, q8_0 ≤ 2e-2 (calibrated in M5, then fixed) |
| P-EQ-2..5 | Prompt cache (`seq_rm(n_past)` + remainder) ≡ fresh run; branching via `seq_cp` ≡ two fresh runs (unified: `used` does not increase); unified ≡ per stream; `n_ubatch` ∈ {1, 3, 512} ≡; `n_kv_pad` 1 ≡ 256 |
| P-MB | Random sequences against `shadow_model`: invariants, visible (seq, pos) sets, `seq_pos_*`, V2/V3/V5 (M4). From M5 additionally: read K/V = `h(payload)` |
| P-RING | small `kv_size` (8–32), long sequences: never double allocation; full ⇔ `used == kv_size` |
| P-ISO | Operations on seq A change neither bytes nor metadata of seq B (hash per sequence) |
| P-ATOM | Every `failed_prepare` leaves `state_digest` unchanged. For composites, the following holds for **every** `seq_*` that would fail in one child (cross-stream partial `seq_cp`, `seq_add` on a shared cell, invalid seq): error ⇒ both children unchanged |
| P-SWA-1/2 | Reuse never removes a visible cell (mask ≡ full cache with window); iSWA output ≡ `forward_full` with SWA mask; occupied SWA cells per sequence ≤ cache size; I7 holds |
| P-SWA-ATOM | SWA cache with reuse and I7 cleanup: `init_batch` without `apply` leaves `state_digest` unchanged, even with non-contiguous slots |
| P-REC | `seq_rm` matrix (full / behind P / partial / `seq<0` all-or-nothing / `seq ≥ size`) against the rule from section 8; `false` ⇒ byte-identical; CoW: a change to the copy leaves the original untouched; `toy_recurrent` ≡ `forward_full`, also with multiple sequences in an equal split; `rollback_batch` reports the sequence in `failed` |
| P-HYB | H1 after every operation, including partial restore; rejection leaves **both** parts unchanged; `toy_hybrid` ≡ `forward_full` |
| P-SHIFT | `context_shift` + `init_update(ref::rope_shift_rows)` ⇒ K ≡ K at new position, for f32 (≤ 1e-5), f16 and q8_0 (own tolerances, calibrated in M7); without `init_update`, `init_batch` returns `failed_prepare` (V5) |
| P-STATE | Roundtrip full and per sequence, all variants and dtypes; loading into a different sequence; determinism (byte-identical blobs); `state_size` == written bytes; corruption (truncated, fingerprint, dtype, bit flip in payload or trailer) ⇒ error, invariants ok, target empty (for composites in both children) |

### 13.5 Conformance suite (parameterized)

Matrix: {kv, kv_iswa, recurrent, hybrid} × {direct, in-process ABI (`as_c_vtable`), dlopen loopback}, plus `c_minimal_kv`. If a capability is missing, the test is skipped.

| ID | Check |
|---|---|
| C-01 | Fresh: `pos_min/max = −1`. |
| C-02 | After n tokens, **per variant:** `kv`: 0 / n−1; `recurrent`/`hybrid`: n−1 / n−1; `kv_iswa`: `pos_min ≥ n − size of the SWA cache`, `pos_max = n−1`. |
| C-03 | Full `seq_rm` and `clear`. |
| C-04 | V1, via `state_digest`. |
| C-05 | V2/V3. |
| C-06 | Invalid seq → error, no crash. |
| C-07 | `seq_keep`, unified and non-unified (stream scope). |
| C-08 | Equivalence oracle (shortened). |
| C-09 | `seq_add` without `cap_seq_add` → `unsupported`. With `cap_seq_add` but `get_can_shift() == false` (e.g. iSWA without `swa_full`): `seq_add` is allowed, `init_update` returns `failed_compute`. `recurrent`: `init_update` returns `no_update`. |
| C-10 | State roundtrip (from M7). |
| C-11 | Breakdown = `estimate_bytes`. |
| C-12 | Isolation. |
| C-13 | 200 model-based operations. |
| C-14 | V5: a pending shift blocks `init_batch` and `state_write`. |

### 13.6 Plugin tests

| ID | Case | Expectation |
|---|---|---|
| PL-01 | `c_minimal_kv` (C11) | loads and passes the attention parts of the conformance suite |
| PL-02 | Loopback (4 implementations in one `.so`, names `babe.loopback.*`) | All are registered, suite green. The **payloads** of `state_write` are byte- and cell-identical to the built-in variant. A builtin state can be loaded into the loopback variant (same `state_format_id`). State part from M7. |
| PL-03 | `abi_major = 2` | "ABI major mismatch", no crash |
| PL-04 | frozen v1.0 header, smaller `struct_size` (old plugin, new host) | loads; new pointers are treated as NULL |
| PL-05 | Entry missing / returns NULL / mandatory pointer NULL / cap without function / function without cap | error with reason |
| PL-06/07 | unresolved symbol; file missing or not an ELF | `dlerror` text |
| PL-08 | `throws.cpp` | `E_INTERNAL` + message, process keeps running |
| PL-09 | Name `kv`, name without prefix, duplicate name, binding conflict | rejected |
| PL-10 | Registry destroyed before the instance | Instance works, ASan clean |
| PL-11 | the same `.so` twice (directly and via symlink, two registries) | Entry is called exactly once, both registries work |
| PL-12 | parallel loading, creating and operating different instances | TSan clean (thread contract from 11.2 rule 7) |
| PL-13 | Install test: an external project builds a plugin with `babe_kv_add_plugin` against the installed headers | loads |
| PL-14 | Layout freeze | `static_assert(sizeof/offsetof)` in C **and** C++; `nm -D --defined-only` shows only `babe_kv_plugin_entry_v1` for loopback (C++) and `c_minimal_kv` |
| PL-15 | Host callback throws (splitter, IO, shift, log, alloc) | Status `< 0` or error code in the plugin, no exception through C frames, ASan clean |
| PL-16 | Plugin from `future_v1_1/` (minor 1, larger structs, new cap bits) against a v1.0 host | loads; the host ignores unknown fields and bits; the plugin reads `host_api` only up to `struct_size` |

### 13.7 Numerics and sanitizers

- **Zeroing:** After allocation and after `clear(true)`, all buffers are 0 (also with `lazy_mmap_allocator`).
- **NaN poison:**
  - The `poison_allocator` without zeroing fills never-written cells with NaN.
  - The **skipping** `ref::attention` must stay finite with a correct mask (checks the mask).
  - The **dense** variant yields NaN on poisoned memory, as expected. This is the proof of why zeroing is required.
  - On zeroed buffers, the dense variant also stays finite, even with `n_kv_pad` 256 (checks the zeroing).
- **Sanitizers:** All tests run under ASan+UBSan (`-fno-sanitize-recover`). Registry, loader and parallel instances additionally run under TSan.
- **Fuzzing** (`fuzz_state_read`, `fuzz_ops`, `fuzz_batch_init`, libFuzzer/clang) comes in v0.2. The golden files already serve as a future seed corpus.

### 13.8 Python and optional cross-check against llama.cpp

- **`tests/python`** (ctest label `python`; skipped without numpy), runs through the C facade `babe_kv_host.h` via ctypes:
  - fp16 bit-identical against `np.float16` (10⁶ values).
  - q8_0 against a numpy port of `quantize_row_q8_0_ref` **(tbv)**.
  - Board attention: create → decode_begin/apply → cpy/get_kv/mask via the loopback plugin, compared with numpy softmax with GQA.
- **`tests/crosscheck`:** option `BABE_KV_CROSSCHECK`, default off, **local only, not in CI**.
  1. **Without a model (v0.1):** `libggml-base.so` from llama-cpp-python via ctypes, with `ggml_fp32_to_fp16_row`, `quantize_row_q8_0_ref` and `ggml_quantize_chunk` **(tbv: export and names)**. *Done in M11: the names are exported; `ggml_quantize_chunk` is the reference path, the SIMD path is `quantize_row_q8_0` of `libggml-cpu.so`; results in `tests/crosscheck/README.md` (semantics.md S-92, S-93).*
     - f16 must be bit-identical.
     - For q8_0, two results are reported **separately**:
       - against `_ref`: should be bit-identical;
       - against the SIMD path (`ggml_quantize_chunk`/`set_rows` **(tbv)**): deviations of 1 LSB are counted and documented.
  2. **With a small local GGUF (v0.2):** Llama-like, SWA, Mamba, hybrid.
     - KV size from the log against `estimate_bytes` **(tbv: format of the log line)**.
     - The same operation sequence via `llama_memory_seq_rm/…/seq_pos_min/max` (or older `llama_kv_self_*` **(tbv)**); return values and positions are compared.
     - This settles: hybrid rule, SWA boundary `≥`/`>`, SWA size formula, the exact value in G-16, head heuristic, `seq_keep` stream scope, `seq_cp` with non-empty `dst`, `get_can_shift` values.
     - Parse `llama_state_seq_get_data` and check q8_0 rows against our quantization **(tbv: format)**.
  3. **Not comparable:** logits with our cache (no model graph) and byte identity of the state formats (deliberately different).

---

## 14. Build, CI, tooling

- **CMake:**
  - Version ≥ 3.24, `project(babe_kv VERSION 0.1.0 LANGUAGES C CXX)`, C++20 without extensions, C11, PIC.
  - `-fvisibility=hidden`; export via `GenerateExportHeader` (`BABE_KV_EXPORT`, empty with `BABE_KV_STATIC_DEFINE`).
  - Targets:

    | Target | Kind |
    |---|---|
    | `babe_kv` | static/shared, option `BABE_KV_SHARED`; contains the C facade |
    | `babe_kv_static_pic` | static, PIC, `BABE_KV_STATIC_DEFINE`; for plugins only |
    | `babe_kv_policies` | library |
    | `babe_kv_ref` | library |
    | `babe_kv_testkit` | tests only |
    | `babe_kv::plugin_sdk` | INTERFACE, plus CMake function `babe_kv_add_plugin` |
    | Plugins | via `babe_kv_add_plugin` (MODULE, version script, `--exclude-libs,ALL`, `--no-undefined`) |
    | Tools | `babe-kv-inspect`, `babe-kv-conformance` |

  - Plugin paths reach the test environment via `$<TARGET_FILE:…>`.
- **Options:** `BABE_KV_BUILD_TESTS`, `BABE_KV_WERROR`, `BABE_KV_SANITIZE=address;undefined|thread`, `BABE_KV_COVERAGE`, `BABE_KV_PYTHON_TESTS`, `BABE_KV_CROSSCHECK`, `BABE_KV_INSTALL_REF`, `BABE_KV_BENCHMARKS` (M11: `babe-kv-bench`, `docs/benchmarks.md`); v0.2 adds `BABE_KV_FUZZ`.
- **Warnings:** `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wnon-virtual-dtor -Wold-style-cast`. In Debug additionally `-D_GLIBCXX_ASSERTIONS -fno-omit-frame-pointer`.
- **Tests:** GoogleTest. First `find_package(GTest)`, otherwise FetchContent with a pinned version and `FETCHCONTENT_TRY_FIND_PACKAGE_MODE`. Offline: `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<pfad>`. CTest labels: `unit golden property conformance plugin python crosscheck`.
- **Presets:** `debug`, `release`, `asan-ubsan`, `tsan`, `coverage`.
- **GitHub Actions (v0.1):**

  | Job | Content |
  |---|---|
  | build-test | ubuntu-24.04 × {gcc-12, gcc-13, gcc-14, clang-18} × {Debug, Release} |
  | sanitizers | ASan+UBSan (gcc and clang), TSan (clang) |
  | lint | clang-format `--dry-run -Werror`, clang-tidy (bugprone, selection from cppcoreguidelines) |
  | coverage | gcovr as a **report** (target ≥ 90 % in `src/kv`, `src/core`, `src/composite`; hard limit only from v0.2) |
  | abi | build and load plugins from `frozen_v1_0/` and `future_v1_1/`; `nm -D` check |
  | install-test | `cmake --install`, then `examples/plugin_example` via `find_package` |
  | python | Python 3.13, numpy, pytest |
  | bench-smoke | M11: build `babe-kv-bench`, run every case once (`--smoke`), no timing gate |
  | nightly | property tests with 20 000 iterations |

  The crosscheck runs locally only (label `crosscheck`). v0.2 adds `abidiff`, fuzz smoke and nightly fuzzing.
- **Tools:**
  - `babe-kv-inspect`: plugin descriptor, caps, bindings, `supports` reason, selection rule; dump a state file.
  - `babe-kv-conformance <plugin.so>`.
  - `babe-kv-sim` (board flow with cell table) comes in v0.2; until then `examples/running_example.cpp` covers this.
- **Docs:** `design.md` (this plan), `llama-mapping.md`, `abi.md` (including pointer-array, stride and out-parameter rules), `state-format.md`, `semantics.md` (every deliberate deviation from llama.cpp with its associated test), `policies.md`.

---

## 15. Milestones in implementation order

**Scope cut v0.1:** M0–M11 with golden, property and conformance tests, PL-01…PL-16 and crosscheck item 1.

| M | Content | Done when |
|---|---|---|
| M0 | Repo `f-3-l-i-x/babe-kv-cache` (only after your approval), CMake, presets, CI, lint, license/NOTICE, docs skeleton; check local gcc version (≥ 12), settle GTest source | CI green with an empty test, all sanitizer jobs run |
| M1 | `types`, `error`, `dtype`, fp16, q8_0 (exact formula), allocators (`returns_zeroed`, `discard`), `buffer`, `tensor`, `ops`; `babe_kv_ref::attention` (dense + skipping) | fp16 exhaustive, q8_0, G-12 |
| M2 | `model_memory_spec` (`classify` incl. SWA-only/custom), `memory_params` + `validate`, `batch_view`, `ubatch`, `batch_allocr` (arena, split shapes), `chunk_sizes`, `kv_size_from_n_ctx` | G-03, G-04, unit batch |
| M3 | `memory_i` header (incl. `state_digest`, `detail::composable_i`), `kv_cells` (I1–I7), `kv_cache` metadata (prepare, find_slot, apply, seq_*, mask, streams, head rules) | G-05…G-10, G-13 (digest), unit kv_cells/kv_cache |
| M4 | Testkit: `shadow_model`, `op_generator`, `shrinker`, `engine_sim`, `poison_allocator` | G-14, P-MB (metadata), P-RING, P-ATOM (kv) |
| M5 | `kv_cache` data: `cpy`/`get`, `v_trans`, `n_kv_pad`, immediate stream copies, `toy_transformer`, tolerance calibration | G-01a/b/c, G-02, G-06 (bytes), G-11, P-EQ-1…5, P-ISO, P-MB (data), NaN poison/zeroing |
| M6 | Registry (bindings, cap check, `shared_ptr`), C ABI v1 (draft), SDK + `babe_kv_add_plugin`, `cabi_memory/mctx`, host trampolines, loader with process cache, loopback, `c_minimal_kv`, negative plugins, C facade, `babe-kv-inspect`, `babe-kv-conformance`, Python tests | Conformance (without C-10) for `kv` on all paths, PL-01…PL-16 (PL-02 without state part) |
| M7 | State I/O with envelope and trailer, `state_size`, K-shift (`init_update`, `ref::rope_shift_rows` for all dtypes, V5), `babe_kv_policies` (prompt_cache_reuse, context_shift, checkpoint_store, rollback_batch), golden state file | P-STATE, P-SHIFT, C-10, C-14, PL-02 (state), G-17 (`kv`) |
| M8 | `composite_memory` (pre-check of all `seq_*`, atomic partial `state_read`), `kv_cache_iswa` (split fallback, `get_can_shift`) | P-SWA-1/2, P-SWA-ATOM, P-ATOM (composite), G-16, G-17 (iSWA), conformance for `kv_iswa` |
| M9 | `memory_recurrent` (CoW, zeroing, complete `seq_rm` rule), `toy_recurrent` | P-REC, G-17 (recurrent), conformance |
| M10 | `memory_hybrid` (H1, atomic restore), `toy_hybrid` | G-15, P-HYB, G-17 (hybrid), conformance |
| M11 | Crosscheck item 1, deviations documented in `semantics.md` or fixed, benchmarks (`find_slot` at 128k cells, mask construction, `cpy_k` throughput), ABI 1.0 frozen (frozen header + `static_assert`), release v0.1.0 | all jobs green, 13.8 item 1 green locally |

**Rationale for the order:**
- The interface and the standard cache come first, because iSWA and hybrid build on them.
- The testkit is a separate milestone (M4) so that M3 stays lean.
- The tests of each milestone depend only on what has already been built: before M7, V1 is checked via `state_digest` instead of `state_write`.
- The ABI comes directly after the first complete cache (M6). That way all further variants run through loopback and the conformance suite from the start.
- Until the v0.1.0 tag, the ABI is considered a draft.

**v0.2 (afterwards):** fuzzing, `abidiff` baseline, `allow_unload`/`shutdown`, session files, crosscheck item 2 with GGUF models, `babe-kv-sim`, hard coverage limits, defrag, M-RoPE (`ext`), plugin children in composites, hybrid with mixed full/SWA attention.

---

## 16. Open questions for you (real decisions only)

1. **Repo:** Should `f-3-l-i-x/babe-kv-cache` be public or private? May I create it in M0?
2. **License:** MIT with NOTICE attribution to llama.cpp, since the logic is closely ported?
3. **Board corrections:** Do you agree that we (a) adopt the llama.cpp behavior for hybrid and recurrent models? Then `seq_rm(0, 9, -1)` returns `false`, and prompt caching needs checkpoints or a full recomputation. And (b) that the "512 MiB" on the board is read as `n_ctx = 4096` in total, while the cell example is read as 4096 cells per slot (`n_ctx` 8192)?
4. **Test framework and build network:** Is `libgtest-dev` installed locally, or may CMake download GoogleTest via FetchContent? Without either, we place a GoogleTest source locally (`FETCHCONTENT_SOURCE_DIR_GOOGLETEST`) or use doctest as a single header.
5. **Test models:** Are there small local GGUF models (Llama-like, SWA like Gemma, Mamba, hybrid like Granite/Jamba)? They are only needed for v0.2.
6. **Plugin trust:** Are explicit paths plus logging sufficient, or do you want hash pinning or signatures for `.so` files?
7. **Names and scope:** Are `babe::kv`, `babe_kv_`, the builtin names `kv`, `kv_iswa`, `recurrent`, `hybrid` and the scope cut v0.1/v0.2 (section 15) okay?

---

### Appendix: To be verified against llama.cpp 32da68d before or during implementation (tbv)

Resolved (M11): every item below and every (tbv) marker in this plan is mapped to the verified behaviour, its `semantics.md` entry and its tests in `deviations.md`.

- **Interface:** method list and status values of `llama_memory_i` and `llama_memory_context_i`.
- **`find_slot` and `apply_ubatch`:**
  - `slot_info`, head heuristic in `find_slot`, non-contiguous slots.
  - SWA cleanup in `apply_ubatch` (`seq_pos_max_rm`) and whether `prepare` reverts it.
- **Split:** `prepare` with backup and restore; split strategy per variant; split fallback in iSWA (`sequential = !unified`); shape of `n_seq_tokens`/`n_seqs` in the simple split.
- **`n_kv` and V layout:** `n_kv` padding; `v_trans = !flash_attn`; quantized V only with flash attention.
- **Size:** `kv_size` per stream versus `n_ctx_seq = n_ctx / n_seq_max`; default value of `kv_unified` in llama-server.
- **Sequence operations:**
  - Copies between streams.
  - Head jump-back in `seq_rm`; head reset after `seq_add`.
  - `pos_add` into negative; `pos_add` on shared cells.
  - `seq_keep` only in the stream of `s`.
  - `seq_cp` with non-empty `dst`.
- **Limits:** `LLAMA_MAX_SEQ`.
- **SWA:** size formula, boundaries of the window types, reuse in `find_slot` (only `seq_count == 1`), handling of pure SWA models, aggregation of `seq_pos_min/max` in iSWA and hybrid.
- **`get_can_shift`:** iSWA (size equality), recurrent (`true`), hybrid (attention child).
- **Recurrent:** `mem_size`, `seq_rm` rule including `seq < 0` and `seq ≥ size`, `seq_cp`/`s_copy`/`rs_z`, `seq_add` only on `tail.pos`, `seq_pos_min == seq_pos_max`, f32 only.
- **Hybrid:** order in `seq_rm`.
- **State:** state format, `PARTIAL_ONLY`, `state_read` clears the target sequence.
- **Server:** checkpoints and the "full prompt re-processing" detection; `n_past--` on a full hit; halving `n_batch` after a failure; `slot_prompt_similarity` (default 0.1).
- **Decode:** rollback in `decode`; `balloc` outlives the memory context.
- **Formats and numerics:** ggml type IDs (F32 0, F16 1, Q8_0 8); q8_0 rounding (`roundf`, `id = d ? 1/d : 0`) and differences in the SIMD path; K-shift for f16/quantized K (dequantize → rotate → requantize); RoPE modes NORM/NEOX.
- **Mask:** first `seq_id` of a token, ALiBi value, `GGML_KQ_MASK_PAD`.

---

## Changes after review

- **Correctness of the SWA cache:** new invariant I7 with cleanup of older positions in `apply_ubatch`; `prepare` backs up all touched cells (P-SWA-ATOM); split fallback; pure SWA models run through a single `kv_cache`.
- **Pending work becomes visible:** copies between streams happen immediately in `seq_cp`. A pending K-shift blocks `init_batch` and `state_write` (new contract V5). `get_can_shift` and the caps (`cap_seq_add` separate from `cap_shift`) follow llama.cpp; C-02 and C-09 are corrected per variant.
- **Atomicity of composites:** all `seq_*` are checked beforehand. `state_read(partial_only)` truncates the other child in the same call, so that H1/V4 always hold. On errors, both children are cleared. `rollback_batch` reports rejected sequences, `prompt_cache_reuse` handles the full hit and tries a checkpoint before clearing (G-17).
- **Sizes matching the board:** `kv_size_from_n_ctx` and the split of G-01 into a/b/c (512 MiB = `n_ctx` 4096 in total; the cell example corresponds to `n_ctx` 8192).
- **More robust C ABI:** descriptors as a pointer array, `struct_size` in all structs, strides and rules for out-parameters; mandatory and cap-bound pointers complete; `noexcept` host trampolines; clear UBatch lifetime via the arena of `batch_allocr`; sized `free`; `buffer_kind` is checked; tests PL-15 and PL-16.
- **Plugins for new model families:** vendor `layer_kind` and architecture bindings; the host checks the caps before `supports()`. The registry hands out `shared_ptr` and returns `unique_ptr`. A process-wide library cache ensures that the entry runs only once. A binding thread contract, export control via version script and `babe_kv_add_plugin`, loopback names `babe.loopback.*` with a shared `state_format_id`.
- **State and host integration:** length and CRC are in the trailer (streaming without buffering), plus `state_size`. A new C facade `babe_kv_host.h` for Python and the later engine. `init_ubatches` is internal instead of public.
- **Scope and plan sharpened:** fixed scope cut v0.1/v0.2 (fuzzing, `abidiff`, `allow_unload`, session files, crosscheck with models and `babe-kv-sim` come later). The testkit is a separate milestone, and the tests of each milestone match what has been built by then (`state_digest` before M7). gcc 12 is the minimum in the CI matrix, the crosscheck runs locally only, and the NaN poison and q8_0 specifications are made more precise.
