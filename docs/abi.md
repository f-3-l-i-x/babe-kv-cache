# Plugin C ABI v1

This document describes the stable C interface for memory plugins
(`include/babe_kv/c/babe_kv_types.h`, `include/babe_kv/c/babe_kv_plugin.h`), the
C++ helpers around it (`include/babe_kv/abi.hpp`), the plugin SDK
(`include/babe_kv/plugin_sdk.hpp`, `cmake/BabeKvPlugin.cmake`), the loader and
the registry. It is based on `plan.md`, section 11; the deliberate refinements
of the plan's header sketch are listed in `semantics.md` (S-39). Until the tag
v0.1.0 the ABI is considered a draft; with M11 it is frozen (frozen header and
`static_assert`s). The host C facade (`babe_kv_host.h`) follows in M6 part B.

## Versioning

- `BABE_KV_ABI_MAJOR` (1) / `BABE_KV_ABI_MINOR` (0). The major is part of the
  entry symbol (`babe_kv_plugin_entry_v1`) and of every descriptor
  (`abi_major`); a host loads only descriptors with its own major ("ABI major
  mismatch", PL-03).
- Compatible extensions (minor bump) only **append** fields to structs and
  define new capability bits. A host ignores capability bits it does not know
  (`BABE_KV_CAP_ALL_V1_0` masks them, PL-16) and fields beyond the size it
  knows; a plugin reads `babe_kv_host_api` only up to `host->struct_size`.
- For every struct the header defines `BABE_KV_<STRUCT>_V1_0_SIZE`: the size as
  of ABI 1.0 (`BABE_KV_SIZE_THROUGH(type, last v1.0 field)`). It is the smallest
  `struct_size` a 1.x receiver accepts. Today it equals `sizeof`; after an
  extension it stays at the 1.0 value, so an old plugin keeps loading and the
  new pointers read as NULL (PL-04).

## Entry point and export

```c
BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const*
babe_kv_plugin_entry_v1(const babe_kv_host_api* host, uint32_t* n);
```

- The only exported symbol. `babe_kv_add_plugin()` enforces this with the
  version script `cmake/plugin.version.map`, `-fvisibility=hidden
  -fvisibility-inlines-hidden` and `-Wl,--exclude-libs,ALL`; plugins are linked
  with `-Wl,--no-undefined` (not for Clang with sanitizers, S-05). PL-14 checks
  the export list of every C++ plugin with `nm -D --defined-only`
  (`tests/plugin/check_exports.cmake`).
- Returns an array of `*n` descriptor pointers (several implementations per
  library), all with static lifetime. The host calls the entry exactly once per
  library and process (process cache, PL-11). `host` is a static object of the
  host process.

## Structures and `struct_size`

- Every struct begins with `uint32_t struct_size`. Fields are fixed-width
  (`uint32_t` instead of `bool` and enums, `uint64_t` for sizes); padding is
  explicit (`reserved` fields, always 0), so the layout is the same for every
  LP64 compiler. Sizes and offsets are frozen in `tests/plugin/abi_layout.h`
  and checked by the C11 and the C++ compiler (PL-14).
- **Inputs** (host → plugin and plugin → host) are read with
  `cabi::read_struct`: `struct_size` below the v1.0 size is `E_ABI`; only
  `min(struct_size, sizeof)` bytes are read, the rest is zero.
- **Descriptor and vtables** are copied by the host up to their `struct_size`;
  pointers beyond it are NULL.

## Pointer arrays and strides

- The entry returns an **array of pointers** to descriptors, so descriptors can
  grow without changing the array stride.
- Arrays of structs carry an explicit stride: `babe_kv_model_spec::layers`
  (`layer_spec_size`) and `babe_kv_params::options` (`option_size`). Element
  `i` lies at `(const char*)array + i * stride`; a stride below the v1.0 size of
  the element is `E_ABI`.
- `babe_kv_ubatch` points into the arena of the host's `batch_allocr`; the
  arrays stay valid until the context created from them is destroyed (L2).
  `seq_idx` has `n_seq_idx` (= `BABE_KV_MAX_SEQ`) entries.

## Strides of tensor views

`babe_kv_tensor_view` uses the ggml convention: `ne[0]` is the innermost
dimension, `nb[i]` are byte strides, for q8_0 `nb[0]` is the block size (34).
`buffer_kind` 0 is host memory; every other value is reserved (GPU, v0.2) and
rejected by a v1 host (the view reads as `data == nullptr`). The mask's
`row_stride` counts elements, not bytes.

## Out parameters

The caller sets `out->struct_size`. The callee writes at most
`min(out->struct_size, own size)` bytes, stores that size in
`out->struct_size` and leaves everything beyond it untouched
(`cabi::write_out`). This applies to `babe_kv_ubatch` from the splitter and
`babe_kv_tensor_view` from `get_kv` / `get_rs`. Plain out pointers (`babe_kv_mctx**`,
positions, counters) are written only on success.

## Errors and status codes

| Status | Value | `babe::kv::errc` |
|---|---|---|
| `BABE_KV_OK` | 0 | `ok` |
| `BABE_KV_E_INVALID` | -1 | `invalid_arg` |
| `BABE_KV_E_NO_SLOT` | -2 | `no_slot` |
| `BABE_KV_E_UNSUPPORTED` | -3 | `unsupported` |
| `BABE_KV_E_REFUSED` | -4 | `refused` |
| `BABE_KV_E_OOM` | -5 | `oom` |
| `BABE_KV_E_STATE` | -6 | `state_format` |
| `BABE_KV_E_ABI` | -7 | `abi` |
| `BABE_KV_E_INTERNAL` | -8 | `internal` |
| `BABE_KV_E_PENDING` | -9 | `pending_update` |
| `BABE_KV_E_IO` | -10 | `io` |
| `BABE_KV_E_INVALID_BATCH` | -11 | `invalid_batch` |
| `BABE_KV_E_STATE_MISMATCH` | -12 | `state_mismatch` |

The mapping is one-to-one (`cabi::to_status` / `cabi::to_errc`); an unknown
negative value reads as `internal`. Functions with a `babe_kv_error*` argument
fill `code` and a NUL-terminated `message` (cut to the buffer); the pointer may
be NULL.

**Exceptions never cross the ABI, in either direction.**

- Plugin side (SDK): every trampoline catches everything: `std::bad_alloc` →
  `E_OOM`, `babe::kv::error` → its code, any other `std::exception` →
  `E_INTERNAL` with `what()`, anything else → `E_INTERNAL` "unknown exception"
  (PL-08). Only `abi::__forced_unwind` (thread cancellation) is rethrown.
- Host side: the callbacks the host hands out (splitter, io, shift, log, alloc)
  are trampolines that turn exceptions into a negative status (split
  functions, io, shift), NULL (alloc) or nothing (log); the message is kept in
  the adapter's `last_error()` and appended to the host's error as
  `[host: ...]` (PL-15).
- The host adapter (`cabi_memory`, `cabi_mctx`) maps results back:

  | ABI result | C++ result |
  |---|---|
  | `E_NO_SLOT` in `init_*` | a context with `memory_status::failed_prepare` |
  | `E_REFUSED` in `can_seq_rm` / `seq_rm` | `false` |
  | failure of `cpy_kv` / `get_kv` / `set_input_kq_mask` | `false` or a view with `data == nullptr`; nothing is thrown |
  | any other status | `error(to_errc(status), "<plugin>: <op> failed (<status>): <message>")` |
  | missing capability (NULL pointer) | `error(unsupported)`; `init_update` without `CAP_SHIFT` returns a `no_update` context |

## Descriptor checks (loader)

A descriptor is accepted only if (`check_descriptor`, plan 11.4 step 5):

- `abi_major == 1` and every `struct_size` (descriptor, both vtables) is at
  least the v1.0 size;
- `name` is not empty, `supports` and `create` are set;
- the required pointers are set: `destroy`, `init_batch`, `clear`,
  `can_seq_rm`, `seq_rm`, `seq_keep`, `seq_pos_range`, `get_info`; `status`,
  `apply`, `next`, `ubatch_index`;
- capabilities and pointers match **in both directions**: `CAP_SEQ_CP` ↔
  `seq_cp`, `CAP_SEQ_ADD` ↔ `seq_add`/`seq_div`, `CAP_SHIFT` ↔
  `init_update`/`get_can_shift`, `CAP_STATE_IO` ↔ `state_write`/`state_read`,
  `CAP_COMPOSABLE` ↔ `init_ubatches`, `CAP_ATTN_*` ↔ the eight attention
  functions of the context vtable, `CAP_RECURRENT` ↔ `has_recr_layer`,
  `recr_cell`, `get_rs`;
- bindings are well-formed (non-empty architecture names, layer kinds ≥
  `BABE_KV_LAYER_VENDOR_BEGIN`) and names are unique within the library.

The registry then checks the name rules (built-in names reserved, vendor
prefix `"<vendor>.<name>"`, unique) and binding conflicts (PL-09).

## Contexts and ubatches

- `init_batch` gets the host's `batch_allocr` as `babe_kv_splitter`. The
  plugin chooses the split (as in llama.cpp) and calls the split callbacks;
  `split_equal` takes `n_keep_tail` like `llama_batch_allocr::split_equal`.
  The splitter stays valid until the context is destroyed.
- `ubatch_index` of a context is the index of its current ubatch among the
  ubatches handed out since the plugin's last `split_reset`, or the index into
  the `init_ubatches` array; the host returns that ubatch from `get_ubatch()`.
  Contexts without a host ubatch (`init_full`, update, failed) report -1, and
  `get_ubatch()` is empty.
- The host enforces L2 itself: once its `batch_allocr` is re-initialised or
  destroyed, `apply`, `cpy_*` and the mask return false and `get_ubatch()` is
  empty, without calling the plugin.
- `init_update` passes the host's `shift_fn` as `babe_kv_shift_cb`; the plugin
  copies the struct, `user` stays valid until the context is destroyed. The
  RoPE parameters handed to the `shift_fn` are the host's copy of the spec's.
- The SDK reports a context with status `failed_prepare` as `E_NO_SLOT`
  (without a context).

## Lifetime and threads

- **Whoever creates, destroys:** instances and contexts belong to the plugin
  (`destroy` in the vtables), cache tensors too; views are valid until the
  next mutating call (L1). Error texts are written into the caller's buffer.
- A plugin library is never unloaded in v0.1 (`RTLD_NODELETE`, no `dlclose`;
  `shutdown` is reserved for `allow_unload` in v0.2). Every `cabi_memory`
  holds the library (`shared_ptr<plugin_library>`), so an instance may outlive
  the registry that created it (PL-10).
- One instance is not thread-safe; the host serializes per instance.
  Different instances may run in parallel. Entry, `supports` and `create` must
  be reentrant. The registry and the loader are thread-safe; the loader
  serializes loads, so concurrent loads of one file run the entry once (PL-12).
- `babe_kv_host_api::alloc` returns zero-filled memory (cache buffers must be
  zero, plan 4.2); `free` gets the requested size. The SDK routes the
  allocations of its instances through it (`memory_params::alloc` is not part
  of the ABI).

## Loading and trust

- Plugins are loaded only from paths passed explicitly
  (`memory_registry::load_plugin`, `plugin_library::open`). The path is made
  absolute and canonical; `dlopen` gets an absolute path and never searches
  (no `LD_LIBRARY_PATH`, no working directory). `load_plugins_from_env()` reads
  `BABE_KV_PLUGIN_PATH` (or another variable) only when called, via
  `secure_getenv`, and accepts absolute paths only.
- Every load attempt is logged (`babe::kv::log`, level info / warn) with the
  canonical path, the requested path and the outcome; a cache hit is logged at
  debug level.
- The process-wide cache is keyed by `(st_dev, st_ino)`: the same file, also
  through a symlink or from a second registry, is opened once. A library whose
  entry ran but failed the descriptor check stays in the cache with its error.
- Errors: `dlopen` failure (missing file, not an ELF, unresolved symbol) →
  `error(io)` with the `dlerror()` text (PL-06/07); missing entry symbol →
  `error(abi)` "not a v1 plugin"; entry returning NULL or 0 descriptors and
  every failed descriptor check → `error(abi)` with the reason (PL-05).

## SDK

```cpp
std::unique_ptr<babe::kv::memory_i> create_paged(const babe::kv::model_memory_spec&,
                                                 const babe::kv::memory_params&);
inline constexpr babe::kv::sdk::plugin_def paged_def{
    .name = "acme.paged_kv", .version = "1.0", .description = "paged KV cache",
    .caps = BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_SEQ_CP,
    .create = &create_paged};
BABE_KV_DEFINE_PLUGINS(babe::kv::sdk::descriptor<paged_def>())
```

- `sdk::descriptor<Def>()` builds the descriptor; the vtables
  (`make_memory_vtbl<Caps>()`, `make_mctx_vtbl<Caps>()`) set the cap-bound
  pointers exactly for the bits in `Def.caps`. The trampolines forward to the
  `memory_i` (and `memory_context_i` / `attn_context_i` / `recr_context_i`)
  of the instance; `init_ubatches` needs `detail::composable_i`.
- The same descriptor can be registered in-process without `dlopen`
  (`make_plugin_factory(sdk::descriptor<Def>(), nullptr, "in-process")`); this
  is the second path of the conformance suite.
- Build: `babe_kv_add_plugin(<target> SOURCES ...)` in
  `cmake/BabeKvPlugin.cmake`, which links `babe_kv::plugin_sdk`
  (= `babe_kv_static_pic`, export macro empty) and sets the export rules
  above. `BABE_KV_PLUGIN_NO_UNDEFINED=OFF` disables `--no-undefined` for other
  toolchains (S-05).

## Loopback plugin

`plugins/loopback` exports babe's own memories through the SDK as
`babe.loopback.*` with the built-ins' `state_format_id`; M6 provides
`babe.loopback.kv`, `kv_iswa`, `recurrent` and `hybrid` join with M8-M10.
`Loopback.DirectInProcessAndDlopenAgree` runs generated operation sequences
on the built-in, the in-process ABI and the `dlopen` path and compares every
observable result (status, ubatches, cells, masks, K/V bytes via
`state_digest`, positions, errors). The state part of PL-02 follows with the
state format in M7 (the loopback `kv` gets `CAP_STATE_IO` then).

## Host C facade (`babe_kv_host.h`)

Follows in M6 part B (plan 11.5).
