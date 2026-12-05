# Plugin C ABI v1

This document describes the stable C interface for memory plugins
(`include/babe_kv/c/babe_kv_types.h`, `include/babe_kv/c/babe_kv_plugin.h`), the
C++ helpers around it (`include/babe_kv/abi.hpp`), the plugin SDK
(`include/babe_kv/plugin_sdk.hpp`, `cmake/BabeKvPlugin.cmake`), the loader and
the registry. It is based on `plan.md`, section 11; the deliberate refinements
of the plan's header sketch are listed in `semantics.md` (S-39). The ABI was
a draft until M11, which **froze it as ABI 1.0** for the release v0.1.0
(next section), together with the host C facade (`babe_kv_host.h`).

## ABI 1.0 freeze and evolution

**What is frozen.** ABI 1.0 consists of the three public C headers
`babe_kv_types.h`, `babe_kv_plugin.h` and `babe_kv_host.h`:

- the plugin ABI (types, descriptor, vtables, host services, the entry point
  `babe_kv_plugin_entry_v1`), and
- the host C facade (its three structs, `BABE_KV_KIND_*` and its 55
  functions). The facade is frozen as well: it follows the same rules (plan
  11.5: fixed-width types, `struct_size`, status codes), and its users
  (Python `ctypes`, a cgo engine) bind to its symbols and layouts exactly as
  a plugin binds to the plugin ABI. It is versioned with the same
  `BABE_KV_ABI_MAJOR` / `BABE_KV_ABI_MINOR` (`babe_kv_abi_version()`).

Frozen are, for every struct, its size and alignment and the offset, size and
exact type of every field; the value of every constant (status codes, memory
status, dtypes, layer kinds, SWA types, log levels, `BABE_KV_MAX_SEQ`,
`BABE_KV_ERROR_MESSAGE_SIZE`, capability bits, `BABE_KV_PARAM_*`,
`BABE_KV_MODEL_*`, `BABE_KV_MASK_*`, `BABE_KV_STATE_*`, `BABE_KV_WHICH_*`,
`BABE_KV_KIND_*`, the `BABE_KV_<STRUCT>_V1_0_SIZE` macros, the entry symbol
name); the typedefs (`babe_kv_pos`, `babe_kv_seq_id`, `babe_kv_status`,
`babe_kv_plugin_entry_v1_fn`, `babe_kv_log_fn`) and the signature of every
function. The values are those of the LP64 Linux ABI (x86-64, aarch64).

**How it is enforced** (`tests/abi`, built and run in every CI job; the `abi`
job runs `AbiFreeze.*` explicitly):

| Piece | Role |
|---|---|
| `tests/abi/frozen_v1_0/include/babe_kv/c/*.h` | frozen copies of the three headers as of the freeze (never edited) |
| `tests/abi/abi_v1_0.def`, `tests/abi/host_v1_0.def` | freeze tables: one row per struct (size, alignment), field (offset, size, type), constant, typedef and function |
| `tests/abi/abi_freeze_c.c` | `_Static_assert` of every row in C11 (types through `__builtin_types_compatible_p`); compiled against the live headers and against the frozen copies. For string constants (the entry symbol name `BABE_KV_PLUGIN_ENTRY_V1_NAME`) C11 can only compare the length (`sizeof`); their content is checked by the C++ TU (`std::string_view` equality) and by the run-time comparison of the `NAME=value` rows |
| `tests/abi/abi_freeze_cpp.cpp` | the same in C++ (`static_assert`; `std::is_same_v` of every field, typedef and function type; standard layout, trivially copyable); compiled twice as well, the frozen declarations in a namespace of their own |
| `AbiFreeze.CAndCppAgreeOnTheLiveHeaders`, `AbiFreeze.CAndCppAgreeOnTheFrozenHeaders`, `AbiFreeze.LiveHeadersKeepEveryFrozenRow`, `AbiFreeze.LiveHeadersAreLayoutIdenticalWhileTheMinorIsZero`, `AbiFreeze.FrozenHeadersAreAbi10` | the four views (C or C++, live or frozen) computed by the compilers agree at run time |
| `AbiFreeze.HostFacadeExportsEveryV10Function` | `libbabe_kv_host.so` exports every function of `host_v1_0.def` and reports the live ABI version |
| `AbiFreeze.HostFacadeSonameFollowsTheAbiMajor` | the SONAME of the facade library (read from the ELF file) is `libbabe_kv_host.so.<BABE_KV_ABI_MAJOR>` |
| `AbiFreeze.FrozenFilesAreUnchanged` | SHA-256 of the frozen copies and the tables (`tests/abi/check_frozen.cmake`), so the freeze cannot be loosened by editing it |
| `babe_kv_test_frozen_v1_0` (`AbiVersions.PluginBuiltAgainstTheFrozenV10HeadersLoads`) | `c_minimal_kv` built against the frozen copies loads and works (PL-04) |
| `babe_kv_test_future_v1_1` (`AbiVersions.PluginOfAFutureMinorVersionLoads`) | a plugin one minor ahead of the headers (`BABE_KV_ABI_MINOR + 1`, appended fields, an unknown capability bit, a larger expected host API) loads (PL-16) |
| `babe_kv_bad_abi_major_2`, `babe_kv_bad_abi_major_2_layout` (`BadPlugins.AbiMajor2*`) | a descriptor of the next major (`BABE_KV_ABI_MAJOR + 1`) is refused without reading past `abi_minor` (PL-03) |

A drift of the live headers therefore fails the build with a static
assertion. `tests/plugin/abi_layout_*` checks sizes and offsets from the same
table next to the C++ enums of the core (PL-14).

**Versioning rules.**

- `BABE_KV_ABI_MAJOR` (1) / `BABE_KV_ABI_MINOR` (0). The major is part of the
  entry symbol (`babe_kv_plugin_entry_v1`) and of every descriptor
  (`abi_major`); a host loads only descriptors with its own major ("ABI major
  mismatch", PL-03). A host accepts every minor of its major, older and
  newer: compatibility comes from `struct_size`, not from `abi_minor`.
- **Compatible changes (minor bump, 1.x):** fields appended at the end of a
  struct (without raising its alignment), new capability bits, constants,
  flag bits, typedefs and facade functions. Every minor version adds a frozen
  copy of its own (`frozen_v1_<minor>`) and a table with the new rows only;
  the 1.0 copy and table stay as they are, and every older table keeps
  applying to newer headers (`sizeof` at least the frozen size, everything
  else equal).
- **Incompatible changes (major bump, 2.0):** removing, reordering, retyping
  or resizing a field; changing a constant or a signature; removing a
  function; giving a capability bit or a `reserved` field another meaning. A
  new major has a new entry symbol (`babe_kv_plugin_entry_v2`); a 1.x host
  reports such a library as "not a v1 plugin".
- **SONAME.** The facade library `libbabe_kv_host.so` takes its SONAME from
  the ABI major, not from the project version: `libbabe_kv_host.so.1` for
  every 1.x release (the file name still carries the project version, e.g.
  `libbabe_kv_host.so.0.1.0`). A binary linked against it (a cgo engine built
  with `-lbabe_kv_host`) records `NEEDED libbabe_kv_host.so.1` and keeps
  starting with every later 1.x library; the SONAME changes only with a new
  ABI major. The C++ library `libbabe_kv.so` is not covered by the freeze and
  keeps the SONAME `libbabe_kv.so.0.<minor>` of the project version.
- Receivers stay tolerant: a host ignores capability bits it does not know
  (`BABE_KV_CAP_ALL_V1_0` masks them, PL-16) and fields beyond the size it
  knows; a plugin reads `babe_kv_host_api` only up to `host->struct_size`; a
  caller of the facade sets `struct_size` of its out structs to the size it
  knows.
- For every struct the header defines `BABE_KV_<STRUCT>_V1_0_SIZE`: the size as
  of ABI 1.0 (`BABE_KV_SIZE_THROUGH(type, last v1.0 field)`). It is the smallest
  `struct_size` a 1.x receiver accepts. Today it equals `sizeof`; after an
  extension it stays at the 1.0 value, so an old plugin keeps loading and the
  new pointers read as NULL (PL-04).
- `reserved` fields are 0 in 1.0 and keep that meaning within major 1 (a
  minor appends instead).
- Comments of the live headers may be clarified; only declarations are
  frozen. The frozen copies keep the text of the freeze.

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
  LP64 compiler. Sizes, alignments, offsets and field types are frozen in
  `tests/abi/abi_v1_0.def` and checked by the C11 and the C++ compiler
  (PL-14, "ABI 1.0 freeze and evolution").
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

- A plugin that does not use the SDK and lets a C++ exception escape anyway is
  not unwound into the host's caller: every host call into a plugin goes
  through `plugin_call`, which logs the violation and calls `std::terminate`
  (semantics.md S-41, `RawThrowDeathTest.*`). A crashing plugin (`abort()`,
  a segmentation fault) ends the process: plugins run in-process, without
  isolation, in v0.1.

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
  destroyed, `apply`, `cpy_*` and the mask return false, `get_k` / `get_v`
  (`get_kv`) and `get_r` / `get_s` (`get_rs`) return an empty view,
  `cell` / `s_copy` (`recr_cell`) return -1 and `get_ubatch()` is empty,
  without calling the plugin (the plugin's context forwards to an allocator
  of its own, which never ends while the context lives).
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
- The process-wide cache is keyed by the `dlopen` handle (the mapped object),
  with a `(st_dev, st_ino)` fast path: the same file, also through a symlink
  or from a second registry, is opened once and its entry runs once. A file
  replaced at a path that is already loaded (rebuild, `mv` over it) is not
  loaded: `dlopen` returns the mapped object, and the loader returns the
  cached library with a warning instead of running the entry again (S-43). A
  library whose entry ran but failed the descriptor check stays in the cache
  with its error.
- The descriptor check reads nothing beyond `abi_minor` before `abi_major` is
  known to be 1: another major has another layout (S-43).
- `state_format_id` (or the default `<name>/1` when it is NULL) must be 1..255
  printable ASCII characters (0x20..0x7E), the rule of the state envelope
  (docs/state-format.md); an empty, longer or non-ASCII id (also one that
  comes from a non-ASCII plugin name) fails the descriptor check, so the
  plugin is refused at load time instead of failing on every save or load.
  `memory_registry::add` applies the same rule to in-process factories (S-51).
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
- The C ABI v1 has no counterpart of `composable_i::prepare_seq_op` /
  `prepare_apply`: the host adapter of a plugin memory uses their defaults
  (nothing is reserved in advance). A plugin used as the child of a
  composite (v0.2) can therefore still fail in `apply()` after another
  child applied, which breaks that composite context (semantics.md S-79);
  the built-in composites of v0.1 have only built-in children.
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
`babe.loopback.kv`, M8 `babe.loopback.kv_iswa` (format `babe.kv_iswa.1`),
M9 `babe.loopback.recurrent` (format `babe.recurrent.1`, caps
`RECURRENT | SEQ_CP | SHIFT | STATE_IO | SEQ_ADD | COMPOSABLE`) and M10
`babe.loopback.hybrid` (format `babe.hybrid.1`, the caps of the built-in
`hybrid`: `ATTN_FULL | ATTN_SWA | RECURRENT | SEQ_CP | SHIFT | STATE_IO |
UNIFIED | MULTI_STREAM | F16 | Q8_0 | SEQ_ADD | COMPOSABLE`, without
`PARTIAL_SEQ_RM`). The recurrent memory needed no ABI change: the context
hooks `has_recr_layer`, `recr_cell` (cell and copy source of a sequence of
the ubatch, -1 = zeroed) and `get_rs` (`BABE_KV_WHICH_R` / `_S`, the whole
`[n_embd, size]` f32 tensor) are part of v1.0 since M6, and a memory without
attention layers leaves the attention hooks NULL.
`LoopbackRecurrent.DirectInProcessAndDlopenAgree` and
`LoopbackRecurrent.StatesMoveBetweenAllPaths` compare a scripted recurrent
session and its states on the three paths. The hybrid memory needed no ABI
change either (no major or minor bump): a memory with both caps sets the
attention hooks and the recurrent hooks of the context vtable together, the
host forwards `attn()` and `recr()` of one context to them, the attention
hooks answer `has_attn_layer` only for attention layers and the recurrent
hooks `has_recr_layer` only for recurrent ones, and the host's L2 checks
cover both views. `LoopbackHybrid.DirectInProcessAndDlopenAgree` (slots,
K/V views, recurrent cells and copy sources, the `seq_rm` rule of C3 with
D3, the refused partial `seq_cp` and `seq_add`, kept contexts after L2) and
`LoopbackHybrid.StatesMoveBetweenAllPaths` (whole states and checkpoints)
compare the three paths.
`Loopback.DirectInProcessAndDlopenAgree` runs generated operation sequences
on the built-in, the in-process ABI and the `dlopen` path and compares every
observable result (status, ubatches, cells, masks, K/V bytes via
`state_digest`, the `state_write` payload, positions, errors); the generated
operations include state roundtrips and checkpoints through the host
envelope. `Loopback.StatesMoveBetweenBuiltinAndLoopback` loads a state of
each path into each other path (PL-02 state part: same `state_format_id`,
byte-identical payloads). The loopback `kv` has `CAP_STATE_IO` since M7.

## State I/O

`state_write` / `state_read` (`CAP_STATE_IO`) move the implementation's
payload through a host stream (`babe_kv_io`); the host writes the envelope
around it (header, trailer with length and CRC-32, `state-format.md`).
`state_read` must be atomic: a plugin reads and checks its complete payload
first and then announces its **commit point** with a read of 0 bytes and
`dst == NULL` (`io->read(io->user, NULL, 0)`), before it changes anything.
The host checks the envelope's trailer there and returns `E_STATE` if the
state is damaged; the plugin then returns that status and leaves the memory
unchanged. The SDK maps this to `io_read_i::commit_point()` (and never
forwards other reads of 0 bytes). A plugin that never announces a commit
point still works: the host checks the trailer after `state_read` returns
and, on a mismatch, clears the target (the sequence, or the whole memory)
before it reports `E_STATE` (semantics.md S-45 (5)). Status codes:
`E_STATE` (malformed or damaged, `state_format`), `E_STATE_MISMATCH`
(another model, format or layout), `E_NO_SLOT` (the cells do not fit),
`E_PENDING` (`state_write` with a pending K-shift, V5), `E_IO` (the stream
failed).

## C plugin `c_minimal_kv`

`plugins/c_minimal_kv` (`babe.c_minimal_kv`) is written in C11 against
`babe_kv_types.h` and `babe_kv_plugin.h` only: no SDK, no C++, no babe_kv
library (`babe_kv_add_plugin(... C_ONLY ...)` links only the header target
`babe_kv::c_abi`). It proves that the ABI carries no C++ assumptions (PL-01)
and serves as an example of a hand-written plugin:

- one unified stream of `kv_size` cells (a ring with non-contiguous slots),
  f32 K and V rows per full-attention layer, `split_simple` like
  `llama_kv_cache` with one stream;
- capabilities `ATTN_FULL | UNIFIED | SEQ_CP`; optional `state_digest` and
  `check_invariants`; no SWA, K-shift, state I/O or `init_full`;
- `supports()` explains every refusal (f16 / q8_0, several streams,
  `v_trans`, `require_contiguous`, other layer kinds);
- all memory comes from `babe_kv_host_api::alloc` (zero-filled), the host
  API is read only up to its `struct_size`;
- the semantics match the built-in `kv` (`seq_cp` overwrite rule S-19, head
  jump-back, error codes), so it passes the attention parts of the
  conformance suite (everything except C-10 and C-14; C-15 runs without its
  checkpoint and context-shift parts).

## Test plugins (`plugins/bad`)

| Library | Case | Expected result |
|---|---|---|
| `abi_major_2` | descriptor with `abi_major` 2 (PL-03) | `error(abi)` "ABI major mismatch" |
| `no_entry` | exports `babe_kv_plugin_entry_v2` only (PL-05) | `error(abi)` "not a v1 plugin" |
| `entry_null`, `entry_zero`, `entry_null_desc` | entry returns NULL / 0 descriptors / a NULL descriptor (PL-05) | `error(abi)` with the reason |
| `null_vtbl` | `memory_vtbl.destroy` is NULL (PL-05) | `error(abi)` naming the pointer |
| `cap_without_fn`, `fn_without_cap` | `CAP_SEQ_ADD` without `seq_add`; `seq_cp` without `CAP_SEQ_CP` (PL-05) | `error(abi)` naming capability and function |
| `undefined_sym` | unresolved symbol, linked without `--no-undefined` (PL-06) | `error(io)` with the `dlerror()` text |
| `throws` | SDK plugin whose operations throw (PL-08) | `E_INTERNAL` / `E_OOM` / the `babe::kv::error` code with the message; the process keeps running |
| `raw_throw` | non-SDK C++ plugin: an exception escapes, `clear` calls `abort()` (PL-08) | the process terminates (death tests) |
| `host_cb` | calls every host callback: log, alloc, io, shift, split (PL-15) | throwing or failing host callbacks become statuses |
| `frozen_v1_0` | `c_minimal_kv.c` built against the frozen copy of the ABI 1.0 headers (`tests/abi/frozen_v1_0`, PL-04) | loads and works; the frozen layout matches `tests/abi/abi_v1_0.def` |
| `future_v1_1` | plugin of the next minor (`abi_minor` = `BABE_KV_ABI_MINOR + 1`, i.e. 1.1 today): appended fields, capability bit 40, larger expected host API (PL-16) | loads; the host ignores the extra fields and the bit; the plugin uses only the services within the host's `struct_size` |

PL-14: `nm -D --defined-only` shows only `babe_kv_plugin_entry_v1` for every
plugin built with `babe_kv_add_plugin` (C and C++), and only `babe_kv_*` for
`libbabe_kv_host.so` (`PluginExports.*`).

## Conformance suite and tools

The checks C-01..C-14 of plan 13.5 and C-15 (engine policies, semantics.md
S-50) live in the library
`babe_kv_conformance` (`tools/conformance`) and run against any
`memory_factory`: in `ctest -L conformance` for the built-in `kv`, the
in-process ABI path, the `dlopen` loopback and `c_minimal_kv`, and through
the tool for any plugin:

```sh
babe-kv-conformance kv path/to/plugin.so      # every implementation of the library
babe-kv-conformance --impl acme.paged_kv --check C-13 -v path/to/plugin.so
babe-kv-conformance --list
```

A check whose capability or configuration the target does not support is
skipped with the reason (`-v`). Exit code 0 means no check failed.
`BABE_KV_CONFORMANCE_OPS` sets the number of model-based operations of C-13.

`babe-kv-inspect` lists the registered implementations (built-ins and the
plugins given with `--plugin`, each load logged) with version, origin,
state format, capabilities and bindings, and the ABI version of each
descriptor. With a model spec (`--model iswa`, `--layers
'30*attn_full,2*attn_swa'`, `--swa standard:4096`, `--type-k q8_0`, ...) it
prints the memory class, the required capabilities, `estimate_bytes`, the
registry's selection and, for every implementation, why it would or would
not be chosen (capabilities first, then `supports()`). `--state FILE` checks
a saved state (envelope header, length, CRC-32) and prints its header; with
a model spec it also says whether the state belongs to that model and K/V
layout.

## Host C facade (`babe_kv_host.h`)

A narrow C11 interface to the host side (plan 11.5) for Python (`ctypes`) and
a future engine (cgo). It follows the ABI rules: fixed-width types,
`struct_size` in every struct (out parameters as above), status codes and an
optional `babe_kv_error` buffer; no exception leaves a facade function.
Deviations from the plan sketch: semantics.md S-40. The facade is part of
the ABI 1.0 freeze (`tests/abi/host_v1_0.def`, semantics.md S-90): its
structs, constants and the signatures of its 55 functions are frozen, and
`libbabe_kv_host.so` must keep exporting every one of them.

| Group | Functions |
|---|---|
| library | `babe_kv_version`, `babe_kv_abi_version`, `babe_kv_status_name`, `babe_kv_set_log_callback` |
| spec helpers | `babe_kv_spec_classify`, `babe_kv_estimate_bytes`, `babe_kv_required_caps` |
| registry | `babe_kv_registry_create` (with built-ins), `_load_plugin` (explicit path, logged), `_count`, `_info` (`babe_kv_factory_info`), `_select` (chosen name and the rule / reasons), `_destroy` |
| instances | `babe_kv_create(reg, spec, params, impl)`, `babe_kv_create_from_plugin(path, name, spec, params)`, `babe_kv_info` (`babe_kv_memory_info`), `babe_kv_breakdown_get`, `babe_kv_destroy` |
| decode | `babe_kv_decode_begin` (`E_NO_SLOT` = `failed_prepare`), `_apply`, `_next`, `_ubatch`, `_end`; attention views `_has_attn_layer`, `_n_stream`, `_stream_tokens`, `_slot_indices`, `_get_n_kv`, `_cpy_kv`, `_get_kv`, `_set_input_kq_mask`; recurrent views `_has_recr_layer`, `_recr_cell`, `_get_rs` |
| update | `babe_kv_update(handle, shift_cb, optimize, &status)` (init_update + apply), `babe_kv_update_rope(handle, optimize, &status)` (the same with the built-in RoPE K-shift `rope_shift_fn` of the handle's spec), `babe_kv_get_can_shift` |
| sequences | `babe_kv_clear`, `_can_seq_rm` / `_seq_rm` (`OK` or `E_REFUSED`), `_seq_cp`, `_seq_keep`, `_seq_add`, `_seq_div`, `_seq_pos_range` |
| state, diagnostics | `babe_kv_state_write` / `_read` (`babe_kv_io`; with the host envelope, `state-format.md`; reads are atomic and may target another sequence), `_state_size` (exact bytes of `_state_write`), `_state_digest`, `_check_invariants` |
| numerics | `babe_kv_fp32_to_fp16_row`, `babe_kv_fp16_to_fp32_row`, `babe_kv_quantize_row_q8_0`, `babe_kv_dequantize_row_q8_0`, `babe_kv_rope_shift_rows` (the built-in K-shift of one stream) |

Lifetimes: a handle keeps its plugin library alive (it may outlive the
registry); a decode keeps its memory alive (`babe_kv_destroy` before
`babe_kv_decode_end` is allowed), but any mutating call on the handle makes
the views of a live decode stale (L1). One handle is used by one thread at a
time; registries are thread-safe.

Libraries: the facade is part of `babe_kv` (static or shared) and is also
built as `libbabe_kv_host.so`, which exports only the `babe_kv_*` functions
(version script `cmake/host.version.map`) over the static PIC core. The
Python tests load that library.

## Sanitizers and plugins

- **GCC (ASan + UBSan):** plugins built with `babe_kv_add_plugin` link the
  sanitizer runtimes dynamically (`libasan.so`, `libubsan.so`) and keep
  `--no-undefined`; test executables load them without extra settings. The
  `asan-ubsan` test preset sets `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:...`.
- **Clang:** Clang does not link sanitizer runtimes into shared objects, so
  `--no-undefined` is skipped for plugins in sanitizer builds (S-05); the
  runtime comes from the (instrumented) executable.
- **Non-instrumented hosts (Python):** an interpreter that `dlopen`s an
  instrumented `libbabe_kv_host.so` needs the runtime preloaded:
  `LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libstdc++.so)"`
  with `ASAN_OPTIONS=detect_leaks=0` (the interpreter does not free
  everything at exit); for Clang `clang -print-file-name=libclang_rt.asan-x86_64.so`.
  `tests/python/CMakeLists.txt` sets this up automatically for sanitizer
  builds.
- **Death tests** (`RawThrowDeathTest.*`) use the `threadsafe` style, which
  re-executes the test binary; they work under ASan and TSan.
