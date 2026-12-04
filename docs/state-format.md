# State format

This document describes the binary format of `state_write`/`state_read`
and of the host envelope around it (header, trailer with length and CRC-32).
It is based on `plan.md`, sections 6.2 ("State payload") and 10.3, and on the
verified llama.cpp layout (`llama-verification.md` part 1, 3.17); deviations
are listed in `semantics.md` (S-44, S-45). The payload of `kv` follows
llama.cpp's layout field by field; the envelope is babe's own, so a saved
state file is not a llama.cpp session file.

Everything is little-endian. Integers are written with their exact width;
tensor rows are written as stored (f32, f16 bit patterns, `block_q8_0`
blocks), which requires a little-endian host (`static_assert` in
`kv_cache.cpp`).

## Envelope

Written by the host, not by the implementation: `save_state(mem, spec,
params, io, seq, flags)` and `load_state(...)` in `include/babe_kv/state.hpp`.
The C facade (`babe_kv_state_write` / `_read` / `_size`) uses them, the raw
`memory_i::state_write` / `state_read` move the payload only.

```
header
  char[6]  magic "BABEKV"
  u32      envelope version (1)
  u32      length L of the format id (1..255), then L bytes of
           state_format_id (printable ASCII 0x20..0x7E, e.g. "babe.kv.1")
  u64      spec fingerprint (model_memory_spec::fingerprint, below)
  u32      memory kind (memory_info::kind: 0 attention, 1 attention_swa,
           2 recurrent, 3 hybrid, 4 custom)
  u64      params digest (below)
  u32      type_k, u32 type_v (dtype ids: f32 0, f16 1, q8_0 8)
  u32      kv_size, u32 n_seq_max, u32 n_stream     (informational)
  u8       unified (informational), u8 v_trans, u8 has_ext (0 in v0.1),
  u8       reserved (0)
  u32      flags (0, or 1 = state_partial_only)
  i32      seq (-1 = the whole memory, otherwise the written sequence)
payload    the implementation's bytes (state_write), any length
trailer
  u64      payload length in bytes
  u32      CRC-32 (IEEE, as zlib's crc32) over header and payload
```

The header has `66 + L` bytes (75 for `babe.kv.1`), the trailer 12.

The format id rule (`is_valid_state_format_id`: 1..255 bytes, each printable
ASCII) is the same on both sides: `write_state_header` and `save_state`
refuse another id with `invalid_arg` (`save_state` before the implementation
writes anything), the reader refuses it with `state_format`, and
`memory_registry::add` and the plugin descriptor check refuse such an id at
registration (docs/abi.md), so no memory can save a state that no memory can
load.

**Writing** streams: the header is emitted when the implementation writes
its first payload byte (or at the end for an empty payload), so a
`state_write` that refuses at once (V5, `pending_update`) leaves the sink
untouched. The writer needs neither seek nor a second pass.
`saved_state_size` = header + `state_size` + 12.

**Reading** checks, in this order:
1. magic (`state_format`), version (`state_mismatch` for an unknown
   version), a well-formed header (`state_format`);
2. against the memory, before any payload byte is read, `state_mismatch`
   for: another `state_format_id`, memory kind, spec fingerprint or params
   digest (K/V types, `v_trans`), `has_ext`, other flags, a whole-memory
   state read into a sequence or a sequence state read as a whole memory.
   `kv_size`, `n_seq_max`, `n_stream` and `unified` are not compared; the
   payload checks what it needs. A sequence state may be read into another
   sequence (`seq >= 0` on both sides).
3. the payload through the implementation's `state_read`, which reads and
   checks everything first and then reaches its **commit point**
   (`io_read_i::commit_point`): there the envelope reads the trailer and
   compares length and CRC-32 (`state_format` on a mismatch). Only after the
   commit point does the memory change, so every error leaves it unchanged.
   A short read anywhere is `state_format` ("truncated").

Because the payload is streamed and the CRC-32 is only compared at the commit
point, damage **inside the payload** is reported by the first check that sees
it: damage that no longer parses is the implementation's error
(`state_format` for a malformed payload, but also `state_mismatch`, e.g. a
flipped `v_trans` gives "V layout differs", or `no_slot`, e.g. a damaged cell
count), and only damage that still parses reaches the commit point and is
`state_format` from the trailer. The memory is unchanged in every case.

Bytes after the trailer are not read: several states can follow each other
in one stream. `verify_state_blob` checks a complete state (header, length,
CRC-32) without a memory; `babe-kv-inspect --state FILE` prints it.

### Params digest

`state_params_digest(params)`: FNV-1a 64 (same constants as the fingerprint)
over the 23 ASCII bytes `babe_kv.state_params.v1`, then `u32 type_k`,
`u32 type_v`, `u8 v_trans`. These are the params the payload layout depends
on; the others are not part of it.

## Payload per implementation

### `kv`

`state_format_id` `"babe.kv.1"` (built-in `kv` and `babe.loopback.kv`).
The layout of `llama_kv_cache::state_write` at 32da68d:

```
u32 n_stream
per stream s:
  u32 cell_count
  (nothing more if cell_count == 0)
  per cell, in ascending cell index:
    i32 pos, u32 n_seq_id, i32 seq_id x n_seq_id
  u32 v_trans, u32 n_layer (layers of this cache), u32 n_rot_k (0), u32 n_rot_v (0)
  per layer (ascending global index):
    i32 k_type, u64 k_row_size = row_bytes(type_k, n_embd_k_gqa(il)),
    the K rows of the cells (cell_count x k_row_size)
  if !v_trans, per layer:
    i32 v_type, u64 v_row_size = row_bytes(type_v, n_embd_v_gqa(il)), the V rows
  if v_trans, per layer:
    i32 v_type, u32 element size, u32 n_embd_v_gqa(il),
    then for every dimension j < n_embd_v_gqa(il) the elements of the cells
```

Which cells: the whole memory (`seq = -1`) writes every occupied cell with
all its sequence ids. A sequence writes only the cells of that sequence, each
with `n_seq_id = 1` and the sequence id, and skips cells that are SWA-masked
for its last position (`is_masked_swa(pos, seq_pos_max(seq))`, no +1), so a
sliding-window cache saves only the window. Cells are written in index order
(as runs of consecutive cells); a transposed V writes `n_embd_v_gqa(il)`
dimensions, not the padded width of the tensor (S-35). `state_partial_only`
names the SWA part: on a cache without a window it writes nothing at all
(not even `n_stream`) and reading it changes nothing; a sliding-window cache
writes its full state.

Reading a **whole state** requires the same stream count; the cells go to
indices `0..cell_count-1` of their stream, heads become 0, every other byte
of the tensors is zeroed (like llama.cpp's `clear(true)`). Every cell needs
1..`n_seq_max` distinct sequence ids in `[0, n_seq_max)` of that stream.
Reading a **sequence state** into `seq` accepts any stream count (unified or
not, another `kv_size`); at most one stream block may hold cells. The target
sequence is cleared, then the cells are placed like one ubatch of `seq` by
`find_slot` (ring search from the head, also non-contiguous; SWA eviction and
the I7 purge as in a decode), and the stored sequence ids are replaced by
`seq`. Errors (S-44): `state_format` (malformed), `state_mismatch` (layer
count, `v_trans`, types, row or element sizes, rotation, stream count of a
whole state), `no_slot` (more cells than `kv_size`, or no room).

Writing with a pending K-shift throws `pending_update` (V5).

### `kv_iswa` (composite payload)

`state_format_id` `"babe.kv_iswa.1"` (built-in `kv_iswa` and
`babe.loopback.kv_iswa`); the envelope names memory kind `attention_swa`
and the fingerprint of the whole spec (both children's layers). The payload
of a composite is a list of tagged sections, one per child:

```
u32 n_sections
per section:
  u32 tag        (kv_iswa: 1 = base cache, 2 = SWA cache)
  u64 n_bytes
  the child's payload (n_bytes, the "babe.kv.1" layout above)
```

`state_all` writes every child in child order (base, then SWA);
`state_partial_only` writes the SWA section only (the base cache has no
partial part). A sequence state of the SWA cache holds only the window of the
sequence's last position, the base section every cell of the sequence.

Reading checks the section count against the flags, every tag and length
(`state_format`), stages every child's payload completely (reads and checks
it and simulates the placement of its cells), then announces the commit
point once and commits all children; any error leaves every child unchanged
(S-55). Reading `state_partial_only` restores the SWA cache and, in the same
call, removes from the base cache every position behind the restored last
position of each affected sequence (`seq_rm(seq, p_ckpt + 1, -1)`; a
sequence without cells is removed from the base cache too), so a checkpoint
restore leaves both children consistent. The base cache must hold every
restored sequence at least up to its restored last position; otherwise (a
checkpoint read into an empty, another or a shortened sequence) the read
fails with `state_mismatch` and changes nothing (S-63).

Golden files: `tests/data/state_v1_iswa.bin` (whole memory, both sections,
SWA cells out of position order) and `state_v1_iswa_partial.bin` (a
`state_partial_only` sequence state, the SWA section of a checkpoint), from
the same independent encoder `tests/data/gen_state_v1.py`; `save_state` must
reproduce them byte for byte (`G17StateIswa.*`).

### `recurrent`

`state_format_id` `"babe.recurrent.1"` (built-in `recurrent` and
`babe.loopback.recurrent`); the envelope names memory kind `recurrent`. The
layout of `llama_memory_recurrent::state_write` at 32da68d (llama-verification.md
part 2, B11):

```
u32 cell_count
per cell, in ascending cell index:
  i32 pos, u32 n_seq_id, i32 seq_id x n_seq_id     (n_seq_id = 0 in a sequence state)
u32 s_trans (0), u32 n_layer (every layer of the model, also those without memory)
per recurrent layer (ascending global index):
  i32 r_type (0 = f32), u64 r_row_size = 4 * n_embd_r(il), the r rows of the cells
per recurrent layer:
  i32 s_type (0 = f32), u64 s_row_size = 4 * n_embd_s(il), the s rows of the cells
```

Which cells: the whole memory (`seq = -1`) writes every occupied cell with
all its sequence ids (ascending); a cell shared by several sequences (after
`seq_cp`) is written once. A sequence writes the cell of its state (0 or 1
cells) without ids. The data header is written also for `cell_count == 0`.
`state_partial_only` is the full state: the recurrent state is the part a
checkpoint needs (the plan's "partial == full").

Reading a **whole state** clears the memory and the tensors (llama.cpp's
`clear(true)`), places the cells at `0..cell_count-1` with their ids, rebuilds
the tails and sets the head to 0. Every cell needs 1..`n_seq_max` distinct
ids in `[0, n_seq_max)`, and no sequence may appear in two cells. Reading a
**sequence state** into `seq` accepts at most one cell: the target's state is
dropped (also for an empty state), and the cell is placed like a ubatch of one
token of `seq` (the next empty cell from the head). Errors (S-67):
`state_format` (malformed: positions outside `[0, max_pos]`, ids, two cells in
a sequence state), `state_mismatch` (`s_trans`, layer count, r/s type or row
size), `no_slot` (`cell_count > size`). Every failure leaves the memory
unchanged (staged read, S-44); a composite can stage it
(`composable_i::stage_state_read`).

Golden files (M9): `tests/data/state_v1_recurrent.bin` (whole memory: a
state at position 6 of sequence 0 and a state at 3 shared by sequences 1 and
2, in a model with a layer without memory, so `n_layer` is 3 and two layers
write rows) and `state_v1_recurrent_seq.bin` (sequence 1 with
`state_partial_only`: one cell without ids), from the same independent
encoder `tests/data/gen_state_v1.py`; `save_state` must reproduce them byte
for byte (`G17StateRecurrent.*`).

### `hybrid`

`state_format_id` `"babe.hybrid.1"` (built-in `hybrid` and
`babe.loopback.hybrid`); the envelope names memory kind `hybrid` and the
fingerprint of the whole spec (both children's layers). The payload is the
composite payload of `kv_iswa` (tagged sections, one per child) with the
sections

```
tag 1 = attention child  (the "babe.kv.1" layout above)
tag 2 = recurrent child  (the "babe.recurrent.1" layout above)
```

`state_all` writes both sections in this order (llama.cpp writes the
attention part, then the recurrent part, C5). `state_partial_only` writes the
recurrent section only; if every attention layer is `attn_swa` (one
attention cache with the window), it writes the attention section as well,
which then holds the window of each sequence (like the SWA cache of
`llama_memory_hybrid_iswa`).

Reading stages both sections completely, announces the commit point once and
commits both children; any error leaves both children unchanged (S-78).
Reading `state_partial_only` restores the recurrent state at its position
`p_ckpt` and, in the same call, removes from the attention child every
position behind it (`seq_rm(seq, p_ckpt + 1, -1)`; a sequence without a state
is removed from the attention child too), so that both children end every
sequence at the same position (invariant H1) right after the read. The
attention child must hold the restored sequence up to and including
`p_ckpt`; otherwise (a checkpoint read into an empty, another or a shortened
sequence, or a sequence whose position `p_ckpt` was removed) the read fails
with `state_mismatch` and changes nothing (S-63, S-78). A whole or sequence
state whose two sections end a sequence at different positions fails the
same way.

Golden files (M10): `tests/data/state_v1_hybrid.bin` (whole memory: the
attention section with the cells of sequence 0 and the cells shared by
sequences 1 and 2, the recurrent section with `n_layer` 4, the shared state
once) and `state_v1_hybrid_partial.bin` (a `state_partial_only` sequence
state: the recurrent section of a checkpoint), from the same independent
encoder `tests/data/gen_state_v1.py`; `save_state` must reproduce them byte
for byte (`G17StateHybrid.*`).

## Trailer

`u64` payload length and `u32` CRC-32 over header and payload (see
"Envelope"). The length lets a reader detect an implementation that reads
fewer bytes than were written; the CRC detects damage that still parses.

## Partial states (`state_partial_only`)

`flags = 1` saves only the part that a checkpoint needs (llama.cpp
`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`): the SWA cache of an iSWA memory, the
recurrent part of a hybrid memory (plus the window of a pure-SWA attention
part). A plain `kv` cache without a window has no such part: its partial
payload is empty. For `recurrent` the partial payload is the full payload. A partial state can only be
read with the same flag (`state_mismatch` otherwise).

## Compatibility and `state_format_id`

A payload format is named by `memory_info::state_format_id` and the factory's
`state_format_id`. Implementations with the same id read each other's states
(built-in `kv` and the loopback plugin share `babe.kv.1`, PL-02); a plugin
without an id gets `<name>/1`. A change of a payload layout needs a new id; a
change of the envelope a new envelope version. The golden files (G-17, kv)
freeze `babe.kv.1` and envelope version 1: they are produced by the
independent encoder `tests/data/gen_state_v1.py`, and `save_state` must
reproduce each byte for byte (`G17State.*`, `Files/G17Layout.*`; the
`babe.kv_iswa.1` files: `G17StateIswa.*`; the `babe.recurrent.1` files:
`G17StateRecurrent.*`; the `babe.hybrid.1` files: `G17StateHybrid.*`), and
each must load with the expected cells and K/V elements:

| File | Covers |
|---|---|
| `state_v1.bin` | whole memory, one unified stream, K f16, V f32, one run of 4 cells with a shared cell (plan 10.3) |
| `state_v1_vtrans.bin` | transposed V (f16), layer widths 8 and 4, a hole (two cell runs): the element order per dimension and run |
| `state_v1_seq.bin` | a sequence state: only the cells of sequence 1, each with `n_seq_id = 1` and the id 1, three runs |
| `state_v1_streams.bin` | three stream blocks, the middle one empty (`cell_count = 0` only), q8_0 rows |
| `state_v1_iswa.bin` | `babe.kv_iswa.1`: both tagged sections of a `kv_iswa`, the SWA cells out of position order (M8) |
| `state_v1_iswa_partial.bin` | `babe.kv_iswa.1`, `state_partial_only` sequence state: the SWA section only (M8) |
| `state_v1_recurrent.bin` | `babe.recurrent.1`: whole memory, a shared state written once with both ids, a layer without memory (M9) |
| `state_v1_recurrent_seq.bin` | `babe.recurrent.1`, `state_partial_only` sequence state (the full state of one sequence, no ids) (M9) |
| `state_v1_hybrid.bin` | `babe.hybrid.1`: whole memory, the attention section with a run of sequence 0 and cells shared by sequences 1 and 2, the recurrent section with `n_layer` 4 and the shared state written once (M10) |
| `state_v1_hybrid_partial.bin` | `babe.hybrid.1`, `state_partial_only` sequence state of sequence 1: the recurrent section only (M10) |

Regenerate them only together with a deliberate format change:

```
python3 -I tests/data/gen_state_v1.py tests/data
```

### Model fingerprint

`model_memory_spec::fingerprint()` identifies the model's memory layout in a
saved state. It is the 64-bit FNV-1a hash (offset basis
`0xcbf29ce484222325`, prime `0x100000001b3`, `h ^= byte; h *= prime`) over the
following byte string. Integers are little-endian regardless of the host,
floats are their IEEE-754 bit pattern as `u32`, booleans one byte (0/1):

| Field | Encoding |
|---|---|
| tag | the 28 ASCII bytes `babe_kv.model_memory_spec.v1` (no length) |
| `arch` | `u64` byte length, then the bytes |
| `layers` | `u64` count, then per layer: `u32 kind`, `u32 n_head_kv`, `u32 head_dim_k`, `u32 head_dim_v`, `u32 n_embd_r`, `u32 n_embd_s`, `i32 kv_reuse_from` |
| `swa`, `n_swa`, `n_pos_per_token` | `u32` each |
| `causal`, `alibi` | `u8` each |
| `rope` | `u8` presence; if 1: `i32 n_rot`, `i32 mode`, `f32 freq_base`, `f32 freq_scale` |

Every field of the spec is covered, so two specs have the same input exactly
if all fields are equal (`-0.0f` and `+0.0f` or different NaN payloads in
`rope` count as different). Changing the encoding requires a new tag.
Reference values (pinned in `ModelSpecFingerprint.StableValues`):

| Spec | Fingerprint |
|---|---|
| `model_memory_spec{}` | `0xafe7ee364d79194d` |
| `transformer(32, 8, 128)` | `0xfbf96119294a2c65` |
| `transformer(32, 8, 128)` with `rope = {128, 0, 10000, 1}` | `0xed7b5265bc9c1259` |
