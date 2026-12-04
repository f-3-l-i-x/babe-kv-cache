# State format

This document describes the binary format of `state_write`/`state_read`
including the envelope and trailer (length, CRC). It is based on `plan.md`,
section 10.3 and the state parts of sections 6–9. The format is deliberately
not compatible with llama.cpp's session files.

## Envelope

## Payload per implementation

### `kv`

### `kv_iswa`

### `recurrent`

### `hybrid`

## Trailer

## Partial states (`state_partial_only`)

## Compatibility and `state_format_id`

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
