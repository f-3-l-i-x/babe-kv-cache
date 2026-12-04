#!/usr/bin/env python3
"""Generate tests/data/state_v1.bin, the golden state file G-17 (kv) that
freezes the state format (docs/plan.md 10.3, docs/state-format.md).

This script is an independent encoder of the format, written from
docs/state-format.md: the C++ test tests/golden/g17_state_test.cpp builds the
same cache through the library, saves it with save_state and compares the
bytes with this file; it also loads the file and checks the cells.

The cache (one unified stream, kv_size 8, n_seq_max 2, K f16, V f32):
  spec   model_memory_spec::transformer(2 layers, 1 KV head, head_dim 4),
         arch "golden-state", RoPE {n_rot 4, mode 0, 10000, 1}
  cells  0: pos 0 seqs {0,1}   1: pos 1 {0}   2: pos 2 {0}   3: pos 1 {1}
  data   K[il][c][d] = ((c*5 + d*3 + il*7) % 17 - 8) / 4   (exact in f16)
         V[il][c][d] = ((c*3 + d*7 + il*5) % 13 - 6) / 8
The whole memory is saved (seq -1, flags 0).

Usage: python3 -I tests/data/gen_state_v1.py [output]
Regenerate only for a deliberate format change (new state_format_id or
envelope version), together with docs/state-format.md.
"""
import pathlib
import struct
import sys
import zlib

N_LAYER, N_HEAD_KV, HEAD_DIM = 2, 1, 4
KV_SIZE, N_SEQ_MAX = 8, 2
F32, F16 = 0, 1
CELLS = [(0, [0, 1]), (1, [0]), (2, [0]), (1, [1])]


def fnv1a(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fingerprint() -> int:
    """model_memory_spec::fingerprint (docs/state-format.md, "Model fingerprint")."""
    arch = b"golden-state"
    s = b"babe_kv.model_memory_spec.v1"
    s += struct.pack("<Q", len(arch)) + arch
    s += struct.pack("<Q", N_LAYER)
    for _ in range(N_LAYER):
        # kind attn_full, n_head_kv, head_dim_k, head_dim_v, n_embd_r, n_embd_s, kv_reuse_from
        s += struct.pack("<IIIIIIi", 1, N_HEAD_KV, HEAD_DIM, HEAD_DIM, 0, 0, -1)
    s += struct.pack("<III", 0, 0, 1)  # swa none, n_swa, n_pos_per_token
    s += struct.pack("<BB", 1, 0)  # causal, alibi
    s += struct.pack("<Biiff", 1, 4, 0, 10000.0, 1.0)  # rope
    return fnv1a(s)


def params_digest(type_k: int, type_v: int, v_trans: bool) -> int:
    return fnv1a(b"babe_kv.state_params.v1" + struct.pack("<IIB", type_k, type_v, int(v_trans)))


def k_val(il: int, c: int, d: int) -> float:
    return ((c * 5 + d * 3 + il * 7) % 17 - 8) / 4.0


def v_val(il: int, c: int, d: int) -> float:
    return ((c * 3 + d * 7 + il * 5) % 13 - 6) / 8.0


def header() -> bytes:
    fid = b"babe.kv.1"
    h = b"BABEKV" + struct.pack("<I", 1)
    h += struct.pack("<I", len(fid)) + fid
    h += struct.pack("<Q", fingerprint())
    h += struct.pack("<I", 0)  # memory kind attention
    h += struct.pack("<Q", params_digest(F16, F32, False))
    h += struct.pack("<II", F16, F32)
    h += struct.pack("<III", KV_SIZE, N_SEQ_MAX, 1)  # kv_size, n_seq_max, n_stream
    h += struct.pack("<BBBB", 1, 0, 0, 0)  # unified, v_trans, has_ext, reserved
    h += struct.pack("<Ii", 0, -1)  # flags, seq
    return h


def payload() -> bytes:
    n_embd = N_HEAD_KV * HEAD_DIM
    p = struct.pack("<I", 1)  # n_stream
    p += struct.pack("<I", len(CELLS))
    for pos, seqs in CELLS:
        p += struct.pack("<iI", pos, len(seqs)) + b"".join(struct.pack("<i", s) for s in seqs)
    p += struct.pack("<IIII", 0, N_LAYER, 0, 0)  # v_trans, n_layer, n_rot_k, n_rot_v
    for il in range(N_LAYER):
        p += struct.pack("<iQ", F16, 2 * n_embd)
        for c in range(len(CELLS)):
            p += b"".join(struct.pack("<e", k_val(il, c, d)) for d in range(n_embd))
    for il in range(N_LAYER):
        p += struct.pack("<iQ", F32, 4 * n_embd)
        for c in range(len(CELLS)):
            p += b"".join(struct.pack("<f", v_val(il, c, d)) for d in range(n_embd))
    return p


def main() -> None:
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                       pathlib.Path(__file__).with_name("state_v1.bin"))
    h, p = header(), payload()
    blob = h + p + struct.pack("<QI", len(p), zlib.crc32(h + p) & 0xFFFFFFFF)
    out.write_bytes(blob)
    print(f"{out}: {len(blob)} bytes (header {len(h)}, payload {len(p)})")


if __name__ == "__main__":
    main()
