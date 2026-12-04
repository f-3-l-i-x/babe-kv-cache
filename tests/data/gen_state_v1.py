#!/usr/bin/env python3
"""Generate the golden state files G-17 (kv) that freeze the state format
(docs/plan.md 10.3, docs/state-format.md):

  state_v1.bin          whole memory, one unified stream, K f16, V f32,
                        one run of cells 0..3 (the file of plan 10.3)
  state_v1_vtrans.bin   whole memory, transposed V (K f16, V f16),
                        heterogeneous layer widths, a hole (two cell runs)
  state_v1_seq.bin      sequence state of sequence 1 (K f32, V f16): only
                        its cells, each with the saved id 1, three runs
  state_v1_streams.bin  whole memory with three streams (one per sequence),
                        the middle one empty, K and V q8_0

This script is an independent encoder of the format, written from
docs/state-format.md and llama_kv_cache::state_write_data (llama.cpp
32da68d): the C++ test tests/golden/g17_state_test.cpp builds the same caches
through the library, saves them with save_state and compares the bytes with
these files; it also loads every file and checks cells and K/V elements.

Common to all: RoPE {n_rot = head_dim, mode 0, 10000, 1}, causal, no SWA,
kv_size 8 (4 for the streams file). Cache contents (cell: pos {seqs}):

state_v1.bin: spec transformer(2 layers, 1 KV head, head_dim 4), arch
  "golden-state", n_seq_max 2, unified;
  cells 0: pos 0 {0,1}   1: pos 1 {0}   2: pos 2 {0}   3: pos 1 {1}
  K[il][c][d] = ((c*5 + d*3 + il*7) % 17 - 8) / 4   (exact in f16)
  V[il][c][d] = ((c*3 + d*7 + il*5) % 13 - 6) / 8
state_v1_vtrans.bin: arch "golden-vtrans", layer 0 2 KV heads, layer 1 one
  KV head of 4, n_seq_max 2, unified, v_trans; decoded at cells 0..4 as
  pos 0 {0}, 1 {0}, 2 {0}, 0 {1}, 1 {1}, then seq_rm(0, 1, 2) frees cell 1:
  cells 0: pos 0 {0}   2: pos 2 {0}   3: pos 0 {1}   4: pos 1 {1}
  K, V as above (c = cell index); V is written per dimension j < n_embd_v(il)
  over the runs [0, 1), [2, 5).
state_v1_seq.bin: transformer(2, 1, 4), arch "golden-seq", n_seq_max 2,
  unified; cells 0: pos 0 {0,1}  1: pos 1 {0}  2: pos 1 {1}  3: pos 2 {0}
  4: pos 2 {1}; sequence 1 is saved (cells 0, 2, 4, runs of one cell each).
state_v1_streams.bin: transformer(1, 1, 32), arch "golden-streams",
  kv_size 4, n_seq_max 3, not unified (3 streams); sequence 0 at cells 0, 1
  of stream 0 (pos 0, 1), sequence 2 at cell 0 of stream 2 (pos 0),
  stream 1 empty. Element d of the K/V row at (stream s, cell c) is q / 8 with
  q = +-127 for d == 0 (sign + for even c + s) and otherwise
  (c*13 + d*29 + il*7 + s*3 + (5 for V)) % 255 - 127, so each block_q8_0 has
  d = 0.125 (f16 0x3000) and qs = q exactly.

Usage: python3 -I tests/data/gen_state_v1.py [output directory]
Regenerate only for a deliberate format change (new state_format_id or
envelope version), together with docs/state-format.md.
"""
import pathlib
import struct
import sys
import zlib

F32, F16, Q8_0 = 0, 1, 8
EL_SIZE = {F32: 4, F16: 2}


def fnv1a(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fingerprint(arch: str, heads: list, head_dim: int) -> int:
    """model_memory_spec::fingerprint (docs/state-format.md, "Model fingerprint").
    heads: n_head_kv per layer (all attn_full, head_dim for K and V)."""
    a = arch.encode()
    s = b"babe_kv.model_memory_spec.v1"
    s += struct.pack("<Q", len(a)) + a
    s += struct.pack("<Q", len(heads))
    for n_head_kv in heads:
        # kind attn_full, n_head_kv, head_dim_k, head_dim_v, n_embd_r, n_embd_s, kv_reuse_from
        s += struct.pack("<IIIIIIi", 1, n_head_kv, head_dim, head_dim, 0, 0, -1)
    s += struct.pack("<III", 0, 0, 1)  # swa none, n_swa, n_pos_per_token
    s += struct.pack("<BB", 1, 0)  # causal, alibi
    s += struct.pack("<Biiff", 1, head_dim, 0, 10000.0, 1.0)  # rope
    return fnv1a(s)


def params_digest(type_k: int, type_v: int, v_trans: bool) -> int:
    return fnv1a(b"babe_kv.state_params.v1" + struct.pack("<IIB", type_k, type_v, int(v_trans)))


def k_val(il: int, c: int, d: int) -> float:
    return ((c * 5 + d * 3 + il * 7) % 17 - 8) / 4.0


def v_val(il: int, c: int, d: int) -> float:
    return ((c * 3 + d * 7 + il * 5) % 13 - 6) / 8.0


def q8_q(is_v: bool, il: int, s: int, c: int, d: int) -> int:
    if d == 0:
        return 127 if (c + s) % 2 == 0 else -127
    return (c * 13 + d * 29 + il * 7 + s * 3 + (5 if is_v else 0)) % 255 - 127


def encode_row(t: int, vals: list) -> bytes:
    if t == F32:
        return b"".join(struct.pack("<f", x) for x in vals)
    if t == F16:
        return b"".join(struct.pack("<e", x) for x in vals)
    raise ValueError(t)


def q8_row(is_v: bool, il: int, s: int, c: int, n: int) -> bytes:
    """block_q8_0 blocks of 32: f16 d, 32 x int8 (here d = 0.125 exactly)."""
    out = b""
    for b0 in range(0, n, 32):
        out += struct.pack("<e", 0.125)
        out += b"".join(struct.pack("<b", q8_q(is_v, il, s, c, d)) for d in range(b0, b0 + 32))
    return out


def row_bytes(t: int, n: int) -> int:
    return n // 32 * 34 if t == Q8_0 else n * EL_SIZE[t]


def runs(cells: list) -> list:
    """Half-open runs of consecutive cell indices."""
    out = []
    for c in cells:
        if out and out[-1][1] == c:
            out[-1][1] += 1
        else:
            out.append([c, c + 1])
    return out


def stream_block(cfg: dict, s: int, cells: list) -> bytes:
    """One stream of the kv payload; cells: [(cell index, pos, [seq ids])]."""
    p = struct.pack("<I", len(cells))
    if not cells:
        return p
    for _, pos, seqs in cells:
        p += struct.pack("<iI", pos, len(seqs)) + b"".join(struct.pack("<i", q) for q in seqs)
    heads, hd, tk, tv = cfg["heads"], cfg["head_dim"], cfg["type_k"], cfg["type_v"]
    v_trans = cfg["v_trans"]
    idx = [c for c, _, _ in cells]
    assert sum(b - a for a, b in runs(idx)) == len(idx)
    p += struct.pack("<IIII", int(v_trans), len(heads), 0, 0)  # v_trans, n_layer, n_rot_k/v
    for il, nh in enumerate(heads):
        n = nh * hd
        p += struct.pack("<iQ", tk, row_bytes(tk, n))
        for a, b in runs(idx):  # rows of each run
            for c in range(a, b):
                p += cfg["row"](False, il, s, c, n)
    for il, nh in enumerate(heads):
        n = nh * hd
        if not v_trans:
            p += struct.pack("<iQ", tv, row_bytes(tv, n))
            for a, b in runs(idx):
                for c in range(a, b):
                    p += cfg["row"](True, il, s, c, n)
            continue
        # transposed: element size, n_embd_v_gqa(il), then per dimension j
        # the elements of every run (llama.cpp: for j, for range)
        p += struct.pack("<iII", tv, EL_SIZE[tv], n)
        for j in range(n):
            for a, b in runs(idx):
                for c in range(a, b):
                    p += encode_row(tv, [v_val(il, c, j)])
    return p


def header(cfg: dict) -> bytes:
    fid = b"babe.kv.1"
    n_stream = 1 if cfg["unified"] else cfg["n_seq_max"]
    h = b"BABEKV" + struct.pack("<I", 1)
    h += struct.pack("<I", len(fid)) + fid
    h += struct.pack("<Q", fingerprint(cfg["arch"], cfg["heads"], cfg["head_dim"]))
    h += struct.pack("<I", 0)  # memory kind attention
    h += struct.pack("<Q", params_digest(cfg["type_k"], cfg["type_v"], cfg["v_trans"]))
    h += struct.pack("<II", cfg["type_k"], cfg["type_v"])
    h += struct.pack("<III", cfg["kv_size"], cfg["n_seq_max"], n_stream)
    h += struct.pack("<BBBB", int(cfg["unified"]), int(cfg["v_trans"]), 0, 0)
    h += struct.pack("<Ii", 0, cfg["seq"])  # flags, seq
    return h


def payload(cfg: dict) -> bytes:
    streams = cfg["streams"]
    p = struct.pack("<I", len(streams))
    for s, cells in enumerate(streams):
        p += stream_block(cfg, s, cells)
    return p


def kv_rows(is_v: bool, il: int, s: int, c: int, n: int, tk: int, tv: int) -> bytes:
    del s
    f = v_val if is_v else k_val
    return encode_row(tv if is_v else tk, [f(il, c, d) for d in range(n)])


def configs() -> dict:
    base = {"head_dim": 4, "kv_size": 8, "n_seq_max": 2, "unified": True, "seq": -1}
    plain = dict(base, arch="golden-state", heads=[1, 1], type_k=F16, type_v=F32,
                 v_trans=False,
                 streams=[[(0, 0, [0, 1]), (1, 1, [0]), (2, 2, [0]), (3, 1, [1])]])
    vtrans = dict(base, arch="golden-vtrans", heads=[2, 1], type_k=F16, type_v=F16,
                  v_trans=True,
                  streams=[[(0, 0, [0]), (2, 2, [0]), (3, 0, [1]), (4, 1, [1])]])
    # sequence 1 of cells 0: pos 0 {0,1}, 1: 1 {0}, 2: 1 {1}, 3: 2 {0}, 4: 2 {1}
    seq = dict(base, arch="golden-seq", heads=[1, 1], type_k=F32, type_v=F16, v_trans=False,
               seq=1, streams=[[(0, 0, [1]), (2, 1, [1]), (4, 2, [1])]])
    streams = dict(base, arch="golden-streams", heads=[1], head_dim=32, type_k=Q8_0,
                   type_v=Q8_0, v_trans=False, kv_size=4, n_seq_max=3, unified=False,
                   streams=[[(0, 0, [0]), (1, 1, [0])], [], [(0, 0, [2])]])
    for cfg in (plain, vtrans, seq):
        cfg["row"] = (lambda tk, tv: lambda is_v, il, s, c, n: kv_rows(is_v, il, s, c, n, tk, tv))(
            cfg["type_k"], cfg["type_v"])
    streams["row"] = q8_row
    return {"state_v1.bin": plain, "state_v1_vtrans.bin": vtrans, "state_v1_seq.bin": seq,
            "state_v1_streams.bin": streams}


def main() -> None:
    out_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
    for name, cfg in configs().items():
        h, p = header(cfg), payload(cfg)
        blob = h + p + struct.pack("<QI", len(p), zlib.crc32(h + p) & 0xFFFFFFFF)
        (out_dir / name).write_bytes(blob)
        print(f"{out_dir / name}: {len(blob)} bytes (header {len(h)}, payload {len(p)})")


if __name__ == "__main__":
    main()
