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
  state_v1_iswa.bin     kv_iswa (M8, "babe.kv_iswa.1"): whole memory, two
                        tagged sections (base, SWA) whose SWA cells are not
                        in position order
  state_v1_iswa_partial.bin  kv_iswa state_partial_only sequence state (a
                        context checkpoint): the SWA section only, holding
                        the window of the last position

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

state_v1_iswa.bin / state_v1_iswa_partial.bin: layers [attn_full, attn_swa],
  one KV head of 4 each, standard window n_swa 2, arch "golden-iswa",
  kv_size 8, n_seq_max 1, unified, n_ubatch 2 (SWA child: min(8, 2 + 2) = 4
  cells), K f16, V f32. Six tokens of sequence 0 at positions 0..5 in
  ubatches of 2: the base child holds cells 0..5 = pos 0..5; the SWA child
  (llama_kv_cache::find_slot / apply_ubatch: the third ubatch wraps to the
  cells of the masked positions 0 and 1) holds cells 0: pos 4, 1: pos 5,
  2: pos 2, 3: pos 3. The K/V rows depend on the position, not the cell:
  K[il][p][d] = k_val(il, p, d), V likewise. The partial file is sequence 0
  with flags 1: positions 4, 5 (the window of position 5), cells 0, 1.

state_v1_recurrent.bin / state_v1_recurrent_seq.bin (M9, "babe.recurrent.1"):
  layers [none, recurrent (n_embd_r 3, n_embd_s 5), recurrent (2, 4)], arch
  "golden-recurrent", no RoPE, memory kind 2, kv_size 8 (informational),
  n_seq_max 3, not unified (one stream), rs_size 0 (3 cells), K / V types f32.
  Sequence 0 decoded at positions 0..6 (cell 0), sequence 1 at 0..3 (cell 1),
  then seq_cp(1, 2): cells 0: pos 6 {0}   1: pos 3 {1,2}. The rows are set
  to r[il][c][d] = k_val(il, c, d) and s[il][c][d] = v_val(il, c, d) (il =
  the global layer index 1 or 2). The whole file holds both cells (the
  shared one once, with both ids); the sequence file is sequence 1 with
  flags 1 (state_partial_only, a checkpoint: the full state), one cell
  without ids.

state_v1_hybrid.bin / state_v1_hybrid_partial.bin (M10, "babe.hybrid.1"):
  layers [attn_full (1 KV head of 4), recurrent (3, 5), attn_full (1 KV head
  of 4), recurrent (2, 4)], arch "golden-hybrid", RoPE {4, 0, 10000, 1},
  memory kind 3, kv_size 8, n_seq_max 3, unified, K f16, V f32. Sequence 0
  decoded at positions 0..4, sequence 1 at 0..2, then seq_cp(1, 2): the
  attention child holds cells 0..4 = pos 0..4 {0}, 5..7 = pos 0..2 {1,2};
  the recurrent child cells 0: pos 4 {0}   1: pos 2 {1,2}. The attention rows
  are K[il][c][d] = k_val(il, c, d), V[il][c][d] = v_val(il, c, d) (il = the
  global layer index 0 or 2, c = the cell), the recurrent rows as in
  state_v1_recurrent.bin (il = 1 or 3). The whole file is the composite
  payload with the sections attn (tag 1: a "babe.kv.1" payload of the two
  attention layers) and recr (tag 2: a "babe.recurrent.1" payload with
  n_layer 4); the partial file is sequence 1 with flags 1 (a checkpoint):
  the recurrent section only, one cell without ids.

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


LAYER_NONE, ATTN_FULL, ATTN_SWA, RECURRENT = 0, 1, 2, 3
SWA_NONE, SWA_STANDARD = 0, 1


def fingerprint_layers(arch: str, layers: list, swa: int = SWA_NONE, n_swa: int = 0,
                       rope_n_rot: int = None) -> int:
    """model_memory_spec::fingerprint (docs/state-format.md, "Model fingerprint").
    layers: per layer (kind, n_head_kv, head_dim_k, head_dim_v, n_embd_r,
    n_embd_s); swa / n_swa: the window; rope_n_rot: RoPE {n_rot, mode 0,
    10000, 1} or None for a spec without RoPE."""
    a = arch.encode()
    s = b"babe_kv.model_memory_spec.v1"
    s += struct.pack("<Q", len(a)) + a
    s += struct.pack("<Q", len(layers))
    for kind, n_head_kv, hd_k, hd_v, n_r, n_s in layers:
        # kind, n_head_kv, head_dim_k, head_dim_v, n_embd_r, n_embd_s, kv_reuse_from
        s += struct.pack("<IIIIIIi", kind, n_head_kv, hd_k, hd_v, n_r, n_s, -1)
    s += struct.pack("<III", swa, n_swa, 1)  # swa, n_swa, n_pos_per_token
    s += struct.pack("<BB", 1, 0)  # causal, alibi
    if rope_n_rot is None:
        s += struct.pack("<B", 0)
    else:
        s += struct.pack("<Biiff", 1, rope_n_rot, 0, 10000.0, 1.0)  # rope
    return fnv1a(s)


def fingerprint(arch: str, heads: list, head_dim: int, kinds: list = None,
                swa: int = SWA_NONE, n_swa: int = 0) -> int:
    """The fingerprint of an attention spec: heads: n_head_kv per layer
    (head_dim for K and V); kinds: layer kinds (default all attn_full);
    RoPE {head_dim, 0, 10000, 1}."""
    layers = [(kinds[il] if kinds else ATTN_FULL, n, head_dim, head_dim, 0, 0)
              for il, n in enumerate(heads)]
    return fingerprint_layers(arch, layers, swa, n_swa, head_dim)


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
    fid = cfg.get("format_id", b"babe.kv.1")
    n_stream = cfg.get("n_stream", 1 if cfg["unified"] else cfg["n_seq_max"])
    h = b"BABEKV" + struct.pack("<I", 1)
    h += struct.pack("<I", len(fid)) + fid
    if "fingerprint" in cfg:
        fp = cfg["fingerprint"]
    else:
        fp = fingerprint(cfg["arch"], cfg["heads"], cfg["head_dim"], cfg.get("kinds"),
                         cfg.get("swa", SWA_NONE), cfg.get("n_swa", 0))
    h += struct.pack("<Q", fp)
    # memory kind (0 attention, 1 attention_swa, 2 recurrent)
    h += struct.pack("<I", cfg.get("kind", 0))
    h += struct.pack("<Q", params_digest(cfg["type_k"], cfg["type_v"], cfg["v_trans"]))
    h += struct.pack("<II", cfg["type_k"], cfg["type_v"])
    h += struct.pack("<III", cfg["kv_size"], cfg["n_seq_max"], n_stream)
    h += struct.pack("<BBBB", int(cfg["unified"]), int(cfg["v_trans"]), 0, 0)
    h += struct.pack("<Ii", cfg.get("flags", 0), cfg["seq"])  # flags, seq
    return h


def recurrent_payload(cfg: dict) -> bytes:
    """llama_memory_recurrent::state_write: the cells, then s_trans, n_layer
    (every layer of the model), the r rows of every recurrent layer, then the
    s rows; a sequence state writes its cell without ids."""
    cells = cfg["cells"]  # [(cell index, pos, [seq ids])]
    whole = cfg["seq"] == -1
    p = struct.pack("<I", len(cells))
    for _, pos, seqs in cells:
        ids = seqs if whole else []
        p += struct.pack("<iI", pos, len(ids)) + b"".join(struct.pack("<i", q) for q in ids)
    p += struct.pack("<II", 0, len(cfg["layers"]))  # s_trans, n_layer
    for is_s in (False, True):
        for il, (kind, _, _, _, n_r, n_s) in enumerate(cfg["layers"]):
            if kind != RECURRENT:
                continue
            n = n_s if is_s else n_r
            f = v_val if is_s else k_val
            p += struct.pack("<iQ", F32, 4 * n)
            for c, _, _ in cells:
                p += encode_row(F32, [f(il, c, d) for d in range(n)])
    return p


def payload(cfg: dict) -> bytes:
    if "layers" in cfg:
        return recurrent_payload(cfg)
    if "sections" in cfg:
        # composite payload: u32 n_sections, then per child u32 tag, u64
        # n_bytes and the child's babe.kv.1 payload
        p = struct.pack("<I", len(cfg["sections"]))
        for tag, child in cfg["sections"]:
            c = payload(child)
            p += struct.pack("<IQ", tag, len(c)) + c
        return p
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

    # kv_iswa: K/V rows by position; each child payload is a one-layer kv
    # payload of its own cells (layer il of the spec is the child's only layer)
    def iswa_child(il: int, cells: list) -> dict:
        pos_of = {c: p for c, p, _ in cells}

        def row(is_v: bool, child_il: int, s: int, c: int, n: int) -> bytes:
            del child_il, s
            f = v_val if is_v else k_val
            return encode_row(F32 if is_v else F16, [f(il, pos_of[c], d) for d in range(n)])

        return {"heads": [1], "head_dim": 4, "type_k": F16, "type_v": F32, "v_trans": False,
                "streams": [cells], "row": row}

    iswa = dict(base, arch="golden-iswa", heads=[1, 1], kinds=[ATTN_FULL, ATTN_SWA],
                swa=SWA_STANDARD, n_swa=2, kind=1, format_id=b"babe.kv_iswa.1", type_k=F16,
                type_v=F32, v_trans=False, n_seq_max=1,
                sections=[(1, iswa_child(0, [(c, c, [0]) for c in range(6)])),
                          (2, iswa_child(1, [(0, 4, [0]), (1, 5, [0]), (2, 2, [0]),
                                             (3, 3, [0])]))])
    iswa_partial = dict(iswa, flags=1, seq=0,
                        sections=[(2, iswa_child(1, [(0, 4, [0]), (1, 5, [0])]))])
    rec_layers = [(LAYER_NONE, 0, 0, 0, 0, 0), (RECURRENT, 0, 0, 0, 3, 5),
                  (RECURRENT, 0, 0, 0, 2, 4)]
    recurrent = dict(base, arch="golden-recurrent", layers=rec_layers,
                     fingerprint=fingerprint_layers("golden-recurrent", rec_layers),
                     kind=2, format_id=b"babe.recurrent.1", type_k=F32, type_v=F32,
                     v_trans=False, n_seq_max=3, unified=False, n_stream=1,
                     cells=[(0, 6, [0]), (1, 3, [1, 2])])
    recurrent_seq = dict(recurrent, flags=1, seq=1, cells=[(1, 3, [1, 2])])

    # hybrid: the attention child holds the global layers 0 and 2, the
    # recurrent child writes n_layer = 4 and the rows of layers 1 and 3
    hyb_layers = [(ATTN_FULL, 1, 4, 4, 0, 0), (RECURRENT, 0, 0, 0, 3, 5),
                  (ATTN_FULL, 1, 4, 4, 0, 0), (RECURRENT, 0, 0, 0, 2, 4)]
    attn_global = [0, 2]

    def hyb_attn_row(is_v: bool, child_il: int, s: int, c: int, n: int) -> bytes:
        del s
        f = v_val if is_v else k_val
        return encode_row(F32 if is_v else F16, [f(attn_global[child_il], c, d) for d in range(n)])

    hyb_attn = {"heads": [1, 1], "head_dim": 4, "type_k": F16, "type_v": F32, "v_trans": False,
                "row": hyb_attn_row,
                "streams": [[(0, 0, [0]), (1, 1, [0]), (2, 2, [0]), (3, 3, [0]), (4, 4, [0]),
                             (5, 0, [1, 2]), (6, 1, [1, 2]), (7, 2, [1, 2])]]}
    hyb_recr = {"layers": hyb_layers, "seq": -1, "cells": [(0, 4, [0]), (1, 2, [1, 2])]}
    hybrid = dict(base, arch="golden-hybrid", heads=[1, 1],
                  fingerprint=fingerprint_layers("golden-hybrid", hyb_layers, rope_n_rot=4),
                  kind=3, format_id=b"babe.hybrid.1", type_k=F16, type_v=F32, v_trans=False,
                  n_seq_max=3, unified=True, sections=[(1, hyb_attn), (2, hyb_recr)])
    hybrid_partial = dict(hybrid, flags=1, seq=1,
                          sections=[(2, dict(hyb_recr, seq=1, cells=[(1, 2, [1, 2])]))])
    return {"state_v1.bin": plain, "state_v1_vtrans.bin": vtrans, "state_v1_seq.bin": seq,
            "state_v1_streams.bin": streams, "state_v1_iswa.bin": iswa,
            "state_v1_iswa_partial.bin": iswa_partial,
            "state_v1_recurrent.bin": recurrent,
            "state_v1_recurrent_seq.bin": recurrent_seq,
            "state_v1_hybrid.bin": hybrid,
            "state_v1_hybrid_partial.bin": hybrid_partial}


def main() -> None:
    out_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
    for name, cfg in configs().items():
        h, p = header(cfg), payload(cfg)
        blob = h + p + struct.pack("<QI", len(p), zlib.crc32(h + p) & 0xFFFFFFFF)
        (out_dir / name).write_bytes(blob)
        print(f"{out_dir / name}: {len(blob)} bytes (header {len(h)}, payload {len(p)})")


if __name__ == "__main__":
    main()
