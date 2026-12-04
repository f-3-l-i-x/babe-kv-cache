"""The hybrid memory through the C facade (docs/plan.md section 9, 13.8): a
model that mixes attention and recurrent layers selects "hybrid"; seq_rm
follows llama.cpp's order (the recurrent part first, C3) with D3 for negative
ids (S-07, S-76); a partial seq_cp is refused (S-77); a checkpoint
(state_partial_only) holds only the recurrent part and its restore truncates
the attention part in the same call (S-78); the built-in and the loopback
implementation write the same bytes."""

import ctypes
import struct

import babe_kv_ctypes as bk
from test_facade import make, pos_range


def hyb_spec(n_seq_max=2, kv_size=64):
    """Layer 0 attention (2 KV heads of 4), layer 1 recurrent (r 3, s 4)."""
    spec = bk.Spec(2, 2, 4, kv_size, n_seq_max=n_seq_max, n_ubatch=16)
    l = spec.layers[1]
    l.kind = bk.LAYER_RECURRENT
    l.n_head_kv = l.head_dim_k = l.head_dim_v = 0
    l.n_embd_r, l.n_embd_s = 3, 4
    return spec


def decode(lib, h, seq, positions):
    """decode through the facade: apply only (the data is not needed here)."""
    n = len(positions)
    pos = (ctypes.c_int32 * n)(*positions)
    n_seq = (ctypes.c_int32 * n)(*([1] * n))
    row = (ctypes.c_int32 * 1)(seq)
    ptrs = (ctypes.POINTER(ctypes.c_int32) * n)(
        *([ctypes.cast(row, ctypes.POINTER(ctypes.c_int32))] * n))
    err = bk.new_error()
    d = ctypes.c_void_p()
    st = lib.babe_kv_decode_begin(h, n, pos, n_seq, ctypes.cast(ptrs, ctypes.c_void_p), None, 16,
                                  ctypes.byref(d), ctypes.byref(err))
    if st != bk.OK:
        return st
    while True:
        bk.check(lib, lib.babe_kv_decode_apply(d, ctypes.byref(err)), err)
        if lib.babe_kv_decode_next(d) != 1:
            break
    lib.babe_kv_decode_end(d)
    return bk.OK


def save(lib, h, seq, flags=bk.STATE_ALL):
    sink = bk.BytesSink()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_state_write(h, ctypes.byref(sink.io), seq, flags,
                                          ctypes.byref(err)), err)
    return bytes(sink.data)


def load(lib, h, blob, seq, flags=bk.STATE_ALL):
    src = bk.BytesSource(blob)
    err = bk.new_error()
    return lib.babe_kv_state_read(h, ctypes.byref(src.io), seq, flags, ctypes.byref(err)), err


def sections(blob):
    """Tags of the composite payload behind the envelope (docs/state-format.md)."""
    (id_len,) = struct.unpack_from("<I", blob, 10)
    off = 14 + id_len + 52
    (n,) = struct.unpack_from("<I", blob, off)
    off += 4
    tags = []
    for _ in range(n):
        tag, length = struct.unpack_from("<IQ", blob, off)
        tags.append(tag)
        off += 12 + length
    return blob[14:14 + id_len], tags


def test_hybrid_model_selects_hybrid(lib):
    spec = hyb_spec()
    kind = ctypes.c_uint32()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_spec_classify(spec.spec, ctypes.byref(kind), ctypes.byref(err)),
             err)
    assert kind.value == bk.KIND_HYBRID
    est = ctypes.c_uint64()
    bk.check(lib, lib.babe_kv_estimate_bytes(spec.spec, spec.params, ctypes.byref(est),
                                             ctypes.byref(err)), err)
    # K and V of 8 floats, 64 cells, 2 streams; r and s rows of 2 cells
    assert est.value == 2 * 8 * 4 * 64 * 2 + (3 + 4) * 4 * 2
    h = make(lib, spec)
    try:
        info = bk.MemoryInfo()
        info.struct_size = ctypes.sizeof(bk.MemoryInfo)
        bk.check(lib, lib.babe_kv_info(h, ctypes.byref(info), ctypes.byref(err)), err)
        assert info.name == b"hybrid"
        assert info.state_format_id == b"babe.hybrid.1"
        assert info.kind == bk.KIND_HYBRID
        assert info.can_shift == 1
    finally:
        lib.babe_kv_destroy(h)


def test_seq_rm_follows_the_recurrent_part(lib):
    h = make(lib, hyb_spec())
    err = bk.new_error()
    try:
        assert decode(lib, h, 0, list(range(60))) == bk.OK
        before = save(lib, h, -1)
        # the plan's example: after 60 tokens seq_rm(0, 9, -1) is refused and
        # both parts stay byte-identical
        for seq, p0, p1 in ((0, 9, -1), (0, 59, -1), (2, -1, -1), (-1, 0, 10), (-1, 3, -1)):
            assert lib.babe_kv_can_seq_rm(h, seq, p0, p1, ctypes.byref(err)) == bk.E_REFUSED
            assert lib.babe_kv_seq_rm(h, seq, p0, p1, ctypes.byref(err)) == bk.E_REFUSED
            assert save(lib, h, -1) == before, (seq, p0, p1)
        # a middle range: only the attention part loses it
        assert lib.babe_kv_seq_rm(h, 0, 10, 20, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 0) == (59, 59)
        # a partial copy is refused, a whole one shares the recurrent state
        assert lib.babe_kv_seq_cp(h, 0, 1, 0, 30, ctypes.byref(err)) == bk.E_UNSUPPORTED
        assert lib.babe_kv_seq_cp(h, 0, 1, -1, -1, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 1) == (59, 59)
        # every sequence: all or nothing (D3)
        assert lib.babe_kv_seq_rm(h, -1, -1, -1, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 0) == (-1, -1)
        assert pos_range(lib, h, 1) == (-1, -1)
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)
    finally:
        lib.babe_kv_destroy(h)


def test_checkpoint_restore_truncates_the_attention_part(lib):
    h = make(lib, hyb_spec())
    err = bk.new_error()
    try:
        assert decode(lib, h, 0, list(range(10))) == bk.OK
        ckpt = save(lib, h, 0, bk.STATE_PARTIAL_ONLY)
        assert sections(ckpt) == (b"babe.hybrid.1", [2])  # the recurrent section only
        assert sections(save(lib, h, 0)) == (b"babe.hybrid.1", [1, 2])
        assert decode(lib, h, 0, list(range(10, 25))) == bk.OK
        st, err = load(lib, h, ckpt, 0, bk.STATE_PARTIAL_ONLY)
        assert st == bk.OK, err.message
        assert pos_range(lib, h, 0) == (9, 9)
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)
        assert decode(lib, h, 0, [10, 11]) == bk.OK
        # into an empty sequence: refused, nothing changes (S-63)
        before = save(lib, h, -1)
        st, _ = load(lib, h, ckpt, 1, bk.STATE_PARTIAL_ONLY)
        assert st == bk.E_STATE_MISMATCH
        assert save(lib, h, -1) == before
    finally:
        lib.babe_kv_destroy(h)


def test_loopback_writes_the_builtin_bytes(lib, loopback_path):
    spec = hyb_spec()
    builtin = make(lib, spec)
    plug = ctypes.c_void_p()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_create_from_plugin(loopback_path, b"babe.loopback.hybrid",
                                                 spec.spec, spec.params, ctypes.byref(plug),
                                                 ctypes.byref(err)), err)
    try:
        for h in (builtin, plug):
            assert decode(lib, h, 0, list(range(7))) == bk.OK
            assert decode(lib, h, 1, list(range(3))) == bk.OK
            assert lib.babe_kv_seq_rm(h, 0, 2, 4, ctypes.byref(err)) == bk.OK
        blob = save(lib, builtin, -1)
        assert save(lib, plug, -1) == blob  # same state_format_id, same bytes
        fresh = make(lib, spec)
        try:
            st, err = load(lib, fresh, save(lib, plug, -1), -1)
            assert st == bk.OK, err.message
            assert save(lib, fresh, -1) == blob
        finally:
            lib.babe_kv_destroy(fresh)
    finally:
        lib.babe_kv_destroy(builtin)
        lib.babe_kv_destroy(plug)


# --- M10 part B: data through the facade, G-15, seq_keep ---------------------------

def kv_value(pos, il, d, which):
    return pos * 0.25 + il + d * (0.0625 if which == bk.WHICH_K else -0.125)


def rs_value(seq, pos, il, d, is_s):
    return ((seq * 31 + pos * 7 + il * 3) % 89) * 0.125 + d * (0.5 if is_s else 0.25)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class HybEngine:
    """decode through the facade like an engine of hyb_spec(): K/V rows of
    the attention layer 0 by position (cpy_kv), and every token folded into
    the rows of its set's cell in the recurrent layer 1 (get_rs). The
    expected recurrent rows of every sequence are kept independently."""

    N_EMBD = 8  # 2 KV heads of 4
    WIDTHS = {1: (3, 4)}  # il: (n_embd_r, n_embd_s)

    def __init__(self, lib, h):
        self.lib, self.h = lib, h
        self.expect = {}  # seq -> {(il, is_s): [floats]}

    def decode(self, seq, positions):
        lib = self.lib
        n = len(positions)
        pos = (ctypes.c_int32 * n)(*positions)
        n_seq = (ctypes.c_int32 * n)(*([1] * n))
        row = (ctypes.c_int32 * 1)(seq)
        ptrs = (ctypes.POINTER(ctypes.c_int32) * n)(
            *([ctypes.cast(row, ctypes.POINTER(ctypes.c_int32))] * n))
        err = bk.new_error()
        d = ctypes.c_void_p()
        st = lib.babe_kv_decode_begin(self.h, n, pos, n_seq, ctypes.cast(ptrs, ctypes.c_void_p),
                                      None, 8, ctypes.byref(d), ctypes.byref(err))
        if st != bk.OK:
            return st
        try:
            while True:
                bk.check(lib, lib.babe_kv_decode_apply(d, ctypes.byref(err)), err)
                self._write(d)
                if lib.babe_kv_decode_next(d) != 1:
                    break
        finally:
            lib.babe_kv_decode_end(d)
        return bk.OK

    def _write(self, d):
        lib = self.lib
        ub = bk.Ubatch()
        ub.struct_size = ctypes.sizeof(bk.Ubatch)
        assert lib.babe_kv_decode_ubatch(d, ctypes.byref(ub)) == bk.OK
        assert ub.equal_seqs == 1
        assert lib.babe_kv_decode_has_attn_layer(d, 0) == 1
        assert lib.babe_kv_decode_has_attn_layer(d, 1) == 0
        for which in (bk.WHICH_K, bk.WHICH_V):
            rows = (ctypes.c_float * (self.N_EMBD * ub.n_tokens))(
                *[kv_value(ub.pos[t], 0, e, which)
                  for t in range(ub.n_tokens) for e in range(self.N_EMBD)])
            tv = bk.TensorView()
            tv.struct_size = ctypes.sizeof(bk.TensorView)
            tv.dtype = bk.DTYPE_F32
            tv.data = ctypes.cast(rows, ctypes.c_void_p)
            tv.ne[:] = [self.N_EMBD, ub.n_tokens, 1, 1]
            tv.nb[:] = [4, 4 * self.N_EMBD, 4 * self.N_EMBD * ub.n_tokens,
                        4 * self.N_EMBD * ub.n_tokens]
            assert lib.babe_kv_decode_cpy_kv(d, 0, which, ctypes.byref(tv)) == bk.OK
        seq_ids = ctypes.cast(ub.seq_id, ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)))
        for s in range(ub.n_seqs):
            i0 = s * ub.n_seq_tokens
            q = seq_ids[i0][0]
            cell, copy = ctypes.c_int32(), ctypes.c_int32()
            assert lib.babe_kv_decode_recr_cell(d, ub.seq_idx[q], ctypes.byref(cell),
                                                ctypes.byref(copy)) == bk.OK
            state = {k: list(v) for k, v in self.expect.get(q, {}).items()}
            for il, (n_r, n_s) in self.WIDTHS.items():
                assert lib.babe_kv_decode_has_recr_layer(d, il) == 1
                for which, width in ((bk.WHICH_R, n_r), (bk.WHICH_S, n_s)):
                    v = bk.TensorView()
                    v.struct_size = ctypes.sizeof(bk.TensorView)
                    assert lib.babe_kv_decode_get_rs(d, il, which, ctypes.byref(v)) == bk.OK
                    r = ctypes.cast(v.data + cell.value * v.nb[1], ctypes.POINTER(ctypes.c_float))
                    key = (il, which == bk.WHICH_S)
                    want = state.setdefault(key, [0.0] * width)
                    assert [r[e] for e in range(width)] == want, "rows before the tokens"
                    for k in range(ub.n_seq_tokens):
                        p = ub.pos[i0 + k]
                        for e in range(width):
                            r[e] = f32(f32(r[e] * 0.5) + f32(rs_value(q, p, il, e, key[1])))
                            want[e] = r[e]
            self.expect[q] = state


def parse_sections(blob):
    """The tagged sections of a hybrid state behind the envelope: {tag: bytes}."""
    (id_len,) = struct.unpack_from("<I", blob, 10)
    off = 14 + id_len + 52
    end = len(blob) - 12
    (n,) = struct.unpack_from("<I", blob, off)
    off += 4
    out = {}
    for _ in range(n):
        tag, length = struct.unpack_from("<IQ", blob, off)
        off += 12
        out[tag] = blob[off:off + length]
        off += length
    assert off == end, "trailing bytes after the sections"
    return out


def parse_attn(p):
    """The attention section ("babe.kv.1", f32 K/V, one layer): per stream
    [(pos, ids)] and the K rows of the cells."""
    (n_stream,) = struct.unpack_from("<I", p, 0)
    off, streams = 4, []
    for _ in range(n_stream):
        (n,) = struct.unpack_from("<I", p, off)
        off += 4
        cells = []
        for _ in range(n):
            pos, n_ids = struct.unpack_from("<iI", p, off)
            off += 8
            cells.append((pos, list(struct.unpack_from(f"<{n_ids}i", p, off))))
            off += 4 * n_ids
        k_rows = []
        if n:
            v_trans, n_layer, _, _ = struct.unpack_from("<IIII", p, off)
            off += 16
            assert (v_trans, n_layer) == (0, 1)
            t, size = struct.unpack_from("<iQ", p, off)
            off += 12
            assert t == bk.DTYPE_F32
            for c in range(n):
                k_rows.append(list(struct.unpack_from(f"<{size // 4}f", p, off + c * size)))
            off += n * size + 12 + n * size  # K rows, then the V header and rows
        streams.append((cells, k_rows))
    assert off == len(p)
    return streams


def parse_recr(p):
    """The recurrent section ("babe.recurrent.1"): cells and {(il, is_s): rows}."""
    (n,) = struct.unpack_from("<I", p, 0)
    off, cells = 4, []
    for _ in range(n):
        pos, n_ids = struct.unpack_from("<iI", p, off)
        off += 8
        cells.append((pos, list(struct.unpack_from(f"<{n_ids}i", p, off))))
        off += 4 * n_ids
    s_trans, n_layer = struct.unpack_from("<II", p, off)
    off += 8
    assert (s_trans, n_layer) == (0, 2)  # every layer of the model
    rows = {}
    for is_s in (False, True):
        t, size = struct.unpack_from("<iQ", p, off)
        off += 12
        assert t == bk.DTYPE_F32
        rows[(1, is_s)] = [list(struct.unpack_from(f"<{size // 4}f", p, off + c * size))
                           for c in range(n)]
        off += n * size
    assert off == len(p)
    return cells, rows


def test_g15_through_the_facade(lib):
    # G-15: 60 tokens; seq_rm(0, 9, -1) is refused with both parts unchanged;
    # the checkpoint at 8 restores the state and truncates the attention part
    # in the same call; the decode continues behind it
    h = make(lib, hyb_spec(n_seq_max=1))
    eng = HybEngine(lib, h)
    err = bk.new_error()
    try:
        assert eng.decode(0, list(range(9))) == bk.OK
        ckpt = save(lib, h, 0, bk.STATE_PARTIAL_ONLY)
        state_at_8 = {k: list(v) for k, v in eng.expect[0].items()}
        assert eng.decode(0, list(range(9, 60))) == bk.OK
        before = save(lib, h, -1)
        assert lib.babe_kv_seq_rm(h, 0, 9, -1, ctypes.byref(err)) == bk.E_REFUSED
        assert save(lib, h, -1) == before
        sec = parse_sections(before)
        assert sorted(sec) == [1, 2]
        ((cells, k_rows),) = parse_attn(sec[1])
        assert [p for p, _ in cells] == list(range(60))
        rc, rows = parse_recr(sec[2])
        assert rc == [(59, [0])]
        assert rows[(1, False)][0] == eng.expect[0][(1, False)]
        assert rows[(1, True)][0] == eng.expect[0][(1, True)]
        # the checkpoint: the recurrent section of the state at 8
        assert sorted(parse_sections(ckpt)) == [2]
        st, err = load(lib, h, ckpt, 0, bk.STATE_PARTIAL_ONLY)
        assert st == bk.OK, err.message
        assert pos_range(lib, h, 0) == (8, 8)
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)  # H1
        sec = parse_sections(save(lib, h, -1))
        ((cells, k_rows),) = parse_attn(sec[1])
        assert [p for p, _ in cells] == list(range(9))  # truncated behind 8
        for (p, _), k in zip(cells, k_rows):
            assert k == [f32(kv_value(p, 0, e, bk.WHICH_K)) for e in range(8)]
        rc, rows = parse_recr(sec[2])
        assert rc == [(8, [0])]
        assert rows[(1, False)][0] == state_at_8[(1, False)]
        assert rows[(1, True)][0] == state_at_8[(1, True)]
        eng.expect[0] = state_at_8
        assert eng.decode(0, [9, 10]) == bk.OK
        assert pos_range(lib, h, 0) == (10, 10)
        # the whole sequence: both parts empty
        assert lib.babe_kv_seq_rm(h, 0, -1, -1, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 0) == (-1, -1)
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)
    finally:
        lib.babe_kv_destroy(h)


def test_seq_keep_drops_the_other_sequences_in_every_stream(lib):
    # one stream per sequence: the recurrent part drops the other states, so
    # the attention part drops their cells too (H1, S-77)
    h = make(lib, hyb_spec(n_seq_max=3))
    err = bk.new_error()
    try:
        for seq, n in ((0, 4), (1, 3), (2, 2)):
            assert decode(lib, h, seq, list(range(n))) == bk.OK
        bk.check(lib, lib.babe_kv_seq_keep(h, 0, ctypes.byref(err)), err)
        assert pos_range(lib, h, 0) == (3, 3)
        assert pos_range(lib, h, 1) == (-1, -1)
        assert pos_range(lib, h, 2) == (-1, -1)
        sec = parse_sections(save(lib, h, -1))
        streams = parse_attn(sec[1])
        assert [len(cells) for cells, _ in streams] == [4, 0, 0]
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)
    finally:
        lib.babe_kv_destroy(h)
