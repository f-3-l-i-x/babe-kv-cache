"""The recurrent memory through the C facade (docs/plan.md section 8, 13.8):
a model with only recurrent layers selects "recurrent"; an engine written
here in Python folds every token into the state rows of its cell (get_rs),
and an independent model of the expected states checks zeroing, copy-on-
write after seq_cp and the reorder; seq_rm follows the verified rule (S-66,
D3 for negative ids, S-07); the state payload "babe.recurrent.1" is parsed
independently (docs/state-format.md); and the built-in and the loopback
implementation write the same bytes."""

import ctypes
import struct

import babe_kv_ctypes as bk
from test_facade import make, pos_range

WIDTHS = ((3, 5), (2, 4))  # (n_embd_r, n_embd_s) per layer


def value(seq, pos, il, d, is_s):
    return ((seq * 31 + pos * 7 + il * 3) % 89) * 0.125 + d * (0.5 if is_s else 0.25)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class Engine:
    """decode through the facade; every token folds into the rows of its
    set's cell: x = x * 0.5 + value(first sequence, position, il, d). The
    expected rows of every sequence are kept independently (f32 rounding as
    in C)."""

    def __init__(self, lib, h, n_ubatch=8):
        self.lib, self.h, self.n_ubatch = lib, h, n_ubatch
        self.expect = {}  # seq -> {(il, is_s): [floats]}

    def decode(self, tokens, embd_all_ok=True):
        """tokens: [(pos, [seq ids])]; returns the status of decode_begin."""
        lib = self.lib
        n = len(tokens)
        pos = (ctypes.c_int32 * n)(*[p for p, _ in tokens])
        n_seq = (ctypes.c_int32 * n)(*[len(s) for _, s in tokens])
        rows = [(ctypes.c_int32 * len(s))(*s) for _, s in tokens]
        ptrs = (ctypes.POINTER(ctypes.c_int32) * n)(
            *[ctypes.cast(r, ctypes.POINTER(ctypes.c_int32)) for r in rows])
        out = (ctypes.c_int8 * n)(*([1] * n))
        err = bk.new_error()
        d = ctypes.c_void_p()
        st = lib.babe_kv_decode_begin(self.h, n, pos, n_seq, ctypes.cast(ptrs, ctypes.c_void_p),
                                      out, self.n_ubatch, ctypes.byref(d), ctypes.byref(err))
        if st != bk.OK:
            return st
        try:
            while True:
                bk.check(lib, lib.babe_kv_decode_apply(d, ctypes.byref(err)), err)
                self._fold(d)
                if lib.babe_kv_decode_next(d) != 1:
                    break
        finally:
            lib.babe_kv_decode_end(d)
        return bk.OK

    def _fold(self, d):
        lib = self.lib
        ub = bk.Ubatch()
        ub.struct_size = ctypes.sizeof(bk.Ubatch)
        assert lib.babe_kv_decode_ubatch(d, ctypes.byref(ub)) == bk.OK
        assert ub.equal_seqs == 1
        seq_ids = ctypes.cast(ub.seq_id, ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)))
        for s in range(ub.n_seqs):
            i0 = s * ub.n_seq_tokens
            seqs = [seq_ids[i0][k] for k in range(ub.n_seq_id[i0])]
            cell, copy = ctypes.c_int32(), ctypes.c_int32()
            u = ub.seq_idx[seqs[0]]
            assert lib.babe_kv_decode_recr_cell(d, u, ctypes.byref(cell),
                                                ctypes.byref(copy)) == bk.OK
            # the expected state before the tokens: the first sequence's
            # (also when shared: copied on write) or zeros for a new state
            state = {k: list(v) for k, v in self.expect.get(seqs[0], {}).items()}
            if not state:
                assert copy.value == -1, "a new state must be zeroed (s_copy -1)"
            for il, (n_r, n_s) in enumerate(WIDTHS):
                assert lib.babe_kv_decode_has_recr_layer(d, il) == 1
                for which, width in ((bk.WHICH_R, n_r), (bk.WHICH_S, n_s)):
                    v = bk.TensorView()
                    v.struct_size = ctypes.sizeof(bk.TensorView)
                    assert lib.babe_kv_decode_get_rs(d, il, which, ctypes.byref(v)) == bk.OK
                    assert v.dtype == bk.DTYPE_F32 and v.ne[0] == width
                    row = ctypes.cast(v.data + cell.value * v.nb[1],
                                      ctypes.POINTER(ctypes.c_float))
                    key = (il, which == bk.WHICH_S)
                    want = state.setdefault(key, [0.0] * width)
                    assert [row[e] for e in range(width)] == want, "rows before the tokens"
                    for k in range(ub.n_seq_tokens):
                        p = ub.pos[i0 + k]
                        for e in range(width):
                            row[e] = f32(f32(row[e] * 0.5) + f32(value(seqs[0], p, il, e,
                                                                       key[1])))
                            want[e] = row[e]
            for q in seqs:  # every sequence of the set shares the result
                self.expect[q] = state

    def drop(self, seq):
        self.expect.pop(seq, None)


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


def parse(blob, n_layer=2):
    """(format id, flags, seq, cells [(pos, ids)], rows {(il, 'r'|'s'): [[floats] per cell]})
    of a recurrent state, written from docs/state-format.md."""
    (id_len,) = struct.unpack_from("<I", blob, 10)
    fmt = blob[14:14 + id_len]
    hdr = 14 + id_len + 52
    (kind,) = struct.unpack_from("<I", blob, 14 + id_len + 8)
    assert kind == bk.KIND_RECURRENT
    flags, seq = struct.unpack_from("<Ii", blob, hdr - 8)
    p = blob[hdr:len(blob) - 12]
    (n,) = struct.unpack_from("<I", p, 0)
    off, cells = 4, []
    for _ in range(n):
        pos, n_ids = struct.unpack_from("<iI", p, off)
        off += 8
        ids = list(struct.unpack_from(f"<{n_ids}i", p, off))
        off += 4 * n_ids
        cells.append((pos, ids))
    s_trans, layers = struct.unpack_from("<II", p, off)
    off += 8
    assert (s_trans, layers) == (0, n_layer)
    rows = {}
    for name in ("r", "s"):
        for il in range(n_layer):
            t, size = struct.unpack_from("<iQ", p, off)
            off += 12
            assert t == bk.DTYPE_F32
            w = size // 4
            rows[(il, name)] = [list(struct.unpack_from(f"<{w}f", p, off + c * size))
                                for c in range(n)]
            off += n * size
    assert off == len(p), "the payload has trailing bytes"
    return fmt, flags, seq, cells, rows


def test_recurrent_model_selects_recurrent(lib):
    spec = bk.RecSpec(WIDTHS, n_seq_max=2)
    kind = ctypes.c_uint32()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_spec_classify(spec.spec, ctypes.byref(kind), ctypes.byref(err)),
             err)
    assert kind.value == bk.KIND_RECURRENT
    est = ctypes.c_uint64()
    bk.check(lib, lib.babe_kv_estimate_bytes(spec.spec, spec.params, ctypes.byref(est),
                                             ctypes.byref(err)), err)
    assert est.value == (3 + 5 + 2 + 4) * 4 * 2  # f32 rows of n_seq_max cells
    h = make(lib, spec)
    try:
        info = bk.MemoryInfo()
        info.struct_size = ctypes.sizeof(bk.MemoryInfo)
        bk.check(lib, lib.babe_kv_info(h, ctypes.byref(info), ctypes.byref(err)), err)
        assert info.name == b"recurrent"
        assert info.state_format_id == b"babe.recurrent.1"
        assert info.kind == bk.KIND_RECURRENT
        assert info.can_shift == 1
    finally:
        lib.babe_kv_destroy(h)


def test_states_zeroing_and_copy_on_write(lib):
    h = make(lib, bk.RecSpec(WIDTHS, n_seq_max=3))
    eng = Engine(lib, h)
    try:
        # two sequences interleaved: one equal split
        toks = []
        for i in range(5):
            toks += [(i, [0]), (i, [1])]
        assert eng.decode(toks) == bk.OK
        assert pos_range(lib, h, 0) == (4, 4)  # one position: the state's
        assert pos_range(lib, h, 1) == (4, 4)
        err = bk.new_error()
        bk.check(lib, lib.babe_kv_seq_cp(h, 0, 2, 1, 3, ctypes.byref(err)), err)  # range ignored
        eng.expect[2] = {k: list(v) for k, v in eng.expect[0].items()}
        before = save(lib, h, 0)
        # the copy goes on: copy-on-write, the original keeps its bytes
        assert eng.decode([(5, [2]), (6, [2])]) == bk.OK
        assert save(lib, h, 0) == before
        assert eng.decode([(5, [0])]) == bk.OK
        # the whole state against the independent model
        _, _, _, cells, rows = parse(save(lib, h, -1))
        assert sorted(ids[0] for _, ids in cells) == [0, 1, 2]
        for c, (pos, ids) in enumerate(cells):
            (q,) = ids
            assert pos == {0: 5, 1: 4, 2: 6}[q]
            for il in range(2):
                assert rows[(il, "r")][c] == eng.expect[q][(il, False)]
                assert rows[(il, "s")][c] == eng.expect[q][(il, True)]
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)
    finally:
        lib.babe_kv_destroy(h)


def test_shared_tokens_need_embd_all(lib):
    # a token of two sequences: the sequential equal split cannot take it
    h = make(lib, bk.RecSpec(WIDTHS, n_seq_max=2))
    eng = Engine(lib, h)
    try:
        d0 = ctypes.c_uint64()
        err = bk.new_error()
        bk.check(lib, lib.babe_kv_state_digest(h, ctypes.byref(d0), ctypes.byref(err)), err)
        assert eng.decode([(0, [0, 1]), (1, [0, 1])]) == bk.E_NO_SLOT  # failed_prepare
        d1 = ctypes.c_uint64()
        bk.check(lib, lib.babe_kv_state_digest(h, ctypes.byref(d1), ctypes.byref(err)), err)
        assert d0.value == d1.value
    finally:
        lib.babe_kv_destroy(h)


def test_seq_rm_rule(lib):
    h = make(lib, bk.RecSpec(WIDTHS, n_seq_max=2))
    eng = Engine(lib, h)
    err = bk.new_error()
    try:
        assert eng.decode([(i, [0]) for i in range(8)]) == bk.OK  # state at 7
        before = save(lib, h, -1)
        for p0, p1, ok, gone in ((7, -1, False, False),   # a cut at the state
                                 (3, -1, False, False),   # a suffix cut through it
                                 (8, -1, True, False),    # behind it: no change
                                 (0, 5, True, False),     # a prefix before it: no change
                                 (2, 4, True, False)):    # a middle range: no change
            st = lib.babe_kv_seq_rm(h, 0, p0, p1, ctypes.byref(err))
            assert lib.babe_kv_can_seq_rm(h, 0, p0, p1, ctypes.byref(err)) == st
            assert st == (bk.OK if ok else bk.E_REFUSED), (p0, p1)
            assert save(lib, h, -1) == before, (p0, p1)
            assert pos_range(lib, h, 0) == (7, 7)
        # seq >= n_seq_max: refused (plan 8); seq < 0: all or nothing (D3)
        assert lib.babe_kv_seq_rm(h, 2, -1, -1, ctypes.byref(err)) == bk.E_REFUSED
        assert lib.babe_kv_seq_rm(h, -1, 3, -1, ctypes.byref(err)) == bk.E_REFUSED
        assert save(lib, h, -1) == before
        assert lib.babe_kv_seq_rm(h, -1, -1, -1, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 0) == (-1, -1)
        # nothing is ever pending: seq_add moves the state's position
        assert eng.decode([(i, [1]) for i in range(4)]) == bk.OK
        bk.check(lib, lib.babe_kv_seq_add(h, 1, -1, -1, 10, ctypes.byref(err)), err)
        assert pos_range(lib, h, 1) == (13, 13)
        status = ctypes.c_int32()
        bk.check(lib, lib.babe_kv_update(h, None, 0, ctypes.byref(status), ctypes.byref(err)),
                 err)
        assert status.value == 1  # BABE_KV_MS_NO_UPDATE
        assert eng.decode([(14, [1])]) == bk.OK
    finally:
        lib.babe_kv_destroy(h)


def test_sequence_state_and_checkpoint(lib):
    a = make(lib, bk.RecSpec(WIDTHS, n_seq_max=2))
    b = make(lib, bk.RecSpec(WIDTHS, n_seq_max=2))
    try:
        eng = Engine(lib, a)
        assert eng.decode([(i, [0]) for i in range(6)]) == bk.OK
        ckpt = save(lib, a, 0, bk.STATE_PARTIAL_ONLY)  # the full state (B11)
        fmt, flags, seq, cells, rows = parse(ckpt)
        assert (fmt, flags, seq) == (b"babe.recurrent.1", bk.STATE_PARTIAL_ONLY, 0)
        assert cells == [(5, [])]  # a sequence state carries no ids
        assert rows[(1, "s")][0] == eng.expect[0][(1, True)]
        # into sequence 1 of another memory, which held something else
        eng_b = Engine(lib, b)
        assert eng_b.decode([(i, [1]) for i in range(9)]) == bk.OK
        st, err = load(lib, b, ckpt, 1, bk.STATE_PARTIAL_ONLY)
        assert st == bk.OK, err.message
        assert pos_range(lib, b, 1) == (5, 5)
        assert parse(save(lib, b, 1))[4] == rows
        # a whole state is not a sequence state; b unchanged
        before = save(lib, b, -1)
        st, _ = load(lib, b, save(lib, a, -1), 1)
        assert st == bk.E_STATE_MISMATCH
        assert save(lib, b, -1) == before
        bk.check(lib, lib.babe_kv_check_invariants(b, ctypes.byref(err)), err)
    finally:
        lib.babe_kv_destroy(a)
        lib.babe_kv_destroy(b)


def test_loopback_writes_the_builtin_bytes(lib, loopback_path):
    spec = bk.RecSpec(WIDTHS, n_seq_max=2)
    builtin = make(lib, spec)
    plug = ctypes.c_void_p()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_create_from_plugin(loopback_path, b"babe.loopback.recurrent",
                                                 spec.spec, spec.params, ctypes.byref(plug),
                                                 ctypes.byref(err)), err)
    try:
        for h in (builtin, plug):
            eng = Engine(lib, h)
            assert eng.decode([(i, [i % 2]) for i in range(12)]) == bk.E_INVALID_BATCH
            toks = [(i // 2, [i % 2]) for i in range(12)]
            assert eng.decode(toks) == bk.OK
            assert lib.babe_kv_seq_cp(h, 1, 0, -1, -1, ctypes.byref(err)) == bk.OK
        blob = save(lib, builtin, -1)
        assert save(lib, plug, -1) == blob  # same state_format_id, same bytes
        assert parse(blob)[3] == [(5, [0, 1])]  # one shared state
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
