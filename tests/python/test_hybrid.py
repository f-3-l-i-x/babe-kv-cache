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
