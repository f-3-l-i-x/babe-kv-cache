"""kv_iswa through the C facade (docs/plan.md section 7, 13.3 G-16, 13.8):
a model with full and sliding-window layers selects kv_iswa, the composite
reports the SWA child's positions (G-16: 48..59 after 60 tokens), states are
tagged sections (checked independently here) whose state_partial_only form
holds the SWA section only and truncates the base child when read, and the
built-in and the loopback implementation write the same bytes."""

import ctypes
import struct

import babe_kv_ctypes as bk
from test_facade import decode, make, pos_range


def g16_spec(swa_full=False):
    # G-16: 2 full and 2 SWA layers, n_swa 4, n_ubatch 8, kv_size 64, 2 slots
    return bk.Spec(4, 2, 4, 64, n_seq_max=2, n_ubatch=8, swa_layers=(1, 3), n_swa=4,
                   swa_full=swa_full)


def info_of(lib, h):
    info = bk.MemoryInfo()
    info.struct_size = ctypes.sizeof(bk.MemoryInfo)
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_info(h, ctypes.byref(info), ctypes.byref(err)), err)
    return info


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
    """(format id, flags, seq, [(tag, payload bytes)]) of a composite state."""
    (id_len,) = struct.unpack_from("<I", blob, 10)
    fmt = blob[14:14 + id_len]
    hdr = 14 + id_len + 52
    flags, seq = struct.unpack_from("<Ii", blob, hdr - 8)
    payload = blob[hdr:len(blob) - 12]
    (n,) = struct.unpack_from("<I", payload, 0)
    off, out = 4, []
    for _ in range(n):
        tag, size = struct.unpack_from("<IQ", payload, off)
        off += 12
        out.append((tag, payload[off:off + size]))
        off += size
    assert off == len(payload), "the sections do not fill the payload"
    return fmt, flags, seq, out


def test_mixed_layers_select_kv_iswa(lib):
    spec = g16_spec()
    kind = ctypes.c_uint32()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_spec_classify(spec.spec, ctypes.byref(kind), ctypes.byref(err)),
             err)
    assert kind.value == bk.KIND_ATTENTION_SWA
    h = make(lib, spec)
    try:
        info = info_of(lib, h)
        assert info.name == b"kv_iswa"
        assert info.state_format_id == b"babe.kv_iswa.1"
        assert info.kind == bk.KIND_ATTENTION_SWA
        assert (info.swa_type, info.n_swa) == (bk.SWA_STANDARD, 4)
        assert info.can_shift == 0  # the SWA child has 12 cells, the base 64
    finally:
        lib.babe_kv_destroy(h)


def test_g16_positions_and_swa_full(lib):
    h = make(lib, g16_spec())
    try:
        assert decode(lib, h, list(range(60)))[0] == bk.OK
        assert pos_range(lib, h, 0) == (48, 59)  # G-16: the last 12 positions
        assert pos_range(lib, h, 1) == (-1, -1)
        err = bk.new_error()
        assert lib.babe_kv_seq_rm(h, 0, 9, -1, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 0) == (-1, -1)  # the window is gone
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)
    finally:
        lib.babe_kv_destroy(h)
    h = make(lib, g16_spec(swa_full=True))
    try:
        assert info_of(lib, h).can_shift == 1
        assert decode(lib, h, list(range(60)))[0] == bk.OK
        assert pos_range(lib, h, 0) == (0, 59)
        err = bk.new_error()
        assert lib.babe_kv_seq_rm(h, 0, 9, -1, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 0) == (0, 8)
        # swa_full: the composite can shift (seq_add + the built-in K-shift)
        bk.check(lib, lib.babe_kv_seq_add(h, 0, -1, -1, 3, ctypes.byref(err)), err)
        status = ctypes.c_int32()
        bk.check(lib, lib.babe_kv_update_rope(h, 0, ctypes.byref(status), ctypes.byref(err)),
                 err)
        assert pos_range(lib, h, 0) == (3, 11)
    finally:
        lib.babe_kv_destroy(h)


def test_state_sections_and_partial_restore(lib):
    a, b = make(lib, g16_spec()), make(lib, g16_spec())
    try:
        assert decode(lib, a, list(range(20)))[0] == bk.OK
        fmt, flags, seq, secs = sections(save(lib, a, -1))
        assert (fmt, flags, seq) == (b"babe.kv_iswa.1", 0, -1)
        assert [t for t, _ in secs] == [1, 2]  # base, then SWA
        # each section is a babe.kv.1 payload: n_stream 2, cells of stream 0
        assert struct.unpack_from("<II", secs[0][1], 0) == (2, 20)
        assert struct.unpack_from("<II", secs[1][1], 0) == (2, 12)

        # a context checkpoint: the SWA section of sequence 0 only, the
        # window of its last position (16..19)
        ckpt = save(lib, a, 0, bk.STATE_PARTIAL_ONLY)
        fmt, flags, seq, secs = sections(ckpt)
        assert (flags, seq) == (bk.STATE_PARTIAL_ONLY, 0)
        assert [t for t, _ in secs] == [2]
        # (a sequence state has a block per stream; sequence 0's holds 4 cells)
        assert struct.unpack_from("<II", secs[0][1], 0) == (2, 4)

        # b went further; restoring the checkpoint truncates its base child
        assert decode(lib, b, list(range(40)))[0] == bk.OK
        st, err = load(lib, b, ckpt, 0, bk.STATE_PARTIAL_ONLY)
        assert st == bk.OK, err.message
        assert pos_range(lib, b, 0) == (16, 19)
        assert decode(lib, b, [20, 21])[0] == bk.OK  # the base child continues at 20
        bk.check(lib, lib.babe_kv_check_invariants(b, ctypes.byref(err)), err)

        # a partial state is refused as a full one, b unchanged
        before = save(lib, b, -1)
        st, _ = load(lib, b, ckpt, 0, bk.STATE_ALL)
        assert st == bk.E_STATE_MISMATCH
        assert save(lib, b, -1) == before
    finally:
        lib.babe_kv_destroy(a)
        lib.babe_kv_destroy(b)


def test_loopback_writes_the_builtin_bytes(lib, loopback_path):
    spec = g16_spec()
    builtin = make(lib, spec)
    plug = ctypes.c_void_p()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_create_from_plugin(loopback_path, b"babe.loopback.kv_iswa",
                                                 spec.spec, spec.params, ctypes.byref(plug),
                                                 ctypes.byref(err)), err)
    try:
        assert info_of(lib, plug).name == b"babe.loopback.kv_iswa"
        for h in (builtin, plug):
            assert decode(lib, h, list(range(30)))[0] == bk.OK
            assert pos_range(lib, h, 0) == (18, 29)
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
