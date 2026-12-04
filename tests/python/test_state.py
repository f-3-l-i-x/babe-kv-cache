"""State I/O through the C facade (docs/state-format.md): the envelope is
checked independently in Python (magic, header fields, trailer length and
zlib CRC-32), a state is loaded into another handle and into another
sequence, and damaged or mismatching states are refused without changes."""

import ctypes
import struct
import zlib

import babe_kv_ctypes as bk
from test_facade import decode, make, pos_range

STATE_ALL = 0


def save(lib, h, seq):
    sink = bk.BytesSink()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_state_write(h, ctypes.byref(sink.io), seq, STATE_ALL,
                                          ctypes.byref(err)), err)
    return bytes(sink.data)


def load(lib, h, blob, seq):
    src = bk.BytesSource(blob)
    err = bk.new_error()
    st = lib.babe_kv_state_read(h, ctypes.byref(src.io), seq, STATE_ALL, ctypes.byref(err))
    return st, err


def digest(lib, h):
    d = ctypes.c_uint64()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_state_digest(h, ctypes.byref(d), ctypes.byref(err)), err)
    return d.value


def test_envelope_and_roundtrip(lib):
    spec = bk.Spec(2, 2, 4, 16, n_seq_max=2, n_ubatch=8)
    a, b = make(lib, spec), make(lib, spec)
    try:
        assert decode(lib, a, list(range(7)))[0] == bk.OK
        blob = save(lib, a, -1)
        size = ctypes.c_uint64()
        err = bk.new_error()
        bk.check(lib, lib.babe_kv_state_size(a, -1, STATE_ALL, ctypes.byref(size),
                                             ctypes.byref(err)), err)
        assert size.value == len(blob)
        # the envelope, read independently
        assert blob[:6] == b"BABEKV"
        version, id_len = struct.unpack_from("<II", blob, 6)
        assert version == 1
        fmt = blob[14:14 + id_len]
        assert fmt == b"babe.kv.1"
        hdr_len = 14 + id_len + 52
        flags, seq = struct.unpack_from("<Ii", blob, hdr_len - 8)
        assert (flags, seq) == (0, -1)
        payload_len, crc = struct.unpack_from("<QI", blob, len(blob) - 12)
        assert payload_len == len(blob) - hdr_len - 12
        assert crc == zlib.crc32(blob[:-12]) & 0xFFFFFFFF
        # payload: n_stream 2 (one stream per sequence), 7 cells in stream 0
        assert struct.unpack_from("<II", blob, hdr_len) == (2, 7)

        st, err = load(lib, b, blob, -1)
        assert st == bk.OK, err.message
        assert pos_range(lib, b, 0) == (0, 6)
        assert save(lib, b, -1) == blob

        # sequence 0 into sequence 1 of the same handle
        one = save(lib, a, 0)
        st, err = load(lib, a, one, 1)
        assert st == bk.OK, err.message
        assert pos_range(lib, a, 1) == (0, 6)
        assert pos_range(lib, a, 0) == (0, 6)
    finally:
        lib.babe_kv_destroy(a)
        lib.babe_kv_destroy(b)


def test_refused_states_change_nothing(lib):
    spec = bk.Spec(2, 2, 4, 16, n_seq_max=2, n_ubatch=8)
    a = make(lib, spec)
    other = make(lib, bk.Spec(2, 2, 8, 16, n_seq_max=2, n_ubatch=8))
    try:
        assert decode(lib, a, list(range(5)))[0] == bk.OK
        blob = save(lib, a, 0)
        d0 = digest(lib, a)
        damaged = bytearray(blob)
        damaged[len(damaged) // 2] ^= 0x01
        for bad, want in ((blob[:-1], bk.E_STATE), (bytes(damaged), bk.E_STATE)):
            st, err = load(lib, a, bad, 1)
            assert st == want, err.message
            assert digest(lib, a) == d0
        st, err = load(lib, a, blob, -1)  # a sequence state as a whole memory
        assert st == bk.E_STATE_MISMATCH and b"whole memory" in err.message
        st, err = load(lib, other, blob, 0)  # another model (head_dim 8)
        assert st == bk.E_STATE_MISMATCH and b"model" in err.message
        assert digest(lib, a) == d0
    finally:
        lib.babe_kv_destroy(a)
        lib.babe_kv_destroy(other)
