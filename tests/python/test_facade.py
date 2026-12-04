"""The C facade from Python: registry listing, spec helpers, positions,
errors with statuses and messages, failed_prepare without side effects."""

import ctypes

import babe_kv_ctypes as bk


def make(lib, spec, impl=None):
    reg = ctypes.c_void_p()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_registry_create(ctypes.byref(reg), ctypes.byref(err)), err)
    h = ctypes.c_void_p()
    bk.check(lib, lib.babe_kv_create(reg, spec.spec, spec.params, impl, ctypes.byref(h),
                                     ctypes.byref(err)), err)
    lib.babe_kv_registry_destroy(reg)  # the handle does not need the registry
    return h


def decode(lib, h, pos):
    err = bk.new_error()
    n = len(pos)
    pos_c = (ctypes.c_int32 * n)(*pos)
    d = ctypes.c_void_p()
    st = lib.babe_kv_decode_begin(h, n, pos_c, None, None, None, 8, ctypes.byref(d),
                                  ctypes.byref(err))
    if st != bk.OK:
        return st, err
    while True:
        bk.check(lib, lib.babe_kv_decode_apply(d, ctypes.byref(err)), err)
        if lib.babe_kv_decode_next(d) != 1:
            break
    lib.babe_kv_decode_end(d)
    return bk.OK, err


def pos_range(lib, h, seq):
    lo, hi = ctypes.c_int32(), ctypes.c_int32()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_seq_pos_range(h, seq, ctypes.byref(lo), ctypes.byref(hi),
                                            ctypes.byref(err)), err)
    return lo.value, hi.value


def test_registry_lists_builtins_and_plugins(lib, loopback_path):
    reg = ctypes.c_void_p()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_registry_create(ctypes.byref(reg), ctypes.byref(err)), err)
    n = ctypes.c_uint32()
    bk.check(lib, lib.babe_kv_registry_load_plugin(reg, loopback_path, ctypes.byref(n),
                                                   ctypes.byref(err)), err)
    # babe.loopback.kv, babe.loopback.kv_iswa, babe.loopback.recurrent, babe.loopback.hybrid
    assert n.value == 4
    names = []
    for i in range(lib.babe_kv_registry_count(reg)):
        fi = bk.FactoryInfo()
        fi.struct_size = ctypes.sizeof(bk.FactoryInfo)
        bk.check(lib, lib.babe_kv_registry_info(reg, i, ctypes.byref(fi), ctypes.byref(err)),
                 err)
        names.append((fi.name.decode(), fi.origin.decode()))
        name = fi.name.decode()
        if name.endswith("hybrid"):
            assert fi.caps & bk.CAP_RECURRENT and fi.caps & bk.CAP_ATTN_FULL
        else:
            assert fi.caps & (bk.CAP_RECURRENT if name.endswith("recurrent") else bk.CAP_ATTN_FULL)
    lib.babe_kv_registry_destroy(reg)
    assert names[0] == ("kv", "builtin")
    assert names[1] == ("kv_iswa", "builtin")
    assert names[2] == ("recurrent", "builtin")
    assert names[3] == ("hybrid", "builtin")
    assert names[4][0] == "babe.loopback.kv" and names[4][1].endswith(".so")
    assert names[5][0] == "babe.loopback.kv_iswa" and names[5][1].endswith(".so")
    assert names[6][0] == "babe.loopback.recurrent" and names[6][1].endswith(".so")
    assert names[7][0] == "babe.loopback.hybrid" and names[7][1].endswith(".so")


def test_board_size_estimate(lib):
    spec = bk.Spec(32, 8, 128, 4096, n_seq_max=2, unified=True, dtype=bk.DTYPE_F16)
    kind = ctypes.c_uint32()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_spec_classify(spec.spec, ctypes.byref(kind), ctypes.byref(err)),
             err)
    assert kind.value == bk.KIND_ATTENTION
    b = ctypes.c_uint64()
    bk.check(lib, lib.babe_kv_estimate_bytes(spec.spec, spec.params, ctypes.byref(b),
                                             ctypes.byref(err)), err)
    assert b.value == 536_870_912  # G-01a: 512 MiB


def test_positions_seq_rm_and_errors(lib):
    spec = bk.Spec(2, 2, 4, 16, n_seq_max=2, n_ubatch=8)
    h = make(lib, spec)
    try:
        info = bk.MemoryInfo()
        info.struct_size = ctypes.sizeof(bk.MemoryInfo)
        err = bk.new_error()
        bk.check(lib, lib.babe_kv_info(h, ctypes.byref(info), ctypes.byref(err)), err)
        assert info.name == b"kv" and info.n_stream == 2
        assert decode(lib, h, list(range(10)))[0] == bk.OK
        assert pos_range(lib, h, 0) == (0, 9)
        assert pos_range(lib, h, 1) == (-1, -1)
        assert lib.babe_kv_seq_rm(h, 0, 4, -1, ctypes.byref(err)) == bk.OK
        assert pos_range(lib, h, 0) == (0, 3)
        # invalid sequence id: a status and a message, no crash
        assert lib.babe_kv_seq_keep(h, 5, ctypes.byref(err)) == bk.E_INVALID
        assert b"seq" in err.message
        # 13 tokens into 12 free cells: E_NO_SLOT, state unchanged (V1)
        d0 = ctypes.c_uint64()
        bk.check(lib, lib.babe_kv_state_digest(h, ctypes.byref(d0), ctypes.byref(err)), err)
        st, _ = decode(lib, h, list(range(4, 17)))
        assert st == bk.E_NO_SLOT
        d1 = ctypes.c_uint64()
        bk.check(lib, lib.babe_kv_state_digest(h, ctypes.byref(d1), ctypes.byref(err)), err)
        assert d0.value == d1.value
        # a batch that breaks the rules (wrong start position)
        st, err2 = decode(lib, h, [7, 8])
        assert st == bk.E_INVALID_BATCH and err2.message
        bk.check(lib, lib.babe_kv_check_invariants(h, ctypes.byref(err)), err)
    finally:
        lib.babe_kv_destroy(h)


def test_unknown_implementation(lib):
    spec = bk.Spec(1, 2, 4, 16)
    reg = ctypes.c_void_p()
    err = bk.new_error()
    bk.check(lib, lib.babe_kv_registry_create(ctypes.byref(reg), ctypes.byref(err)), err)
    h = ctypes.c_void_p()
    st = lib.babe_kv_create(reg, spec.spec, spec.params, b"acme.nothing", ctypes.byref(h),
                            ctypes.byref(err))
    lib.babe_kv_registry_destroy(reg)
    assert st == bk.E_INVALID
    assert b"acme.nothing" in err.message
