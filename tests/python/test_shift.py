"""The built-in K-shift through the C facade (docs/plan.md 5 "shift_fn", 13.4
P-SHIFT; docs/semantics.md S-04, S-50): babe_kv_rope_shift_rows against an
independent numpy RoPE (NORM / NEOX, f32 and f16), q8_0 as dequantize ->
rotate -> requantize, and babe_kv_update_rope on a handle whose K rows were
written through cpy_kv."""

import ctypes

import pytest

import babe_kv_ctypes as bk
from test_facade import make

np = pytest.importorskip("numpy")

E_INVALID = -1
MS_SUCCESS = 0
MS_NO_UPDATE = 1


def declare(lib):
    lib.babe_kv_rope_shift_rows.restype = ctypes.c_int32
    lib.babe_kv_rope_shift_rows.argtypes = [ctypes.POINTER(bk.TensorView), ctypes.c_uint32,
                                            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32,
                                            ctypes.c_int32, ctypes.c_float, ctypes.c_float]
    lib.babe_kv_update_rope.restype = ctypes.c_int32
    lib.babe_kv_update_rope.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(bk.Error)]
    lib.babe_kv_seq_add.restype = ctypes.c_int32
    lib.babe_kv_seq_add.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                                    ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(bk.Error)]


def rope_ref(rows, head_dim, n_rot, mode, base, scale, delta):
    """float64 RoPE by delta of every head of every row (numpy, exact angles)."""
    out = rows.astype(np.float64).copy()
    n_head = rows.shape[1] // head_dim
    k = np.arange(n_rot // 2)
    for c, d in enumerate(delta):
        if d == 0:
            continue
        theta = scale * d * base ** (-2.0 * k / n_rot)
        cs, sn = np.cos(theta), np.sin(theta)
        for h in range(n_head):
            x = out[c, h * head_dim:(h + 1) * head_dim]
            if mode == 0:
                a, b = 2 * k, 2 * k + 1
            else:
                a, b = k, k + n_rot // 2
            x0, x1 = x[a].copy(), x[b].copy()
            x[a] = x0 * cs - x1 * sn
            x[b] = x0 * sn + x1 * cs
    return out


def view(arr, dtype, n_embd, n_cells, row_bytes):
    v = bk.TensorView()
    v.struct_size = ctypes.sizeof(bk.TensorView)
    v.dtype = dtype
    v.data = arr.ctypes.data
    v.ne[0], v.ne[1], v.ne[2], v.ne[3] = n_embd, n_cells, 1, 1
    elem = {bk.DTYPE_F32: 4, bk.DTYPE_F16: 2, bk.DTYPE_Q8_0: 0}[dtype]
    v.nb[0] = elem if elem else 34
    v.nb[1] = row_bytes
    v.nb[2] = v.nb[3] = row_bytes * n_cells
    return v


def shift(lib, arr, dtype, n_embd, n_cells, row_bytes, head_dim, delta, n_rot, mode,
          base=10000.0, scale=1.0):
    v = view(arr, dtype, n_embd, n_cells, row_bytes)
    d = np.asarray(delta, dtype=np.int32)
    return lib.babe_kv_rope_shift_rows(ctypes.byref(v), head_dim, d.ctypes.data, len(delta),
                                       n_rot, mode, base, scale)


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("n_rot", [16, 64])
def test_f32_matches_numpy(lib, mode, n_rot):
    declare(lib)
    rng = np.random.default_rng(7 + mode + n_rot)
    head_dim, n_head, n_cells = 64, 2, 6
    rows = rng.uniform(-2, 2, size=(n_cells, head_dim * n_head)).astype(np.float32)
    delta = [0, 3, -9, 40, 0, 1]
    got = rows.copy()
    assert shift(lib, got, bk.DTYPE_F32, head_dim * n_head, n_cells, 4 * head_dim * n_head,
                 head_dim, delta, n_rot, mode) == bk.OK
    want = rope_ref(rows, head_dim, n_rot, mode, 10000.0, 1.0, delta)
    np.testing.assert_allclose(got, want, atol=2e-5, rtol=0)
    for c, d in enumerate(delta):
        if d == 0:
            assert got[c].tobytes() == rows[c].tobytes()
    if mode == 0:
        for h in range(n_head):  # unrotated dims keep their bits
            lo, hi = h * head_dim + n_rot, (h + 1) * head_dim
            assert got[:, lo:hi].tobytes() == rows[:, lo:hi].tobytes()


@pytest.mark.parametrize("mode", [0, 2])
def test_f16_rounds_each_rotated_element(lib, mode):
    declare(lib)
    rng = np.random.default_rng(11 + mode)
    head_dim, n_cells = 32, 5
    x = rng.uniform(-3, 3, size=(n_cells, head_dim)).astype(np.float16)
    delta = [5, 0, -17, 2, 300]
    got = x.copy()
    assert shift(lib, got, bk.DTYPE_F16, head_dim, n_cells, 2 * head_dim, head_dim, delta,
                 16, mode) == bk.OK
    want = rope_ref(x.astype(np.float32), head_dim, 16, mode, 10000.0, 1.0, delta)
    np.testing.assert_allclose(got.astype(np.float64), want, atol=4e-3, rtol=0)
    assert got[1].tobytes() == x[1].tobytes()
    unrot = np.arange(16, head_dim)  # NORM and NEOX both rotate dims 0..15
    assert got[:, unrot].tobytes() == x[:, unrot].tobytes()


def test_q8_0_is_dequantize_rotate_requantize(lib):
    declare(lib)
    rng = np.random.default_rng(3)
    n_embd, n_cells = 64, 3
    f = rng.uniform(-1, 1, size=(n_cells, n_embd)).astype(np.float32)
    q = np.zeros((n_cells, 2 * 34), dtype=np.uint8)
    for c in range(n_cells):
        assert lib.babe_kv_quantize_row_q8_0(f[c].ctypes.data, q[c].ctypes.data, n_embd) == bk.OK
    delta = [7, 0, -2]
    got = q.copy()
    assert shift(lib, got, bk.DTYPE_Q8_0, n_embd, n_cells, 68, 32, delta, 32, 2) == bk.OK
    # the same steps by hand: dequantize, rotate (f32), quantize
    deq = np.zeros((n_cells, n_embd), dtype=np.float32)
    for c in range(n_cells):
        assert lib.babe_kv_dequantize_row_q8_0(q[c].ctypes.data, deq[c].ctypes.data,
                                               n_embd) == bk.OK
    rot = deq.copy()
    assert shift(lib, rot, bk.DTYPE_F32, n_embd, n_cells, 4 * n_embd, 32, delta, 32,
                 2) == bk.OK
    want = np.zeros_like(q)
    for c in range(n_cells):
        assert lib.babe_kv_quantize_row_q8_0(rot[c].ctypes.data, want[c].ctypes.data,
                                             n_embd) == bk.OK
    want[1] = q[1]  # delta 0: unchanged
    assert got.tobytes() == want.tobytes()


def test_invalid_arguments(lib):
    declare(lib)
    rows = np.zeros((2, 64), dtype=np.float32)
    assert shift(lib, rows, bk.DTYPE_F32, 64, 2, 256, 64, [1, 2], 65, 0) == E_INVALID
    assert shift(lib, rows, bk.DTYPE_F32, 64, 2, 256, 64, [1, 2], 32, 1) == E_INVALID
    assert shift(lib, rows, bk.DTYPE_F32, 64, 2, 256, 48, [1, 2], 32, 0) == E_INVALID
    assert lib.babe_kv_rope_shift_rows(None, 64, None, 0, 32, 0, 1e4, 1.0) == E_INVALID


def write_k(lib, d, n_tokens, n_embd, value):
    rows = np.zeros((n_tokens, n_embd), dtype=np.float32)
    ub = bk.Ubatch()
    ub.struct_size = ctypes.sizeof(bk.Ubatch)
    assert lib.babe_kv_decode_ubatch(d, ctypes.byref(ub)) == bk.OK
    for t in range(ub.n_tokens):
        rows[t] = value(ub.pos[t])
    v = view(rows, bk.DTYPE_F32, n_embd, ub.n_tokens, 4 * n_embd)
    for il in range(2):
        for which in (bk.WHICH_K, bk.WHICH_V):
            assert lib.babe_kv_decode_cpy_kv(d, il, which, ctypes.byref(v)) == bk.OK


def test_update_rope_on_a_handle(lib):
    declare(lib)
    head_dim, n_head = 8, 2
    n_embd = head_dim * n_head
    spec = bk.Spec(2, n_head, head_dim, 32, n_ubatch=8)
    spec.spec.flags |= bk.MODEL_HAS_ROPE
    spec.spec.rope_n_rot = head_dim
    spec.spec.rope_mode = 2
    spec.spec.rope_freq_base = 10000.0
    spec.spec.rope_freq_scale = 1.0
    h = make(lib, spec)
    err = bk.new_error()

    def value(p):
        return np.sin(np.arange(n_embd, dtype=np.float32) * 0.3 + p).astype(np.float32)

    pos = (ctypes.c_int32 * 6)(*range(6))
    d = ctypes.c_void_p()
    bk.check(lib, lib.babe_kv_decode_begin(h, 6, pos, None, None, None, 8, ctypes.byref(d),
                                           ctypes.byref(err)), err)
    bk.check(lib, lib.babe_kv_decode_apply(d, ctypes.byref(err)), err)
    write_k(lib, d, 6, n_embd, value)
    lib.babe_kv_decode_end(d)

    status = ctypes.c_int32(-1)
    bk.check(lib, lib.babe_kv_update_rope(h, 0, ctypes.byref(status), ctypes.byref(err)), err)
    assert status.value == MS_NO_UPDATE
    bk.check(lib, lib.babe_kv_seq_add(h, 0, 2, -1, 4, ctypes.byref(err)), err)
    bk.check(lib, lib.babe_kv_update_rope(h, 0, ctypes.byref(status), ctypes.byref(err)), err)
    assert status.value == MS_SUCCESS

    p10 = (ctypes.c_int32 * 1)(10)
    bk.check(lib, lib.babe_kv_decode_begin(h, 1, p10, None, None, None, 8, ctypes.byref(d),
                                           ctypes.byref(err)), err)
    bk.check(lib, lib.babe_kv_decode_apply(d, ctypes.byref(err)), err)
    k = bk.TensorView()
    k.struct_size = ctypes.sizeof(bk.TensorView)
    assert lib.babe_kv_decode_get_kv(d, 0, bk.WHICH_K, 0, ctypes.byref(k)) == bk.OK
    raw = ctypes.string_at(k.data, k.nb[2] * 6)
    got = np.frombuffer(raw, dtype=np.float32).reshape(6, n_embd)
    lib.babe_kv_decode_end(d)
    rows = np.stack([value(p) for p in range(6)])
    delta = [0, 0, 4, 4, 4, 4]
    want = rope_ref(rows, head_dim, head_dim, 2, 10000.0, 1.0, delta)
    np.testing.assert_allclose(got, want, atol=2e-5, rtol=0)
    assert got[:2].tobytes() == rows[:2].tobytes()
    lib.babe_kv_destroy(h)
