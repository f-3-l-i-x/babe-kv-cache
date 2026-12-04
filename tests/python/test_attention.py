"""Board attention through the C facade (docs/plan.md 13.8): create a memory
from a plugin path, decode the board batches (cache 0..8, then the 12-token
prefill 9..20 of slot 0), write K/V with cpy_kv, read them back with get_kv
and the KQ mask, and compare the attention computed from the cache views
with numpy softmax attention (GQA) over the K/V the test wrote itself.

G-08: the 12 x 21 mask has 186 visible and 66 masked entries."""

import ctypes

import pytest

import babe_kv_ctypes as bk

np = pytest.importorskip("numpy")

N_HEAD = 8        # query heads
N_HEAD_KV = 2     # KV heads (GQA group of 4)
HEAD_DIM = 16
N_EMBD = N_HEAD_KV * HEAD_DIM


def view_array(v, n_kv):
    """numpy view of a babe_kv_tensor_view of n_kv cells (f32 or f16)."""
    dt = {bk.DTYPE_F32: np.float32, bk.DTYPE_F16: np.float16}[v.dtype]
    size = int(v.nb[2]) * (n_kv - 1) + int(v.nb[1]) * (N_HEAD_KV - 1) + \
        int(v.nb[0]) * HEAD_DIM
    raw = (ctypes.c_char * size).from_address(v.data)
    base = np.frombuffer(raw, dtype=np.uint8)
    arr = np.lib.stride_tricks.as_strided(base.view(dt), shape=(n_kv, N_HEAD_KV, HEAD_DIM),
                                          strides=(int(v.nb[2]), int(v.nb[1]), int(v.nb[0])))
    return arr.astype(np.float32)


def softmax_attention(q, k, v, mask):
    """q [T, H, D], k/v [N, H_kv, D], mask [T, N] (0 / -inf) -> [T, H, D]."""
    group = N_HEAD // N_HEAD_KV
    scale = 1.0 / np.sqrt(HEAD_DIM)
    out = np.empty_like(q)
    for h in range(N_HEAD):
        kh = k[:, h // group, :]
        vh = v[:, h // group, :]
        s = q[:, h, :] @ kh.T * scale + mask
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        out[:, h, :] = p @ vh
    return out


class Memory:
    def __init__(self, lib, path, name, dtype, unified):
        self.lib = lib
        self.spec = bk.Spec(1, N_HEAD_KV, HEAD_DIM, 64, n_seq_max=2, unified=unified,
                            dtype=dtype)
        self.h = ctypes.c_void_p()
        err = bk.new_error()
        bk.check(lib, lib.babe_kv_create_from_plugin(path, name, self.spec.spec,
                                                     self.spec.params, ctypes.byref(self.h),
                                                     ctypes.byref(err)), err)

    def close(self):
        self.lib.babe_kv_destroy(self.h)

    def decode(self, pos, k_rows, v_rows, inspect=None):
        lib = self.lib
        err = bk.new_error()
        n = len(pos)
        pos_c = (ctypes.c_int32 * n)(*pos)
        d = ctypes.c_void_p()
        bk.check(lib, lib.babe_kv_decode_begin(self.h, n, pos_c, None, None, None, 512,
                                               ctypes.byref(d), ctypes.byref(err)), err)
        try:
            while True:
                bk.check(lib, lib.babe_kv_decode_apply(d, ctypes.byref(err)), err)
                ub = bk.Ubatch()
                ub.struct_size = ctypes.sizeof(bk.Ubatch)
                assert lib.babe_kv_decode_ubatch(d, ctypes.byref(ub)) == bk.OK
                idx = [ub.batch_idx[i] for i in range(ub.n_tokens)]
                for which, rows in ((bk.WHICH_K, k_rows), (bk.WHICH_V, v_rows)):
                    src = np.ascontiguousarray(rows[idx], dtype=np.float32)
                    tv = bk.TensorView()
                    tv.struct_size = ctypes.sizeof(bk.TensorView)
                    tv.dtype = bk.DTYPE_F32
                    tv.data = src.ctypes.data
                    tv.ne[:] = [N_EMBD, ub.n_tokens, 1, 1]
                    tv.nb[:] = [4, 4 * N_EMBD, 4 * N_EMBD * ub.n_tokens,
                                4 * N_EMBD * ub.n_tokens]
                    assert lib.babe_kv_decode_cpy_kv(d, 0, which, ctypes.byref(tv)) == bk.OK
                if inspect is not None:
                    inspect(d, ub)
                if lib.babe_kv_decode_next(d) != 1:
                    break
        finally:
            lib.babe_kv_decode_end(d)


CASES = [
    ("loopback", b"babe.loopback.kv", bk.DTYPE_F32, False, 1e-6),
    ("loopback", b"babe.loopback.kv", bk.DTYPE_F16, False, 2e-3),
    ("loopback", b"babe.loopback.kv", bk.DTYPE_F32, True, 1e-6),
    ("c_minimal", None, bk.DTYPE_F32, True, 1e-6),
]


@pytest.mark.parametrize("plugin,name,dtype,unified,tol", CASES,
                         ids=["loopback-f32", "loopback-f16", "loopback-unified",
                              "c_minimal-f32"])
def test_board_attention(lib, loopback_path, c_minimal_path, plugin, name, dtype, unified, tol):
    path = loopback_path if plugin == "loopback" else c_minimal_path
    mem = Memory(lib, path, name, dtype, unified)
    rng = np.random.default_rng(2024)
    k_all = rng.standard_normal((21, N_EMBD)).astype(np.float32)
    v_all = rng.standard_normal((21, N_EMBD)).astype(np.float32)
    q = rng.standard_normal((12, N_HEAD, HEAD_DIM)).astype(np.float32)
    seen = {}

    def inspect(d, ub):
        n_kv = lib.babe_kv_decode_get_n_kv(d, 0)
        stream = 0
        for s in range(lib.babe_kv_decode_n_stream(d)):
            idx = ctypes.POINTER(ctypes.c_uint32)()
            n = ctypes.c_uint32()
            assert lib.babe_kv_decode_stream_tokens(d, s, ctypes.byref(idx),
                                                    ctypes.byref(n)) == bk.OK
            if n.value > 0:
                stream = s
        mask = np.empty((ub.n_tokens, n_kv), dtype=np.float32)
        assert lib.babe_kv_decode_set_input_kq_mask(
            d, 0, stream, mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_kv,
            bk.MASK_CAUSAL) == bk.OK
        views = []
        for which in (bk.WHICH_K, bk.WHICH_V):
            tv = bk.TensorView()
            tv.struct_size = ctypes.sizeof(bk.TensorView)
            assert lib.babe_kv_decode_get_kv(d, 0, which, stream, ctypes.byref(tv)) == bk.OK
            assert tv.dtype == dtype and tv.ne[2] == n_kv
            views.append(view_array(tv, n_kv))
        seen.update(n_kv=n_kv, mask=mask, k=views[0], v=views[1],
                    pos=[ub.pos[i] for i in range(ub.n_tokens)])

    try:
        mem.decode(list(range(9)), k_all[:9], v_all[:9])
        mem.decode(list(range(9, 21)), k_all[9:], v_all[9:], inspect)
        assert seen["n_kv"] == 21
        mask = seen["mask"]
        assert mask.shape == (12, 21)
        assert int(np.sum(mask == 0)) == 186  # G-08
        assert int(np.sum(np.isneginf(mask))) == 66
        got = softmax_attention(q, seen["k"], seen["v"], mask)
        # reference from the test's own K/V: token at pos p sees positions 0..p
        ref_mask = np.where(np.arange(21)[None, :] <= np.array(seen["pos"])[:, None],
                            0.0, -np.inf).astype(np.float32)
        k_ref = k_all.reshape(21, N_HEAD_KV, HEAD_DIM)
        v_ref = v_all.reshape(21, N_HEAD_KV, HEAD_DIM)
        if dtype == bk.DTYPE_F16:
            k_ref = k_ref.astype(np.float16).astype(np.float32)
            v_ref = v_ref.astype(np.float16).astype(np.float32)
        want = softmax_attention(q, k_ref, v_ref, ref_mask)
        assert np.max(np.abs(got - want)) <= tol
    finally:
        mem.close()
