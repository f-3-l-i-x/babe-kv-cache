"""q8_0 rows of babe_kv are byte-identical to a numpy port of ggml's
quantize_row_q8_0_ref: per block of 32, d = amax / 127 (f32), id = 1 / d or
0, d stored as fp16, qs = roundf(x * id) (halves away from zero)."""

import ctypes

import pytest

np = pytest.importorskip("numpy")

QK = 32


def quantize_ref(x):
    x = np.asarray(x, dtype=np.float32).reshape(-1, QK)
    out = bytearray()
    for block in x:
        amax = np.float32(np.max(np.abs(block)))
        d = np.float32(amax / np.float32(127.0))
        idv = np.float32(1.0) / d if d != 0 else np.float32(0.0)
        x0 = (block * idv).astype(np.float32)
        # roundf: halves away from zero, exact in float64
        q = np.sign(x0) * np.floor(np.abs(x0.astype(np.float64)) + 0.5)
        out += np.float16(d).tobytes()
        out += q.astype(np.int8).tobytes()
    return bytes(out)


def quantize_babe(lib, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = (ctypes.c_uint8 * (x.size // QK * 34))()
    assert lib.babe_kv_quantize_row_q8_0(x.ctypes.data_as(ctypes.c_void_p), y, x.size) == 0
    return bytes(y)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 37.5, 1e4])
def test_quantize_matches_the_reference(lib, scale):
    rng = np.random.default_rng(int(scale * 1000) + 7)
    x = (rng.standard_normal(QK * 256) * scale).astype(np.float32)
    x[:QK] = 0.0  # a zero block: d = 0, no NaN
    x[QK:2 * QK] = np.linspace(-127.0, 127.0, QK, dtype=np.float32) * np.float32(0.5)
    assert quantize_babe(lib, x) == quantize_ref(x)


def test_dequantize_round_trip_error(lib):
    rng = np.random.default_rng(3)
    x = rng.uniform(-4, 4, QK * 64).astype(np.float32)
    q = quantize_babe(lib, x)
    y = np.empty(x.shape, dtype=np.float32)
    buf = (ctypes.c_uint8 * len(q)).from_buffer_copy(q)
    assert lib.babe_kv_dequantize_row_q8_0(buf, y.ctypes.data_as(ctypes.c_void_p), x.size) == 0
    d = np.frombuffer(q, dtype=np.uint8).reshape(-1, 34)[:, :2].copy().view(np.float16)
    d = d.astype(np.float32).repeat(QK)
    # d/2 from rounding plus up to 127 * (fp16(d) - d) from storing d as fp16
    assert np.all(np.abs(x - y) <= 0.57 * d + 1e-7)


def test_invalid_length_is_rejected(lib):
    x = np.zeros(33, dtype=np.float32)
    y = (ctypes.c_uint8 * 68)()
    assert lib.babe_kv_quantize_row_q8_0(x.ctypes.data_as(ctypes.c_void_p), y, 33) == -1
