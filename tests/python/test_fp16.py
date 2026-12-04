"""fp16 of babe_kv is bit-identical to numpy's float16 (IEEE binary16, round
to nearest even) for 10^6 random float32 bit patterns plus the special
values; f16 -> f32 is exact for all 65536 patterns. NaN inputs must stay NaN
(the payload is not compared)."""

import ctypes

import pytest

import babe_kv_ctypes as bk

np = pytest.importorskip("numpy")


def to_fp16(lib, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty(x.shape, dtype=np.uint16)
    lib.babe_kv_fp32_to_fp16_row(x.ctypes.data_as(ctypes.c_void_p),
                                 y.ctypes.data_as(ctypes.c_void_p), x.size)
    return y


def test_fp32_to_fp16_matches_numpy(lib):
    rng = np.random.default_rng(1234)
    bits = rng.integers(0, 2**32, size=1_000_000, dtype=np.uint64).astype(np.uint32)
    x = bits.view(np.float32)
    special = np.array([0.0, -0.0, 1.0, -1.0, 65504.0, 65505.0, 65519.99, 65520.0, 1e-8,
                        5.96e-8, 2.98e-8, 2.9802322e-8, 6.1035156e-5, 6.1035e-5, np.inf,
                        -np.inf, 1e30, -1e-30, 0.5, 2049.0, 2051.0, 4097.0],
                       dtype=np.float32)
    x = np.concatenate([x, special])
    got = to_fp16(lib, x)
    nan = np.isnan(x)
    with np.errstate(over="ignore", invalid="ignore"):  # > 65504 -> inf is expected
        want = x.astype(np.float16).view(np.uint16)
    mismatch = np.nonzero((got != want) & ~nan)[0]
    assert mismatch.size == 0, (
        f"{mismatch.size} mismatches, first: x={x[mismatch[0]]!r} "
        f"babe={got[mismatch[0]]:#06x} numpy={want[mismatch[0]]:#06x}")
    assert np.all(np.isnan(got[nan].view(np.float16)))


def test_fp16_to_fp32_is_exact_for_all_patterns(lib):
    h = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    y = np.empty(h.shape, dtype=np.float32)
    lib.babe_kv_fp16_to_fp32_row(h.ctypes.data_as(ctypes.c_void_p),
                                 y.ctypes.data_as(ctypes.c_void_p), h.size)
    want = h.view(np.float16).astype(np.float32)
    nan = np.isnan(want)
    assert np.array_equal(y[~nan].view(np.uint32), want[~nan].view(np.uint32))
    assert np.all(np.isnan(y[nan]))
