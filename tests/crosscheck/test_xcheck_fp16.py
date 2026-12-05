"""Crosscheck fp16 (docs/plan.md 13.8 item 1, semantics.md S-03, S-93).

babe_kv_fp32_to_fp16_row against ggml for every one of the 2^32 float32 bit
patterns (BABE_KV_CROSSCHECK_F16_STRIDE=k checks every k-th pattern plus
varying low bits, for a quick run):

  * ggml_fp32_to_fp16_row (libggml-base.so, the software converter
    GGML_FP32_TO_FP16 that quantize_row_q8_0_ref uses): bit-identical,
    NaN included;
  * ggml_cpu_fp32_to_fp16 (libggml-cpu.so, F16C; the from_float of
    GGML_TYPE_F16 that set_rows uses for f16 KV cache writes): bit-identical
    for every non-NaN input; NaN inputs give a NaN of the same sign on both
    sides, but F16C keeps the upper payload bits where ggml's software
    converter (and babe) write sign | 0x7E00 (S-03). These are counted and
    reported, not failed.

fp16 -> fp32 is compared for all 65536 patterns against both libraries
(bit-identical, NaN included).
"""

import os
import time

N_CHUNK = 1 << 24
ALL = 1 << 32


def _stride():
    s = int(os.environ.get("BABE_KV_CROSSCHECK_F16_STRIDE", "1"))
    assert s >= 1
    return s


def _patterns(np, chunk, stride):
    """The chunk-th block of N_CHUNK float32 bit patterns for the stride."""
    k = np.arange(chunk * N_CHUNK, (chunk + 1) * N_CHUNK, dtype=np.uint64)
    if stride > 1:
        k = k * np.uint64(stride) + (k % np.uint64(stride))
    return (k & np.uint64(ALL - 1)).astype(np.uint32)


def _special(np):
    f32 = [0.0, -0.0, 1.0, -1.0, 65504.0, -65504.0, 65519.99, 65520.0, -65520.0, 1e30, -1e30,
           np.inf, -np.inf, 6.1035156e-5, 6.1035e-5, 5.9604645e-8, 2.9802322e-8, 2.9802326e-8,
           1.4e-45, -1.4e-45, 1.1754942e-38, 2049.0, 2051.0, 4097.0, 0.5, 0.33333334]
    bits = np.array(f32, dtype=np.float32).view(np.uint32)
    nan = np.array([0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001, 0x7FBFFFFF, 0x7FFFFFFF,
                    0xFFFFFFFF, 0x7FA00000, 0x7F802000, 0x7FE00000], dtype=np.uint32)
    return np.concatenate([bits, nan])


def _is_nan(np, bits):
    return (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)


def _run(np, babe, ggml, x, out):
    n = x.size
    for name, fn in (("babe", babe.lib.babe_kv_fp32_to_fp16_row),
                     ("base", ggml.base.ggml_fp32_to_fp16_row),
                     ("cpu", ggml.cpu.ggml_cpu_fp32_to_fp16)):
        fn(x.ctypes.data, out[name].ctypes.data, n)


def test_set_rows_uses_the_cpu_converters(ggml):
    """The CPU backend's from_float (set_rows / cpy into the KV cache) is
    ggml_cpu_fp32_to_fp16 for f16 and quantize_row_q8_0 for q8_0."""
    import xcheck
    assert ggml.from_float(xcheck.GGML_TYPE_F16) == ggml.address(ggml.cpu.ggml_cpu_fp32_to_fp16)
    assert ggml.from_float(xcheck.GGML_TYPE_Q8_0) == ggml.address(ggml.cpu.quantize_row_q8_0)


def test_fp32_to_fp16_every_bit_pattern(np, babe, ggml):
    stride = _stride()
    n_chunks = -(-ALL // (N_CHUNK * stride))
    out = {k: np.empty(N_CHUNK, dtype=np.uint16) for k in ("babe", "base", "cpu")}
    checked = mis_base = mis_cpu = nan_cpu = nan_total = 0
    first_base = first_cpu = None
    t0 = time.time()
    for c in range(n_chunks + 1):
        x = _patterns(np, c, stride) if c < n_chunks else _special(np)
        o = out if c < n_chunks else {k: np.empty(x.size, dtype=np.uint16) for k in out}
        _run(np, babe, ggml, x, o)
        checked += x.size
        nan = _is_nan(np, x)
        nan_total += int(np.count_nonzero(nan))
        d = np.nonzero(o["babe"] != o["base"])[0]
        if d.size:
            mis_base += d.size
            first_base = first_base or (int(x[d[0]]), int(o["babe"][d[0]]), int(o["base"][d[0]]))
        d = o["babe"] != o["cpu"]
        if d.any():
            dn = d & ~nan
            if dn.any():
                i = int(np.nonzero(dn)[0][0])
                mis_cpu += int(np.count_nonzero(dn))
                first_cpu = first_cpu or (int(x[i]), int(o["babe"][i]), int(o["cpu"][i]))
            dnan = d & nan
            nan_cpu += int(np.count_nonzero(dnan))
            # a NaN stays a NaN with the input's sign on both sides
            for k in ("babe", "cpu"):
                h = o[k][dnan]
                assert np.all((h & 0x7C00) == 0x7C00) and np.all((h & 0x03FF) != 0)
                assert np.array_equal(h >> 15, (x[dnan] >> 31).astype(np.uint16))
    print(f"\nfp32 -> fp16: {checked} inputs (stride {stride}, {nan_total} NaN) in "
          f"{time.time() - t0:.1f} s")
    print(f"  vs ggml_fp32_to_fp16_row (libggml-base): {mis_base} mismatches")
    print(f"  vs ggml_cpu_fp32_to_fp16 (F16C, set_rows): {mis_cpu} non-NaN mismatches, "
          f"{nan_cpu} NaN inputs with another NaN payload (S-03)")
    assert mis_base == 0, f"first mismatch (x, babe, ggml): {[hex(v) for v in first_base]}"
    assert mis_cpu == 0, f"first mismatch (x, babe, ggml-cpu): {[hex(v) for v in first_cpu]}"


def test_fp16_to_fp32_every_bit_pattern(np, babe, ggml):
    h = np.arange(65536, dtype=np.uint32).astype(np.uint16)
    out = {}
    for name, fn in (("babe", babe.lib.babe_kv_fp16_to_fp32_row),
                     ("base", ggml.base.ggml_fp16_to_fp32_row),
                     ("cpu", ggml.cpu.ggml_cpu_fp16_to_fp32)):
        y = np.empty(h.size, dtype=np.uint32)
        fn(h.ctypes.data, y.ctypes.data, h.size)
        out[name] = y
    mis_base = int(np.count_nonzero(out["babe"] != out["base"]))
    mis_cpu = int(np.count_nonzero(out["babe"] != out["cpu"]))
    print(f"\nfp16 -> fp32: 65536 inputs; mismatches vs libggml-base {mis_base}, "
          f"vs libggml-cpu {mis_cpu}")
    assert mis_base == 0
    assert mis_cpu == 0
