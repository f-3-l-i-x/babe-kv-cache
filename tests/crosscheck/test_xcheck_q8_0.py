"""Crosscheck q8_0 (docs/plan.md 13.8 item 1, semantics.md S-01, S-02, S-93).

babe_kv_quantize_row_q8_0 against ggml on several input classes (about
2.6 * 10^8 values; BABE_KV_CROSSCHECK_Q8_BLOCKS sets the blocks per class):

  * quantize_row_q8_0_ref (libggml-base.so): bit-identical, every block.
    "Defined" blocks are those for which C defines the reference's float ->
    int8 conversion (finite input and every |x * id| <= 127.5); "undefined"
    blocks (NaN or Inf in the block, or a subnormal amax whose 1 / d
    overflows) are reported separately and are bit-identical as well,
    because llama-cpp-python's library is a gcc build, whose scalar code
    babe's definition of the conversion follows (S-01);
  * ggml_quantize_chunk(GGML_TYPE_Q8_0) (libggml-base.so): bit-identical (it
    calls quantize_row_q8_0_ref, S-92);
  * quantize_row_q8_0 (libggml-cpu.so, the SIMD path that set_rows uses for
    q8_0 KV cache writes): for every defined block the scale d is identical
    and every quant differs by at most 1 (1 LSB). The 1-LSB deviations are
    counted per class and split by cause: "halfway" (both paths compute the
    same x * id, an exact .5, which the reference rounds away from zero and
    the SIMD path to even) and "scale" (the SIMD path multiplies by 127 / amax
    instead of 1 / (amax / 127), which moves x * id across a .5 boundary).
    Blocks whose scale is 0 as fp16 (every quant is irrelevant: the block
    dequantizes to 0) and undefined blocks are only counted: the SIMD path
    saturates where the reference truncates (S-01), and its id = 127 / amax
    overflows to inf for amax < 127 / FLT_MAX (quants -128).
"""

import os
import time

import pytest

QK = 32
BLOCK = 34


def _blocks_per_class():
    return int(os.environ.get("BABE_KV_CROSSCHECK_Q8_BLOCKS", str(1 << 20)))


def _classes(np, nb):
    """(name, generator) of the input classes; each yields nb * 32 float32."""
    def normal(rng):
        return rng.standard_normal(nb * QK, dtype=np.float32)

    def uniform(rng):
        return rng.uniform(-1.0, 1.0, nb * QK).astype(np.float32)

    def block_scales(rng):  # K/V-like rows: one magnitude per block
        s = np.float32(10.0) ** rng.uniform(-6, 4, nb).astype(np.float32)
        return (rng.standard_normal((nb, QK), dtype=np.float32) * s[:, None]).ravel()

    def wide(rng):  # every element its own magnitude
        e = rng.uniform(-80, 80, nb * QK)
        return (rng.standard_normal(nb * QK) * np.exp(e)).astype(np.float32)

    def integers(rng):  # amax 127: d = 1, id = 1, x * id is exact
        x = rng.integers(-127, 128, (nb, QK)).astype(np.float32)
        x[:, 0] = 127.0
        return x.ravel()

    def halfway(rng):  # x * id = k + 0.5 exactly, every element a tie
        x = rng.integers(-127, 127, (nb, QK)).astype(np.float32) + np.float32(0.5)
        x[:, 0] = 127.0
        return x.ravel()

    def tiny(rng):  # subnormal inputs, amax subnormal, 1 / d can be inf
        s = np.float32(2.0) ** rng.integers(-149, -120, nb).astype(np.float32)
        return (rng.uniform(-1, 1, (nb, QK)).astype(np.float32) * s[:, None]).ravel()

    def bit_patterns(rng):  # every float32, NaN and Inf included
        return rng.integers(0, 1 << 32, nb * QK, dtype=np.uint64).astype(np.uint32).view(
            np.float32)

    def special(rng):
        del rng
        f = np.float32
        rows = [
            np.zeros(QK, f), -np.zeros(QK, f), np.full(QK, 1.0, f), np.full(QK, -3.5, f),
            np.eye(1, QK, 7, dtype=f)[0], np.full(QK, np.finfo(f).max, f),
            np.full(QK, -np.finfo(f).max, f), np.full(QK, np.finfo(f).tiny, f),
            np.full(QK, 1.4e-45, f), np.linspace(-127, 127, QK, dtype=f) * f(0.5),
            np.linspace(-1, 1, QK, dtype=f), np.arange(QK, dtype=f) - f(15.5),
        ]
        for v in (np.inf, -np.inf, np.nan):
            for i in (0, 5, 31):
                r = np.linspace(-2, 2, QK, dtype=f)
                r[i] = v
                rows.append(r)
        return np.concatenate(rows)

    return [("normal", normal), ("uniform", uniform), ("block_scales", block_scales),
            ("wide", wide), ("integers", integers), ("halfway", halfway), ("tiny", tiny),
            ("bit_patterns", bit_patterns), ("special", special)]


def _quantize(np, fn, x):
    y = np.empty((x.size // QK, BLOCK), dtype=np.uint8)
    rc = fn(x.ctypes.data, y.ctypes.data, x.size)
    assert rc in (None, 0)
    return y


def _quantize_chunk(np, ggml, x):
    import xcheck
    n_per_row = QK * 64 if (x.size // QK) % 64 == 0 else QK
    nrows = x.size // n_per_row
    y = np.empty((x.size // QK, BLOCK), dtype=np.uint8)
    half = nrows // 2
    # two calls: rows [0, half) and [half, nrows) through the start argument
    for start, rows in ((0, half), (half * n_per_row, nrows - half)):
        if rows == 0:
            continue
        written = ggml.base.ggml_quantize_chunk(xcheck.GGML_TYPE_Q8_0, x.ctypes.data,
                                                y.ctypes.data, start, rows, n_per_row, None)
        assert written == rows * n_per_row // QK * BLOCK
    return y


def _scaled(np, x):
    """x * id of the reference and of the SIMD path, per element ([nb, 32])."""
    f = np.float32
    blk = x.reshape(-1, QK)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        amax = np.max(np.abs(blk), axis=1)
        d = amax / f(127.0)
        id_ref = np.where(d != 0, f(1.0) / d, f(0.0)).astype(f)
        id_simd = np.where(amax != 0, f(127.0) / amax, f(0.0)).astype(f)
        return (blk * id_ref[:, None]).astype(f), (blk * id_simd[:, None]).astype(f)


def _deviation_causes(np, v_ref, v_simd, diff):
    """Splits the differing quants of defined blocks into halfway and scale."""
    f = np.float32
    same = (v_ref == v_simd) & diff
    tie = same & (np.abs(v_ref - np.trunc(v_ref)) == f(0.5))
    return int(np.count_nonzero(tie)), int(np.count_nonzero(diff & ~same)), int(
        np.count_nonzero(same & ~tie))


@pytest.fixture(scope="module")
def results(np, babe, ggml):
    """Quantizes every class with every implementation once."""
    nb = _blocks_per_class()
    out = []
    t0 = time.time()
    for i, (name, gen) in enumerate(_classes(np, nb)):
        x = np.ascontiguousarray(gen(np.random.default_rng(1000 + i)), dtype=np.float32)
        r = {
            "name": name, "x": x,
            "babe": _quantize(np, babe.lib.babe_kv_quantize_row_q8_0, x),
            "ref": _quantize(np, ggml.base.quantize_row_q8_0_ref, x),
            "chunk": _quantize_chunk(np, ggml, x),
            "simd": _quantize(np, ggml.cpu.quantize_row_q8_0, x),
        }
        r["finite"] = np.isfinite(x.reshape(-1, QK)).all(axis=1)
        # defined in C: every x * id of the reference fits int8 after
        # rounding (S-01); excludes non-finite blocks and a subnormal amax
        # whose 1 / d overflows
        r["v_ref"], r["v_simd"] = _scaled(np, x)
        with np.errstate(invalid="ignore"):
            r["defined"] = r["finite"] & (np.abs(r["v_ref"]) <= np.float32(127.5)).all(axis=1)
        out.append(r)
    total = sum(r["x"].size for r in out)
    print(f"\nq8_0: {total} values in {len(out)} classes ({nb} blocks per class), "
          f"quantized in {time.time() - t0:.1f} s")
    return out


def test_bit_identical_to_quantize_row_q8_0_ref(np, results):
    lines, bad = [], []
    for r in results:
        diff = (r["babe"] != r["ref"]).any(axis=1)
        fin = r["defined"]
        n_fin, n_nf = int(np.count_nonzero(fin)), int(np.count_nonzero(~fin))
        d_fin, d_nf = int(np.count_nonzero(diff & fin)), int(np.count_nonzero(diff & ~fin))
        lines.append(f"  {r['name']:<13} defined blocks {n_fin:>8}: {d_fin} differ; "
                     f"undefined blocks {n_nf:>7}: {d_nf} differ")
        if d_fin or d_nf:
            bad.append(r["name"])
    print("\nvs quantize_row_q8_0_ref (libggml-base):\n" + "\n".join(lines))
    assert not bad, f"classes with differing blocks: {bad} (undefined blocks: S-01)"


def test_bit_identical_to_ggml_quantize_chunk(np, results):
    bad = [r["name"] for r in results if not np.array_equal(r["babe"], r["chunk"])]
    print(f"\nvs ggml_quantize_chunk(GGML_TYPE_Q8_0): {len(results) - len(bad)} of "
          f"{len(results)} classes bit-identical")
    assert not bad


def test_simd_path_differs_by_at_most_one_lsb(np, results):
    lines = []
    keys = ("elems", "blocks", "dev", "dev_blocks", "halfway", "scale", "zero", "zero_diff",
            "undef", "undef_diff")
    tot = dict.fromkeys(keys, 0)
    for r in results:
        defined = r["defined"]
        assert np.array_equal(r["babe"][defined, :2], r["simd"][defined, :2]), (
            f"{r['name']}: the scale d differs")
        # a scale that is 0 as fp16 makes every quant irrelevant (the block
        # dequantizes to 0); the SIMD path's id = 127 / amax overflows for
        # amax < 127 / FLT_MAX and gives -128 there
        zero = defined & ((r["babe"][:, 0] == 0) & ((r["babe"][:, 1] & 0x7F) == 0))
        cmp = defined & ~zero
        qb = r["babe"][cmp, 2:].view(np.int8).astype(np.int16)
        qs = r["simd"][cmp, 2:].view(np.int8).astype(np.int16)
        delta = np.abs(qb - qs)
        assert delta.size == 0 or int(delta.max()) <= 1, f"{r['name']}: a quant differs by > 1"
        diff = delta != 0
        halfway, scale, other = _deviation_causes(np, r["v_ref"][cmp], r["v_simd"][cmp], diff)
        assert other == 0, f"{r['name']}: {other} deviations of unknown cause"

        def n_diff(mask):
            return int(np.count_nonzero((r["babe"][mask] != r["simd"][mask]).any(axis=1)))

        c = {"elems": qb.size, "blocks": qb.shape[0], "dev": int(np.count_nonzero(diff)),
             "dev_blocks": int(np.count_nonzero(diff.any(axis=1))), "halfway": halfway,
             "scale": scale, "zero": int(np.count_nonzero(zero)), "zero_diff": n_diff(zero),
             "undef": int(np.count_nonzero(~defined)), "undef_diff": n_diff(~defined)}
        for k in keys:
            tot[k] += c[k]
        lines.append(_simd_line(r["name"], c))
    lines.append(_simd_line("total", tot))
    print("\nvs quantize_row_q8_0 (libggml-cpu SIMD, set_rows); defined blocks with a "
          "non-zero fp16 scale: d identical, |delta q| <= 1; blocks whose fp16 scale is 0 and "
          "undefined blocks (non-finite input or |x * id| > 127.5, S-01) are only counted\n"
          + "\n".join(lines))


def _simd_line(name, c):
    return (f"  {name:<13} {c['elems']:>9} quants: {c['dev']:>8} differ by 1 LSB "
            f"({c['dev'] / max(c['elems'], 1):.2e}; halfway {c['halfway']}, scale {c['scale']}) "
            f"in {c['dev_blocks']} of {c['blocks']} blocks; zero-scale blocks "
            f"{c['zero_diff']} of {c['zero']} differ; undefined blocks {c['undef_diff']} of "
            f"{c['undef']} differ")
