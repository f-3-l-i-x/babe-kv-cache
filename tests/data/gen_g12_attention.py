#!/usr/bin/env python3
"""Generate tests/data/g12_attention.bin, the numpy oracle for golden test G-12
(docs/plan.md 13.3): board attention with 32 query heads, 8 KV heads of
dimension 128, 12 new tokens at positions 9..20 attending to n_kv = 21 cells
under a causal mask, scale 1/sqrt(128).

Inputs are exact in float32 and reproduced by tests/golden/g12_attention_test.cpp:
  q[t][h][d]  = ((t*31 + h*17 + d*7)  % 29 - 14) / 16
  k[c][hk][d] = ((c*13 + hk*5 + d*11) % 23 - 11) / 16
  v[c][hk][d] = ((c*7  + hk*3 + d*5)  % 19 -  9) /  8
The reference is computed in float64 and stored as float32.

File layout (little endian):
  char[8]  magic "BKVG12\\0\\1"
  u32      n_head, n_head_kv, head_dim, n_tokens, n_kv, pos0
  f32      probs[n_head][n_tokens][n_kv]
  f32      out[n_tokens][n_head][head_dim]

Usage: python3 -I tests/data/gen_g12_attention.py [output]
"""
import pathlib
import struct
import sys

import numpy as np

N_HEAD, N_HEAD_KV, HEAD_DIM = 32, 8, 128
N_TOKENS, N_KV, POS0 = 12, 21, 9


def inputs():
    t = np.arange(N_TOKENS)[:, None, None]
    h = np.arange(N_HEAD)[None, :, None]
    d = np.arange(HEAD_DIM)[None, None, :]
    q = ((t * 31 + h * 17 + d * 7) % 29 - 14) / 16.0
    c = np.arange(N_KV)[:, None, None]
    hk = np.arange(N_HEAD_KV)[None, :, None]
    k = ((c * 13 + hk * 5 + d * 11) % 23 - 11) / 16.0
    v = ((c * 7 + hk * 3 + d * 5) % 19 - 9) / 8.0
    return q, k, v


def main():
    out_path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                            pathlib.Path(__file__).with_name("g12_attention.bin"))
    q, k, v = inputs()
    scale = 1.0 / np.sqrt(HEAD_DIM)
    assert abs(scale - 0.08838834764831845) < 1e-16

    # causal mask: token r has position POS0 + r and sees cells 0..POS0 + r
    pos = POS0 + np.arange(N_TOKENS)
    mask = np.where(np.arange(N_KV)[None, :] <= pos[:, None], 0.0, -np.inf)
    assert int(np.isfinite(mask).sum()) == 186 and int(np.isinf(mask).sum()) == 66

    group = N_HEAD // N_HEAD_KV
    probs = np.zeros((N_HEAD, N_TOKENS, N_KV))
    out = np.zeros((N_TOKENS, N_HEAD, HEAD_DIM))
    for h in range(N_HEAD):
        hk = h // group
        s = q[:, h, :] @ k[:, hk, :].T * scale + mask      # [n_tokens, n_kv]
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        probs[h] = p
        out[:, h, :] = p @ v[:, hk, :]

    with open(out_path, "wb") as f:
        f.write(b"BKVG12\0\1")
        f.write(struct.pack("<6I", N_HEAD, N_HEAD_KV, HEAD_DIM, N_TOKENS, N_KV, POS0))
        f.write(probs.astype("<f4").tobytes())
        f.write(out.astype("<f4").tobytes())
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
