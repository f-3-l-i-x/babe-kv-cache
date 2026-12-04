# Crosscheck against llama.cpp (plan 13.8, v0.2)

Option `BABE_KV_CROSSCHECK` (default off, local only, not in CI). The crosscheck
compares babe_kv with a llama.cpp build at commit `32da68d`. Known deviations
that a comparison must account for (details in `docs/semantics.md`):

- **Quantized K/V (S-34):** llama.cpp rotates quantized K/V by a Hadamard
  matrix by default (head dim a multiple of 64). Run llama.cpp with
  `LLAMA_ATTN_ROT_DISABLE=1` (or `llama_model_set_attn_rot(model, false)`)
  before comparing q8_0 bytes, q8_0 K-shift results or q8_0 outputs.
- **q8_0 rounding (S-01, S-02):** babe uses the reference quantizer;
  llama.cpp's CPU path uses the SIMD one (`qs` may differ by 1).
- **fp16 NaN encoding (S-03).**
- **`n_kv` padding (S-36):** set `n_kv_pad = 256` to get llama.cpp's view
  lengths and mask widths.
- **`seq_div` K-shift sign (S-08), `seq_cp` within a stream (S-19).**
