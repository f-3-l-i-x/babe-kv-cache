# Crosscheck against llama.cpp (plan 13.8)

Option `BABE_KV_CROSSCHECK` (default off, needs `BABE_KV_BUILD_TESTS`), ctest
label `crosscheck`, **local only, not in CI**. Nothing is built from the
llama.cpp sources: the crosscheck loads the ggml libraries that
llama-cpp-python ships as a binary (the plan's intended method).

## Item 1 (v0.1): numerics without a model

`test_xcheck_fp16.py` and `test_xcheck_q8_0.py` (pytest, ctypes, numpy)
compare babe's conversions, called through the host C facade
(`libbabe_kv_host.so`: `babe_kv_fp32_to_fp16_row`, `babe_kv_fp16_to_fp32_row`,
`babe_kv_quantize_row_q8_0`), with `libggml-base.so` and `libggml-cpu.so`.

### Running it

```sh
python -m pip install llama-cpp-python numpy pytest   # into a venv
cmake --preset dev-release -B build/xcheck -DBABE_KV_CROSSCHECK=ON \
  -DPython3_EXECUTABLE=/path/to/venv/bin/python
cmake --build build/xcheck
ctest --test-dir build/xcheck -L crosscheck -V    # -V prints the counts below
```

The libraries are found in the `lib/` directory of the `llama_cpp` package of
that interpreter (without importing it). `-DBABE_KV_GGML_LIB_DIR=<dir>` (CMake
cache) or the environment variable `BABE_KV_GGML_LIB_DIR` points to another
directory with `libggml-base.so` and `libggml-cpu.so`. Without the libraries
or numpy the tests report **skipped** (exit code 77, `SKIP_RETURN_CODE`).
The full run takes about 1-1.5 minutes on the reference machine (most of
it the 2^32 fp16 inputs). Quick runs: `BABE_KV_CROSSCHECK_F16_STRIDE=64`
checks every 64th float32 pattern instead of all 2^32;
`BABE_KV_CROSSCHECK_Q8_BLOCKS=<n>` sets the q8_0 blocks per input class
(default 2^20). Sanitizer builds work like the Python tests (the sanitizer
runtime is preloaded).

### Exported names (plan 13.8 (tbv), semantics.md S-92, S-93)

llama-cpp-python 0.3.38 (`nm -D`):

| Library | Function | Role |
|---|---|---|
| `libggml-base.so` | `ggml_fp32_to_fp16_row`, `ggml_fp16_to_fp32_row` | software converter `GGML_FP32_TO_FP16` / `GGML_FP16_TO_FP32` |
| `libggml-base.so` | `quantize_row_q8_0_ref` | the reference quantizer |
| `libggml-base.so` | `ggml_quantize_chunk(GGML_TYPE_Q8_0, ...)` | `quantize_q8_0` = the **reference** path, not the SIMD one |
| `libggml-cpu.so` | `ggml_cpu_fp32_to_fp16`, `ggml_cpu_fp16_to_fp32` | F16C conversion |
| `libggml-cpu.so` | `quantize_row_q8_0` | SIMD quantizer (AVX2 build: `127 / amax`, round half to even) |
| `libggml-cpu.so` | `ggml_get_type_traits_cpu`, `ggml_cpu_init` | the CPU type traits |

`test_set_rows_uses_the_cpu_converters` checks that the CPU backend's
`from_float` for `GGML_TYPE_F16` / `GGML_TYPE_Q8_0` (what `ggml_set_rows` and
`ggml_cpy` use for llama.cpp's KV cache writes) is `ggml_cpu_fp32_to_fp16` /
`quantize_row_q8_0`, so the SIMD comparison is against the bytes llama.cpp's
CPU backend stores.

### What is compared and the result

Reference run: llama-cpp-python 0.3.38, Release and Debug builds of babe
(gcc 13), Intel Xeon @ 2.30 GHz (KVM guest, AVX2, AVX-512, F16C).

**fp16** (all 2^32 float32 bit patterns plus 36 named special values; all
65536 halves for f16 -> f32):

| Comparison | Inputs | Result |
|---|---|---|
| f32 -> f16 vs `ggml_fp32_to_fp16_row` | 4 294 967 296 | **bit-identical**, NaN included |
| f32 -> f16 vs `ggml_cpu_fp32_to_fp16` (F16C) | 4 294 967 296 | bit-identical for every non-NaN input; 16 744 448 of the 16 777 214 NaN patterns give another NaN payload (S-03: F16C keeps the upper payload bits, ggml's software converter and babe write `sign \| 0x7E00`); sign and NaN-ness always agree |
| f16 -> f32 vs both libraries | 65 536 | **bit-identical**, NaN included |

**q8_0** (9 input classes of 2^20 blocks each, 268 436 128 values): normal,
uniform, K/V-like rows with one magnitude per block (10^-6 .. 10^4), every
element its own magnitude (e^-80 .. e^80), integers with amax 127, exact
halfway values (every `x * id` is `k + 0.5`), subnormal inputs, random
float32 bit patterns (NaN and Inf included) and 21 hand-made blocks (zeros,
±max, tiny, one-hot, NaN / Inf at the first, a middle and the last place).
A block is "defined" when C defines the reference's `float -> int8_t`
conversion (finite and every `|x * id| <= 127.5`); the others are
"undefined" (non-finite input, or a subnormal `amax` whose `1 / d`
overflows; S-01).

| Comparison | Result |
|---|---|
| vs `quantize_row_q8_0_ref` | **bit-identical**: 7 469 097 defined and 919 532 undefined blocks (the library is a gcc build, whose scalar code babe's definition of the undefined conversion follows, S-01) |
| vs `ggml_quantize_chunk(GGML_TYPE_Q8_0)` | **bit-identical** (all classes; two calls through `start`) |
| vs `quantize_row_q8_0` (SIMD, `set_rows`) | defined blocks with a non-zero fp16 scale (7 193 166 blocks, 230 181 312 quants): the scale `d` is identical in every block and every quant differs by **at most 1 LSB**; 16 380 486 quants differ (16 380 381 at exact halves, 105 through the other `id`), in 1 048 842 blocks |

The 1-LSB deviations per class (quants that differ / all quants of the
class; "halfway": both paths compute the same `x * id`, an exact `.5`;
"scale": `127 / amax` and `1 / (amax / 127)` put `x * id` on different
sides of a `.5`):

| Class | Differing quants | Rate | halfway / scale |
|---|---|---|---|
| normal | 72 of 33 554 432 | 2.1e-6 | 45 / 27 |
| uniform | 106 of 33 554 432 | 3.2e-6 | 62 / 44 |
| K/V-like rows | 83 of 32 828 128 | 2.5e-6 | 51 / 32 |
| wide range | 4 of 33 554 432 | 1.2e-7 | 2 / 2 |
| integers (amax 127) | 0 of 33 554 432 | 0 | 0 / 0 |
| exact halves | 16 380 220 of 33 554 432 | 0.49 | 16 380 220 / 0 |
| bit patterns (finite blocks) | 1 of 29 580 768 | 3.4e-8 | 1 / 0 |

Only counted, not failed (S-01, S-93): 245 063 of the 275 931 defined
blocks whose scale is 0 as fp16 differ (their quants are irrelevant, the
block dequantizes to 0; the SIMD path's `id = 127 / amax` overflows to inf
for `amax < 127 / FLT_MAX` and writes -128), and all 919 532 undefined
blocks differ (the SIMD path saturates, the reference truncates).

## Item 2 (v0.2): with a small local GGUF

Not part of v0.1. Known deviations that a comparison must account for
(details in `docs/semantics.md`):

- **Quantized K/V (S-34):** llama.cpp rotates quantized K/V by a Hadamard
  matrix by default (head dim a multiple of 64). Run llama.cpp with
  `LLAMA_ATTN_ROT_DISABLE=1` (or `llama_model_set_attn_rot(model, false)`)
  before comparing q8_0 bytes, q8_0 K-shift results or q8_0 outputs.
- **q8_0 rounding (S-01, S-02, S-93):** babe uses the reference quantizer;
  llama.cpp's CPU path uses the SIMD one (`qs` may differ by 1, see above).
- **fp16 NaN encoding (S-03).**
- **`n_kv` padding (S-36):** set `n_kv_pad = 256` to get llama.cpp's view
  lengths and mask widths.
- **`seq_div` K-shift sign (S-08), `seq_cp` within a stream (S-19).**
- The export names, the KV size log line and the state format to parse are
  listed in S-92.
