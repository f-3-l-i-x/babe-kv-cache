# Mapping llama.cpp → babe_kv

Reference: llama.cpp, commit `32da68d`. This table is maintained at every
milestone. Each row names the source in llama.cpp and the counterpart in
`babe_kv`. Behavioural deviations are listed in
[`semantics.md`](semantics.md).

## Types and classes

| llama.cpp | babe_kv | Status |
|---|---|---|
| `llama_memory_i`, `llama_memory_context_i`, `llama_memory_status` | `memory_i`, `memory_context_i`, `memory_status` | planned (M3) |
| `llama_kv_cells` | `kv_cells` | planned (M3) |
| `llama_kv_cache`, `slot_info`, `llama_kv_cache_context` | `kv_cache`, `kv_cache::slot_info`, `kv_cache_context` | planned (M3/M5) |
| `llama_kv_cache_iswa` | `kv_cache_iswa` | planned (M8) |
| `llama_memory_recurrent` | `memory_recurrent` | planned (M9) |
| `llama_memory_hybrid` | `memory_hybrid` | planned (M10) |
| `llama_batch`, `llama_ubatch`, `llama_batch_allocr` | `batch_view`, `ubatch`, `batch_allocr` | planned (M2) |
| `llama_hparams` (layer part), `llama_cparams` (memory part) | `model_memory_spec`, `memory_params` | planned (M2) |
| `llama_model::create_memory` | `memory_registry::create` | planned (M6) |
| `ggml_set_rows` in `cpy_k`/`cpy_v` (`ggml/src/ggml-cpu/ops.cpp:5631-5713`) | `ops::set_rows`, `ops::set_cols` (transposed V) | implemented (M1) |
| `ggml_type` F32/F16/Q8_0 (`ggml/include/ggml.h:219-227`), `ggml_row_size` | `dtype`, `traits`, `row_bytes` | implemented (M1) |
| `GGML_FP32_TO_FP16`/`GGML_FP16_TO_FP32` (`ggml/src/ggml-impl.h:439-486`) | `fp32_to_fp16`, `fp16_to_fp32` | implemented (M1), NaN see `semantics.md` S-03 |
| `block_q8_0`, `quantize_row_q8_0_ref`, `dequantize_row_q8_0` (`ggml/src/ggml-common.h:251-256`, `ggml/src/ggml-quants.c:273-296, 556-570`) | `block_q8_0`, `quantize_row_q8_0`, `dequantize_row_q8_0` | implemented (M1), see S-01/S-02 |
| `ggml_get_rows` (dequantization on read) | `ops::get_rows_f32` | implemented (M1) |
| `LLAMA_MAX_SEQ` (`src/llama-cparams.h:8`) | `max_seq` | implemented (M1) |
| `ggml_rope_ext` NORM/NEOX (`ggml/src/ggml-cpu/ops.cpp:6318-6600`) | `ref::rope_f32`, `ref::rope_shift_rows` | implemented (M1, reference), see S-04 |
| K-shift graph with `ggml_rope_ext` | `shift_fn`, reference in `babe_kv_ref` | planned (M7) |
| `llama_io_write_i`/`llama_io_read_i`, `LLAMA_STATE_SEQ_FLAGS_*PARTIAL_ONLY` | `io_write_i`/`io_read_i`, `state_partial_only` | planned (M7) |

## Verified facts

Verified details on the plan's **(tbv)** assumptions are in
[`llama-verification.md`](llama-verification.md).
