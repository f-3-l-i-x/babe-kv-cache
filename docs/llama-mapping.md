# Abbildung llama.cpp → babe_kv

Referenz: llama.cpp, Commit `32da68d`. Diese Tabelle wird bei jedem
Meilenstein gepflegt. Jede Zeile nennt die Quelle in llama.cpp und das
Gegenstück in `babe_kv`. Abweichungen im Verhalten stehen in
[`semantics.md`](semantics.md).

## Typen und Klassen

| llama.cpp | babe_kv | Status |
|---|---|---|
| `llama_memory_i`, `llama_memory_context_i`, `llama_memory_status` | `memory_i`, `memory_context_i`, `memory_status` | geplant (M3) |
| `llama_kv_cells` | `kv_cells` | geplant (M3) |
| `llama_kv_cache`, `slot_info`, `llama_kv_cache_context` | `kv_cache`, `kv_cache::slot_info`, `kv_cache_context` | geplant (M3/M5) |
| `llama_kv_cache_iswa` | `kv_cache_iswa` | geplant (M8) |
| `llama_memory_recurrent` | `memory_recurrent` | geplant (M9) |
| `llama_memory_hybrid` | `memory_hybrid` | geplant (M10) |
| `llama_batch`, `llama_ubatch`, `llama_batch_allocr` | `batch_view`, `ubatch`, `batch_allocr` | geplant (M2) |
| `llama_hparams` (Layer-Teil), `llama_cparams` (Speicher-Teil) | `model_memory_spec`, `memory_params` | geplant (M2) |
| `llama_model::create_memory` | `memory_registry::create` | geplant (M6) |
| `ggml_set_rows` in `cpy_k`/`cpy_v` (`ggml/src/ggml-cpu/ops.cpp:5631-5713`) | `ops::set_rows`, `ops::set_cols` (transponiertes V) | umgesetzt (M1) |
| `ggml_type` F32/F16/Q8_0 (`ggml/include/ggml.h:219-227`), `ggml_row_size` | `dtype`, `traits`, `row_bytes` | umgesetzt (M1) |
| `GGML_FP32_TO_FP16`/`GGML_FP16_TO_FP32` (`ggml/src/ggml-impl.h:439-486`) | `fp32_to_fp16`, `fp16_to_fp32` | umgesetzt (M1), NaN siehe `semantics.md` S-03 |
| `block_q8_0`, `quantize_row_q8_0_ref`, `dequantize_row_q8_0` (`ggml/src/ggml-common.h:251-256`, `ggml/src/ggml-quants.c:273-296, 556-570`) | `block_q8_0`, `quantize_row_q8_0`, `dequantize_row_q8_0` | umgesetzt (M1), siehe S-01/S-02 |
| `ggml_get_rows` (Dequantisierung beim Lesen) | `ops::get_rows_f32` | umgesetzt (M1) |
| `LLAMA_MAX_SEQ` (`src/llama-cparams.h:8`) | `max_seq` | umgesetzt (M1) |
| `ggml_rope_ext` NORM/NEOX (`ggml/src/ggml-cpu/ops.cpp:6318-6600`) | `ref::rope_f32`, `ref::rope_shift_rows` | umgesetzt (M1, Referenz), siehe S-04 |
| K-Shift-Graph mit `ggml_rope_ext` | `shift_fn`, Referenz in `babe_kv_ref` | geplant (M7) |
| `llama_io_write_i`/`llama_io_read_i`, `LLAMA_STATE_SEQ_FLAGS_*PARTIAL_ONLY` | `io_write_i`/`io_read_i`, `state_partial_only` | geplant (M7) |

## Verifizierte Fakten

Verifizierte Details zu den **(zv)**-Annahmen des Plans stehen in
[`llama-verification.md`](llama-verification.md).
