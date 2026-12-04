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
| `ggml_set_rows` in `cpy_k`/`cpy_v` | `ops::set_rows` | geplant (M1) |
| K-Shift-Graph mit `ggml_rope_ext` | `shift_fn`, Referenz in `babe_kv_ref` | geplant (M7) |
| `llama_io_write_i`/`llama_io_read_i`, `LLAMA_STATE_SEQ_FLAGS_*PARTIAL_ONLY` | `io_write_i`/`io_read_i`, `state_partial_only` | geplant (M7) |

## Verifizierte Fakten

Verifizierte Details zu den **(zv)**-Annahmen des Plans stehen in
`llama-verification.md`, sobald es angelegt ist.
