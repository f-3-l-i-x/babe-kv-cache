# Mapping llama.cpp → babe_kv

Reference: llama.cpp, commit `32da68d`. This table is maintained at every
milestone. Each row names the source in llama.cpp and the counterpart in
`babe_kv`. Behavioural deviations are listed in
[`semantics.md`](semantics.md).

## Types and classes

| llama.cpp | babe_kv | Status |
|---|---|---|
| `llama_memory_i`, `llama_memory_context_i`, `llama_memory_status` (+ `_combine`, `_is_fail`) | `memory_i`, `memory_context_i`, `attn_context_i`, `recr_context_i`, `memory_status` (`combine`, `is_fail`), `detail::composable_i` | implemented (M3) |
| `llama_kv_cells` (`src/llama-kv-cells.h`) | `kv_cells`, `seq_set` | implemented (M3), see S-08, S-24, S-25 |
| `llama_kv_cache`, `slot_info`, `llama_kv_cache_context` (`src/llama-kv-cache.{h,cpp}`) | `kv_cache`, `kv_cache::slot_info`, `kv_cache_context` | metadata implemented (M3: `find_slot`, `apply_ubatch`, `prepare`, `seq_*`, mask, `init_*`, `update`), data path implemented (M5: `cpy_k`/`cpy_v`/`get_k`/`get_v`, immediate stream copies), state I/O implemented (M7: `state_write`/`state_read`, payload `babe.kv.1` = llama.cpp's layout, atomic read); see S-18 to S-27, S-33, S-44, S-45 |
| `llama_hparams::is_masked_swa` (`src/llama-hparams.h:569-603`) | `kv_cache::is_masked_swa` | implemented (M3) |
| `llama_kv_cache_iswa`, `llama_kv_cache_iswa_context` (`src/llama-kv-cache-iswa.{h,cpp}`) | `kv_cache_iswa` (`get_base`, `get_swa`, `swa_size`) on `composite_memory`, `composite_context` | implemented (M8): split attempts, SWA positions, `get_can_shift`, tagged state sections, atomic (partial) reads, verified with the testkit model (`shadow_iswa`), G-16 / G-17 and golden state files; see S-30, S-52 to S-63 |
| `llama_memory_recurrent`, `mem_cell`, `llama_memory_recurrent_context` (`src/llama-memory-recurrent.{h,cpp}`) | `memory_recurrent` (`cell`, `slot_info`, `find_slot`, `apply_ubatch`, `prepare`), `memory_recurrent_context` (`recr_context_i`: `cell`, `s_copy`, `get_r`, `get_s`) | implemented (M9): size, f32 r/s tensors, split, `find_slot` with the reorder, copy-on-write and zeroing in `apply()`, `seq_*` with D3, state payload `babe.recurrent.1` = llama.cpp's layout, atomic staged reads; verified with the testkit model (`shadow_recurrent`), `toy_recurrent`, G-17, golden state files and the conformance suite; see S-07, S-64 to S-74 |
| `llama_memory_hybrid`, `llama_memory_hybrid_context` (`src/llama-memory-hybrid.{h,cpp}`) | `memory_hybrid` (`get_mem_attn`, `get_mem_recr`) on `composite_memory` (batch order), `composite_context` | implemented (M10): children, split (C2), the `seq_rm` order of C3 with D3, the other sequence operations under H1, positions and `get_can_shift` (C4), tagged state sections with the atomic checkpoint restore (C5), the window of a pure-SWA attention part keeps each sequence's last position; verified with the testkit model (`shadow_hybrid`), `toy_hybrid`, G-15, G-17, golden state files and the conformance suite; see S-75 to S-86 |
| `llama_memory_hybrid_iswa` (`src/llama-memory-hybrid-iswa.{h,cpp}`) | - (attention layers that mix full and sliding-window attention next to recurrent layers are `unsupported`; a pure-SWA attention part is one windowed `kv_cache`) | v0.2, see S-75 |
| `llama_batch`, `llama_ubatch`, `llama_batch_allocr` (`src/llama-batch.{h,cpp}`) | `batch_view`, `ubatch`, `batch_allocr` (`init`, `split_simple`, `split_equal` incl. `n_keep_tail`, `split_seq`, `ubatch_reserve`, `get_out_ids` → `out_ids`) | implemented (M2), see S-09 to S-12, S-15 |
| `llama_hparams` (layer part: `n_embd_k/v_gqa`, `swa_type`, `n_swa`, `is_swa`, `is_recurrent`, `n_embd_r/s`), `llama_cparams` (memory part) | `model_memory_spec`, `memory_params` | implemented (M2), see S-13, S-14 |
| `llama_swa_type` (`src/llama-hparams.h`) | `swa_type` (same values) | implemented (M2) |
| `n_ctx` / `n_ctx_seq` padding (`src/llama-context.cpp:395-410`) | `policies::kv_size_from_n_ctx` | implemented (M2), see S-17 |
| `llama_model::create_memory` (`src/llama-model.cpp:3021`) | `memory_registry::select` / `create` (built-ins, plugin bindings, `params.impl`) | implemented (M6), selection by layer kinds: `semantics.md` S-38 |
| `ggml_set_rows` in `cpy_k`/`cpy_v` (`ggml/src/ggml-cpu/ops.cpp:5631-5713`) | `ops::set_rows`, `ops::set_cols` (transposed V) | implemented (M1) |
| `ggml_type` F32/F16/Q8_0 (`ggml/include/ggml.h:219-227`), `ggml_row_size` | `dtype`, `traits`, `row_bytes` | implemented (M1) |
| `GGML_FP32_TO_FP16`/`GGML_FP16_TO_FP32` (`ggml/src/ggml-impl.h:439-486`) | `fp32_to_fp16`, `fp16_to_fp32` | implemented (M1), NaN see `semantics.md` S-03 |
| `block_q8_0`, `quantize_row_q8_0_ref`, `dequantize_row_q8_0` (`ggml/src/ggml-common.h:251-256`, `ggml/src/ggml-quants.c:273-296, 556-570`) | `block_q8_0`, `quantize_row_q8_0`, `dequantize_row_q8_0` | implemented (M1), see S-01/S-02 |
| `ggml_get_rows` (dequantization on read) | `ops::get_rows_f32` | implemented (M1) |
| `LLAMA_MAX_SEQ` (`src/llama-cparams.h:8`) | `max_seq` | implemented (M1) |
| `ggml_rope_ext` NORM/NEOX (`ggml/src/ggml-cpu/ops.cpp:6318-6600`) | `ref::rope_f32`, `ref::rope_shift_rows` | implemented (M1, reference), see S-04 |
| K-shift graph with `ggml_rope_ext` (`llama_kv_cache::update`, `build_rope_shift`, `set_input_k_shift`, `src/llama-kv-cache.cpp:889-930, 1681-1693, 2248-2365`) | `shift_fn`, `kv_cache::update`, built-in `rope_shift_fn` / `rope_shift_rows` (`rope_shift.hpp`), oracle `ref::rope_shift_rows` | implemented (M3 metadata, M7 built-in rotation and resumable update), see S-04, S-47, S-49, S-50 |
| llama-server prompt cache (`get_common_prefix`, `server_prompt::get_reuse`, `n_cache_reuse`, `[TAG_PROMPT_LOGITS]`, `tools/server/server-context.cpp:4090-4300`, `server-slot-sched.cpp:13-56`) | `policies::common_prefix`, `can_reuse_prefix`, `prompt_cache_reuse` | implemented (M7; windowed composites M8; recurrent M9; hybrid M10), see S-48, S-59, S-70, S-83 |
| llama-server context checkpoints (`n_ctx_checkpoints`, `checkpoint_min_step`, `create_checkpoint`, `server-context.cpp:2715-2783, 4369-4568`) | `policies::checkpoint_store` | implemented (M7; SWA-section checkpoints of `kv_iswa` M8; full recurrent states M9; the recurrent part of `hybrid` with the truncation of the attention part M10), see S-48, S-59, S-70, S-83 |
| llama-server context shift (`pre_decode`, `server-context.cpp:3769-3825`) | `policies::context_shift`, `context_shift_discard` | implemented (M7), see S-48; on `recurrent` (only the position moves) S-70; on `hybrid` (the attention part is shifted, the state keeps every token) S-83 |
| `llama_context::decode` rollback of a failed ubatch (`src/llama-context.cpp:2392-2421`) | `policies::rollback_ubatch`, `rollback_batch` | implemented (M7), see S-48; on `kv_iswa` S-59; on `recurrent` and `hybrid` (continued sequences reported in `failed`) S-70, S-83 |
| `llama_io_write_i`/`llama_io_read_i`, `LLAMA_STATE_SEQ_FLAGS_*PARTIAL_ONLY` | `io_write_i`/`io_read_i` (`buffer_writer`, `buffer_reader`, `file_writer`, `file_reader`, `counting_writer`), `state_partial_only` | implemented (M3, files and `commit_point` M7) |
| `llama_state_seq_get_data` / `llama_state_seq_set_data` (`src/llama-context.cpp`, magic + seq id around the cache payload) | `save_state` / `load_state` (`state.hpp`): babe's own envelope with fingerprint, params digest and CRC-32 | implemented (M7), `state-format.md`, S-45 |

## Verified facts

Verified details on the plan's **(tbv)** assumptions are in
[`llama-verification.md`](llama-verification.md).
