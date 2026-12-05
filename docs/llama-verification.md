# Verification against llama.cpp 32da68d

This document collects the results of checking all **(tbv)** items from
`docs/plan.md` against the llama.cpp source code (commit `32da68d`). The
findings are the binding basis for the implementation: where a finding
contradicts a (tbv) assumption in the plan, the finding applies. Exceptions are
places that the plan explicitly marks as a "deliberate deviation". Every
deviation, whether deliberate or forced by a finding, is recorded with a test in
`docs/semantics.md`.

The three partial reports below were taken over unchanged (English, with
source references relative to the llama.cpp checkout); only the verdict words
and the few German quotes from the earlier German plan were translated later.
Verdicts: CONFIRMED, DEVIATES (with a recommendation for the plan), NOT FOUND.

1. Part 1: memory interface, `kv_cells`, `kv_cache`
2. Part 2: iSWA, recurrent, hybrid, `batch_allocr`
3. Part 3: formats, numerics, RoPE/K-shift, decode rollback, server policies

The M11 audit maps every DEVIATES item (and every CONFIRMED item on which
babe deliberately differs) to babe's behaviour, its `semantics.md` entry and
its tests: see `deviations.md`.

---

# Verification: memory interface, kv_cells, kv_cache vs. llama.cpp 32da68d

Reference: a llama.cpp checkout at commit 32da68d07, `git log -1` = `32da68d07 tests: make local consts static for MSVC (#33587)`.
All paths are relative to that checkout. Line numbers are from this commit.
Verdicts: CONFIRMED / DEVIATES (what the plan should do) / NOT FOUND.

---

## 1. `llama_memory_i` / `llama_memory_context_i` / `llama_memory_status`

### 1.1 Status values — CONFIRMED
`src/llama-memory.h:61-66`
```cpp
enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};
```
Also there are helpers (`src/llama-memory.cpp:172-228`):
- `llama_memory_status_combine(s0, s1)`: if s0 is a failure, return s0. Else if s1 is a failure, return s1. Else return SUCCESS if either is SUCCESS, otherwise NO_UPDATE.
- `llama_memory_status_is_fail`: true for FAILED_PREPARE and FAILED_COMPUTE.

The plan's composites should use the same combine rule. The order matters: a failure in the first child wins.

### 1.2 `llama_memory_context_i` methods — CONFIRMED (plan adds `attn()`/`recr()`)
`src/llama-memory.h:82-98`: `next()`, `apply()`, `get_ubatch()`, `get_status()`. Nothing else.
- The comment says "the only method that should mutate the memory and the memory context is llama_memory_i::apply()". The comment really means the context's `apply()`.
- `apply()` returns `bool` and is not noexcept in llama.cpp. Plan's `noexcept` + `[[nodiscard]]` is a babe addition, which is fine.
- `llama_kv_cache_context::apply()` (`src/llama-kv-cache.cpp:3159-3174`): if `ubatches.empty()`, this is an update context and it calls `kv->update(...)` and always returns true. Otherwise it calls `apply_ubatch(sinfos[i_cur], ubatches[i_cur])` and then computes `n_kv = get_n_kv(sinfo)`.
- `next()` (`:3149`) returns `++i_cur < ubatches.size()`.

### 1.3 `llama_memory_i` methods — CONFIRMED with differences
`src/llama-memory.h:104-159`:
`init_batch(balloc, n_ubatch, embd_all)`, `init_full()`, `init_update(llama_context*, bool optimize)`, `get_can_shift()`, `clear(bool data)`, `seq_rm` (returns bool), `seq_cp`, `seq_keep`, `seq_add`, `seq_div` (all void), `seq_pos_min`, `seq_pos_max`, `memory_breakdown()` (map buft->bytes), `state_write(io, seq_id=-1, flags=0) const`, `state_read(io, seq_id=-1, flags=0)`.
- There is no `can_seq_rm`, no `state_size`, no `info`/digest/invariants. These are babe additions, which is fine.
- Callback typedefs: `layer_filter_cb` (bool(il)), `layer_reuse_cb` and `layer_share_cb` (int32(il), negative = none). These correspond to the plan's `kv_reuse_from` (Gemma3n-style reuse).
- Contract of the seq ops in llama.cpp (`include/llama.h:788-790`): `seq_id < 0` matches any sequence, `p0 < 0` means `[0, p1)`, `p1 < 0` means `[p0, inf)`.
  - But in `llama_kv_cache`, only `seq_rm` accepts a negative seq_id, and it must be exactly `-1`: `GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && seq_id < seq_to_stream.size()))` (`src/llama-kv-cache.cpp:444`).
  - `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, `seq_pos_min` and `seq_pos_max` all `GGML_ASSERT(seq_id >= 0 && seq_id < seq_to_stream.size())`, i.e. they abort on negative ids.
  - **DEVIATES (small):** the plan says "seq<0 all" for all ops. Only `seq_rm(-1, …)` is supported in llama.cpp. babe should throw `invalid_arg` for `seq < 0` on cp/keep/add/div/pos_min/pos_max, and for `seq < -1` on `seq_rm`, instead of treating them as "all".
  - Also, `seq_to_stream.size()` is `LLAMA_MAX_SEQ` (256) for a unified cache and `n_seq_max` for a non-unified one (`:146-154`). So a unified llama.cpp cache accepts any seq_id < 256, even above n_seq_max. The batch validation also uses `LLAMA_MAX_SEQ` as the seq limit when `kv_unified` (`src/llama-context.cpp:2192`: `n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max`). The plan's "seq_id in [0, n_seq_max)" is stricter, which is fine if documented.
- `init_update(lctx, optimize)` in `llama_kv_cache` (`:777-783`) ignores `optimize`; defrag is gone. It returns a context with `do_shift = get_has_shift()` and `std::move(sc_info)`. The status is NO_UPDATE iff `!do_shift && sc_info.empty()` (`:3127-3133`). **Quirk:** the pending stream copies are moved out of the cache when the update context is *created*, not when it is applied. Plan: `optimize` as a no-op is CONFIRMED.

### 1.4 `LLAMA_STATE_SEQ_FLAGS_*` — CONFIRMED
`include/llama.h:926-936`: `NONE 0`, `SWA_ONLY 1` (backwards-compat alias), `PARTIAL_ONLY 1`, `ON_DEVICE 2`.

### 1.5 Pending shift and `init_batch` in decode (for V5) — DEVIATES (documented babe deviation)
`src/llama-context.cpp:2276`: `memory_update(false);` runs before every `init_batch`. On `FAILED_PREPARE`, decode calls `memory_update(true)` once and retries (`:2297-2309`). Otherwise it returns 1 ("failed to find a memory slot").

So in llama.cpp, a pending K-shift is never visible to `init_batch`; decode applies it first. Plan V5 (`failed_prepare` while a shift is pending) is a deliberate babe deviation because babe has no graph. It must be listed in semantics.md.

---

## 2. `llama_kv_cells` (`src/llama-kv-cells.h`)

### 2.1 Fields — DEVIATES (data-structure details)
`src/llama-kv-cells.h:616-659`:
- `bool has_shift`.
- `std::set<uint32_t> used`. The comment says "indices of used cells (i.e. pos[i] != -1, allowed to not have any seq_id)".
- `std::vector<llama_pos> pos`, `std::vector<llama_kv_cell_ext> ext`, `std::vector<llama_pos> shift`.
- `std::vector<std::bitset<LLAMA_MAX_SEQ>> seq`.
- **`std::set<std::pair<llama_pos, uint32_t>> seq_pos[LLAMA_MAX_SEQ]`**, keyed by (pos, cell index). It is not `map<pos,int>` as the plan says.
- `std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ]`: the transposed bitset, used for kv_rows.

The comment (`:647-655`) says a position can occur more than once for the same seq: "during performing a cache reuse via (rm + add)" and "some vision models have input embeddings with repeating positions".
- So a duplicate (seq, pos) is possible in llama.cpp, but only in *different* cells. The same cell can never be counted twice.
- **Plan:** `std::map<pos_t,int>` (count) is functionally equivalent for `seq_pos_min/max`. The "(tbv: like llama_kv_cells)" claim is wrong in detail, though. Either use `set<pair<pos,cell>>` (which also gives O(log n) range `seq_rm`, see 2.6) or fix the comment.
- `llama_kv_cell_ext` (`:45-64`) is `{ llama_pos x=0, y=0; llama_token tok = LLAMA_TOKEN_NULL; }`, i.e. 3 fields and 12 bytes. The plan's reserved `cell_ext {x,y}` lacks `tok`. **DEVIATES:** if format compatibility of the reserved field matters, add `int32_t tok`.

### 2.2 `used`, `get_used`, `used_max_p1`, `used_min` — CONFIRMED
- `get_used() = used.size()` (`:130`).
- `used_max_p1() = used.empty() ? 0 : *used.rbegin() + 1` (`:142-144`).
- `used_min() = used.empty() ? 0 : *used.begin()` (`:134-138`, "return 0 if no cells are used"); babe returns 0 for an empty stream as well.

### 2.3 Invariant I1 (`pos == -1 ⇔ seq empty`) — CONFIRMED after every public op
- `pos_set` (`:553-561`) requires an empty cell and inserts it into `used` *before* any seq is added. So I1 is transiently false inside `apply_ubatch` and in cross-stream `seq_cp`, but holds after them.
- `is_empty(i)` is `pos[i] == -1` (`:123-128`).

### 2.4 `pos_add` — CONFIRMED (negative → cell cleared, for ALL owners)
`src/llama-kv-cells.h:571-595`
```cpp
seq_pos_rm(i);
pos[i]   += d;
shift[i] += d;
has_shift = true;
if (pos[i] < 0) {
    seq[i].reset(); pos[i] = -1; shift[i] = 0;
    used.erase(i);
    return true;
}
seq_pos_add(i);
return false;
```
- The boundary is `pos < 0`, i.e. a resulting pos of 0 stays.
- The cell is cleared for **all** sequences it carries. `seq_add` only checks that the cell has the target seq, so cells shared with other sequences are shifted, or cleared, for every owner. The plan's rejection of shared cells (`error(unsupported)`) is therefore a babe deviation, as the plan already says. **CONFIRMED** that llama.cpp shifts all owners.
- `has_shift` stays true even when the cell is cleared.
- `ext[i]` is NOT reset on clear (stale but harmless).

### 2.5 `pos_div` — DEVIATES: sign of the accumulated shift is reversed in llama.cpp (llama.cpp bug)
`src/llama-kv-cells.h:600-614`
```cpp
const llama_pos p_old = pos[i];
seq_pos_rm(i);
pos[i]   /= d;
shift[i] += p_old - pos[i];     // NOTE: old - new  (pos_add uses new - old)
seq_pos_add(i);
has_shift = true;
```
- `pos_add` accumulates `new - old`, but `pos_div` accumulates `old - new`. The K-shift graph rotates by `shift` (see 3.13), so after `seq_div` llama.cpp rotates K in the wrong direction.
- Before the kv_cells rework (`git show de2ef53a4^:src/llama-kv-cache.cpp:318`) the code was `cells[i].delta += cells[i].pos - p_old;` (new - old). The sign flip came with #13706 and is still present at 32da68d.
- Other details:
  - `pos_div` never clears a cell (positions are ≥ 0, so `/` truncation = floor).
  - It sets `has_shift = true` even when pos did not change (e.g. pos 0).
  - No `d == 0` check here. `llama_kv_cache::seq_div` only short-circuits `d == 1`, so `d == 0` is UB / SIGFPE.
- **Plan:** use `shift += new - old` (mathematically correct) and document it in semantics.md as a deliberate deviation from the llama.cpp bug. Reject `d <= 0` with `invalid_arg`. A crosscheck of K data after `seq_div` against llama.cpp will differ.
- **Resolved by decision D5:** see `docs/semantics.md` S-08.

### 2.6 `seq_rm` on a cell / on a range — CONFIRMED
- `bool seq_rm(i, seq_id)` (`:289-309`) requires the cell to have `seq_id`. It removes the seq, and if the cell's seq set becomes empty it clears the cell (pos=-1, ext reset, shift=0, `used.erase`) and returns true.
- `uint32_t seq_rm(seq_id, p0, p1)` (`:313-330`) walks `seq_pos[seq_id]` from `lower_bound({p0,0})` while `pos < p1` (i.e. `[p0, p1)`). It returns the **lowest index of a cell that became empty**, or `size()` if none did.
- `rm(i)` (`:273-285`) clears a non-empty cell completely.

### 2.7 `seq_keep` on a cell — CONFIRMED
`src/llama-kv-cells.h:333-362`:
- If the cell has `seq_id`, it is reduced to `{seq_id}` and the call returns false.
- Else, if the cell has any seq, it is cleared and the call returns true.
- Else (the cell is empty) the call returns false.

### 2.8 `seq_add` on a cell — CONFIRMED, with a precondition
- `seq_add(i, seq_id)` (`:414-421`) asserts `pos[i] != -1 && !seq[i].test(seq_id)`.
- In release builds, a second add is a no-op for the bitset. `seq_pos` is a set keyed by (pos, cell), so it is deduped too.
- So `seq_cp` within a stream where the dst already owns the same cell asserts in debug and is idempotent in release.

### 2.9 `seq_pos_min/max` — CONFIRMED
They return -1 if empty, else the `begin()/rbegin()` pos (`:496-518`). O(1).

### 2.10 `cp`/`set` (snapshot for prepare) — CONFIRMED
- `cp(idxs)` and `cp(i, n)` copy pos, ext and seq. They assert `shift == 0`, so no snapshot is possible with a pending shift.
- `set(idxs, other)` fixes up `used` and `seq_pos` (`:171-270`).
- There is no `snapshot_all()`; that is a babe extension (see 3.4 for why babe needs it).

### 2.11 `reset`, `reset_shift`, `resize`, `get_shift`, `get_has_shift`, `pos_in` — CONFIRMED
- `pos_in(i,p0,p1)` is `pos[i] >= p0 && pos[i] < p1` (`:544-548`). For an empty cell (pos = -1) it is false whenever p0 ≥ 0.
- `get_shift` asserts that the cell is non-empty.

---

## 3. `llama_kv_cache` (`src/llama-kv-cache.{h,cpp}`)

### 3.1 `slot_info` — CONFIRMED (with details)
`src/llama-kv-cache.h:34-92`:
```cpp
uint32_t s0, s1;                       // min / max stream id used
std::vector<llama_seq_id> strm;        // [ns]  stream per seq-group
std::vector<idx_vec_t>    idxs;        // [ns]  cell indices per group, token order
size()  -> idxs[0].size()  (tokens per group; all groups have equal size)
empty() -> idxs.empty()
head()  -> idxs[0][0] (asserts 1 group)
is_contiguous()
```
- `ns` = number of seq groups: 1 if `n_stream == 1`, else `ubatch.n_seqs_unq` (`find_slot`, `:1005-1012`).
- The comment "ns = s1 - s0 + 1" is not generally true. However `get_k/get_v` use `ns = s1 - s0 + 1` streams starting at `s0`, i.e. a *contiguous stream range*, including unused streams in between.

### 3.2 `find_slot` — CONFIRMED, except the SWA-shared-cell rule
`src/llama-kv-cache.cpp:935-1148`.

- **Tokens per group:** `n_tokens = ubatch.n_tokens`. If `n_stream > 1`, then `n_seqs = n_seqs_unq` and `n_tokens /= n_seqs`. It asserts divisibility, that the first token of each group has `n_seq_id == 1`, and `seq_id == seq_id_unq[s]` (`:1003-1027`). Token `i` of group `s` is ubatch token `s*n_tokens + ii`.
- **Head heuristic** (`:1039-1043`): if `head_cur > cells.get_used() + 2*n_tokens`, then `head_cur = 0`. The comparison is strict `>`, and `n_tokens` is per group. **CONFIRMED.**
- **Too large:** if `n_tokens > cells.size()`, the result is empty (`:1045-1048`).
- **Ring search** (`:1056-1131`):
  - `n_test = cont ? n_tokens : 1`.
  - If `head_cur + n_test > size`, then `n_tested += size - head_cur; head_cur = 0`.
  - Each tested cell does `head_cur++, n_tested++`.
  - In cont mode, an unusable cell breaks the inner loop and clears `idxs`.
  - It stops with failure when `n_tested >= size`.
  - Non-contiguous: cells are collected one by one in ring order starting from the head, so a wrap-around can produce e.g. `[size-2, size-1, 0, 1]`.
  - `prepare()` always calls `find_slot(ubatch, false)` (`:802`). Non-contiguous is the default. **CONFIRMED.**
- **Usable cell** (`:1075-1109`):
  - The cell is empty, OR
  - `seq_count == 1` and `is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_of_cell) + 1)`. Note: this is the max of the **cell's own** sequence, not the sequence being inserted; in unified mode these can differ. OR
  - **`seq_count > 1` and `n_swa > 0 && swa_type != NONE`, and the cell is SWA-masked for *every* sequence it carries.** This uses the same formula with each owner's `seq_pos_max + 1`.

  ```cpp
  } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
      ...
      can_use = true;
      for (seq_id_cell ...) if (seq_set.test(seq_id_cell) &&
          !is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) { can_use = false; break; }
  }
  ```
  **DEVIATES:** the plan says cells with `seq_count > 1` are never reused, and a shared prefix can fill the SWA cache until "failed to find a memory slot". In 32da68d, shared cells *are* reused once masked for all owners. The plan should implement the all-owners rule, drop the "known limitation" statement and its test, and keep the I7 purge for all owners (see 3.3).
  - For a non-SWA cache (`swa_type == NONE`), `is_masked_swa` returns false, so only empty cells are usable. Note: the `seq_count==1` branch calls `is_masked_swa` even when `n_swa == 0`. That is fine only because `swa_type` is NONE there. Do not pair `n_swa == 0` with STANDARD/CHUNKED (CHUNKED would divide by zero).
- **Failure** returns `slot_info{}` (empty `idxs`). **CONFIRMED.**
- The `cont` flag is only used by callers that pass `true`. Within `llama_kv_cache` nobody does: `state_read_meta` also uses `false` (`:2735`).

### 3.3 `apply_ubatch` — CONFIRMED (with the shared-cell extension)
`src/llama-kv-cache.cpp:1150-1242`:
1. Set `seq_pos_max_rm[s] = -1` for all s.
2. For each token: if the target cell is non-empty, then for **every** seq in the cell `seq_pos_max_rm[seq] = max(.., pos_cell)`, and `cells.rm(idx)`. Then `pos_set(idx, ubatch.pos[i])`, optionally `ext_set`, and `seq_add` for **all** `n_seq_id[i]` seq ids of the token.
3. Purge (`:1218-1234`):
   ```cpp
   for (s ...) { if (seq_pos_max_rm[s] == -1) continue;
       auto & cells = v_cells[seq_to_stream[s]];
       if (cells.seq_pos_min(s) <= seq_pos_max_rm[s])
           seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);   // the llama_kv_cache::seq_rm (moves head back)
   }
   ```
4. Head: `v_heads[strm[s]] = idxs[s].back() + 1` for every group (`:1236-1241`). This can equal `size`; find_slot then wraps. It is the last index in token order, not the max index (relevant after a wrap).

The plan's steps 1-4 are **CONFIRMED**. Extension: `seq_pos_max_rm` is tracked for all owners of a reused shared cell, see 3.2.

### 3.4 `prepare()` save/restore — DEVIATES (llama.cpp is not side-effect free; plan's stricter approach is a deviation)
`src/llama-kv-cache.cpp:785-849`:
```cpp
for (ubatch : ubatches) {
    sinfo_new = find_slot(ubatch, false); if (empty) { success=false; break; }
    res.push_back(sinfo_new);
    state_t state = { sinfo_new, v_heads /*full vector*/, {} };
    for (s < sinfo_new.n_stream()) state.v_cells.push_back(cells[strm[s]].cp(sinfo_new.idxs[s]));
    states.push_back(state);
    apply_ubatch(sinfo_new, ubatch);
}
for (it = states.rbegin(); ...) for (s < n_stream())
    { cells[strm[s]].set(sinfo.idxs[s], it->v_cells[s]); head(strm[s]) = it->v_heads_old[s]; }
```
Two llama.cpp defects:
- **(a) Purged cells are not restored.** Only the slot cells (`idxs`) are snapshotted. Cells removed by the SWA purge in `apply_ubatch` (step 3) that are outside the slot stay removed after `prepare()`. This happens both on success, before `apply()`, and on failure.
  - Example: stream with seq 0 at cells 0..9 (pos 0..9), n_swa 4 STANDARD, head 5, 2-token ubatch → cells 5,6 are reused, purge `[0,7)` → cells 0..4 are lost even if `prepare` later fails.
  - Plan V1 ("init_batch changes nothing") and "save all touched cells / snapshot_all" are therefore **stricter than llama.cpp**. Keep them, but list them in semantics.md as a deliberate deviation. The (tbv) "like llama.cpp" claim must be dropped.
- **(b) Head restore index bug.** `v_heads_old` is the full per-stream vector, but it is indexed with the group index `s` instead of `sinfo.strm[s]`. With `n_stream > 1` and a ubatch whose streams are not `0..ns-1`, the wrong heads are restored.
  - heads are only search hints, so this affects placement but not correctness.
  - babe should restore heads correctly (save the whole `v_heads` once and restore it once).
  - Note for crosschecks: cell placement can differ from llama.cpp in multi-stream mode after a failed or successful prepare.

### 3.5 `init_batch` split strategy — DEVIATES (embd_all case missing)
`src/llama-kv-cache.cpp:738-771`:
```cpp
auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch)
            : embd_all      ? balloc.split_seq(n_ubatch)
            :                 balloc.split_equal(n_ubatch, true, 0);
```
- `split_equal` now has a 3rd parameter `n_keep_tail` (`src/llama-batch.h:215`, "minimum trailing tokens of a seq that must land in the same ubatch"); here it is 0.
- After splitting: `if (balloc.get_n_used() < balloc.get_n_tokens())` → FAILED_PREPARE. `prepare` returning empty → FAILED_PREPARE.
- There is no `n_ubatch > cparams.n_ubatch` check inside the cache; the plan's extra check is fine.

**Plan should:** for `n_stream > 1`, use `split_seq` when `embd_all`, else `split_equal(n_ubatch, true)`. The babe `batch_allocr::split_equal` signature can take `n_keep_tail` (default 0) for fidelity.

`split_simple` shape: `ubatch_add(idxs, idxs.size(), false)` (`src/llama-batch.cpp:721`), i.e. `n_seqs = n_tokens`, `equal_seqs = false`. This is consistent with the plan's table (n_seq_tokens = 1).

### 3.6 `n_kv` computation and padding — CONFIRMED (256)
`src/llama-kv-cache.cpp:1316-1330`:
```cpp
const uint32_t n_pad = 256;
for (s < sinfo.n_stream())
    result = max(min(cells.size(), max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
```
- This exactly matches the plan formula with `n_kv_pad = 256`, maximised over the ubatch's streams.
- `init_full()` uses `n_kv = size`.
- `GGML_PAD(x,n)` rounds up to a multiple of n.
- There is a separate `get_n_kv_rows` with the same 256 padding for the new `flash_attn_ext_rows` path (unified only). Not needed for babe v0.1.

### 3.7 `v_trans = !flash_attn`, quantized V needs FA — CONFIRMED, with layout detail
- Every `create_memory` call passes `!cparams.flash_attn` as `v_trans` (`src/llama-model.cpp:3068, 3187, ...`).
- Quantized V needs FA:
  - `src/llama-context.cpp:4574-4582` (`llama_init_from_model`): if `ggml_is_quantized(type_v)` and FA is not ENABLED, then AUTO is switched to ENABLED and DISABLED is an error ("quantized V cache requires flash_attn to be enabled").
  - The context constructor also throws (`:602-605`) "quantized V cache was requested, but this requires Flash Attention".
- With FA on and a quantized K, `n_embd_head_k % blck_size(type_k) == 0` is required for all layers (`:4585-4592`). For q8_0 that means head_dim % 32. The plan checks `n_embd_k_gqa % 32`. **DEVIATES (minor):** check `head_dim_k % 32 == 0` (and `head_dim_v % 32`), which is stricter and correct per head.
- **V tensor layout:** the V tensor is always allocated as `ggml_new_tensor_3d(type_v, n_embd_v_gqa, kv_size, n_stream)` (`:242-243`), whatever `v_trans` is. With `v_trans` the same bytes are interpreted transposed: element (dim j, cell c) of stream s is at `s*kv_size*n_embd_v_gqa + j*kv_size + c` (`set_input_v_idxs`, `:1665-1676`; `get_v` view `:1467-1474`).
  - So the plan's memory layout `[kv_size, n_embd_v_gqa, n_stream]` (ne0 = kv_size) is **CONFIRMED** as the memory layout.
  - Also, with `v_trans`, `n_embd_v_gqa` is the **max over all layers** (`hparams.n_embd_v_gqa_max()`, `:208-210`, `[TAG_V_CACHE_VARIABLE]`) for **every** layer's V tensor; `cpy_v` pads `v_cur` with zeros to that width (`ggml_pad`, `:1573-1575`) and `set_input_v_idxs` uses it for the dim and stream strides (`:1665-1676`). The earlier note "irrelevant while babe requires a constant head dim" was wrong: `memory_params::validate` accepts per-layer `n_head_kv` / `head_dim_v`. **Correction (M5 review):** babe allocates every transposed V with `n_embd_v_gqa_max` rows as well; sizes, `estimate_bytes` and the bytes agree with llama.cpp for heterogeneous specs (`docs/semantics.md` S-35). The state format writes `n_embd_v_gqa(il)` rows per layer (`:2619`) and is not affected.

### 3.8 `kv_size` per stream vs `n_ctx_seq`; server default `kv_unified` — DEVIATES (padding + server default)
`src/llama-context.cpp:394-411`:
```cpp
cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);
if (cparams.kv_unified) { cparams.n_ctx_seq = cparams.n_ctx; }
else {
    cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
    cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);
    if (cparams.n_ctx_seq == 0) throw ...;
    if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) cparams.n_ctx = cparams.n_ctx_seq * cparams.n_seq_max;
}
```
- `kv_size = cparams.n_ctx_seq` for every cache (`src/llama-model.cpp:3071` etc.). Cells are per stream, so the total is `kv_size * n_stream`. **CONFIRMED.**
- **DEVIATES:**
  - `n_ctx` is first rounded **up** to 256.
  - In non-unified mode, `n_ctx_seq = round_up(n_ctx/n_seq_max, 256)` (integer division, then round up). `n_ctx` becomes `n_ctx_seq*n_seq_max`, which can be larger than requested even though the log message says "rounding down".
  - `policies::kv_size_from_n_ctx` should offer a `pad` parameter (llama.cpp fidelity: 256; board: 1).
  - Example: n_ctx 4096, 3 seqs → 4096/3 = 1365 → pad → 1536 cells per stream.
- `LLAMA_MAX_SEQ` is the upper bound on `n_seq_max` (`src/llama-context.cpp:181-184`).
- **Default `kv_unified`:**
  - The library default is `false` (`llama_context_default_params`, `src/llama-context.cpp:4484`; `common/common.h:602`).
  - **llama-server default is effectively `true`.** `common/arg.cpp:1394` sets `n_parallel = -1` ("auto") for the server example. `tools/server/server.cpp:130-135` then does `if (params.n_parallel < 0) { params.n_parallel = 4; params.kv_unified = true; }`. The help text of `-kvu` says "default: enabled if number of slots is auto".
  - With an explicit `-np N`, `kv_unified` stays false unless `-kvu`.
  - **Plan (10.1 "check server default"):** the server default is unified with 4 slots. The babe default `unified=false` is fine as the library default (it matches llama_context), but docs and server-mimicking tests should use `unified=true, n_seq_max=4`.

### 3.9 `seq_rm` + head reset rule — CONFIRMED
`src/llama-kv-cache.cpp:437-492`:
- `p0 < 0` → 0. `p1 < 0` → `INT32_MAX`.
- `seq_id >= 0`: only the stream of the seq; `new_head = cells.seq_rm(seq_id,p0,p1)` (lowest emptied index).
- `seq_id == -1`: every stream; every cell with `pos_in(i,p0,p1)` is removed completely (`cells.rm(i)`), whatever its seqs.
- The head moves only backwards: `if (new_head != size && new_head < head) head = new_head;`.
- It always returns `true` (also when `other` is set).
- Tensor data is untouched.
- `clear(data)` resets all streams and heads, and with `data` clears the buffers (`:424-435`).

### 3.10 `seq_cp` — CONFIRMED (same stream) / DEVIATES details (cross stream)
`src/llama-kv-cache.cpp:494-584`.

- **Same stream** (`s0 == s1`):
  - If `src == dst`, return. Clamp p0/p1.
  - For every cell with `pos_in(p0,p1)` and `seq_has(src)`, call `cells.seq_add(i, dst)`.
  - There is **no** implicit `seq_rm(dst, …)`. If `dst` already has cells, `dst` then holds two cells at the same pos when they are different cells. If `dst` already owns the *same* cell, the call asserts in debug and is a no-op in release.
  - The plan's implicit `seq_rm(dst,p0,p1)` is therefore a deliberate deviation, as the plan states. The wording "multiset" should become "(pos,cell) pairs". **CONFIRMED** (as a deviation).
  - The head is not touched.
- **Cross stream** (`s0 != s1`):
  - Full-range check (`:536-546`):
    ```cpp
    bool is_full = true;
    if (p0 > 0 && p0 + 1 < (int) get_size()) is_full = false;
    if (p1 > 0 && p1 + 1 < (int) get_size()) is_full = false;
    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");
    ```
    So "full" means each of p0 and p1 is either `≤ 0` or `≥ size-1`. This is an odd rule based on cell count, not positions, and it aborts instead of returning an error. **DEVIATES:** babe's "only whole sequences (p0<=0 && p1<0), else `error(unsupported)` before any change" is saner. Document it as a deviation and do not copy the size-based rule.
  - Deferred copy: `sc_info.ssrc.push_back(s0); sc_info.sdst.push_back(s1);`. The data copy happens in `update()` (`:851-889`, `ggml_backend_tensor_copy` per layer for K and V, whole stream).
  - Metadata: `v_cells[s1].reset()` clears the **entire dst stream** (all seqs in it). Then, for each cell of s0 that has `src` (whole sequence, p0/p1 ignored), at the **same cell index** i: `pos_set(i, pos - shift)`, `seq_add(i, dst)`, `if (shift) pos_add(i, shift)`, `ext_set`. So pending shifts are preserved in dst.
  - `v_heads[s1] = v_heads[s0]`.
  - Plan "dst stream cleared, metadata + head copied" is **CONFIRMED**. The immediate data copy is a documented babe deviation, which is fine.
  - Because babe copies immediately, the pending `shift` of the copied cells must still be carried over, so that a later `init_update` rotates both streams consistently. llama.cpp also copies raw (unrotated) data and keeps the shift.
- Note: `update()` performs the stream copies **before** the K-shift (`:862-887` then `:889-929`).

### 3.11 `seq_keep` — CONFIRMED
`src/llama-kv-cache.cpp:586-611`: only `v_cells[seq_to_stream[seq_id]]` is touched. The head rule is the same as `seq_rm` (move back to the first emptied cell if lower).

### 3.12 `seq_add` / `seq_div` head handling — DEVIATES for `seq_div`
- `seq_add` (`:613-661`):
  - `shift == 0` → return before anything, including the head.
  - Clamp p0/p1. `p0 == p1` → return.
  - For cells in `[p0,p1)` with `seq_has(seq)`, `pos_add`. Shared cells are shifted for all owners.
  - At the end: `head = (new_head != size) ? new_head : 0;`. So the head is **always** reset (to the first emptied cell or to 0) whenever the loop ran, even if nothing changed. **CONFIRMED** (with the early returns noted).
- `seq_div` (`:663-700`):
  - `d == 1` → return. Clamp. `p0 == p1` → return.
  - `pos_div` on matching cells.
  - **The head is NOT modified.** **DEVIATES:** the plan says `seq_add`/`seq_div` both reset the head. Only `seq_add` should.
- Both `GGML_ASSERT(hparams.n_pos_per_embd() == 1)`.

### 3.13 `get_can_shift` and the K-shift graph — DEVIATES (get_can_shift without RoPE)
- `get_can_shift()` (`:1244-1253`):
  ```cpp
  if (model.arch == LLM_ARCH_STEP35) return false;   // per-layer rope dims
  if (hparams.n_pos_per_embd() > 1) return false;     // M-RoPE
  return true;
  ```
  It does **not** require RoPE. `update()` (`:889-929`) runs the shift graph only `if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE && any layer has_rope(il))`, but it always calls `reset_shift()` on all streams afterwards. So for NoPE/ALiBi models `seq_add` works: only the positions (and thus the mask/ALiBi) change.
  - **Plan should:** `get_can_shift = (n_pos_per_token == 1)`. `init_update` with a pending shift and no `rope` (or no RoPE layers) → `reset_shift` without calling `fn` (status SUCCESS). Require `fn` only if the spec has RoPE.
  - If `do_shift && !get_can_shift()`, llama.cpp aborts (`GGML_ABORT`). babe's `failed_compute` is fine.
- K-shift input (`set_input_k_shift`, `:1681-1691`): `data[s*size + i] = is_empty(i) ? 0 : shift[i]`, over **all** cells of all streams. Delta = accumulated `shift` (see the pos_div sign bug in 2.5).
- `build_graph_shift` (`:2336-2365`) skips layers with `!hparams.has_rope(il)` (per-layer NoPE). The plan's `shift_fn` per layer should also be skipped for NoPE layers. **DEVIATES (minor):** the plan needs a per-layer "has_rope" flag if NoPE layers are to be modelled; currently `rope` is global.
- `build_rope_shift` (`:2248-2311`):
  - **non-quantized (f32/f16) without Hadamard/k_norm:** in-place `ggml_rope_ext_inplace` on a view of only the first `n_rot` dims of each head (offset `n_offs`), directly on the f16 data. The CPU rope for f16 converts each element to f32, rotates and rounds back, which is equivalent to dequant → rotate → requant per element.
  - **quantized K (or scale/rot/k_norm):** `ggml_cast(k, F32)` over whole rows → optional inverse Hadamard (`rot`) → optional `/k_norm` → `ggml_rope_ext` → `*k_norm` → optional Hadamard → `ggml_cpy(tmp, k)` (requantize). **CONFIRMED** (dequant → rotate → requant).
  - The rope mode for M-RoPE/IMRoPE is replaced by NEOX for the shift.
- **NEW, relevant for q8_0 crosschecks:** llama.cpp now applies a **Hadamard rotation** to K and/or V when the cache type is quantized:
  - Conditions: `n_embd_head % 64 == 0`, constant head dim, not disabled by env `LLAMA_ATTN_ROT_DISABLE` / `llama_model_set_attn_rot`. See `src/llama-kv-cache.cpp:320-368`, applied in `src/llama-graph.cpp:3524-3530, 3806-3814`.
  - With q8_0 K/V, the bytes stored by llama.cpp are quantized *rotated* vectors.
  - `n_rot_k`/`n_rot_v` are part of the state format (3.17).
  - **Plan:** byte-level q8_0 comparison against llama.cpp requires `LLAMA_ATTN_ROT_DISABLE=1`. Note this in the crosscheck docs. Not something babe must implement. Recorded as the deliberate deviation `docs/semantics.md` S-34 (babe never rotates).

### 3.14 `set_input_kq_mask` rules — CONFIRMED (GGML_KQ_MASK_PAD no longer exists)
`src/llama-kv-cache.cpp:1716-1874` (`set_input_attn_mask_impl`), `:1922-1993`:
- Token i uses `seq_id = ubatch->seq_id[i][0]` (first seq id) and `cells = v_cells[seq_to_stream[seq_id]]`. Only the token's own stream is used. **CONFIRMED.**
- Column j is `-INF` if `j < 0` (kv_rows padding) or `cells.is_empty(j)`, or `!cells.seq_has(j, seq_id)`.
- Causal: `-INF` if `p0 > p1` (cell pos > token pos; equal pos is kept). With M-RoPE 2D, when `p0 == p1`, it also compares `ext.is_2d_gt`.
- SWA (only if `swa_type != NONE`, independent of causal): `-INF` if `is_masked_swa(n_swa, swa_type, p0 /*cell*/, p1 /*token*/)`. Exception: non-causal + `LLAMA_NON_CAUSAL_TYPE_SWA_FULL` + `p0 >= seq_pos_min_in_ubatch`.
- Otherwise `0`, or with ALiBi `-(float)|p0 - p1|` (`:1860-1861`). **CONFIRMED.** The slope is applied later by `soft_max_ext`/FA via `f_max_alibi_bias`.
- Layout: the mask tensor is `[n_kv, n_tokens/n_stream, 1, n_stream]`, F16 if flash_attn, else F32 (`src/llama-graph.cpp:33-51`). It is written at `data[n_kv*i + c]` with `i = s*n_tps + ii`, so the row stride is exactly `n_kv` and there are **no padding rows**.
- **`GGML_KQ_MASK_PAD` does not exist anywhere at 32da68d** (grep over the whole tree: 0 hits). → **NOT FOUND** (removed upstream). The plan's "no row padding" is correct; drop the reference.
- `n_stream` in the mask = `kv_unified ? 1 : ubatch.n_seqs_unq`.
- Other mask modes that babe does not need: `block_uniform` (all queries of a seq use the first token's row), `non_causal_type` SWA_ONLY/DENSE_ONLY.

### 3.15 `is_masked_swa` exact boundaries — CONFIRMED
`src/llama-hparams.h:569-603` (`p0` = cell pos, `p1` = token pos, asserts both ≥ 0):

| type | masked iff |
|---|---|
| NONE (0) | never |
| STANDARD (1) | `p1 - p0 >= n_swa` |
| CHUNKED (2) | `p0 < (p1 / n_swa) * n_swa` (integer division) |
| SYMMETRIC (3) | `p1 - p0 < -(n_swa/2) \|\| p1 - p0 > n_swa/2` (integer `n_swa/2`), i.e. `\|p1-p0\| > n_swa/2` |

- Enum values: `LLAMA_SWA_TYPE_NONE=0, STANDARD=1, CHUNKED=2, SYMMETRIC=3` (`src/llama-hparams.h:24-29`). This matches the plan's `swa_type`.
- Caveats:
  - STANDARD with `n_swa == 0` masks everything.
  - CHUNKED with `n_swa == 0` divides by zero.
  - babe should validate `n_swa > 0` whenever `swa != none`.
- Callers use different second arguments:
  - mask: `p1 = token pos`;
  - `find_slot` reuse: `p1 = seq_pos_max(cell_seq) + 1`;
  - `state_write(seq)` filter: `p1 = seq_pos_max(seq)` (**no +1**, see 3.17).

### 3.16 `LLAMA_MAX_SEQ`, memory size formula — CONFIRMED
- `#define LLAMA_MAX_SEQ 256` (`src/llama-cparams.h:8`).
- Size: `size_k_bytes = Σ_layers ggml_nbytes(k)` and `size_v_bytes = Σ ggml_nbytes(v)` (`:2228-2246`), with `k = [n_embd_k_gqa, kv_size, n_stream]` and `v = [n_embd_v_gqa(_max if v_trans), kv_size, n_stream]`. Per layer and stream: `row_size(type_k, n_embd_k_gqa)*kv_size + row_size(type_v, n_embd_v_gqa)*kv_size`. **CONFIRMED.**
  - MLA models have no V (`has_v = !is_mla`).
  - Rotation matrices live in an extra buffer (`attn_rot_bufs`), which is counted in `memory_breakdown`.
- Related iSWA note (`src/llama-kv-cache-iswa.cpp:69-80`):
  - `size_swa = GGML_PAD(min(size_base, n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256)`. The pad is applied **after** the min, so it could exceed `size_base` if `size_base % 256 != 0`; that never happens because `n_ctx_seq` is a multiple of 256.
  - `swa_full` → `size_swa = size_base`.
  - The plan's `min(kv_size, round_up(..))` is equivalent when `kv_size % n_kv_pad == 0`, and safer otherwise. Keep it, and note the order difference.
  - Also: llama.cpp uses `llama_kv_cache_iswa` for *every* model with `swa_type != NONE` (`src/llama-model.cpp:3558-3606`), even if all layers are SWA (then the base gets no layers). The plan's single-kv_cache choice is a documented deviation that behaves the same.

### 3.17 State write/read format — DEVIATES in several details
- **write** (`src/llama-kv-cache.cpp:2367-2437`):
  ```
  if ((flags & PARTIAL_ONLY) && swa_type == NONE) return;      // writes NOTHING (not even n_stream)
  u32 n_stream
  per stream s:
    u32 cell_count
    if cell_count == 0: continue
    meta: per cell (in ascending cell index, as ranges):
        i32 pos, u32 n_seq_id, [llama_kv_cell_ext (12 B: x,y,tok) if has_cell_ext()], i32 seq_id × n_seq_id
    data:
        u32 v_trans, u32 n_layer, u32 n_rot_k, u32 n_rot_v
        per layer: i32 k_type, u64 k_row_size, K rows of each cell range
        if !v_trans: per layer: i32 v_type, u64 v_row_size, V rows per range
        else       : per layer: i32 v_type, u32 v_el_size, u32 n_embd_v_gqa, then for j in [0,n_embd_v_gqa): per range: elements
  ```
  Cell selection:
  - The cell is non-empty and (`seq_id == -1` or `seq_has(seq_id)`).
  - Additionally, for `seq_id != -1`, it is **not SWA-masked** with `is_masked_swa(n_swa, swa_type, pos_cell, seq_pos_max(seq_id))`. Note: no `+1` here, unlike `find_slot`. So for a SWA cache only the last window is saved; for a non-SWA cache it is a no-op.
  - In meta, `seq_ids` holds the cells' seqs restricted to `[0, n_seq_max)`, and for `seq_id != -1` only that one seq. **So `n_seq_id` (=1) and the seq id ARE written for single-seq states.**

  **DEVIATES vs plan 6.2 "State payload":**
  - (1) single-seq states still contain `n_seq` + seq id. The plan says "ohne seq_ids". Either way is fine for a babe-own format, but the "angelehnt an llama.cpp" note should be accurate.
  - (2) `ext` is present iff the cache has ext (`n_pos_per_embd > 1 || ple_n_heads > 0`), not via a header flag. babe's `has_ext` flag is fine.
  - (3) the data header also contains `n_rot_k`/`n_rot_v`.
  - (4) **`state_partial_only` on a non-SWA cache writes nothing** in llama.cpp (and `state_read` reads nothing, `:2454-2456`), while a SWA cache ignores the flag and writes fully. The plan says "no effect for the standard cache; the full state is written". **Plan should:** for `swa == none` with `partial_only`, write and read an empty payload. For a kv_cache with SWA (pure-SWA model), write the state normally.
  - (5) single-seq writes skip SWA-masked cells (window-only save). babe should do the same for `n_swa > 0`, otherwise the restored state can be larger than the SWA cache.
- **read** (`src/llama-kv-cache.cpp:2439-2515`, meta `:2651-2827`, data `:2829-2997`):
  - It reads `n_stream` and throws `"n_stream mismatch"` if different.
  - `seq_id == -1`: **`clear(true)` once** before reading. For each stream, the cells are placed **compacted at indices 0..cell_count-1**, then `head = 0`. Each seq id is validated in `[0, n_seq_max)`.
  - `seq_id >= 0`: everything goes into `strm = seq_to_stream[seq_id]`.
    - For each stream block with `cell_count > 0`: `cell_count > size` → fail; then **`seq_rm(dest_seq_id, -1, -1)`** (dest cleared).
    - It builds a ubatch of `cell_count` tokens with `pos` from the file. `n_seq_id != 1` → fail. The stored seq id is discarded.
    - Then `find_slot(ubatch, false)` (non-contiguous allowed) and `apply_ubatch`, which can SWA-purge.
  - **DEVIATES (edge):** dest is cleared **only when a stream block has `cell_count > 0`**. Reading a state with 0 cells (empty saved seq) leaves the dest seq **unchanged** in llama.cpp. Plan: "first clears the target sequence". babe's unconditional clear is cleaner; document it as a deviation.
  - Data checks: `v_trans` equal, `n_layer == layers.size()`, `cell_count <= size`, `n_rot_k`/`n_rot_v` equal, then per layer k_type + k_row_size, v_type + v_row_size, or v_type + el_size + n_embd_v_gqa (trans). Reads are grouped into runs of consecutive dest cells.
  - Error handling: any failure in meta or data (data exceptions are caught) → `state_clear(seq_id, strm, sinfo)`, then `throw std::runtime_error("failed to restore kv cache")`.
    - `state_clear`: for `seq_id == -1`, `clear(true)`. Otherwise `seq_rm(seq_id,-1,-1)` and **zero the K/V data of the slot cells** (`:3028-3138`).
    - Plan "error → target seq empty + throw" is **CONFIRMED**.
    - Note: an exception thrown by `io.read` *inside `state_read_meta`* is not caught, so no `state_clear` runs. The dest is already emptied by the `seq_rm` at the top in the seq case, but a whole-cache read can leave partially set cells. babe should catch everything.
  - `llama_context::state_seq_*` add a magic and seq id header around this (`src/llama-context.cpp:3932-3941`). That corresponds to babe's host envelope.

---

## 4. Other notes found while checking (outside the core list, may affect the plan)
- **Rollback in decode** (`src/llama-context.cpp:2393-2416`): on a compute failure, only the **failed ubatch** is rolled back. For each seq (first seq id of each token), `pos_min` is computed over *that ubatch's tokens*, then `memory->seq_rm(s, pos_min[s], -1)`. Earlier ubatches of the same batch stay in memory. The plan's `rollback_batch` uses `balloc.seq_pos_min(s)` (the whole batch), which is stricter. **DEVIATES** if fidelity is wanted; otherwise document it.
- **Batch validation** (`src/llama-batch.cpp:488-580`), text mode:
  - The first pos must be `mem.seq_pos_max(s)+1` (only if memory is non-empty).
  - `max - min + 1 > count` → "not continuous". **Duplicate positions are allowed.**
  - Positions must be non-decreasing; `pos < prev` → error, but `pos == prev` is OK.
  - So I6 (no duplicate (seq,pos)) is NOT guaranteed by llama.cpp batches. babe's `batch_allocr` must reject duplicate positions per seq if I6 is to hold, and that must be documented as stricter.
- `seq_pos_min/max` of the kv cache and the comment in `include/llama.h:833-835` ("all positions in [pos_min, pos_max] are guaranteed to be present") contradict an explicit middle `seq_rm`, which does leave gaps. The plan's "gaps by explicit seq_rm allowed" is correct.

---

## 5. Summary table

| Item | Verdict |
|---|---|
| memory_status values, combine rule | CONFIRMED |
| memory_i / memory_context_i method list | CONFIRMED (babe additions OK) |
| seq<0 = all for every op | DEVIATES: only seq_rm(-1); others assert |
| kv_cells fields; seq_pos as map<pos,int> | DEVIATES: set<pair<pos,cell>> + seq_bits; ext has x,y,tok |
| pos_add negative → cell cleared (all owners) | CONFIRMED |
| pos_div shift accumulation | DEVIATES: llama.cpp uses old-new (sign bug since #13706); babe: new-old + document |
| seq_rm/seq_keep on cell, used_max_p1 | CONFIRMED |
| slot_info struct | CONFIRMED |
| head heuristic `head > used + 2*n_tokens` (strict, per group) | CONFIRMED |
| ring search, non-contiguous, cont flag | CONFIRMED |
| SWA reuse only `seq_count==1` | DEVIATES: shared cells reused if masked for all owners |
| apply_ubatch purge + head = idxs.back()+1 | CONFIRMED |
| prepare restores everything | DEVIATES: llama.cpp restores only slot cells (purge leaks) + head index bug; babe stricter = deviation |
| init_batch split | DEVIATES: n_stream>1 && embd_all → split_seq; split_equal(.., true, n_keep_tail=0) |
| n_kv padding 256 | CONFIRMED |
| v_trans = !flash_attn; quantized V needs FA | CONFIRMED (+ FA+quantized K needs head_dim % blck) |
| kv_size = n_ctx_seq = n_ctx/n_seq_max | DEVIATES: n_ctx and n_ctx_seq rounded up to 256 |
| server default kv_unified | DEVIATES: server default n_parallel=auto → 4 slots, kv_unified=true |
| seq_rm head rule | CONFIRMED |
| seq_cp same stream | CONFIRMED (no implicit rm in llama.cpp; babe deviation already planned) |
| seq_cp cross stream | CONFIRMED (deferred sc_info, dst stream reset, shift kept, head copied); full-range rule is odd and aborts |
| seq_keep only stream of s | CONFIRMED |
| seq_add head reset | CONFIRMED (early return on shift==0 / p0==p1) |
| seq_div head reset | DEVIATES: seq_div does not touch head |
| get_can_shift | DEVIATES: true without RoPE (only n_pos_per_embd>1 / STEP35 → false) |
| K-shift dequant/rotate/requant | CONFIRMED; NoPE layers skipped; Hadamard rotation for quantized caches (new) |
| mask: first seq id, causal p0>p1, SWA, ALiBi -\|Δ\| | CONFIRMED |
| GGML_KQ_MASK_PAD | NOT FOUND (removed; mask has no padding rows) |
| is_masked_swa boundaries | CONFIRMED |
| LLAMA_MAX_SEQ 256 | CONFIRMED |
| memory size formula | CONFIRMED |
| state format | DEVIATES details: seq ids written also for single-seq, n_rot_k/v in header, ext by cache property, SWA-masked cells skipped, PARTIAL_ONLY on non-SWA writes nothing |
| state_read clears dest seq | CONFIRMED, but only if the block has cell_count>0; failure → seq_rm + zero data + throw |

---

# Verification: iSWA / recurrent / hybrid / batch_allocr vs. llama.cpp 32da68d

Reference: a llama.cpp checkout at commit 32da68d07. All paths are relative to its root.
The verdicts refer to docs/plan.md (sections 4.4, 5, 7, 8, 9 and the appendix).
Note: this llama.cpp revision is much newer than "classic" llama.cpp. It adds recurrent rollback snapshots (`n_rs_seq`, `rs_replay`),
`llama_batch_ext`, MTP contexts, DSA/MSA/DSV4 caches and `llama_memory_hybrid_idx`. With defaults (`n_rs_seq = 0`, `rs_replay = false`,
see `src/llama-context.cpp:186-190`, `src/llama-context.cpp:4454`) these extensions are inert. Everything below assumes the defaults
unless stated otherwise.

---

## A. llama_kv_cache_iswa

### A1. SWA cache size formula — DEVIATES (only in detail; equivalent under llama.cpp's own preconditions)
`src/llama-kv-cache-iswa.cpp:69-81`
```cpp
const uint32_t size_base = kv_size;
// note: the SWA cache is always padded to 256 for performance
uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);
if (swa_full) { size_swa = size_base; }
```
- `n_ubatch` = `cparams.n_ubatch` (passed in `src/llama-model.cpp` create_memory), `kv_size` = `cparams.n_ctx_seq`.
- Padding is a **fixed 256**, independent of any n_kv padding, and it is applied **after** the `min`. llama.cpp itself
  pads `n_ctx` and `n_ctx_seq` to 256 (`src/llama-context.cpp:395-401`), so `size_base % 256 == 0` and the result is
  never larger than `size_base`.
- Plan: `swa_full ? kv_size : min(kv_size, round_up(n_swa·(unified ? n_seq_max : 1) + n_ubatch, n_kv_pad))`.
  This is the same value whenever `kv_size % pad == 0`. With llama.cpp's literal order (pad after min), a `kv_size` that is not a multiple of the pad would give an SWA
  cache **larger** than the base cache (e.g. kv_size 1000 → 1024).
- Recommendation: keep the plan formula (it is the safe one), but document in semantics.md that llama.cpp pads with 256
  after `min`. In fidelity mode (`n_kv_pad = 256` and `kv_size` a multiple of 256) both give the same result. G-16 (n_swa 4, n_ubatch 8, kv 64, pad 1) → 12: CONFIRMED.
- The `unified ? n_seq_max : 1` factor: CONFIRMED.

### A2. Split strategy — DEVIATES (missing `embd_all → split_seq` in attempt 2)
`src/llama-kv-cache-iswa.cpp:159-241`
- Attempt 1 (only `if (unified)`, i.e. the constructor flag `unified`): `split_simple(n_ubatch)` until empty. It fails if
  `n_used < n_tokens` or `kv_base->prepare` is empty (then swa is not tried) or `kv_swa->prepare` is empty.
  Attempt 1 runs **regardless of `embd_all`**.
- Attempt 2: `embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified, 0)` (line 207). The fail conditions are the same as in attempt 1.
- Otherwise: `FAILED_PREPARE` (line 240).
- Order inside each attempt: base `prepare`, then swa `prepare`. Each `prepare` restores its own cache.
- Plan section 7 ("attempt 0 split_simple only if unified; otherwise split_equal(n_ubatch, sequential = !unified)"): CONFIRMED
  except that the plan omits `embd_all → split_seq` in attempt 2. The plan should add it.

### A3. seq_pos_min / seq_pos_max — DEVIATES (formally; numerically equal while base ⊇ swa)
`src/llama-kv-cache-iswa.cpp:142-149`
```cpp
llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the base cache is a superset of the SWA cache, so we can just check the SWA cache
    return kv_swa->seq_pos_min(seq_id);
}
llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const { return kv_swa->seq_pos_max(seq_id); }
```
- llama.cpp returns **only the SWA child's** values. Plan: `min = max(children)`, `max = min(children)`.
- These agree whenever base ⊇ swa (the normal case). They can disagree only after asymmetric operations, such as a
  partial-only `state_read` that touches only SWA. Even then, `max(children)` / `min(children)` give the SWA value in practice,
  because `base_min ≤ swa_min` and the SWA max is the one that moves.
- Recommendation: implement as "SWA child" to be exactly faithful, or keep max/min and note it in semantics.md. The plan's I7/H1 checks are unaffected.

### A4. get_can_shift — DEVIATES (stricter in llama.cpp)
`src/llama-kv-cache-iswa.cpp:251-255`
```cpp
return kv_base->get_can_shift() && kv_swa->get_can_shift() && kv_base->get_size() == kv_swa->get_size();
```
- `get_size()` = cells per stream (`src/llama-kv-cache.cpp:1255-1257`). So the sizes are equal only with `swa_full`, or when
  `min(...)` already equals `kv_size`, because `n_swa·k + n_ubatch ≥ kv_size` makes the SWA cache equal to the base. Note that this
  second case is also "true" without swa_full.
- `llama_kv_cache::get_can_shift()` (`src/llama-kv-cache.cpp:1244-1253`) is `false` for `n_pos_per_embd() > 1` and for arch STEP35,
  otherwise `true`. It does **not** check for RoPE presence. The K-shift graph is simply skipped when `rope_type == NONE`
  (`src/llama-kv-cache.cpp:899`). This is a side note for the plan's `kv` row ("RoPE present and n_pos_per_token == 1").
- Plan: `get_can_shift = (base.size == swa.size)`, "only with swa_full". Add the `&&` of both children, and note that size equality
  can also hold without swa_full.

### A5. seq_rm return — CONFIRMED
`src/llama-kv-cache-iswa.cpp:113-120`: `res = base.seq_rm(...) & swa.seq_rm(...)`. Both children are called (non-short-circuit `&`).
`llama_kv_cache::seq_rm` always returns `true` (`src/llama-kv-cache.cpp:436-489`). It GGML_ASSERTs on `seq_id < -1` or `seq_id >= seq_to_stream.size()`,
so iSWA seq_rm is always `true`.
- Other seq ops (`seq_cp`, `seq_keep`, `seq_add`, `seq_div`, `clear`) are forwarded base first, then swa (lines 108-140).

### A6. State and PARTIAL_ONLY — CONFIRMED for write; the plan's atomic read is a babe extension (llama.cpp does not do it)
- Flags: `include/llama.h:925-935`: `LLAMA_STATE_SEQ_FLAGS_NONE 0`, `LLAMA_STATE_SEQ_FLAGS_SWA_ONLY 1` (backwards compat),
  `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY 1`, `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE 2`. Plan `state_partial_only = 1`: CONFIRMED.
- iSWA `state_write/read` = base then swa, with the same flags (`src/llama-kv-cache-iswa.cpp:257-265`).
- `llama_kv_cache::state_write` (`src/llama-kv-cache.cpp:2367-2437`):
  `if ((flags & PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) return;` writes **nothing at all**, not even `n_stream`.
  So for iSWA + PARTIAL_ONLY, only the SWA child writes. CONFIRMED.
  Format per kv child: `u32 n_stream`; per stream `u32 cell_count`; when cell_count > 0, meta then data.
  For `seq_id != -1`, cells that are SWA-masked relative to `cells.seq_pos_max(seq_id)` are skipped (lines 2396-2401). A checkpoint therefore
  holds only the window. Meta per cell: `i32 pos`, `u32 n_seq_id`, `[ext]`, `seq_id…`. For a single-seq save, n_seq_id = 1.
- Read (`src/llama-kv-cache.cpp:2443-2515`): same early-return for PARTIAL_ONLY with non-SWA, so the iSWA base is untouched.
  There is **no trimming of the base** (`seq_rm(seq, p_ckpt+1, -1)`) inside llama.cpp. The server trims afterwards with
  `slot.mem.seq_rm(slot.id, p0, -1)` (`tools/server/server-context.cpp` ~4336). The plan's atomic read (section 7) is a deliberate
  babe extension. Mark it as "deliberate deviation" in semantics.md.
- On failure, kv `state_read` calls `state_clear(seq_id, strm, sinfo)` for that child only. iSWA has no cross-child cleanup.
- Side note (state_read clears target seq): in `llama_kv_cache::state_read_sinfo`, a stream with `cell_count == 0` is skipped
  (`continue`, line 2485-2491) **before** `state_read_meta` runs `seq_rm(dest_seq_id, -1, -1)` (line 2662). Reading an empty
  single-seq state therefore does **not** clear the destination seq in a kv cache. The recurrent cache does clear it (see B10).

### A7. Pure-SWA models — DEVIATES (llama.cpp uses iSWA with an empty base, not one kv_cache)
`src/llama-model.cpp` create_memory, default branch (non-recurrent, non-hybrid):
```cpp
if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
    GGML_ASSERT(hparams.is_swa_any());
    ... res = new llama_kv_cache_iswa(..., params.swa_full, cparams.kv_unified, cparams.n_ctx_seq, cparams.n_seq_max, cparams.n_ubatch, ...);
```
- There is no `is_swa_all` check. If every layer is SWA, `filter_base` (`!is_swa(il)`) keeps 0 layers. The base child still
  exists with `kv_size` cells and tracks positions and seqs. The only exception is LLM_ARCH_MOSHI: a plain `llama_kv_cache` with
  `LLAMA_SWA_TYPE_STANDARD` and `n_ctx_seq` cells.
- Consequence: the plan's claim that this is equivalent ("the behaviour would be equivalent") is **not exact**. With llama.cpp's iSWA:
  - the SWA cache has only `min(kv, n_swa·k + n_ubatch)` cells (padded), so cells are reused and pruned much earlier and `seq_pos_min`
    rises earlier;
  - `get_can_shift == false` unless the sizes are equal;
  - `failed_prepare` thresholds differ.
  The plan's single `kv_cache` with kv_size cells behaves like iSWA with `swa_full`.
- Recommendation: either build `kv_cache_iswa` with an empty base for pure-SWA models (exact fidelity; cheap, since the base has no tensors),
  or keep the single kv_cache and document the difference in semantics.md (`can_shift`, `seq_pos_min`, size).
- Hybrid + SWA: any `swa_type != NONE` → `llama_memory_hybrid_iswa` (see D), not hybrid with a masked kv.

---

## B. llama_memory_recurrent

### B1. mem_size — DEVIATES (no rs_size override in llama.cpp)
`src/llama-model.cpp` create_memory: `new llama_memory_recurrent(*this, no_alloc, GGML_TYPE_F32, GGML_TYPE_F32, offload,
std::max((uint32_t) 1, cparams.n_seq_max), cparams.n_seq_max, cparams.n_rs_seq, false, nullptr)`. Hybrid passes the same
`rs_size = max(1, n_seq_max)`.
- `size = mem_size` (`src/llama-memory-recurrent.cpp:34`). There is no separate user-settable rs_size, and no constructor validation that
  `size ≥ n_seq_max`. It always holds because size == max(1, n_seq_max).
- The plan's `rs_size ? rs_size : max(1, n_seq_max)` plus `validate size_ ≥ n_seq_max` is a compatible babe extension. Keep it and document it.
- Tensors: `r_l[il] = [n_embd_r, mem_size·(1+n_rs_seq)]` and `s_l[il] = [n_embd_s, mem_size·(1+n_rs_seq)]` for each layer that passes the filter
  (lines 107-119). An optional `p_l` (PLE conv) exists. With n_rs_seq = 0: `[n_embd_r, size]`, `[n_embd_s, size]`. CONFIRMED.

### B2. r/s dtype — CONFIRMED
`GGML_TYPE_F32` for both r and s in every create_memory call (recurrent, hybrid, hybrid_iswa, hybrid_idx).

### B3. Cell struct — DEVIATES (extra fields)
`src/llama-memory-recurrent.h:93-120`: `pos=-1, src=-1, src0=-1, tail=-1, rs_max=0, rs_pend=0, rs_rep=0, std::set<llama_seq_id> seq_id`.
- `cells[s].tail` (indexed by **seq id**) is the cell index of seq s. The cell vector is overloaded: index s is both cell s and the
  "seq meta" entry for seq s. That is why `seq_id < size` is required.
- `src` = cell whose state is copied into this cell on the next graph (or -1, meaning zero). After `find_slot` all cells in [min,max] get `src = i`.
- `src0` = staged copy source used for the graph input (`s_copy(i) = src0`, line 1521-1527). A zeroed cell gets `src0 = rs_z`, **never -1**.
- Plan cell `{pos, src, tail, seq}` is enough if babe performs the copy/zeroing itself in `apply`. Plan's `s_copy == -1` ("genullt") is a babe
  convention. llama.cpp reports `rs_z`, the index of the zero state, instead. Document this.

### B4. find_slot — mostly CONFIRMED; llama.cpp additionally reorders into a contiguous block
`src/llama-memory-recurrent.cpp:557-779`. Exact steps:
1. Head heuristic: `if (head > used + 2*n_seqs) head = 0;` (line 563). `n_seqs` here = ubatch.n_seqs (seq **sets**).
2. `GGML_ASSERT(ubatch.equal_seqs())` (line 572). This is an assert, not `failed_prepare`.
3. For every seq set s (first token `i = s*n_seq_tokens`), every seq id j of the token:
   `seq_id < 0 || seq_id >= size` → `return false` (log "Try using a bigger --parallel value").
   For `j > 0`, the existing tail of that seq is released: the seq is erased from its cell, `tail = -1`, and the cell is freed if empty (`used -= 1`).
4. `next_empty_cell` = first empty cell, ring search starting at `head`.
5. For each seq set s with owner `seq_id = ubatch.seq_id[i][0]`:
   - the tail exists and `cell.seq_id.size() == 1` → reuse it (case 1);
   - otherwise take `next_empty_cell`. If an old (shared) tail exists, copy `pos`, `src` (and `rs_pend`) from it into the new cell,
     erase the seq from the old cell, and insert it into the new cell (copy-on-write, case 3). Without a tail, the new cell keeps
     `src = -1`, which means it is zeroed (case 2). Then advance `next_empty_cell` (ring).
   - Track `min`/`max` of the tails.
6. **Gather and reorder** (lines 680-709): seq set s is swapped into cell `min + s` (pos, src, rs_max, rs_pend, seq_id swapped;
   every `tail` reference is fixed up). The ubatch's states end up contiguous in `[min, min+n_seqs)` in ubatch order.
7. Update (lines 711-737): `cell.pos = ubatch.pos[i + n_seq_tokens - 1]` (last pos of the set). If
   `n_pos==1 && cell.pos >= 0 && last_pos != cell.pos + n_seq_tokens`, only a **warning** is logged ("non-consecutive token position").
   `cell.seq_id` = **all** seq ids of the token, and the `tail` of each of them = this cell. A multi-seq token therefore produces a shared cell.
8. rs_z (lines 739-769): refcount `src` over all cells. `rs_z` = first i in `[min,max]` with refcount 0. For i in `[min,max]`:
   `src0 = (src < 0) ? rs_z : src`; then `src = i`.
9. `head = min; n = max - min + 1; used = count(non-empty)`; `return n >= n_seqs`.
- Graph (`src/llama-graph.cpp:4190-4246`): the row `rs_z` is filled with 0, then `get_rows(states, s_copy)` gathers into
  `[head, head+n_seqs)`. Rows `n_seqs..n_rs` (other cells inside [min,max]) are copied back unchanged.
- Plan cases 1-3: CONFIRMED. The plan does not mention: the head heuristic (`used + 2*n_seqs`), the reorder to a contiguous block,
  multi-seq tokens creating shared cells, `j>0` tail release, and the "non-consecutive" warning-only behaviour. The reorder changes cell indices,
  so it is visible in a full-state dump and in `cell(i)`. It does not change seq_pos values. Recommendation: babe may skip the reorder and use a
  cell map; mark this as a deliberate deviation if a state crosscheck compares cell indices.
- `prepare` (lines 533-555): copy `cells`, `used`, `head`; run `find_slot` per ubatch; always restore. CONFIRMED.
- Context `apply()` re-runs `mem->find_slot(ubatches[i_next])` (line 1437) and returns `true`. For an update context (no ubatches) it does nothing.

### B5. seq_rm — DEVIATES (the partial-overlap formula changed, and seq<0 is now always false)
`src/llama-memory-recurrent.cpp:202-303`
```cpp
if (p0 < 0) p0 = 0;
if (p1 < 0) p1 = std::numeric_limits<llama_pos>::max();
if ((uint32_t) seq_id >= this->n_seq_max) { LLAMA_LOG_ERROR(...); return false; }   // also catches seq_id < 0 !
...
if (seq_id >= (int64_t) size) return false;
if (0 <= seq_id) {
    int32_t & tail_id = cells[seq_id].tail;
    if (tail_id >= 0) {
        auto & cell = cells[tail_id];
        if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {          // "partial": suffix cut through the tail
            if (cell.seq_id.size() > 1) return false;
            if (is_empty()) { cell.pos = p0 - 1; return true; }    // no recurrent layers
            rollback = cell.pos - (p0-1); if (!pending && 1 <= rollback <= cell.rs_max) {...; return true;}
            return false;                                          // n_rs_seq == 0 -> rs_max == 0 -> always false
        }
        if (p0 <= cell.pos && cell.pos < p1) tail_id = -1;         // full removal
    }
} else { /* dead code: all-or-nothing rule for seq < 0 */ }
// then: for each cell with pos in [p0,p1): erase seq (or clear all if seq<0); empty -> pos=-1, src=-1, used--, new_head
// head = min(head, first freed); return true
```
Exact semantics with default `n_rs_seq = 0`, tail pos `P`, after normalising `p0<0→0` and `p1<0→INT_MAX`:
- `(uint32_t)seq ≥ n_seq_max` → `false`. **This includes every negative seq_id** (the cast makes -1 huge). The `seq < 0` branch
  ("range must include everything or nothing") is unreachable since commit b0539c43e (#26756). `seq_rm(-1, …)` on recurrent (and
  therefore on hybrid / hybrid_iswa) **always returns false** and changes nothing. A whole clear must use `clear()`.
- `seq ≥ size` → `false` (unreachable while size == n_seq_max).
- No tail → `true`, no change.
- `0 < p0 ≤ P < p1` (suffix cut that removes the tail but keeps a prefix) → `false`, unchanged. Also `false` for a shared cell.
- `p0 == 0` and `P < p1` → tail removed, cell freed, `true`.
- Every other range, i.e. `P` outside `[p0, p1)`: a range after the tail (`p0 > P`), a prefix or middle range before it (`p1 ≤ P`),
  or `[0, P]` with `p1 == P` → **`true`, no change**.
Plan section 8 says: `(0 < p0 && p0 < P) || (0 < p1 && p1 <= P)` → false. **That is the old formula (pre #17009/#19849).** Changes needed:
  1. `p0 <= P` instead of `p0 < P`. `seq_rm(s, P, -1)`, which removes exactly the last token, is now `false`. Under the old rule it cleared the state.
  2. Ranges with `p1 ≤ P` (prefix/middle) now return **`true` without change**. Under the old rule they were `false`. This is deliberate in llama.cpp
     ("memory: Hybrid context shift" #17009). It lets `seq_rm(n_keep, n_keep+n_discard)` + `seq_add` work for hybrid context shift.
  3. `seq < 0` → `false` (llama.cpp regression). The user approved "follow llama.cpp behaviour for recurrent/hybrid seq_rm". Options:
     follow it literally (`seq_rm(-1, …)` → false), or keep the dead-code intent (all-or-nothing) as a documented deviation.
     **This needs an orchestrator decision.** Recommendation: follow llama.cpp (return false), document it, and use `clear()` for whole wipes.
     **Resolved by decision D3:** babe fixes the regression (all-or-nothing for `seq < 0`), see `docs/semantics.md` S-07.
- Plan example `seq_rm(0, 9, -1)` after 60 tokens (P = 59) → `false`: CONFIRMED.
- Plan "range after P → no change, true": CONFIRMED.
- Rollback with `seq_rm(s, pos_min_of_batch, -1)`: `false` if `pos_min > 0`, `true` (full clear) if `pos_min == 0`.
- Side effect: `rm_all` (`p0==0 && p1==max`) calls `set_rs_idx(seq,0)`, which is inert with n_rs_seq = 0.

### B6. seq_cp — CONFIRMED (plus details)
`src/llama-memory-recurrent.cpp:305-340`
- `src == dst` → no-op. `p0/p1` are normalised but **ignored**; the whole state is always shared.
- Only if `dst < size && src < size` (as uint32). Otherwise a silent no-op.
- dst's old tail is released (erase dst from its cell; if the cell is empty: `pos=-1, src=-1, used -= 1`), then `dst.tail = -1`.
- If src has a tail: `cell_src.seq_id.insert(dst); dst.tail = src.tail` (shared cell, CoW on the next find_slot). If src has no tail, dst ends empty.

### B7. seq_keep — needs spelling out in the plan ("analogous" is too vague)
`src/llama-memory-recurrent.cpp:342-372`: for every i in [0,size): if `i != seq_id`, then `cells[i].tail = -1`.
If cell i does not contain seq_id: free it (`used--` only if `pos >= 0`; `pos=-1, src=-1, seq_id.clear()`). Otherwise set
`cell.seq_id = {seq_id}`. Head moves to the first freed cell if that is lower. There is no range check on seq_id.

### B8. seq_add / seq_div — CONFIRMED (plus details)
`src/llama-memory-recurrent.cpp:374-432`
- Early return when `shift == 0` (or `d == 1`), and when `p0 == p1` after normalisation.
- Only if `0 ≤ seq < size`, a tail exists, `cell.has_seq_id(seq)` and `p0 ≤ cell.pos < p1`: `cell.pos += shift` (resp. `cell.pos /= d`).
- No negative check: the pos can become negative and the cell stays occupied. On a shared tail (after seq_cp), the pos changes for **all**
  sharers. Plan "change only the pos of the tail cell": CONFIRMED. The negative/shared edge cases should be listed in semantics.md, or rejected by babe as a deliberate deviation.

### B9. seq_pos_min/max, get_can_shift, init_update — CONFIRMED
- `seq_pos_min/max` scan all cells containing seq (`src/llama-memory-recurrent.cpp:434-460`). There is at most one such cell, so
  min == max == tail.pos, or -1 when there is none. For seq_id = -1 the result is -1.
- `get_can_shift()` → `true` (line 781-784). `init_update` → context with `LLAMA_MEMORY_STATUS_NO_UPDATE` (line 526-531). Its `apply()` is a no-op that returns true.

### B10. init_batch split — DEVIATES (sequential = true, not false)
`src/llama-memory-recurrent.cpp:480-520`
```cpp
if (embd_all) ubatch = balloc.split_seq(n_ubatch);
else          ubatch = balloc.split_equal(n_ubatch, true, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
```
- Standalone recurrent uses **sequential = true** ("TODO: non-sequential equal split can be done if using unified KV cache"). Plan
  section 8 says `split_equal(n_ubatch, false)`. Change it to `true`.
- Consequences:
  - Any token with more than one seq id (`has_cpl`) makes `split_equal(…, true, …)` return an empty ubatch with an error log
    (`src/llama-batch.cpp:725-729`). Then `n_used < n_tokens` → `FAILED_PREPARE`.
  - Each ubatch holds seq sets whose first seq ids are consecutive (s, s+1, …). Example: seqs {0, 2} → two ubatches.
- Then: `n_used < n_tokens` → FAILED_PREPARE; `!prepare(ubatches)` → FAILED_PREPARE.

### B11. State format — CONFIRMED (partial == full), with format details
`src/llama-memory-recurrent.cpp:846-1206`
- `flags` is ignored, except that ON_DEVICE with more than one range aborts. PARTIAL_ONLY therefore writes and reads the **full** recurrent state.
  Plan "state_partial_only here means the full recurrent state": CONFIRMED.
- Write: `u32 cell_count`; per cell: `i32 pos`, `u32 n_seq_id` (**0 when seq_id != -1**; otherwise the count followed by `i32` ids),
  `[u32 rs_pend if rs_replay]`. Data: `u32 s_trans (=0)`, `u32 n_layer` (= hparams.n_layer(), **all** layers); for each layer with r:
  `i32 r_type`, `u64 r_row_size`, rows (row = `cell.src >= 0 ? src : i`); optional p rows. Then for each layer with s: `i32 s_type`,
  `u64 s_row_size`, rows.
- Read single seq: `cell_count > size` → error; **`seq_rm(dest, -1, -1)` before the `cell_count == 0` check**, so the dest seq is always
  cleared. Then `n_seq_id != 0` → error ("invalid seq_id-agnostic kv cell"); `ubatch_reserve(cell_count, 1)`; `find_slot`. Read whole state:
  `clear(true)`, cells 0..cell_count-1 restored, tails rebuilt, duplicate tail → error. In all cases `src = cell_id` for the restored cells.
- On failure: `state_clear(seq_id, head, count)` = `seq_rm(seq,-1,-1)` + zero rows (or `clear(true)` for seq -1), then throw.

---

## C. llama_memory_hybrid

### C1. Children — DEVIATES in two details
`src/llama-memory-hybrid.cpp:11-68` and `src/llama-model.cpp` create_memory.
- `mem_attn = llama_kv_cache(..., kv_size = n_ctx_seq, n_seq_max, n_swa, swa_type, filter_attn ?: !is_recr(il))`.
- `mem_recr = llama_memory_recurrent(..., F32, F32, rs_size = max(1, n_seq_max), n_seq_max, n_rs_seq, rs_replay, filter_recr ?: is_recr(il))`.
- Plain `llama_memory_hybrid` is only created when `hparams.swa_type == NONE` (or for the `needs_mem_idx` archs). Any SWA → `llama_memory_hybrid_iswa`,
  even if all attention layers are SWA. Plan section 9 "If all attention layers are SWA, it gets n_swa/swa_type as its mask" differs from llama.cpp.
  llama.cpp uses hybrid_iswa with an empty base. Same note as A7.
- The filters are per arch and **not necessarily disjoint**. FALCON_H1 / INKLING2 / ZAYA1 use `filter_attn = filter_recr = true` for all layers,
  because one layer has both attention and SSM (parallel hybrid). NEMOTRON_H additionally requires `n_ff(il) == 0`. The plan's exclusive per-layer
  `layer_kind` cannot express a layer that is both attention and recurrent. Add this to the v0.2 list, or allow a combined kind.

### C2. Split strategy — DEVIATES (sequential depends on unified)
`src/llama-memory-hybrid.cpp:70-126`
```cpp
if (embd_all) ubatch = balloc.split_seq(n_ubatch);
else { const bool unified = (mem_attn->get_n_stream() == 1);
       ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0); }
```
- Plan says `split_equal(n_ubatch, false)`. It should be `split_equal(n_ubatch, sequential = !unified)`. There is no simple-split attempt
  and only a single attempt.
- prepare order: **recurrent first** (`mem_recr->prepare`), then attention (`mem_attn->prepare`). Either failing → FAILED_PREPARE.
  Both children get the same ubatches. Context `apply()` = attn apply, then recr apply.

### C3. seq_rm order — CONFIRMED
`src/llama-memory-hybrid.cpp:146-153`: `if (!mem_recr->seq_rm(...)) return false; return mem_attn->seq_rm(...);`
With the new recurrent rule (B5): prefix/middle ranges (`p1 ≤ P`) return true for recurrent with no change, and attention removes them. H1 (equal seq_pos_max) still holds.
`seq_rm(-1, …)` on hybrid → false (B5).
- Other ops: attn first, then recr (`seq_cp/keep/add/div`, lines 155-173). `clear`: attn, recr.

### C4. seq_pos aggregation and get_can_shift — CONFIRMED
`src/llama-memory-hybrid.cpp:175-183`: `min = max(attn, recr)`, `max = min(attn, recr)`.
`get_can_shift = mem_attn->get_can_shift()` (line 136-139).

### C5. State partial-only — CONFIRMED for write; atomic trim is a babe extension
`src/llama-memory-hybrid.cpp:193-209`: write = attn then recr (same flags). With PARTIAL_ONLY, attn (`swa_type NONE`) writes nothing (A6),
so only the recurrent state is written. Read = attn (no-op for partial) then recr. If recr throws: `mem_attn->state_clear(seq_id)`,
which is `seq_rm(seq,-1,-1)` plus zeroing of exclusive cells, then rethrow. The attention part is **not trimmed** to `p_ckpt+1`;
the server does that afterwards via `seq_rm(slot, p0, -1)`. Mark the plan's atomic read (section 9) as a deliberate deviation.

---

## D. llama_memory_hybrid_iswa (for the v0.2 note)
`src/llama-memory-hybrid-iswa.cpp`, created in `src/llama-model.cpp` for `llm_arch_is_hybrid && swa_type != NONE`.
- Children: `mem_attn = llama_kv_cache_iswa(type_k, type_v, v_trans, offload, swa_full, unified, kv_size=n_ctx_seq, n_seq_max, n_ubatch,
  filter_attn ?: !is_recr)`, and `mem_recr = llama_memory_recurrent(F32, F32, rs_size = max(1,n_seq_max), n_seq_max, n_rs_seq, rs_replay=false, filter_recr ?: is_recr)`.
  The iSWA inside splits base/swa by `is_swa(il)` (A1 size formula).
- init_batch: a single attempt. `embd_all ? split_seq : split_equal(n_ubatch, !unified (base n_stream==1), n_keep_tail)`. prepare order: recurrent, iSWA base, iSWA swa.
- seq_rm: recurrent first, then iSWA. Other ops: attn then recr. `seq_pos_min = max(attn, recr)` and `seq_pos_max = min(attn, recr)`,
  where attn is the iSWA value (= its SWA child). `get_can_shift = iSWA's`.
- state: attn (iSWA → base + swa) then recr. With PARTIAL_ONLY this writes the SWA child plus the full recurrent state. Read has **no** cleanup on failure
  (unlike plain hybrid).
- Other memory types in this revision (out of scope): `llama_kv_cache_dsa(_iswa)`, `llama_kv_cache_msa`, `llama_kv_cache_dsv4`, `llama_memory_hybrid_idx`.

---

## E. llama_batch_allocr

### E1. init validation — partly DEVIATES
`src/llama-batch.cpp:49-590`. The rules, in order (only the ones relevant to babe):
1. `n_tok > 0` (GGML_ASSERT). `n_seq_max > LLAMA_MAX_SEQ (256)` → false (`LLAMA_MAX_SEQ` in `src/llama-cparams.h:8`).
2. Each `seq_id[i][s]` must be in `[0, n_seq_max)` → otherwise false (lines 246-251). Here `n_seq_max = llama_n_seq_max(ctx) = cparams.n_seq_max`
   (`src/llama-batch.cpp:1298`), also for unified KV. CONFIRMED.
3. Outputs: `output_all` forces all outputs (with a warning).
4. Position rules for `n_pos_per_embd == 1` (lines 489-519), per seq s with tokens in the batch, `X = mem ? mem->seq_pos_max(s) : -1`:
   - **only if `X >= 0`**: `seq_pos_min(s) == X + 1`, otherwise false ("Y = X + 1"). If memory has no entry for s (X = -1), the batch may start
     at **any** position.
   - `seq_pos_max(s) - seq_pos_min(s) + 1 > |set of positions of s|` → false ("not continuous"). The positions are a `std::set`, so
     **duplicate positions are allowed**; only gaps are rejected.
   - M-RoPE (`n_pos_per_embd > 1`) uses `X < Y` (or `X <= Y` for embd-first seqs) and allows jumps. The plan rejects n_pos > 1, which is fine.
5. Coupled sequences (lines 522-534): if a token carries `{s0, s1, …}`, every `s_k` (k > 0) is "coupled" to `s0 = seq_id[i][0]`. Then
   `mem->seq_pos_min(s_k) == mem->seq_pos_min(s0)` and `seq_pos_max` must be equal → otherwise false ("have diverged").
6. Sequence sets (lines 553-585): for each seq, the AND over the seq sets of all its tokens must be non-empty ("incompatible sequence sets").
   Per seq, positions must be **non-decreasing in batch order** (`pos < cur_seq_pos[seq]` → false). Equal positions pass.
7. No per-stream check in init. For non-unified: `split_equal(…, sequential=true)` refuses any coupled batch (E3), so the result is FAILED_PREPARE, not an invalid batch.
   `llama_kv_cache::find_slot` GGML_ASSERTs `n_seq_id == 1` for `n_stream > 1` (`src/llama-kv-cache.cpp:1024-1027`). With `embd_all` → split_seq, a coupled
   batch would hit that assert. Since `seq_to_stream[s] = s` for non-unified (`src/llama-kv-cache.cpp:149-155`), "same stream" = "single seq".
- Plan section 4.4 changes:
  - "positions per sequence increasing without gaps" → "gap-free as a set, non-decreasing in batch order, duplicates allowed".
  - "The first position is mem->seq_pos_max(s)+1" → "only if mem->seq_pos_max(s) ≥ 0; otherwise free".
  - Add the coupled-sequence and incompatible-seq-set rules.
  - Keep "non-unified: all seqs of a token in the same stream" (= n_seq_id == 1) as a stricter, earlier babe check. Document it; llama.cpp gives failed_prepare or an assert.
- Auto-positions (old API, `llama_batch_compat::init`, `src/llama-batch.cpp:1623ff`): when `pos == nullptr`, `pos = seq_pos_max(seq_id[i][0]) + 1`,
  incremented per first seq id. When `logits == nullptr`, only the last token is output. When `seq_id == nullptr`, the seq is 0. The plan's batch_view defaults: CONFIRMED.
  Note: `token.seq_ids` is an `unordered_set`, so the order of a token's seq ids (which one is `[0]`) is not guaranteed to survive this API.
- Decode-level: `n_tokens_all <= n_batch` (assert). For non-causal attention, `n_ubatch >= n_tokens_all`.

### E2. ubatch fields — CONFIRMED (plus details)
`src/llama-batch.h:17-90`: `b_equal_seqs (u32)`, `n_tokens`, `n_seq_tokens`, `n_seqs` (seq **sets**), `n_seqs_unq`, `n_pos`; arrays
`token, embd, pos[n_tokens*n_pos] (section-major), n_seq_id, seq_id, seq_id_unq[n_seqs_unq] (ascending), seq_idx[LLAMA_MAX_SEQ] (-1 = absent), output`,
plus `data->batch_idxs` (= plan `batch_idx`). Also `type/span/attn_scope/embd_state/embd_row`, which are not needed for babe.
`ubatch_add` (lines 974-1119) fills `n_seq_tokens = n_tokens / n_seqs` and `n_seqs_unq = |unique ids|`, and appends output indices to `out_ids` in ubatch order.

### E3. Split shapes — CONFIRMED (with precise semantics)
- `split_simple(n_ubatch)` (lines 690-722): the next ≤ n_ubatch unused tokens, in input order (the used tokens are always a prefix).
  `ubatch_add(idxs, n_seqs = n_tokens, equal=false)` → `equal_seqs=false, n_seq_tokens=1, n_seqs=n_tokens`. CONFIRMED.
- `split_equal(n_ubatch, sequential, n_keep_tail)` (lines 724-893):
  - `sequential && has_cpl` → returns an empty ubatch (error log).
  - Choice of seq sets: scan the unused tokens in batch order; add `seq_set[i]` if it is disjoint from all chosen sets and (if sequential)
    `seq_id[i][0] == last_seq_id + 1`. The loop breaks after a push when `count > n_ubatch`, so **n_seqs can reach n_ubatch + 1**. This is an
    off-by-one; it is only reachable with more disjoint seq sets than n_ubatch, and llama.cpp has no `n_ubatch ≥ n_seq_max` check.
    The first ubatch then has n_ubatch + 1 tokens. Recommendation: cap at n_ubatch in babe and document it.
  - Expand: add 1 token per set per round while every set has an unused token. Stop after a round if `(len+1)*n_seqs > n_ubatch`. So
    `n_seq_tokens = min(min_remaining, max(1, floor(n_ubatch/n_seqs)))`.
  - `n_keep_tail` (rollback) is inert at 0.
  - Layout set-major: `[set0 × k, set1 × k, …]`; `equal_seqs=true`; `n_seqs` = number of sets (a set may hold several seq ids, so `n_seqs_unq ≥ n_seqs` is possible).
- `split_seq(n_ubatch)` (lines 895-935): start at the first unused token. Append later unused tokens whose seq set is a **subset** of the current
  set; the current set narrows to that token's set. At most n_ubatch tokens. `ubatch_add(idxs, 1, true)` → `n_seqs = 1, n_seq_tokens = n_tokens,
  equal_seqs = true`. `n_seqs_unq` can be > 1.
- Plan table "split_equal / split_seq: equal_seqs = true, rectangular": CONFIRMED. Add: split_seq always has n_seqs = 1, and n_seqs counts seq sets.

### E4. ubatch_reserve — CONFIRMED
`src/llama-batch.cpp:592-643`: `clear(); split_reset();` (it **resets the allocator**). `n_tokens = n_seq_tokens*n_seqs`, `equal_seqs=true`,
`n_seqs_unq = n_seqs`, `seq_id_unq = [0..n_seqs)`, `seq_idx[s]=s`. pos, token and output are zero-initialised. **`n_seq_id`/`seq_id` are not set**
(0 / nullptr); the caller must fill them (as state_read does).

### E5. seq_pos_min/max of the batch, split_reset — CONFIRMED
`seq_pos_min/max(s)` = smallest/largest position of s in the **whole input batch** (`std::set`), or -1 (lines 673-679).
`split_reset` clears out_ids, n_used and the used flags (lines 681-688).

---

## F. Side findings (outside my area, for the owners of section 6 / decode)
- `llama_kv_cache::init_batch` (`src/llama-kv-cache.cpp`, init_batch): `n_stream == 1 ? split_simple : embd_all ? split_seq : split_equal(n_ubatch, true, 0)`.
  Plan section 6.2 omits `embd_all → split_seq`.
- Decode rollback (`src/llama-context.cpp:2398-2415`): after a failed `process_ubatch`, pos_min is computed **over the failed ubatch only**, per
  `seq_id[i][0]`, and then `memory->seq_rm(s, pos_min[s], -1)` runs. Earlier ubatches of the same batch stay in memory. The plan's `rollback_batch` uses
  `balloc.seq_pos_min(s)` (whole batch), which differs from llama.cpp.
- `llama_kv_cache::get_can_shift` has no RoPE check (see A4).
- `is_masked_swa(n_swa, type, p0=cell, p1=token)` (`src/llama-hparams.h:569-603`): standard `p1 - p0 >= n_swa`; chunked
  `p0 < (p1 / n_swa) * n_swa`; symmetric `p1 - p0 < -(n_swa/2) || p1 - p0 > n_swa/2` (integer half). Matches the plan section 7.

---

# Verification: formats, numerics, RoPE/K-shift, decode rollback, server policies

Reference: a llama.cpp checkout at commit 32da68d07 ("tests: make local consts static for MSVC").
All paths relative to that tree. Verdicts are vs docs/plan.md.

---

## 1. ggml type ids (F32=0, F16=1, Q8_0=8)

Fact: `ggml/include/ggml.h:219` `GGML_TYPE_F32 = 0`, `:220` `GGML_TYPE_F16 = 1`, `:227` `GGML_TYPE_Q8_0 = 8`.

Verdict: **CONFIRMED** (plan 4, `enum class dtype { f32 = 0, f16 = 1, q8_0 = 8 }`).

## 2. QK8_0 and block_q8_0 layout

`ggml/src/ggml-common.h:251-256`
```c
#define QK8_0 32
typedef struct {
    ggml_half d;       // delta
    int8_t  qs[QK8_0]; // quants
} block_q8_0;
static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0, ...);
```
Size is 34 bytes, d (fp16 bits, uint16) first, then 32 int8. No padding.

Verdict: **CONFIRMED** (`struct block_q8_0 { uint16_t d; int8_t qs[32]; }`, `static_assert(sizeof == 34)`).

## 3. quantize_row_q8_0_ref: exact rounding

`ggml/src/ggml-quants.c:273-296`
```c
float amax = 0.0f;
for (j..) { const float v = x[i*QK8_0 + j]; amax = MAX(amax, fabsf(v)); }
const float d  = amax / ((1 << 7) - 1);      // amax / 127 (int 127 -> float)
const float id = d ? 1.0f/d : 0.0f;          // id from the f32 d, NOT from the fp16-rounded d
y[i].d = GGML_FP32_TO_FP16(d);               // software converter (ggml-impl.h), see item 5
for (j..) { const float x0 = x[i*QK8_0 + j]*id; y[i].qs[j] = roundf(x0); }  // half away from zero
```
`dequantize_row_q8_0` (`ggml-quants.c:556-570`): `y = qs[j] * GGML_FP16_TO_FP32(x[i].d)` (i.e. uses the fp16-rounded d).

Details the plan does not mention:
- `MAX` is `((a) > (b) ? (a) : (b))` (`ggml/src/ggml-impl.h:39-41`), called as `MAX(amax, fabsf(v))`.
  NaN behaviour is order dependent: if `fabsf(v)` is NaN, `amax > NaN` is false -> amax becomes NaN;
  the next element `MAX(NaN, x)` -> `NaN > x` false -> x. Result: amax = max(|x|) over the elements
  after the last NaN in the block, or NaN if x[31] is NaN. The NaN-poison spec in the plan should not depend on q8_0 NaN semantics
  (or copy this exact macro semantics).
- `roundf` of a float in [-127.x, 127.x] then implicit float->int8 conversion; |x0| cannot exceed 127.5.

Verdict: **CONFIRMED** (amax in f32, d = amax/127, id = d ? 1/d : 0, roundf, stored fp16(d)).
Add to the plan text: "id is computed from the unrounded f32 d" and the NaN/MAX note.

### 3b. SIMD path actually used for KV writes (set_rows / cpy -> q8_0)

KV writes go through `ggml_compute_forward_set_rows_impl` (`ggml/src/ggml-cpu/ops.cpp:5631-5713`) which
calls `ggml_get_type_traits_cpu(dst->type)->from_float`; for Q8_0 that is `quantize_row_q8_0`
(`ggml/src/ggml-cpu/ggml-cpu.c:275-276`), NOT the ref. (The `_ref` is only `from_float_ref` in
`ggml/src/ggml.c:752`.) Same for `ggml_cpy` f32->q8_0 (ops.cpp:294-296), i.e. the q8_0 K-shift requant.

x86 AVX/AVX2 (`ggml/src/ggml-cpu/arch/x86/quants.c:302-...`):
```c
const float d = maxScalar / 127.f;
y[i].d = GGML_CPU_FP32_TO_FP16(d);                       // F16C hardware, RNE
const float id = ( maxScalar != 0.0f ) ? 127.f / maxScalar : 0.0f;   // 127/amax, not 1/(amax/127)
v0 = _mm256_round_ps( v0, _MM_ROUND_NEAREST );           // round half to EVEN
```
ARM NEON (`ggml/src/ggml-cpu/arch/arm/quants.c:43-72`): `id = d ? 1.0f/d : 0.0f` (same as ref) but
`vcvtnq_s32_f32` = round half to even. Generic fallback (`ggml-cpu/quants.c:50-52`) = ref.

So differences ref vs SIMD: (a) round-half-away vs round-half-even at exact .5, (b) on x86 `id` may
differ by 1 ulp (127/amax vs 1/(amax/127)), which can flip a rounding decision near .5.
d is identical (same formula, both RNE fp16).

Verdict: **CONFIRMED** that a SIMD deviation exists (plan 13 "deviations of 1 LSB are counted").
Crosscheck should state: on x86-AVX2 llama.cpp's cache bytes are produced by the SIMD path, so bit-equality
is only expected vs `quantize_row_q8_0_ref`, and only ±1 in qs (never in d) vs the SIMD path.

M11 (crosscheck item 1 against llama-cpp-python 0.3.38, semantics.md S-93): confirmed for every block
whose scale is non-zero as fp16. Exceptions on x86: a subnormal `amax` below `127 / FLT_MAX` makes the
SIMD `id = 127 / amax` overflow (quants -128; `d` is 0 as fp16, so the block dequantizes to 0 either way),
and blocks with NaN / Inf saturate in the SIMD path.

## 4. (kept for completeness) dequantize -> f32 path
`dequantize_row_q8_0` is also the CPU `to_float` (ggml.c:751) used by `ggml_cast(k, F32)` in the
quantized K-shift. **CONFIRMED**.

## 5. fp16 conversion (ggml_compute_fp32_to_fp16)

`ggml/src/ggml-impl.h:462-486` (Maratyszcza FP16 algorithm):
```c
float base = (fabsf(f) * scale_to_inf) * scale_to_zero;   // 0x1p+112, 0x1p-110
...
base = fp32_from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;   // FPU add does the rounding
...
return (sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign);
```
- Rounding: round-to-nearest-even (relies on the default FP rounding mode of the float add), including
  fp16 subnormals (the `bias < 0x71000000` clamp handles the subnormal range).
- Overflow: |f| >= 65520 -> ±inf (0x7C00|sign). (65504 is max finite; 65519.99 rounds to 65504.)
- NaN: any NaN -> `sign | 0x7E00` (canonical quiet NaN, payload dropped, sign kept).
- inf -> ±inf.
`ggml_compute_fp16_to_fp32` (`ggml-impl.h:439-460`) is exact (NaN payload shifted through).

But the CPU backend overrides it: `ggml/src/ggml-cpu/simd-mappings.h:64-67` uses F16C
`_cvtss_sh(x, 0)` / `_mm_cvtps_ph(..., 0)` (and `_MM_FROUND_TO_NEAREST_INT` in `ggml_cpu_fp32_to_fp16`,
ggml-cpu.c ~3643-3654). Hardware result is identical for all non-NaN inputs (RNE, overflow->inf), but NaN
becomes a quiet NaN that *keeps the top 10 payload bits* (not the canonical 0x7E00).

Verdict: **CONFIRMED** for "IEEE binary16, RNE, overflow -> inf, NaN stays NaN". Recommendation:
specify `fp32_to_fp16(NaN) = sign | 0x7E00` (bit-equal to `GGML_FP32_TO_FP16`/`quantize_row_q8_0_ref`),
and do not compare NaN bit patterns against the CPU backend (F16C keeps payload).

## 6. RoPE modes and formula

Modes: `ggml/include/ggml.h:77-78` `GGML_ROPE_TYPE_NORMAL 0`, `GGML_ROPE_TYPE_NEOX 2`
(also MROPE 8, VISION 24, IMROPE 40). `include/llama.h:85-87` `LLAMA_ROPE_TYPE_NONE = -1`,
`NORM = 0`, `NEOX = GGML_ROPE_TYPE_NEOX`. **CONFIRMED** (`rope_spec.mode 0 NORM, 2 NEOX`).
Note: llama's "no rope" is mode -1; babe uses `optional<rope_spec>` instead - fine.

CPU implementation (`ggml/src/ggml-cpu/ops.cpp`):
- `theta_scale = powf(freq_base, -2.0f/n_dims)` (`:6503`), n_dims = n_rot.
- Cache init (`:6335-6349`): `theta = (float)p; for i0 in 0,2,4..ne0: rope_yarn(theta/ff, ...); theta *= theta_scale;`
  -> theta_k = p * theta_scale^k computed by *iterated float multiplication* (not powf per k). For bit-exact
  reference results, `ref::rope` must iterate the same way.
- `rope_yarn` (`:6318-6333`): `theta = freq_scale * theta_extrap`; if `ext_factor != 0` YaRN ramp mix and
  `mscale *= 1 + 0.1*logf(1/freq_scale)`; `cos = cosf(theta)*mscale; sin = sinf(theta)*mscale`
  where mscale = `attn_factor`.
- `rotate_pairs` (`:6422-6438`): `dst0 = x0*cos - x1*sin; dst1 = x0*sin + x1*cos`, computed in f32,
  converted back with `from_f32` (f16: RNE).
  - NORMAL: `rotate_pairs(n_dims, 1, ..., scale=1)` -> pair (i0, i0+1), i0 = 0,2,..,n_dims-2, angle index k = i0/2.
  - NEOX: `rotate_pairs(n_dims, n_dims/2, ...)` -> pair (k, k + n_dims/2), k = 0..n_dims/2-1, angle index k.
  - dims in [n_dims, ne0) are copied unchanged (`:6582-6595`, loop skips the rotated range at `n_offs`).
- freq_factors (`src2`, per-pair divisor `theta/ff`) exist for some models (rope_freqs / LongRoPE).

Verdict: **CONFIRMED** for theta_k = p * base^(-2k/n_rot) * freq_scale with ext_factor = 0, attn_factor = 1,
no freq_factors. **DEVIATES/incomplete**: `rope_spec {n_rot, mode, freq_base, freq_scale}` cannot express
`ext_factor`, `attn_factor` (mscale), `beta_fast/slow`, `n_ctx_orig`, `freq_factors`. Plan should either add
these fields or state "v0.1: only ext_factor == 0, attn_factor == 1, no freq_factors" (validate rejects others).
Also per-layer base: `get_rope_freq_base(cparams, il)` returns `rope_freq_base_train_swa` for SWA layers
(`src/llama-model.cpp:2998-3004`). The shift_fn receives `il`, so the engine can handle it, but a single
`spec.rope` is insufficient for e.g. Gemma3 (different base for SWA layers) -> document.

## 7. K-shift: how the delta is applied

- `seq_add` -> `llama_kv_cells::pos_add` (`src/llama-kv-cells.h:571-595`): `pos[i] += d; shift[i] += d;
  has_shift = true;` if `pos[i] < 0`: cell cleared, `shift[i] = 0`, returns true.
- Input: `set_input_k_shift` (`src/llama-kv-cache.cpp:1681-1693`): `data[s*size + i] = is_empty(i) ? 0 : get_shift(i)`
  -> one I32 per cell per stream, accumulated delta.
- `build_rope_shift` (`src/llama-kv-cache.cpp:2248-2313`): RoPE is applied with the *delta as position*,
  i.e. rotation by angle delta*theta_k (rotation composition). Same rope params as the forward pass
  (`model.get_rope_params(cparams, il)`, incl. ext/attn factor, freq_factors). M-RoPE/IMROPE is shifted as NEOX.
  - f32/f16 K (not quantized, no `rot`, no `k_norm`): in-place `ggml_rope_ext_inplace` on a **view of only the
    first n_rot dims** (offset `n_offs`) of each head; for f16 each element is f16->f32, rotated, f32->f16 (RNE).
  - quantized K (or `rot`/`k_norm`): `ggml_cast(k, F32)` (= dequantize), reshape to [n_embd_head_k, n_head_kv, n_cells],
    `ggml_rope_ext` (n_dims = n_rot, remaining dims copied), then `ggml_cpy(tmp, k)` (= requantize with the CPU
    `from_float`, i.e. the SIMD `quantize_row_q8_0` on x86). Whole rows are requantized, so for q8_0 even
    unrotated dims of a block may change (d recomputed from the new amax).
- Application (`src/llama-kv-cache.cpp:891-930`): only if `rope_type != NONE` and some layer `has_rope(il)`;
  afterwards `reset_shift()` on all streams **regardless** of whether a graph was computed.
- `llama_context::decode` applies pending shifts automatically at the start: `memory_update(false)`
  (`src/llama-context.cpp:2275`) -> `init_update` -> `apply`. The server never calls it explicitly.
- `llama_kv_cache::get_can_shift` (`src/llama-kv-cache.cpp:1244-1252`):
  ```c
  if (model.arch == LLM_ARCH_STEP35) return false;
  if (hparams.n_pos_per_embd() > 1) return false;
  return true;
  ```

Verdicts:
- "dequantize -> rotate -> requantize" for quantized K: **CONFIRMED** (with requant via SIMD quantizer).
- f16: **CONFIRMED** in effect (element-wise f16->f32->f16 on the n_rot dims only; other dims bit-untouched).
- `get_can_shift = spec.rope.has_value() && n_pos_per_token == 1`: **DEVIATES** - llama returns `true`
  also for models *without* RoPE (e.g. ALiBi/NoPE); for them the shift is a pure metadata update
  (positions move, `reset_shift`, no data change). Plan should do: `get_can_shift = (n_pos_per_token == 1)`;
  in `init_update` with no rope -> just `reset_shift` (no fn required). If the plan keeps `false` for no-rope
  models, it is a deliberate deviation for `semantics.md`.
- Pending shift + `init_batch`: llama has no "failed_prepare on pending shift" (V5) since decode always
  applies it first; plan's V5 is a babe contract, fine as deliberate deviation (document).

## 8. llama_context::decode rollback after failure; balloc lifetime

`src/llama-context.cpp:2392-2421`
```c
const auto * res = process_ubatch(ubatch, ..., mctx.get(), status);
if (!res) {
    // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
    llama_pos pos_min[LLAMA_MAX_SEQ];  // init to INT_MAX
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const auto & seq_id = ubatch.seq_id[i][0];
        pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
    }
    for (s..) if (pos_min[s] != INT_MAX) memory->seq_rm(s, pos_min[s], -1);
    switch (status) { ABORTED: return 2; ALLOC_FAILED: return -2; FAILED: return -3; }
}
```
- `process_ubatch` (`:1822-1827`) first calls `mctx->apply()` (cells for this ubatch are placed), then computes.
  Ubatches before the failing one stay committed; ubatches after it were never applied.
- pos_min is taken **over the failing ubatch only**, using **only `seq_id[i][0]`** (first seq of each token).
  The return value of `seq_rm` is ignored.
- Other decode return codes (`:2279-2318`): `init_batch` null -> -2; FAILED_PREPARE -> one retry after
  `memory_update(true)` (optimize), else return 1 ("failed to find a memory slot"); FAILED_COMPUTE -> -2.

Plan (sec 7.x, l.460): `rollback_batch(mem, balloc)` -> `seq_rm(s, balloc.seq_pos_min(s), -1)` for every seq.
Verdict: **DEVIATES**. llama removes only from the *failing ubatch's* per-seq min position (earlier ubatches
of the same batch remain), and only for the first seq_id of each token. The plan should either
(a) take the failed `ubatch` (or the index of the failed ubatch) and compute pos_min over it with `seq_id[i][0]`
for llama fidelity, or (b) keep the balloc-wide rollback as a documented deliberate deviation (more conservative:
removes successfully computed earlier ubatches too). Recommendation (a), plus optionally all seq_ids of a token
(semantics.md if deviating). Note for recurrent: llama now has a bounded partial rollback in
`llama_memory_recurrent::seq_rm` (rs snapshots, `src/llama-memory-recurrent.cpp:234-259`), see note at end.

balloc lifetime: `balloc` is a `std::unique_ptr<llama_batch_allocr>` member of `llama_context` created in the ctor
(`src/llama-context.cpp:170`), reused by every `decode` (`balloc->init(...)` `:2222`). `mctx` is a local in decode.
Ubatches own their data via `std::shared_ptr<llama_ubatch::data_t> data` (`src/llama-batch.h:67-89`,
created per ubatch in `ubatch_add`, `src/llama-batch.cpp:974-979`), and `llama_kv_cache_context` stores
`std::vector<llama_ubatch> ubatches` by value (`src/llama-kv-cache.h:496`).
Verdict: **CONFIRMED** that balloc outlives every memory context in decode; but ubatch storage is
shared-ownership per ubatch, not an arena of balloc. Plan's "arena of batch_allocr + contract balloc outlives
context" is stricter but compatible (no change needed; mention in semantics.md as design difference).

## 9. Server: context checkpoints

Defaults (`common/common.h:662-664`): `n_ctx_checkpoints = 32` (max per slot), `checkpoint_min_step = 8192`
(min token spacing), `cache_prompt = true`.

When checkpointing is enabled (`tools/server/server-context.cpp:4369-4380`):
`n_ctx_checkpoints > 0 && task.type == COMPLETION && (seq_rm_type == FULL || seq_rm_type == RS || n_swa > 0)`,
where `n_swa = swa_full ? 0 : llama_model_n_swa(model)` (`:1474`) and `seq_rm_type` is probed by
`common_context_can_seq_rm` (decode 2 tokens, try `seq_rm(0, 1, -1)`; false -> FULL; `llama_n_rs_seq>0` -> RS;
`common/common.cpp:1591-1630`).

When created (prompt processing, `:4478-4568`):
- The batch for the slot is cut (break) at: a user-message start if it is the last user message or
  no checkpoint exists or `pos > last_ckpt.n_tokens + checkpoint_min_step`; and so that the prompt ends exactly
  `min(n_batch, 4 + n_ubatch)` and `min(n_batch, 4)` tokens before its end (`checkpoint_offsets = {4 + n_ubatch, 4}`).
- Then `do_checkpoint` is kept only if: the batch completes the prompt, or it starts at a user message, or
  `near_prompt_end` (`n_tokens_task < n_tokens_prompt + n_ubatch`); and `pos_min >= 0`; and not after mtmd; and
  (no checkpoints yet || last user message || near_prompt_end || `n_tokens_start > last.n_tokens + checkpoint_min_step`).
- **The checkpoint is created BEFORE `llama_decode` of the current batch** (comment `:4562-4563`), i.e. it holds
  the state of the tokens already in memory: `n_tokens = n_tokens_prompt - n_tokens_cur`, `pos_min/pos_max =
  llama_memory_seq_pos_min/max(slot)` at that moment, data = `llama_state_seq_get_data_ext(..., PARTIAL_ONLY)`.
- `create_checkpoint` (`:2715-2783`): when full (`size+1 >= n_ctx_checkpoints`) evicts checkpoints of other tasks
  within `checkpoint_min_step` of the previous one; then FIFO-evicts the oldest while `size >= n_ctx_checkpoints`;
  replaces an existing checkpoint with the same `n_tokens`.

How restored (`server-slot-sched.cpp:13-56` `server_prompt::get_reuse`, used at `server-context.cpp:4246-4275`):
```c
res.n_past = n_prefix; res.pos_next = tokens.pos_next(n_prefix);          // == n_prefix for text
const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);        // anticipates n_past--
const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);
if (pos_min < pos_min_thold) return res;                                   // live state reusable
// else newest checkpoint (reverse order) with cur.pos_max <= res.pos_next
//      and (cur.pos_min < pos_min_thold || cur.pos_min == 0)
// none -> n_past = 0, pos_next = 0
res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
```
Then `load_tgt(ctx, slot, PARTIAL_ONLY)` (state_seq_set_data); on failure of a task checkpoint -> GGML_ABORT,
of a slot-file checkpoint -> fall back to `reuse = {}`. Afterwards checkpoints with `pos_max > pos_next` or
`n_tokens > n_prefix` are erased (`:4277-4288`), and `seq_rm(slot, pos_next(n_past), -1)` is done later
(`:4331-4335`, server `common_memory::seq_rm` aborts on false, `common/common.cpp:1638-1643`).
- `pos_next = min(pos_next, max(pos_min+1, pos_max))`: for an SWA checkpoint (pos_min < pos_max) the token at `pos_max` is
  **re-processed** (n_past = pos_max); for a recurrent checkpoint (pos_min == pos_max) n_past = pos_max+1.
- Note: llama's iSWA `state_read(PARTIAL_ONLY)` reads only the SWA child; the base child is untouched
  (`src/llama-kv-cache-iswa.cpp:262-265` + `llama-kv-cache.cpp:2454-2456`), base trimming happens via the
  server's subsequent `seq_rm(pos_next, -1)`.

"forcing full prompt re-processing" (`server-context.cpp:4268-4271`): logged (TRC level) iff
`reuse.n_past == 0 && !reuse.ckpt` after `get_reuse` (or after a failed slot-file checkpoint load).
Then `n_past = 0`, `seq_rm(slot, 0, -1)`. This block only runs if `n_past > 0 && n_past <= n_tokens_cached`.

Verdicts:
- `checkpoint_store(max_per_seq = 8, min_interval_tokens = 512)`: **DEVIATES** from server defaults
  (32 / 8192). Fine as babe defaults, but engine_sim/G-17 fidelity tests should use 32/8192 or say why not.
  Also the server's creation points (user-message starts, `4 + n_ubatch` and `4` tokens before prompt end,
  checkpoint before decode of the batch) are not modelled in the plan; `maybe_checkpoint(pos_max)` should
  document "state of what is already in memory, called before decoding the next batch".
- Restore n_past semantics: plan's `restore_at_or_before(seq, target) -> new n_past` should return
  `min(target, max(ckpt.pos_min + 1, ckpt.pos_max))` (re-process the checkpoint's last token for SWA) to match
  the server; and the plan's atomic `state_read(partial_only)` that does `base.seq_rm(p_ckpt+1, -1)` is a
  deliberate deviation (server removes from `pos_max`, i.e. one more). Document in semantics.md.
- Detection of "full re-processing": **CONFIRMED** in principle (n_past == 0 and no checkpoint).

## 10. can-reuse condition (SWA / recurrent / attention)

From item 9: reuse the live state iff `pos_min < pos_min_thold`, `pos_min = llama_memory_seq_pos_min(mem, slot)`
(iSWA aggregate = max of children), with
`pos_eval = n_past - (has_new_tokens ? 0 : 1)` and
`pos_min_thold = max(0, n_swa_reuse > 0 ? pos_eval - n_swa_reuse + 2 : pos_eval)`.
`n_swa_reuse = (recurrent || hybrid) ? 0 : n_swa`, `n_swa = swa_full ? 0 : model n_swa` (`server-context.cpp:1474-1477`).

Equivalent forms:
- SWA (n_swa > 0): reuse iff `pos_min <= pos_eval - n_swa + 1` AND `pos_eval - n_swa + 2 > 0`.
  This matches the standard mask exactly: token at `pos_eval` sees cells with `p >= pos_eval - n_swa + 1`
  (`llama-hparams.h:576-580`: masked iff `p1 - p0 >= n_swa`).
- Clamp quirk: if `pos_eval <= n_swa - 2`, thold = 0 and `pos_min < 0` is impossible -> the live state is NOT
  reused even though pos_min == 0; only a checkpoint with `pos_min == 0` (or none -> full reprocess) is used.
- No SWA (pure attention, or swa_full): reuse iff `pos_min < pos_eval` (no check of pos_max).
- Recurrent/hybrid: pos_min is the recurrent tail pos (= pos_max) -> reuse iff `tail_pos < pos_eval`; since
  `pos_eval <= n_prefix <= tail_pos+1`, that means `n_prefix == tail_pos+1` and `has_new_tokens`. A full hit
  (no new tokens) on a recurrent state always needs a checkpoint.

Plan (10.2): `attention: pos_min <= 0 && pos_max >= n_past-1; swa: additionally seq_pos_min <= max(0, n_past - n_swa)`
(with n_past already decremented on a full hit), `recurrent/hybrid: seq_pos_max + 1 == n_past`.
Verdicts:
- SWA: **DEVIATES (off by one)**. Server condition is `pos_min <= n_past - n_swa + 1` (n_past = pos_eval).
  Plan should use `seq_pos_min <= n_past - n_swa + 1` for the logically correct rule; to reproduce the server
  exactly, also return false when `n_past - n_swa + 2 <= 0` (the clamp quirk) - decide and document. Correct
  plain rule: `seq_pos_min <= max(0, n_past - n_swa + 1)`. G-16 example (n_swa 4, n_past 9): server reuses iff
  `pos_min < 7` (plan: `<= 5`).
- Attention: plan is stricter (`pos_min <= 0` plus pos_max check) than server (`pos_min < pos_eval`) -
  acceptable, **CONFIRMED** in normal cases.
- Recurrent/hybrid: **CONFIRMED** (`seq_pos_max + 1 == n_past` with n_past after the decrement equals
  server behaviour; on a full hit it fails and a checkpoint is needed). Note hybrid uses n_swa = 0 even if
  the attention part had SWA.

## 11. n_past-- on full cache hit

`server-context.cpp:4291-4296`
```c
// [TAG_PROMPT_LOGITS]
if (n_past == slot.task->n_tokens() && n_past > 0) { n_past--; }
```
Executed AFTER cache reuse / checkpoint restore (get_reuse already used `pos_eval = pos_next - 1` when
`!has_new_tokens`). Then `slot.prompt.tokens.keep_first(n_past)`, later `seq_rm(slot, pos_next(), -1)`.
Verdict: **CONFIRMED** (plan step 1 does it first; equivalent because get_reuse uses pos_eval = n_past - 1).

## 12. slot_prompt_similarity

Default `0.1f` (`common/common.h:738`); copied into `slot_sched.slot_prompt_similarity` (`server-context.cpp:1480`;
the struct default in `server-slot-sched.h:134` is 0.0 but is overwritten). Selection
(`server-slot-sched.cpp:371-425`): only if threshold != 0; skip busy/empty slots and LoRA mismatches;
`f_sim = lcp_len / task.tokens.size()` (float), pick slot iff `f_sim > f_sim_best && f_sim > threshold`
(strict `>`; ties keep the first slot). If none: `get_free_slot_infos` (`:314-332`) = non-processing slots,
**empty slots first**, then oldest `t_last_used` (stable sort). A requested `id_slot` (mod n_slots) wins first.
Verdict: **CONFIRMED** (0.1, LCP / prompt length, else LRU). Add: strict `>`, empty slots preferred over LRU.

## 13. n_batch halving on failure

`server-context.cpp:4637-4725` (`decode(int32_t & n_batch, int32_t off)`), loop at `:3630-3652`:
- ret != 0: if `n_batch == 1 && ret == 1` -> "Context size has been exceeded."; `ret == -1` -> invalid batch;
  `ret < -1` -> compute error. For these: all processing slots get an error, are released and
  `prompt_clear()`ed, exception thrown (no retry).
- Otherwise (ret == 1 with n_batch > 1, or ret == 2 abort): `if (!try_clear_idle_slots()) n_batch /= 2;`
  then retry the same `off` with the new n_batch (integer halving).
- On success n_batch is reset to `llama_n_batch(ctx)`.
- ret == 1 comes from FAILED_PREPARE after llama's internal one-time `memory_update(true)` retry.
Verdict: **CONFIRMED** with details: halving only if clearing idle slots freed nothing; at n_batch == 1 the
error text is "Context size has been exceeded."; n_batch restored after each successful sub-batch.

## 14. Context shift (n_keep, n_discard, seq_rm + seq_add)

`server-context.cpp:3769-3825`. Trigger: slot generating and `n_tokens + 1 >= slot.n_ctx`; requires
`params.ctx_shift` (default **false**, `common/common.h:600`; auto-disabled if `!llama_memory_can_shift`, `:1455-1459`).
```c
int n_keep = params.n_keep < 0 ? task.n_tokens() : params.n_keep;   // default n_keep = 0
if (add_bos_token) n_keep += 1;
n_keep = std::min(slot.n_ctx - 4, n_keep);
const int n_left = n_tokens - n_keep;
int n_discard = params.n_discard ? params.n_discard : (n_left / 2);
n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));
slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);
```
Then tokens are compacted and `slot.prompt.clear()` is called (this **drops all checkpoints** of the slot).
The K-shift is not applied by the server; the next `llama_decode` applies it via `memory_update(false)`.
seq_add's p1 is `pos_next()` (= n_tokens), not -1.
Verdict: **CONFIRMED** (seq_rm + seq_add). Plan's `context_shift` should: take n_keep already adjusted
(or document the +BOS and `min(n_ctx-4, ·)`), default `n_discard = n_left/2`, clamp to `[0, max(0, n_left-1)]`,
invalidate checkpoints of the seq, and `init_update(fn).apply()` immediately is a babe-side choice
(llama: lazily at next decode) - fine.

## 15. n_ctx_seq / kv_size per stream and server kv_unified default

`src/llama-context.cpp:395-410`
```c
cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);              // round UP to multiple of 256
if (cparams.kv_unified) { cparams.n_ctx_seq = cparams.n_ctx; }
else {
    cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;  // floor
    cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);   // round UP
    if (n_ctx_seq == 0) throw;
    if (n_ctx != n_ctx_seq * n_seq_max) n_ctx = n_ctx_seq * n_seq_max;   // log says "rounding down" but can grow
}
```
The memory is created with `kv_size = cparams.n_ctx_seq` (e.g. `src/llama-model.cpp:3188`) and
`n_stream = unified ? 1 : n_seq_max` (`src/llama-kv-cache.cpp:85`) -> kv_size is per stream.
`LLAMA_MAX_SEQ = 256` (`src/llama-cparams.h:8`).

Server: `common_params.kv_unified = false` (`common/common.h:602`), `n_parallel = 1` (`:484`), but for the server
example `n_parallel = -1` (auto) (`common/arg.cpp:1394`), and `tools/server/server.cpp:130-135`:
`if (params.n_parallel < 0) { params.n_parallel = 4; params.kv_unified = true; }`.
So: plain `llama-server` -> 4 slots, unified KV (one stream of n_ctx cells, each slot nominally sees n_ctx).
With explicit `-np N` -> kv_unified stays false unless `-kvu`. Per-slot ctx: `n_ctx_slot() = min(n_ctx_seq,
kv_unified_per_slot if > 0, n_ctx_train)` (`server-context.cpp:5044-5052`).

Verdicts:
- `kv_size_from_n_ctx = unified ? n_ctx : n_ctx / n_seq_max`: **DEVIATES** in rounding. llama:
  `n_ctx' = pad256(n_ctx)`; unified -> `n_ctx'`; else `pad256(n_ctx' / n_seq_max)`. Plan should add a
  `pad = 256` parameter (default 256 for fidelity, 1 to keep board numbers) or document the difference.
  (G-01 a/b/c with n_ctx 4096/8192 are multiples of 256 -> unaffected unless n_seq_max makes the quotient
  non-multiple, e.g. 4096/3.)
- `memory_params.unified = false` "(check server default)": server default is **unified = true with 4 slots**
  (auto n_parallel). Library default false is fine (= llama_context_default_params `kv_unified = false`,
  `src/llama-context.cpp:4484`), but engine_sim / server-like tests should default to unified = true, n_seq_max = 4.
- `max_seq = 256`: **CONFIRMED**.

---

## Side findings outside this area (for the orchestrator to route)

1. Recurrent `seq_rm` has a NEW bounded partial rollback (`src/llama-memory-recurrent.cpp:234-259`):
   `if (0 < p0 && p0 <= cell.pos && p1 > cell.pos)`: shared cell -> false; else if `rollback = cell.pos - (p0-1)`
   is in `[1, cell.rs_max]` and no pending rollback -> `cell.pos = p0 - 1`, return true (state restored from per-token
   snapshots of the last ubatch); otherwise false. `common_context_can_seq_rm` reports `RS` when `llama_n_rs_seq(ctx) > 0`.
   The plan's "recurrent seq_rm partial -> false" rule needs re-verification by the recurrent agent.
2. `llama_kv_cache::init_batch` split (`src/llama-kv-cache.cpp:747`): `n_stream == 1 ? split_simple(n_ubatch)
   : embd_all ? split_seq(n_ubatch) : split_equal(n_ubatch, true, 0)` - plan 6.x says `split_equal(n_ubatch, true)`
   for n_stream > 1 and omits the `embd_all -> split_seq` case.
3. `get_can_shift` for kv is not "RoPE present" (item 7).
