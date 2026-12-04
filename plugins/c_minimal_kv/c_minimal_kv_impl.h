/* c_minimal_kv_impl.h: implementation of the minimal KV memory in pure C11
 * (docs/plan.md 11.4 "c_minimal_kv", PL-01).
 *
 * Written against the C ABI headers only (babe_kv_types.h, babe_kv_plugin.h):
 * no C++, no SDK, no babe_kv library. It proves that the ABI carries no C++
 * assumptions. Included by exactly one translation unit per plugin
 * (c_minimal_kv.c, and the ABI test plugins frozen_v1_0 / future_v1_1 under
 * plugins/bad/), which define the descriptor and the entry point.
 *
 * The memory: one unified stream of kv_size cells shared by all sequences
 * (a ring, like llama_kv_cache with kv_unified = true), f32 K and V rows per
 * full-attention layer, non-contiguous slots, no SWA, no K-shift, no state
 * I/O. Capabilities: ATTN_FULL | UNIFIED | SEQ_CP; optional entries
 * state_digest and check_invariants are provided, init_full and state_size
 * are not.
 *
 * Semantics follow babe::kv::memory_i: ranges [p0, p1) with p0 < 0 -> 0 and
 * p1 < 0 -> infinity; only seq_rm accepts seq == -1. A batch is split with
 * split_simple (one stream, as llama_kv_cache does for n_stream == 1), every
 * ubatch is placed in the free cells found by a ring search from the head,
 * and apply() occupies them. Every mutating call bumps a generation counter;
 * a context whose generation is stale refuses to apply (contract L1).
 */
#ifndef BABE_KV_C_MINIMAL_KV_IMPL_H
#define BABE_KV_C_MINIMAL_KV_IMPL_H

#include <babe_kv/c/babe_kv_plugin.h>
#include <babe_kv/c/babe_kv_types.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CMK_SEQ_WORDS (BABE_KV_MAX_SEQ / 64)
#define CMK_POS_EMPTY (-1)
#define CMK_POS_INF INT32_MAX

/* Copy of the host API, read only up to host->struct_size. */
static babe_kv_host_api cmk_host;

static void cmk_set_host(const babe_kv_host_api* host) {
  memset(&cmk_host, 0, sizeof(cmk_host));
  if (host != NULL && host->struct_size >= sizeof(uint32_t)) {
    size_t n = host->struct_size;
    if (n > sizeof(cmk_host)) {
      n = sizeof(cmk_host);
    }
    memcpy(&cmk_host, host, n);
    cmk_host.struct_size = (uint32_t)n;
  }
}

static int cmk_has_alloc(void) {
  return cmk_host.struct_size >= BABE_KV_HOST_API_V1_0_SIZE && cmk_host.alloc != NULL &&
         cmk_host.free != NULL;
}

static void* cmk_alloc(uint64_t bytes) {
  if (!cmk_has_alloc() || bytes == 0) {
    return NULL;
  }
  return cmk_host.alloc(cmk_host.alloc_user, bytes, 64);
}

static void cmk_free(void* p, uint64_t bytes) {
  if (p != NULL && cmk_has_alloc()) {
    cmk_host.free(cmk_host.alloc_user, p, bytes);
  }
}

static void cmk_log(int32_t level, const char* msg) {
  if (cmk_host.struct_size >= BABE_KV_SIZE_THROUGH(babe_kv_host_api, log_user) &&
      cmk_host.log != NULL) {
    cmk_host.log(cmk_host.log_user, level, msg);
  }
}

static babe_kv_status cmk_error(babe_kv_error* err, babe_kv_status code, const char* msg) {
  if (err != NULL && err->struct_size >= BABE_KV_SIZE_THROUGH(babe_kv_error, code) + 1U) {
    size_t cap = err->struct_size - offsetof(babe_kv_error, message);
    size_t n = strlen(msg);
    if (cap > sizeof(err->message)) {
      cap = sizeof(err->message);
    }
    if (n >= cap) {
      n = cap - 1U;
    }
    err->code = code;
    memcpy(err->message, msg, n);
    err->message[n] = '\0';
  }
  return code;
}

/* ------------------------------------------------------------------------
 * instance */

typedef struct cmk_cell {
  int32_t pos; /* CMK_POS_EMPTY if free */
  uint32_t n_seq;
  uint64_t seq[CMK_SEQ_WORDS];
} cmk_cell;

typedef struct cmk_layer {
  uint32_t has_kv; /* full-attention layer */
  uint32_t n_head_kv;
  uint32_t head_dim_k;
  uint32_t head_dim_v;
  float* k; /* [kv_size][n_head_kv * head_dim_k] */
  float* v; /* [kv_size][n_head_kv * head_dim_v] */
} cmk_layer;

struct babe_kv_memory {
  uint32_t n_layer;
  uint32_t kv_size;
  uint32_t n_seq_max;
  uint32_t n_ubatch;
  uint32_t n_kv_pad;
  uint32_t head;
  uint32_t used;
  uint32_t reserved;
  uint64_t generation; /* bumped by every mutating call */
  uint64_t bytes_total;
  cmk_layer* layers;
  cmk_cell* cells;
};

static uint32_t cmk_embd_k(const cmk_layer* l) {
  return l->n_head_kv * l->head_dim_k;
}
static uint32_t cmk_embd_v(const cmk_layer* l) {
  return l->n_head_kv * l->head_dim_v;
}

static int cmk_has_seq(const cmk_cell* c, babe_kv_seq_id s) {
  const uint32_t u = (uint32_t)s;
  return (c->seq[u / 64U] >> (u % 64U)) & 1U ? 1 : 0;
}

static void cmk_add_seq(cmk_cell* c, babe_kv_seq_id s) {
  const uint32_t u = (uint32_t)s;
  if (!cmk_has_seq(c, s)) {
    c->seq[u / 64U] |= UINT64_C(1) << (u % 64U);
    c->n_seq++;
  }
}

static void cmk_free_cell(babe_kv_memory* m, uint32_t i) {
  cmk_cell* c = &m->cells[i];
  if (c->pos != CMK_POS_EMPTY) {
    m->used--;
  }
  memset(c, 0, sizeof(*c));
  c->pos = CMK_POS_EMPTY;
}

/* 1 if s is a valid sequence id of this memory */
static int cmk_valid_seq(const babe_kv_memory* m, babe_kv_seq_id s) {
  return s >= 0 && (uint32_t)s < m->n_seq_max;
}

static babe_kv_status cmk_bad_seq(babe_kv_error* err, const char* op, babe_kv_seq_id s) {
  char msg[96];
  snprintf(msg, sizeof(msg), "%s: invalid sequence id %d", op, (int)s);
  return cmk_error(err, BABE_KV_E_INVALID, msg);
}

static void cmk_destroy(babe_kv_memory* m) {
  if (m == NULL) {
    return;
  }
  if (m->layers != NULL) {
    for (uint32_t il = 0; il < m->n_layer; ++il) {
      const cmk_layer* l = &m->layers[il];
      cmk_free(l->k, (uint64_t)m->kv_size * cmk_embd_k(l) * sizeof(float));
      cmk_free(l->v, (uint64_t)m->kv_size * cmk_embd_v(l) * sizeof(float));
    }
    cmk_free(m->layers, (uint64_t)m->n_layer * sizeof(cmk_layer));
  }
  cmk_free(m->cells, (uint64_t)m->kv_size * sizeof(cmk_cell));
  cmk_free(m, sizeof(*m));
}

/* ------------------------------------------------------------------------
 * spec / params checks */

static const babe_kv_layer_spec* cmk_layer_at(const babe_kv_model_spec* spec, uint32_t il) {
  /* the stride is layer_spec_size (>= the v1.0 size), not sizeof */
  const char* base = (const char*)spec->layers;
  return (const babe_kv_layer_spec*)(base + (size_t)il * spec->layer_spec_size);
}

/* 0 if supported; otherwise writes the reason to why[len] and returns 1 */
static int cmk_check(const babe_kv_model_spec* spec, const babe_kv_params* params, char* why,
                     size_t len) {
  char dummy[8];
  if (why == NULL || len == 0) {
    why = dummy;
    len = sizeof(dummy);
  }
  if (spec == NULL || params == NULL) {
    snprintf(why, len, "spec or params is NULL");
    return 1;
  }
  if (spec->struct_size < BABE_KV_MODEL_SPEC_V1_0_SIZE ||
      params->struct_size < BABE_KV_PARAMS_V1_0_SIZE ||
      spec->layer_spec_size < BABE_KV_LAYER_SPEC_V1_0_SIZE) {
    snprintf(why, len, "struct_size or layer_spec_size below the v1.0 size");
    return 1;
  }
  if (spec->n_layer == 0 || spec->layers == NULL) {
    snprintf(why, len, "the model has no layers");
    return 1;
  }
  if (spec->swa_type != BABE_KV_SWA_NONE || spec->n_pos_per_token != 1) {
    snprintf(why, len, "c_minimal_kv has no sliding window and one position per token");
    return 1;
  }
  for (uint32_t il = 0; il < spec->n_layer; ++il) {
    const babe_kv_layer_spec* l = cmk_layer_at(spec, il);
    if (l->kind != BABE_KV_LAYER_NONE && l->kind != BABE_KV_LAYER_ATTN_FULL) {
      snprintf(why, len, "layer %u: c_minimal_kv holds full-attention layers only", il);
      return 1;
    }
    if (l->kind == BABE_KV_LAYER_ATTN_FULL &&
        (l->n_head_kv == 0 || l->head_dim_k == 0 || l->head_dim_v == 0 || l->kv_reuse_from != -1)) {
      snprintf(why, len, "layer %u: empty attention shape or layer sharing", il);
      return 1;
    }
  }
  if (params->type_k != BABE_KV_DTYPE_F32 || params->type_v != BABE_KV_DTYPE_F32) {
    snprintf(why, len, "c_minimal_kv stores f32 K/V only");
    return 1;
  }
  if ((params->flags & BABE_KV_PARAM_UNIFIED) == 0U && params->n_seq_max > 1) {
    snprintf(why, len, "c_minimal_kv has one unified stream (multi-stream not supported)");
    return 1;
  }
  if ((params->flags & (BABE_KV_PARAM_V_TRANS | BABE_KV_PARAM_REQUIRE_CONTIG)) != 0U) {
    snprintf(why, len, "c_minimal_kv supports neither v_trans nor require_contiguous");
    return 1;
  }
  if (params->kv_size == 0 || params->n_seq_max == 0 || params->n_seq_max > BABE_KV_MAX_SEQ ||
      params->n_ubatch == 0) {
    snprintf(why, len, "kv_size, n_seq_max or n_ubatch out of range");
    return 1;
  }
  return 0;
}

static int32_t cmk_supports(const babe_kv_model_spec* spec, const babe_kv_params* params, char* why,
                            uint32_t why_len) {
  return cmk_check(spec, params, why, why_len) == 0 ? 1 : 0;
}

static babe_kv_status cmk_create(const babe_kv_model_spec* spec, const babe_kv_params* params,
                                 babe_kv_memory** out, babe_kv_error* err) {
  char why[200];
  if (out == NULL) {
    return cmk_error(err, BABE_KV_E_INVALID, "out is NULL");
  }
  *out = NULL;
  if (cmk_check(spec, params, why, sizeof(why)) != 0) {
    return cmk_error(err, BABE_KV_E_UNSUPPORTED, why);
  }
  if (!cmk_has_alloc()) {
    return cmk_error(err, BABE_KV_E_ABI, "the host provides no allocator");
  }
  babe_kv_memory* m = (babe_kv_memory*)cmk_alloc(sizeof(babe_kv_memory));
  if (m == NULL) {
    return cmk_error(err, BABE_KV_E_OOM, "out of memory (instance)");
  }
  m->n_layer = spec->n_layer;
  m->kv_size = params->kv_size;
  m->n_seq_max = params->n_seq_max;
  m->n_ubatch = params->n_ubatch;
  m->n_kv_pad = params->n_kv_pad == 0 ? 1U : params->n_kv_pad;
  m->layers = (cmk_layer*)cmk_alloc((uint64_t)m->n_layer * sizeof(cmk_layer));
  m->cells = (cmk_cell*)cmk_alloc((uint64_t)m->kv_size * sizeof(cmk_cell));
  if (m->layers == NULL || m->cells == NULL) {
    cmk_destroy(m);
    return cmk_error(err, BABE_KV_E_OOM, "out of memory (cells)");
  }
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    m->cells[i].pos = CMK_POS_EMPTY;
  }
  for (uint32_t il = 0; il < m->n_layer; ++il) {
    const babe_kv_layer_spec* ls = cmk_layer_at(spec, il);
    cmk_layer* l = &m->layers[il];
    if (ls->kind != BABE_KV_LAYER_ATTN_FULL) {
      continue;
    }
    l->has_kv = 1;
    l->n_head_kv = ls->n_head_kv;
    l->head_dim_k = ls->head_dim_k;
    l->head_dim_v = ls->head_dim_v;
    const uint64_t kb = (uint64_t)m->kv_size * cmk_embd_k(l) * sizeof(float);
    const uint64_t vb = (uint64_t)m->kv_size * cmk_embd_v(l) * sizeof(float);
    l->k = (float*)cmk_alloc(kb);
    l->v = (float*)cmk_alloc(vb);
    if (l->k == NULL || l->v == NULL) {
      cmk_destroy(m);
      return cmk_error(err, BABE_KV_E_OOM, "out of memory (K/V tensors)");
    }
    m->bytes_total += kb + vb;
  }
  cmk_log(BABE_KV_LOG_DEBUG, "c_minimal_kv: instance created");
  *out = m;
  return BABE_KV_OK;
}

/* ------------------------------------------------------------------------
 * contexts */

struct babe_kv_mctx {
  babe_kv_memory* m;
  int32_t status;      /* BABE_KV_MS_* */
  uint32_t n_ub;       /* ubatches */
  uint32_t cap_ub;     /* allocated entries of ubs / slot_off */
  uint32_t i_ub;       /* current ubatch */
  uint32_t applied;    /* current ubatch applied */
  uint32_t n_kv;       /* visible cells after apply */
  uint32_t n_slots;    /* allocated entries of slots */
  uint32_t max_tokens; /* entries of tok_idx */
  uint64_t generation; /* memory generation the context is valid for */
  babe_kv_ubatch* ubs; /* [cap_ub]; the arrays live in the host's arena */
  uint32_t* slot_off;  /* [cap_ub + 1]: offset of each ubatch in slots */
  uint32_t* slots;     /* [n_slots]: target cells of all tokens */
  uint32_t* tok_idx;   /* 0, 1, ..., max_tokens - 1 */
};

static void cmk_mctx_destroy(babe_kv_mctx* c) {
  if (c == NULL) {
    return;
  }
  cmk_free(c->ubs, (uint64_t)c->cap_ub * sizeof(babe_kv_ubatch));
  cmk_free(c->slot_off, ((uint64_t)c->cap_ub + 1U) * sizeof(uint32_t));
  cmk_free(c->slots, (uint64_t)c->n_slots * sizeof(uint32_t));
  cmk_free(c->tok_idx, (uint64_t)c->max_tokens * sizeof(uint32_t));
  cmk_free(c, sizeof(*c));
}

/* Appends a ubatch (doubling the arrays). 0 on success. */
static int cmk_push_ubatch(babe_kv_mctx* c, const babe_kv_ubatch* u) {
  if (c->n_ub == c->cap_ub) {
    const uint32_t cap = c->cap_ub == 0 ? 4U : c->cap_ub * 2U;
    babe_kv_ubatch* ubs = (babe_kv_ubatch*)cmk_alloc((uint64_t)cap * sizeof(babe_kv_ubatch));
    uint32_t* off = (uint32_t*)cmk_alloc(((uint64_t)cap + 1U) * sizeof(uint32_t));
    if (ubs == NULL || off == NULL) {
      cmk_free(ubs, (uint64_t)cap * sizeof(babe_kv_ubatch));
      cmk_free(off, ((uint64_t)cap + 1U) * sizeof(uint32_t));
      return 1;
    }
    if (c->n_ub > 0) {
      memcpy(ubs, c->ubs, (size_t)c->n_ub * sizeof(babe_kv_ubatch));
    }
    cmk_free(c->ubs, (uint64_t)c->cap_ub * sizeof(babe_kv_ubatch));
    cmk_free(c->slot_off, ((uint64_t)c->cap_ub + 1U) * sizeof(uint32_t));
    c->ubs = ubs;
    c->slot_off = off;
    c->cap_ub = cap;
  }
  c->ubs[c->n_ub++] = *u;
  return 0;
}

static int cmk_layer_ok(const babe_kv_memory* m, int32_t il) {
  return il >= 0 && (uint32_t)il < m->n_layer && m->layers[il].has_kv;
}

/* the context may hand out views of its applied ubatch */
static int cmk_ready(const babe_kv_mctx* c) {
  return c != NULL && c->status == BABE_KV_MS_SUCCESS && c->applied &&
         c->generation == c->m->generation;
}

static const babe_kv_ubatch* cmk_cur(const babe_kv_mctx* c) {
  return &c->ubs[c->i_ub];
}

static babe_kv_status cmk_init_batch(babe_kv_memory* m, const babe_kv_splitter* sp,
                                     uint32_t n_ubatch, uint32_t embd_all, babe_kv_mctx** out,
                                     babe_kv_error* err) {
  (void)embd_all; /* one stream: split_simple either way */
  if (out == NULL) {
    return cmk_error(err, BABE_KV_E_INVALID, "out is NULL");
  }
  *out = NULL;
  if (n_ubatch == 0 || n_ubatch > m->n_ubatch) {
    return cmk_error(err, BABE_KV_E_INVALID, "init_batch: n_ubatch is 0 or above params.n_ubatch");
  }
  if (sp == NULL || sp->struct_size < BABE_KV_SPLITTER_V1_0_SIZE || sp->split_reset == NULL ||
      sp->split_simple == NULL) {
    return cmk_error(err, BABE_KV_E_ABI, "init_batch: splitter too small or incomplete");
  }
  babe_kv_mctx* c = (babe_kv_mctx*)cmk_alloc(sizeof(babe_kv_mctx));
  if (c == NULL) {
    return cmk_error(err, BABE_KV_E_OOM, "out of memory (context)");
  }
  c->m = m;
  c->status = BABE_KV_MS_SUCCESS;
  c->generation = m->generation;
  sp->split_reset(sp->self);
  uint32_t n_tokens = 0;
  for (;;) {
    babe_kv_ubatch u;
    memset(&u, 0, sizeof(u));
    u.struct_size = (uint32_t)sizeof(u);
    const int32_t rc = sp->split_simple(sp->self, n_ubatch, &u);
    if (rc < 0) {
      cmk_mctx_destroy(c);
      return cmk_error(err, rc, "init_batch: the host splitter failed");
    }
    if (rc == 0 || u.n_tokens == 0) {
      break;
    }
    if (u.struct_size < BABE_KV_UBATCH_V1_0_SIZE || u.pos == NULL || u.seq_id == NULL ||
        u.n_seq_id == NULL || cmk_push_ubatch(c, &u) != 0) {
      cmk_mctx_destroy(c);
      return cmk_error(err, BABE_KV_E_INTERNAL, "init_batch: bad ubatch or out of memory");
    }
    if (u.n_tokens > c->max_tokens) {
      c->max_tokens = u.n_tokens;
    }
    n_tokens += u.n_tokens;
  }
  c->n_slots = n_tokens;
  if (n_tokens > 0) {
    c->slots = (uint32_t*)cmk_alloc((uint64_t)n_tokens * sizeof(uint32_t));
    c->tok_idx = (uint32_t*)cmk_alloc((uint64_t)c->max_tokens * sizeof(uint32_t));
    if (c->slots == NULL || c->tok_idx == NULL) {
      cmk_mctx_destroy(c);
      return cmk_error(err, BABE_KV_E_OOM, "out of memory (slots)");
    }
    for (uint32_t i = 0; i < c->max_tokens; ++i) {
      c->tok_idx[i] = i;
    }
  }
  /* Simulate the placement of every ubatch without changing the memory: a
   * ring search for free cells from the head. A free cell is never handed
   * out twice; cells of earlier ubatches count as occupied. */
  uint32_t free_cells = m->kv_size - m->used;
  uint32_t head = m->head;
  uint32_t k = 0;
  for (uint32_t ib = 0; ib < c->n_ub; ++ib) {
    const babe_kv_ubatch* u = &c->ubs[ib];
    c->slot_off[ib] = k;
    if (u->n_tokens > free_cells) {
      cmk_mctx_destroy(c);
      return cmk_error(err, BABE_KV_E_NO_SLOT, "init_batch: failed to find a memory slot");
    }
    for (uint32_t t = 0; t < u->n_tokens; ++t) {
      for (;;) {
        int taken = m->cells[head].pos != CMK_POS_EMPTY;
        for (uint32_t j = 0; j < k && !taken; ++j) {
          taken = c->slots[j] == head;
        }
        if (!taken) {
          break;
        }
        head = (head + 1U) % m->kv_size;
      }
      c->slots[k++] = head;
      head = (head + 1U) % m->kv_size;
    }
    free_cells -= u->n_tokens;
  }
  if (c->n_ub > 0) {
    c->slot_off[c->n_ub] = k;
  }
  *out = c;
  return BABE_KV_OK;
}

static int32_t cmk_status(const babe_kv_mctx* c) {
  return c->status;
}

static babe_kv_status cmk_apply(babe_kv_mctx* c, babe_kv_error* err) {
  babe_kv_memory* m = c->m;
  if (c->status != BABE_KV_MS_SUCCESS || c->n_ub == 0) {
    return cmk_error(err, BABE_KV_E_INVALID, "apply: nothing to apply");
  }
  if (c->generation != m->generation || c->applied) {
    return cmk_error(err, BABE_KV_E_INVALID, "apply: stale context or ubatch already applied");
  }
  const babe_kv_ubatch* u = cmk_cur(c);
  const uint32_t* slots = c->slots + c->slot_off[c->i_ub];
  for (uint32_t t = 0; t < u->n_tokens; ++t) {
    cmk_cell* cell = &m->cells[slots[t]];
    if (cell->pos != CMK_POS_EMPTY) {
      return cmk_error(err, BABE_KV_E_INTERNAL, "apply: target cell is occupied");
    }
  }
  for (uint32_t t = 0; t < u->n_tokens; ++t) {
    cmk_cell* cell = &m->cells[slots[t]];
    cell->pos = u->pos[t];
    for (int32_t j = 0; j < u->n_seq_id[t]; ++j) {
      cmk_add_seq(cell, u->seq_id[t][j]);
    }
    m->used++;
  }
  if (u->n_tokens > 0) {
    m->head = (slots[u->n_tokens - 1U] + 1U) % m->kv_size;
  }
  /* visible cells: up to the last occupied one, padded to n_kv_pad */
  uint32_t n_kv = 0;
  for (uint32_t i = m->kv_size; i > 0; --i) {
    if (m->cells[i - 1U].pos != CMK_POS_EMPTY) {
      n_kv = i;
      break;
    }
  }
  n_kv = ((n_kv + m->n_kv_pad - 1U) / m->n_kv_pad) * m->n_kv_pad;
  c->n_kv = n_kv < m->kv_size ? n_kv : m->kv_size;
  m->generation++;
  c->generation = m->generation;
  c->applied = 1;
  return BABE_KV_OK;
}

static int32_t cmk_next(babe_kv_mctx* c) {
  if (c->status != BABE_KV_MS_SUCCESS || c->i_ub + 1U >= c->n_ub) {
    return 0;
  }
  c->i_ub++;
  c->applied = 0;
  return 1;
}

static int32_t cmk_ubatch_index(const babe_kv_mctx* c) {
  return c->status == BABE_KV_MS_SUCCESS && c->n_ub > 0 ? (int32_t)c->i_ub : -1;
}

static uint32_t cmk_has_attn_layer(const babe_kv_mctx* c, int32_t il) {
  return cmk_layer_ok(c->m, il) ? 1U : 0U;
}

static uint32_t cmk_n_stream(const babe_kv_mctx* c) {
  (void)c;
  return 1;
}

static babe_kv_status cmk_stream_tokens(const babe_kv_mctx* c, uint32_t s, const uint32_t** idx,
                                        uint32_t* n) {
  if (s != 0 || idx == NULL || n == NULL || c->n_ub == 0) {
    return BABE_KV_E_INVALID;
  }
  *idx = c->tok_idx;
  *n = cmk_cur(c)->n_tokens;
  return BABE_KV_OK;
}

static babe_kv_status cmk_slot_indices(const babe_kv_mctx* c, uint32_t s, const uint32_t** idx,
                                       uint32_t* n) {
  if (s != 0 || idx == NULL || n == NULL || c->n_ub == 0) {
    return BABE_KV_E_INVALID;
  }
  *idx = c->slots + c->slot_off[c->i_ub];
  *n = cmk_cur(c)->n_tokens;
  return BABE_KV_OK;
}

static uint32_t cmk_get_n_kv(const babe_kv_mctx* c, int32_t il) {
  return cmk_ready(c) && cmk_layer_ok(c->m, il) ? c->n_kv : 0U;
}

static babe_kv_status cmk_cpy_kv(babe_kv_mctx* c, int32_t il, uint32_t which,
                                 const babe_kv_tensor_view* src) {
  if (!cmk_ready(c) || !cmk_layer_ok(c->m, il) || which > BABE_KV_WHICH_V || src == NULL ||
      src->struct_size < BABE_KV_TENSOR_VIEW_V1_0_SIZE || src->buffer_kind != 0 ||
      src->data == NULL || src->dtype != BABE_KV_DTYPE_F32) {
    return BABE_KV_E_INVALID;
  }
  const babe_kv_memory* m = c->m;
  const cmk_layer* l = &m->layers[il];
  const uint32_t n_embd = which == BABE_KV_WHICH_K ? cmk_embd_k(l) : cmk_embd_v(l);
  const uint32_t head_dim = which == BABE_KV_WHICH_K ? l->head_dim_k : l->head_dim_v;
  const babe_kv_ubatch* u = cmk_cur(c);
  uint64_t tok_stride = 0;
  if (src->ne[0] == (int64_t)n_embd && src->ne[1] == (int64_t)u->n_tokens && src->ne[2] == 1 &&
      src->ne[3] == 1 && src->nb[0] == sizeof(float)) {
    tok_stride = src->nb[1];
  } else if (src->ne[0] == (int64_t)head_dim && src->ne[1] == (int64_t)l->n_head_kv &&
             src->ne[2] == (int64_t)u->n_tokens && src->ne[3] == 1 && src->nb[0] == sizeof(float) &&
             src->nb[1] == (uint64_t)head_dim * sizeof(float)) {
    tok_stride = src->nb[2];
  } else {
    return BABE_KV_E_INVALID;
  }
  float* dst = which == BABE_KV_WHICH_K ? l->k : l->v;
  const uint32_t* slots = c->slots + c->slot_off[c->i_ub];
  for (uint32_t t = 0; t < u->n_tokens; ++t) {
    const char* row = (const char*)src->data + (size_t)t * tok_stride;
    memcpy(dst + (size_t)slots[t] * n_embd, row, (size_t)n_embd * sizeof(float));
  }
  return BABE_KV_OK;
}

static babe_kv_status cmk_get_kv(const babe_kv_mctx* c, int32_t il, uint32_t which, uint32_t s,
                                 babe_kv_tensor_view* out) {
  if (!cmk_ready(c) || !cmk_layer_ok(c->m, il) || which > BABE_KV_WHICH_V || s != 0 ||
      out == NULL || out->struct_size < sizeof(uint32_t)) {
    return BABE_KV_E_INVALID;
  }
  const cmk_layer* l = &c->m->layers[il];
  const uint32_t n_embd = which == BABE_KV_WHICH_K ? cmk_embd_k(l) : cmk_embd_v(l);
  const uint32_t head_dim = which == BABE_KV_WHICH_K ? l->head_dim_k : l->head_dim_v;
  babe_kv_tensor_view v;
  memset(&v, 0, sizeof(v));
  v.dtype = BABE_KV_DTYPE_F32;
  v.buffer_kind = 0;
  v.data = which == BABE_KV_WHICH_K ? l->k : l->v;
  v.ne[0] = head_dim;
  v.ne[1] = l->n_head_kv;
  v.ne[2] = c->n_kv;
  v.ne[3] = 1;
  v.nb[0] = sizeof(float);
  v.nb[1] = (uint64_t)head_dim * sizeof(float);
  v.nb[2] = (uint64_t)n_embd * sizeof(float);
  v.nb[3] = v.nb[2] * c->n_kv;
  /* out-parameter rule: at most min(caller, own) bytes */
  size_t n = out->struct_size;
  if (n > sizeof(v)) {
    n = sizeof(v);
  }
  v.struct_size = (uint32_t)n;
  memcpy(out, &v, n);
  return BABE_KV_OK;
}

static babe_kv_status cmk_set_input_kq_mask(const babe_kv_mctx* c, int32_t il, uint32_t s,
                                            float* dst, uint64_t row_stride, uint32_t flags) {
  if (!cmk_ready(c) || !cmk_layer_ok(c->m, il) || s != 0 || dst == NULL || row_stride < c->n_kv) {
    return BABE_KV_E_INVALID;
  }
  const babe_kv_memory* m = c->m;
  const babe_kv_ubatch* u = cmk_cur(c);
  const int causal = (flags & BABE_KV_MASK_CAUSAL) != 0U;
  const int alibi = (flags & BABE_KV_MASK_ALIBI) != 0U;
  for (uint32_t r = 0; r < u->n_tokens; ++r) {
    const babe_kv_pos p = u->pos[r];
    const babe_kv_seq_id seq = u->seq_id[r][0]; /* the first sequence decides */
    float* row = dst + (size_t)r * row_stride;
    for (uint32_t j = 0; j < c->n_kv; ++j) {
      const cmk_cell* cell = &m->cells[j];
      const int visible =
          cell->pos != CMK_POS_EMPTY && cmk_has_seq(cell, seq) && (!causal || cell->pos <= p);
      if (!visible) {
        row[j] = -INFINITY;
      } else if (alibi) {
        const int64_t d = (int64_t)p - (int64_t)cell->pos;
        row[j] = -(float)(d < 0 ? -d : d);
      } else {
        row[j] = 0.0f;
      }
    }
  }
  return BABE_KV_OK;
}

/* ------------------------------------------------------------------------
 * memory operations */

static babe_kv_status cmk_clear(babe_kv_memory* m, uint32_t data, babe_kv_error* err) {
  (void)err;
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    cmk_free_cell(m, i);
  }
  m->head = 0;
  m->used = 0;
  if (data) {
    for (uint32_t il = 0; il < m->n_layer; ++il) {
      const cmk_layer* l = &m->layers[il];
      if (l->has_kv) {
        memset(l->k, 0, (size_t)m->kv_size * cmk_embd_k(l) * sizeof(float));
        memset(l->v, 0, (size_t)m->kv_size * cmk_embd_v(l) * sizeof(float));
      }
    }
  }
  m->generation++;
  return BABE_KV_OK;
}

static babe_kv_status cmk_can_seq_rm(const babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0,
                                     babe_kv_pos p1) {
  (void)p0;
  (void)p1;
  /* a KV cache can always remove; only the id is checked */
  return seq == -1 || cmk_valid_seq(m, seq) ? BABE_KV_OK : BABE_KV_E_INVALID;
}

static void cmk_range(babe_kv_pos* p0, babe_kv_pos* p1) {
  if (*p0 < 0) {
    *p0 = 0;
  }
  if (*p1 < 0) {
    *p1 = CMK_POS_INF;
  }
}

/* moves the head back to the first freed cell (llama_kv_cache::seq_rm) */
static void cmk_head_back(babe_kv_memory* m, uint32_t first_freed) {
  if (first_freed < m->kv_size && first_freed < m->head) {
    m->head = first_freed;
  }
}

static babe_kv_status cmk_seq_rm(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_pos p0,
                                 babe_kv_pos p1, babe_kv_error* err) {
  if (seq != -1 && !cmk_valid_seq(m, seq)) {
    return cmk_bad_seq(err, "seq_rm", seq);
  }
  cmk_range(&p0, &p1);
  uint32_t first_freed = m->kv_size;
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    cmk_cell* c = &m->cells[i];
    if (c->pos == CMK_POS_EMPTY || c->pos < p0 || c->pos >= p1) {
      continue;
    }
    if (seq == -1) {
      cmk_free_cell(m, i);
    } else if (cmk_has_seq(c, seq)) {
      const uint32_t u = (uint32_t)seq;
      c->seq[u / 64U] &= ~(UINT64_C(1) << (u % 64U));
      c->n_seq--;
      if (c->n_seq == 0) {
        cmk_free_cell(m, i);
      }
    }
    if (m->cells[i].pos == CMK_POS_EMPTY && first_freed == m->kv_size) {
      first_freed = i;
    }
  }
  cmk_head_back(m, first_freed);
  m->generation++;
  return BABE_KV_OK;
}

static babe_kv_status cmk_seq_cp(babe_kv_memory* m, babe_kv_seq_id src, babe_kv_seq_id dst,
                                 babe_kv_pos p0, babe_kv_pos p1, babe_kv_error* err) {
  if (!cmk_valid_seq(m, src)) {
    return cmk_bad_seq(err, "seq_cp", src);
  }
  if (!cmk_valid_seq(m, dst)) {
    return cmk_bad_seq(err, "seq_cp", dst);
  }
  if (src == dst) {
    return BABE_KV_OK;
  }
  /* like the built-in kv: dst first loses its positions in the range (an
   * implicit seq_rm, docs/semantics.md), then shares the cells of src */
  const babe_kv_status st = cmk_seq_rm(m, dst, p0, p1, err);
  if (st != BABE_KV_OK) {
    return st;
  }
  cmk_range(&p0, &p1);
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    cmk_cell* c = &m->cells[i];
    if (c->pos != CMK_POS_EMPTY && c->pos >= p0 && c->pos < p1 && cmk_has_seq(c, src)) {
      cmk_add_seq(c, dst);
    }
  }
  m->generation++;
  return BABE_KV_OK;
}

static babe_kv_status cmk_seq_keep(babe_kv_memory* m, babe_kv_seq_id seq, babe_kv_error* err) {
  if (!cmk_valid_seq(m, seq)) {
    return cmk_bad_seq(err, "seq_keep", seq);
  }
  uint32_t first_freed = m->kv_size;
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    cmk_cell* c = &m->cells[i];
    if (c->pos == CMK_POS_EMPTY) {
      continue;
    }
    if (!cmk_has_seq(c, seq)) {
      cmk_free_cell(m, i);
      if (first_freed == m->kv_size) {
        first_freed = i;
      }
    } else {
      memset(c->seq, 0, sizeof(c->seq));
      c->n_seq = 0;
      cmk_add_seq(c, seq);
    }
  }
  cmk_head_back(m, first_freed);
  m->generation++;
  return BABE_KV_OK;
}

static babe_kv_status cmk_seq_pos_range(const babe_kv_memory* m, babe_kv_seq_id seq,
                                        babe_kv_pos* pmin, babe_kv_pos* pmax) {
  if (!cmk_valid_seq(m, seq) || pmin == NULL || pmax == NULL) {
    return BABE_KV_E_INVALID;
  }
  babe_kv_pos lo = -1;
  babe_kv_pos hi = -1;
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    const cmk_cell* c = &m->cells[i];
    if (c->pos == CMK_POS_EMPTY || !cmk_has_seq(c, seq)) {
      continue;
    }
    if (lo == -1 || c->pos < lo) {
      lo = c->pos;
    }
    if (c->pos > hi) {
      hi = c->pos;
    }
  }
  *pmin = lo;
  *pmax = hi;
  return BABE_KV_OK;
}

static babe_kv_status cmk_get_info(const babe_kv_memory* m, uint32_t* n_stream,
                                   uint64_t* bytes_total, uint32_t* cells_used) {
  if (n_stream != NULL) {
    *n_stream = 1;
  }
  if (bytes_total != NULL) {
    *bytes_total = m->bytes_total;
  }
  if (cells_used != NULL) {
    *cells_used = m->used;
  }
  return BABE_KV_OK;
}

static uint64_t cmk_fnv(uint64_t h, const void* p, size_t n) {
  const unsigned char* b = (const unsigned char*)p;
  for (size_t i = 0; i < n; ++i) {
    h = (h ^ b[i]) * UINT64_C(0x100000001B3);
  }
  return h;
}

/* hash over head, cells and every K/V byte */
static babe_kv_status cmk_state_digest(const babe_kv_memory* m, uint64_t* out) {
  if (out == NULL) {
    return BABE_KV_E_INVALID;
  }
  uint64_t h = UINT64_C(0xCBF29CE484222325);
  h = cmk_fnv(h, &m->head, sizeof(m->head));
  h = cmk_fnv(h, &m->used, sizeof(m->used));
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    const cmk_cell* c = &m->cells[i];
    h = cmk_fnv(h, &c->pos, sizeof(c->pos));
    h = cmk_fnv(h, c->seq, sizeof(c->seq));
  }
  for (uint32_t il = 0; il < m->n_layer; ++il) {
    const cmk_layer* l = &m->layers[il];
    if (l->has_kv) {
      h = cmk_fnv(h, l->k, (size_t)m->kv_size * cmk_embd_k(l) * sizeof(float));
      h = cmk_fnv(h, l->v, (size_t)m->kv_size * cmk_embd_v(l) * sizeof(float));
    }
  }
  *out = h;
  return BABE_KV_OK;
}

static babe_kv_status cmk_check_invariants(const babe_kv_memory* m, babe_kv_error* err) {
  char msg[128];
  uint32_t used = 0;
  if (m->head >= m->kv_size) {
    return cmk_error(err, BABE_KV_E_INTERNAL, "head out of range");
  }
  for (uint32_t i = 0; i < m->kv_size; ++i) {
    const cmk_cell* c = &m->cells[i];
    uint32_t bits = 0;
    for (uint32_t w = 0; w < CMK_SEQ_WORDS; ++w) {
      for (uint64_t x = c->seq[w]; x != 0; x &= x - 1U) {
        ++bits;
      }
    }
    if (bits != c->n_seq) {
      snprintf(msg, sizeof(msg), "cell %u: n_seq %u but %u sequence bits", i, c->n_seq, bits);
      return cmk_error(err, BABE_KV_E_INTERNAL, msg);
    }
    if ((c->pos == CMK_POS_EMPTY) != (bits == 0)) {
      snprintf(msg, sizeof(msg), "cell %u: position %d with %u sequences", i, (int)c->pos, bits);
      return cmk_error(err, BABE_KV_E_INTERNAL, msg);
    }
    if (c->pos < CMK_POS_EMPTY) {
      snprintf(msg, sizeof(msg), "cell %u: negative position %d", i, (int)c->pos);
      return cmk_error(err, BABE_KV_E_INTERNAL, msg);
    }
    used += c->pos != CMK_POS_EMPTY ? 1U : 0U;
  }
  if (used != m->used) {
    snprintf(msg, sizeof(msg), "used is %u but %u cells are occupied", m->used, used);
    return cmk_error(err, BABE_KV_E_INTERNAL, msg);
  }
  /* a sequence holds each position at most once (small caches only) */
  if (m->kv_size <= 1024U) {
    for (uint32_t i = 0; i < m->kv_size; ++i) {
      const cmk_cell* a = &m->cells[i];
      for (uint32_t j = i + 1U; a->pos != CMK_POS_EMPTY && j < m->kv_size; ++j) {
        const cmk_cell* b = &m->cells[j];
        if (b->pos != a->pos) {
          continue;
        }
        for (uint32_t w = 0; w < CMK_SEQ_WORDS; ++w) {
          if ((a->seq[w] & b->seq[w]) != 0U) {
            snprintf(msg, sizeof(msg), "cells %u and %u hold position %d of one sequence", i, j,
                     (int)a->pos);
            return cmk_error(err, BABE_KV_E_INTERNAL, msg);
          }
        }
      }
    }
  }
  return BABE_KV_OK;
}

/* ------------------------------------------------------------------------
 * vtables */

static const babe_kv_memory_vtbl cmk_memory_vtbl = {
    .struct_size = (uint32_t)sizeof(babe_kv_memory_vtbl),
    .destroy = cmk_destroy,
    .init_batch = cmk_init_batch,
    .clear = cmk_clear,
    .can_seq_rm = cmk_can_seq_rm,
    .seq_rm = cmk_seq_rm,
    .seq_keep = cmk_seq_keep,
    .seq_pos_range = cmk_seq_pos_range,
    .get_info = cmk_get_info,
    .seq_cp = cmk_seq_cp, /* BABE_KV_CAP_SEQ_CP */
    .state_digest = cmk_state_digest,
    .check_invariants = cmk_check_invariants,
};

static const babe_kv_mctx_vtbl cmk_mctx_vtbl = {
    .struct_size = (uint32_t)sizeof(babe_kv_mctx_vtbl),
    .destroy = cmk_mctx_destroy,
    .status = cmk_status,
    .apply = cmk_apply,
    .next = cmk_next,
    .ubatch_index = cmk_ubatch_index,
    .has_attn_layer = cmk_has_attn_layer,
    .n_stream = cmk_n_stream,
    .stream_tokens = cmk_stream_tokens,
    .slot_indices = cmk_slot_indices,
    .get_n_kv = cmk_get_n_kv,
    .cpy_kv = cmk_cpy_kv,
    .get_kv = cmk_get_kv,
    .set_input_kq_mask = cmk_set_input_kq_mask,
};

#define CMK_CAPS (BABE_KV_CAP_ATTN_FULL | BABE_KV_CAP_UNIFIED | BABE_KV_CAP_SEQ_CP)

#endif /* BABE_KV_C_MINIMAL_KV_IMPL_H */
