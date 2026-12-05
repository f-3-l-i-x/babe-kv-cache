/* C host example: the host C facade (babe_kv/c/babe_kv_host.h) from plain
 * C11, linked against libbabe_kv_host.so (babe_kv::babe_kv_host), which
 * exports only the facade.
 *
 * For each of the four built-in memories (kv, kv_iswa, recurrent, hybrid)
 * the registry selects the implementation from the model description; the
 * example creates it, decodes two sequences, removes the end of one where
 * the memory allows it, saves the whole memory into a byte buffer with the
 * host envelope, clears it and loads it again (saving it once more must
 * give the same bytes).
 *
 * Built by the babe_kv build (BABE_KV_BUILD_EXAMPLES) and against an
 * installed package (examples/CMakeLists.txt). With
 * BABE_KV_EXAMPLE_EXPECTED_VERSION defined (the CMake package version) the
 * example also checks that the library it runs with has that version.
 * Exit code 0 on success. */
#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/c/babe_kv_types.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
#error "C11 required"
#endif

/* ------------------------------------------------------------------------
 * a growing byte buffer behind babe_kv_io */
typedef struct byte_buffer {
  unsigned char* data;
  uint64_t size;
  uint64_t capacity;
  uint64_t read_pos;
} byte_buffer;

static babe_kv_status buffer_write(void* user, const void* src, uint64_t n) {
  byte_buffer* b = (byte_buffer*)user;
  if (b->size + n > b->capacity) {
    uint64_t cap = b->capacity != 0 ? b->capacity : 4096;
    while (cap < b->size + n) {
      cap *= 2;
    }
    unsigned char* p = (unsigned char*)realloc(b->data, (size_t)cap);
    if (p == NULL) {
      return BABE_KV_E_IO;
    }
    b->data = p;
    b->capacity = cap;
  }
  memcpy(b->data + b->size, src, (size_t)n);
  b->size += n;
  return BABE_KV_OK;
}

static babe_kv_status buffer_read(void* user, void* dst, uint64_t n) {
  byte_buffer* b = (byte_buffer*)user;
  if (b->read_pos + n > b->size) {
    return BABE_KV_E_IO;
  }
  memcpy(dst, b->data + b->read_pos, (size_t)n);
  b->read_pos += n;
  return BABE_KV_OK;
}

/* ------------------------------------------------------------------------
 * model descriptions */
enum {
  max_layers = 4
};

typedef struct model {
  const char* title;
  babe_kv_layer_spec layers[max_layers];
  babe_kv_model_spec spec;
} model;

static babe_kv_layer_spec attention_layer(uint32_t kind) {
  babe_kv_layer_spec l;
  memset(&l, 0, sizeof(l));
  l.struct_size = (uint32_t)sizeof(l);
  l.kind = kind;
  l.n_head_kv = 2;
  l.head_dim_k = 8;
  l.head_dim_v = 8;
  l.kv_reuse_from = -1;
  return l;
}

static babe_kv_layer_spec recurrent_layer(void) {
  babe_kv_layer_spec l;
  memset(&l, 0, sizeof(l));
  l.struct_size = (uint32_t)sizeof(l);
  l.kind = BABE_KV_LAYER_RECURRENT;
  l.n_embd_r = 12; /* conv state per sequence (f32 elements) */
  l.n_embd_s = 32; /* SSM state per sequence */
  l.kv_reuse_from = -1;
  return l;
}

/* kinds: up to max_layers BABE_KV_LAYER_* values */
static void make_model(model* m, const char* title, const uint32_t* kinds, uint32_t n_layer,
                       uint32_t n_swa) {
  memset(m, 0, sizeof(*m));
  m->title = title;
  for (uint32_t i = 0; i < n_layer; ++i) {
    m->layers[i] =
        kinds[i] == BABE_KV_LAYER_RECURRENT ? recurrent_layer() : attention_layer(kinds[i]);
  }
  m->spec.struct_size = (uint32_t)sizeof(m->spec);
  m->spec.arch = "";
  m->spec.n_layer = n_layer;
  m->spec.layer_spec_size = (uint32_t)sizeof(babe_kv_layer_spec);
  m->spec.layers = m->layers;
  m->spec.swa_type = n_swa != 0 ? BABE_KV_SWA_STANDARD : BABE_KV_SWA_NONE;
  m->spec.n_swa = n_swa;
  m->spec.n_pos_per_token = 1;
  m->spec.flags = BABE_KV_MODEL_CAUSAL;
}

/* ------------------------------------------------------------------------
 * one memory through the facade */
#define CHECK(cond)                                                                             \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      fprintf(stderr, "%s: line %d: %s failed (%s)\n", m->title, __LINE__, #cond, err.message); \
      goto done;                                                                                \
    }                                                                                           \
  } while (0)

static int run_model(const babe_kv_registry* reg, const model* m) {
  int ok = 0;
  babe_kv_error err;
  memset(&err, 0, sizeof(err));
  err.struct_size = (uint32_t)sizeof(err);
  babe_kv_handle* h = NULL;
  babe_kv_decode* d = NULL;
  byte_buffer buf;
  memset(&buf, 0, sizeof(buf));
  byte_buffer again;
  memset(&again, 0, sizeof(again));

  babe_kv_params params;
  memset(&params, 0, sizeof(params));
  params.struct_size = (uint32_t)sizeof(params);
  params.kv_size = 64; /* cells per stream */
  params.n_seq_max = 2;
  params.n_ubatch = 32;
  params.type_k = BABE_KV_DTYPE_F16;
  params.type_v = BABE_KV_DTYPE_F16;
  params.n_kv_pad = 1;
  params.option_size = BABE_KV_OPTION_V1_0_SIZE;

  char name[64];
  char why[512];
  CHECK(babe_kv_registry_select(reg, &m->spec, &params, NULL, name, sizeof(name), why, sizeof(why),
                                &err) == BABE_KV_OK);
  uint64_t bytes = 0;
  CHECK(babe_kv_estimate_bytes(&m->spec, &params, &bytes, &err) == BABE_KV_OK);
  CHECK(babe_kv_create(reg, &m->spec, &params, NULL, &h, &err) == BABE_KV_OK);
  babe_kv_memory_info info;
  memset(&info, 0, sizeof(info));
  info.struct_size = (uint32_t)sizeof(info);
  CHECK(babe_kv_info(h, &info, &err) == BABE_KV_OK);
  printf("%-28s -> %-9s %s %s, %u stream(s), %llu bytes\n", m->title, info.name, info.version,
         info.origin, info.n_stream, (unsigned long long)bytes);
  printf("  selection: %s\n", why);

  /* sequence 0: 20 tokens, sequence 1: 12 tokens, in one batch */
  babe_kv_pos pos[32];
  int32_t n_seq_id[32];
  babe_kv_seq_id ids[2] = {0, 1};
  const babe_kv_seq_id* seq_id[32];
  for (uint32_t i = 0; i < 32; ++i) {
    const uint32_t s = i < 20 ? 0 : 1;
    pos[i] = (babe_kv_pos)(s == 0 ? i : i - 20);
    n_seq_id[i] = 1;
    seq_id[i] = &ids[s];
  }
  CHECK(babe_kv_decode_begin(h, 32, pos, n_seq_id, seq_id, NULL, params.n_ubatch, &d, &err) ==
        BABE_KV_OK);
  uint32_t n_ubatches = 0;
  do {
    CHECK(babe_kv_decode_apply(d, &err) == BABE_KV_OK);
    ++n_ubatches;
    /* an engine writes K/V (babe_kv_decode_cpy_kv) or reads the recurrent
     * rows (babe_kv_decode_get_rs) of every layer here */
  } while (babe_kv_decode_next(d) == 1);
  babe_kv_decode_end(d);
  d = NULL;

  babe_kv_pos lo = 0;
  babe_kv_pos hi = 0;
  /* a recurrent state has one position (pos_min == pos_max); the hybrid
   * reports the larger pos_min of its two parts, like llama.cpp */
  CHECK(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err) == BABE_KV_OK && hi == 19);
  const int has_recurrent = info.kind == BABE_KV_KIND_RECURRENT || info.kind == BABE_KV_KIND_HYBRID;
  CHECK(lo == (has_recurrent ? 19 : 0));
  CHECK(babe_kv_seq_pos_range(h, 1, &lo, &hi, &err) == BABE_KV_OK && hi == 11);

  /* remove positions 15.. of sequence 0: attention memories can, a
   * recurrent state cannot be cut back (llama.cpp semantics) */
  const babe_kv_status rm = babe_kv_seq_rm(h, 0, 15, -1, &err);
  CHECK(rm == BABE_KV_OK || rm == BABE_KV_E_REFUSED);
  CHECK(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err) == BABE_KV_OK);
  printf("  %u ubatch(es); seq_rm(0, 15, -1): %s, sequence 0 now ends at %d\n", n_ubatches,
         babe_kv_status_name(rm), (int)hi);

  /* save the whole memory, clear it and load it again; saving it once more
   * gives the same bytes */
  babe_kv_pos hi_before = 0;
  CHECK(babe_kv_seq_pos_range(h, 0, &lo, &hi_before, &err) == BABE_KV_OK);
  babe_kv_io io;
  memset(&io, 0, sizeof(io));
  io.struct_size = (uint32_t)sizeof(io);
  io.user = &buf;
  io.write = buffer_write;
  io.read = buffer_read;
  uint64_t size = 0;
  CHECK(babe_kv_state_size(h, -1, BABE_KV_STATE_ALL, &size, &err) == BABE_KV_OK);
  CHECK(babe_kv_state_write(h, &io, -1, BABE_KV_STATE_ALL, &err) == BABE_KV_OK);
  CHECK(buf.size == size);
  CHECK(babe_kv_clear(h, 1, &err) == BABE_KV_OK);
  CHECK(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err) == BABE_KV_OK && hi == -1);
  CHECK(babe_kv_state_read(h, &io, -1, BABE_KV_STATE_ALL, &err) == BABE_KV_OK);
  CHECK(babe_kv_check_invariants(h, &err) == BABE_KV_OK);
  CHECK(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err) == BABE_KV_OK && hi == hi_before);
  CHECK(babe_kv_seq_pos_range(h, 1, &lo, &hi, &err) == BABE_KV_OK && hi == 11);
  io.user = &again;
  CHECK(babe_kv_state_write(h, &io, -1, BABE_KV_STATE_ALL, &err) == BABE_KV_OK);
  CHECK(again.size == buf.size && memcmp(again.data, buf.data, (size_t)buf.size) == 0);
  printf("  state: %llu bytes saved, loaded and saved again unchanged\n", (unsigned long long)size);
  ok = 1;

done:
  babe_kv_decode_end(d);
  babe_kv_destroy(h);
  free(buf.data);
  free(again.data);
  return ok;
}

int main(void) {
  printf("babe_kv %s (ABI %u.%u)\n", babe_kv_version(), babe_kv_abi_version() >> 16,
         babe_kv_abi_version() & 0xFFFFu);
#ifdef BABE_KV_EXAMPLE_EXPECTED_VERSION
  if (strcmp(babe_kv_version(), BABE_KV_EXAMPLE_EXPECTED_VERSION) != 0) {
    fprintf(stderr, "library version %s, package version %s\n", babe_kv_version(),
            BABE_KV_EXAMPLE_EXPECTED_VERSION);
    return 1;
  }
#endif
  if (babe_kv_abi_version() >> 16 != BABE_KV_ABI_MAJOR) {
    fprintf(stderr, "ABI major %u, headers %u\n", babe_kv_abi_version() >> 16,
            (unsigned)BABE_KV_ABI_MAJOR);
    return 1;
  }

  babe_kv_error err;
  memset(&err, 0, sizeof(err));
  err.struct_size = (uint32_t)sizeof(err);
  babe_kv_registry* reg = NULL;
  if (babe_kv_registry_create(&reg, &err) != BABE_KV_OK) {
    fprintf(stderr, "registry: %s\n", err.message);
    return 1;
  }

  static const uint32_t full[2] = {BABE_KV_LAYER_ATTN_FULL, BABE_KV_LAYER_ATTN_FULL};
  static const uint32_t mixed[4] = {BABE_KV_LAYER_ATTN_SWA, BABE_KV_LAYER_ATTN_SWA,
                                    BABE_KV_LAYER_ATTN_SWA, BABE_KV_LAYER_ATTN_FULL};
  static const uint32_t recr[2] = {BABE_KV_LAYER_RECURRENT, BABE_KV_LAYER_RECURRENT};
  static const uint32_t hybr[3] = {BABE_KV_LAYER_RECURRENT, BABE_KV_LAYER_RECURRENT,
                                   BABE_KV_LAYER_ATTN_FULL};
  model models[4];
  make_model(&models[0], "transformer", full, 2, 0);
  make_model(&models[1], "full + sliding window (8)", mixed, 4, 8);
  make_model(&models[2], "recurrent (Mamba-like)", recr, 2, 0);
  make_model(&models[3], "hybrid (Jamba-like)", hybr, 3, 0);

  int failed = 0;
  for (size_t i = 0; i < sizeof(models) / sizeof(models[0]); ++i) {
    failed += run_model(reg, &models[i]) ? 0 : 1;
  }
  babe_kv_registry_destroy(reg);
  printf("%s\n", failed == 0 ? "all memories ok" : "FAILED");
  return failed == 0 ? 0 : 1;
}
