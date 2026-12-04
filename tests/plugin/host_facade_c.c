/* The host C facade from a C11 caller (docs/plan.md 11.5): proves that
 * babe_kv_host.h is self-contained C11 and runs one complete decode through
 * a plugin. Called by HostFacade.UsableFromC11 (host_facade_test.cpp). */
#include <babe_kv/c/babe_kv_host.h>
#include <babe_kv/c/babe_kv_types.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
#error "C11 required"
#endif

/* layout of the facade structs (LP64), also checked by tests/python */
_Static_assert(sizeof(babe_kv_factory_info) == 80, "babe_kv_factory_info");
_Static_assert(sizeof(babe_kv_memory_info) == 72, "babe_kv_memory_info");
_Static_assert(sizeof(babe_kv_breakdown) == 48, "babe_kv_breakdown");
_Static_assert(BABE_KV_FACTORY_INFO_V1_0_SIZE == sizeof(babe_kv_factory_info), "v1.0 = current");
_Static_assert(BABE_KV_MEMORY_INFO_V1_0_SIZE == sizeof(babe_kv_memory_info), "v1.0 = current");
_Static_assert(BABE_KV_BREAKDOWN_V1_0_SIZE == sizeof(babe_kv_breakdown), "v1.0 = current");

int babe_kv_facade_c_smoke(const char* plugin_path, char* msg, size_t msg_len);

#define CHECK(cond)                                                             \
  do {                                                                          \
    if (!(cond)) {                                                              \
      snprintf(msg, msg_len, "line %d: %s (%s)", __LINE__, #cond, err.message); \
      rc = __LINE__;                                                            \
      goto done;                                                                \
    }                                                                           \
  } while (0)

int babe_kv_facade_c_smoke(const char* plugin_path, char* msg, size_t msg_len) {
  int rc = 0;
  babe_kv_error err;
  memset(&err, 0, sizeof(err));
  err.struct_size = (uint32_t)sizeof(err);
  babe_kv_registry* reg = NULL;
  babe_kv_handle* h = NULL;
  babe_kv_decode* d = NULL;

  CHECK(babe_kv_registry_create(&reg, &err) == BABE_KV_OK);
  uint32_t n_loaded = 0;
  CHECK(babe_kv_registry_load_plugin(reg, plugin_path, &n_loaded, &err) == BABE_KV_OK);
  CHECK(n_loaded == 1);
  int found = 0;
  for (uint32_t i = 0; i < babe_kv_registry_count(reg); ++i) {
    babe_kv_factory_info fi;
    memset(&fi, 0, sizeof(fi));
    fi.struct_size = (uint32_t)sizeof(fi);
    CHECK(babe_kv_registry_info(reg, i, &fi, &err) == BABE_KV_OK);
    found += strcmp(fi.name, "babe.c_minimal_kv") == 0 ? 1 : 0;
  }
  CHECK(found == 1);

  babe_kv_layer_spec layer;
  memset(&layer, 0, sizeof(layer));
  layer.struct_size = (uint32_t)sizeof(layer);
  layer.kind = BABE_KV_LAYER_ATTN_FULL;
  layer.n_head_kv = 2;
  layer.head_dim_k = 4;
  layer.head_dim_v = 4;
  layer.kv_reuse_from = -1;
  babe_kv_model_spec spec;
  memset(&spec, 0, sizeof(spec));
  spec.struct_size = (uint32_t)sizeof(spec);
  spec.arch = "c-smoke";
  spec.n_layer = 1;
  spec.layer_spec_size = (uint32_t)sizeof(layer);
  spec.layers = &layer;
  spec.n_pos_per_token = 1;
  spec.flags = BABE_KV_MODEL_CAUSAL;
  babe_kv_params params;
  memset(&params, 0, sizeof(params));
  params.struct_size = (uint32_t)sizeof(params);
  params.kv_size = 16;
  params.n_seq_max = 1;
  params.n_ubatch = 8;
  params.type_k = BABE_KV_DTYPE_F32;
  params.type_v = BABE_KV_DTYPE_F32;
  params.n_kv_pad = 1;
  params.option_size = BABE_KV_OPTION_V1_0_SIZE;

  CHECK(babe_kv_create(reg, &spec, &params, "babe.c_minimal_kv", &h, &err) == BABE_KV_OK);
  babe_kv_registry_destroy(reg); /* the handle keeps the plugin alive */
  reg = NULL;
  babe_kv_memory_info info;
  memset(&info, 0, sizeof(info));
  info.struct_size = (uint32_t)sizeof(info);
  CHECK(babe_kv_info(h, &info, &err) == BABE_KV_OK);
  CHECK(strcmp(info.name, "babe.c_minimal_kv") == 0 && info.kind == BABE_KV_KIND_ATTENTION);

  const babe_kv_pos pos[4] = {0, 1, 2, 3};
  CHECK(babe_kv_decode_begin(h, 4, pos, NULL, NULL, NULL, 8, &d, &err) == BABE_KV_OK);
  do {
    CHECK(babe_kv_decode_apply(d, &err) == BABE_KV_OK);
    babe_kv_ubatch ub;
    memset(&ub, 0, sizeof(ub));
    ub.struct_size = (uint32_t)sizeof(ub);
    CHECK(babe_kv_decode_ubatch(d, &ub) == BABE_KV_OK);
    float rows[4 * 8];
    for (uint32_t t = 0; t < ub.n_tokens; ++t) {
      for (uint32_t e = 0; e < 8; ++e) {
        rows[t * 8 + e] = (float)ub.pos[t] + 0.125f * (float)e;
      }
    }
    babe_kv_tensor_view src;
    memset(&src, 0, sizeof(src));
    src.struct_size = (uint32_t)sizeof(src);
    src.dtype = BABE_KV_DTYPE_F32;
    src.data = rows;
    src.ne[0] = 8;
    src.ne[1] = ub.n_tokens;
    src.ne[2] = 1;
    src.ne[3] = 1;
    src.nb[0] = sizeof(float);
    src.nb[1] = 8 * sizeof(float);
    src.nb[2] = src.nb[1] * ub.n_tokens;
    src.nb[3] = src.nb[2];
    CHECK(babe_kv_decode_cpy_kv(d, 0, BABE_KV_WHICH_K, &src) == BABE_KV_OK);
    CHECK(babe_kv_decode_cpy_kv(d, 0, BABE_KV_WHICH_V, &src) == BABE_KV_OK);
    const uint32_t n_kv = babe_kv_decode_get_n_kv(d, 0);
    CHECK(n_kv == 4);
    float mask[4 * 4];
    CHECK(babe_kv_decode_set_input_kq_mask(d, 0, 0, mask, 4, BABE_KV_MASK_CAUSAL) == BABE_KV_OK);
    CHECK(mask[0] == 0.0f && isinf(mask[1]) && mask[3 * 4 + 3] == 0.0f);
    babe_kv_tensor_view k;
    memset(&k, 0, sizeof(k));
    k.struct_size = (uint32_t)sizeof(k);
    CHECK(babe_kv_decode_get_kv(d, 0, BABE_KV_WHICH_K, 0, &k) == BABE_KV_OK);
    CHECK(k.ne[0] == 4 && k.ne[1] == 2 && k.ne[2] == 4 && k.data != NULL);
    const uint32_t* slots = NULL;
    uint32_t n_slots = 0;
    CHECK(babe_kv_decode_slot_indices(d, 0, &slots, &n_slots) == BABE_KV_OK && n_slots == 4);
    const float* k3 = (const float*)((const char*)k.data + slots[3] * k.nb[2]);
    CHECK(k3[7] == 3.0f + 0.875f);
  } while (babe_kv_decode_next(d) == 1);
  babe_kv_decode_end(d);
  d = NULL;

  babe_kv_pos lo = 0;
  babe_kv_pos hi = 0;
  CHECK(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err) == BABE_KV_OK && lo == 0 && hi == 3);
  CHECK(babe_kv_can_seq_rm(h, 0, 2, -1, &err) == BABE_KV_OK);
  CHECK(babe_kv_seq_rm(h, 0, 2, -1, &err) == BABE_KV_OK);
  CHECK(babe_kv_seq_pos_range(h, 0, &lo, &hi, &err) == BABE_KV_OK && hi == 1);
  CHECK(babe_kv_check_invariants(h, &err) == BABE_KV_OK);
  uint64_t digest = 0;
  CHECK(babe_kv_state_digest(h, &digest, &err) == BABE_KV_OK && digest != 0);
  CHECK(babe_kv_seq_keep(h, 7, &err) == BABE_KV_E_INVALID && err.code == BABE_KV_E_INVALID);
  CHECK(strstr(err.message, "invalid sequence id") != NULL);
  CHECK(babe_kv_seq_add(h, 0, 0, -1, 1, NULL) == BABE_KV_E_UNSUPPORTED);

done:
  babe_kv_decode_end(d);
  babe_kv_destroy(h);
  babe_kv_registry_destroy(reg);
  return rc;
}
