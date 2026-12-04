/* Part of the raw_throw test plugin: the c_minimal_kv implementation,
 * reachable from raw_throw.cpp through a hidden accessor. */
#include "c_minimal_kv_impl.h"

const babe_kv_memory_vtbl* raw_base_memory_vtbl(void);
const babe_kv_mctx_vtbl* raw_base_mctx_vtbl(void);
void raw_base_set_host(const babe_kv_host_api* host);
int32_t raw_base_supports(const babe_kv_model_spec* spec, const babe_kv_params* params, char* why,
                          uint32_t why_len);
babe_kv_status raw_base_create(const babe_kv_model_spec* spec, const babe_kv_params* params,
                               babe_kv_memory** out, babe_kv_error* err);

const babe_kv_memory_vtbl* raw_base_memory_vtbl(void) {
  return &cmk_memory_vtbl;
}
const babe_kv_mctx_vtbl* raw_base_mctx_vtbl(void) {
  return &cmk_mctx_vtbl;
}
void raw_base_set_host(const babe_kv_host_api* host) {
  cmk_set_host(host);
}
int32_t raw_base_supports(const babe_kv_model_spec* spec, const babe_kv_params* params, char* why,
                          uint32_t why_len) {
  return cmk_supports(spec, params, why, why_len);
}
babe_kv_status raw_base_create(const babe_kv_model_spec* spec, const babe_kv_params* params,
                               babe_kv_memory** out, babe_kv_error* err) {
  return cmk_create(spec, params, out, err);
}
