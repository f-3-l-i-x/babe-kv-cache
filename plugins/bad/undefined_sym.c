/* Negative plugin (PL-06): references a symbol that no library defines.
 * Linked without -Wl,--no-undefined, so the error surfaces at dlopen
 * (RTLD_NOW): the host passes the dlerror() text on. */
#include <babe_kv/c/babe_kv_plugin.h>

#include <stddef.h>

extern int babe_kv_test_symbol_that_does_not_exist(int x);

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  (void)host;
  *n = (uint32_t)babe_kv_test_symbol_that_does_not_exist(1);
  return NULL;
}
