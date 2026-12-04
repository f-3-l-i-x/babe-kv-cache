/* Negative plugin (PL-05): a shared object without babe_kv_plugin_entry_v1;
 * it exports the entry of a (hypothetical) ABI v2 instead. The host reports
 * "not a v1 plugin". Built without the plugin version script. */
#include <babe_kv/c/babe_kv_plugin.h>

#include <stddef.h>

BABE_KV_PLUGIN_EXPORT const void* babe_kv_plugin_entry_v2(const void* host, uint32_t* n);

BABE_KV_PLUGIN_EXPORT const void* babe_kv_plugin_entry_v2(const void* host, uint32_t* n) {
  (void)host;
  *n = 0;
  return NULL;
}
