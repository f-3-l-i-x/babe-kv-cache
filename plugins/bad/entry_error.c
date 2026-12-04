/* Negative plugin (PL-05), the entry point reports an error, built three
 * times:
 *   BAD_VARIANT 1  returns NULL
 *   BAD_VARIANT 2  returns a list with *n == 0
 *   BAD_VARIANT 3  returns a list whose descriptor pointer is NULL */
#include <babe_kv/c/babe_kv_plugin.h>

#include <stddef.h>

#if BAD_VARIANT != 1
static const babe_kv_plugin* const bad_list[] = {NULL};
#endif

BABE_KV_PLUGIN_EXPORT const babe_kv_plugin* const* babe_kv_plugin_entry_v1(
    const babe_kv_host_api* host, uint32_t* n) {
  (void)host;
#if BAD_VARIANT == 1
  *n = 0;
  return NULL;
#elif BAD_VARIANT == 2
  *n = 0;
  return bad_list;
#elif BAD_VARIANT == 3
  *n = 1;
  return bad_list;
#else
#error "BAD_VARIANT must be 1, 2 or 3"
#endif
}
