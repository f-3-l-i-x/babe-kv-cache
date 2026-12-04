/* M0 smoke test, C part: proves the C11 toolchain is wired up the way the
 * C ABI headers (include/babe_kv/c/) will need it. */

#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
#error "babe_kv C headers require C11"
#endif

#include <stdalign.h>
#include <stdint.h>

/* Same pattern the ABI layout freeze (PL-14) will use. */
struct babe_kv_smoke_layout {
  uint32_t struct_size;
  uint32_t flags;
  uint64_t value;
};
_Static_assert(sizeof(struct babe_kv_smoke_layout) == 16, "unexpected layout");
_Static_assert(alignof(struct babe_kv_smoke_layout) == 8, "unexpected alignment");

int babe_kv_smoke_c11_version(void);

int babe_kv_smoke_c11_version(void) {
  return (int)(__STDC_VERSION__ / 100L);
}
