/* One PE's skewed requests size every PE's exchange buffers. When the symmetric
 * heap cannot hold them the exchange must still finish, with the right values. */
#include "check.h"
#include <stdint.h>
#include <stdlib.h>
void *shmemx_ie_begin(int64_t n);
void shmemx_ie_add(void *h, int64_t k, int64_t off, int32_t pe);
void shmemx_ie_exchange(void *h, const void *base, int64_t esz);
void *shmemx_ie_result(void *h);
void shmemx_ie_end(void *h);
static long table[8];
int main(void) {
  shmem_init();
  int me = shmem_my_pe(), np = shmem_n_pes();
  for (int i = 0; i < 8; i++) table[i] = 100 * me + i;
  /* fill the symmetric heap, then give back 16 KB: enough for the per-PE counts,
   * not for the 4000-request exchange buffers */
  void *spare = shmem_malloc(16 << 10);
  for (size_t chunk = 1 << 26; chunk >= 4 << 10; chunk >>= 1)
    while (shmem_malloc(chunk)) ;
  shmem_free(spare);
  int64_t n = me ? 0 : 4000;
  void *h = shmemx_ie_begin(n);
  for (int64_t k = 0; k < n; k++) shmemx_ie_add(h, k, (k % 8) * 8, 1 % np);
  shmemx_ie_exchange(h, table, 8);
  long *r = shmemx_ie_result(h);
  for (int64_t k = 0; k < n; k++) CHECK_EQ("r", k, r[k], 100 * (1 % np) + k % 8);
  shmemx_ie_end(h);
  return check_finish();
}
