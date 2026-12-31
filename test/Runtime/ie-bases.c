/* Bucketed exchange vs. shmem_long_get, for bases that do and do not name the
 * same symmetric address on every PE, in the heap and in global data. */
#include "check.h"
#include <stdint.h>
#include <stdlib.h>
void *shmemx_ie_begin(int64_t n);
void shmemx_ie_add(void *h, int64_t k, int64_t off, int32_t pe);
void shmemx_ie_exchange(void *h, const void *base, int64_t esz);
void *shmemx_ie_result(void *h);
void shmemx_ie_end(void *h);

enum { N = 64, REQ = 40 };
static long global_table[N];

static void compare(const char *what, long *base, int nreq) {
  int me = shmem_my_pe(), np = shmem_n_pes();
  void *h = shmemx_ie_begin(nreq);
  for (int k = 0; k < nreq; k++)
    shmemx_ie_add(h, k, ((k * 7) % 32) * (int64_t)sizeof(long), (me + k) % np);
  shmemx_ie_exchange(h, base, sizeof(long));
  long *r = shmemx_ie_result(h);
  for (int k = 0; k < nreq; k++) {
    long want;
    shmem_long_get(&want, &base[(k * 7) % 32], 1, (me + k) % np);
    CHECK_EQ(what, k, r[k], want);
  }
  shmemx_ie_end(h);
  shmem_barrier_all();
}

int main(void) {
  shmem_init();
  int me = shmem_my_pe();
  long *heap_table = shmem_malloc(N * sizeof(long));
  for (int i = 0; i < N; i++) {
    heap_table[i] = 1000 * (me + 1) + i;
    global_table[i] = -1000 * (me + 1) - i;
  }
  shmem_barrier_all();
  compare("heap", heap_table, REQ);
  compare("heap+me", heap_table + me, REQ);
  compare("global", global_table, REQ);
  compare("global+me", global_table + me, REQ);
  compare("mixed", me ? global_table : heap_table, 0);
  compare("skewed", heap_table, me ? 0 : REQ);   /* one PE makes every request */
  compare("empty", heap_table, 0);
  return check_finish();
}
