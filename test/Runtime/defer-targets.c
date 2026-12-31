/* Deferred updates must land where the SENDER said, whatever the owner's own
 * pointers are: per-PE pair bases, heap and global targets, short and long
 * records. Every word is compared, so a stray write is caught too. */
#include "check.h"
#include <string.h>
void shmemx_defer_begin(void);
void shmemx_defer_flush(void);
void shmemx_defer_add_i64(long *t, long v, int pe);
void shmemx_defer_or_u64(unsigned long *t, unsigned long v, int pe);
void shmemx_defer_pair_site_i64(int k, long *a, unsigned long *b, int shift, int op);
void shmemx_defer_pair_i64(int k, long *ta, long va, unsigned long *tb, unsigned long vb, int pe);
enum { N = 64, MIN = 0 };
static long ga[N];
static unsigned long gb[N];

static void run(const char *what, long *A, unsigned long *B, int skew) {
  int me = shmem_my_pe(), np = shmem_n_pes(), from = (me + np - 1) % np;
  long wa[N];
  unsigned long wb[N];
  for (int i = 0; i < N; i++) { wa[i] = A[i] = 1L << 40; wb[i] = B[i] = 0; }
  shmem_barrier_all();
  long *a = A + skew * me;
  unsigned long *b = B + skew * me;
  shmemx_defer_begin();
  shmemx_defer_pair_site_i64(0, a, b, 1, MIN);
  for (int i = 0; i < 16; i++)   /* large operand steps force long records */
    shmemx_defer_pair_i64(0, &a[i], (i & 1) ? i : (1L << 33) + i, &b[i >> 1], 1UL << i, (me + 1) % np);
  /* B is not the derived word, and A is below its base: two records each */
  shmemx_defer_pair_i64(0, &a[20], 7, &b[30], 1UL << 5, (me + 1) % np);
  shmemx_defer_or_u64(&b[31], 3UL, (me + 1) % np);
  shmemx_defer_flush();
  int s = skew * from;
  for (int i = 0; i < 16; i++) { wa[s + i] = (i & 1) ? i : (1L << 33) + i; wb[s + (i >> 1)] |= 1UL << i; }
  wa[s + 20] = 7;
  wb[s + 30] |= 1UL << 5;
  wb[s + 31] |= 3;
  char n[64];
  for (int i = 0; i < N; i++) {
    snprintf(n, sizeof n, "%s A", what); CHECK_EQ(n, i, A[i], wa[i]);
    snprintf(n, sizeof n, "%s B", what); CHECK_EQ(n, i, B[i], wb[i]);
  }
  shmem_barrier_all();
}

int main(void) {
  shmem_init();
  long *A = shmem_malloc(N * sizeof(long));
  unsigned long *B = shmem_malloc(N * sizeof(long));
  run("heap", A, B, 0);
  run("heap+me", A, B, 1);
  run("global", ga, gb, 0);
  run("global+me", ga, gb, 1);
  run("mixed", ga, B, 1);
  /* enough records to need several collective rounds */
  long *c = shmem_malloc(sizeof(long));
  *c = 0;
  shmem_barrier_all();
  int me = shmem_my_pe(), np = shmem_n_pes();
  shmemx_defer_begin();
  for (int i = 0; i < 300000 * (me + 1); i++) shmemx_defer_add_i64(c, 1, (me + 1) % np);
  shmemx_defer_flush();
  CHECK_EQ("count", 0, *c, 300000 * ((me + np - 1) % np + 1));
  return check_finish();
}
