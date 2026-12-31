// DIFF: shmemx_defer_flush | --openshmem-defer-updates='aligned-epochs=true assume-noalias=true'
// DIFF: shmemx_defer_flush | --openshmem-defer-updates='aligned-epochs=true assume-noalias=true fuse-pairs=false'
/* Deferred min/or updates, with target bases that are the same on every PE and
 * bases that are not. */
#include "diff.h"
enum { N = 64, E = 200 };
static long pred[N];
static unsigned long bits[N];

static void level(long *p, unsigned long *q, const long *col, long n, int np) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    int pe = (int)(w % np);
    unsigned long vl = (unsigned long)(w / np);
    shmem_long_min(&p[vl], 1000 - e, pe);
    shmem_ulong_bor(&q[vl >> 3], 1UL << (vl & 7), pe);
  }
  shmem_quiet();
  shmem_barrier_all();
}
static void run(const char *a, const char *b, int skew, long n) {
  int me = shmem_my_pe(), np = shmem_n_pes();
  long col[E];
  for (int i = 0; i < N; i++) { pred[i] = 1L << 40; bits[i] = 0; }
  for (long e = 0; e < E; e++) col[e] = (e * 13 + me * 5) % (40L * np);
  shmem_barrier_all();
  level(pred + skew * me, bits + skew * me, col, n, np);
  dump_long(a, pred, N);
  dump_ulong(b, bits, N);
}
void kernel(void) {
  run("pred", "bits", 0, E);
  run("pred-skew", "bits-skew", 1, E);
  run("pred-empty", "bits-empty", 1, shmem_my_pe() ? 0 : 17);
}
