// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-defer-updates=aligned-epochs=true --allow-unregistered-dialect | FileCheck %s

/* Barrier elision in --openshmem-defer-updates (elide-sync, default on).
 * A barrier_all reached from an earlier barrier_all through stack-only code is
 * removed; one with a heap/global write, a call or communication in between stays.
 * (The elision runs in modules where the pass deferred something, hence p0.)
 */
#include <shmem.h>
void shmem_long_min(long *t, long v, int pe);
long g_x;

void p0(long *pred2, const long *col, long n, int np) {
  for (long e = 0; e < n; ++e) shmem_long_min(&pred2[col[e] / np], e, (int)(col[e] % np));
  shmem_quiet();
  shmem_barrier_all();
}

/* P1: Graph500's level end: two pointer swaps between barriers -> one barrier left. */
void p1(long **a, long **b) {
  long *pa = *a, *pb = *b;
  shmem_barrier_all();
  { long *t = pa; pa = pb; pb = t; }
  shmem_barrier_all();
  shmem_barrier_all();
  { long *t = pa; pa = pb; pb = t; }
  shmem_barrier_all();
  *a = pa; *b = pb;
}
/* CHECK-LABEL: cir.func {{.*}}@p1(
 * CHECK:       openshmem.barrier_all
 * CHECK-NOT:   openshmem.barrier_all
 * CHECK:       cir.return
 */

/* N1: a global store between the barriers is visible to other PEs: both stay. */
void n1(void) {
  shmem_barrier_all();
  g_x = 1;
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n1(
 * CHECK:       openshmem.barrier_all
 * CHECK:       openshmem.barrier_all
 */

/* N2: a call between the barriers (could communicate or write anything): both stay. */
void touch(void);
void n2(void) {
  shmem_barrier_all();
  touch();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n2(
 * CHECK:       openshmem.barrier_all
 * CHECK:       openshmem.barrier_all
 */
