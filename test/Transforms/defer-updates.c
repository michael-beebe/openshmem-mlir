// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem '--openshmem-defer-updates=aligned-epochs=true assume-noalias=true updates=shmem_long_min=min_i64,shmem_ulong_bor=or_u64,shmem_long_max=max_i64' --allow-unregistered-dialect | FileCheck %s
// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem '--openshmem-defer-updates=aligned-epochs=true updates=shmem_long_min=min_i64,shmem_ulong_bor=or_u64,shmem_long_max=max_i64' --allow-unregistered-dialect | FileCheck %s --check-prefix=ALIAS

/* --openshmem-defer-updates on Graph500-BFS-shaped epochs: per-edge
 * non-fetching commutative updates (shmem_long_min / shmem_ulong_bor, the
 * Graph500 fetch+CAS helpers) inside a loop, the epoch closed by quiet +
 * barrier_all. Positive cases are rewritten to shmemx_defer_<op> with
 * shmemx_defer_begin() before the epoch and shmemx_defer_flush() in place of its
 * closing quiet + barrier_all (elide-sync: the flush ends with both); negative
 * cases must be left untouched.
 */
#include <shmem.h>
void shmem_long_min(long *t, long v, int pe);
void shmem_long_max(long *t, long v, int pe);
void shmem_ulong_bor(unsigned long *t, unsigned long v, int pe);
long shmem_long_min_fetch(long *t, long v, int pe);

/* P1: the BFS level: min into pred2, OR into the next-frontier bitmap. */
void p1(long *pred2, unsigned long *qb2, const long *col, const long *val,
        const unsigned long *masks, long n, int np, int lg) {
  shmem_quiet();
  shmem_barrier_all();
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    int pe = (int)(w % np);
    long vl = w / np;
    shmem_long_min(&pred2[vl], val[e], pe);
    shmem_ulong_bor(&qb2[vl >> lg], masks[vl & 63], pe);
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@p1(
 * CHECK:       openshmem.barrier_all
 * CHECK:       cir.call @shmemx_defer_begin()
 * CHECK:       cir.for
 * CHECK-NOT:   cir.call @shmem_long_min
 * CHECK:       cir.call @shmemx_defer_min_i64(
 * CHECK-NOT:   cir.call @shmem_ulong_bor
 * CHECK:       cir.call @shmemx_defer_or_u64(
 * CHECK:       cir.call @shmemx_defer_flush()
 * CHECK-NOT:   openshmem.quiet
 * CHECK-NOT:   openshmem.barrier_all
 * CHECK:       cir.return
 */

/* N1: the epoch reads an update target locally: declined. */
void n1(long *pred2, const long *col, long n, int np, long *out) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    out[e] = pred2[w / np];
    shmem_long_min(&pred2[w / np], e, (int)(w % np));
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n1(
 * CHECK-NOT:   shmemx_defer
 * CHECK:       cir.call @shmem_long_min(
 */

/* N2: synchronization inside the epoch: declined. */
void n2(long *pred2, const long *col, long n, int np) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    shmem_long_min(&pred2[w / np], e, (int)(w % np));
    shmem_quiet();
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n2(
 * CHECK-NOT:   shmemx_defer
 * CHECK:       cir.call @shmem_long_min(
 */

/* N3: the epoch is not closed by quiet + barrier_all: declined. */
void n3(long *pred2, const long *col, long n, int np) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    shmem_long_min(&pred2[w / np], e, (int)(w % np));
  }
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n3(
 * CHECK-NOT:   shmemx_defer
 * CHECK:       cir.call @shmem_long_min(
 */

/* N4: min and max on the same object do not commute: declined. */
void n4(long *pred2, const long *col, long n, int np) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    shmem_long_min(&pred2[w / np], e, (int)(w % np));
    shmem_long_max(&pred2[w / np + 1], e, (int)(w % np));
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n4(
 * CHECK-NOT:   shmemx_defer
 * CHECK:       cir.call @shmem_long_min(
 */

/* N5: an early return skips the flush on some PEs: declined. */
int n5(long *pred2, const long *col, long n, int np) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    if (w < 0) return 1;
    shmem_long_min(&pred2[w / np], e, (int)(w % np));
  }
  shmem_quiet();
  shmem_barrier_all();
  return 0;
}
/* CHECK-LABEL: cir.func {{.*}}@n5(
 * CHECK-NOT:   shmemx_defer
 * CHECK:       cir.call @shmem_long_min(
 */

/* N6: a fetching update (result used) is not in the table: untouched. */
long n6(long *pred2, const long *col, long n, int np) {
  long s = 0;
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    s += shmem_long_min_fetch(&pred2[w / np], e, (int)(w % np));
  }
  shmem_quiet();
  shmem_barrier_all();
  return s;
}
/* CHECK-LABEL: cir.func {{.*}}@n6(
 * CHECK-NOT:   shmemx_defer
 * CHECK:       cir.call @shmem_long_min_fetch(
 */

/* P2: break of an inner loop stays inside the epoch; max updates: deferred. */
void p2(long *best, const long *col, long n, int np) {
  for (long e = 0; e < n; ++e) {
    for (long k = 0; k < 4; ++k) {
      if (col[e] + k < 0) break;
      shmem_long_max(&best[(col[e] + k) / np], e, (int)((col[e] + k) % np));
    }
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@p2(
 * CHECK:       cir.call @shmemx_defer_begin()
 * CHECK:       cir.call @shmemx_defer_max_i64(
 * CHECK:       cir.call @shmemx_defer_flush()
 * CHECK-NOT:   openshmem.barrier_all
 * CHECK:       cir.return
 */

/* Without assume-noalias, `col` or `val` might be the update target: no epoch
 * above may be deferred.
 * ALIAS-NOT: shmemx_defer
 */
