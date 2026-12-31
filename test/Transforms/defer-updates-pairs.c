// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem '--openshmem-defer-updates=aligned-epochs=true assume-noalias=true' --allow-unregistered-dialect | FileCheck %s

/* Derived pair fusion in --openshmem-defer-updates. Two updates of one
 * iteration to the same PE, the second an OR into baseB[i >> s] where i is the
 * first's index, become ONE shmemx_defer_pair_* call; the pair site (bases, s, op)
 * is registered before the epoch. Anything that breaks the proof must leave two
 * separate deferred updates.
 */
#include <shmem.h>
void shmem_long_min(long *t, long v, int pe);
void shmem_ulong_bor(unsigned long *t, unsigned long v, int pe);
long g_side;
void touch(void);

/* P1: BFS shape: pred2[vl] min, then bit (vl/4)%64 of word vl/4/64 (shift 8). */
void p1(long *pred2, unsigned long *qb2, const long *col, const long *val,
        const unsigned long *masks, long n, int lg) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    {
      int pe = (int)(w & ((1 << lg) - 1));
      long vl = (long)(unsigned long)(w >> lg);
      shmem_long_min(&pred2[vl], val[e], pe);
    }
    {
      int pe = (int)(w & ((1 << lg) - 1));
      unsigned long off = ((unsigned long)(w >> lg)) / 4 / 64;
      unsigned long m = masks[(((unsigned long)(w >> lg)) / 4) % 64];
      shmem_ulong_bor(&qb2[off], m, pe);
    }
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@p1(
 * CHECK:       cir.call @shmemx_defer_begin()
 * CHECK:       %[[S:.*]] = cir.const #cir.int<8> : !s32i
 * CHECK:       cir.call @shmemx_defer_pair_site_i64({{.*}}, {{.*}}, {{.*}}, %[[S]], {{.*}})
 * CHECK-NOT:   cir.call @shmemx_defer_min_i64
 * CHECK-NOT:   cir.call @shmemx_defer_or_u64
 * CHECK:       cir.call @shmemx_defer_pair_i64(
 * CHECK:       cir.call @shmemx_defer_flush()
 */

/* N1: different PE expressions: two separate records. */
void n1(long *pred2, unsigned long *qb2, const long *col, long n, int lg) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    { long vl = (long)(unsigned long)(w >> lg); shmem_long_min(&pred2[vl], e, (int)(w & 7)); }
    { unsigned long off = ((unsigned long)(w >> lg)) >> 8; shmem_ulong_bor(&qb2[off], 1UL, (int)(w & 15)); }
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n1(
 * CHECK-NOT:   shmemx_defer_pair
 * CHECK:       cir.call @shmemx_defer_min_i64(
 * CHECK:       cir.call @shmemx_defer_or_u64(
 */

/* N2: the bitmap index is not a power-of-two scaling of the first index. */
void n2(long *pred2, unsigned long *qb2, const long *col, long n, int lg) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    int pe = (int)(w & 7);
    unsigned long vl = (unsigned long)(w >> lg);
    shmem_long_min(&pred2[vl], e, pe);
    shmem_ulong_bor(&qb2[vl / 3], 1UL, pe);
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n2(
 * CHECK-NOT:   shmemx_defer_pair
 * CHECK:       cir.call @shmemx_defer_min_i64(
 * CHECK:       cir.call @shmemx_defer_or_u64(
 */

/* N3: a call between the two updates (it could write anything): not fused. */
void n3(long *pred2, unsigned long *qb2, const long *col, long n, int lg) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    int pe = (int)(w & 7);
    unsigned long vl = (unsigned long)(w >> lg);
    shmem_long_min(&pred2[vl], e, pe);
    touch();
    shmem_ulong_bor(&qb2[vl >> 8], 1UL, pe);
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n3(
 * CHECK-NOT:   shmemx_defer_pair
 */

/* N4: the second update is conditional, so the two do not always run together. */
void n4(long *pred2, unsigned long *qb2, const long *col, long n, int lg) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    int pe = (int)(w & 7);
    unsigned long vl = (unsigned long)(w >> lg);
    shmem_long_min(&pred2[vl], e, pe);
    if (e & 1) shmem_ulong_bor(&qb2[vl >> 8], 1UL, pe);
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n4(
 * CHECK-NOT:   shmemx_defer_pair
 * CHECK:       cir.call @shmemx_defer_min_i64(
 * CHECK:       cir.call @shmemx_defer_or_u64(
 */

/* N5: a store to a global between the updates could change what the PE/index
 * expressions read: not fused. */
void n5(long *pred2, unsigned long *qb2, const long *col, long n, int lg) {
  for (long e = 0; e < n; ++e) {
    long w = col[e];
    { int pe = (int)(w & g_side); long vl = (long)(unsigned long)(w >> lg); shmem_long_min(&pred2[vl], e, pe); }
    g_side = e;
    { int pe = (int)(w & g_side); shmem_ulong_bor(&qb2[((unsigned long)(w >> lg)) >> 8], 1UL, pe); }
  }
  shmem_quiet();
  shmem_barrier_all();
}
/* CHECK-LABEL: cir.func {{.*}}@n5(
 * CHECK-NOT:   shmemx_defer_pair
 */
