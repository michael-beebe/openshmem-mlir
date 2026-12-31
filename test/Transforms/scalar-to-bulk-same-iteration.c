// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inline-comm-helpers '--openshmem-scalar-to-bulk=prove-independence=true assume-noalias=true' --allow-unregistered-dialect | FileCheck %s

/* scalar-to-bulk dependence test (positive): read and write of the same array, same
 * rolling row, SAME element in the same iteration, read first; plus an
 * anti-dependence (read i+1, written at a later iteration). Neither is a flow
 * dependence from an earlier iteration, so gather-before / scatter-after is
 * legal. The constant-distance test proves both (distance 0 with the read first;
 * distance +1).
 */
#include <shmem.h>

void run_same_iteration(short *restrict A, short *restrict B, int lo, int hi, int L, int idx) {
  for (int i = lo; i <= hi; i++) {
    int row = idx % 3;
    int nxt = i + 1;
    int pe = i / L, loc = i % L;          /* element i   */
    int pe_n = nxt / L, loc_n = nxt % L;  /* element i+1 */
    short v, w;
    shmem_short_get(&v, &A[row * L + loc], 1, pe);     /* read  A[i]   */
    v = (short)(v + 1);
    shmem_short_put(&A[row * L + loc], &v, 1, pe);     /* write A[i]   */
    shmem_short_get(&w, &B[row * L + loc_n], 1, pe_n); /* read  B[i+1] */
    w = (short)(w * 2);
    shmem_short_put(&B[row * L + loc], &w, 1, pe);     /* write B[i]   */
  }
}

/* All four accesses aggregate: four buffers.
 * CHECK-LABEL: cir.func {{.*}}@run_same_iteration
 * CHECK-COUNT-4: "shmem_agg_buf"
 */
