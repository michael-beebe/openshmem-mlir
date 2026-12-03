// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inline-comm-helpers --openshmem-scalar-to-bulk=prove-independence=true --allow-unregistered-dialect | FileCheck %s

/* scalar-to-bulk soundness: early exits. A bulk transfer covering the whole trip
 * count would touch elements of iterations that never run; for a put it would
 * WRITE them. Loops with break/return out of the loop must be declined.
 */
#include <shmem.h>

void g1(short *restrict remote, const short *restrict src, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) {
    if (src[i] < 0) break;
    short v = src[i];
    shmem_short_put(&remote[i], &v, 1, pe);
  }
}
int g2(short *restrict out, short *restrict remote, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) {
    short v;
    shmem_short_get(&v, &remote[i], 1, pe);
    if (v < 0) return i;
    out[i] = v;
  }
  return -1;
}

/* CHECK-NOT: "shmem_agg_buf"
 */
