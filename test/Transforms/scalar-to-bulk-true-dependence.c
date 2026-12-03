// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inline-comm-helpers --openshmem-scalar-to-bulk=prove-independence=true --allow-unregistered-dialect | FileCheck %s

/* scalar-to-bulk soundness: a GENUINE loop-carried flow dependence through the same
 * array and the same rolling-buffer row. Iteration i reads element i-1, which
 * iteration i-1 wrote. Gathering the reads before the loop would return the old
 * values, so prove-independence must DECLINE it: the rows coincide
 * ((c1-c2) mod M == 0) and the constant-distance test finds distance -1 (an
 * earlier write reaches a later read).
 * (assume-independent would aggregate it -- unsoundly -- which is why that
 * assertion is the programmer's responsibility.)
 */
#include <shmem.h>

void run_true_dependence(short *restrict A, int lo, int hi, int L, int idx) {
  for (int i = lo; i <= hi; i++) {
    int row = idx % 3;
    int prv = i - 1;
    int pe_r = prv / L, loc_r = prv % L;  /* element i-1 */
    int pe_w = i / L,   loc_w = i % L;    /* element i   */
    short v;
    shmem_short_get(&v, &A[row * L + loc_r], 1, pe_r); /* read i-1  */
    v = (short)(v + 1);
    shmem_short_put(&A[row * L + loc_w], &v, 1, pe_w); /* write i   */
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_true_dependence
 * CHECK-NOT: "shmem_agg_buf"
 */
