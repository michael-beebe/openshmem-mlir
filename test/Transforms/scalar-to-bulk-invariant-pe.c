// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-scalar-to-bulk=assume-noalias=true --allow-unregistered-dialect | FileCheck %s

/* scalar-to-bulk: single, loop-invariant PE.
 *
 * The inner loop reads remote[i] one 2-byte element at a time, from a single PE
 * that is loop-invariant. The remote address is an affine function of the loop
 * induction variable (offset == i, stride 1). The loop does NOT write to the
 * remote array. ClangIR drops `restrict`, so that out and remote do not alias has
 * to be asserted (assume-noalias); scalar-to-bulk-alias.c covers the default.
 *
 * BEFORE: one `openshmem.get` of nelems=1 INSIDE the loop body.
 * AFTER: exactly one `openshmem.get` whose nelems is the trip count,
 *   hoisted to the loop preheader into a local buffer; the in-loop scalar get
 *   is replaced by a local buffer read.
 */
#include <shmem.h>

void run_invariant_pe(short *restrict out, short *restrict remote,
                int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) {
    short v;
    shmem_short_get(&v, &remote[i], 1, pe); /* affine addr i, invariant pe */
    out[i] = (short)(v + 1);
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_invariant_pe
 *   A bulk buffer is allocated and the get is hoisted BEFORE the loop;
 *   no scalar get remains inside or after the loop.
 * CHECK: cir.alloca {{.*}}"shmem_agg_buf"
 * CHECK: openshmem.get
 * CHECK: cir.for
 * CHECK-NOT: openshmem.get
 */
