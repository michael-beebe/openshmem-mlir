// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-scalar-to-bulk=assume-noalias=true --allow-unregistered-dialect | FileCheck %s

/* scalar-to-bulk: PE strip-mining (PE target is itself a function of the index).
 *
 * Global index i maps to owner PE = i / local_len and local offset i % local_len,
 * exactly like SSCA1's fetch_score/fetch_gap (target_ep = n / local_length).
 * A contiguous global range [lo, hi] can therefore span MULTIPLE PEs, but a
 * single shmem_get targets one PE. The pass must split the range at PE
 * boundaries: an outer loop over the touched PEs, and for each PE one bulk get
 * of the owned sub-range.
 *
 * BEFORE: one `openshmem.get` of nelems=1 inside the loop, pe = i/local_len.
 * AFTER: the per-element get is replaced by one bulk get per PE chunk
 *   (emitted inside an outer per-PE loop), each with an invariant pe operand.
 */
#include <shmem.h>

void run_pe_stripmine(short *restrict out, short *restrict remote,
                int lo, int hi, int local_len) {
  for (int i = lo; i <= hi; i++) {
    int pe = i / local_len;        /* PE depends on the index */
    int local = i % local_len;
    short v;
    shmem_short_get(&v, &remote[local], 1, pe);
    out[i] = v;
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_pe_stripmine
 *   Strip-mined: a buffer + an outer per-PE gather loop (with chunk-bound
 *   selects) holding ONE bulk get; the per-element get in the compute loop gone.
 * CHECK: cir.alloca {{.*}}"shmem_agg_buf"
 * CHECK: cir.alloca {{.*}}"shmem_agg_pe"
 * CHECK: cir.select
 * CHECK: openshmem.get
 * CHECK-NOT: openshmem.get
 */
