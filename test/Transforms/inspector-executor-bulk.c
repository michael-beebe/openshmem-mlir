// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inspector-executor --allow-unregistered-dialect | FileCheck %s

/* Inspector-executor, Bulk method: irregular gather.
 *
 * Like scalar-to-bulk-pe-stripmine.c (strip-mine PE = n/local_len, local = n%local_len) EXCEPT the
 * global index n is NOT affine in the loop IV -- it is a data-dependent load
 * `index[i]`. So the owner PE is a *different, data-dependent PE every
 * iteration*. scalar-to-bulk CORRECTLY DECLINES this (matchAffine on n fails):
 * you cannot coalesce into one bulk get per PE range when the PEs are unknown
 * until you read `index`.
 *
 * This is the bale `indexgather` / Arkouda gather pattern. The inspector-
 * executor transform handles it: an inspector pass computes (pe,offset) for all
 * i and buckets by PE, one batched transfer per remote PE, an executor reads
 * back from the local buffer -- preserving bit-identical results because the
 * gather is read-only (`remote`/`index` unwritten in the loop).
 *
 * The default Bulk method mirrors every PE's block with one bulk get per PE
 * and rewrites the per-element get into a local mirror load.
 */
#include <shmem.h>

void run_index_gather(long *restrict out, long *restrict remote,
                const long *restrict index, long n, long local_len) {
  for (long i = 0; i < n; i++) {
    long g = index[i];             /* data-dependent global index */
    long pe = g / local_len;       /* => different PE every iteration */
    long local = g % local_len;
    long v;
    shmem_long_get(&v, &remote[local], 1, pe);
    out[i] = v;
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_index_gather
 *   Inspector-executor: n_pes + a mirror alloca + a per-PE gather loop holding
 *   ONE bulk get; the per-element get in the executor loop is replaced by a
 *   local mirror load (only the single bulk get survives), bracketed by
 *   stack_save/stack_restore.
 * CHECK: openshmem.n_pes
 * CHECK: cir.stack_save
 * CHECK: cir.alloca {{.*}}"shmem_ie_mirror"
 * CHECK: cir.for
 * CHECK: openshmem.get
 * CHECK-NOT: openshmem.get
 * CHECK: cir.stack_restore
 */
