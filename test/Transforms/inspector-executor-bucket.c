// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem '--openshmem-inspector-executor=bucket=true collective=true' --allow-unregistered-dialect | FileCheck %s
// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inspector-executor=bucket=true --allow-unregistered-dialect | FileCheck %s --check-prefix=NOCOLL

/* Destination-bucketed inspector-executor
 * (--openshmem-inspector-executor="bucket=true collective=true").
 * The irregular gather becomes: shmemx_ie_begin, an inspector loop that records
 * each request (shmemx_ie_add, no remote get), one collective shmemx_ie_exchange,
 * shmemx_ie_result, the executor loop (no remote get), shmemx_ie_end. The
 * accumulator runs once, in the executor. Without collective=true the pass must
 * decline (second RUN line, NOCOLL prefix).
 */
#include <shmem.h>

long run_bucket_gather(long *restrict remote, const long *restrict index, long n, long local_len) {
  long total = 0;
  for (long i = 0; i < n; i++) {
    long g = index[i];
    long pe = g % local_len;
    long loc = g / local_len;
    long v;
    shmem_long_get(&v, &remote[loc], 1, pe);
    total += v;
  }
  return total;
}

/* CHECK-LABEL: cir.func {{.*}}@run_bucket_gather
 * CHECK: cir.call @shmemx_ie_begin
 * CHECK: cir.for
 * CHECK-NOT: cir.binop(add
 * CHECK: cir.call @shmemx_ie_add
 * CHECK: cir.call @shmemx_ie_exchange
 * CHECK: cir.call @shmemx_ie_result
 * CHECK: cir.for
 * CHECK: cir.binop(add
 * CHECK: cir.call @shmemx_ie_end
 * CHECK-NOT: openshmem.get(
 */

/* NOCOLL-LABEL: cir.func {{.*}}@run_bucket_gather
 * NOCOLL-NOT: shmemx_ie
 * NOCOLL: openshmem.get(
 */
