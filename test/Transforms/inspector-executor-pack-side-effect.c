// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem '--openshmem-inspector-executor=pack=true assume-noalias=true' --allow-unregistered-dialect | FileCheck %s

/* Inspector-executor, Pack method, soundness: the loop body has a side effect
 * besides the gathered value's use -- an accumulator. Cloning the whole body as
 * the issue loop would run `total += v` twice. The issue loop must hold only the
 * address/PE slice: one get_nbi and no add; the add runs once, in the executor
 * after the quiet.
 */
#include <shmem.h>

long run_pack_side_effect(long *restrict remote, const long *restrict index, long n, long local_len) {
  long total = 0;
  for (long i = 0; i < n; i++) {
    long g = index[i];
    long pe = g / local_len;
    long loc = g % local_len;
    long v;
    shmem_long_get(&v, &remote[loc], 1, pe);
    total += v;
  }
  return total;
}

/* CHECK-LABEL: cir.func {{.*}}@run_pack_side_effect
 * CHECK: "shmem_ie_cache"
 * CHECK: cir.for
 * CHECK-NOT: cir.binop(add
 * CHECK: openshmem.get_nbi
 * CHECK-NOT: cir.binop(add
 * CHECK: openshmem.quiet
 * CHECK: cir.for
 * CHECK: cir.binop(add
 * CHECK-NOT: openshmem.get(
 */
