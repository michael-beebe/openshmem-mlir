// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-scalar-to-bulk=assume-noalias=true --allow-unregistered-dialect | FileCheck %s

/* Fixed-size block coalescing. The loop may be empty, so every transfer is
 * guarded; count * C is computed in 64 bits; the stack is saved before the
 * staging buffer is allocated, so the restore releases it.
 */
#include <shmem.h>

void contiguous(long *to, long *from, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) shmem_long_put(&to[4 * i], &from[4 * i], 4, pe);
}
/* CHECK-LABEL: cir.func {{.*}}@contiguous
 * CHECK: %[[NONEMPTY:.*]] = cir.cmp(lt
 * CHECK: %[[COUNT:.*]] = cir.select if %[[NONEMPTY]]
 * CHECK: cir.binop(mul, %[[COUNT]], %{{.*}}) : !s64i
 * CHECK: cir.if %[[NONEMPTY]] {
 * CHECK: openshmem.put
 * CHECK: cir.for
 * CHECK-NOT: openshmem.put
 * CHECK: cir.return
 */

void gathered(long *to, long *from, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) shmem_long_put(&to[4 * i], &from[7 * i + 1], 4, pe);
}
/* CHECK-LABEL: cir.func {{.*}}@gathered
 * CHECK: %[[NONEMPTY:.*]] = cir.cmp(le
 * CHECK: %[[TOK:.*]] = cir.stack_save
 * CHECK: cir.alloca {{.*}}"shmem_agg_buf"
 * CHECK: cir.for
 * CHECK-NOT: openshmem.put
 * CHECK: cir.if %[[NONEMPTY]] {
 * CHECK: openshmem.put
 * CHECK: cir.stack_restore %[[TOK]]
 */

/* The loop reads the next block before the get that fills it. */
long read_ahead(long *to, long *from, int n, int pe) {
  long s = 0;
  for (int i = 0; i < n; i++) { s += to[4 * i + 4]; shmem_long_get(&to[4 * i], &from[4 * i], 4, pe); }
  return s;
}
/* CHECK-LABEL: cir.func {{.*}}@read_ahead
 * CHECK: cir.for
 * CHECK: openshmem.get
 */
