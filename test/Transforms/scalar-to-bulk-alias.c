// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-scalar-to-bulk --allow-unregistered-dialect | FileCheck %s
// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-scalar-to-bulk=assume-noalias=true --allow-unregistered-dialect | FileCheck %s --check-prefixes=CHECK,NOALIAS

/* Which arrays may overlap? Two pointers of unknown origin may, unless
 * assume-noalias asserts otherwise; objects traced to different globals, stack
 * arrays or allocations never do. Calls that may write anything always conflict.
 */
#include <shmem.h>

/* f(a, a, ...) is a legal call in which each get reads the store before it. */
void two_pointers(long *out, long *remote, int n, int pe) {
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &remote[i], 1, pe); out[i + 1] = v + 1; }
}
/* CHECK-LABEL: cir.func {{.*}}@two_pointers
 * NOALIAS: "shmem_agg_buf"
 * CHECK-NOT: "shmem_agg_buf"
 * CHECK: cir.return
 */

/* Derived pointers overlap whatever is asserted. */
void derived(long *remote, int n, int pe) {
  long *out = remote + 1;
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &remote[i], 1, pe); out[i] = v + 1; }
}
/* CHECK-LABEL: cir.func {{.*}}@derived
 * CHECK-NOT: "shmem_agg_buf"
 * CHECK: cir.return
 */

static long ga[64], gb[64];
void globals(int n, int pe) {
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &ga[i], 1, pe); gb[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@globals
 * CHECK: "shmem_agg_buf"
 */

void allocations(int n, int pe) {
  long *a = shmem_malloc(64 * sizeof(long)), *b = shmem_malloc(64 * sizeof(long));
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &a[i], 1, pe); b[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@allocations
 * CHECK: "shmem_agg_buf"
 */

/* The callee writes the array through its global name. */
static void bump(void) { ga[3]++; }
void callee_writes(long *out, int n, int pe) {
  long local[8];
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &ga[3], 1, pe); local[i & 7] = v; bump(); }
  out[0] = local[0];
}
/* CHECK-LABEL: cir.func {{.*}}@callee_writes
 * CHECK-NOT: "shmem_agg_buf"
 * CHECK: cir.return
 */
