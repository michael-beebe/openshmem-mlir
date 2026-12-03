// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inline-comm-helpers --openshmem-scalar-to-bulk=prove-independence=true --allow-unregistered-dialect | FileCheck %s

/* scalar-to-bulk soundness (negative): four loop shapes that scalar-to-bulk
 * must DECLINE. Each reads remote[i]; the loop also
 *   f1: conditionally writes remote[i+1]           (conditional put, opaque)
 *   f2: writes remote[2*i]                          (non-affine put, opaque)
 *   f3: calls shmem_barrier_all() each iteration    (synchronization)
 *   f4: stores remote[i+1] with a plain C store     (local write to the array)
 */
#include <shmem.h>

void f1(short *restrict out, short *restrict remote, int lo, int hi, int pe, int flag) {
  for (int i = lo; i <= hi; i++) {
    short v;
    shmem_short_get(&v, &remote[i], 1, pe);
    out[i] = v;
    if (flag) { short w = (short)(v + 1); shmem_short_put(&remote[i + 1], &w, 1, pe); }
  }
}
void f2(short *restrict out, short *restrict remote, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) {
    short v;
    shmem_short_get(&v, &remote[i], 1, pe);
    out[i] = v;
    short w = (short)(v + 1);
    shmem_short_put(&remote[2 * i], &w, 1, pe);
  }
}
void f3(short *restrict out, short *restrict remote, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) {
    short v;
    shmem_barrier_all();
    shmem_short_get(&v, &remote[i], 1, pe);
    out[i] = v;
  }
}
void f4(short *restrict out, short *remote, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) {
    short v;
    shmem_short_get(&v, &remote[i], 1, pe);
    out[i] = v;
    remote[i + 1] = (short)(v + 1);
  }
}

/* CHECK-NOT: "shmem_agg_buf"
 */
