// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-scalar-to-bulk=assume-noalias=true --allow-unregistered-dialect | FileCheck %s

/* Generalization test: multiple ops per loop, affine indices (constant offset
 * and negative stride), and a PUT (scatter) alongside GETs — all to DISTINCT
 * arrays (assume-noalias), so every one may be coalesced.
 *
 * Expected after --openshmem-scalar-to-bulk:
 *   - ina[i-1]      gathered (offset -1)        -> bulk get  before loop
 *   - inb[base-i]   gathered (negative stride)  -> bulk get  before loop
 *   - dest[i+1]     scattered (offset +1)       -> bulk put  after loop
 *   - three local buffers; no scalar get/put left inside the loop.
 */
#include <shmem.h>

void run_affine_multi_op(short *restrict outbuf, short *restrict ina, short *restrict inb,
                short *restrict dest, int lo, int hi, int pe, int base) {
  for (int i = lo; i <= hi; i++) {
    short a, b;
    shmem_short_get(&a, &ina[i - 1], 1, pe);     /* affine, offset -1 */
    shmem_short_get(&b, &inb[base - i], 1, pe);  /* affine, negative stride */
    short s = (short)(a + b);
    shmem_short_put(&dest[i + 1], &s, 1, pe);    /* put, offset +1 */
    outbuf[i] = s;
  }
}

/* The put's source scalar `s` is also stored to outbuf[i] afterwards. It must
 * keep its value: the buffer gets a copy at the put, and outbuf still reads `s`.
 */

/* CHECK-LABEL: cir.func {{.*}}@run_affine_multi_op
 *   Three aggregation buffers (two gathered gets + one scattered put).
 * CHECK-COUNT-2: cir.alloca {{.*}}"shmem_agg_buf"
 * CHECK: %[[BUF:.*]] = cir.alloca {{.*}}"shmem_agg_buf"
 * CHECK: %[[S:.*]] = cir.alloca !s16i, !cir.ptr<!s16i>, ["s", init]
 * CHECK: cir.store {{.*}}, %[[S]] : !s16i
 * CHECK: %[[COPY:.*]] = cir.load %[[S]]
 * CHECK: %[[ELEM:.*]] = cir.ptr_stride %[[BUF]]
 * CHECK-NEXT: cir.store %[[COPY]], %[[ELEM]]
 * CHECK-NEXT: %[[V:.*]] = cir.load align(2) %[[S]]
 * CHECK: cir.store align(2) %[[V]]
 */
