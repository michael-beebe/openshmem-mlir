// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --allow-unregistered-dialect | FileCheck %s
// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem=scalar-rma-ops=true --allow-unregistered-dialect | FileCheck %s

#include <shmem.h>

/* No pattern converts the context form of g: it stays a library call, and its
 * declaration stays with it. */
int ctx_g(int *a) { return shmem_ctx_int_g(SHMEM_CTX_DEFAULT, a, 1); }
/* CHECK: cir.func private @shmem_ctx_int_g(
 * CHECK-LABEL: cir.func {{.*}}@ctx_g(
 * CHECK: cir.call @shmem_ctx_int_g(
 */

/* Unsigned element types survive, so that max compares them as unsigned. */
void reduce(unsigned *u, int *s) {
  shmem_uint_max_reduce(SHMEM_TEAM_WORLD, u, u, 1);
  shmem_int_max_reduce(SHMEM_TEAM_WORLD, s, s, 1);
}
/* CHECK-LABEL: cir.func {{.*}}@reduce(
 * CHECK: openshmem.maxreduce({{.*}}memref<?xui32,
 * CHECK: openshmem.maxreduce({{.*}}memref<?xi32,
 */
