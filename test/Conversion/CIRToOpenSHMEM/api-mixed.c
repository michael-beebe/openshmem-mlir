// RUN: %cir_stage | ( ! shmem-mlir-opt --convert-cir-to-openshmem --allow-unregistered-dialect 2>&1 ) | FileCheck %s

/* The runtime prefix is a property of the module, so one module cannot call
 * both libraries: half of the calls would go to the wrong one. */
#include <shmem.h>
void nvshmem_barrier_all(void);
void both(void) { shmem_barrier_all(); nvshmem_barrier_all(); }
/* CHECK: error: {{.*}}module uses both OpenSHMEM ({{.*}}) and NVSHMEM (nvshmem_barrier_all)
 */
