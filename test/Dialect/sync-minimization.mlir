// RUN: shmem-mlir-opt --openshmem-sync-minimization %s | FileCheck %s
// RUN: shmem-mlir-opt --openshmem-sync-minimization=aligned-barriers=true %s | FileCheck %s --check-prefix=ALIGNED

func.func @remove_redundant_syncs() {
  openshmem.quiet
  openshmem.quiet
  openshmem.barrier_all
  openshmem.barrier_all
  openshmem.quiet
  openshmem.barrier_all
  func.return
}

// A quiet before a quiet or a barrier_all is redundant on this PE alone. Dropping
// a barrier is not: it must be dropped on every PE (aligned-barriers).
// CHECK-LABEL: func.func @remove_redundant_syncs
// CHECK-NOT: openshmem.quiet
// CHECK-COUNT-3: openshmem.barrier_all
// CHECK-NOT: openshmem.quiet

// ALIGNED-LABEL: func.func @remove_redundant_syncs
// ALIGNED-NOT: openshmem.quiet
// ALIGNED-COUNT-2: openshmem.barrier_all
// ALIGNED-NOT: openshmem.
