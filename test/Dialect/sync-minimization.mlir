// RUN: shmem-mlir-opt --openshmem-sync-minimization %s | FileCheck %s

func.func @remove_redundant_syncs() {
  openshmem.quiet
  openshmem.quiet
  openshmem.barrier_all
  openshmem.barrier_all
  openshmem.quiet
  openshmem.barrier_all
  func.return
}

// CHECK-LABEL: func.func @remove_redundant_syncs
// CHECK-COUNT-2: openshmem.barrier_all
// CHECK-NOT: openshmem.quiet
