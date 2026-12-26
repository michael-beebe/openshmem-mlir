// RUN: shmem-mlir-opt %s --mlir-print-op-generic \
// RUN:   | mlir-opt --allow-unregistered-dialect --gpu-kernel-outlining \
// RUN:   | shmem-mlir-opt --convert-openshmem-to-llvm | FileCheck %s

// CHECK-NOT: llvm.func @shmemg_quiet
// CHECK-LABEL: func.func @host
// CHECK: gpu.launch_func
// CHECK-LABEL: gpu.module
// CHECK: llvm.func @shmemg_quiet() attributes {convergent}
// CHECK: gpu.func
// CHECK: llvm.call @shmemg_quiet() {convergent}
func.func @host() {
  %one = arith.constant 1 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %one, %gy = %one, %gz = %one)
             threads(%tx, %ty, %tz) in (%sx = %one, %sy = %one, %sz = %one) {
    openshmem.shmemg.quiet() : () -> ()
    gpu.terminator
  }
  return
}
