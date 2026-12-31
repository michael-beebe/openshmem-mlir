// RUN: openshmem-opt %s --convert-openshmem-to-llvm | FileCheck %s

// openshmem.runtime_prefix applies to the calls the lowering emits. Functions
// the module brings along keep their names and bodies, even ones spelled
// shmem_*, and even when the prefixed name is already declared.

module attributes {openshmem.runtime_prefix = "nvshmem_"} {
  llvm.func @nvshmem_quiet()
  llvm.func @shmem_quiet() { llvm.return }
  llvm.func @shmem_user_helper() { llvm.call @shmem_quiet() : () -> () llvm.return }
  func.func @f() {
    openshmem.quiet
    openshmem.barrier_all
    llvm.call @shmem_user_helper() : () -> ()
    func.return
  }
}
// CHECK-DAG: llvm.func @nvshmem_barrier_all()
// CHECK-DAG: llvm.func @nvshmem_quiet()
// CHECK: llvm.func @shmem_quiet() {
// CHECK: llvm.func @shmem_user_helper() {
// CHECK-NEXT: llvm.call @shmem_quiet()
// CHECK-LABEL: func.func @f
// CHECK: llvm.call @nvshmem_quiet()
// CHECK: llvm.call @nvshmem_barrier_all()
// CHECK: llvm.call @shmem_user_helper()
