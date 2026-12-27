// RUN: shmem-mlir-opt %s --openshmem-recognition --convert-cir-to-openshmem | FileCheck %s

!s = !cir.int<s, 32>
!p = !cir.ptr<!s>
!n = !cir.int<u, 64>

// CHECK: openshmem.c_abi = {size_t_bits = 64 : i32, team_type = !llvm.ptr}
module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64 : i32, team_type = !llvm.ptr}} {
  // CHECK-LABEL: llvm.func @existing(
  // CHECK: openshmem.c_max_reduce(
  llvm.func @existing(%team: !llvm.ptr, %d: !llvm.ptr, %s: !llvm.ptr, %n: i64) -> i32 {
    %rc = openshmem.c_max_reduce(%team, %d, %s, %n) {kind = "int"} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return %rc : i32
  }
  cir.func private @shmem_int_put(!p, !p, !n, !s)
  // CHECK-LABEL: cir.func @transfer(
  // CHECK: openshmem.c_put(
  cir.func @transfer(%d: !p, %s: !p, %n: !n, %pe: !s) {
    cir.call @shmem_int_put(%d, %s, %n, %pe) : (!p, !p, !n, !s) -> ()
    cir.return
  }

  func.func private @shmem_calloc()
  func.func private @shmem_realloc()
  func.func private @shmem_align()
  func.func private @shmem_barrier()
  // CHECK-LABEL: func.func @annotations(
  func.func @annotations() {
    // CHECK: call @shmem_calloc() {openshmem.api_call = "shmem_calloc", openshmem.category = 1 : i32}
    // CHECK: call @shmem_realloc() {openshmem.api_call = "shmem_realloc", openshmem.category = 1 : i32}
    // CHECK: call @shmem_align() {openshmem.api_call = "shmem_align", openshmem.category = 1 : i32}
    // CHECK: call @shmem_barrier() {openshmem.api_call = "shmem_barrier", openshmem.category = 5 : i32}
    func.call @shmem_calloc() : () -> ()
    func.call @shmem_realloc() : () -> ()
    func.call @shmem_align() : () -> ()
    func.call @shmem_barrier() : () -> ()
    return
  }
}
