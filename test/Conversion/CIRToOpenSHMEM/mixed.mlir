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

  // CHECK-LABEL: cir.func @disconnected(
  // CHECK: cir.return
  // CHECK-NEXT: ^bb
  // CHECK-NOT: cir.call
  // CHECK: openshmem.c_put(
  // CHECK-NEXT: cir.return
  cir.func @disconnected(%d: !p, %s: !p, %n: !n, %pe: !s) {
    cir.return
  ^unreachable:
    cir.call @shmem_int_put(%d, %s, %n, %pe) : (!p, !p, !n, !s) -> ()
    cir.return
  }

  // CHECK-LABEL: module @inner
  // CHECK-SAME: openshmem.c_abi = {size_t_bits = 32 : i32}
  // CHECK: openshmem.c_get(
  module @inner attributes {cir.triple = "i386-unknown-linux-gnu", llvm.data_layout = "e-p:32:32"} {
    cir.func private @shmem_int_get(!p, !p, !cir.int<u, 32>, !s)
    cir.func @transfer(%d: !p, %s: !p, %n: !cir.int<u, 32>, %pe: !s) {
      cir.call @shmem_int_get(%d, %s, %n, %pe) : (!p, !p, !cir.int<u, 32>, !s) -> ()
      cir.return
    }
  }

  func.func private @shmem_info_get_name(!llvm.ptr)
  func.func private @shmem_info_get_version(!llvm.ptr, !llvm.ptr)
  func.func private @shmem_team_get_config(!llvm.ptr, i64, !llvm.ptr) -> i32
  func.func private @shmem_calloc()
  func.func private @shmem_realloc()
  func.func private @shmem_align()
  func.func private @shmem_barrier()
  func.func private @shmem_float_get(!llvm.ptr, !llvm.ptr, i64, i32)
  func.func private @shmem_put32(!llvm.ptr, !llvm.ptr, i64, i32)
  func.func private @shmem_iput32()
  func.func private @shmem_ctx_iget64()
  func.func private @shmem_int_atomic_add(!llvm.ptr, i32, i32)
  func.func private @shmem_atomic_and(!llvm.ptr, i32, i32)
  func.func private @shmem_ctx_atomic_and(!llvm.ptr, !llvm.ptr, i32, i32)
  func.func private @shmem_put_signal()
  func.func private @shmem_vendor_put()
  // CHECK-LABEL: func.func @annotations(
  func.func @annotations(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pe: i32) {
    // CHECK: call @shmem_info_get_name({{.*}}) {openshmem.api_call = "shmem_info_get_name", openshmem.category = 0 : i32}
    // CHECK: call @shmem_info_get_version({{.*}}) {openshmem.api_call = "shmem_info_get_version", openshmem.category = 0 : i32}
    // CHECK: call @shmem_team_get_config({{.*}}) {openshmem.api_call = "shmem_team_get_config", openshmem.category = 6 : i32}
    func.call @shmem_info_get_name(%d) : (!llvm.ptr) -> ()
    func.call @shmem_info_get_version(%d, %s) : (!llvm.ptr, !llvm.ptr) -> ()
    %rc = func.call @shmem_team_get_config(%s, %n, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i32
    // CHECK: call @shmem_calloc() {openshmem.api_call = "shmem_calloc", openshmem.category = 1 : i32}
    // CHECK: call @shmem_realloc() {openshmem.api_call = "shmem_realloc", openshmem.category = 1 : i32}
    // CHECK: call @shmem_align() {openshmem.api_call = "shmem_align", openshmem.category = 1 : i32}
    // CHECK: call @shmem_barrier() {openshmem.api_call = "shmem_barrier", openshmem.category = 5 : i32}
    func.call @shmem_calloc() : () -> ()
    func.call @shmem_realloc() : () -> ()
    func.call @shmem_align() : () -> ()
    func.call @shmem_barrier() : () -> ()
    // CHECK: call @shmem_float_get({{.*}}) {openshmem.api_call = "shmem_float_get", openshmem.category = 2 : i32}
    // CHECK: call @shmem_put32({{.*}}) {openshmem.api_call = "shmem_put32", openshmem.category = 2 : i32}
    // CHECK: call @shmem_iput32() {openshmem.api_call = "shmem_iput32", openshmem.category = 2 : i32}
    // CHECK: call @shmem_ctx_iget64() {openshmem.api_call = "shmem_ctx_iget64", openshmem.category = 2 : i32}
    // CHECK: call @shmem_int_atomic_add({{.*}}) {openshmem.api_call = "shmem_int_atomic_add", openshmem.category = 3 : i32}
    // CHECK: call @shmem_atomic_and({{.*}}) {openshmem.api_call = "shmem_atomic_and", openshmem.category = 3 : i32}
    // CHECK: call @shmem_ctx_atomic_and({{.*}}) {openshmem.api_call = "shmem_ctx_atomic_and", openshmem.category = 3 : i32}
    // CHECK: call @shmem_put_signal() {openshmem.api_call = "shmem_put_signal", openshmem.category = 2 : i32}
    // CHECK: call @shmem_vendor_put() : () -> ()
    func.call @shmem_float_get(%d, %s, %n, %pe) : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    func.call @shmem_put32(%d, %s, %n, %pe) : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    func.call @shmem_iput32() : () -> ()
    func.call @shmem_ctx_iget64() : () -> ()
    func.call @shmem_int_atomic_add(%d, %pe, %pe) : (!llvm.ptr, i32, i32) -> ()
    func.call @shmem_atomic_and(%d, %pe, %pe) : (!llvm.ptr, i32, i32) -> ()
    func.call @shmem_ctx_atomic_and(%s, %d, %pe, %pe) : (!llvm.ptr, !llvm.ptr, i32, i32) -> ()
    func.call @shmem_put_signal() : () -> ()
    func.call @shmem_vendor_put() : () -> ()
    return
  }
}
