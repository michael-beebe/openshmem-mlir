// RUN: shmem-mlir-opt %s --split-input-file --convert-openshmem-to-llvm | FileCheck %s \
// RUN:   --implicit-check-not=openshmem. --implicit-check-not=unrealized_conversion_cast --implicit-check-not='llvm.call @shmem_'

// No LLVM operation or type has loaded the LLVM dialect before verification.
// CHECK: module attributes {{.*}} {
// CHECK-NEXT: }
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {}
// -----
module attributes {llvm.target_triple = "i386-unknown-linux-gnu", llvm.data_layout = "e-p:32:32",
                   openshmem.c_abi = {size_t_bits = 32, team_type = i64}} {
  // CHECK: llvm.func @shmem_int_max_reduce(i64, !llvm.ptr, !llvm.ptr, i32) -> i32
  // CHECK-LABEL: llvm.func @small(
  // CHECK: llvm.call @shmem_int_put(%arg1, %arg2, %arg3, %arg4) : (!llvm.ptr, !llvm.ptr, i32, i32) -> ()
  // CHECK-NEXT: %[[RC:.*]] = llvm.call @shmem_int_max_reduce(%arg0, %arg1, %arg2, %arg3) : (i64, !llvm.ptr, !llvm.ptr, i32) -> i32
  // CHECK-NEXT: llvm.store %[[RC]], %arg5
  // CHECK-NEXT: llvm.return %[[RC]]
  llvm.func @small(%team: i64, %d: !llvm.ptr, %s: !llvm.ptr, %n: i32, %pe: i32, %status: !llvm.ptr) -> i32 {
    openshmem.c_put(%d, %s, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i32, i32) -> ()
    %rc = openshmem.c_max_reduce(%team, %d, %s, %n) {kind = "int"} : (i64, !llvm.ptr, !llvm.ptr, i32) -> i32
    llvm.store %rc, %status : i32, !llvm.ptr
    llvm.return %rc : i32
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  // CHECK-LABEL: llvm.func @wide(
  // CHECK: %[[N:.*]] = llvm.mlir.constant(4294967297 : i64)
  // CHECK-NEXT: llvm.call @shmem_uint_max_reduce(%arg0, %arg1, %arg2, %[[N]]) : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
  // CHECK-NEXT: llvm.return
  llvm.func @wide(%team: i32, %d: !llvm.ptr, %s: !llvm.ptr) {
    %n = llvm.mlir.constant(4294967297 : i64) : i64
    %unused = openshmem.c_max_reduce(%team, %d, %s, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
  // CHECK-LABEL: llvm.func @disconnected(
  // CHECK: llvm.return
  // CHECK: llvm.call @shmem_int_put(%arg0, %arg1, %arg2, %arg3)
  // CHECK-NEXT: llvm.return
  llvm.func @disconnected(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pe: i32) {
    llvm.return
  ^dead:
    openshmem.c_put(%d, %s, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  // CHECK-LABEL: llvm.func @reuse(
  // CHECK: %[[F:.*]] = llvm.mlir.addressof @shmem_int_get
  // CHECK: llvm.call @shmem_int_get(%arg0, %arg1, %arg2, %arg3) : (!llvm.ptr {llvm.noundef}, !llvm.ptr, i64, i32) -> ()
  // CHECK: llvm.return %[[F]]
  llvm.func @reuse(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pe: i32) -> !llvm.ptr {
    %f = llvm.mlir.addressof @shmem_int_get : !llvm.ptr
    openshmem.c_get(%d, %s, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return %f : !llvm.ptr
  }
  // CHECK: llvm.func @shmem_int_get(!llvm.ptr {llvm.noundef}, !llvm.ptr, i64, i32)
  llvm.func @shmem_int_get(!llvm.ptr {llvm.noundef}, !llvm.ptr, i64, i32) attributes {passthrough = [["target-cpu", "x86-64"]]}
}
