// RUN: shmem-mlir-opt %s --convert-cir-to-openshmem | FileCheck %s --implicit-check-not=openshmem.region
// RUN: shmem-mlir-opt %s --convert-cir-to-openshmem --cir-to-llvm --convert-openshmem-to-llvm | FileCheck %s --check-prefix=LLVM

!s = !cir.int<s, 32>
!n = !cir.int<u, 64>
!p = !cir.ptr<!s>
!fn = !cir.ptr<!cir.func<() -> !s>>

module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64"} {
  // CHECK: cir.func private @shmem_my_pe()
  // LLVM: llvm.func @shmem_my_pe() -> i32
  cir.func private @shmem_my_pe() -> !s
  cir.func private @shmem_vendor_put()
  cir.func private @pshmem_init()
  cir.func private @shmem_init() alias(@pshmem_init)
  cir.func @shmem_n_pes() -> !s {
    %one = cir.const #cir.int<1> : !s
    cir.return %one : !s
  }
  cir.func private @shmem_finalize()
  cir.func private @shmem_int_max_reduce(!s, !p, !p, !n) -> !s
  // CHECK-LABEL: cir.func @uses(
  // LLVM-LABEL: llvm.func @uses(
  // LLVM: llvm.call @shmem_init()
  // LLVM: llvm.call @shmem_n_pes()
  // LLVM: llvm.call @shmem_vendor_put()
  // LLVM: %[[FP:[0-9]+]] = llvm.mlir.addressof @shmem_my_pe
  // LLVM: llvm.call %[[FP]]()
  // LLVM: %[[PE:[0-9]+]] = llvm.call @shmem_my_pe()
  // LLVM-NEXT: llvm.call @shmem_my_pe()
  // LLVM-NEXT: llvm.call @shmem_finalize()
  // LLVM-NEXT: llvm.return %[[PE]]
  cir.func @uses() -> !s {
    // CHECK: cir.call @shmem_init()
    // CHECK: cir.call @shmem_n_pes()
    // CHECK: cir.call @shmem_vendor_put()
    cir.call @shmem_init() : () -> ()
    %n = cir.call @shmem_n_pes() : () -> !s
    cir.call @shmem_vendor_put() : () -> ()
    // CHECK: %[[FP:[0-9]+]] = cir.get_global @shmem_my_pe
    // CHECK: cir.call %[[FP]]()
    %fp = cir.get_global @shmem_my_pe : !fn
    %a = cir.call %fp() : (!fn) -> !s
    // CHECK: %[[PE:[0-9]+]] = openshmem.my_pe : i32
    // CHECK: %[[RESULT:[0-9]+]] = builtin.unrealized_conversion_cast %[[PE]]
    // CHECK: openshmem.my_pe : i32
    // CHECK: openshmem.finalize
    // CHECK: cir.return %[[RESULT]]
    %pe = cir.call @shmem_my_pe() : () -> !s
    %unused = cir.call @shmem_my_pe() : () -> !s
    cir.call @shmem_finalize() : () -> ()
    cir.return %pe : !s
  }
  // CHECK-LABEL: cir.func @wide(
  // LLVM-LABEL: llvm.func @wide(
  // LLVM: %[[COUNT:[0-9]+]] = llvm.mlir.constant(4294967296 : i64)
  // LLVM: %[[RC:[0-9]+]] = llvm.call @shmem_int_max_reduce(%arg0, %arg1, %arg2, %[[COUNT]]) : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
  // LLVM-NEXT: llvm.return %[[RC]]
  cir.func @wide(%team: !s, %d: !p, %s: !p) -> !s {
    // CHECK: cir.const #cir.int<4294967296>
    // CHECK: openshmem.c_max_reduce({{.*}}) {kind = "int"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    %n = cir.const #cir.int<4294967296> : !n
    %rc = cir.call @shmem_int_max_reduce(%team, %d, %s, %n) : (!s, !p, !p, !n) -> !s
    cir.return %rc : !s
  }
}
