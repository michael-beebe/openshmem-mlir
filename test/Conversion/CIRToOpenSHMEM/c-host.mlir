// RUN: shmem-mlir-opt %s --convert-cir-to-openshmem | FileCheck %s --implicit-check-not=openshmem.region \
// RUN:   --implicit-check-not='cir.call @shmem_int_' --implicit-check-not='openshmem.c_{{(put|get|max_reduce)}}'
// RUN: shmem-mlir-opt %s --convert-cir-to-openshmem --cir-to-llvm --convert-openshmem-to-llvm \
// RUN:   | FileCheck %s --check-prefix=LLVM --implicit-check-not='llvm.call @shmem_'

!s = !cir.int<s, 32>
!n = !cir.int<u, 64>
!p = !cir.ptr<!s>
!fn = !cir.ptr<!cir.func<() -> !s>>

// CHECK: openshmem.c_abi = {size_t_bits = 64 : i32, team_type = i32}
module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64 : i32}} {
  // CHECK: cir.func private @shmem_my_pe()
  // LLVM: llvm.func @shmem_my_pe() -> i32
  cir.func private @shmem_my_pe() -> !s
  cir.func private @shmem_vendor_put()
  cir.func private @shmem_barrier()
  cir.func private @pshmem_init()
  // CHECK: cir.func private @shmem_init() alias(@pshmem_init)
  // LLVM: llvm.func @shmem_init() attributes {aliasee = @pshmem_init,
  cir.func private @shmem_init() alias(@pshmem_init)
  // CHECK-LABEL: cir.func @shmem_n_pes() -> !s32i {
  // CHECK-NEXT: %[[ONE:[0-9]+]] = cir.const #cir.int<1> : !s32i
  // CHECK-NEXT: cir.return %[[ONE]] : !s32i
  // LLVM-LABEL: llvm.func @shmem_n_pes() -> i32 {
  // LLVM-NEXT: %[[ONE:[0-9]+]] = llvm.mlir.constant(1 : i32)
  // LLVM-NEXT: llvm.return %[[ONE]] : i32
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
  // LLVM: llvm.call @shmem_barrier()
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
    // CHECK: cir.call @shmem_barrier()
    cir.call @shmem_init() : () -> ()
    %n = cir.call @shmem_n_pes() : () -> !s
    cir.call @shmem_vendor_put() : () -> ()
    cir.call @shmem_barrier() : () -> ()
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
  cir.func private @shmem_int_put(!p, !p, !n, !s)
  cir.func private @shmem_int_get(!p, !p, !n, !s)
  // CHECK-LABEL: cir.func @exchange(
  // CHECK: openshmem.c_put(
  // CHECK: openshmem.c_get(
  // CHECK-NEXT: cir.return
  // LLVM-LABEL: llvm.func @exchange(
  // LLVM: llvm.call @shmem_int_put(%arg0, %arg1, %arg2, %arg3)
  // LLVM-NEXT: llvm.call @shmem_int_get(%arg1, %arg0, %arg2, %arg3)
  // LLVM-NEXT: llvm.return
  cir.func @exchange(%dst: !p, %src: !p, %n: !n, %pe: !s) {
    cir.call @shmem_int_put(%dst, %src, %n, %pe) : (!p, !p, !n, !s) -> ()
    cir.call @shmem_int_get(%src, %dst, %n, %pe) : (!p, !p, !n, !s) -> ()
    cir.return
  }
  // CHECK-LABEL: cir.func @disconnected(
  // CHECK: cir.return
  // CHECK-NEXT: ^bb
  // CHECK: openshmem.c_put(
  // CHECK-NEXT: cir.return
  // LLVM-LABEL: llvm.func @disconnected(
  // LLVM: llvm.return
  // LLVM-NEXT: ^bb
  // LLVM-NEXT: llvm.call @shmem_int_put(%arg0, %arg1, %arg2, %arg3)
  // LLVM-NEXT: llvm.return
  cir.func @disconnected(%d: !p, %s: !p, %n: !n, %pe: !s) {
    cir.return
  ^unreachable:
    cir.call @shmem_int_put(%d, %s, %n, %pe) : (!p, !p, !n, !s) -> ()
    cir.return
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
