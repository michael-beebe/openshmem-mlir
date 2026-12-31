// RUN: shmem-mlir-opt --openshmem-remote-update-combining %s | FileCheck %s

func.func @dedup_atomic_or(
    %dest: memref<?xi64, #openshmem.symmetric_memory>,
    %pe: i32) {
  %c1 = arith.constant 1 : i64
  openshmem.atomic_or(%dest, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_or(%dest, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @dedup_atomic_or
// CHECK-COUNT-1: openshmem.atomic_or(

func.func @do_not_cross_barrier(
    %dest: memref<?xi64, #openshmem.symmetric_memory>,
    %pe: i32) {
  %c1 = arith.constant 1 : i64
  openshmem.atomic_or(%dest, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.barrier_all
  openshmem.atomic_or(%dest, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @do_not_cross_barrier
// CHECK-COUNT-2: openshmem.atomic_or(

func.func @bucket_combine_atomic_or(
    %dest_a: memref<?xi64, #openshmem.symmetric_memory>,
    %dest_b: memref<?xi64, #openshmem.symmetric_memory>,
    %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c4 = arith.constant 4 : i64
  openshmem.atomic_or(%dest_a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_or(%dest_b, %c4, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_or(%dest_a, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @bucket_combine_atomic_or
// CHECK: %[[C3:.*]] = arith.constant 3 : i64
// CHECK: openshmem.atomic_or(%arg0, %[[C3]], %arg2)
// CHECK: openshmem.atomic_or(%arg1, %{{.*}}, %arg2)
// CHECK-NOT: openshmem.atomic_or(
// CHECK: return

// set 1, set 2, set 1 leaves 1; dropping the last one would leave 2.
func.func @set_changed_in_between(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_set(%a, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @set_changed_in_between
// CHECK-COUNT-3: openshmem.atomic_set(

// %a and %b may be the same address.
func.func @set_may_alias(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_set(%b, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @set_may_alias
// CHECK-COUNT-3: openshmem.atomic_set(

func.func @set_repeated(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @set_repeated
// CHECK: openshmem.atomic_set(
// CHECK-NOT: openshmem.atomic_set(
// CHECK: return

func.func @set_then_or(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_or(%a, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_set(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @set_then_or
// CHECK: openshmem.atomic_set(
// CHECK: openshmem.atomic_or(
// CHECK: openshmem.atomic_set(

// A set between two ORs of one target decides which bits survive.
func.func @or_set_or(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_or(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_set(%b, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_or(%a, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @or_set_or
// CHECK: openshmem.atomic_or(
// CHECK: openshmem.atomic_set(
// CHECK: openshmem.atomic_or(

// Ordering points and unknown calls end a run.
func.func @do_not_cross_quiet(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_or(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.quiet
  openshmem.atomic_or(%a, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @do_not_cross_quiet
// CHECK-COUNT-2: openshmem.atomic_or(

func.func private @unknown()
func.func @do_not_cross_call(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_or(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.call @unknown() : () -> ()
  openshmem.atomic_or(%a, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @do_not_cross_call
// CHECK-COUNT-2: openshmem.atomic_or(

func.func @do_not_cross_store(%a: memref<?xi64, #openshmem.symmetric_memory>, %b: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32, %m: memref<i64>) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.atomic_or(%a, %c1, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  memref.store %c1, %m[] : memref<i64>
  openshmem.atomic_or(%a, %c2, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @do_not_cross_store
// CHECK-COUNT-2: openshmem.atomic_or(

// The context form has the value one operand further on.
func.func @ctx_or(%ctx: !openshmem.ctx, %a: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  openshmem.ctx_atomic_or(%ctx, %a, %c1, %pe) : !openshmem.ctx, memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.ctx_atomic_or(%ctx, %a, %c2, %pe) : !openshmem.ctx, memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}

// CHECK-LABEL: func.func @ctx_or
// CHECK: %[[C3:.*]] = arith.constant 3 : i64
// CHECK: openshmem.ctx_atomic_or(%arg0, %arg1, %[[C3]], %arg2)
// CHECK-NOT: openshmem.ctx_atomic_or(
// CHECK: return
