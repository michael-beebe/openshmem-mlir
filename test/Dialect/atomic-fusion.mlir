// RUN: shmem-mlir-opt --openshmem-fuse-atomics %s | FileCheck %s

func.func @fetch_add_zero_to_fetch(%dest: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) -> i64 {
  %zero = arith.constant 0 : i64
  %old = openshmem.atomic_fetch_add(%dest, %zero, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32 -> i64
  func.return %old : i64
}

// CHECK-LABEL: func.func @fetch_add_zero_to_fetch
// CHECK-NOT: openshmem.atomic_fetch_add
// CHECK: %[[OLD:.*]] = openshmem.atomic_fetch(
// CHECK: return %[[OLD]]

func.func @unused_fetch_add_to_add(%dest: memref<?xi64, #openshmem.symmetric_memory>, %value: i64, %pe: i32) {
  %old = openshmem.atomic_fetch_add(%dest, %value, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32 -> i64
  func.return
}

// CHECK-LABEL: func.func @unused_fetch_add_to_add
// CHECK-NOT: openshmem.atomic_fetch_add
// CHECK: openshmem.atomic_add(

func.func @fetch_add_one_to_fetch_inc(%dest: memref<?xi64, #openshmem.symmetric_memory>, %pe: i32) -> i64 {
  %one = arith.constant 1 : i64
  %old = openshmem.atomic_fetch_add(%dest, %one, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32 -> i64
  func.return %old : i64
}

// CHECK-LABEL: func.func @fetch_add_one_to_fetch_inc
// CHECK-NOT: openshmem.atomic_fetch_add
// CHECK: %[[OLD:.*]] = openshmem.atomic_fetch_inc(
// CHECK: return %[[OLD]]

func.func @unused_fetch_or_to_or(%dest: memref<?xi32, #openshmem.symmetric_memory>, %value: i32, %pe: i32) {
  %old = openshmem.atomic_fetch_or(%dest, %value, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32 -> i32
  func.return
}

// CHECK-LABEL: func.func @unused_fetch_or_to_or
// CHECK-NOT: openshmem.atomic_fetch_or
// CHECK: openshmem.atomic_or(

func.func @fuse_consecutive_atomic_add(%dest: memref<?xi32, #openshmem.symmetric_memory>, %pe: i32) {
  %c2 = arith.constant 2 : i32
  %c3 = arith.constant 3 : i32
  openshmem.atomic_add(%dest, %c2, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  openshmem.atomic_add(%dest, %c3, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  func.return
}

// CHECK-LABEL: func.func @fuse_consecutive_atomic_add
// CHECK-COUNT-1: openshmem.atomic_add(
// CHECK-NOT: openshmem.atomic_add(%arg0, %c2
// CHECK-NOT: openshmem.atomic_add(%arg0, %c3

func.func @fuse_mixed_add_inc(%dest: memref<?xi32, #openshmem.symmetric_memory>, %pe: i32) {
  %c2 = arith.constant 2 : i32
  openshmem.atomic_add(%dest, %c2, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  openshmem.atomic_inc(%dest, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32
  func.return
}

// CHECK-LABEL: func.func @fuse_mixed_add_inc
// CHECK-COUNT-1: openshmem.atomic_add(
// CHECK-NOT: openshmem.atomic_inc(

func.func @fuse_consecutive_atomic_or(%dest: memref<?xi32, #openshmem.symmetric_memory>, %pe: i32) {
  %c5 = arith.constant 5 : i32
  %c10 = arith.constant 10 : i32
  openshmem.atomic_or(%dest, %c5, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  openshmem.atomic_or(%dest, %c10, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  func.return
}

// CHECK-LABEL: func.func @fuse_consecutive_atomic_or
// CHECK-COUNT-1: openshmem.atomic_or(

func.func @erase_xor_zero_chain(%dest: memref<?xi32, #openshmem.symmetric_memory>, %pe: i32) {
  %c3 = arith.constant 3 : i32
  openshmem.atomic_xor(%dest, %c3, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  openshmem.atomic_xor(%dest, %c3, %pe) : memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  func.return
}

// CHECK-LABEL: func.func @erase_xor_zero_chain
// CHECK-NOT: openshmem.atomic_xor(

func.func @fuse_ctx_add_inc(%ctx: !openshmem.ctx, %dest: memref<?xi32, #openshmem.symmetric_memory>, %pe: i32) {
  %c4 = arith.constant 4 : i32
  openshmem.ctx_atomic_add(%ctx, %dest, %c4, %pe) : !openshmem.ctx, memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  openshmem.ctx_atomic_inc(%ctx, %dest, %pe) : !openshmem.ctx, memref<?xi32, #openshmem.symmetric_memory>, i32
  func.return
}

// CHECK-LABEL: func.func @fuse_ctx_add_inc
// CHECK-COUNT-1: openshmem.ctx_atomic_add(
// CHECK-NOT: openshmem.ctx_atomic_inc(

func.func @fuse_ctx_or_chain(%ctx: !openshmem.ctx, %dest: memref<?xi32, #openshmem.symmetric_memory>, %pe: i32) {
  %c1 = arith.constant 1 : i32
  %c6 = arith.constant 6 : i32
  openshmem.ctx_atomic_or(%ctx, %dest, %c1, %pe) : !openshmem.ctx, memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  openshmem.ctx_atomic_or(%ctx, %dest, %c6, %pe) : !openshmem.ctx, memref<?xi32, #openshmem.symmetric_memory>, i32, i32
  func.return
}

// CHECK-LABEL: func.func @fuse_ctx_or_chain
// CHECK-COUNT-1: openshmem.ctx_atomic_or(
