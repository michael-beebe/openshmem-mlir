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
// CHECK-NOT: openshmem.atomic_or(%arg0, %{{.*}}, %arg2)
