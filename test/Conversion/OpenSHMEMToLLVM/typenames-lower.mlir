// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | FileCheck %s

// The runtime symbol must keep the signedness of the C type, and bitwise
// operations exist only for unsigned and fixed-width types.

func.func @reductions(
    %team: !openshmem.team, %n: index,
    %s: memref<?xi32, #openshmem.symmetric_memory>,
    %u: memref<?xui32, #openshmem.symmetric_memory>,
    %c: memref<?xi8, #openshmem.symmetric_memory>) {
  %0 = openshmem.maxreduce(%team, %s, %s, %n) : !openshmem.team, memref<?xi32, #openshmem.symmetric_memory>, memref<?xi32, #openshmem.symmetric_memory>, index -> i32
  %1 = openshmem.maxreduce(%team, %u, %u, %n) : !openshmem.team, memref<?xui32, #openshmem.symmetric_memory>, memref<?xui32, #openshmem.symmetric_memory>, index -> i32
  %2 = openshmem.minreduce(%team, %c, %c, %n) : !openshmem.team, memref<?xi8, #openshmem.symmetric_memory>, memref<?xi8, #openshmem.symmetric_memory>, index -> i32
  %3 = openshmem.orreduce(%team, %s, %s, %n) : !openshmem.team, memref<?xi32, #openshmem.symmetric_memory>, memref<?xi32, #openshmem.symmetric_memory>, index -> i32
  func.return
}
// CHECK-LABEL: func.func @reductions
// CHECK: llvm.call @shmem_int_max_reduce(
// CHECK: llvm.call @shmem_uint_max_reduce(
// CHECK: llvm.call @shmem_schar_min_reduce(
// CHECK: llvm.call @shmem_uint_or_reduce(

func.func @atomics(%d: memref<?xi64, #openshmem.symmetric_memory>, %v: i64, %pe: i32) {
  openshmem.atomic_or(%d, %v, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  openshmem.atomic_add(%d, %v, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i64, i32
  func.return
}
// CHECK-LABEL: func.func @atomics
// CHECK: llvm.call @shmem_ulong_atomic_or(
// CHECK: llvm.call @shmem_long_atomic_add(
