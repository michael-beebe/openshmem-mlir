// RUN: shmem-mlir-opt %s | shmem-mlir-opt | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | FileCheck %s

// p and g keep the typed single-element runtime call.
func.func @scalar(%d: memref<?xf32, #openshmem.symmetric_memory>,
                  %s: memref<?xi64, #openshmem.symmetric_memory>,
                  %v: f32, %pe: i32) {
  openshmem.p(%d, %v, %pe) : memref<?xf32, #openshmem.symmetric_memory>, f32, i32
  %0 = openshmem.g(%s, %pe) : memref<?xi64, #openshmem.symmetric_memory>, i32 -> i64
  func.return
}
// ROUNDTRIP: openshmem.p(%{{.*}}, %{{.*}}, %{{.*}}) : memref<?xf32, #openshmem.symmetric_memory>, f32, i32
// ROUNDTRIP: openshmem.g(%{{.*}}, %{{.*}}) : memref<?xi64, #openshmem.symmetric_memory>, i32 -> i64
// CHECK-LABEL: func.func @scalar
// CHECK: llvm.call @shmem_float_p(%{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, f32, i32) -> ()
// CHECK: llvm.call @shmem_long_g(%{{.*}}, %{{.*}}) : (!llvm.ptr, i32) -> i64

// ROUNDTRIP: openshmem.malloc(%{{.*}}) : ui64
func.func @malloc_size_t(%n: ui64) {
  %0 = openshmem.malloc(%n) : ui64 -> memref<?xi8, #openshmem.symmetric_memory>
  func.return
}
// CHECK-LABEL: func.func @malloc_size_t
// CHECK: llvm.call @shmem_malloc(%{{.*}}) : (i64) -> !llvm.ptr
