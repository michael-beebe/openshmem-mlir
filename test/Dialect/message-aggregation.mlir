// RUN: shmem-mlir-opt --openshmem-message-aggregation %s | FileCheck %s

func.func @aggregate_putmem(
    %remote: memref<?xi8, #openshmem.symmetric_memory>,
    %local: memref<64xi8>,
    %pe: i32) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index

  %r0 = openshmem.offset(%remote, %c0) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %r1 = openshmem.offset(%remote, %c4) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>

  %l0 = memref.subview %local[0] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 0>>
  %l1 = memref.subview %local[4] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 4>>

  openshmem.putmem(%r0, %l0, %c4, %pe) : memref<?xi8, #openshmem.symmetric_memory>, memref<4xi8, strided<[1], offset: 0>>, index, i32
  openshmem.putmem(%r1, %l1, %c4, %pe) : memref<?xi8, #openshmem.symmetric_memory>, memref<4xi8, strided<[1], offset: 4>>, index, i32
  func.return
}

// CHECK-LABEL: func.func @aggregate_putmem
// CHECK-COUNT-1: openshmem.putmem(

func.func @aggregate_getmem(
    %local: memref<64xi8>,
    %remote: memref<?xi8, #openshmem.symmetric_memory>,
    %pe: i32) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index

  %r0 = openshmem.offset(%remote, %c0) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %r1 = openshmem.offset(%remote, %c4) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>

  %l0 = memref.subview %local[0] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 0>>
  %l1 = memref.subview %local[4] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 4>>

  openshmem.getmem(%l0, %r0, %c4, %pe) : memref<4xi8, strided<[1], offset: 0>>, memref<?xi8, #openshmem.symmetric_memory>, index, i32
  openshmem.getmem(%l1, %r1, %c4, %pe) : memref<4xi8, strided<[1], offset: 4>>, memref<?xi8, #openshmem.symmetric_memory>, index, i32
  func.return
}

// CHECK-LABEL: func.func @aggregate_getmem
// CHECK-COUNT-1: openshmem.getmem(

func.func @aggregate_typed_put(
    %remote: memref<?xi32, #openshmem.symmetric_memory>,
    %local: memref<16xi32>,
    %pe: i32) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index

  %r0 = openshmem.offset(%remote, %c0) : memref<?xi32, #openshmem.symmetric_memory>, index -> memref<?xi32, #openshmem.symmetric_memory>
  %r1 = openshmem.offset(%remote, %c2) : memref<?xi32, #openshmem.symmetric_memory>, index -> memref<?xi32, #openshmem.symmetric_memory>

  %l0 = memref.subview %local[0] [2] [1] : memref<16xi32> to memref<2xi32, strided<[1], offset: 0>>
  %l1 = memref.subview %local[2] [2] [1] : memref<16xi32> to memref<2xi32, strided<[1], offset: 2>>

  openshmem.put(%r0, %l0, %c2, %pe) : memref<?xi32, #openshmem.symmetric_memory>, memref<2xi32, strided<[1], offset: 0>>, index, i32
  openshmem.put(%r1, %l1, %c2, %pe) : memref<?xi32, #openshmem.symmetric_memory>, memref<2xi32, strided<[1], offset: 2>>, index, i32
  func.return
}

// CHECK-LABEL: func.func @aggregate_typed_put
// CHECK-COUNT-1: openshmem.put(
