// RUN: shmem-mlir-opt "--openshmem-message-aggregation=min-size=1 enable-get=true" %s | FileCheck %s
// RUN: shmem-mlir-opt --openshmem-message-aggregation %s | FileCheck %s --check-prefix=DEFAULT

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
// CHECK: %[[N:.*]] = arith.constant 8 : index
// CHECK: openshmem.putmem({{.*}}, %[[N]], %{{.*}})
// CHECK-NOT: openshmem.putmem(
// CHECK: return

// Below the default min-size, and gets are off by default.
// DEFAULT-LABEL: func.func @aggregate_putmem
// DEFAULT-COUNT-2: openshmem.putmem(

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
// CHECK: %[[N:.*]] = arith.constant 8 : index
// CHECK: openshmem.getmem({{.*}}, %[[N]], %{{.*}})
// CHECK-NOT: openshmem.getmem(
// CHECK: return

// Below the default min-size, and gets are off by default.
// DEFAULT-LABEL: func.func @aggregate_getmem
// DEFAULT-COUNT-2: openshmem.getmem(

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
// CHECK: %[[N:.*]] = arith.constant 4 : index
// CHECK: openshmem.put({{.*}}, %[[N]], %{{.*}})
// CHECK-NOT: openshmem.put(
// CHECK: return

// Below the default min-size, and gets are off by default.
// DEFAULT-LABEL: func.func @aggregate_typed_put
// DEFAULT-COUNT-2: openshmem.put(

// A gap: merging would overwrite bytes [4, 8), which nobody asked to transfer.
func.func @gap_put(
    %remote: memref<?xi8, #openshmem.symmetric_memory>,
    %local: memref<64xi8>,
    %pe: i32) {
  %c4 = arith.constant 4 : index
  %o0 = arith.constant 0 : index
  %r0 = openshmem.offset(%remote, %o0) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %l0 = memref.subview %local[0] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 0>>
  %o1 = arith.constant 8 : index
  %r1 = openshmem.offset(%remote, %o1) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %l1 = memref.subview %local[8] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 8>>
  openshmem.putmem(%r0, %l0, %c4, %pe) : memref<?xi8, #openshmem.symmetric_memory>, memref<4xi8, strided<[1], offset: 0>>, index, i32
  openshmem.putmem(%r1, %l1, %c4, %pe) : memref<?xi8, #openshmem.symmetric_memory>, memref<4xi8, strided<[1], offset: 8>>, index, i32
  func.return
}

// CHECK-LABEL: func.func @gap_put
// CHECK-COUNT-2: openshmem.putmem({{.*}}, %c4, %{{.*}})

func.func @gap_get(
    %remote: memref<?xi8, #openshmem.symmetric_memory>,
    %local: memref<64xi8>,
    %pe: i32) {
  %c4 = arith.constant 4 : index
  %o0 = arith.constant 0 : index
  %r0 = openshmem.offset(%remote, %o0) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %l0 = memref.subview %local[0] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 0>>
  %o1 = arith.constant 8 : index
  %r1 = openshmem.offset(%remote, %o1) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %l1 = memref.subview %local[8] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 8>>
  openshmem.getmem(%l0, %r0, %c4, %pe) : memref<4xi8, strided<[1], offset: 0>>, memref<?xi8, #openshmem.symmetric_memory>, index, i32
  openshmem.getmem(%l1, %r1, %c4, %pe) : memref<4xi8, strided<[1], offset: 8>>, memref<?xi8, #openshmem.symmetric_memory>, index, i32
  func.return
}

// CHECK-LABEL: func.func @gap_get
// CHECK-COUNT-2: openshmem.getmem({{.*}}, %c4, %{{.*}})

// Contiguous on one side only.
func.func @gap_local_only(
    %remote: memref<?xi8, #openshmem.symmetric_memory>,
    %local: memref<64xi8>,
    %pe: i32) {
  %c4 = arith.constant 4 : index
  %o0 = arith.constant 0 : index
  %r0 = openshmem.offset(%remote, %o0) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %l0 = memref.subview %local[0] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 0>>
  %o1 = arith.constant 4 : index
  %r1 = openshmem.offset(%remote, %o1) : memref<?xi8, #openshmem.symmetric_memory>, index -> memref<?xi8, #openshmem.symmetric_memory>
  %l1 = memref.subview %local[8] [4] [1] : memref<64xi8> to memref<4xi8, strided<[1], offset: 8>>
  openshmem.putmem(%r0, %l0, %c4, %pe) : memref<?xi8, #openshmem.symmetric_memory>, memref<4xi8, strided<[1], offset: 0>>, index, i32
  openshmem.putmem(%r1, %l1, %c4, %pe) : memref<?xi8, #openshmem.symmetric_memory>, memref<4xi8, strided<[1], offset: 8>>, index, i32
  func.return
}

// CHECK-LABEL: func.func @gap_local_only
// CHECK-COUNT-2: openshmem.putmem({{.*}}, %c4, %{{.*}})
