// RUN: openshmem-opt %s --convert-openshmem-to-llvm | FileCheck %s

// Test OpenSHMEM RMA (Remote Memory Access) operations lowering to LLVM

!remote = memref<?xi32, #openshmem.symmetric_memory>
!local = memref<100xi32>

module {
  // CHECK-LABEL: @test_rma_symbols(
  func.func @test_rma_symbols(%ctx: !openshmem.ctx, %dst: !remote, %src: !remote,
                              %buf: !local, %n: index, %bytes: index, %pe: i32) {
    openshmem.region {
      // CHECK: llvm.call @shmem_put32(
      openshmem.put(%dst, %buf, %n, %pe) : !remote, !local, index, i32
      // CHECK: llvm.call @shmem_ctx_put32(
      openshmem.ctx_put(%ctx, %dst, %buf, %n, %pe) : !openshmem.ctx, !remote, !local, index, i32
      // CHECK: llvm.call @shmem_put32_nbi(
      openshmem.put_nbi(%dst, %buf, %n, %pe) : !remote, !local, index, i32
      // CHECK: llvm.call @shmem_ctx_put32_nbi(
      openshmem.ctx_put_nbi(%ctx, %dst, %buf, %n, %pe) : !openshmem.ctx, !remote, !local, index, i32
      // CHECK: llvm.call @shmem_putmem_nbi(
      openshmem.putmem_nbi(%dst, %buf, %bytes, %pe) : !remote, !local, index, i32

      // CHECK: llvm.call @shmem_get32(
      openshmem.get(%buf, %src, %n, %pe) : !local, !remote, index, i32
      // CHECK: llvm.call @shmem_ctx_get32(
      openshmem.ctx_get(%ctx, %buf, %src, %n, %pe) : !openshmem.ctx, !local, !remote, index, i32
      // CHECK: llvm.call @shmem_get32_nbi(
      openshmem.get_nbi(%buf, %src, %n, %pe) : !local, !remote, index, i32
      // CHECK: llvm.call @shmem_ctx_get32_nbi(
      openshmem.ctx_get_nbi(%ctx, %buf, %src, %n, %pe) : !openshmem.ctx, !local, !remote, index, i32
      // CHECK: llvm.call @shmem_getmem_nbi(
      openshmem.getmem_nbi(%buf, %src, %bytes, %pe) : !local, !remote, index, i32
    }
    return
  }

  // CHECK-LABEL: @test_put_operations
  func.func @test_put_operations(%arg0: memref<10xi32>, %size: index, %pe: i32) {
    openshmem.region {
      %symmetric_ptr = openshmem.malloc(%size) : index -> memref<i32, #openshmem.symmetric_memory>
      
      // CHECK: call @shmem_putmem(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
      openshmem.putmem(%symmetric_ptr, %arg0, %size, %pe) : memref<i32, #openshmem.symmetric_memory>, memref<10xi32>, index, i32
      
      openshmem.free(%symmetric_ptr) : memref<i32, #openshmem.symmetric_memory>
    }
    return
  }

  // CHECK-LABEL: @test_get_operations
  func.func @test_get_operations(%arg0: memref<10xi32>, %size: index, %pe: i32) {
    openshmem.region {
      %symmetric_ptr = openshmem.malloc(%size) : index -> memref<i32, #openshmem.symmetric_memory>
      
      // CHECK: call @shmem_getmem(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
      openshmem.getmem(%arg0, %symmetric_ptr, %size, %pe) : memref<10xi32>, memref<i32, #openshmem.symmetric_memory>, index, i32
      
      openshmem.free(%symmetric_ptr) : memref<i32, #openshmem.symmetric_memory>
    }
    return
  }

  // CHECK-LABEL: @test_rma_combined
  func.func @test_rma_combined(%local: memref<16xi32>, %size: index, %pe: i32) {
    openshmem.region {
      %remote = openshmem.malloc(%size) : index -> memref<i32, #openshmem.symmetric_memory>
      
      // Put data to remote PE
      openshmem.putmem(%remote, %local, %size, %pe) : memref<i32, #openshmem.symmetric_memory>, memref<16xi32>, index, i32
      
      // Get data from remote PE
      openshmem.getmem(%local, %remote, %size, %pe) : memref<16xi32>, memref<i32, #openshmem.symmetric_memory>, index, i32
      
      openshmem.free(%remote) : memref<i32, #openshmem.symmetric_memory>
    }
    return
  }
}
