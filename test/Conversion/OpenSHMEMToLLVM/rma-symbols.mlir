// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | FileCheck %s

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
      // CHECK: llvm.call @shmem_putmem(
      openshmem.putmem(%dst, %buf, %bytes, %pe) : !remote, !local, index, i32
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
      // CHECK: llvm.call @shmem_getmem(
      openshmem.getmem(%buf, %src, %bytes, %pe) : !local, !remote, index, i32
      // CHECK: llvm.call @shmem_getmem_nbi(
      openshmem.getmem_nbi(%buf, %src, %bytes, %pe) : !local, !remote, index, i32
    }
    return
  }
}
