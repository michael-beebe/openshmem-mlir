// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | FileCheck %s --implicit-check-not=openshmem.region --implicit-check-not='llvm.call @shmem_'

// Test OpenSHMEM setup and query operations lowering to LLVM

module {
  // CHECK-LABEL: @test_init_finalize(
  func.func @test_init_finalize() {
    // CHECK: llvm.call @shmem_init()
    openshmem.init
    // CHECK-NEXT: llvm.call @shmem_finalize()
    openshmem.finalize
    return
  }

  // CHECK-LABEL: @test_query_functions(
  func.func @test_query_functions() {
    // CHECK: llvm.call @shmem_init()
    openshmem.region {
      // CHECK: llvm.call @shmem_my_pe() : () -> i32
      %my_pe = openshmem.my_pe : i32
      
      // CHECK: llvm.call @shmem_n_pes() : () -> i32
      %n_pes = openshmem.n_pes : i32
    }
    // CHECK: llvm.call @shmem_finalize()
    return
  }
}
