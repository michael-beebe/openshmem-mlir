// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | FileCheck %s

// CHECK-NOT: llvm.func @shmemg_my_pe
// CHECK: llvm.func @shmemg_quiet_tg(){{$}}
llvm.func @shmemg_quiet_tg()

// CHECK: llvm.func @llvm_helper() {
llvm.func @llvm_helper() {
  // CHECK: llvm.call @shmemg_quiet_tg() : () -> ()
  llvm.call @shmemg_quiet_tg() : () -> ()
  llvm.return
}
llvm.func @host() {
  // CHECK: llvm.call @llvm_helper() : () -> ()
  llvm.call @llvm_helper() : () -> ()
  llvm.return
}

// CHECK-LABEL: gpu.module @device
gpu.module @device {
  // CHECK: llvm.func @shmemg_my_pe() -> i32 attributes {convergent}
  // CHECK: llvm.func @shmemg_quiet_tg() attributes {convergent, passthrough = ["nounwind"]}
  llvm.func @shmemg_quiet_tg() attributes {passthrough = ["nounwind"]}

  // CHECK-LABEL: llvm.func @existing() attributes {convergent}
  llvm.func @existing() {
    // CHECK: llvm.call @shmemg_quiet_tg() {convergent}
    llvm.call @shmemg_quiet_tg() : () -> ()
    llvm.return
  }

  // CHECK-LABEL: gpu.func @kernel()
  gpu.func @kernel() kernel {
    // CHECK: llvm.call @llvm_helper() {convergent}
    llvm.call @llvm_helper() : () -> ()
    // CHECK: llvm.call @shmemg_quiet_tg() {convergent}
    openshmem.shmemg.quiet() {scope = "tg"} : () -> ()
    gpu.return
  }

  // CHECK-LABEL: gpu.func @helper()
  gpu.func @helper() {
    // CHECK: llvm.call @shmemg_my_pe() {convergent}
    %pe = openshmem.shmemg.my_pe() : () -> i32
    gpu.return
  }

  // CHECK-LABEL: llvm.func @llvm_helper() attributes {convergent}
  llvm.func @llvm_helper() {
    // CHECK: llvm.call @shmemg_my_pe() {convergent}
    %pe = openshmem.shmemg.my_pe() : () -> i32
    llvm.return
  }
}
