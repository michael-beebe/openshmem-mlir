// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm --split-input-file --verify-diagnostics

llvm.func @shmemg_sync_all() -> i64
llvm.func @wrong_return() attributes {openshmem.device} {
  // expected-error@+2 {{incompatible declaration for @shmemg_sync_all}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.sync_all'}}
  %rc = openshmem.shmemg.sync_all() : () -> i32
  llvm.return
}
// -----
llvm.func @shmemg_uchar_g(!llvm.ptr, i32) -> (i8 {llvm.signext})
llvm.func @wrong_extension(%p: !llvm.ptr, %pe: i32) attributes {openshmem.device} {
  // expected-error@+2 {{incompatible declaration for @shmemg_uchar_g}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.g'}}
  %r = openshmem.shmemg.g(%p, %pe) {kind = "uchar"} : (!llvm.ptr, i32) -> i8
  llvm.return
}
// -----
llvm.func @shmemg_quiet()
gpu.module @device {
  llvm.func @shmemg_quiet(i32)
  gpu.func @kernel() kernel {
    // expected-error@+2 {{incompatible declaration for @shmemg_quiet}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.quiet'}}
    openshmem.shmemg.quiet() : () -> ()
    gpu.return
  }
}
// -----
llvm.func @shmemg_fence() attributes {passthrough = ["nounwind", "readnone"]}
llvm.func @bad_effects() attributes {openshmem.device} {
  // expected-error@+2 {{incompatible declaration for @shmemg_fence}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.fence'}}
  openshmem.shmemg.fence() : () -> ()
  llvm.return
}
// -----
func.func @unoutlined() {
  %one = arith.constant 1 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %one, %gy = %one, %gz = %one)
             threads(%tx, %ty, %tz) in (%sx = %one, %sy = %one, %sz = %one) {
    // expected-error@+2 {{outline gpu.launch before lowering to LLVM}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.quiet'}}
    openshmem.shmemg.quiet() : () -> ()
    gpu.terminator
  }
  return
}
// -----
llvm.func internal @shmemg_quiet() { llvm.return }
llvm.func @local_stub() attributes {openshmem.device} {
  // expected-error@+2 {{incompatible declaration for @shmemg_quiet}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.quiet'}}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}
// -----
llvm.func @shmemg_free(%p: !llvm.ptr) { llvm.return }
llvm.func @external_definition(%p: !llvm.ptr) {
  // expected-error@+2 {{incompatible declaration for @shmemg_free}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.free'}}
  openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
  llvm.return
}
// -----
llvm.func extern_weak @shmemg_quiet()
llvm.func @weak_runtime() attributes {openshmem.device} {
  // expected-error@+2 {{incompatible declaration for @shmemg_quiet}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.quiet'}}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}
// -----
llvm.func @shmemg_quiet() attributes {nvvm.kernel}
llvm.func @kernel_as_callee() attributes {openshmem.device} {
  // expected-error@+2 {{incompatible declaration for @shmemg_quiet}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.quiet'}}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}
// -----
llvm.func @shmemg_free(!llvm.ptr {llvm.byval = i32, llvm.noundef})
llvm.func @byval(%p: !llvm.ptr) {
  // expected-error@+2 {{incompatible declaration for @shmemg_free}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.free'}}
  openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
  llvm.return
}
// -----
llvm.func @shmemg_uchar_g(!llvm.ptr, i32) -> (i8 {llvm.noundef})
llvm.func @missing_extension(%p: !llvm.ptr, %pe: i32) attributes {openshmem.device} {
  // expected-error@+2 {{incompatible declaration for @shmemg_uchar_g}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.g'}}
  %r = openshmem.shmemg.g(%p, %pe) {kind = "uchar"} : (!llvm.ptr, i32) -> i8
  llvm.return
}
// -----
llvm.func @controlled() attributes {openshmem.device} {
  %t = llvm.call_intrinsic "llvm.experimental.convergence.anchor"() : () -> !llvm.token
  // expected-error@+2 {{cannot introduce an uncontrolled convergent call}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.quiet'}}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}
// -----
llvm.func @llvm.experimental.convergence.entry() -> !llvm.token attributes {convergent}
llvm.func @controlled_caller() attributes {convergent, openshmem.device} {
  %t = llvm.call @llvm.experimental.convergence.entry() : () -> !llvm.token
  // expected-error@+1 {{requires a convergencectrl operand bundle}}
  llvm.call @helper() : () -> ()
  llvm.return
}
llvm.func @helper() attributes {openshmem.device} {
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.quiet'}}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}
// -----
llvm.func @shmemg_free(!llvm.ptr) attributes {convergent}
llvm.func @host(%p: !llvm.ptr) {
  %t = llvm.call_intrinsic "llvm.experimental.convergence.anchor"() : () -> !llvm.token
  // expected-error@+2 {{incompatible declaration for @shmemg_free}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.free'}}
  openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
  llvm.return
}
// -----
llvm.func @shmemg_free(!llvm.ptr) attributes {passthrough = ["nounwind", "convergent"]}
llvm.func @host(%p: !llvm.ptr) {
  %t = llvm.call_intrinsic "llvm.experimental.convergence.anchor"() : () -> !llvm.token
  // expected-error@+2 {{incompatible declaration for @shmemg_free}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.shmemg.free'}}
  openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
  llvm.return
}
