// RUN: shmem-mlir-opt %s --split-input-file --verify-diagnostics

llvm.func @host() {
  // expected-error@+1 {{requires a device function}}
  openshmem.shmemg.fence() : () -> ()
  llvm.return
}
// -----
llvm.func @device(%p: !llvm.ptr) attributes {openshmem.device} {
  // expected-error@+1 {{requires a host function}}
  openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
  llvm.return
}
// -----
llvm.func @thread(%p: !llvm.ptr, %pe: i32) attributes {openshmem.device} {
  // expected-error@+1 {{unsupported attribute}}
  %x = openshmem.shmemg.g(%p, %pe) {kind = "int", scope = "tg"} : (!llvm.ptr, i32) -> i32
  llvm.return
}
// -----
llvm.func @bad_kind(%p: !llvm.ptr, %pe: i32) attributes {openshmem.device} {
  // expected-error@+1 {{unsupported C type}}
  openshmem.shmemg.atomic_inc(%p, %pe) {kind = "float"} : (!llvm.ptr, i32) -> ()
  llvm.return
}
// -----
llvm.func @bad_cond(%p: !llvm.ptr, %x: i32, %y: i64) attributes {openshmem.device} {
  // expected-error@+1 {{expected scalar operand of type 'i64'}}
  %r = openshmem.shmemg.atomic_compare_swap(%p, %x, %y, %x) {kind = "long"}
      : (!llvm.ptr, i32, i64, i32) -> i64
  llvm.return
}
// -----
llvm.func @bad_scope() attributes {openshmem.device} {
  // expected-error@+1 {{scope must be thread, tg or htg}}
  %rc = openshmem.shmemg.sync_all() {scope = "warp"} : () -> i32
  llvm.return
}
// -----
llvm.func @bad_cmp(%p: !llvm.ptr, %v: i64) attributes {openshmem.device} {
  %cmp = llvm.mlir.constant(6 : i32) : i32
  // expected-error@+1 {{comparison must be in}}
  %r = openshmem.shmemg.signal_wait_until(%p, %cmp, %v) : (!llvm.ptr, i32, i64) -> i64
  llvm.return
}
// -----
llvm.func @extra_context(%ctx: !llvm.ptr) attributes {openshmem.device} {
  // expected-error@+1 {{expected ')'}}
  %r = openshmem.shmemg.sync_all(%ctx) : (!llvm.ptr) -> i32
  llvm.return
}
// -----
llvm.func @missing_fetch(%p: !llvm.ptr, %pe: i32) attributes {openshmem.device} {
  // expected-error@+1 {{expected 3 or more operands, but found 2}}
  openshmem.shmemg.atomic_fetch_nbi(%p, %pe) {kind = "int"} : (!llvm.ptr, i32) -> ()
  llvm.return
}
// -----
gpu.module @device {
  gpu.func @helper(%n: i64) {
    // expected-error@+1 {{requires a host function}}
    %p = openshmem.shmemg.malloc(%n) : (i64) -> !llvm.ptr
    gpu.return
  }
}
// -----
gpu.module @device {
  llvm.func @helper(%p: !llvm.ptr) {
    // expected-error@+1 {{requires a host function}}
    openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
    llvm.return
  }
}
// -----
func.func @host(%n: i64) {
  %one = arith.constant 1 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %one, %gy = %one, %gz = %one)
             threads(%tx, %ty, %tz) in (%sx = %one, %sy = %one, %sz = %one) {
    // expected-error@+1 {{requires a host function}}
    %p = openshmem.shmemg.malloc(%n) : (i64) -> !llvm.ptr
    gpu.terminator
  }
  return
}
// -----
llvm.func ptx_kernelcc @cuda(%p: !llvm.ptr) {
  // expected-error@+1 {{requires a host function}}
  openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
  llvm.return
}
// -----
llvm.func amdgpu_kernelcc @hip(%n: i64) {
  // expected-error@+1 {{requires a host function}}
  %p = openshmem.shmemg.malloc(%n) : (i64) -> !llvm.ptr
  llvm.return
}
// -----
llvm.func @invalid_signal(%ctx: !llvm.ptr, %dst: !llvm.ptr, %src: !llvm.ptr,
                          %n: i64, %sig: !llvm.ptr, %value: i64, %pe: i32)
    attributes {openshmem.device} {
  %bad = llvm.mlir.constant(2 : i32) : i32
  // expected-error@+1 {{signal operation must be SET (0) or ADD (1)}}
  openshmem.shmemg.putmem_signal(%ctx, %dst, %src, %n, %sig, %value, %bad, %pe)
      : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i32, i32) -> ()
  llvm.return
}
