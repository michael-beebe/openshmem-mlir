// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | FileCheck %s

// CHECK-DAG: llvm.func @shmemg_ctx_uint64_atomic_compare_swap_nbi(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i32) attributes {convergent}
// CHECK-DAG: llvm.func @shmemg_uchar_g(!llvm.ptr, i32) -> (i8 {llvm.zeroext})
// CHECK-DAG: llvm.func @shmemg_malloc(i64) -> !llvm.ptr
// CHECK-DAG: llvm.func @shmemg_uint8_g(!llvm.ptr {llvm.noundef}, i32) -> (i8 {llvm.noundef, llvm.zeroext})
llvm.func @shmemg_free(!llvm.ptr) attributes {arg_attrs = [{}]}
llvm.func @shmemg_uint8_g(!llvm.ptr {llvm.noundef}, i32) -> (i8 {llvm.noundef, llvm.zeroext})

// CHECK-LABEL: llvm.func @heap
llvm.func @heap(%n: i64) {
  // CHECK: %[[P:.*]] = llvm.call @shmemg_malloc(%arg0)
  %p = openshmem.shmemg.malloc(%n) : (i64) -> !llvm.ptr
  // CHECK: llvm.call @shmemg_free(%[[P]])
  openshmem.shmemg.free(%p) : (!llvm.ptr) -> ()
  llvm.return
}

// CHECK-LABEL: llvm.func @subgroup
llvm.func @subgroup(%ctx: !llvm.ptr, %dst: !llvm.ptr, %src: !llvm.ptr,
                    %n: i64, %signal: !llvm.ptr, %v: i64, %code: i32, %pe: i32,
                    %team: !llvm.ptr) attributes {openshmem.device} {
  // CHECK: llvm.call @shmemg_ctx_putmem_signal_nbi_htg(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7) {{.*}}convergent
  openshmem.shmemg.putmem_signal_nbi(%ctx, %dst, %src, %n, %signal, %v, %code, %pe)
      {scope = "htg"} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i32, i32) -> ()
  // CHECK: llvm.call @shmemg_ctx_quiet_htg(%arg0) {{.*}}convergent
  openshmem.shmemg.quiet(%ctx) {scope = "htg"} : (!llvm.ptr) -> ()
  // CHECK: llvm.call @shmemg_team_sync_htg(%arg8) {{.*}} -> i32
  %rc = openshmem.shmemg.team_sync(%team) {scope = "htg"} : (!llvm.ptr) -> i32
  llvm.return
}

// CHECK-LABEL: llvm.func @thread
llvm.func @thread(%ctx: !llvm.ptr, %out: !llvm.ptr, %dst: !llvm.ptr,
                  %cond: i64, %v: i64, %pe: i32, %src: !llvm.ptr)
    attributes {openshmem.device} {
  // CHECK: llvm.call @shmemg_ctx_uint64_atomic_compare_swap_nbi(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5) {{.*}} -> ()
  openshmem.shmemg.atomic_compare_swap_nbi(%ctx, %out, %dst, %cond, %v, %pe)
      {kind = "uint64"} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i32) -> ()
  // CHECK: llvm.call @shmemg_ctx_quiet(%arg0)
  openshmem.shmemg.quiet(%ctx) : (!llvm.ptr) -> ()
  // CHECK: llvm.call @shmemg_uchar_g(%arg6, %arg5) {convergent} : (!llvm.ptr, i32) -> (i8 {llvm.zeroext})
  %x = openshmem.shmemg.g(%src, %pe) {kind = "uchar"} : (!llvm.ptr, i32) -> i8
  // CHECK: llvm.call @shmemg_uint8_g(%arg6, %arg5) {convergent} : (!llvm.ptr, i32) -> (i8 {llvm.zeroext})
  %y = openshmem.shmemg.g(%src, %pe) {kind = "uint8"} : (!llvm.ptr, i32) -> i8
  llvm.return
}

// CHECK-LABEL: llvm.func @group
llvm.func @group(%ivar: !llvm.ptr, %code: i32, %s: i16) attributes {openshmem.device} {
  // CHECK: llvm.call @shmemg_short_test_tg(%arg0, %arg1, %arg2) {{.*}}llvm.signext
  %ok = openshmem.shmemg.test(%ivar, %code, %s) {kind = "short", scope = "tg"}
      : (!llvm.ptr, i32, i16) -> i32
  llvm.return
}

// CHECK-LABEL: llvm.func ptx_kernelcc @cuda
llvm.func ptx_kernelcc @cuda() {
  // CHECK: llvm.call @shmemg_quiet() {convergent}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}

// CHECK-LABEL: llvm.func amdgpu_kernelcc @hip
llvm.func amdgpu_kernelcc @hip() {
  // CHECK: llvm.call @shmemg_quiet() {convergent}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}

// CHECK-LABEL: llvm.func ptx_devicecc @helper
llvm.func ptx_devicecc @helper() {
  // CHECK: llvm.call @shmemg_quiet() {convergent}
  openshmem.shmemg.quiet() : () -> ()
  llvm.return
}
