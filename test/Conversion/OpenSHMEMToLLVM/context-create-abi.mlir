// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | FileCheck %s

// CHECK-LABEL: func.func @create(
// CHECK-SAME: [[OPT:%[^:]+]]: i64
// CHECK: [[SLOT:%.*]] = llvm.alloca
// CHECK: [[RC:%.*]] = llvm.call @shmem_ctx_create([[OPT]], [[SLOT]]) : (i64, !llvm.ptr) -> i32
// CHECK: [[CTX:%.*]] = llvm.load [[SLOT]]
// CHECK: [[HANDLE:%.*]] = builtin.unrealized_conversion_cast [[CTX]] : !llvm.ptr to !openshmem.ctx
// CHECK: return [[HANDLE]], [[RC]]
func.func @create(%options: i64) -> (!openshmem.ctx, i32) {
  %ctx, %rc = openshmem.ctx_create(%options) : i64 -> !openshmem.ctx, i32
  return %ctx, %rc : !openshmem.ctx, i32
}

// CHECK-LABEL: func.func @create_on_team(
// CHECK-SAME: [[TEAM:%[^:]+]]: !openshmem.team, [[OPT:%[^:]+]]: i64
// CHECK: [[T:%.*]] = builtin.unrealized_conversion_cast [[TEAM]] : !openshmem.team to !llvm.ptr
// CHECK: [[SLOT:%.*]] = llvm.alloca
// CHECK: [[INVALID:%.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: llvm.store [[INVALID]], [[SLOT]]
// CHECK: [[RC:%.*]] = llvm.call @shmem_team_create_ctx([[T]], [[OPT]], [[SLOT]]) : (!llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK: [[CTX:%.*]] = llvm.load [[SLOT]]
// CHECK: [[HANDLE:%.*]] = builtin.unrealized_conversion_cast [[CTX]] : !llvm.ptr to !openshmem.ctx
// CHECK: return [[HANDLE]], [[RC]]
func.func @create_on_team(%team: !openshmem.team, %options: i64) -> (!openshmem.ctx, i32) {
  %ctx, %rc = openshmem.team_create_ctx(%team, %options) : !openshmem.team, i64 -> !openshmem.ctx, i32
  return %ctx, %rc : !openshmem.ctx, i32
}
