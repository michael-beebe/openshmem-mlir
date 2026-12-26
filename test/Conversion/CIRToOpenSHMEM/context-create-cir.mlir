// RUN: shmem-mlir-opt %s --convert-cir-to-openshmem | FileCheck %s

!s32i = !cir.int<s, 32>
!s64i = !cir.int<s, 64>
!handle = !cir.ptr<!cir.void>
!out = !cir.ptr<!handle>

module {
  cir.func private @shmem_ctx_create(!s64i, !out) -> !s32i
  cir.func private @shmem_team_create_ctx(!handle, !s64i, !out) -> !s32i
  cir.func private @shmem_ctx_destroy(!handle)

  // CHECK-LABEL: cir.func @create(
  // CHECK-SAME: [[OUT:%[^:]+]]: {{[^,]+}}, [[TEAM:%[^:]+]]:
  // CHECK-SAME: [[OPTIONS:%[^:]+]]: !s64i
  cir.func @create(%out: !out, %team: !handle, %options: !s64i, %useTeam: !cir.bool) -> !s32i {
    cir.brcond %useTeam ^on_team, ^plain
  ^plain:
    // CHECK: [[OPT:%.*]] = builtin.unrealized_conversion_cast [[OPTIONS]] : !s64i to i64
    // CHECK: [[HANDLE:%[^,]+]], [[STATUS:%[^ ]+]] = openshmem.ctx_create([[OPT]]) : i64 -> !openshmem.ctx, i32
    // CHECK: [[CTX:%.*]] = builtin.unrealized_conversion_cast [[HANDLE]] : !openshmem.ctx to
    // CHECK: cir.store [[CTX]], [[OUT]]
    // CHECK: [[RC:%.*]] = builtin.unrealized_conversion_cast [[STATUS]] : i32 to !s32i
    // CHECK: cir.br [[JOIN:\^bb[0-9]+]]([[RC]] : !s32i)
    %rc = cir.call @shmem_ctx_create(%options, %out) : (!s64i, !out) -> !s32i
    cir.br ^check(%rc : !s32i)
  ^on_team:
    // CHECK-DAG: [[OPT:%.*]] = builtin.unrealized_conversion_cast [[OPTIONS]] : !s64i to i64
    // CHECK-DAG: [[T:%.*]] = builtin.unrealized_conversion_cast [[TEAM]] : {{.*}} to !openshmem.team
    // CHECK: [[HANDLE:%[^,]+]], [[STATUS:%[^ ]+]] = openshmem.team_create_ctx([[T]], [[OPT]]) : !openshmem.team, i64 -> !openshmem.ctx, i32
    // CHECK: [[CTX:%.*]] = builtin.unrealized_conversion_cast [[HANDLE]] : !openshmem.ctx to
    // CHECK: cir.store [[CTX]], [[OUT]]
    // CHECK: [[RC:%.*]] = builtin.unrealized_conversion_cast [[STATUS]] : i32 to !s32i
    // CHECK: cir.br [[JOIN]]([[RC]] : !s32i)
    %team_rc = cir.call @shmem_team_create_ctx(%team, %options, %out) : (!handle, !s64i, !out) -> !s32i
    cir.br ^check(%team_rc : !s32i)
  ^check(%status: !s32i):
    // CHECK: [[JOIN]]([[STATUS:%.*]]: !s32i)
    // CHECK: [[OK:%.*]] = cir.cmp(eq, [[STATUS]],
    // CHECK: cir.brcond [[OK]] [[SUCCESS:\^bb[0-9]+]], [[DONE:\^bb[0-9]+]]
    %zero = cir.const #cir.int<0> : !s32i
    %ok = cir.cmp(eq, %status, %zero) : !s32i, !cir.bool
    cir.brcond %ok ^success, ^done
  ^success:
    // CHECK: [[SUCCESS]]:
    // CHECK: [[LOADED:%.*]] = cir.load [[OUT]]
    // CHECK: [[HANDLE:%.*]] = builtin.unrealized_conversion_cast [[LOADED]] : {{.*}} to !openshmem.ctx
    // CHECK: openshmem.ctx_destroy([[HANDLE]])
    %ctx = cir.load %out : !out, !handle
    cir.call @shmem_ctx_destroy(%ctx) : (!handle) -> ()
    cir.br ^done
  ^done:
    // CHECK: [[DONE]]:
    // CHECK-NEXT: cir.return [[STATUS]]
    cir.return %status : !s32i
  }
}
