// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | mlir-opt --reconcile-unrealized-casts \
// RUN:   | mlir-translate --mlir-to-llvmir | FileCheck %s --implicit-check-not='call {{.*}}@shmem_'

module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64 : i32, team_type = !llvm.ptr}} {
  llvm.mlir.global external @SHMEM_TEAM_WORLD() : !llvm.ptr
  llvm.func @shmem_my_pe() -> i32 attributes {sym_visibility = "private"}

  // CHECK: declare i32 @shmem_my_pe()
  // CHECK-LABEL: define fastcc i32 @setup(
  // CHECK: call void @shmem_init()
  // CHECK-NEXT: %[[ME:.*]] = call i32 @shmem_my_pe()
  // CHECK-NEXT: call i32 @shmem_n_pes()
  // CHECK-NEXT: call void @shmem_barrier_all()
  // CHECK-NEXT: call void @shmem_finalize()
  // CHECK-NEXT: ret i32 %[[ME]]
  llvm.func fastcc @setup() -> i32 {
    openshmem.init
    %me = openshmem.my_pe : i32
    %unused = openshmem.n_pes : i32
    openshmem.barrier_all
    openshmem.finalize
    llvm.return %me : i32
  }

  // CHECK-LABEL: define i32 @probe(
  // CHECK-SAME: ptr %[[OUT:[^,]+]], ptr %[[IN:[^,]+]], i64 %[[N:[^)]+]])
  // CHECK: %[[T:.*]] = load ptr, ptr @SHMEM_TEAM_WORLD
  // CHECK: %[[D:.*]] = getelementptr i32, ptr %[[OUT]], i64 1{{$}}
  // CHECK: %[[S:.*]] = getelementptr i32, ptr %[[IN]], i64 1{{$}}
  // CHECK: %[[RC:.*]] = call i32 @shmem_uint_max_reduce(ptr %[[T]], ptr %[[D]], ptr %[[S]], i64 %[[N]])
  // CHECK-NEXT: ret i32 %[[RC]]
  llvm.func @probe(%out: !llvm.ptr, %in: !llvm.ptr, %n: i64) -> i32 {
    %world = llvm.mlir.addressof @SHMEM_TEAM_WORLD : !llvm.ptr
    %team = llvm.load %world : !llvm.ptr -> !llvm.ptr
    %one = llvm.mlir.constant(1 : i64) : i64
    %dst = llvm.getelementptr %out[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %src = llvm.getelementptr %in[%one] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %d = builtin.unrealized_conversion_cast %dst : !llvm.ptr to !llvm.ptr
    %rc = openshmem.c_max_reduce(%team, %d, %src, %n) {kind = "uint"} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i32
    %status = builtin.unrealized_conversion_cast %rc : i32 to i32
    llvm.return %status : i32
  }

  // CHECK-LABEL: define i32 @exchange(
  // CHECK-SAME: ptr %[[TEAM:[^,]+]], ptr %[[D:[^,]+]], ptr %[[S:[^,]+]], i64 %[[COUNT:[^,]+]], i32 %[[PE:[^)]+]])
  // CHECK: call void @shmem_int_put(ptr %[[D]], ptr %[[S]], i64 %[[COUNT]], i32 %[[PE]])
  // CHECK-NEXT: call void @shmem_int_get(ptr %[[S]], ptr %[[D]], i64 %[[COUNT]], i32 %[[PE]])
  // CHECK-NEXT: %[[STATUS:.*]] = call i32 @shmem_int_max_reduce(ptr %[[TEAM]], ptr %[[D]], ptr %[[S]], i64 %[[COUNT]])
  // CHECK-NEXT: {{.*}}call i32 @shmem_uint_max_reduce(ptr %[[TEAM]], ptr %[[D]], ptr %[[S]], i64 %[[COUNT]])
  // CHECK-NEXT: ret i32 %[[STATUS]]
  llvm.func @exchange(%team: !llvm.ptr, %d: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pe: i32) -> i32 {
    openshmem.c_put(%d, %s, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    openshmem.c_get(%s, %d, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    %rc = openshmem.c_max_reduce(%team, %d, %s, %n) {kind = "int"} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i32
    %unused = openshmem.c_max_reduce(%team, %d, %s, %n) {kind = "uint"} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return %rc : i32
  }
}
