#include <shmem.h>

int probe(unsigned *out, const unsigned *in, size_t n) {
  return shmem_uint_max_reduce(SHMEM_TEAM_WORLD, out + 1, in + 1, n);
}

// CIR-LABEL: @probe(
// CIR: cir.call @shmem_uint_max_reduce(
// REWRITE-LABEL: @probe(
// REWRITE: openshmem.c_max_reduce({{.*}}) {kind = "uint"}
// LOWER: openshmem.c_abi = {size_t_bits = 64 : i32, team_type = !llvm.ptr}
// LOWER-LABEL: llvm.func @probe(
// LOWER: llvm.store %arg0, %[[OUT:[0-9]+]]
// LOWER: llvm.store %arg1, %[[IN:[0-9]+]]
// LOWER: llvm.store %arg2, %[[N:[0-9]+]]
// LOWER: %[[WORLD:[0-9]+]] = llvm.mlir.addressof @SHMEM_TEAM_WORLD
// LOWER: %[[TEAM:[0-9]+]] = llvm.load %[[WORLD]]
// LOWER: %[[D:[0-9]+]] = llvm.load %[[OUT]]
// LOWER: %[[ONE:[0-9]+]] = llvm.mlir.constant(1 : i32)
// LOWER: %[[DI:[0-9]+]] = llvm.sext %[[ONE]] : i32 to i64
// LOWER: %[[DST:[0-9]+]] = llvm.getelementptr %[[D]][%[[DI]]] : (!llvm.ptr, i64) -> !llvm.ptr, i32
// LOWER: %[[S:[0-9]+]] = llvm.load %[[IN]]
// LOWER: %[[ONE:[0-9]+]] = llvm.mlir.constant(1 : i32)
// LOWER: %[[SI:[0-9]+]] = llvm.sext %[[ONE]] : i32 to i64
// LOWER: %[[SRC:[0-9]+]] = llvm.getelementptr %[[S]][%[[SI]]] : (!llvm.ptr, i64) -> !llvm.ptr, i32
// LOWER: %[[COUNT:[0-9]+]] = llvm.load %[[N]]
// LOWER: %[[RC:[0-9]+]] = openshmem.c_max_reduce(%[[TEAM]], %[[DST]], %[[SRC]], %[[COUNT]]) {kind = "uint"}
// LOWER: llvm.store %[[RC]], %[[RET:[0-9]+]]
// LOWER: %[[STATUS:[0-9]+]] = llvm.load %[[RET]]
// LOWER: llvm.return %[[STATUS]] : i32
// LLVM-LABEL: llvm.func @probe(
// LLVM: llvm.call @shmem_uint_max_reduce({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i32
// IR-LABEL: define dso_local i32 @probe(
// IR-SAME: ptr %[[D:[0-9]+]], ptr %[[S:[0-9]+]], i64 %[[N:[0-9]+]])
// IR: %[[T:[0-9]+]] = load ptr, ptr @SHMEM_TEAM_WORLD
// IR: %[[DST:[0-9]+]] = getelementptr i32, ptr %[[D]], i64 1{{$}}
// IR: %[[SRC:[0-9]+]] = getelementptr i32, ptr %[[S]], i64 1{{$}}
// IR: %[[RC:[0-9]+]] = call i32 @shmem_uint_max_reduce(ptr %[[T]], ptr %[[DST]], ptr %[[SRC]], i64 %[[N]])
// IR-NEXT: ret i32 %[[RC]]
