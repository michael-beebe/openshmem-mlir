// RUN: shmem-mlir-opt %s --cir-to-llvm --split-input-file --verify-diagnostics

llvm.func @invalid_bridge(%n: i32) -> i32 {
  // expected-error@+1 {{unexpected input to CIR lowering}}
  %p = openshmem.cir_bridge %n : i32 to !llvm.ptr
  // expected-error@+1 {{unexpected input to CIR lowering}}
  %r = openshmem.cir_bridge %p : !llvm.ptr to i32
  llvm.return %r : i32
}
// -----
!s = !cir.int<s, 32>
module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.target_triple = "riscv64-unknown-linux-gnu"} {
  cir.func @legacy() -> !s {
    // expected-error@+1 {{cir.triple conflicts with llvm.target_triple}}
    %pe = openshmem.my_pe : !s
    cir.return %pe : !s
  }
}
// -----
!mem = memref<?xi8, #openshmem.symmetric_memory>
!p = !cir.ptr<!cir.int<s, 32>>
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  func.func @heap(%bytes: index, %src: !llvm.ptr, %count: i64, %pe: i32) {
    %buf = openshmem.malloc(%bytes) : index -> !mem
    // expected-error@+1 {{unsupported CIR type conversion}}
    %raw = builtin.unrealized_conversion_cast %buf : !mem to !p
    %dst = builtin.unrealized_conversion_cast %raw : !p to !llvm.ptr
    openshmem.c_put(%dst, %src, %count, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    return
  }
}
