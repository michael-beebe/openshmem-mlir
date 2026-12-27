// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm --split-input-file --verify-diagnostics

module attributes {openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @shmem_uint_max_reduce(i32, !llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @prototype(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+2 {{incompatible declaration for @shmem_uint_max_reduce}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_max_reduce'}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @shmem_uint_max_reduce(i32, !llvm.ptr, !llvm.ptr, i64) -> (i32 {llvm.signext})
  llvm.func @result(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+2 {{incompatible declaration for @shmem_uint_max_reduce}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_max_reduce'}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.mlir.global external @shmem_uint_max_reduce() : i32
  llvm.func @collision(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+2 {{incompatible declaration for @shmem_uint_max_reduce}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_max_reduce'}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @shmem_int_put(!llvm.ptr {llvm.byval = i32}, !llvm.ptr, i64, i32)
  llvm.func @parameter(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_put}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_put'}}
    openshmem.c_put(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func fastcc @shmem_int_get(!llvm.ptr, !llvm.ptr, i64, i32)
  llvm.func @convention(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_get}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_get'}}
    openshmem.c_get(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @shmem_int_put(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pe: i32) { llvm.return }
  llvm.func @definition(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_put}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_put'}}
    openshmem.c_put(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func extern_weak @shmem_int_get(!llvm.ptr, !llvm.ptr, i64, i32)
  llvm.func @weak(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_get}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_get'}}
    openshmem.c_get(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
