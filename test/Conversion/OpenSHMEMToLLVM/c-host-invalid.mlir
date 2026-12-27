// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm --split-input-file --verify-diagnostics

module attributes {llvm.target_triple = "riscv64-unknown-linux-gnu"} {
  llvm.func @query_only() -> i32 {
    // expected-error@+2 {{unsupported OpenSHMEM host target}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
    %pe = openshmem.my_pe : i32
    llvm.return %pe : i32
  }
}
// -----
module attributes {llvm.data_layout = "e-p:64:64-i32:64"} {
  llvm.func @query_layout() -> i32 {
    // expected-error@+2 {{unsupported OpenSHMEM host data layout}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.n_pes'}}
    %size = openshmem.n_pes : i32
    llvm.return %size : i32
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:32:32"} {
  llvm.func @query_pointer_width() -> i32 {
    // expected-error@+2 {{conflicts with llvm.data_layout}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
    %pe = openshmem.my_pe : i32
    llvm.return %pe : i32
  }
}
// -----
module attributes {cir.triple = "x86_64-pc-linux-gnu", dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<32> : vector<4xi64>>} {
  llvm.func @query_pointer_width() -> i32 {
    // expected-error@+2 {{conflicts with module data layout}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
    %pe = openshmem.my_pe : i32
    llvm.return %pe : i32
  }
}
// -----
llvm.func @unused_wide_pe() {
  // expected-error@+2 {{expected i32 query result, got 'i64'}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
  %unused = openshmem.my_pe : i64
  llvm.return
}
// -----
llvm.func @unused_wide_size() {
  // expected-error@+2 {{expected i32 query result, got 'i64'}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.n_pes'}}
  %unused = openshmem.n_pes : i64
  llvm.return
}
// -----
llvm.func @unused_pointer_pe() {
  // expected-error@+2 {{expected i32 query result, got '!llvm.ptr'}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
  %unused = openshmem.my_pe : !llvm.ptr
  llvm.return
}
// -----
llvm.func @unused_pointer_size() {
  // expected-error@+2 {{expected i32 query result, got '!llvm.ptr'}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.n_pes'}}
  %unused = openshmem.n_pes : !llvm.ptr
  llvm.return
}
// -----
module attributes {llvm.target_triple = "nvptx64-nvidia-cuda"} {
  llvm.func @helper() -> i32 {
    // expected-error@+2 {{requires a host target}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
    %pe = openshmem.my_pe : i32
    llvm.return %pe : i32
  }
}
// -----
module attributes {cir.triple = "spir64-unknown-unknown"} {
  llvm.func @helper() {
    // expected-error@+2 {{requires a host target}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.barrier_all'}}
    openshmem.barrier_all
    llvm.return
  }
}
// -----
llvm.func @device_query() attributes {openshmem.device} {
  // expected-error@+2 {{requires a host function}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
  %pe = openshmem.my_pe : i32
  llvm.return
}
// -----
func.func @launch() {
  %one = arith.constant 1 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %one, %gy = %one, %gz = %one)
             threads(%tx, %ty, %tz) in (%sx = %one, %sy = %one, %sz = %one) {
    // expected-error@+2 {{requires a host function}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.barrier_all'}}
    openshmem.barrier_all
    gpu.terminator
  }
  return
}
// -----
llvm.func @device_region() attributes {openshmem.device} {
  // expected-error@+2 {{requires a host function}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.region'}}
  openshmem.region {}
  llvm.return
}
// -----
llvm.func @shmem_my_pe() -> i64
llvm.func @query() {
  // expected-error@+2 {{incompatible declaration for @shmem_my_pe}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.my_pe'}}
  %pe = openshmem.my_pe : i32
  llvm.return
}
// -----
llvm.func fastcc @shmem_barrier_all()
llvm.func @barrier() {
  // expected-error@+2 {{incompatible declaration for @shmem_barrier_all}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.barrier_all'}}
  openshmem.barrier_all
  llvm.return
}
// -----
llvm.mlir.global external @shmem_init() : i32
llvm.func @setup() {
  // expected-error@+2 {{incompatible declaration for @shmem_init}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.init'}}
  openshmem.init
  llvm.return
}
// -----
llvm.func @shmem_finalize() -> i32
func.func @implicit_setup() {
  // expected-error@+2 {{incompatible declaration for @shmem_finalize}}
  // expected-error@+1 {{failed to legalize operation 'openshmem.region'}}
  openshmem.region {
    %pe = openshmem.my_pe : i32
  }
  return
}
// -----

module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @shmem_uint_max_reduce(i32, !llvm.ptr, !llvm.ptr, i32) -> i32
  llvm.func @prototype(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+2 {{incompatible declaration for @shmem_uint_max_reduce}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_max_reduce'}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @shmem_uint_max_reduce(i32, !llvm.ptr, !llvm.ptr, i64) -> (i32 {llvm.signext})
  llvm.func @result(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+2 {{incompatible declaration for @shmem_uint_max_reduce}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_max_reduce'}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.mlir.global external @shmem_uint_max_reduce() : i32
  llvm.func @collision(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+2 {{incompatible declaration for @shmem_uint_max_reduce}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_max_reduce'}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @shmem_int_put(!llvm.ptr {llvm.byval = i32}, !llvm.ptr, i64, i32)
  llvm.func @parameter(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_put}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_put'}}
    openshmem.c_put(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func fastcc @shmem_int_get(!llvm.ptr, !llvm.ptr, i64, i32)
  llvm.func @convention(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_get}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_get'}}
    openshmem.c_get(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @shmem_int_put(%d: !llvm.ptr, %s: !llvm.ptr, %n: i64, %pe: i32) { llvm.return }
  llvm.func @definition(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_put}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_put'}}
    openshmem.c_put(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func extern_weak @shmem_int_get(!llvm.ptr, !llvm.ptr, i64, i32)
  llvm.func @weak(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+2 {{incompatible declaration for @shmem_int_get}}
    // expected-error@+1 {{failed to legalize operation 'openshmem.c_get'}}
    openshmem.c_get(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
