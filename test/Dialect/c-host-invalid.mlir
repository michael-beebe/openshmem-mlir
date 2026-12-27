// RUN: shmem-mlir-opt %s --split-input-file --verify-diagnostics

// expected-error@+1 {{unsupported OpenSHMEM host target}}
module attributes {llvm.target_triple = "riscv64-unknown-linux-gnu", llvm.data_layout = "e-p:64:64", openshmem.c_abi = {size_t_bits = 64}} {}
// -----
// expected-error@+1 {{unsupported OpenSHMEM host target}}
module attributes {llvm.target_triple = "nvptx64-nvidia-cuda", llvm.data_layout = "e-p:64:64", openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @helper(%p: !llvm.ptr, %n: i64, %pe: i32) {
    openshmem.c_put(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
// expected-error@+1 {{requires a host triple and data layout}}
module attributes {openshmem.c_abi = {size_t_bits = 64}} {}
// -----
// expected-error@+1 {{unsupported OpenSHMEM host data layout}}
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "E-p:64:64", openshmem.c_abi = {size_t_bits = 64}} {}
// -----
// expected-error@+1 {{unsupported OpenSHMEM host data layout}}
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64-i32:64", openshmem.c_abi = {size_t_bits = 64}} {}
// -----
// expected-error@+1 {{unsupported OpenSHMEM host data layout}}
module attributes {cir.triple = "x86_64-pc-linux-gnu", dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i32 = dense<64> : vector<2xi64>>, openshmem.c_abi = {size_t_bits = 64}} {}
// -----
// expected-error@+1 {{cir.triple conflicts with llvm.target_triple}}
module attributes {cir.triple = "nvptx64-nvidia-cuda", llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64", openshmem.c_abi = {size_t_bits = 64}} {}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func spir_kernelcc @kernel(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+1 {{requires a host function}}
    openshmem.c_put(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func spir_funccc @helper(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+1 {{requires a host function}}
    openshmem.c_get(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----

llvm.func @missing(%t: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
  // expected-error@+1 {{requires module dictionary openshmem.c_abi}}
  %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.return
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @missing_team(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+1 {{requires openshmem.c_abi.team_type}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i64}} {
  llvm.func @wrong_team(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+1 {{team type does not match openshmem.c_abi.team_type}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @narrow(%t: i32, %p: !llvm.ptr, %n: i32) {
    // expected-error@+1 {{count type does not match openshmem.c_abi.size_t_bits}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i32) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @device(%t: i32, %p: !llvm.ptr, %n: i64) attributes {openshmem.device} {
    // expected-error@+1 {{requires a host function}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "uint"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @wrong_space(%t: i32, %p: !llvm.ptr<1>, %q: !llvm.ptr, %n: i64) {
    // expected-error@+1 {{operand #1 must be default address space LLVM pointer}}
    %rc = openshmem.c_max_reduce(%t, %p, %q, %n) {kind = "uint"} : (i32, !llvm.ptr<1>, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @no_kind(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+1 {{requires attribute 'kind'}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) : (i32, !llvm.ptr, !llvm.ptr, i64) -> i32
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @unsupported(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+1 {{unsupported C kind 'uint'}}
    openshmem.c_put(%p, %p, %n, %pe) {kind = "uint"} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  func.func @bad_count(%p: !llvm.ptr, %n: index, %pe: i32) {
    // expected-error@+1 {{operand #2 must be}}
    openshmem.c_get(%p, %p, %n, %pe) {kind = "int"} : (!llvm.ptr, !llvm.ptr, index, i32) -> ()
    return
  }
}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64, team_type = i32}} {
  llvm.func @wrong_result(%t: i32, %p: !llvm.ptr, %n: i64) {
    // expected-error@+1 {{result #0 must be 32-bit signless integer}}
    %rc = openshmem.c_max_reduce(%t, %p, %p, %n) {kind = "int"} : (i32, !llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.return
  }
}
// -----
// expected-error@+1 {{openshmem.c_abi requires size_t_bits of 32 or 64}}
module attributes {openshmem.c_abi = {size_t_bits = 16}} {}
// -----
// expected-error@+1 {{unsupported openshmem.c_abi.team_type}}
module attributes {openshmem.c_abi = {size_t_bits = 64, team_type = !llvm.ptr<1>}} {}
// -----
// expected-error@+1 {{size_t_bits conflicts with llvm.data_layout}}
module attributes {openshmem.c_abi = {size_t_bits = 32}, llvm.target_triple = "i386-unknown-linux-gnu", llvm.data_layout = "e-p:64:64"} {}
// -----
// expected-error@+1 {{size_t_bits conflicts with target triple}}
module attributes {openshmem.c_abi = {size_t_bits = 64}, llvm.target_triple = "i386-unknown-linux-gnu", llvm.data_layout = "e-p:64:64"} {}
// -----
// expected-error@+1 {{size_t_bits conflicts with module data layout}}
module attributes {openshmem.c_abi = {size_t_bits = 32}, cir.triple = "i386-unknown-linux-gnu", dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>>} {}
// -----
module attributes {llvm.target_triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64}} {
  llvm.func @call_attrs(%p: !llvm.ptr, %n: i64, %pe: i32) {
    // expected-error@+1 {{unsupported attribute "arg_attrs"}}
    openshmem.c_get(%p, %p, %n, %pe) {kind = "int", arg_attrs = [{llvm.byval = i32}, {}, {}, {}]} : (!llvm.ptr, !llvm.ptr, i64, i32) -> ()
    llvm.return
  }
}
