// RUN: shmem-mlir-opt %s --convert-cir-to-openshmem --split-input-file --verify-diagnostics

module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.target_triple = "nvptx64-nvidia-cuda"} {
  cir.func private @shmem_barrier_all()
  cir.func @barrier_only() {
    // expected-error@+1 {{requires a host target}}
    cir.call @shmem_barrier_all() : () -> ()
    cir.return
  }
}
// -----
!s = !cir.int<s, 32>
module attributes {cir.triple = "riscv64-unknown-linux-gnu"} {
  cir.func private @shmem_n_pes() -> !s
  cir.func @query_only() -> !s {
    // expected-error@+1 {{unsupported OpenSHMEM host target}}
    %size = cir.call @shmem_n_pes() : () -> !s
    cir.return %size : !s
  }
}
// -----
!s = !cir.int<s, 32>
!p = !cir.ptr<!s>
!n = !cir.int<u, 64>
module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64"} {
  // expected-note@+1 {{declared here}}
  cir.func private @shmem_uint_max_reduce(!s, !p, !p, !n) -> !s
  cir.func @wrong_sign(%team: !s, %out: !p, %in: !p, %n: !n) {
    // expected-error@+1 {{@shmem_uint_max_reduce: expected}}
    %rc = cir.call @shmem_uint_max_reduce(%team, %out, %in, %n) : (!s, !p, !p, !n) -> !s
    cir.return
  }
}
// -----
!s = !cir.int<s, 32>
!p = !cir.ptr<!s>
!n = !cir.int<u, 32>
module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64"} {
  // expected-note@+1 {{declared here}}
  cir.func private @shmem_int_put(!p, !p, !n, !s)
  cir.func @narrow_count(%d: !p, %s: !p, %n: !n, %pe: !s) {
    // expected-error@+1 {{@shmem_int_put: expected}}
    cir.call @shmem_int_put(%d, %s, %n, %pe) : (!p, !p, !n, !s) -> ()
    cir.return
  }
}
// -----
// expected-note@+1 {{declared here}}
cir.func private @shmem_init(!cir.int<s, 32>, ...)
cir.func @variadic(%x: !cir.int<s, 32>) {
  // expected-error@+1 {{@shmem_init: expected}}
  cir.call @shmem_init(%x) : (!cir.int<s, 32>) -> ()
  cir.return
}
// -----
// expected-note@+1 {{declared here}}
cir.func private @shmem_my_pe() -> !cir.int<s, 32>
cir.func @calling_convention() {
  // expected-error@+1 {{@shmem_my_pe: expected}}
  %pe = cir.call @shmem_my_pe() {cconv = "fastcc"} : () -> !cir.int<s, 32>
  cir.return
}
// -----
!s = !cir.int<s, 32>
!p = !cir.ptr<!s>
!n = !cir.int<u, 64>
// expected-error@+1 {{conflicting openshmem.c_abi.team_type}}
module attributes {cir.triple = "x86_64-pc-linux-gnu", llvm.data_layout = "e-p:64:64",
                   openshmem.c_abi = {size_t_bits = 64 : i32, team_type = !llvm.ptr}} {
  cir.func private @shmem_int_max_reduce(!s, !p, !p, !n) -> !s
  cir.func @conflict(%team: !s, %d: !p, %s: !p, %n: !n) {
    %rc = cir.call @shmem_int_max_reduce(%team, %d, %s, %n) : (!s, !p, !p, !n) -> !s
    cir.return
  }
}
