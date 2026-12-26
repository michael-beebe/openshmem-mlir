// RUN: shmem-mlir-opt %s --convert-openshmem-to-llvm | mlir-opt --convert-func-to-llvm \
// RUN:   | mlir-translate --mlir-to-llvmir | FileCheck %s

// CHECK: declare void @shmemg_quiet_tg() #[[CONV:[0-9]+]]
llvm.func @shmemg_quiet_tg()

// A pre-existing convergence attribute does not imply marked callers.
llvm.func @shmemg_fence() attributes {convergent}
// CHECK: define void @fence_user() #[[CONV]]
// CHECK: call void @shmemg_fence() #[[CONV]]
llvm.func @fence_user() attributes {openshmem.device} {
  llvm.call @shmemg_fence() : () -> ()
  llvm.return
}

// CHECK: define void @entry(i1 {{.*}}) #[[CONV]]
// CHECK: call void @middle(i1 {{.*}}) #[[CONV]]
llvm.func @entry(%again: i1) attributes {openshmem.device} {
  llvm.call @middle(%again) : (i1) -> ()
  llvm.return
}

// CHECK: define void @middle(i1 {{.*}}) #[[CONV]]
// CHECK: call void @leaf() #[[CONV]]
// CHECK: call void @middle(i1 false) #[[CONV]]
llvm.func @middle(%again: i1) attributes {openshmem.device} {
  llvm.call @leaf() : () -> ()
  llvm.cond_br %again, ^repeat, ^done
^repeat:
  %no = llvm.mlir.constant(false) : i1
  llvm.call @middle(%no) : (i1) -> ()
  llvm.br ^done
^done:
  llvm.return
}

// CHECK: define void @leaf() #[[LEAF:[0-9]+]]
// CHECK: call void @shmemg_quiet_tg() #[[CONV]]
llvm.func @leaf() attributes {openshmem.device, no_inline} {
  llvm.call @shmemg_quiet_tg() : () -> ()
  llvm.return
}

// CHECK: define void @caller() #[[CONV]]
// CHECK: call void @helper() #[[CONV]]
func.func @caller() attributes {openshmem.device} {
  func.call @helper() : () -> ()
  return
}

// CHECK: define void @helper() #[[CONV]]
// CHECK: call void @shmemg_quiet_tg() #[[CONV]]
// CHECK: call void @shmemg_fence() #[[CONV]]
func.func @helper() attributes {openshmem.device} {
  openshmem.shmemg.quiet() {scope = "tg"} : () -> ()
  openshmem.shmemg.fence() : () -> ()
  return
}

// CHECK: define void @controlled() #[[CONV]]
// CHECK: %[[ENTRY:[0-9]+]] = call token @llvm.experimental.convergence.entry()
// CHECK: %[[LOOP:[0-9]+]] = call token @llvm.experimental.convergence.loop() [ "convergencectrl"(token %[[ENTRY]]) ]
// CHECK: call void @leaf() #[[CONV]] [ "convergencectrl"(token %[[LOOP]]) ]
llvm.func @controlled() attributes {convergent, openshmem.device} {
  %entry = llvm.call_intrinsic "llvm.experimental.convergence.entry"() : () -> !llvm.token
  llvm.br ^body
^body:
  %loop = llvm.call_intrinsic "llvm.experimental.convergence.loop"()
      ["convergencectrl"(%entry : !llvm.token)] : () -> !llvm.token
  llvm.call @leaf() ["convergencectrl"(%loop : !llvm.token)] {convergent} : () -> ()
  llvm.return
}

// CHECK: attributes #[[CONV]] = { convergent }
// CHECK: attributes #[[LEAF]] = { convergent noinline }
