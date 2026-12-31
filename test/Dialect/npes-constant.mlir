// RUN: shmem-mlir-opt --openshmem-npes-constant=num-pes=8 %s | FileCheck %s
// RUN: shmem-mlir-opt --openshmem-npes-constant %s | FileCheck %s --check-prefix=DEFAULT

func.func @f() -> i32 {
  %0 = openshmem.n_pes : i32
  func.return %0 : i32
}
// CHECK-LABEL: func.func @f
// CHECK: %[[N:.*]] = arith.constant 8 : i32
// CHECK-NOT: openshmem.n_pes
// CHECK: return %[[N]]
// DEFAULT: openshmem.n_pes
