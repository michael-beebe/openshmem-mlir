//===- NPesConstant.cpp - Replace openshmem.n_pes with a constant --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Replaces every `openshmem.n_pes` op with a compile-time constant equal to the
// `num-pes` option. Valid only for a fixed job geometry (program always
// launched with exactly that many PEs). Making the PE count constant lets
// downstream LLVM strength-reduce div/rem by the PE count.
//
// No-op when `num-pes` is 0 (the default), so it never affects builds that do
// not opt in.
//
// NOTE: minimal implementation added to unblock the build (the pass was
// declared in Passes.td without a constructor). Replace as needed.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace openshmem {

#define GEN_PASS_DEF_NPESCONSTANTPASS
#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h.inc"

namespace {

struct NPesConstantPass : public impl::NPesConstantPassBase<NPesConstantPass> {
  using impl::NPesConstantPassBase<NPesConstantPass>::NPesConstantPassBase;

  void runOnOperation() override {
    if (numPes <= 0) // disabled by default
      return;

    ModuleOp module = getOperation();
    llvm::SmallVector<NPesOp> ops;
    module.walk([&](NPesOp op) { ops.push_back(op); });

    for (NPesOp op : ops) {
      OpBuilder builder(op);
      Type resultType = op.getResult().getType();
      Location loc = op.getLoc();

      Value constant;
      if (auto intTy = dyn_cast<IntegerType>(resultType)) {
        constant = builder.create<arith::ConstantOp>(
            loc, intTy, builder.getIntegerAttr(intTy, numPes));
      } else {
        // Non-builtin result type (e.g. a CIR integer): materialize an i32
        // constant and cast it to the expected type. A later
        // --reconcile-unrealized-casts / --cir-to-llvm pass folds the cast.
        Type i32 = builder.getI32Type();
        Value i32Const = builder.create<arith::ConstantOp>(
            loc, i32, builder.getIntegerAttr(i32, numPes));
        constant =
            builder
                .create<UnrealizedConversionCastOp>(loc, resultType, i32Const)
                .getResult(0);
      }
      op.getResult().replaceAllUsesWith(constant);
      op.erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createNPesConstantPass() {
  return std::make_unique<NPesConstantPass>();
}

} // namespace openshmem
} // namespace mlir
