//===- SyncMinimization.cpp - OpenSHMEM sync minimization pass ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h"

#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir {
namespace openshmem {

#define GEN_PASS_DEF_SYNCMINIMIZATIONPASS
#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h.inc"

namespace {

struct SyncMinimizationPass
    : public impl::SyncMinimizationPassBase<SyncMinimizationPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool changed = false;

    module.walk([&](Block *block) {
      Operation *prevKept = nullptr;
      for (Operation &op : llvm::make_early_inc_range(*block)) {
        if (auto barrier = dyn_cast<openshmem::BarrierAllOp>(op)) {
          (void)barrier;
          if (prevKept && isa<openshmem::QuietOp>(prevKept)) {
            prevKept->erase();
            changed = true;
            prevKept = nullptr;
          }
          if (prevKept && isa<openshmem::BarrierAllOp>(prevKept)) {
            op.erase();
            changed = true;
            continue;
          }
          prevKept = &op;
          continue;
        }

        if (isa<openshmem::QuietOp>(op)) {
          if (prevKept && isa<openshmem::QuietOp>(prevKept)) {
            op.erase();
            changed = true;
            continue;
          }
          prevKept = &op;
          continue;
        }

        prevKept = &op;
      }
    });

    (void)changed;
  }
};

} // namespace

std::unique_ptr<Pass> createSyncMinimizationPass() {
  return std::make_unique<SyncMinimizationPass>();
}

} // namespace openshmem
} // namespace mlir
