//===- SetupOpsToLLVM.cpp - Setup Operations Conversion ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SetupOpsToLLVM.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::openshmem;

namespace {

//===----------------------------------------------------------------------===//
// RegionOp Lowering
//===----------------------------------------------------------------------===//

struct RegionOpLowering : public ConvertOpToLLVMPattern<openshmem::Region> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(openshmem::Region op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    // Use the same checked declarations as explicit setup operations.
    rewriter.create<InitOp>(loc);

    // Convert the region body by moving operations one by one
    // This ensures the openshmem.yield terminators are handled properly
    Block &regionBlock = op.getBody().front();
    Block *parentBlock = op->getBlock();
    auto insertionPoint = rewriter.getInsertionPoint();

    // Move all operations except the terminator
    for (auto it = regionBlock.begin(); it != regionBlock.end();) {
      Operation &operation = *it;
      ++it; // Increment before moving to avoid invalidating iterator

      if (isa<openshmem::YieldOp>(operation)) {
        // Erase yield operations - they're just terminators for the region
        rewriter.eraseOp(&operation);
      } else {
        // Move other operations to the parent block
        rewriter.moveOpBefore(&operation, parentBlock, insertionPoint);
      }
    }

    rewriter.create<FinalizeOp>(loc);

    // Remove the region operation
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern population
//===----------------------------------------------------------------------===//

struct OpenSHMEMYieldOpLowering
    : public ConvertOpToLLVMPattern<openshmem::YieldOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(openshmem::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Yield operations are erased during region inlining
    rewriter.eraseOp(op);
    return success();
  }
};

void openshmem::populateSetupOpsToLLVMConversionPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns) {
  patterns.add<RegionOpLowering, OpenSHMEMYieldOpLowering>(converter);
}
