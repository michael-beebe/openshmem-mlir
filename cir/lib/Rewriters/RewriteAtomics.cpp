//===- RewriteAtomics.cpp - CIR to OpenSHMEM Atomic Patterns -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements conversion patterns from CIR call operations to
// OpenSHMEM atomic dialect operations.
//
//===----------------------------------------------------------------------===//

#include "OpenSHMEMCIR/Passes.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

using namespace mlir;
using namespace cir;

namespace mlir {
namespace openshmem {
namespace cir {

// Extract the MLIR element type from a CIR pointer operand.
// e.g. !cir.ptr<!s64i> → i64,  !cir.ptr<!s32i> → i32
// Falls back to i32 for opaque / unsupported pointees.
static Type getAtomicElementType(Value ptrVal, MLIRContext *ctx) {
  if (auto cirPtr = mlir::dyn_cast<::cir::PointerType>(ptrVal.getType())) {
    Type pointee = cirPtr.getPointee();
    if (auto intTy = mlir::dyn_cast<::cir::IntType>(pointee))
      return IntegerType::get(ctx, intTy.getWidth());
    if (pointee.isF32() || pointee.isF64())
      return pointee;
    if (mlir::isa<::cir::LongDoubleType>(pointee))
      return Float80Type::get(ctx);
  }
  return IntegerType::get(ctx, 32); // safe default
}

// Derive the symmetric memref element type from the CIR pointer's pointee so
// that AtomicOpsToLLVM.cpp generates the correct typed function name
// (e.g. memref<?xi32> → shmem_int_*, memref<?xi64> → shmem_long_*).
static Value convertPtrToMemRef(OpBuilder &builder, Location loc, Value ptr) {
  auto *ctx = builder.getContext();
  auto symmetricMemSpace = openshmem::SymmetricMemorySpaceAttr::get(ctx);
  Type elementType = getAtomicElementType(ptr, ctx);
  auto memRefType =
      MemRefType::get({ShapedType::kDynamic}, elementType,
                      MemRefLayoutAttrInterface{}, symmetricMemSpace);
  return builder.create<UnrealizedConversionCastOp>(loc, memRefType, ptr)
      .getResult(0);
}

// Returns true if `callee` is a generic or typed variant of `opName`
// for non-context atomics.
// e.g. opName="atomic_fetch_add" matches "shmem_atomic_fetch_add",
// "shmem_int_atomic_fetch_add", "shmem_long_atomic_fetch_add", etc.
// but NOT the ctx variants.
static bool matchesTypedAtomic(StringRef callee, StringRef opName) {
  return callee.starts_with("shmem_") &&
         callee.ends_with(("_" + opName).str()) && !callee.contains("_ctx_");
}

// Same as above but for context-aware atomics ("shmem_ctx_…").
static bool matchesTypedCtxAtomic(StringRef callee, StringRef opName) {
  return callee.starts_with("shmem_ctx_") &&
         callee.ends_with(("_" + opName).str());
}

// Replace `op` with `newResult`, inserting an explicit
// UnrealizedConversionCastOp if the types differ.  Using an explicit cast
// prevents applyPartialConversion from auto-inserting a "source
// materialization" that it will then refuse to leave alive at the end of the
// conversion pass.
static void replaceWithBridgeCast(::cir::CallOp op, Value newResult,
                                  PatternRewriter &rewriter) {
  if (op.getResult().use_empty()) {
    rewriter.eraseOp(op);
    return;
  }
  Type origType = op.getResult().getType();
  if (newResult.getType() == origType) {
    rewriter.replaceOp(op, newResult);
  } else {
    // Bridge: newResult (e.g. i64) → origType (e.g. !cir.int<s,64>).
    // This is a user-created op, not a framework materialization, so it
    // survives the pass and is later resolved by reconcile-unrealized-casts
    // once the downstream cir.store is lowered by the CIR->LLVM pass.
    Value bridged = rewriter
                        .create<UnrealizedConversionCastOp>(op.getLoc(),
                                                            origType, newResult)
                        .getResult(0);
    rewriter.replaceOp(op, bridged);
  }
}

static Value convertToI32(OpBuilder &builder, Location loc, Value value) {
  return builder
      .create<UnrealizedConversionCastOp>(loc, builder.getI32Type(), value)
      .getResult(0);
}

static Value convertToCtx(OpBuilder &builder, Location loc, Value val) {
  auto ctxType = openshmem::CtxType::get(builder.getContext());
  return builder.create<UnrealizedConversionCastOp>(loc, ctxType, val)
      .getResult(0);
}

static Value convertToAnyType(OpBuilder &builder, Location loc, Value value,
                              Type targetType) {
  return builder.create<UnrealizedConversionCastOp>(loc, targetType, value)
      .getResult(0);
}

//===----------------------------------------------------------------------===//
// Basic Atomic Operations (Non-Context)
//===----------------------------------------------------------------------===//

// shmem_atomic_fetch  (generic + typed: shmem_int_atomic_fetch,
// shmem_long_atomic_fetch, …)
struct ConvertAtomicFetchPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_fetch"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 2)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto source = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[1]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicFetchOp>(
        op.getLoc(), elemTy, source, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_set  (generic + typed variants)
struct ConvertAtomicSetPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_set"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicSetOp>(op, dest, value,
                                                              pe);
    return success();
  }
};

// shmem_atomic_compare_swap  (generic + typed: shmem_long_atomic_compare_swap,
// …)
struct ConvertAtomicCompareSwapPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_compare_swap"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto cond = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicCompareSwapOp>(
        op.getLoc(), elemTy, dest, cond, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_swap  (generic + typed variants)
struct ConvertAtomicSwapPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_swap"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicSwapOp>(
        op.getLoc(), elemTy, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_fetch_inc  (generic + typed variants)
struct ConvertAtomicFetchIncPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_fetch_inc"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 2)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[1]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicFetchIncOp>(
        op.getLoc(), elemTy, dest, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_inc  (generic + typed variants)
struct ConvertAtomicIncPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_inc"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 2)
      return failure();

    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[1]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicIncOp>(op, dest, pe);
    return success();
  }
};

// shmem_atomic_fetch_add  (generic + typed: shmem_int_atomic_fetch_add,
//                          shmem_long_atomic_fetch_add, …)
struct ConvertAtomicFetchAddPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_fetch_add"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicFetchAddOp>(
        op.getLoc(), elemTy, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_add  (generic + typed variants)
struct ConvertAtomicAddPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_add"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicAddOp>(op, dest, value,
                                                              pe);
    return success();
  }
};

// shmem_atomic_fetch_and  (generic + typed variants)
struct ConvertAtomicFetchAndPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_fetch_and"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicFetchAndOp>(
        op.getLoc(), elemTy, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_fetch_or  (generic + typed variants)
struct ConvertAtomicFetchOrPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_fetch_or"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicFetchOrOp>(
        op.getLoc(), elemTy, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_or  (generic + typed variants)
struct ConvertAtomicOrPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_or"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicOrOp>(op, dest, value,
                                                             pe);
    return success();
  }
};

// shmem_atomic_fetch_xor  (generic + typed variants)
struct ConvertAtomicFetchXorPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_fetch_xor"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    auto newOp = rewriter.create<mlir::openshmem::AtomicFetchXorOp>(
        op.getLoc(), elemTy, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_atomic_xor  (generic + typed variants)
struct ConvertAtomicXorPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        !matchesTypedAtomic(op.getCallee().value(), "atomic_xor"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    Type elemTy = getAtomicElementType(operands[0], rewriter.getContext());
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[1], elemTy);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicXorOp>(op, dest, value,
                                                              pe);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Context-Aware Atomic Operations
//===----------------------------------------------------------------------===//

// shmem_ctx_atomic_fetch
struct ConvertCtxAtomicFetchPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_ctx_atomic_fetch")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto source = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicFetchOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, source, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_set
struct ConvertCtxAtomicSetPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_ctx_atomic_set")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicSetOp>(op, ctx, dest,
                                                                 value, pe);
    return success();
  }
};

// shmem_ctx_atomic_compare_swap
struct ConvertCtxAtomicCompareSwapPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_compare_swap")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto cond = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                 rewriter.getI32Type());
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[4]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicCompareSwapOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, dest, cond, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_swap
struct ConvertCtxAtomicSwapPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_ctx_atomic_swap")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicSwapOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_fetch_inc
struct ConvertCtxAtomicFetchIncPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_inc")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicFetchIncOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, dest, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_inc
struct ConvertCtxAtomicIncPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_ctx_atomic_inc")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicIncOp>(op, ctx, dest,
                                                                 pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_add
struct ConvertCtxAtomicFetchAddPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_add")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicFetchAddOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_add
struct ConvertCtxAtomicAddPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_ctx_atomic_add")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicAddOp>(op, ctx, dest,
                                                                 value, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_and
struct ConvertCtxAtomicFetchAndPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_and")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicFetchAndOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_fetch_or
struct ConvertCtxAtomicFetchOrPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_or")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicFetchOrOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_or
struct ConvertCtxAtomicOrPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_ctx_atomic_or")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicOrOp>(op, ctx, dest,
                                                                value, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_xor
struct ConvertCtxAtomicFetchXorPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_xor")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    auto newOp = rewriter.create<mlir::openshmem::CtxAtomicFetchXorOp>(
        op.getLoc(), rewriter.getI32Type(), ctx, dest, value, pe);

    replaceWithBridgeCast(op, newOp.getResult(), rewriter);
    return success();
  }
};

// shmem_ctx_atomic_xor
struct ConvertCtxAtomicXorPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_ctx_atomic_xor")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicXorOp>(op, ctx, dest,
                                                                 value, pe);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Non-Blocking Atomic Operations
//===----------------------------------------------------------------------===//

// Note: NBI (non-blocking) atomic operations follow the same pattern as
// blocking ones but use _nbi suffix operations. Implementing the most common
// ones:

// shmem_atomic_fetch_nbi
struct ConvertAtomicFetchNbiPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_atomic_fetch_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto source = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicFetchNbiOp>(
        op, fetch_ptr, source, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_nbi
struct ConvertCtxAtomicFetchNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto source = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicFetchNbiOp>(
        op, ctx, fetch_ptr, source, pe);
    return success();
  }
};

// shmem_atomic_compare_swap_nbi
struct ConvertAtomicCompareSwapNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_atomic_compare_swap_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto cond = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                 rewriter.getI32Type());
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[4]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicCompareSwapNbiOp>(
        op, fetch_ptr, dest, cond, value, pe);
    return success();
  }
};

// shmem_ctx_atomic_compare_swap_nbi
struct ConvertCtxAtomicCompareSwapNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_compare_swap_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 6)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto cond = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                 rewriter.getI32Type());
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[4],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[5]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicCompareSwapNbiOp>(
        op, ctx, fetch_ptr, dest, cond, value, pe);
    return success();
  }
};

// shmem_atomic_swap_nbi
struct ConvertAtomicSwapNbiPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() || op.getCallee().value() != "shmem_atomic_swap_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicSwapNbiOp>(
        op, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_ctx_atomic_swap_nbi
struct ConvertCtxAtomicSwapNbiPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_swap_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[4]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicSwapNbiOp>(
        op, ctx, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_atomic_fetch_inc_nbi
struct ConvertAtomicFetchIncNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_atomic_fetch_inc_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 3)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[2]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicFetchIncNbiOp>(
        op, fetch_ptr, dest, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_inc_nbi
struct ConvertCtxAtomicFetchIncNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_inc_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicFetchIncNbiOp>(
        op, ctx, fetch_ptr, dest, pe);
    return success();
  }
};

// shmem_atomic_fetch_add_nbi
struct ConvertAtomicFetchAddNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_atomic_fetch_add_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicFetchAddNbiOp>(
        op, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_add_nbi
struct ConvertCtxAtomicFetchAddNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_add_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[4]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicFetchAddNbiOp>(
        op, ctx, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_atomic_fetch_and_nbi
struct ConvertAtomicFetchAndNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_atomic_fetch_and_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicFetchAndNbiOp>(
        op, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_and_nbi
struct ConvertCtxAtomicFetchAndNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_and_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[4]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicFetchAndNbiOp>(
        op, ctx, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_atomic_fetch_or_nbi
struct ConvertAtomicFetchOrNbiPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_atomic_fetch_or_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicFetchOrNbiOp>(
        op, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_or_nbi
struct ConvertCtxAtomicFetchOrNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_or_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[4]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicFetchOrNbiOp>(
        op, ctx, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_atomic_fetch_xor_nbi
struct ConvertAtomicFetchXorNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_atomic_fetch_xor_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[2],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[3]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::AtomicFetchXorNbiOp>(
        op, fetch_ptr, dest, value, pe);
    return success();
  }
};

// shmem_ctx_atomic_fetch_xor_nbi
struct ConvertCtxAtomicFetchXorNbiPattern
    : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getCallee() ||
        op.getCallee().value() != "shmem_ctx_atomic_fetch_xor_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = convertToCtx(rewriter, op.getLoc(), operands[0]);
    auto fetch_ptr = convertPtrToMemRef(rewriter, op.getLoc(), operands[1]);
    auto dest = convertPtrToMemRef(rewriter, op.getLoc(), operands[2]);
    auto value = convertToAnyType(rewriter, op.getLoc(), operands[3],
                                  rewriter.getI32Type());
    auto pe = convertToI32(rewriter, op.getLoc(), operands[4]);

    rewriter.replaceOpWithNewOp<mlir::openshmem::CtxAtomicFetchXorNbiOp>(
        op, ctx, fetch_ptr, dest, value, pe);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRToOpenSHMEMAtomicPatterns(RewritePatternSet &patterns) {
  // Basic atomic operations
  patterns.add<ConvertAtomicFetchPattern>(patterns.getContext());
  patterns.add<ConvertAtomicSetPattern>(patterns.getContext());
  patterns.add<ConvertAtomicCompareSwapPattern>(patterns.getContext());
  patterns.add<ConvertAtomicSwapPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchIncPattern>(patterns.getContext());
  patterns.add<ConvertAtomicIncPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchAddPattern>(patterns.getContext());
  patterns.add<ConvertAtomicAddPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchAndPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchOrPattern>(patterns.getContext());
  patterns.add<ConvertAtomicOrPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchXorPattern>(patterns.getContext());
  patterns.add<ConvertAtomicXorPattern>(patterns.getContext());

  // Context-aware atomic operations
  patterns.add<ConvertCtxAtomicFetchPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicSetPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicCompareSwapPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicSwapPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchIncPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicIncPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchAddPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicAddPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchAndPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchOrPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicOrPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchXorPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicXorPattern>(patterns.getContext());

  // Non-blocking atomic operations
  patterns.add<ConvertAtomicFetchNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchNbiPattern>(patterns.getContext());
  patterns.add<ConvertAtomicCompareSwapNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicCompareSwapNbiPattern>(patterns.getContext());
  patterns.add<ConvertAtomicSwapNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicSwapNbiPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchIncNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchIncNbiPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchAddNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchAddNbiPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchAndNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchAndNbiPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchOrNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchOrNbiPattern>(patterns.getContext());
  patterns.add<ConvertAtomicFetchXorNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxAtomicFetchXorNbiPattern>(patterns.getContext());
}

} // namespace cir
} // namespace openshmem
} // namespace mlir
