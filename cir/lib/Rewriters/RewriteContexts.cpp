//===- RewriteContexts.cpp - CIR to OpenSHMEM Context Rewriters -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Patterns for converting CIR context-related OpenSHMEM calls to OpenSHMEM
// dialect operations (ctx_create, ctx_destroy, team_create_ctx, ctx_get_team).
//
//===----------------------------------------------------------------------===//

#include "OpenSHMEMCIR/OpenSHMEMCIR.h"
#include "Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

using namespace mlir;
using namespace mlir::openshmem;

namespace mlir {
namespace openshmem {
namespace cir {

static ::cir::PointerType getDefaultPointer(Type type) {
  auto ptr = dyn_cast<::cir::PointerType>(type);
  if (!ptr || ptr != ::cir::PointerType::get(ptr.getPointee()))
    return {};
  return ptr;
}

static Value castValue(PatternRewriter &rewriter, Location loc, Type type,
                       Value value) {
  return rewriter.create<UnrealizedConversionCastOp>(loc, type, value)
      .getResult(0);
}

/// Both C entry points return only the status and write the handle through
/// their last argument. The dialect returns (ctx, status) instead.
struct ConvertCtxCreatePattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp callOp,
                                PatternRewriter &rewriter) const override {
    auto callee = callOp.getCallee();
    if (!callee)
      return failure();
    bool withTeam = *callee == "shmem_team_create_ctx";
    if (!withTeam && *callee != "shmem_ctx_create")
      return failure();

    auto args = callOp.getArgOperands();
    if (args.size() != (withTeam ? 3u : 2u) || callOp->getNumResults() != 1)
      return failure();

    Value options = args[withTeam ? 1 : 0];
    Value out = args.back();
    auto outType = getDefaultPointer(out.getType());
    Type statusType = callOp.getResultTypes().front();
    if (options.getType() != rewriter.getType<::cir::IntType>(64, true) ||
        statusType != rewriter.getType<::cir::IntType>(32, true))
      return rewriter.notifyMatchFailure(callOp, "expected i64 long and i32 int");
    if (!outType || !getDefaultPointer(outType.getPointee()) ||
        (withTeam && !getDefaultPointer(args.front().getType())))
      return rewriter.notifyMatchFailure(callOp, "expected pointer handles");

    Location loc = callOp.getLoc();
    options = castValue(rewriter, loc, rewriter.getI64Type(), options);
    auto ctxType = rewriter.getType<CtxType>();
    auto i32 = rewriter.getI32Type();
    Operation *create;
    if (withTeam) {
      Value team =
          castValue(rewriter, loc, rewriter.getType<TeamType>(), args.front());
      create = rewriter.create<TeamCreateCtxOp>(loc, ctxType, i32, team, options);
    } else {
      create = rewriter.create<CtxCreateOp>(loc, ctxType, i32, options);
    }

    // Preserve the runtime's SHMEM_CTX_INVALID output on failure, too.
    Value ctx =
        castValue(rewriter, loc, outType.getPointee(), create->getResult(0));
    rewriter.create<::cir::StoreOp>(loc, TypeRange{}, ValueRange{ctx, out});
    Value status = castValue(rewriter, loc, statusType, create->getResult(1));
    rewriter.replaceOp(callOp, status);
    return success();
  }
};

/// Pattern to convert shmem_ctx_destroy() to openshmem.ctx_destroy
struct ConvertCtxDestroyPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp callOp,
                                PatternRewriter &rewriter) const override {
    auto callee = callOp.getCallee();
    if (!callee || callee.value() != "shmem_ctx_destroy")
      return failure();

    if (callOp.getArgOperands().size() != 1 || callOp->getNumResults() != 0)
      return failure();

    Value ctx = callOp.getArgOperands()[0];
    if (getDefaultPointer(ctx.getType()))
      ctx = castValue(rewriter, callOp.getLoc(), rewriter.getType<CtxType>(),
                      ctx);
    else if (!isa<CtxType>(ctx.getType()))
      return failure();
    rewriter.replaceOpWithNewOp<openshmem::CtxDestroyOp>(callOp, ctx);
    return success();
  }
};

/// Pattern to convert shmem_ctx_get_team() to openshmem.ctx_get_team
struct ConvertCtxGetTeamPattern : public OpRewritePattern<::cir::CallOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp callOp,
                                PatternRewriter &rewriter) const override {
    auto callee = callOp.getCallee();
    if (!callee || callee.value() != "shmem_ctx_get_team")
      return failure();

    if (callOp.getArgOperands().size() != 1)
      return failure();

    Value ctx = callOp.getArgOperands()[0];
    auto teamType = rewriter.getType<::mlir::openshmem::TeamType>();
    auto i32Type = rewriter.getI32Type();

    auto res = rewriter.create<openshmem::CtxGetTeamOp>(
        callOp.getLoc(), ArrayRef<Type>{teamType, i32Type}, ValueRange{ctx});

    rewriter.replaceOp(callOp, res.getResults());
    return success();
  }
};

// Pattern registration for context patterns
void populateCIRToOpenSHMEMContextPatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertCtxCreatePattern, ConvertCtxDestroyPattern,
               ConvertCtxGetTeamPattern>(patterns.getContext());
}

} // namespace cir
} // namespace openshmem
} // namespace mlir
