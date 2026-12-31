#include "OpenSHMEMCIR/OpenSHMEMCIR.h"
#include "Utils.h"

#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

using namespace mlir;
using namespace mlir::openshmem;

// ---------------------------------------------------------------------------
// Shared helpers for collective patterns
// ---------------------------------------------------------------------------

// Extract the MLIR element type from a CIR pointer operand. Unsigned stays
// unsigned (ui32), since min, max and the runtime symbol depend on it; signed
// integers are signless (i32), as in the rest of the pipeline.
static Type getCollectiveElementType(Value ptrVal, MLIRContext *ctx) {
  if (auto cirPtr = mlir::dyn_cast<::cir::PointerType>(ptrVal.getType())) {
    Type pointee = cirPtr.getPointee();
    if (auto intTy = mlir::dyn_cast<::cir::IntType>(pointee))
      return IntegerType::get(ctx, intTy.getWidth(),
                              intTy.isSigned() ? IntegerType::Signless
                                               : IntegerType::Unsigned);
    if (pointee.isF32() || pointee.isF64())
      return pointee;
    if (mlir::isa<::cir::LongDoubleType>(pointee))
      return Float80Type::get(ctx);
  }
  return IntegerType::get(ctx, 32); // safe default
}

// Returns true if callee is "shmem_X_reduce" or "shmem_TYPE_X_reduce".
static bool matchesTypedCollective(StringRef callee, StringRef opSuffix) {
  return callee.starts_with("shmem_") &&
         callee.ends_with(("_" + opSuffix).str());
}

static Value convertToTeam(PatternRewriter &rewriter, Location loc, Value val) {
  auto &convRewriter = static_cast<ConversionPatternRewriter &>(rewriter);
  Value remapped = convRewriter.getRemappedValue(val);
  if (remapped && mlir::isa<openshmem::TeamType>(remapped.getType())) {
    return remapped;
  }
  if (auto castOp = val.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (mlir::isa<openshmem::TeamType>(castOp.getOperand(0).getType())) {
      return castOp.getOperand(0);
    }
  }
  auto teamType = openshmem::TeamType::get(rewriter.getContext());
  return rewriter.create<UnrealizedConversionCastOp>(loc, teamType, val)
      .getResult(0);
}

static Value convertPtrToMemRef(Value ptr, Location loc, OpBuilder &builder) {
  auto *ctx = builder.getContext();
  auto symmetricMemSpace = openshmem::SymmetricMemorySpaceAttr::get(ctx);
  Type elementType = getCollectiveElementType(ptr, ctx);
  auto memRefType =
      MemRefType::get({ShapedType::kDynamic}, elementType,
                      MemRefLayoutAttrInterface{}, symmetricMemSpace);
  return builder.create<UnrealizedConversionCastOp>(loc, memRefType, ptr)
      .getResult(0);
}

static Value convertToIndex(Value val, Location loc, OpBuilder &builder) {
  return builder
      .create<UnrealizedConversionCastOp>(loc, builder.getIndexType(), val)
      .getResult(0);
}

static Value convertToI32(Value val, Location loc, OpBuilder &builder) {
  return builder
      .create<UnrealizedConversionCastOp>(loc, builder.getI32Type(), val)
      .getResult(0);
}

//===----------------------------------------------------------------------===//
// CIR Collective Patterns
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// BroadcastOp Pattern
//===----------------------------------------------------------------------===//
class ConvertBroadcastPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_broadcast")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems = convertToIndex(operands[3], op.getLoc(), rewriter);
    auto root = convertToI32(operands[4], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::BroadcastmemOp>(
        op, rewriter.getI32Type(), team, dest, src, nelems, root);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// CollectOp Pattern
//===----------------------------------------------------------------------===//
class ConvertCollectPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_collect")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::CollectmemOp>(
        op, rewriter.getI32Type(), team, dest, src, nelems);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// FCollectOp Pattern
//===----------------------------------------------------------------------===//
class ConvertFCollectPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_fcollect")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::FCollectmemOp>(
        op, rewriter.getI32Type(), team, dest, src, nelems);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// AlltoallOp Pattern
//===----------------------------------------------------------------------===//
class ConvertAlltoallPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_alltoall")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::AlltoallmemOp>(
        op, rewriter.getI32Type(), team, dest, src, nelems);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// AlltoallsOp Pattern
//===----------------------------------------------------------------------===//
class ConvertAlltoallsPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_alltoalls")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 6)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto dst = convertToIndex(operands[3], op.getLoc(), rewriter);
    auto sst = convertToIndex(operands[4], op.getLoc(), rewriter);
    auto nelems = convertToIndex(operands[5], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::AlltoallsmemOp>(
        op, rewriter.getI32Type(), team, dest, src, dst, sst, nelems);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Reduction Patterns
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// SumReduceOp Pattern
//===----------------------------------------------------------------------===//
// SumReduceOp Pattern — matches shmem_sum_reduce and typed variants
// (e.g. shmem_long_sum_reduce, shmem_int_sum_reduce)
class ConvertSumReducePattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !matchesTypedCollective(callee.value(), "sum_reduce"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nreduce = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::SumReduceOp>(
        op, rewriter.getI32Type(), team, dest, src, nreduce);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// MaxReduceOp Pattern
//===----------------------------------------------------------------------===//
// MaxReduceOp Pattern — matches shmem_max_reduce and typed variants
class ConvertMaxReducePattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !matchesTypedCollective(callee.value(), "max_reduce"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nreduce = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::MaxReduceOp>(
        op, rewriter.getI32Type(), team, dest, src, nreduce);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// MinReduceOp Pattern
//===----------------------------------------------------------------------===//
// MinReduceOp Pattern — matches shmem_min_reduce and typed variants
class ConvertMinReducePattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !matchesTypedCollective(callee.value(), "min_reduce"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nreduce = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::MinReduceOp>(
        op, rewriter.getI32Type(), team, dest, src, nreduce);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ProdReduceOp Pattern
//===----------------------------------------------------------------------===//
// ProdReduceOp Pattern — matches shmem_prod_reduce and typed variants
class ConvertProdReducePattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !matchesTypedCollective(callee.value(), "prod_reduce"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nreduce = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::ProdReduceOp>(
        op, rewriter.getI32Type(), team, dest, src, nreduce);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// AndReduceOp Pattern
//===----------------------------------------------------------------------===//
// AndReduceOp Pattern — matches shmem_and_reduce and typed variants
class ConvertAndReducePattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !matchesTypedCollective(callee.value(), "and_reduce"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nreduce = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::AndReduceOp>(
        op, rewriter.getI32Type(), team, dest, src, nreduce);
    return success();
  }
};

//===----------------------------------------------------------------------===////
// OrReduceOp Pattern
//===----------------------------------------------------------------------===//
// OrReduceOp Pattern — matches shmem_or_reduce and typed variants
class ConvertOrReducePattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !matchesTypedCollective(callee.value(), "or_reduce"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nreduce = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::OrReduceOp>(
        op, rewriter.getI32Type(), team, dest, src, nreduce);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// XorReduceOp Pattern
//===----------------------------------------------------------------------===//
// XorReduceOp Pattern — matches shmem_xor_reduce and typed variants
class ConvertXorReducePattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !matchesTypedCollective(callee.value(), "xor_reduce"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto team = convertToTeam(rewriter, op.getLoc(), operands[0]);
    auto dest = convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src = convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nreduce = convertToIndex(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::XorReduceOp>(
        op, rewriter.getI32Type(), team, dest, src, nreduce);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern Registration
//===----------------------------------------------------------------------===//

namespace mlir {
namespace openshmem {
namespace cir {

void populateCIRToOpenSHMEMCollectivePatterns(RewritePatternSet &patterns) {
  patterns.add<ConvertBroadcastPattern, ConvertCollectPattern,
               ConvertFCollectPattern, ConvertAlltoallPattern,
               ConvertAlltoallsPattern, ConvertSumReducePattern,
               ConvertMaxReducePattern, ConvertMinReducePattern,
               ConvertProdReducePattern, ConvertAndReducePattern,
               ConvertOrReducePattern, ConvertXorReducePattern>(
      patterns.getContext());
}

} // namespace cir
} // namespace openshmem
} // namespace mlir
