
#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir {
namespace openshmem {

#define GEN_PASS_DEF_ATOMICFUSIONPASS
#define GEN_PASS_DEF_OPENSHMEMNOOPPASS
#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h.inc"

namespace {

std::optional<int64_t>
getKnownIntegerConstant(Value value, llvm::SmallPtrSetImpl<Value> &seen) {
  if (!value || !seen.insert(value).second)
    return std::nullopt;

  APInt intValue;
  if (matchPattern(value, m_ConstantInt(&intValue)))
    return intValue.getSExtValue();

  Operation *definingOp = value.getDefiningOp();
  if (!definingOp)
    return std::nullopt;

  if (auto castOp = dyn_cast<UnrealizedConversionCastOp>(definingOp)) {
    if (castOp.getInputs().size() == 1)
      return getKnownIntegerConstant(castOp.getInputs().front(), seen);
  }

  // The Graph500 CIR pipeline often leaves constants behind a cir.cast:
  //   %0 = cir.const #cir.int<0> : !s32i
  //   %1 = cir.cast integral %0 : !s32i -> !s64i
  if (definingOp->getName().getStringRef() == "cir.cast" &&
      definingOp->getNumOperands() == 1)
    return getKnownIntegerConstant(definingOp->getOperand(0), seen);

  Attribute attr = definingOp->getAttr("value");
  if (!attr && definingOp->getAttrs().size() == 1)
    attr = definingOp->getAttrs().begin()->getValue();

  if (auto integerAttr = dyn_cast_or_null<IntegerAttr>(attr))
    return integerAttr.getValue().getSExtValue();

  if (!attr || definingOp->getName().getStringRef() != "cir.const")
    return std::nullopt;

  std::string text;
  llvm::raw_string_ostream os(text);
  attr.print(os);
  os.flush();

  llvm::StringRef ref(text);
  size_t begin = ref.find('<');
  size_t end = ref.find('>');
  if (begin == llvm::StringRef::npos || end == llvm::StringRef::npos ||
      end <= begin + 1)
    return std::nullopt;

  int64_t parsed = 0;
  if (ref.slice(begin + 1, end).getAsInteger(10, parsed))
    return std::nullopt;
  return parsed;
}

std::optional<int64_t> getKnownIntegerConstant(Value value) {
  llvm::SmallPtrSet<Value, 4> seen;
  return getKnownIntegerConstant(value, seen);
}

bool isIntegerConstant(Value value, int64_t expected) {
  std::optional<int64_t> known = getKnownIntegerConstant(value);
  return known && *known == expected;
}

bool resultIsUnused(Operation *op) {
  return op->getNumResults() == 1 && op->getResult(0).use_empty();
}

Value createTypedIntegerConstant(OpBuilder &builder, Location loc, Type type,
                                 int64_t value) {
  if (auto intTy = dyn_cast<IntegerType>(type))
    return builder.create<arith::ConstantIntOp>(loc, intTy, value);

  Value i64Const = builder.create<arith::ConstantIntOp>(loc, value, 64);
  return builder.create<UnrealizedConversionCastOp>(loc, type, i64Const)
      .getResult(0);
}

Type inferElementTypeFromDest(Value dest) {
  if (auto memrefTy = dyn_cast<MemRefType>(dest.getType()))
    return memrefTy.getElementType();
  return Type();
}

enum class SimpleAtomicKind {
  Add,
  Or,
  Xor,
  Inc,
};

struct ChainAtomicInfo {
  Operation *op = nullptr;
  SimpleAtomicKind kind;
  Value dest;
  Value pe;
  Value ctx;
  bool hasCtx = false;
  Value value;    // unset for Inc
  Type valueType; // for Add/Or/Xor
};

std::optional<ChainAtomicInfo> getChainAtomicInfo(Operation *op) {
  if (auto add = dyn_cast<openshmem::AtomicAddOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Add,
                           add.getDest(),
                           add.getPe(),
                           Value(),
                           false,
                           add.getValue(),
                           add.getValue().getType()};
  if (auto add = dyn_cast<openshmem::CtxAtomicAddOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Add,
                           add.getDest(),
                           add.getPe(),
                           add.getCtx(),
                           true,
                           add.getValue(),
                           add.getValue().getType()};
  if (auto orOp = dyn_cast<openshmem::AtomicOrOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Or,
                           orOp.getDest(),
                           orOp.getPe(),
                           Value(),
                           false,
                           orOp.getValue(),
                           orOp.getValue().getType()};
  if (auto orOp = dyn_cast<openshmem::CtxAtomicOrOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Or,
                           orOp.getDest(),
                           orOp.getPe(),
                           orOp.getCtx(),
                           true,
                           orOp.getValue(),
                           orOp.getValue().getType()};
  if (auto xorOp = dyn_cast<openshmem::AtomicXorOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Xor,
                           xorOp.getDest(),
                           xorOp.getPe(),
                           Value(),
                           false,
                           xorOp.getValue(),
                           xorOp.getValue().getType()};
  if (auto xorOp = dyn_cast<openshmem::CtxAtomicXorOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Xor,
                           xorOp.getDest(),
                           xorOp.getPe(),
                           xorOp.getCtx(),
                           true,
                           xorOp.getValue(),
                           xorOp.getValue().getType()};
  if (auto inc = dyn_cast<openshmem::AtomicIncOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Inc,
                           inc.getDest(),
                           inc.getPe(),
                           Value(),
                           false,
                           Value(),
                           Type()};
  if (auto inc = dyn_cast<openshmem::CtxAtomicIncOp>(op))
    return ChainAtomicInfo{op,
                           SimpleAtomicKind::Inc,
                           inc.getDest(),
                           inc.getPe(),
                           inc.getCtx(),
                           true,
                           Value(),
                           Type()};
  return std::nullopt;
}

bool haveSameTarget(const ChainAtomicInfo &a, const ChainAtomicInfo &b) {
  if (a.dest != b.dest || a.pe != b.pe || a.hasCtx != b.hasCtx)
    return false;
  if (a.hasCtx && a.ctx != b.ctx)
    return false;
  return true;
}

bool canMixKinds(SimpleAtomicKind a, SimpleAtomicKind b) {
  if (a == b)
    return true;
  // Allow mixed additive chains: atomic_add + atomic_inc.
  return (a == SimpleAtomicKind::Add && b == SimpleAtomicKind::Inc) ||
         (a == SimpleAtomicKind::Inc && b == SimpleAtomicKind::Add);
}

bool areTypesCompatible(const ChainAtomicInfo &base,
                        const ChainAtomicInfo &next, Type &accumType) {
  if (base.kind == SimpleAtomicKind::Add ||
      base.kind == SimpleAtomicKind::Inc) {
    if (next.kind != SimpleAtomicKind::Add &&
        next.kind != SimpleAtomicKind::Inc)
      return false;

    if (next.kind == SimpleAtomicKind::Add) {
      if (!accumType)
        accumType = next.valueType;
      else if (accumType != next.valueType)
        return false;
    }
    return true;
  }

  // OR/XOR chains must be same kind and same value type.
  if (next.kind != base.kind)
    return false;
  if (!accumType)
    accumType = base.valueType;
  return accumType == next.valueType;
}

bool isIntegerLikeType(Type t) { return t && isa<IntegerType>(t); }

bool fuseBlockChains(Block &block) {
  bool changed = false;
  auto *module = block.getParentOp();
  if (!module)
    return false;
  OpBuilder builder(module);

  auto nextAtomicIt = [&](Block::iterator it)
      -> std::optional<std::pair<Block::iterator, ChainAtomicInfo>> {
    for (; it != block.end(); ++it) {
      if (auto info = getChainAtomicInfo(&*it))
        return std::make_pair(it, *info);
    }
    return std::nullopt;
  };

  for (auto cur = block.begin(); cur != block.end();) {
    auto startFound = nextAtomicIt(cur);
    if (!startFound)
      break;

    auto [startIt, startInfo] = *startFound;
    llvm::SmallVector<ChainAtomicInfo, 8> chain;
    chain.push_back(startInfo);

    Type accumType = (startInfo.kind == SimpleAtomicKind::Inc)
                         ? Type()
                         : startInfo.valueType;

    auto it = std::next(startIt);
    for (; it != block.end(); ++it) {
      auto nextInfoOpt = getChainAtomicInfo(&*it);
      if (!nextInfoOpt) {
        // Pure bookkeeping between two atomics (constants, casts, address
        // arithmetic: what ClangIR + cse leave behind) does not break a chain.
        if (isMemoryEffectFree(&*it))
          continue;
        break;
      }

      const ChainAtomicInfo &nextInfo = *nextInfoOpt;
      if (!haveSameTarget(startInfo, nextInfo))
        break;
      if (!canMixKinds(chain.back().kind, nextInfo.kind))
        break;
      if (!areTypesCompatible(startInfo, nextInfo, accumType))
        break;

      if (nextInfo.kind != SimpleAtomicKind::Inc &&
          !getKnownIntegerConstant(nextInfo.value))
        break;

      chain.push_back(nextInfo);
    }

    if (chain.size() < 2) {
      cur = std::next(startIt);
      continue;
    }

    builder.setInsertionPoint(chain.front().op);
    bool fused = false;

    if (startInfo.kind == SimpleAtomicKind::Add ||
        startInfo.kind == SimpleAtomicKind::Inc) {
      int64_t total = 0;
      bool valid = true;
      for (const ChainAtomicInfo &info : chain) {
        if (info.kind == SimpleAtomicKind::Inc) {
          total += 1;
          continue;
        }
        auto c = getKnownIntegerConstant(info.value);
        if (!c) {
          valid = false;
          break;
        }
        total += *c;
      }

      if (valid) {
        Type valueType = accumType;
        if (!valueType)
          valueType = inferElementTypeFromDest(startInfo.dest);
        if (isIntegerLikeType(valueType)) {
          Value constVal = createTypedIntegerConstant(
              builder, chain.front().op->getLoc(), valueType, total);
          if (startInfo.hasCtx) {
            builder.create<openshmem::CtxAtomicAddOp>(
                chain.front().op->getLoc(), startInfo.ctx, startInfo.dest,
                constVal, startInfo.pe);
          } else {
            builder.create<openshmem::AtomicAddOp>(chain.front().op->getLoc(),
                                                   startInfo.dest, constVal,
                                                   startInfo.pe);
          }
          fused = true;
        }
      }
    } else if (startInfo.kind == SimpleAtomicKind::Or ||
               startInfo.kind == SimpleAtomicKind::Xor) {
      bool valid = true;
      int64_t combined = (startInfo.kind == SimpleAtomicKind::Or) ? 0 : 0;
      for (const ChainAtomicInfo &info : chain) {
        auto c = getKnownIntegerConstant(info.value);
        if (!c) {
          valid = false;
          break;
        }
        if (startInfo.kind == SimpleAtomicKind::Or)
          combined |= *c;
        else
          combined ^= *c;
      }

      if (valid) {
        if (!isIntegerLikeType(startInfo.valueType)) {
          cur = std::next(startIt);
          continue;
        }
        if (startInfo.kind == SimpleAtomicKind::Xor && combined == 0) {
          fused = true; // Entire chain is a no-op.
        } else {
          Value constVal =
              createTypedIntegerConstant(builder, chain.front().op->getLoc(),
                                         startInfo.valueType, combined);
          if (startInfo.kind == SimpleAtomicKind::Or) {
            if (startInfo.hasCtx) {
              builder.create<openshmem::CtxAtomicOrOp>(
                  chain.front().op->getLoc(), startInfo.ctx, startInfo.dest,
                  constVal, startInfo.pe);
            } else {
              builder.create<openshmem::AtomicOrOp>(chain.front().op->getLoc(),
                                                    startInfo.dest, constVal,
                                                    startInfo.pe);
            }
          } else { // XOR
            if (startInfo.hasCtx) {
              builder.create<openshmem::CtxAtomicXorOp>(
                  chain.front().op->getLoc(), startInfo.ctx, startInfo.dest,
                  constVal, startInfo.pe);
            } else {
              builder.create<openshmem::AtomicXorOp>(chain.front().op->getLoc(),
                                                     startInfo.dest, constVal,
                                                     startInfo.pe);
            }
          }
          fused = true;
        }
      }
    }

    if (!fused) {
      cur = std::next(startIt);
      continue;
    }

    for (const ChainAtomicInfo &info : chain)
      info.op->erase();

    changed = true;
    cur = block.begin();
  }

  return changed;
}

bool fuseAtomicChains(ModuleOp module) {
  bool changed = false;
  bool localChanged = false;
  do {
    localChanged = false;
    module.walk([&](Block *block) {
      if (fuseBlockChains(*block))
        localChanged = true;
    });
    changed = changed || localChanged;
  } while (localChanged);
  return changed;
}

struct FuseAtomicFetchAddPattern
    : public OpRewritePattern<openshmem::AtomicFetchAddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(openshmem::AtomicFetchAddOp op,
                                PatternRewriter &rewriter) const override {
    Type resultType = op->getResult(0).getType();

    if (isIntegerConstant(op.getValue(), 0)) {
      rewriter.replaceOpWithNewOp<openshmem::AtomicFetchOp>(
          op, resultType, op.getDest(), op.getPe());
      return success();
    }

    if (isIntegerConstant(op.getValue(), 1)) {
      if (resultIsUnused(op)) {
        rewriter.replaceOpWithNewOp<openshmem::AtomicIncOp>(op, op.getDest(),
                                                            op.getPe());
      } else {
        rewriter.replaceOpWithNewOp<openshmem::AtomicFetchIncOp>(
            op, resultType, op.getDest(), op.getPe());
      }
      return success();
    }

    if (resultIsUnused(op)) {
      rewriter.replaceOpWithNewOp<openshmem::AtomicAddOp>(
          op, op.getDest(), op.getValue(), op.getPe());
      return success();
    }

    return failure();
  }
};

struct FuseCtxAtomicFetchAddPattern
    : public OpRewritePattern<openshmem::CtxAtomicFetchAddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(openshmem::CtxAtomicFetchAddOp op,
                                PatternRewriter &rewriter) const override {
    Type resultType = op->getResult(0).getType();

    if (isIntegerConstant(op.getValue(), 0)) {
      rewriter.replaceOpWithNewOp<openshmem::CtxAtomicFetchOp>(
          op, resultType, op.getCtx(), op.getDest(), op.getPe());
      return success();
    }

    if (isIntegerConstant(op.getValue(), 1)) {
      if (resultIsUnused(op)) {
        rewriter.replaceOpWithNewOp<openshmem::CtxAtomicIncOp>(
            op, op.getCtx(), op.getDest(), op.getPe());
      } else {
        rewriter.replaceOpWithNewOp<openshmem::CtxAtomicFetchIncOp>(
            op, resultType, op.getCtx(), op.getDest(), op.getPe());
      }
      return success();
    }

    if (resultIsUnused(op)) {
      rewriter.replaceOpWithNewOp<openshmem::CtxAtomicAddOp>(
          op, op.getCtx(), op.getDest(), op.getValue(), op.getPe());
      return success();
    }

    return failure();
  }
};

struct FuseAtomicFetchIncPattern
    : public OpRewritePattern<openshmem::AtomicFetchIncOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(openshmem::AtomicFetchIncOp op,
                                PatternRewriter &rewriter) const override {
    if (!resultIsUnused(op))
      return failure();
    rewriter.replaceOpWithNewOp<openshmem::AtomicIncOp>(op, op.getDest(),
                                                        op.getPe());
    return success();
  }
};

struct FuseCtxAtomicFetchIncPattern
    : public OpRewritePattern<openshmem::CtxAtomicFetchIncOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(openshmem::CtxAtomicFetchIncOp op,
                                PatternRewriter &rewriter) const override {
    if (!resultIsUnused(op))
      return failure();
    rewriter.replaceOpWithNewOp<openshmem::CtxAtomicIncOp>(
        op, op.getCtx(), op.getDest(), op.getPe());
    return success();
  }
};

template <typename FetchOp, typename NonFetchOp>
struct FuseUnusedAtomicFetchValuePattern : public OpRewritePattern<FetchOp> {
  using OpRewritePattern<FetchOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(FetchOp op,
                                PatternRewriter &rewriter) const override {
    if (!resultIsUnused(op))
      return failure();
    rewriter.replaceOpWithNewOp<NonFetchOp>(op, op.getDest(), op.getValue(),
                                            op.getPe());
    return success();
  }
};

template <typename FetchOp, typename NonFetchOp>
struct FuseUnusedCtxAtomicFetchValuePattern : public OpRewritePattern<FetchOp> {
  using OpRewritePattern<FetchOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(FetchOp op,
                                PatternRewriter &rewriter) const override {
    if (!resultIsUnused(op))
      return failure();
    rewriter.replaceOpWithNewOp<NonFetchOp>(op, op.getCtx(), op.getDest(),
                                            op.getValue(), op.getPe());
    return success();
  }
};

struct AtomicFusionPass : public impl::AtomicFusionPassBase<AtomicFusionPass> {
  void runOnOperation() override {
    // First do local fetch/non-fetch canonicalizations greedily.
    RewritePatternSet patterns(&getContext());
    patterns
        .add<FuseAtomicFetchAddPattern, FuseCtxAtomicFetchAddPattern,
             FuseAtomicFetchIncPattern, FuseCtxAtomicFetchIncPattern,
             FuseUnusedAtomicFetchValuePattern<openshmem::AtomicFetchOrOp,
                                               openshmem::AtomicOrOp>,
             FuseUnusedAtomicFetchValuePattern<openshmem::AtomicFetchXorOp,
                                               openshmem::AtomicXorOp>,
             FuseUnusedCtxAtomicFetchValuePattern<openshmem::CtxAtomicFetchOrOp,
                                                  openshmem::CtxAtomicOrOp>,
             FuseUnusedCtxAtomicFetchValuePattern<
                 openshmem::CtxAtomicFetchXorOp, openshmem::CtxAtomicXorOp>>(
            &getContext());

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();

    // Then fuse consecutive compatible atomic chains on the same
    // destination/PE.
    (void)fuseAtomicChains(getOperation());
  }
};

struct OpenSHMEMNoOpPass
    : public impl::OpenSHMEMNoOpPassBase<OpenSHMEMNoOpPass> {
  void runOnOperation() override {}
};

} // namespace

std::unique_ptr<Pass> createAtomicFusionPass() {
  return std::make_unique<AtomicFusionPass>();
}

std::unique_ptr<Pass> createOpenSHMEMNoOpPass() {
  return std::make_unique<OpenSHMEMNoOpPass>();
}

} // namespace openshmem
} // namespace mlir
