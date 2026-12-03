//===- RemoteUpdateCombining.cpp - OpenSHMEM remote update combining ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

namespace mlir {
namespace openshmem {

#define GEN_PASS_DEF_REMOTEUPDATECOMBININGPASS
#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h.inc"

namespace {

enum class IdempotentKind { AtomicOr, AtomicSet };

struct UpdateKey {
  IdempotentKind kind;
  Value dest;
  Value pe;
  Value ctx;
  int64_t constantValue;
  Type valueType;
};

struct OrBucket {
  Value dest;
  Value pe;
  Value ctx;
  Type valueType;
  int64_t combinedValue;
  Operation *firstOp;
};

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

  if (definingOp->getName().getStringRef() == "cir.cast" &&
      definingOp->getNumOperands() == 1)
    return getKnownIntegerConstant(definingOp->getOperand(0), seen);

  Attribute attr = definingOp->getAttr("value");
  if (!attr && definingOp->getAttrs().size() == 1)
    attr = definingOp->getAttrs().begin()->getValue();
  if (auto integerAttr = dyn_cast_or_null<IntegerAttr>(attr))
    return integerAttr.getValue().getSExtValue();
  // ClangIR constants: `cir.const #cir.int<7> : !s32i` (a cir::IntAttr, not a
  // builtin IntegerAttr). Same decoding as AtomicFusion.
  if (attr && definingOp->getName().getStringRef() == "cir.const") {
    std::string text;
    llvm::raw_string_ostream os(text);
    attr.print(os);
    os.flush();
    llvm::StringRef ref(text);
    size_t begin = ref.find('<'), end = ref.find('>');
    if (begin != llvm::StringRef::npos && end != llvm::StringRef::npos &&
        end > begin + 1) {
      int64_t parsed = 0;
      if (!ref.slice(begin + 1, end).getAsInteger(10, parsed))
        return parsed;
    }
  }

  return std::nullopt;
}

std::optional<int64_t> getKnownIntegerConstant(Value value) {
  llvm::SmallPtrSet<Value, 8> seen;
  return getKnownIntegerConstant(value, seen);
}

bool sameKey(const UpdateKey &a, const UpdateKey &b) {
  return a.kind == b.kind && a.dest == b.dest && a.pe == b.pe &&
         a.ctx == b.ctx && a.constantValue == b.constantValue &&
         a.valueType == b.valueType;
}

bool sameOrBucketTarget(const OrBucket &bucket, Value dest, Value pe, Value ctx,
                        Type valueType) {
  return bucket.dest == dest && bucket.pe == pe && bucket.ctx == ctx &&
         bucket.valueType == valueType;
}

bool isSyncBoundary(Operation *op) {
  return isa<openshmem::BarrierAllOp, openshmem::BarrierOp, openshmem::QuietOp>(
      op);
}

Value createTypedIntegerConstant(OpBuilder &builder, Location loc, Type type,
                                 int64_t value) {
  if (auto intTy = dyn_cast<IntegerType>(type))
    return builder.create<arith::ConstantIntOp>(loc, intTy, value);

  Value i64Const = builder.create<arith::ConstantIntOp>(loc, value, 64);
  return builder.create<UnrealizedConversionCastOp>(loc, type, i64Const)
      .getResult(0);
}

std::optional<UpdateKey> getUpdateKey(Operation *op) {
  if (auto atomicOr = dyn_cast<openshmem::AtomicOrOp>(op)) {
    auto cst = getKnownIntegerConstant(atomicOr.getValue());
    if (!cst)
      return std::nullopt;
    return UpdateKey{IdempotentKind::AtomicOr,
                     atomicOr.getDest(),
                     atomicOr.getPe(),
                     Value(),
                     *cst,
                     atomicOr.getValue().getType()};
  }
  if (auto atomicOr = dyn_cast<openshmem::CtxAtomicOrOp>(op)) {
    auto cst = getKnownIntegerConstant(atomicOr.getValue());
    if (!cst)
      return std::nullopt;
    return UpdateKey{IdempotentKind::AtomicOr,
                     atomicOr.getDest(),
                     atomicOr.getPe(),
                     atomicOr.getCtx(),
                     *cst,
                     atomicOr.getValue().getType()};
  }
  if (auto atomicSet = dyn_cast<openshmem::AtomicSetOp>(op)) {
    auto cst = getKnownIntegerConstant(atomicSet.getValue());
    if (!cst)
      return std::nullopt;
    return UpdateKey{IdempotentKind::AtomicSet,
                     atomicSet.getDest(),
                     atomicSet.getPe(),
                     Value(),
                     *cst,
                     atomicSet.getValue().getType()};
  }
  if (auto atomicSet = dyn_cast<openshmem::CtxAtomicSetOp>(op)) {
    auto cst = getKnownIntegerConstant(atomicSet.getValue());
    if (!cst)
      return std::nullopt;
    return UpdateKey{IdempotentKind::AtomicSet,
                     atomicSet.getDest(),
                     atomicSet.getPe(),
                     atomicSet.getCtx(),
                     *cst,
                     atomicSet.getValue().getType()};
  }
  return std::nullopt;
}

struct RemoteUpdateCombiningPass
    : public impl::RemoteUpdateCombiningPassBase<RemoteUpdateCombiningPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool changed = false;

    module.walk([&](Block *block) {
      llvm::SmallVector<UpdateKey, 32> seenKeys;
      llvm::SmallVector<OrBucket, 16> orBuckets;

      auto flushBuckets = [&]() {
        for (OrBucket &bucket : orBuckets) {
          auto original = getUpdateKey(bucket.firstOp);
          if (!original || original->constantValue == bucket.combinedValue)
            continue;

          OpBuilder builder(bucket.firstOp);
          Value newConst = createTypedIntegerConstant(
              builder, bucket.firstOp->getLoc(), bucket.valueType,
              bucket.combinedValue);
          bucket.firstOp->setOperand(/*value=*/1, newConst);
          changed = true;
        }
        orBuckets.clear();
      };

      for (Operation &op : llvm::make_early_inc_range(*block)) {
        if (isSyncBoundary(&op)) {
          flushBuckets();
          seenKeys.clear();
          continue;
        }

        if (auto atomicOr = dyn_cast<openshmem::AtomicOrOp>(op)) {
          std::optional<int64_t> cst =
              getKnownIntegerConstant(atomicOr.getValue());
          if (!cst) {
            flushBuckets();
            continue;
          }

          bool merged = false;
          for (OrBucket &bucket : orBuckets) {
            if (!sameOrBucketTarget(bucket, atomicOr.getDest(),
                                    atomicOr.getPe(), Value(),
                                    atomicOr.getValue().getType()))
              continue;
            bucket.combinedValue |= *cst;
            op.erase();
            changed = true;
            merged = true;
            break;
          }
          if (merged)
            continue;

          orBuckets.push_back(OrBucket{atomicOr.getDest(), atomicOr.getPe(),
                                       Value(), atomicOr.getValue().getType(),
                                       *cst, &op});
          continue;
        }

        if (auto atomicOr = dyn_cast<openshmem::CtxAtomicOrOp>(op)) {
          std::optional<int64_t> cst =
              getKnownIntegerConstant(atomicOr.getValue());
          if (!cst) {
            flushBuckets();
            continue;
          }

          bool merged = false;
          for (OrBucket &bucket : orBuckets) {
            if (!sameOrBucketTarget(bucket, atomicOr.getDest(),
                                    atomicOr.getPe(), atomicOr.getCtx(),
                                    atomicOr.getValue().getType()))
              continue;
            bucket.combinedValue |= *cst;
            op.erase();
            changed = true;
            merged = true;
            break;
          }
          if (merged)
            continue;

          orBuckets.push_back(
              OrBucket{atomicOr.getDest(), atomicOr.getPe(), atomicOr.getCtx(),
                       atomicOr.getValue().getType(), *cst, &op});
          continue;
        }

        auto key = getUpdateKey(&op);
        if (!key)
          continue;

        bool duplicate = false;
        for (const UpdateKey &seen : seenKeys) {
          if (sameKey(seen, *key)) {
            duplicate = true;
            break;
          }
        }
        if (duplicate) {
          op.erase();
          changed = true;
        } else {
          seenKeys.push_back(*key);
        }
      }

      flushBuckets();
    });

    (void)changed;
  }
};

} // namespace

std::unique_ptr<Pass> createRemoteUpdateCombiningPass() {
  return std::make_unique<RemoteUpdateCombiningPass>();
}

} // namespace openshmem
} // namespace mlir
