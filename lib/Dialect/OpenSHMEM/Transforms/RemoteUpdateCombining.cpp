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
#include "mlir/Interfaces/SideEffectInterfaces.h"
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

// Works on runs of updates with nothing but side-effect-free ops in between.
// Any other op ends the run: a fence or synchronization orders the updates, and
// a call, load, store or other communication may observe them.
//
// Within a run:
//   * constant ORs into one target combine into the first. ORs commute, so ORs
//     into other targets may sit in between, aliasing or not.
//   * a set is dropped if it repeats the set just before it. Any other update
//   in
//     between may have changed the target (two different SSA pointers or PEs
//     can name the same word), so it makes the earlier set stale.
struct RemoteUpdateCombiningPass
    : public impl::RemoteUpdateCombiningPassBase<RemoteUpdateCombiningPass> {
  void runOnOperation() override {
    getOperation().walk([&](Block *block) {
      std::optional<UpdateKey> lastSet;
      llvm::SmallVector<OrBucket, 16> orBuckets;

      auto flushBuckets = [&]() {
        for (OrBucket &bucket : orBuckets) {
          if (getUpdateKey(bucket.firstOp)->constantValue ==
              bucket.combinedValue)
            continue;
          OpBuilder builder(bucket.firstOp);
          Value combined = createTypedIntegerConstant(
              builder, bucket.firstOp->getLoc(), bucket.valueType,
              bucket.combinedValue);
          // By accessor: the value is operand 1 of atomic_or but operand 2 of
          // ctx_atomic_or.
          if (auto atomicOr = dyn_cast<openshmem::AtomicOrOp>(bucket.firstOp))
            atomicOr.getValueMutable().assign(combined);
          else
            cast<openshmem::CtxAtomicOrOp>(bucket.firstOp)
                .getValueMutable()
                .assign(combined);
        }
        orBuckets.clear();
      };

      for (Operation &op : llvm::make_early_inc_range(*block)) {
        if (isMemoryEffectFree(&op))
          continue;

        std::optional<UpdateKey> key = getUpdateKey(&op);
        if (!key) {
          flushBuckets();
          lastSet.reset();
          continue;
        }

        if (key->kind == IdempotentKind::AtomicSet) {
          flushBuckets();
          if (lastSet && sameKey(*lastSet, *key))
            op.erase();
          else
            lastSet = key;
          continue;
        }

        lastSet.reset();
        auto *bucket = llvm::find_if(orBuckets, [&](const OrBucket &b) {
          return sameOrBucketTarget(b, key->dest, key->pe, key->ctx,
                                    key->valueType);
        });
        if (bucket != orBuckets.end()) {
          bucket->combinedValue |= key->constantValue;
          op.erase();
        } else {
          orBuckets.push_back(OrBucket{key->dest, key->pe, key->ctx,
                                       key->valueType, key->constantValue,
                                       &op});
        }
      }

      flushBuckets();
    });
  }
};

} // namespace

std::unique_ptr<Pass> createRemoteUpdateCombiningPass() {
  return std::make_unique<RemoteUpdateCombiningPass>();
}

} // namespace openshmem
} // namespace mlir
