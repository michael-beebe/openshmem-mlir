//===- MessageAggregation.cpp - OpenSHMEM message aggregation pass --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

#include "llvm/Support/raw_ostream.h"
#include <cstring>
namespace mlir {
namespace openshmem {

#define GEN_PASS_DEF_MESSAGEAGGREGATIONPASS
#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h.inc"

namespace {

enum class Direction { Put, Get };
enum class Variant { Mem, Typed };

struct BaseWithOffset {
  Value base;
  int64_t byteOffset = 0;
};

struct MessageCandidate {
  Operation *op = nullptr;
  Direction direction = Direction::Put;
  bool isNbi = false;
  Variant variant = Variant::Mem;
  Value remote;
  Value local;
  Value size;
  Value pe;
  Value ctx;
  BaseWithOffset remoteAddr;
  BaseWithOffset localAddr;
  int64_t sizeBytes = 0;
  int64_t elementBytes = 1;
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

std::optional<int64_t> getElementByteWidth(Type elementType) {
  if (auto intTy = dyn_cast<IntegerType>(elementType))
    return (intTy.getWidth() + 7) / 8;
  if (elementType.isF16() || elementType.isBF16())
    return 2;
  if (elementType.isF32())
    return 4;
  if (elementType.isF64())
    return 8;
  if (isa<Float80Type>(elementType))
    return 16;
  if (elementType.isF128())
    return 16;
  if (elementType.isIndex())
    return 8;
  return std::nullopt;
}

std::optional<BaseWithOffset> computeAddressBaseAndOffset(Value value) {
  Value current = value;
  int64_t offsetBytes = 0;

  while (true) {
    if (auto castOp = current.getDefiningOp<UnrealizedConversionCastOp>()) {
      if (castOp.getInputs().size() == 1) {
        current = castOp.getInputs().front();
        continue;
      }
    }

    if (auto castOp = current.getDefiningOp<memref::CastOp>()) {
      current = castOp.getSource();
      continue;
    }

    if (auto subview = current.getDefiningOp<memref::SubViewOp>()) {
      auto offsets = subview.getStaticOffsets();
      if (offsets.size() != 1 || offsets[0] == ShapedType::kDynamic)
        return std::nullopt;

      auto srcTy = dyn_cast<MemRefType>(subview.getSource().getType());
      if (!srcTy || srcTy.getRank() != 1)
        return std::nullopt;

      auto elemBytes = getElementByteWidth(srcTy.getElementType());
      if (!elemBytes)
        return std::nullopt;
      offsetBytes += offsets[0] * (*elemBytes);
      current = subview.getSource();
      continue;
    }

    // ClangIR pointer arithmetic `p + c` (cir.ptr_stride %p, %c) with a
    // constant stride: advance by c * sizeof(pointee). The Transforms library
    // does not link the CIR dialect, so the pointee width is read from the
    // printed type
    // (`!cir.ptr<!cir.float>`, `!cir.ptr<!cir.int<s, 32>>`, ...).
    if (Operation *def = current.getDefiningOp()) {
      if (def->getName().getStringRef() == "cir.ptr_stride" &&
          def->getNumOperands() == 2 && def->getNumResults() == 1) {
        auto stride = getKnownIntegerConstant(def->getOperand(1));
        if (!stride)
          break; // `base + variable`: this pointer IS the base for the run
        std::string tyStr;
        llvm::raw_string_ostream os(tyStr);
        def->getResult(0).getType().print(os);
        auto pointee = StringRef(os.str());
        if (!pointee.consume_front("!cir.ptr<"))
          return std::nullopt;
        int64_t bytes = 0;
        if (pointee.starts_with("!cir.float"))
          bytes = 4;
        else if (pointee.starts_with("!cir.double"))
          bytes = 8;
        else if (pointee.starts_with("!cir.ptr"))
          bytes = 8;
        else if (pointee.starts_with("!cir.int<")) {
          StringRef w = pointee.drop_front(strlen("!cir.int<"));
          w = w.drop_until([](char ch) { return ch == ','; })
                  .drop_front(1)
                  .ltrim();
          int64_t bits = 0;
          if (w.consumeInteger(10, bits) || bits <= 0 || bits % 8)
            return std::nullopt;
          bytes = bits / 8;
        } else
          return std::nullopt;
        offsetBytes += (*stride) * bytes;
        current = def->getOperand(0);
        continue;
      }
    }
    if (auto offsetOp = current.getDefiningOp<openshmem::OffsetOp>()) {
      auto off = getKnownIntegerConstant(offsetOp.getOffsetElems());
      if (!off)
        return std::nullopt;

      auto baseTy = dyn_cast<MemRefType>(offsetOp.getBase().getType());
      if (!baseTy)
        return std::nullopt;
      auto elemBytes = getElementByteWidth(baseTy.getElementType());
      if (!elemBytes)
        return std::nullopt;
      offsetBytes += (*off) * (*elemBytes);
      current = offsetOp.getBase();
      continue;
    }

    break;
  }

  return BaseWithOffset{current, offsetBytes};
}

std::optional<MessageCandidate> asCandidate(Operation *op) {
  if (auto put = dyn_cast<openshmem::PutmemOp>(op)) {
    auto sz = getKnownIntegerConstant(put.getSize());
    auto remote = computeAddressBaseAndOffset(put.getDest());
    auto local = computeAddressBaseAndOffset(put.getSrc());
    if (!sz || !remote || !local || *sz <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Put,
                            false,
                            Variant::Mem,
                            put.getDest(),
                            put.getSrc(),
                            put.getSize(),
                            put.getPe(),
                            Value(),
                            *remote,
                            *local,
                            *sz,
                            1};
  }
  if (auto put = dyn_cast<openshmem::PutmemNbiOp>(op)) {
    auto sz = getKnownIntegerConstant(put.getNelems());
    auto remote = computeAddressBaseAndOffset(put.getDest());
    auto local = computeAddressBaseAndOffset(put.getSrc());
    if (!sz || !remote || !local || *sz <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Put,
                            true,
                            Variant::Mem,
                            put.getDest(),
                            put.getSrc(),
                            put.getNelems(),
                            put.getPe(),
                            Value(),
                            *remote,
                            *local,
                            *sz,
                            1};
  }
  if (auto get = dyn_cast<openshmem::GetmemOp>(op)) {
    auto sz = getKnownIntegerConstant(get.getSize());
    auto remote = computeAddressBaseAndOffset(get.getSrc());
    auto local = computeAddressBaseAndOffset(get.getDest());
    if (!sz || !remote || !local || *sz <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Get,
                            false,
                            Variant::Mem,
                            get.getSrc(),
                            get.getDest(),
                            get.getSize(),
                            get.getPe(),
                            Value(),
                            *remote,
                            *local,
                            *sz,
                            1};
  }
  if (auto get = dyn_cast<openshmem::GetmemNbiOp>(op)) {
    auto sz = getKnownIntegerConstant(get.getNelems());
    auto remote = computeAddressBaseAndOffset(get.getSrc());
    auto local = computeAddressBaseAndOffset(get.getDest());
    if (!sz || !remote || !local || *sz <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Get,
                            true,
                            Variant::Mem,
                            get.getSrc(),
                            get.getDest(),
                            get.getNelems(),
                            get.getPe(),
                            Value(),
                            *remote,
                            *local,
                            *sz,
                            1};
  }
  if (auto put = dyn_cast<openshmem::PutOp>(op)) {
    auto nelems = getKnownIntegerConstant(put.getNelems());
    auto remote = computeAddressBaseAndOffset(put.getDest());
    auto local = computeAddressBaseAndOffset(put.getSource());
    auto remoteTy = dyn_cast<MemRefType>(put.getDest().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Put,
                            false,
                            Variant::Typed,
                            put.getDest(),
                            put.getSource(),
                            put.getNelems(),
                            put.getPe(),
                            Value(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  if (auto put = dyn_cast<openshmem::PutNbiOp>(op)) {
    auto nelems = getKnownIntegerConstant(put.getNelems());
    auto remote = computeAddressBaseAndOffset(put.getDest());
    auto local = computeAddressBaseAndOffset(put.getSource());
    auto remoteTy = dyn_cast<MemRefType>(put.getDest().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Put,
                            true,
                            Variant::Typed,
                            put.getDest(),
                            put.getSource(),
                            put.getNelems(),
                            put.getPe(),
                            Value(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  if (auto get = dyn_cast<openshmem::GetOp>(op)) {
    auto nelems = getKnownIntegerConstant(get.getNelems());
    auto remote = computeAddressBaseAndOffset(get.getSource());
    auto local = computeAddressBaseAndOffset(get.getDest());
    auto remoteTy = dyn_cast<MemRefType>(get.getSource().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Get,
                            false,
                            Variant::Typed,
                            get.getSource(),
                            get.getDest(),
                            get.getNelems(),
                            get.getPe(),
                            Value(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  if (auto get = dyn_cast<openshmem::GetNbiOp>(op)) {
    auto nelems = getKnownIntegerConstant(get.getNelems());
    auto remote = computeAddressBaseAndOffset(get.getSource());
    auto local = computeAddressBaseAndOffset(get.getDest());
    auto remoteTy = dyn_cast<MemRefType>(get.getSource().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Get,
                            true,
                            Variant::Typed,
                            get.getSource(),
                            get.getDest(),
                            get.getNelems(),
                            get.getPe(),
                            Value(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  if (auto put = dyn_cast<openshmem::CtxPutOp>(op)) {
    auto nelems = getKnownIntegerConstant(put.getNelems());
    auto remote = computeAddressBaseAndOffset(put.getDest());
    auto local = computeAddressBaseAndOffset(put.getSource());
    auto remoteTy = dyn_cast<MemRefType>(put.getDest().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Put,
                            false,
                            Variant::Typed,
                            put.getDest(),
                            put.getSource(),
                            put.getNelems(),
                            put.getPe(),
                            put.getCtx(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  if (auto put = dyn_cast<openshmem::CtxPutNbiOp>(op)) {
    auto nelems = getKnownIntegerConstant(put.getNelems());
    auto remote = computeAddressBaseAndOffset(put.getDest());
    auto local = computeAddressBaseAndOffset(put.getSource());
    auto remoteTy = dyn_cast<MemRefType>(put.getDest().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Put,
                            true,
                            Variant::Typed,
                            put.getDest(),
                            put.getSource(),
                            put.getNelems(),
                            put.getPe(),
                            put.getCtx(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  if (auto get = dyn_cast<openshmem::CtxGetOp>(op)) {
    auto nelems = getKnownIntegerConstant(get.getNelems());
    auto remote = computeAddressBaseAndOffset(get.getSource());
    auto local = computeAddressBaseAndOffset(get.getDest());
    auto remoteTy = dyn_cast<MemRefType>(get.getSource().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Get,
                            false,
                            Variant::Typed,
                            get.getSource(),
                            get.getDest(),
                            get.getNelems(),
                            get.getPe(),
                            get.getCtx(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  if (auto get = dyn_cast<openshmem::CtxGetNbiOp>(op)) {
    auto nelems = getKnownIntegerConstant(get.getNelems());
    auto remote = computeAddressBaseAndOffset(get.getSource());
    auto local = computeAddressBaseAndOffset(get.getDest());
    auto remoteTy = dyn_cast<MemRefType>(get.getSource().getType());
    auto elemBytes = remoteTy ? getElementByteWidth(remoteTy.getElementType())
                              : std::nullopt;
    if (!nelems || !remote || !local || !elemBytes || *nelems <= 0)
      return std::nullopt;
    return MessageCandidate{op,
                            Direction::Get,
                            true,
                            Variant::Typed,
                            get.getSource(),
                            get.getDest(),
                            get.getNelems(),
                            get.getPe(),
                            get.getCtx(),
                            *remote,
                            *local,
                            (*nelems) * (*elemBytes),
                            *elemBytes};
  }
  return std::nullopt;
}

bool sameCommunicationKey(const MessageCandidate &a,
                          const MessageCandidate &b) {
  return a.direction == b.direction && a.isNbi == b.isNbi &&
         a.variant == b.variant && a.pe == b.pe && a.ctx == b.ctx &&
         a.remoteAddr.base == b.remoteAddr.base &&
         a.localAddr.base == b.localAddr.base &&
         a.elementBytes == b.elementBytes;
}

bool contiguousOrDuplicate(const MessageCandidate &prev,
                           const MessageCandidate &next, int64_t maxGap) {
  int64_t prevRemoteEnd = prev.remoteAddr.byteOffset + prev.sizeBytes;
  int64_t prevLocalEnd = prev.localAddr.byteOffset + prev.sizeBytes;
  int64_t remoteGap = next.remoteAddr.byteOffset - prevRemoteEnd;
  int64_t localGap = next.localAddr.byteOffset - prevLocalEnd;

  bool duplicate = prev.remoteAddr.byteOffset == next.remoteAddr.byteOffset &&
                   prev.localAddr.byteOffset == next.localAddr.byteOffset &&
                   prev.sizeBytes == next.sizeBytes;
  if (duplicate)
    return true;

  if (remoteGap != localGap)
    return false;
  if (remoteGap < 0)
    return false;
  return remoteGap <= maxGap;
}

Value createIndexConstant(OpBuilder &builder, Location loc, int64_t value) {
  return builder.create<arith::ConstantIndexOp>(loc, value);
}

bool tryAggregateRun(ArrayRef<MessageCandidate> run, OpBuilder &builder,
                     bool enablePut, bool enableGet, int64_t minMessageSize,
                     int64_t maxGap) {
  if (run.size() < 2)
    return false;
  const MessageCandidate &first = run.front();
  const MessageCandidate &last = run.back();

  if ((first.direction == Direction::Put && !enablePut) ||
      (first.direction == Direction::Get && !enableGet))
    return false;
  if (first.sizeBytes < minMessageSize)
    return false;

  for (size_t i = 1; i < run.size(); ++i) {
    if (!sameCommunicationKey(first, run[i]))
      return false;
    if (!contiguousOrDuplicate(run[i - 1], run[i], maxGap))
      return false;
  }

  bool allDuplicates = true;
  for (size_t i = 1; i < run.size(); ++i) {
    bool duplicate =
        run[i - 1].remoteAddr.byteOffset == run[i].remoteAddr.byteOffset &&
        run[i - 1].localAddr.byteOffset == run[i].localAddr.byteOffset &&
        run[i - 1].sizeBytes == run[i].sizeBytes;
    if (!duplicate) {
      allDuplicates = false;
      break;
    }
  }

  int64_t aggregateBytes = 0;
  if (allDuplicates) {
    // Conservative degenerate behavior: duplicates collapse to a single
    // transfer.
    aggregateBytes = first.sizeBytes;
  } else {
    int64_t firstStart = first.remoteAddr.byteOffset;
    int64_t lastEnd = last.remoteAddr.byteOffset + last.sizeBytes;
    aggregateBytes = lastEnd - firstStart;
  }

  if (aggregateBytes <= 0)
    return false;

  builder.setInsertionPoint(first.op);
  Value newSize =
      createIndexConstant(builder, first.op->getLoc(), aggregateBytes);
  int64_t aggregateElems = aggregateBytes;
  if (first.variant == Variant::Typed) {
    if (first.elementBytes <= 0 || (aggregateBytes % first.elementBytes) != 0)
      return false;
    aggregateElems = aggregateBytes / first.elementBytes;
    newSize = createIndexConstant(builder, first.op->getLoc(), aggregateElems);
  }

  Value dest = first.direction == Direction::Put ? first.remote : first.local;
  Value src = first.direction == Direction::Put ? first.local : first.remote;

  if (first.variant == Variant::Mem) {
    if (first.direction == Direction::Put && !first.isNbi) {
      builder.create<openshmem::PutmemOp>(first.op->getLoc(), dest, src,
                                          newSize, first.pe);
    } else if (first.direction == Direction::Put && first.isNbi) {
      builder.create<openshmem::PutmemNbiOp>(first.op->getLoc(), dest, src,
                                             newSize, first.pe);
    } else if (first.direction == Direction::Get && !first.isNbi) {
      builder.create<openshmem::GetmemOp>(first.op->getLoc(), dest, src,
                                          newSize, first.pe);
    } else {
      builder.create<openshmem::GetmemNbiOp>(first.op->getLoc(), dest, src,
                                             newSize, first.pe);
    }
  } else {
    if (first.ctx) {
      if (first.direction == Direction::Put && !first.isNbi) {
        builder.create<openshmem::CtxPutOp>(first.op->getLoc(), first.ctx, dest,
                                            src, newSize, first.pe);
      } else if (first.direction == Direction::Put && first.isNbi) {
        builder.create<openshmem::CtxPutNbiOp>(first.op->getLoc(), first.ctx,
                                               dest, src, newSize, first.pe);
      } else if (first.direction == Direction::Get && !first.isNbi) {
        builder.create<openshmem::CtxGetOp>(first.op->getLoc(), first.ctx, dest,
                                            src, newSize, first.pe);
      } else {
        builder.create<openshmem::CtxGetNbiOp>(first.op->getLoc(), first.ctx,
                                               dest, src, newSize, first.pe);
      }
    } else {
      if (first.direction == Direction::Put && !first.isNbi) {
        builder.create<openshmem::PutOp>(first.op->getLoc(), dest, src, newSize,
                                         first.pe);
      } else if (first.direction == Direction::Put && first.isNbi) {
        builder.create<openshmem::PutNbiOp>(first.op->getLoc(), dest, src,
                                            newSize, first.pe);
      } else if (first.direction == Direction::Get && !first.isNbi) {
        builder.create<openshmem::GetOp>(first.op->getLoc(), dest, src, newSize,
                                         first.pe);
      } else {
        builder.create<openshmem::GetNbiOp>(first.op->getLoc(), dest, src,
                                            newSize, first.pe);
      }
    }
  }

  for (const MessageCandidate &c : run)
    c.op->erase();
  return true;
}

bool aggregateMessagesInBlock(Block &block, bool enablePut, bool enableGet,
                              int64_t minMessageSize, int64_t maxGap) {
  bool changed = false;
  auto *parentOp = block.getParentOp();
  if (!parentOp)
    return false;
  OpBuilder builder(parentOp);

  auto it = block.begin();
  while (it != block.end()) {
    auto cand = asCandidate(&*it);
    if (!cand) {
      ++it;
      continue;
    }

    llvm::SmallVector<MessageCandidate, 8> run;
    run.push_back(*cand);

    auto jt = std::next(it);
    for (; jt != block.end(); ++jt) {
      auto nextCand = asCandidate(&*jt);
      if (!nextCand) {
        if (isMemoryEffectFree(&*jt)) // constants / casts / address arithmetic
          continue;
        break;
      }
      if (!sameCommunicationKey(run.back(), *nextCand))
        break;
      run.push_back(*nextCand);
    }

    if (tryAggregateRun(run, builder, enablePut, enableGet, minMessageSize,
                        maxGap)) {
      changed = true;
      it = block.begin();
      continue;
    }

    it = std::next(it);
  }

  return changed;
}

struct MessageAggregationPass
    : public impl::MessageAggregationPassBase<MessageAggregationPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool changed = false;
    bool localChanged = false;
    do {
      localChanged = false;
      module.walk([&](Block *block) {
        if (aggregateMessagesInBlock(*block, enablePutAggregation,
                                     enableGetAggregation, minMessageSize,
                                     maxCoalescingDistance))
          localChanged = true;
      });
      changed = changed || localChanged;
    } while (localChanged);

    (void)changed;
  }
};

} // namespace

std::unique_ptr<Pass> createMessageAggregationPass() {
  return std::make_unique<MessageAggregationPass>();
}

} // namespace openshmem
} // namespace mlir
