//===- OpenSHMEMToLLVM.cpp - OpenSHMEM to LLVM conversion ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/OpenSHMEMToLLVM/OpenSHMEMToLLVM.h"
#include "AtomicOpsToLLVM.h"
#include "CollectiveOpsToLLVM.h"
#include "ContextOpsToLLVM.h"
#include "MemoryOpsToLLVM.h"
#include "OpenSHMEMConversionUtils.h"
#include "Pt2ptSyncOpsToLLVM.h"
#include "RMAOpsToLLVM.h"
#include "SetupOpsToLLVM.h"
#include "ShmemgOpsToLLVM.h"
#include "SyncOpsToLLVM.h"
#include "TeamOpsToLLVM.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenSHMEM/IR/CABI.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include <memory>

namespace mlir {
#define GEN_PASS_DEF_CONVERTOPENSHMEMTOLLVMPASS
#include "mlir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::openshmem;

namespace {
bool hasOnlyNoUndef(ArrayAttr attrs) {
  return !attrs || llvm::all_of(attrs, [](Attribute attr) {
    auto dict = cast<DictionaryAttr>(attr);
    return dict.empty() ||
           (dict.size() == 1 &&
            dict.getAs<UnitAttr>(LLVM::LLVMDialect::getNoUndefAttrName()));
  });
}

bool isHostDeclaration(LLVM::LLVMFuncOp func, LLVM::LLVMFunctionType type) {
  if (!func || !func.isExternal() || func.getFunctionType() != type ||
      func.getLinkage() != LLVM::Linkage::External ||
      func.getCConv() != LLVM::CConv::C || func->hasAttr("openshmem.device") ||
      func->hasAttr("gpu.kernel") || func->hasAttr("nvvm.kernel") ||
      func->hasAttr("rocdl.kernel") || func.getMemoryEffectsAttr() ||
      func.getConvergentAttr() || func.getWillReturnAttr() ||
      !hasOnlyNoUndef(func.getArgAttrsAttr()) ||
      !hasOnlyNoUndef(func.getResAttrsAttr()))
    return false;
  for (NamedAttribute attr : func->getAttrs())
    if (attr.getName().strref().starts_with("arm_"))
      return false;
  auto attrs = func.getPassthroughAttr();
  return !attrs || llvm::all_of(attrs, [](Attribute attr) {
    // Clang's target and code generation options survive LLVM import as pairs.
    if (auto pair = dyn_cast<ArrayAttr>(attr)) {
      if (pair.size() != 2 || !isa<StringAttr>(pair[1]))
        return false;
      auto key = dyn_cast<StringAttr>(pair[0]);
      return key && (key == "target-cpu" || key == "no-trapping-math" ||
                     key == "stack-protector-buffer-size");
    }
    auto name = dyn_cast<StringAttr>(attr);
    return name && (name == "nounwind" || name == "noinline" ||
                    name == "noduplicate" || name == "hot" || name == "cold");
  });
}

// Ask the loaded dialect for the exact legacy type without linking ClangIR.
static bool isLegacyQueryResult(Type type) {
  return type.getDialect().getNamespace() == "cir" &&
         type == parseType("!cir.int<s, 32>", type.getContext());
}

template <typename Op>
struct CHostLowering : ConvertOpToLLVMPattern<Op> {
  using ConvertOpToLLVMPattern<Op>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(verifyHostPlacement(op)))
      return failure();
    auto module = op->template getParentOfType<ModuleOp>();
    StringRef kind;
    if (op->getNumOperands())
      kind = op->template getAttrOfType<StringAttr>("kind").getValue();
    const auto *sig = lookupCSignature(Op::getOperationName(), kind);
    if (!sig || !module || SymbolTable::getNearestSymbolTable(op) != module)
      return op.emitOpError("expected a verified host call in module scope");

    Type result = sig->result == CResult::Int
                      ? Type(rewriter.getI32Type())
                      : LLVM::LLVMVoidType::get(rewriter.getContext());
    if (isa<MyPeOp, NPesOp>(op.getOperation())) {
      if (failed(verifyCIntTarget(module, op)))
        return failure();
      Type actual = op->getResult(0).getType();
      if (actual != result && !isLegacyQueryResult(actual))
        return op.emitOpError("expected i32 query result, got ") << actual;
    }
    auto type = LLVM::LLVMFunctionType::get(
        result, llvm::to_vector(op->getOperandTypes()));
    Operation *symbol = module.lookupSymbol(sig->symbol);
    auto decl = dyn_cast_or_null<LLVM::LLVMFuncOp>(symbol);
    if (symbol && !isHostDeclaration(decl, type))
      return op.emitOpError("incompatible declaration for @")
             << sig->symbol << "; expected external C ABI declaration " << type;
    if (!decl)
      decl = getOrDefineFunction(module, op.getLoc(), rewriter, sig->symbol, type);
    auto call = rewriter.replaceOpWithNewOp<LLVM::CallOp>(
        op, decl, adaptor.getOperands());
    if (auto args = decl.getArgAttrsAttr())
      call.setArgAttrsAttr(args);
    if (auto results = decl.getResAttrsAttr())
      call.setResAttrsAttr(results);
    return success();
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Pass and conversion setup
//===----------------------------------------------------------------------===//

static void populateCommonPatterns(LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns);

struct ConvertOpenSHMEMToLLVMPass : public OperationPass<ModuleOp> {
  ConvertOpenSHMEMToLLVMPass()
      : OperationPass(TypeID::get<ConvertOpenSHMEMToLLVMPass>()) {}

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertOpenSHMEMToLLVMPass)

  StringRef getArgument() const final { return "convert-openshmem-to-llvm"; }
  StringRef getDescription() const final {
    return "Convert OpenSHMEM dialect to LLVM dialect";
  }

  StringRef getName() const override { return "ConvertOpenSHMEMToLLVMPass"; }

  std::unique_ptr<Pass> clonePass() const override {
    return std::make_unique<ConvertOpenSHMEMToLLVMPass>(*this);
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, openshmem::OpenSHMEMDialect>();
  }

  void runOnOperation() override {
    ConversionTarget target(getContext());
    RewritePatternSet patterns(&getContext());
    LLVMTypeConverter converter(&getContext());

    // Configure conversion target
    target.addLegalDialect<LLVM::LLVMDialect>();
    // Outlined helpers and their callers may acquire convergence before
    // their own lowering to LLVM.
    target.addLegalOp<func::FuncOp, func::CallOp, gpu::GPUFuncOp>();
    target.addIllegalDialect<openshmem::OpenSHMEMDialect>();

    // Existing direct calls survive this pass. Index them once, before any
    // runtime declarations and calls are inserted.
    const ShmemgCallInfo info(getOperation());
    populateCommonPatterns(converter, patterns);
    populateShmemgToLLVMConversionPatterns(patterns, &info);

    // Dialect conversion visits only blocks reachable from each region entry.
    // Lower disconnected operations too before removing the module ABI.
    SmallVector<Operation *> roots{getOperation()};
    DominanceInfo dominance;
    getOperation().walk<WalkOrder::PreOrder>([&](Block *block) {
      if (!block->isEntryBlock() && !dominance.isReachableFromEntry(block))
        for (Operation &op : *block)
          roots.push_back(&op);
    });
    if (failed(applyPartialConversion(roots, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    getOperation().walk([](ModuleOp module) { module->removeAttr(cABIAttrName); });
  }
};

//===----------------------------------------------------------------------===//
// ConvertToLLVMPatternInterface implementation
//===----------------------------------------------------------------------===//

/// Implement the interface to convert OpenSHMEM to LLVM.
struct OpenSHMEMToLLVMDialectInterface : public ConvertToLLVMPatternInterface {
  using ConvertToLLVMPatternInterface::ConvertToLLVMPatternInterface;
  /// Hook for derived dialect interface to provide conversion patterns
  /// and mark dialect legal for the conversion target.
  void populateConvertToLLVMConversionPatterns(
      ConversionTarget &target, LLVMTypeConverter &typeConverter,
      RewritePatternSet &patterns) const final {
    openshmem::populateOpenSHMEMToLLVMConversionPatterns(typeConverter,
                                                         patterns);
  }
};

//===----------------------------------------------------------------------===//
// Custom memref conversion patterns for pointer-based approach
//===----------------------------------------------------------------------===//

struct MemRefAllocOpLowering : public ConvertOpToLLVMPattern<memref::AllocOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());

    // For our pointer-based approach, we just allocate memory and return a
    // pointer This is a simplified approach that works with OpenSHMEM
    // operations
    Value size = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI64Type(),
        rewriter.getI64IntegerAttr(4)); // Assume 4 bytes for now
    Value alloc = rewriter.create<LLVM::AllocaOp>(loc, ptrType, ptrType, size);

    rewriter.replaceOp(op, alloc);
    return success();
  }
};

struct MemRefDeallocOpLowering
    : public ConvertOpToLLVMPattern<memref::DeallocOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // For our pointer-based approach, we don't need to do anything special
    // The memory will be freed when the function returns
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern population and pass creation
//===----------------------------------------------------------------------===//

void openshmem::populateOpenSHMEMToLLVMConversionPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns) {
  populateCommonPatterns(converter, patterns);
  populateShmemgToLLVMConversionPatterns(patterns);
}

static void populateCommonPatterns(LLVMTypeConverter &converter,
                                   RewritePatternSet &patterns) {

  // Add type conversions for OpenSHMEM types
  // Note: OpenSHMEM_Retval has been removed and replaced with I32

  // Add conversion for memref types
  converter.addConversion([](MemRefType type) -> Type {
    // Check if this is a memref with symmetric memory space
    if (type.getMemorySpace() &&
        llvm::isa<openshmem::SymmetricMemorySpaceAttr>(type.getMemorySpace())) {
      // For symmetric memref types, convert to LLVM pointer type
      // The element type information is lost, but this matches the original
      // symmetric_memref behavior where we only had a pointer
      return LLVM::LLVMPointerType::get(type.getContext());
    }
    // For regular memref types, convert to LLVM pointer type as well
    // This is needed for OpenSHMEM operations that use AnyMemRef
    return LLVM::LLVMPointerType::get(type.getContext());
  });

  converter.addConversion([](openshmem::TeamType type) -> Type {
    // Convert team to LLVM pointer type (shmem_team_t is typically a pointer)
    return LLVM::LLVMPointerType::get(type.getContext());
  });

  converter.addConversion([](openshmem::CtxType type) -> Type {
    // Convert ctx to LLVM pointer type (shmem_ctx_t is typically a pointer)
    return LLVM::LLVMPointerType::get(type.getContext());
  });

  // Add custom memref-to-LLVM conversion patterns that work with our
  // pointer-based approach
  patterns.add<MemRefAllocOpLowering>(converter);
  patterns.add<MemRefDeallocOpLowering>(converter);

  // Populate OpenSHMEM-specific patterns
  patterns.add<CHostLowering<InitOp>, CHostLowering<FinalizeOp>,
               CHostLowering<MyPeOp>, CHostLowering<NPesOp>,
               CHostLowering<BarrierAllOp>, CHostLowering<CPutOp>,
               CHostLowering<CGetOp>,
               CHostLowering<CMaxReduceOp>>(converter);
  populateSetupOpsToLLVMConversionPatterns(converter, patterns);
  populateMemoryOpsToLLVMConversionPatterns(converter, patterns);
  populateRMAOpsToLLVMConversionPatterns(converter, patterns);
  populateCollectiveOpsToLLVMConversionPatterns(converter, patterns);
  populateTeamOpsToLLVMConversionPatterns(converter, patterns);
  populateContextOpsToLLVMConversionPatterns(converter, patterns);
  populateAtomicOpsToLLVMConversionPatterns(converter, patterns);
  populateSyncOpsToLLVMConversionPatterns(converter, patterns);
  populatePt2ptSyncOpsToLLVMConversionPatterns(converter, patterns);
}

//===----------------------------------------------------------------------===//
// Pass factory function
//===----------------------------------------------------------------------===//

std::unique_ptr<Pass> mlir::createConvertOpenSHMEMToLLVMPass() {
  return std::make_unique<ConvertOpenSHMEMToLLVMPass>();
}

void openshmem::registerConvertOpenSHMEMToLLVMInterface(
    DialectRegistry &registry) {
  registry.addExtension(
      +[](MLIRContext *ctx, openshmem::OpenSHMEMDialect *dialect) {
        dialect->addInterfaces<OpenSHMEMToLLVMDialectInterface>();
      });
}
