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
#include "SyncOpsToLLVM.h"
#include "TeamOpsToLLVM.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMInterface.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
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

//===----------------------------------------------------------------------===//
// Pass and conversion setup
//===----------------------------------------------------------------------===//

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
    target.addIllegalDialect<openshmem::OpenSHMEMDialect>();
    target.addIllegalDialect<memref::MemRefDialect>();
    // The OpenSHMEM passes (atomic fusion, npes-constant, ...) leave arith
    // constants behind; lower them here so the CIR pipeline needs no extra
    // stage.
    target.addIllegalDialect<arith::ArithDialect>();

    // Populate conversion patterns
    openshmem::populateOpenSHMEMToLLVMConversionPatterns(converter, patterns);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      return signalPassFailure();

    // Runtime spelling. The recognizer records "nvshmem_" on the module when
    // the source used the NVSHMEM API; every runtime symbol the lowering just
    // declared as shmem_<x> is renamed to <prefix><x> (nvshmem_float_p,
    // nvshmem_put32, nvshmem_barrier_all, ...) together with its call sites.
    auto prefix =
        getOperation()->getAttrOfType<StringAttr>("openshmem.runtime_prefix");
    if (!prefix || prefix.getValue() == "shmem_")
      return;
    ModuleOp module = getOperation();
    SmallVector<LLVM::LLVMFuncOp> toRename;
    module.walk([&](LLVM::LLVMFuncOp f) {
      if (f.getName().starts_with("shmem_"))
        toRename.push_back(f);
    });
    for (LLVM::LLVMFuncOp f : toRename) {
      std::string newName =
          (prefix.getValue() + f.getName().drop_front(6)).str();
      auto newAttr = StringAttr::get(&getContext(), newName);
      if (failed(SymbolTable::replaceAllSymbolUses(f, newAttr, module))) {
        f.emitError("failed to rename runtime symbol to ") << newName;
        return signalPassFailure();
      }
      if (module.lookupSymbol(newName))
        f.erase(); // a declaration under the new name already exists
      else
        SymbolTable::setSymbolName(f, newAttr);
    }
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

  // Add conversion for symmetric memory space attribute
  converter.addTypeAttributeConversion(
      [](Type type,
         Attribute attr) -> TypeConverter::AttributeConversionResult {
        if (llvm::isa<BaseMemRefType>(type) &&
            llvm::isa<openshmem::SymmetricMemorySpaceAttr>(attr)) {
          // Map symmetric memory space to address space 0 (default)
          return IntegerAttr::get(IntegerType::get(type.getContext(), 64), 0);
        }
        return TypeConverter::AttributeConversionResult::na();
      });

  // Add type conversions for OpenSHMEM types
  // Note: OpenSHMEM_Retval has been removed and replaced with I32

  // Add source materialization to handle cases where we need to convert back to
  // MemRef (e.g. from unrealized_conversion_cast)
  converter.addSourceMaterialization([&](OpBuilder &builder,
                                         MemRefType resultType,
                                         ValueRange inputs,
                                         Location loc) -> Value {
    if (inputs.size() != 1)
      return Value();
    return builder.create<UnrealizedConversionCastOp>(loc, resultType, inputs)
        .getResult(0);
  });

  // Add target materialization to handle cases where we need to convert from
  // MemRef
  converter.addTargetMaterialization([&](OpBuilder &builder, Type resultType,
                                         ValueRange inputs, Location loc,
                                         Type originalType) -> Value {
    if (inputs.size() != 1)
      return Value();
    return builder.create<UnrealizedConversionCastOp>(loc, resultType, inputs)
        .getResult(0);
  });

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
  populateSetupOpsToLLVMConversionPatterns(converter, patterns);
  populateMemoryOpsToLLVMConversionPatterns(converter, patterns);
  populateRMAOpsToLLVMConversionPatterns(converter, patterns);
  populateCollectiveOpsToLLVMConversionPatterns(converter, patterns);
  populateTeamOpsToLLVMConversionPatterns(converter, patterns);
  populateContextOpsToLLVMConversionPatterns(converter, patterns);
  populateAtomicOpsToLLVMConversionPatterns(converter, patterns);
  populateSyncOpsToLLVMConversionPatterns(converter, patterns);
  populatePt2ptSyncOpsToLLVMConversionPatterns(converter, patterns);

  // Add standard MemRef to LLVM conversion patterns
  mlir::populateFinalizeMemRefToLLVMConversionPatterns(converter, patterns);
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
