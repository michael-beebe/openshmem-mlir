#include "ShmemgOpsToLLVM.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenSHMEM/IR/ShmemgOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace {
bool isRuntimeDeclaration(LLVM::LLVMFuncOp func, bool host) {
  // Kernel markers can change the calling convention during LLVM export.
  return func && func.isExternal() &&
         func.getLinkage() == LLVM::Linkage::External &&
         func.getCConv() == LLVM::CConv::C && !func->hasAttr("gpu.kernel") &&
         !func->hasAttr("nvvm.kernel") && !func->hasAttr("rocdl.kernel") &&
         !(host && func->hasAttr("openshmem.device"));
}

// Passthrough can also encode memory restrictions (e.g. readnone) that
// would let LLVM remove or reorder communication.
bool hasCompatiblePassthrough(LLVM::LLVMFuncOp func) {
  auto attrs = func.getPassthroughAttr();
  if (!attrs)
    return true;
  return llvm::all_of(attrs, [](Attribute attr) {
    auto name = dyn_cast<StringAttr>(attr);
    return name && (name == "nounwind" || name == "convergent" ||
                    name == "noduplicate" || name == "noinline" ||
                    name == "cold" || name == "hot");
  });
}

// Both device ABIs extend C integers narrower than int, including short
// comparison values. Preserve the extension on both sides of the call.
ArrayAttr extensions(Builder &b, TypeRange types, StringRef kind) {
  SmallVector<Attribute> attrs;
  for (auto [i, type] : llvm::enumerate(types)) {
    if (!type.isInteger(8) && !type.isInteger(16))
      continue;
    StringRef name = kind.starts_with("u") ? LLVM::LLVMDialect::getZExtAttrName()
                                            : LLVM::LLVMDialect::getSExtAttrName();
    attrs.resize(types.size(), b.getDictionaryAttr({}));
    attrs[i] = b.getDictionaryAttr({b.getNamedAttr(name, b.getUnitAttr())});
  }
  return attrs.empty() ? ArrayAttr() : b.getArrayAttr(attrs);
}

struct ShmemgLowering : ConversionPattern {
  ShmemgLowering(MLIRContext *context, StringRef name, unsigned requiredOperands,
                 bool host)
      : ConversionPattern(name, 1, context), requiredOperands(requiredOperands),
        host(host) {}

  LogicalResult matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                                ConversionPatternRewriter &rewriter) const override {
    if (op->getParentOfType<gpu::LaunchOp>())
      return op->emitOpError("outline gpu.launch before lowering to LLVM");

    StringRef base = op->getName().stripDialect().split('.').second;
    std::string name = "shmemg_";
    if (operands.size() > requiredOperands)
      name += "ctx_";
    StringRef kind;
    if (auto attr = op->getAttrOfType<StringAttr>("kind")) {
      kind = attr.getValue();
      name += kind.str() + "_";
    }
    name += base;
    if (auto scope = op->getAttrOfType<StringAttr>("scope"))
      if (scope != "thread")
        name += "_" + scope.getValue().str();

    Operation *symbols = SymbolTable::getNearestSymbolTable(op);
    if (!symbols)
      return op->emitOpError("requires an enclosing symbol table");
    Location loc = op->getLoc();
    Type result = op->getNumResults() ? op->getResult(0).getType()
                                      : LLVM::LLVMVoidType::get(getContext());
    auto type = LLVM::LLVMFunctionType::get(
        result, llvm::to_vector(op->getOperandTypes()));
    auto args = extensions(rewriter, op->getOperandTypes(), kind);
    auto results = extensions(rewriter, op->getResultTypes(), kind);
    LLVM::LLVMFuncOp func;
    if (Operation *symbol = SymbolTable::lookupSymbolIn(symbols, name)) {
      func = dyn_cast<LLVM::LLVMFuncOp>(symbol);
      if (!isRuntimeDeclaration(func, host) || func.getFunctionType() != type ||
          func.getArgAttrsAttr() != args || func.getResAttrsAttr() != results ||
          func.getMemoryEffectsAttr() || func.getWillReturnAttr() ||
          !hasCompatiblePassthrough(func))
        return op->emitOpError("incompatible declaration for @") << name
               << "; expected external C ABI declaration " << type;
      if (!host && !func.getConvergentAttr())
        rewriter.modifyOpInPlace(func, [&] { func.setConvergent(true); });
    } else {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&symbols->getRegion(0).front());
      func = rewriter.create<LLVM::LLVMFuncOp>(loc, name, type);
      func.setConvergent(!host);
      if (args)
        func.setArgAttrsAttr(args);
      if (results)
        func.setResAttrsAttr(results);
    }
    auto call = rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, func, operands);
    call.setConvergent(!host);
    if (args)
      call.setArgAttrsAttr(args);
    if (results)
      call.setResAttrsAttr(results);
    return success();
  }

  unsigned requiredOperands;
  bool host;
};

template <typename... Ops>
void addPatterns(RewritePatternSet &patterns) {
  (patterns.add<ShmemgLowering>(patterns.getContext(), Ops::getOperationName(),
                                Ops::requiredOperands, Ops::isHost), ...);
}
} // namespace

void mlir::openshmem::populateShmemgToLLVMConversionPatterns(
    RewritePatternSet &patterns) {
  addPatterns<
#define GET_OP_LIST
#include "mlir/Dialect/OpenSHMEM/IR/ShmemgOps.cpp.inc"
      >(patterns);
}
