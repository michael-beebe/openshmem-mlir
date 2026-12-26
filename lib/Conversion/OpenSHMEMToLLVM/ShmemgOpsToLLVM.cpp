#include "ShmemgOpsToLLVM.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenSHMEM/IR/ShmemgOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/IR/IntrinsicInst.h"

using namespace mlir;
using mlir::openshmem::ShmemgCallInfo;

ShmemgCallInfo::ShmemgCallInfo(Operation *scope) : users(tables, scope) {
  scope->walk([&](Operation *op) {
    if (isa<FunctionOpInterface>(op) && op->hasAttr("convergent"))
      initiallyConvergent.insert(op);

    // Every valid convergencectrl token originates in a control intrinsic
    // in the same function. MLIR can represent it as either kind of call.
    if (op->getNumResults() != 1 ||
        !isa<LLVM::LLVMTokenType>(op->getResult(0).getType()))
      return;
    StringRef name;
    if (auto intrinsic = dyn_cast<LLVM::CallIntrinsicOp>(op))
      name = intrinsic.getIntrin();
    else if (auto callee = op->getAttrOfType<FlatSymbolRefAttr>("callee"))
      name = callee.getValue();
    if (!name.starts_with("llvm."))
      return;
    auto id = llvm::Intrinsic::lookupIntrinsicID(name);
    if (llvm::isConvergenceControlIntrinsic(id))
      controlled.insert(op->getParentOfType<FunctionOpInterface>());
  });
}

namespace {
bool isRuntimeDeclaration(LLVM::LLVMFuncOp func, bool host) {
  // Kernel markers can change the calling convention during LLVM export.
  return func && func.isExternal() &&
         func.getLinkage() == LLVM::Linkage::External &&
         func.getCConv() == LLVM::CConv::C && !func->hasAttr("gpu.kernel") &&
         !func->hasAttr("nvvm.kernel") && !func->hasAttr("rocdl.kernel") &&
         !(host && func->hasAttr("openshmem.device"));
}

bool hasCompatibleFunctionAttrs(LLVM::LLVMFuncOp func, bool host) {
  // LLVM direct calls inherit convergence from either declaration encoding.
  if (func.getMemoryEffectsAttr() || func.getWillReturnAttr() ||
      (host && func.getConvergentAttr()))
    return false;
  auto attrs = func.getPassthroughAttr();
  if (!attrs)
    return true;
  return llvm::all_of(attrs, [host](Attribute attr) {
    auto name = dyn_cast<StringAttr>(attr);
    return name && (name == "nounwind" || (!host && name == "convergent") ||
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

// Keep noundef on the declaration, but only emit required ABI extensions
// on the call. LLVM verifies the dictionary count against the function type.
bool compatibleAttrs(ArrayAttr actual, ArrayAttr required) {
  if (actual == required)
    return true;
  if (!actual || (required && actual.size() != required.size()))
    return false;
  for (auto [i, attr] : llvm::enumerate(actual)) {
    NamedAttrList attrs(cast<DictionaryAttr>(attr));
    Attribute noUndef = attrs.erase(LLVM::LLVMDialect::getNoUndefAttrName());
    if (noUndef && !isa<UnitAttr>(noUndef))
      return false;
    if (required ? attrs.getDictionary(actual.getContext()) != required[i]
                 : !attrs.empty())
      return false;
  }
  return true;
}

// A convergent runtime call must not be moved across divergent control flow
// by moving a call to its enclosing helper. Follow only direct symbol uses.
LogicalResult propagateConvergence(Operation *op, LLVM::LLVMFuncOp runtime,
                                   const ShmemgCallInfo &info,
                                   ConversionPatternRewriter &rewriter) {
  auto parent = op->getParentOfType<FunctionOpInterface>();
  if (info.controlled.contains(parent))
    return op->emitOpError("cannot introduce an uncontrolled convergent call "
                           "in a function with controlled convergence");

  llvm::SmallSetVector<Operation *, 8> functions;
  functions.insert(runtime);
  functions.insert(parent);
  auto mark = [&](Operation *target) {
    if (!target->hasAttr("convergent"))
      rewriter.modifyOpInPlace(target, [&] {
        target->setAttr("convergent", rewriter.getUnitAttr());
      });
  };
  for (size_t i = 0; i < functions.size(); ++i) {
    Operation *func = functions[i];
    // Only marks added by this conversion imply that the callers were
    // visited. The rewriter rolls those marks back with the rewrite.
    if (func->hasAttr("convergent") && !info.initiallyConvergent.contains(func))
      continue;
    mark(func);
    for (Operation *user : info.users.getUsers(func)) {
      auto call = dyn_cast<CallOpInterface>(user);
      if (!call || call.resolveCallable() != func)
        continue;
      auto caller = call->getParentOfType<FunctionOpInterface>();
      if (caller && info.controlled.contains(caller)) {
        auto tags = call->getAttrOfType<ArrayAttr>("op_bundle_tags");
        if (!tags ||
            !llvm::is_contained(tags, rewriter.getStringAttr("convergencectrl")))
          return call->emitOpError("requires a convergencectrl operand bundle "
                                   "in a function with controlled convergence");
      }
      mark(call);
      if (caller)
        functions.insert(caller);
    }
  }
  return success();
}

struct ShmemgLowering : ConversionPattern {
  ShmemgLowering(MLIRContext *context, StringRef name, unsigned requiredOperands,
                 bool host, const ShmemgCallInfo *info)
      : ConversionPattern(name, 1, context), requiredOperands(requiredOperands),
        host(host), info(info) {}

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
          !compatibleAttrs(func.getArgAttrsAttr(), args) ||
          !compatibleAttrs(func.getResAttrsAttr(), results) ||
          !hasCompatibleFunctionAttrs(func, host))
        return op->emitOpError("incompatible declaration for @") << name
               << "; expected external C ABI declaration " << type;
    } else {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&symbols->getRegion(0).front());
      func = rewriter.create<LLVM::LLVMFuncOp>(loc, name, type);
      if (args)
        func.setArgAttrsAttr(args);
      if (results)
        func.setResAttrsAttr(results);
    }
    if (!host) {
      // Independently registered patterns can run on a different IR each time.
      auto status = info ? propagateConvergence(op, func, *info, rewriter)
                         : propagateConvergence(op, func, ShmemgCallInfo(symbols),
                                                rewriter);
      if (failed(status))
        return failure();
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
  const ShmemgCallInfo *info;
};

template <typename... Ops>
void addPatterns(RewritePatternSet &patterns, const ShmemgCallInfo *info) {
  (patterns.add<ShmemgLowering>(patterns.getContext(), Ops::getOperationName(),
                                Ops::requiredOperands, Ops::isHost, info), ...);
}
} // namespace

void mlir::openshmem::populateShmemgToLLVMConversionPatterns(
    RewritePatternSet &patterns, const ShmemgCallInfo *info) {
  addPatterns<
#define GET_OP_LIST
#include "mlir/Dialect/OpenSHMEM/IR/ShmemgOps.cpp.inc"
      >(patterns, info);
}
