#include "mlir/Dialect/OpenSHMEM/IR/ShmemgOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
using namespace mlir::openshmem;

namespace {
enum class Family { None, RMA, Standard, Extended, P2P };

// LP64 CUDA/HIP device ABI. Only scalar p/g admit narrow fixed-width names.
Type scalarType(Builder &b, StringRef kind, Family family) {
  if (family == Family::RMA || family == Family::Extended) {
    if (kind == "float")
      return b.getF32Type();
    if (kind == "double")
      return b.getF64Type();
  }
  if (family == Family::RMA || family == Family::P2P) {
    if (kind == "short" || kind == "ushort")
      return b.getI16Type();
  }
  if (family == Family::RMA) {
    if (kind == "longdouble")
      return b.getF64Type();
    if (kind == "int16" || kind == "uint16")
      return b.getI16Type();
    if (kind == "char" || kind == "schar" || kind == "uchar" ||
        kind == "int8" || kind == "uint8")
      return b.getI8Type();
  }
  return llvm::StringSwitch<Type>(kind)
      .Cases("int", "uint", "int32", "uint32", b.getI32Type())
      .Cases("long", "ulong", "longlong", "ulonglong", b.getI64Type())
      .Cases("int64", "uint64", "size", "ptrdiff", b.getI64Type())
      .Default({});
}

bool isDeviceFunction(FunctionOpInterface func) {
  if (auto llvmFunc = dyn_cast<LLVM::LLVMFuncOp>(func.getOperation())) {
    auto cc = llvmFunc.getCConv();
    if (cc == LLVM::CConv::PTX_Kernel || cc == LLVM::CConv::PTX_Device ||
        cc == LLVM::CConv::AMDGPU_KERNEL)
      return true;
  }
  return func->getParentOfType<gpu::GPUModuleOp>() ||
         func->hasAttrOfType<UnitAttr>("openshmem.device") ||
         func->hasAttr("gpu.kernel") || func->hasAttr("nvvm.kernel") ||
         func->hasAttr("rocdl.kernel");
}

LogicalResult verifyShmemg(Operation *op, bool host, Family family, bool groups) {
  auto func = op->getParentOfType<FunctionOpInterface>();
  if (!func)
    return op->emitOpError("requires an enclosing function");
  auto launch = op->getParentOfType<gpu::LaunchOp>();
  bool device = launch || isDeviceFunction(func);
  if (host == device)
    return op->emitOpError(host ? "requires a host function"
                                : "requires a device function (openshmem.device)");
  auto region = op->getParentOfType<openshmem::Region>();
  if (device && region && (!launch || launch->isAncestor(region)))
    return op->emitOpError("cannot run inside a host initialization region");

  for (NamedAttribute attr : op->getDiscardableAttrs())
    if (!attr.getName().strref().contains('.'))
      return op->emitOpError("unsupported attribute ") << attr.getName();
  if (groups) {
    if (auto scope = op->getAttrOfType<StringAttr>("scope"))
      if (scope != "thread" && scope != "tg" && scope != "htg")
        return op->emitOpError("scope must be thread, tg or htg");
  }

  APInt code;
  if ((family == Family::P2P || isa<ShmemgSignalWaitUntilOp>(op)) &&
      matchPattern(op->getOperand(1), m_ConstantInt(&code)) && code.ugt(5))
    return op->emitOpError("comparison must be in [0, 5]");
  if (isa<ShmemgPutmemSignalOp, ShmemgPutmemSignalNbiOp>(op) &&
      matchPattern(op->getOperand(op->getNumOperands() - 2), m_ConstantInt(&code)) &&
      code.ugt(1))
    return op->emitOpError("signal operation must be SET (0) or ADD (1)");

  if (family == Family::None)
    return success();
  Builder builder(op->getContext());
  StringRef kind = op->getAttrOfType<StringAttr>("kind").getValue();
  Type expected = scalarType(builder, kind, family);
  if (!expected)
    return op->emitOpError("unsupported C type for this operation: ") << kind;
  if (family == Family::P2P) {
    if (op->getOperand(2).getType() != expected)
      return op->emitOpError("expected comparison value of type ") << expected;
    return success();
  }
  // Scalar RMA and AMOs end in a PE. All other non-pointers are C values.
  for (Value value : op->getOperands().drop_back())
    if (!isa<LLVM::LLVMPointerType>(value.getType()) && value.getType() != expected)
      return op->emitOpError("expected scalar operand of type ") << expected;
  if (op->getNumResults() && op->getResult(0).getType() != expected)
    return op->emitOpError("expected result of type ") << expected;
  return success();
}
} // namespace

#define GET_OP_CLASSES
#include "mlir/Dialect/OpenSHMEM/IR/ShmemgOps.cpp.inc"
