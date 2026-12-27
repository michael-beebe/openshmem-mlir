//===- OpenSHMEMOps.cpp - OpenSHMEM dialect ops implementation ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "Device.h"
#include "mlir/Dialect/OpenSHMEM/IR/CABI.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/OperationSupport.h"
#include "llvm/TargetParser/Triple.h"

using namespace mlir;
using namespace mlir::openshmem;

LogicalResult openshmem::verifyHostPlacement(Operation *op) {
  auto func = op->getParentOfType<FunctionOpInterface>();
  if (!func || op->getParentOfType<gpu::LaunchOp>() ||
      isDeviceFunction(func) || isa<gpu::GPUFuncOp>(func) ||
      func->hasAttr("openshmem.device"))
    return op->emitOpError("requires a host function");
  // The runtime callee must use C, but a host caller may use e.g. fastcc.
  // Reject device conventions beyond those supported by shmemg.
  if (auto caller = dyn_cast<LLVM::LLVMFuncOp>(func.getOperation())) {
    switch (caller.getCConv()) {
    case LLVM::CConv::SPIR_FUNC:
    case LLVM::CConv::SPIR_KERNEL:
    case LLVM::CConv::Intel_OCL_BI:
    case LLVM::CConv::AMDGPU_VS:
    case LLVM::CConv::AMDGPU_GS:
    case LLVM::CConv::AMDGPU_CS:
    case LLVM::CConv::AMDGPU_HS:
    case LLVM::CConv::AMDGPU_LS:
    case LLVM::CConv::AMDGPU_ES:
    case LLVM::CConv::AMDGPU_Gfx:
      return op->emitOpError("requires a host function");
    default:
      break;
    }
  }
  // Device helpers can use the C convention without a kernel marker.
  if (auto module = op->getParentOfType<ModuleOp>()) {
    for (StringRef key : {"llvm.target_triple", "cir.triple"}) {
      auto target = module->getAttrOfType<StringAttr>(key);
      if (!target)
        continue;
      llvm::Triple triple(target.getValue());
      if (triple.isGPU() || triple.isSPIR() || triple.isDXIL())
        return op->emitOpError("requires a host target, got ") << target;
    }
  }
  return success();
}

static LogicalResult verifyHostCall(Operation *op, StringRef kind, Value count,
                                    Value team = {}) {
  if (failed(verifyHostPlacement(op)))
    return failure();
  if (!lookupCSignature(op->getName().getStringRef(), kind))
    return op->emitOpError("unsupported C kind '") << kind << "'";
  for (NamedAttribute attr : op->getDiscardableAttrs())
    if (!attr.getName().strref().contains('.'))
      return op->emitOpError("unsupported attribute ") << attr.getName();
  auto module = op->getParentOfType<ModuleOp>();
  auto abi = module ? module->getAttrOfType<DictionaryAttr>(cABIAttrName)
                    : DictionaryAttr();
  if (!abi)
    return op->emitOpError("requires module dictionary openshmem.c_abi");
  auto width = abi.getAs<IntegerAttr>(sizeTBitsKey);
  if (!width || width.getValue() != count.getType().getIntOrFloatBitWidth())
    return op->emitOpError("count type does not match openshmem.c_abi.size_t_bits");
  if (team) {
    auto type = abi.getAs<TypeAttr>(teamTypeKey);
    if (!type)
      return op->emitOpError("requires openshmem.c_abi.team_type");
    if (type.getValue() != team.getType())
      return op->emitOpError("team type does not match openshmem.c_abi.team_type");
  }
  return success();
}

LogicalResult CPutOp::verify() {
  return verifyHostCall(*this, getKind(), getCount());
}

LogicalResult CGetOp::verify() {
  return verifyHostCall(*this, getKind(), getCount());
}

LogicalResult CMaxReduceOp::verify() {
  return verifyHostCall(*this, getKind(), getCount(), getTeam());
}

//===----------------------------------------------------------------------===//
// RegionOp
//===----------------------------------------------------------------------===//

LogicalResult openshmem::Region::verify() {
  // With SingleBlockImplicitTerminator, MLIR automatically ensures
  // the region has the proper terminator, so we just need to verify
  // the region is not empty
  if (getBody().empty()) {
    return emitOpError("region must contain at least one block");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Atomic Operation Folding
//===----------------------------------------------------------------------===//

// Note: Atomic operations (atomic_add, atomic_inc, atomic_or, atomic_xor)
// have ZeroResults trait, so they don't produce results to fold.
// Folding is typically used for operations that produce values that can be
// replaced with constants. For atomic operations, the optimization happens
// through patterns in the AtomicFusionPass instead.

// Register the dialect operations
#define GET_OP_CLASSES
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEMOps.cpp.inc"
