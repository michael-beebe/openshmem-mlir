//===- Device.h - OpenSHMEM device function classification ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_LIB_DIALECT_OPENSHMEM_IR_DEVICE_H
#define MLIR_LIB_DIALECT_OPENSHMEM_IR_DEVICE_H

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir::openshmem {

inline bool isDeviceFunction(FunctionOpInterface func) {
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

} // namespace mlir::openshmem

#endif
