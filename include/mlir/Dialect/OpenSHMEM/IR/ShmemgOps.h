#ifndef MLIR_DIALECT_OPENSHMEM_IR_SHMEMGOPS_H
#define MLIR_DIALECT_OPENSHMEM_IR_SHMEMGOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/OpImplementation.h"

#define GET_OP_CLASSES
#include "mlir/Dialect/OpenSHMEM/IR/ShmemgOps.h.inc"

#endif
