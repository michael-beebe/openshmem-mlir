//===- CABI.h - OpenSHMEM host C signatures ---------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENSHMEM_IR_CABI_H
#define MLIR_DIALECT_OPENSHMEM_IR_CABI_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
class ModuleOp;
class Operation;

namespace openshmem {

inline constexpr llvm::StringLiteral cABIAttrName = "openshmem.c_abi";
inline constexpr llvm::StringLiteral sizeTBitsKey = "size_t_bits";
inline constexpr llvm::StringLiteral teamTypeKey = "team_type";

enum class CArgument { Team, Destination, Source, Count, PE };
enum class CResult { Void, Int };

struct CSignature {
  llvm::StringRef symbol;
  llvm::StringRef operation;
  llvm::StringRef kind;
  llvm::ArrayRef<CArgument> arguments;
  CResult result;
};

/// Exact external name for recognition; registered op name and kind for emission.
const CSignature *lookupCSignature(llvm::StringRef symbol);
const CSignature *lookupCSignature(llvm::StringRef operation,
                                   llvm::StringRef kind);

/// Queries have no size_t operand and may occur in target-independent IR.
LogicalResult verifyCIntTarget(ModuleOp module, Operation *op,
                               unsigned sizeTBits = 0);

/// Check the enclosing execution context independently of typed ABI metadata.
LogicalResult verifyHostPlacement(Operation *op);

} // namespace openshmem
} // namespace mlir

#endif
