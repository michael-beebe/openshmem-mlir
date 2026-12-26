#ifndef MLIR_LIB_CONVERSION_OPENSHMEMTOLLVM_SHMEMGOPSTOLLVM_H
#define MLIR_LIB_CONVERSION_OPENSHMEMTOLLVM_SHMEMGOPSTOLLVM_H

#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir {
class RewritePatternSet;

namespace openshmem {
struct ShmemgCallInfo {
  explicit ShmemgCallInfo(Operation *scope);

  SymbolTableCollection tables;
  SymbolUserMap users;
  llvm::SmallPtrSet<Operation *, 4> controlled;
  llvm::SmallPtrSet<Operation *, 4> initiallyConvergent;
};

void populateShmemgToLLVMConversionPatterns(RewritePatternSet &patterns,
                                           const ShmemgCallInfo *info = nullptr);
} // namespace openshmem
} // namespace mlir

#endif
