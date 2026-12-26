#ifndef MLIR_LIB_CONVERSION_OPENSHMEMTOLLVM_SHMEMGOPSTOLLVM_H
#define MLIR_LIB_CONVERSION_OPENSHMEMTOLLVM_SHMEMGOPSTOLLVM_H

namespace mlir {
class RewritePatternSet;
class SymbolUserMap;

namespace openshmem {
void populateShmemgToLLVMConversionPatterns(RewritePatternSet &patterns,
                                           const SymbolUserMap *users = nullptr);
} // namespace openshmem
} // namespace mlir

#endif
