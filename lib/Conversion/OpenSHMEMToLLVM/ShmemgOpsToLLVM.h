#ifndef MLIR_LIB_CONVERSION_OPENSHMEMTOLLVM_SHMEMGOPSTOLLVM_H
#define MLIR_LIB_CONVERSION_OPENSHMEMTOLLVM_SHMEMGOPSTOLLVM_H

namespace mlir {
class RewritePatternSet;

namespace openshmem {
void populateShmemgToLLVMConversionPatterns(RewritePatternSet &patterns);
} // namespace openshmem
} // namespace mlir

#endif
