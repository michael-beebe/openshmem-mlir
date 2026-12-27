add_mlir_dialect_library(MLIROpenSHMEMDialect
  CABI.cpp
  OpenSHMEM.cpp
  OpenSHMEMOps.cpp
  ShmemgOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Dialect/OpenSHMEM

  DEPENDS
  MLIROpenSHMEMOpsIncGen
  MLIRShmemgOpsIncGen
  MLIROpenSHMEMTypesIncGen
  MLIROpenSHMEMAttrsIncGen

  LINK_COMPONENTS
  Core
  TargetParser

  LINK_LIBS PUBLIC
  MLIRDataLayoutInterfaces
  MLIRDialect
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
)
