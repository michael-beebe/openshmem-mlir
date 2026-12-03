add_mlir_library(MLIROpenSHMEMCIRPasses
  Passes.cpp
  ScalarToBulk.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/cir/include/OpenSHMEMCIR
  ${PROJECT_BINARY_DIR}/cir/include/OpenSHMEMCIR

  DEPENDS
  MLIROpenSHMEMCIRPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransforms
  MLIRFuncDialect
  MLIROpenSHMEMDialect
  MLIRCIR
)

add_subdirectory(Rewriters)
