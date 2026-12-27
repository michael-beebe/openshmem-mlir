add_mlir_library(MLIROpenSHMEMCIRRewriters
  RewriteOpenSHMEMCalls.cpp
  RewriteHostCalls.cpp
  RewriteMemory.cpp
  RewriteSync.cpp
  RewriteTeams.cpp
  RewriteCollectives.cpp
  RewriteContexts.cpp
  RewriteRMA.cpp
  RewritePt2ptSync.cpp
  RewriteAtomics.cpp
  Utils.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/cir/include/OpenSHMEMCIR

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  MLIRTransforms
  MLIRFuncDialect
  MLIROpenSHMEMDialect
  MLIRCIR
)
