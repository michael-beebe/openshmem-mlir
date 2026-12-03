add_mlir_library(MLIROpenSHMEMTransforms
  AtomicFusion.cpp
  InlineCommHelpers.cpp
  MessageAggregation.cpp
  NPesConstant.cpp
  Passes.cpp
  RemoteUpdateCombining.cpp
  SyncMinimization.cpp

  DEPENDS
  MLIROpenSHMEMTransformsIncGen

  # FIXME: I'm not sure about the below
  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRMemRefDialect
  MLIROpenSHMEMDialect
  MLIRPass
  MLIRTransforms
)
