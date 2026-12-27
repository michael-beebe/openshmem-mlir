//===- RewriteOpenSHMEMCalls.cpp - CIR->OpenSHMEM registrar -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Thin registrar for CIR -> OpenSHMEM conversion patterns. Concrete pattern
// implementations are split by category into separate translation units
// (RewriteHostCalls.cpp, RewriteMemory.cpp, RewriteSync.cpp). This file exposes
// a single entry point used to populate all CIR->OpenSHMEM patterns.
//
//===----------------------------------------------------------------------===//

#include "Utils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h" // for RewritePatternSet

namespace mlir {
namespace openshmem {
namespace cir {

// Forward declarations for the category registration functions implemented
// in separate translation units.
void populateCIRToOpenSHMEMMemoryPatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMSyncPatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMTeamPatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMContextPatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMCollectivePatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMRMAPatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMPt2ptSyncPatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMAtomicPatterns(RewritePatternSet &patterns);

void populateCIRToOpenSHMEMConversionPatterns(RewritePatternSet &patterns) {
  populateHostCallPatterns(patterns);
  populateCIRToOpenSHMEMMemoryPatterns(patterns);
  populateCIRToOpenSHMEMSyncPatterns(patterns);
  populateCIRToOpenSHMEMTeamPatterns(patterns);
  populateCIRToOpenSHMEMContextPatterns(patterns);
  populateCIRToOpenSHMEMCollectivePatterns(patterns);
  populateCIRToOpenSHMEMRMAPatterns(patterns);
  populateCIRToOpenSHMEMPt2ptSyncPatterns(patterns);
  populateCIRToOpenSHMEMAtomicPatterns(patterns);
}

} // namespace cir
} // namespace openshmem
} // namespace mlir
