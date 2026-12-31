//===- Passes.cpp - OpenSHMEM CIR Pass Implementations -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements passes for transforming ClangIR OpenSHMEM code.
//
//===----------------------------------------------------------------------===//

#include "OpenSHMEMCIR/Passes.h"
#include "OpenSHMEMCIR/OpenSHMEMCIR.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"
#include <memory>

// Include the rewriter patterns
#include "Rewriters/Utils.h"

#define DEBUG_TYPE "openshmem-cir"

using namespace mlir;
using namespace mlir::openshmem;

// Forward declaration from Rewriters
namespace mlir {
namespace openshmem {
namespace cir {
void populateCIRToOpenSHMEMConversionPatterns(RewritePatternSet &patterns);
void populateCIRToOpenSHMEMScalarRMAPatterns(RewritePatternSet &patterns);
} // namespace cir
} // namespace openshmem
} // namespace mlir

namespace mlir {
namespace openshmem {
namespace cir {

#define GEN_PASS_DEF_CONVERTCIRTOOPENSHMEM
#define GEN_PASS_DEF_OPENSHMEMRECOGNITION
#define GEN_PASS_DEF_OPENSHMEMCIROPTIMIZATION
#include "OpenSHMEMCIR/Passes.h.inc"

//===----------------------------------------------------------------------===//
// OpenSHMEM API Recognition Utilities
//===----------------------------------------------------------------------===//

/// Map of OpenSHMEM API function names to their categories and properties.
static const llvm::StringMap<OpenSHMEMAPICategory> openSHMEMAPIMap = {
    // Setup operations
    {"shmem_init", OpenSHMEMAPICategory::Setup},
    {"shmem_finalize", OpenSHMEMAPICategory::Setup},
    {"shmem_my_pe", OpenSHMEMAPICategory::Setup},
    {"shmem_n_pes", OpenSHMEMAPICategory::Setup},

    // Memory management
    {"shmem_malloc", OpenSHMEMAPICategory::Memory},
    {"shmem_calloc", OpenSHMEMAPICategory::Memory},
    {"shmem_realloc", OpenSHMEMAPICategory::Memory},
    {"shmem_align", OpenSHMEMAPICategory::Memory},
    {"shmem_free", OpenSHMEMAPICategory::Memory},

    // RMA operations
    {"shmem_put", OpenSHMEMAPICategory::RMA},
    {"shmem_get", OpenSHMEMAPICategory::RMA},
    {"shmem_put_nbi", OpenSHMEMAPICategory::RMA},
    {"shmem_get_nbi", OpenSHMEMAPICategory::RMA},
    {"shmem_putmem", OpenSHMEMAPICategory::RMA},
    {"shmem_getmem", OpenSHMEMAPICategory::RMA},
    {"shmem_putmem_nbi", OpenSHMEMAPICategory::RMA},
    {"shmem_getmem_nbi", OpenSHMEMAPICategory::RMA},

    // Context-aware RMA
    {"shmem_ctx_put", OpenSHMEMAPICategory::RMA},
    {"shmem_ctx_get", OpenSHMEMAPICategory::RMA},
    {"shmem_ctx_put_nbi", OpenSHMEMAPICategory::RMA},
    {"shmem_ctx_get_nbi", OpenSHMEMAPICategory::RMA},

    // Atomics
    {"shmem_atomic_fetch", OpenSHMEMAPICategory::Atomics},
    {"shmem_atomic_set", OpenSHMEMAPICategory::Atomics},
    {"shmem_atomic_add", OpenSHMEMAPICategory::Atomics},
    {"shmem_atomic_inc", OpenSHMEMAPICategory::Atomics},
    {"shmem_atomic_swap", OpenSHMEMAPICategory::Atomics},
    {"shmem_atomic_compare_swap", OpenSHMEMAPICategory::Atomics},
    {"shmem_atomic_fetch_add", OpenSHMEMAPICategory::Atomics},
    {"shmem_atomic_fetch_inc", OpenSHMEMAPICategory::Atomics},

    // Collectives
    {"shmem_broadcast", OpenSHMEMAPICategory::Collectives},
    {"shmem_collect", OpenSHMEMAPICategory::Collectives},
    {"shmem_fcollect", OpenSHMEMAPICategory::Collectives},
    {"shmem_alltoall", OpenSHMEMAPICategory::Collectives},
    {"shmem_alltoalls", OpenSHMEMAPICategory::Collectives},
    {"shmem_sum_reduce", OpenSHMEMAPICategory::Collectives},
    {"shmem_max_reduce", OpenSHMEMAPICategory::Collectives},
    {"shmem_min_reduce", OpenSHMEMAPICategory::Collectives},
    {"shmem_prod_reduce", OpenSHMEMAPICategory::Collectives},
    {"shmem_and_reduce", OpenSHMEMAPICategory::Collectives},
    {"shmem_or_reduce", OpenSHMEMAPICategory::Collectives},
    {"shmem_xor_reduce", OpenSHMEMAPICategory::Collectives},

    // Synchronization
    {"shmem_barrier_all", OpenSHMEMAPICategory::Synchronization},
    {"shmem_barrier", OpenSHMEMAPICategory::Synchronization},
    {"shmem_quiet", OpenSHMEMAPICategory::Synchronization},

    // Teams
    // TODO: need SHMEM_TEAM_WORLD and SHMEM_TEAM_SHARED
    {"shmem_team_world", OpenSHMEMAPICategory::Teams},
    {"shmem_team_shared", OpenSHMEMAPICategory::Teams},
    {"shmem_team_split_strided", OpenSHMEMAPICategory::Teams},
    {"shmem_team_split_2d", OpenSHMEMAPICategory::Teams},
    {"shmem_team_destroy", OpenSHMEMAPICategory::Teams},
    {"shmem_team_sync", OpenSHMEMAPICategory::Teams},

    // Contexts
    // NOTE: shmem_ctx_create/destroy use an out-parameter calling convention
    // (int shmem_ctx_create(long options, shmem_ctx_t *ctx)) that the dialect's
    // result-valued CtxCreateOp does not model, so we do NOT intercept them —
    // they pass through to libsma as ordinary external calls. The typed context
    // RMA (shmem_ctx_*_get/put[_nbi]) IS converted (see RewriteRMA.cpp), which
    // is
    // what the aggregation/overlap work needs.
    {"shmem_team_create_ctx", OpenSHMEMAPICategory::Contexts},

    // Point-to-point synchronization
    {"shmem_wait_until", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_test", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_wait_until_all", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_wait_until_any", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_wait_until_some", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_test_all", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_test_any", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_test_some", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_wait_until_all_vector", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_wait_until_any_vector", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_wait_until_some_vector", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_test_all_vector", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_test_any_vector", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_test_some_vector", OpenSHMEMAPICategory::Pt2PtSync},
    {"shmem_signal_wait_until", OpenSHMEMAPICategory::Pt2PtSync},
};

bool isOpenSHMEMAPICall(StringRef functionName) {
  // Check exact matches first
  if (openSHMEMAPIMap.count(functionName))
    return true;

  // Check for typed variants (e.g., shmem_int_put, shmem_float_get)
  if (functionName.starts_with("shmem_") &&
      (functionName.contains("_put") || functionName.contains("_get") ||
       functionName.contains("_atomic") || functionName.contains("_reduce") ||
       functionName.contains("_broadcast") ||
       functionName.contains("_collect")))
    return true;

  // Single-word value-returning get: shmem_g / shmem_TYPE_g (e.g. bale's
  // shmem_longlong_g). Lowered by ConvertGPattern to get-into-temp + load. Not
  // shmem_ctx_TYPE_g: no pattern handles it, so it stays a library call.
  if (functionName.starts_with("shmem_") && functionName.ends_with("_g") &&
      !functionName.contains("_ctx_"))
    return true;

  // Check for sized variants (e.g., shmem_put32, shmem_get64)
  if (functionName.starts_with("shmem_") &&
      (functionName.ends_with("8") || functionName.ends_with("16") ||
       functionName.ends_with("32") || functionName.ends_with("64") ||
       functionName.ends_with("128")))
    return true;

  return false;
}

// shmem_TYPE_p / shmem_TYPE_g (scalar RMA). Only honoured when the
// convert-cir-to-openshmem pass runs with scalar-rma-ops=true.
bool isScalarRMACall(StringRef functionName) {
  return functionName.starts_with("shmem_") &&
         (functionName.ends_with("_p") || functionName.ends_with("_g")) &&
         !functionName.contains("_ctx_");
}

OpenSHMEMAPICategory classifyOpenSHMEMAPI(StringRef functionName) {
  auto it = openSHMEMAPIMap.find(functionName);
  if (it != openSHMEMAPIMap.end())
    return it->second;

  // For typed/sized variants, extract the base operation
  if (functionName.starts_with("shmem_")) {
    // Remove type prefixes (int_, float_, etc.)
    StringRef baseName = functionName;
    if (baseName.contains("_put"))
      return OpenSHMEMAPICategory::RMA;
    if (baseName.contains("_get"))
      return OpenSHMEMAPICategory::RMA;
    if (baseName.ends_with("_g") &&
        !baseName.contains("_ctx_")) // single-word value-returning get
      return OpenSHMEMAPICategory::RMA;
    if (baseName.contains("_atomic"))
      return OpenSHMEMAPICategory::Atomics;
    if (baseName.contains("_reduce"))
      return OpenSHMEMAPICategory::Collectives;
    if (baseName.contains("_broadcast") || baseName.contains("_collect"))
      return OpenSHMEMAPICategory::Collectives;
  }

  return OpenSHMEMAPICategory::Unknown;
}

StringRef getOpenSHMEMDialectOpName(StringRef apiFunction) {
  // Map API function names to dialect operation names
  // Remove "shmem_" prefix and handle special cases
  if (apiFunction.starts_with("shmem_")) {
    StringRef opName = apiFunction.drop_front(6); // Remove "shmem_"

    // Handle some special mappings
    if (opName == "barrier_all")
      return "barrier_all";
    if (opName == "my_pe")
      return "my_pe";
    if (opName == "n_pes")
      return "n_pes";

    return opName;
  }

  return apiFunction;
}

//===----------------------------------------------------------------------===//
// ConvertCIRToOpenSHMEM Pass Implementation
//===----------------------------------------------------------------------===//

struct ConvertCIRToOpenSHMEMPass
    : public impl::ConvertCIRToOpenSHMEMBase<ConvertCIRToOpenSHMEMPass> {

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *context = &getContext();
    const bool scalarOps = scalarRmaOps;

    // NVSHMEM front door: the device API is spelled nvshmem_<x>. Rename every
    // declaration whose OpenSHMEM spelling shmem_<x> the recognizer knows (and
    // all its uses) so the ordinary patterns apply, and record the prefix on
    // the module so convert-openshmem-to-llvm emits nvshmem_<x> again. Names
    // the recognizer does not know (nvshmemx_*, nvshmem_ptr, ...) are left
    // untouched, exactly like any other foreign call.
    //
    // The prefix is per module, so a module that also uses the shmem_ spelling
    // of the API cannot be lowered: its host calls would silently become device
    // calls. Reject it.
    {
      SmallVector<::cir::FuncOp> toRename;
      ::cir::FuncOp hostFunc;
      auto recognized = [&](StringRef n) {
        return isOpenSHMEMAPICall(n) || (scalarOps && isScalarRMACall(n));
      };
      module.walk([&](::cir::FuncOp f) {
        StringRef n = f.getSymName();
        if (n.starts_with("nvshmem_") &&
            recognized(n.drop_front(2))) // "nvshmem_x" -> "shmem_x"
          toRename.push_back(f);
        else if (recognized(n) && !hostFunc)
          hostFunc = f;
      });
      if (!toRename.empty() && hostFunc) {
        hostFunc.emitError("module uses both OpenSHMEM (")
            << hostFunc.getSymName() << ") and NVSHMEM ("
            << toRename.front().getSymName()
            << "); compile them as separate modules";
        return signalPassFailure();
      }
      for (::cir::FuncOp f : toRename) {
        std::string shmemName = f.getSymName().drop_front(2).str();
        auto newName = StringAttr::get(context, shmemName);
        if (failed(SymbolTable::replaceAllSymbolUses(f, newName, module))) {
          f.emitError("failed to rename NVSHMEM symbol ") << f.getSymName();
          return signalPassFailure();
        }
        SymbolTable::setSymbolName(f, newName);
      }
      if (!toRename.empty())
        module->setAttr("openshmem.runtime_prefix",
                        StringAttr::get(context, "nvshmem_"));
    }

    // Set up conversion target - we want to convert cir.call ops to openshmem
    // ops
    ConversionTarget target(*context);
    target.addLegalDialect<openshmem::OpenSHMEMDialect>();
    target.addLegalDialect<func::FuncDialect>();
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<BuiltinDialect>();
    target.addLegalDialect<::cir::CIRDialect>();

    // Mark OpenSHMEM API calls as illegal to force conversion
    target.addDynamicallyLegalOp<::cir::CallOp>(
        [scalarOps](::cir::CallOp callOp) {
          auto callee = callOp.getCallee();
          if (!callee)
            return true;
          if (scalarOps && isScalarRMACall(callee.value()))
            return false;
          return !isOpenSHMEMAPICall(callee.value());
        });

    // Set up rewrite patterns
    RewritePatternSet patterns(context);
    populateCIRToOpenSHMEMConversionPatterns(patterns);
    if (scalarOps)
      populateCIRToOpenSHMEMScalarRMAPatterns(patterns);

    // Apply the conversion
    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }

    // Post-processing: Wrap init/finalize pairs in openshmem.region
    module.walk([&](::cir::FuncOp funcOp) {
      if (funcOp.getBody().empty())
        return;

      Block &bodyBlock = funcOp.getBody().front();

      // Find init and finalize ops
      openshmem::InitOp initOp = nullptr;
      openshmem::FinalizeOp finalizeOp = nullptr;

      for (auto &op : bodyBlock) {
        if (auto init = dyn_cast<openshmem::InitOp>(&op))
          initOp = init;
        else if (auto finalize = dyn_cast<openshmem::FinalizeOp>(&op))
          finalizeOp = finalize;
      }

      if (!initOp || !finalizeOp)
        return;

      // Create region to wrap the code between init and finalize
      OpBuilder builder(context);
      builder.setInsertionPoint(initOp);
      auto regionOp = builder.create<openshmem::Region>(initOp.getLoc());
      Block *regionBlock = builder.createBlock(&regionOp.getBody());

      // Move all operations between init and finalize into the region
      bool insideRegion = false;
      SmallVector<Operation *> opsToMove;

      for (auto &op : bodyBlock) {
        if (&op == initOp.getOperation()) {
          insideRegion = true;
          continue; // Skip init itself
        }
        if (&op == finalizeOp.getOperation()) {
          insideRegion = false;
          break; // Stop at finalize
        }
        if (insideRegion) {
          opsToMove.push_back(&op);
        }
      }

      // Move operations into the region
      for (Operation *op : opsToMove) {
        op->moveBefore(regionBlock, regionBlock->end());
      }

      // Add yield terminator to the region
      builder.setInsertionPointToEnd(regionBlock);
      builder.create<openshmem::YieldOp>(finalizeOp.getLoc());

      // Erase init and finalize
      initOp.erase();
      finalizeOp.erase();
    });

    // Clean up unused CIR function declarations for OpenSHMEM API functions
    // These are no longer needed after conversion and can cause symbol
    // conflicts
    SmallVector<Operation *> toErase;
    module.walk([&](::cir::FuncOp funcOp) {
      auto funcName = funcOp.getSymName();
      if ((isOpenSHMEMAPICall(funcName) ||
           (scalarOps && isScalarRMACall(funcName))) &&
          funcOp.isPrivate() && funcOp.getBody().empty()) {
        // This is an unused OpenSHMEM API declaration, mark for removal
        toErase.push_back(funcOp);
      }
    });

    for (Operation *op : toErase) {
      op->erase();
    }
  }
};

//===----------------------------------------------------------------------===//
// OpenSHMEMRecognition Pass Implementation
//===----------------------------------------------------------------------===//

struct OpenSHMEMRecognitionPass
    : public impl::OpenSHMEMRecognitionBase<OpenSHMEMRecognitionPass> {

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Analyze OpenSHMEM usage patterns
    llvm::DenseMap<OpenSHMEMAPICategory, unsigned> apiUsageCount;

    module.walk([&](func::CallOp callOp) {
      StringRef callee = callOp.getCallee();
      if (isOpenSHMEMAPICall(callee)) {
        OpenSHMEMAPICategory category = classifyOpenSHMEMAPI(callee);
        apiUsageCount[category]++;

        // Add attributes to mark OpenSHMEM operations
        callOp->setAttr("openshmem.api_call",
                        StringAttr::get(&getContext(), callee));
        callOp->setAttr("openshmem.category",
                        IntegerAttr::get(IntegerType::get(&getContext(), 32),
                                         static_cast<int>(category)));
      }
    });

    // Report analysis results
    LLVM_DEBUG({
      llvm::dbgs() << "OpenSHMEM API Usage Analysis:\n";
      for (auto &entry : apiUsageCount) {
        llvm::dbgs() << "  Category " << static_cast<int>(entry.first) << ": "
                     << entry.second << " calls\n";
      }
    });
  }
};

//===----------------------------------------------------------------------===//
// OpenSHMEMCIROptimization Pass Implementation
//===----------------------------------------------------------------------===//

struct OpenSHMEMCIROptimizationPass
    : public impl::OpenSHMEMCIROptimizationBase<OpenSHMEMCIROptimizationPass> {

  void runOnOperation() override {
    // TODO: Implement CIR-level OpenSHMEM optimizations
    // Examples:
    // - Combine multiple small put/get operations
    // - Eliminate redundant barriers
    // - Optimize allocation patterns
    (void)getOperation(); // Mark as used to avoid warnings

    LLVM_DEBUG(llvm::dbgs() << "Running OpenSHMEM CIR optimizations\n");
  }
};

//===----------------------------------------------------------------------===//
// Pass Creation Functions
//===----------------------------------------------------------------------===//

std::unique_ptr<Pass> createConvertCIRToOpenSHMEMPass() {
  return std::make_unique<ConvertCIRToOpenSHMEMPass>();
}

std::unique_ptr<Pass> createOpenSHMEMRecognitionPass() {
  return std::make_unique<OpenSHMEMRecognitionPass>();
}

std::unique_ptr<Pass> createOpenSHMEMCIROptimizationPass() {
  return std::make_unique<OpenSHMEMCIROptimizationPass>();
}

// Note: registerOpenSHMEMCIRPasses() is generated by tablegen

} // namespace cir
} // namespace openshmem
} // namespace mlir
