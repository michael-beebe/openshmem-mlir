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
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/OpenSHMEM/IR/CABI.h"
#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"
#include <memory>

// Include the rewriter patterns
#include "Rewriters/Utils.h"

#define DEBUG_TYPE "openshmem-cir"

using namespace mlir;
using namespace mlir::openshmem;

namespace mlir {
namespace openshmem {
namespace cir {

#define GEN_PASS_DEF_CONVERTCIRTOOPENSHMEM
#define GEN_PASS_DEF_OPENSHMEMRECOGNITION
#define GEN_PASS_DEF_OPENSHMEMCIROPTIMIZATION
#include "OpenSHMEMCIR/Passes.h.inc"

namespace {
// Direct lowering marks the builtin dialect illegal. Keep one-to-one
// materializations registered while ClangIR converts their producers and users.
struct PrepareBridges : PassWrapper<PrepareBridges, OperationPass<ModuleOp>> {
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    // Older producers gave queries a CIR result. Use the same i32 boundary
    // as newly recognized calls before converting their CIR users.
    auto cInt = ::cir::IntType::get(&getContext(), 32, true);
    getOperation().walk([&](Operation *op) {
      if (isa<CIRBridgeOp>(op)) {
        op->emitOpError("unexpected input to CIR lowering");
        return signalPassFailure();
      }
      if (!isa<InitOp, FinalizeOp, BarrierAllOp, openshmem::Region, MyPeOp,
               NPesOp>(op))
        return;
      // Direct lowering can overwrite llvm.target_triple with cir.triple.
      if (failed(verifyHostPlacement(op)))
        return signalPassFailure();
      if (!isa<MyPeOp, NPesOp>(op))
        return;
      if (failed(verifyCIntTarget(op->getParentOfType<ModuleOp>(), op)))
        return signalPassFailure();
      if (op->getResult(0).getType() != cInt)
        return;
      Value result = op->getResult(0);
      result.setType(rewriter.getI32Type());
      rewriter.setInsertionPointAfter(op);
      auto bridge = rewriter.create<CIRBridgeOp>(op->getLoc(), cInt, result);
      result.replaceAllUsesExcept(bridge.getOutput(), bridge);
    });
    getOperation().walk([&](UnrealizedConversionCastOp cast) {
      if (cast->getNumOperands() != 1 || cast->getNumResults() != 1)
        return;
      Value input = cast.getOperand(0);
      Value output = cast.getResult(0);
      if (lowerHostScalar(output.getType()) != input.getType() &&
          lowerHostScalar(input.getType()) != output.getType()) {
        cast.emitOpError("unsupported CIR type conversion");
        return signalPassFailure();
      }
      rewriter.setInsertionPoint(cast);
      rewriter.replaceOpWithNewOp<CIRBridgeOp>(cast, output.getType(), input);
    });
    // ClangIR 21's return pattern has no type converter. A directly returned
    // status already has its LLVM type on the input side of the bridge.
    getOperation().walk([&](::cir::ReturnOp ret) {
      if (!ret->getNumOperands())
        return;
      auto bridge = ret->getOperand(0).getDefiningOp<CIRBridgeOp>();
      if (bridge && lowerHostScalar(bridge.getOutput().getType()) ==
                        bridge.getInput().getType()) {
        rewriter.setInsertionPoint(ret);
        rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(ret, bridge.getInput());
      }
    });
  }
};

struct ResolveBridges : PassWrapper<ResolveBridges, OperationPass<ModuleOp>> {
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    getOperation().walk([&](CIRBridgeOp bridge) {
      rewriter.setInsertionPoint(bridge);
      rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
          bridge, bridge.getOutput().getType(), bridge.getInput());
    });
    SmallVector<UnrealizedConversionCastOp> casts, remaining;
    getOperation().walk(
        [&](UnrealizedConversionCastOp op) { casts.push_back(op); });
    reconcileUnrealizedCasts(casts, &remaining);
    if (!remaining.empty()) {
      remaining.front().emitOpError("unresolved CIR type conversion");
      signalPassFailure();
    }
  }
};
} // namespace

void populateCIRToLLVMPipeline(OpPassManager &pm) {
  populateCIRPreLoweringPasses(pm);
  pm.addPass(std::make_unique<PrepareBridges>());
  pm.addPass(::cir::direct::createConvertCIRToLLVMPass());
  pm.addPass(std::make_unique<ResolveBridges>());
}

//===----------------------------------------------------------------------===//
// OpenSHMEM API Recognition Utilities
//===----------------------------------------------------------------------===//

/// Map of OpenSHMEM API function names to their categories and properties.
static const llvm::StringMap<OpenSHMEMAPICategory> openSHMEMAPIMap = {
    // Memory management
    {"shmem_malloc", OpenSHMEMAPICategory::Memory},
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
    {"shmem_ctx_create", OpenSHMEMAPICategory::Contexts},
    {"shmem_ctx_get_team", OpenSHMEMAPICategory::Contexts},
    {"shmem_ctx_destroy", OpenSHMEMAPICategory::Contexts},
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
  return classifyOpenSHMEMAPI(functionName) != OpenSHMEMAPICategory::Unknown;
}

static OpenSHMEMAPICategory classifyCIRRewrite(StringRef functionName) {
  if (const auto *sig = lookupCSignature(functionName)) {
    if (sig->operation == BarrierAllOp::getOperationName())
      return OpenSHMEMAPICategory::Synchronization;
    if (sig->operation == CMaxReduceOp::getOperationName())
      return OpenSHMEMAPICategory::Collectives;
    return sig->kind.empty() ? OpenSHMEMAPICategory::Setup
                             : OpenSHMEMAPICategory::RMA;
  }
  auto it = openSHMEMAPIMap.find(functionName);
  if (it != openSHMEMAPIMap.end())
    return it->second;

  if (functionName.consume_front("shmem_atomic_") ||
      functionName.consume_front("shmem_ctx_atomic_")) {
    using Category = OpenSHMEMAPICategory;
    return llvm::StringSwitch<Category>(functionName)
        .Cases("set", "add", "inc", "or", "xor", Category::Atomics)
        .Cases("fetch", "swap", "compare_swap", Category::Atomics)
        .Cases("fetch_add", "fetch_inc", "fetch_and", "fetch_or", "fetch_xor",
               Category::Atomics)
        .Cases("fetch_nbi", "swap_nbi", "compare_swap_nbi", Category::Atomics)
        .Cases("fetch_add_nbi", "fetch_inc_nbi", "fetch_and_nbi",
               "fetch_or_nbi", "fetch_xor_nbi", Category::Atomics)
        .Default(Category::Unknown);
  }

  return OpenSHMEMAPICategory::Unknown;
}

OpenSHMEMAPICategory classifyOpenSHMEMAPI(StringRef functionName) {
  using Category = OpenSHMEMAPICategory;
  // Recognition also annotates APIs without a CIR conversion pattern.
  if (functionName == "shmem_info_get_name" ||
      functionName == "shmem_info_get_version")
    return Category::Setup;
  if (functionName == "shmem_team_get_config")
    return Category::Teams;
  if (functionName == "shmem_calloc" || functionName == "shmem_realloc" ||
      functionName == "shmem_align")
    return Category::Memory;
  if (functionName == "shmem_barrier")
    return Category::Synchronization;
  auto category = classifyCIRRewrite(functionName);
  if (category != Category::Unknown || !functionName.consume_front("shmem_"))
    return category;

  // Match a complete type or width, not arbitrary names containing "_put".
  functionName.consume_front("ctx_");
  auto [type, op] = functionName.split('_');
  static constexpr StringRef types[] = {
      "float", "double", "longdouble", "char", "schar", "uchar", "short",
      "ushort", "int", "uint", "long", "ulong", "longlong", "ulonglong",
      "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64",
      "uint64", "size", "ptrdiff", "complexf", "complexd"};
  bool typed = llvm::is_contained(types, type);
  StringRef name = typed ? op : functionName;
  if (name == "atomic_and")
    return Category::Atomics;
  if (name == "put_signal" || name == "put_signal_nbi")
    return Category::RMA;
  if (typed) {
    if (op.starts_with("atomic_") || op.ends_with("_reduce") ||
        op == "broadcast" || op == "collect" || op == "fcollect" ||
        op == "put" || op == "get" || op == "put_nbi" || op == "get_nbi")
      return classifyCIRRewrite(("shmem_" + op).str());
    return Category::Unknown;
  }

  if (type.consume_front("broadcast") || type.consume_front("collect") ||
      type.consume_front("fcollect") || type.consume_front("alltoalls") ||
      type.consume_front("alltoall"))
    return op.empty() && (type == "32" || type == "64" || type == "mem")
               ? Category::Collectives
               : Category::Unknown;
  bool strided = type.consume_front("i");
  bool put = type.consume_front("put");
  if (!put && !type.consume_front("get"))
    return Category::Unknown;
  if (strided && (!op.empty() || type == "mem"))
    return Category::Unknown;
  if (!op.empty() && op != "nbi" &&
      !(put && (op == "signal" || op == "signal_nbi")))
    return Category::Unknown;
  return llvm::StringSwitch<Category>(type)
      .Cases("8", "16", "32", "64", "128", Category::RMA)
      .Case("mem", Category::RMA)
      .Default(Category::Unknown);
}

StringRef getOpenSHMEMDialectOpName(StringRef apiFunction) {
  if (const auto *sig = lookupCSignature(apiFunction))
    return sig->operation.drop_front(StringRef("openshmem.").size());
  apiFunction.consume_front("shmem_");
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

    // Set up conversion target - we want to convert cir.call ops to openshmem
    // ops
    ConversionTarget target(*context);
    target.addLegalDialect<openshmem::OpenSHMEMDialect>();
    target.addLegalDialect<func::FuncDialect>();
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<BuiltinDialect>();
    target.addLegalDialect<::cir::CIRDialect>();

    auto checked = module.walk([](ModuleOp scope) {
      return failed(checkHostCalls(scope)) ? WalkResult::interrupt()
                                           : WalkResult::advance();
    });
    if (checked.wasInterrupted())
      return signalPassFailure();

    auto selected = [](::cir::CallOp call) {
      if (!call.getCallee() ||
          classifyCIRRewrite(*call.getCallee()) == OpenSHMEMAPICategory::Unknown)
        return false;
      auto func = SymbolTable::lookupNearestSymbolFrom<::cir::FuncOp>(
          call, call.getCalleeAttr());
      return func && func.isDeclaration();
    };
    target.addDynamicallyLegalOp<::cir::CallOp>(
        [&](::cir::CallOp call) { return !selected(call); });

    // Set up rewrite patterns
    RewritePatternSet patterns(context);
    populateCIRToOpenSHMEMConversionPatterns(patterns);

    // Apply the conversion
    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      return signalPassFailure();
    module.walk([&](::cir::CallOp call) {
      if (selected(call)) {
        call.emitOpError() << "unconverted call to @" << *call.getCallee();
        signalPassFailure();
      }
    });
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
      OpenSHMEMAPICategory category = classifyOpenSHMEMAPI(callee);
      if (category != OpenSHMEMAPICategory::Unknown) {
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
