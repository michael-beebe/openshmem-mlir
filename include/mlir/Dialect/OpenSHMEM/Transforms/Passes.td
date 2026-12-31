//===- Passes.td - OpenSHMEM dialect passes ----------------*- tablegen -*-===//

include "mlir/Pass/PassBase.td"

// Define a minimal placeholder pass so pass declarations can be generated.
def OpenSHMEMNoOpPass : Pass<"openshmem-noop", "ModuleOp"> {
  let summary = "No-op pass placeholder for OpenSHMEM dialect";
  let constructor = "mlir::openshmem::createOpenSHMEMNoOpPass()";
}

def InlineCommHelpersPass : Pass<"openshmem-inline-comm-helpers", "ModuleOp"> {
  let summary = "Inline small OpenSHMEM communication-wrapper functions";
  let constructor = "mlir::openshmem::createInlineCommHelpersPass()";
  let options = [
    Option<"maxOps", "max-ops", "int64_t", "128",
           "Maximum number of ops in a wrapper body eligible for inlining">
  ];
}

def AtomicFusionPass : Pass<"openshmem-fuse-atomics", "ModuleOp"> {
  let summary = "Fuse consecutive compatible atomic operations";
  let constructor = "mlir::openshmem::createAtomicFusionPass()";
  let dependentDialects = ["arith::ArithDialect", "openshmem::OpenSHMEMDialect"];
}

def RemoteUpdateCombiningPass : Pass<"openshmem-remote-update-combining", "ModuleOp"> {
  let summary = "Combine redundant remote updates";
  let constructor = "mlir::openshmem::createRemoteUpdateCombiningPass()";
  let dependentDialects = ["arith::ArithDialect", "openshmem::OpenSHMEMDialect"];
}

def MessageAggregationPass : Pass<"openshmem-message-aggregation", "ModuleOp"> {
  let summary = "Aggregate consecutive OpenSHMEM messages";
  let description = [{
    Merges consecutive puts (or gets) to one PE whose remote and local ranges
    are both exactly contiguous, or identical, into one transfer. Messages with
    a gap between them are left alone.
  }];
  let constructor = "mlir::openshmem::createMessageAggregationPass()";
  let options = [
    Option<"enablePutAggregation", "enable-put", "bool", "true",
           "Enable put aggregation">,
    Option<"enableGetAggregation", "enable-get", "bool", "false",
           "Enable get aggregation">,
    Option<"minMessageSize", "min-size", "int64_t", "1024",
           "Minimum message size">
  ];
  let dependentDialects = ["arith::ArithDialect", "openshmem::OpenSHMEMDialect"];
}

def SyncMinimizationPass : Pass<"openshmem-sync-minimization", "ModuleOp"> {
  let summary = "Minimize barrier and quiet operations";
  let description = [{
    Removes a quiet directly followed by another quiet or by a barrier_all
    (which includes one). With `aligned-barriers`, also merges adjacent
    barrier_all operations.
  }];
  let options = [
    Option<"alignedBarriers", "aligned-barriers", "bool", "false",
           "Programmer assertion: every PE runs the same barrier_all operations "
           "in the same program order, so one of two adjacent barriers may be "
           "dropped on all PEs. If it does not hold, the program deadlocks.">
  ];
  let constructor = "mlir::openshmem::createSyncMinimizationPass()";
  let dependentDialects = ["arith::ArithDialect", "openshmem::OpenSHMEMDialect"];
}

def NPesConstantPass : Pass<"openshmem-npes-constant", "ModuleOp"> {
  let summary = "Replace openshmem.n_pes queries with a compile-time constant";
  let description = [{
    Replaces every `openshmem.n_pes` operation with a constant equal to the
    `num-pes` option. This is only valid when the program is always launched
    with exactly that many PEs (a fixed job geometry). Making the PE count a
    compile-time constant lets downstream LLVM passes constant-fold and
    strength-reduce any arithmetic that divides or takes a remainder by the PE
    count, replacing hardware integer divisions with shifts/multiplies.

    The pass is a no-op when `num-pes` is left at its default of 0.
  }];
  let constructor = "mlir::openshmem::createNPesConstantPass()";
  let dependentDialects = ["arith::ArithDialect"];
  let options = [
    Option<"numPes", "num-pes", "int64_t", "0",
           "Compile-time number of PEs to substitute for openshmem.n_pes "
           "(0 disables the pass)">
  ];
}



