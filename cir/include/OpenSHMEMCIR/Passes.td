//===- Passes.td - OpenSHMEM CIR pass definitions ------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef OPENSHMEMCIR_PASSES
#define OPENSHMEMCIR_PASSES

include "mlir/Pass/PassBase.td"

def ConvertCIRToOpenSHMEM : Pass<"convert-cir-to-openshmem", "mlir::ModuleOp"> {
  let summary = "Convert ClangIR OpenSHMEM calls to OpenSHMEM dialect";
  let description = [{
    This pass converts ClangIR function calls that correspond to OpenSHMEM API
    functions into operations from the OpenSHMEM MLIR dialect. This enables
    semantic-level optimizations on OpenSHMEM operations and provides a path
    for further lowering to LLVM.

    Example transformation:
    ```
    cir.call @shmem_put(%dest, %src, %size, %pe) : (!cir.ptr<i32>, !cir.ptr<i32>, i64, i32) -> ()
    ```
    becomes:
    ```
    openshmem.put(%dest, %src, %size, %pe) : memref<?xi32, #openshmem.symmetric_memory>, memref<?xi32>, index, i32
    ```
  }];
  let constructor = "mlir::openshmem::cir::createConvertCIRToOpenSHMEMPass()";
  let dependentDialects = ["openshmem::OpenSHMEMDialect"];
  let options = [
    Option<"scalarRmaOps", "scalar-rma-ops", "bool", "false",
           "Recognize the scalar API shmem_TYPE_p / shmem_TYPE_g as openshmem.p / "
           "openshmem.g (typed single-element ops) instead of leaving them as "
           "calls. Off by default so the CPU pipeline is unchanged; on for GPU "
           "(NVSHMEM) code, where the per-thread scalar API is the normal idiom.">,
  ];
}

def OpenSHMEMRecognition : Pass<"openshmem-recognition", "mlir::ModuleOp"> {
  let summary = "Recognize and annotate OpenSHMEM patterns in CIR";
  let description = [{
    This pass analyzes ClangIR code to identify OpenSHMEM API usage patterns
    and annotates them with attributes that can guide later transformations.
    It performs analysis to understand:
    
    - OpenSHMEM memory allocation patterns
    - Communication patterns (put/get operations)
    - Synchronization patterns
    - Collective operation usage
    
    This information can be used for optimization and verification.
  }];
  let constructor = "mlir::openshmem::cir::createOpenSHMEMRecognitionPass()";
}

def OpenSHMEMCIROptimization : Pass<"openshmem-cir-optimize", "mlir::ModuleOp"> {
  let summary = "Optimize OpenSHMEM operations in CIR form";
  let description = [{
    This pass performs optimizations on OpenSHMEM operations while they are
    still in ClangIR form, taking advantage of higher-level semantic information
    available at this stage.
    
    Optimizations include:
    - Combining multiple small transfers into larger ones
    - Eliminating redundant synchronization
    - Optimizing collective operation patterns
    - Memory allocation and deallocation optimization
  }];
  let constructor = "mlir::openshmem::cir::createOpenSHMEMCIROptimizationPass()";
}

def ScalarToBulk : Pass<"openshmem-scalar-to-bulk", "mlir::ModuleOp"> {
  let summary = "Aggregate per-element OpenSHMEM gets/puts in a loop into bulk transfers";
  let description = [{
    Message aggregation for regular, affine communication. For a structured,
    counted `cir.for` loop, every eligible scalar OpenSHMEM get/put in the body
    whose remote index is an affine function `s*i + b` of the induction variable
    (s = +/-1, b loop-invariant) is coalesced into bulk transfers:

      * GETs are gathered into a local buffer before the loop and the in-loop
        reads are rewritten to buffer reads; PUTs are staged in a buffer and
        flushed after the loop.
      * The target PE may be loop-invariant (one transfer per array) or the
        block-distributed `pe = n / L`, local index `n % L`; the latter is
        strip-mined so that one bulk transfer is issued per touched PE.
      * Communication wrapped in small helper functions is exposed first by
        `--openshmem-inline-comm-helpers`.

    Legality is conservative and the pass is a no-op on any loop it cannot
    prove: only ops executed unconditionally on every iteration are eligible,
    loops containing synchronization or early exits are declined, and an array
    that is both read and written in the loop is aggregated only when the
    accesses are proven independent (`prove-independence`) or the programmer
    asserts it (`assume-independent`). Two arrays count as different only if
    they are traced to different objects, or with `assume-noalias`.
  }];
  let constructor = "mlir::openshmem::cir::createScalarToBulkPass()";
  let dependentDialects = ["openshmem::OpenSHMEMDialect"];
  let options = [
    Option<"assumeIndependent", "assume-independent", "bool", "false",
           "Assert that loops carry no dependence through the remote arrays, so "
           "gets/puts to arrays that are BOTH read and written in the loop may "
           "still be aggregated (programmer-asserted, e.g. a wavefront sweep). "
           "Default false keeps the safe behavior of declining such arrays.">,
    Option<"nonblockingGather", "nonblocking-gather", "bool", "false",
           "Split-phase the aggregated GET gathers: issue them as non-blocking "
           "(openshmem.get_nbi) and complete them with a single openshmem.quiet "
           "before the loop body, so the per-array / per-PE bulk transfers "
           "pipeline concurrently in the network instead of each blocking in "
           "turn. Safe (the quiet precedes every read of the gathered buffer).">,
    Option<"stackBracket", "stack-bracket", "bool", "true",
           "Bracket the per-loop aggregation buffers with cir.stack_save / "
           "cir.stack_restore so a buffer allocated inside an enclosing loop is "
           "reclaimed on every trip instead of growing the stack. Default on; "
           "false is provided for ablation only.">,
    Option<"proveIndependence", "prove-independence", "bool", "false",
           "Instead of the programmer's assume-independent assertion, PROVE that "
           "a read and a write to the same array are disjoint via the "
           "rolling-buffer row analysis: when both are strip-mined (per-PE local "
           "index n%L < L) and access rows (idx+c1)%M and (idx+c2)%M of the same "
           "array (same idx, same M) with (c1-c2) mod M != 0, the rows never "
           "coincide, so gather-before/scatter-after is sound WITHOUT the "
           "assertion. This is a sound, automatic legality check for the "
           "wavefront rolling-buffer pattern (SSCA1's score/gap matrices).">,
    Option<"assumeNoAlias", "assume-noalias", "bool", "false",
           "Programmer assertion: pointers not derived from one another address "
           "different objects, as if every pointer were `restrict` (ClangIR does "
           "not carry the C qualifier). Without it, accesses through two "
           "unrelated pointers conflict unless they are traced to different "
           "local arrays, globals or allocations.">
  ];
}

def InspectorExecutor : Pass<"openshmem-inspector-executor", "mlir::ModuleOp"> {
  let summary = "Inspector-executor aggregation for irregular gather (A[B[i]])";
  let description = [{
    Handles the irregular GATHER pattern that scalar-to-bulk correctly declines:
    a counted `cir.for` whose body is a single per-element `openshmem.get` where
    the owner PE is DATA-DEPENDENT -- `pe = g / L`, local index `g % L`, with the
    SAME `g`, and `g` a per-iteration memory load `index[i]` (not affine in the
    IV). This is the bale `indexgather` / Arkouda gather / classic `A[B[i]]`
    pattern.

    The transform is the Titanium "Bulk" fetch method (Su & Yelick, JavaPDC'04):
    before the loop, gather every PE's whole `L`-element block into a local mirror
    with ONE bulk get per PE (an inspector/communication phase); then rewrite the
    in-loop per-element get into a local load `mirror[g]` (the executor). This
    replaces `N` latency-bound single-element remote gets with `n_pes` bulk block
    transfers.

    Bulk reads whole blocks, not just the elements the index names, so it needs
    a table whose extent is visible (a global array or a constant-size
    shmem_malloc) and never reads past it; any other table is gathered with Pack
    instead. The mirror is used only when it fits in `max-mirror-bytes`; the
    original loop is kept for the other case, and for an empty loop.

    Legality (sound, bit-identical): the remote table must be READ-ONLY in the
    loop (no put/atomic to it) and there must be NO synchronization inside the
    loop, so the snapshot-before-executor is equivalent to the per-element gets.
    Declines any loop it cannot fully prove. The mirror alloca is bracketed with
    cir.stack_save/stack_restore so a nested (re-entered) loop reclaims it.
  }];
  let constructor = "mlir::openshmem::cir::createInspectorExecutorPass()";
  let dependentDialects = ["openshmem::OpenSHMEMDialect"];
  let options = [
    Option<"pack", "pack", "bool", "false",
           "Use the PACK fetch method (Su & Yelick 'Gather') instead of the "
           "default BULK whole-table replication: split the loop into an issue "
           "pass that fires a non-blocking get for EXACTLY the accessed element "
           "of each iteration into a local cache, one openshmem.quiet, then an "
           "executor pass that reads the cache. Fetches only the touched "
           "elements (no whole-table over-fetch) as one split-phase wave instead "
           "of per-iteration blocking round-trips. Layout-agnostic (block or "
           "cyclic) and bit-identical; declines an invariant/affine-PE loop "
           "(that is scalar-to-bulk's job).">,
    Option<"bucket", "bucket", "bool", "false",
           "Use DESTINATION-BUCKETED aggregation (the CHAOS/PARTI and BALE "
           "exstack scheme): an inspector loop records each request's owner PE "
           "and byte offset, a collective runtime exchange (shmemx_ie_exchange, "
           "runtime/shmemx_ie.c) sends one bulk request put and one "
           "bulk reply put per PE pair, and the executor reads the replies. "
           "Message count per PE falls from n to about 2(P-1); only requested "
           "elements move; any layout. Requires collective=true.">,
    Option<"collective", "collective", "bool", "false",
           "Programmer assertion required by bucket=true: every PE executes this "
           "loop together, the same number of times (an SPMD region), so the "
           "inserted collective exchange is matched on all PEs. The compiler "
           "cannot prove this; like assume-independent, it is the programmer's "
           "responsibility. The table address may differ between PEs: the "
           "exchange checks, and falls back to one get per request.">,
    Option<"maxMirrorBytes", "max-mirror-bytes", "int64_t", "1048576",
           "Largest local mirror (n_pes * L elements, on the stack) the Bulk "
           "method may allocate; the check is made at run time.">,
    Option<"assumeNoAlias", "assume-noalias", "bool", "false",
           "Programmer assertion: pointers not derived from one another address "
           "different objects, as if every pointer were `restrict` (ClangIR does "
           "not carry the C qualifier). Without it, accesses through two "
           "unrelated pointers conflict unless they are traced to different "
           "local arrays, globals or allocations.">
  ];
}

def DeferUpdates : Pass<"openshmem-defer-updates", "mlir::ModuleOp"> {
  let summary = "Defer commutative remote updates to the epoch's closing sync, bucketed by owner PE";
  let description = [{
    Finds non-fetching commutative remote updates (min, max, or, and, xor, add
    on a 64-bit word, e.g. Graph500's shmem_long_min / shmem_ulong_bor, which
    are fetch + compare-and-swap retry loops) inside an EPOCH: the innermost
    region, enclosing a loop around the update, that is immediately followed by
    openshmem.quiet + openshmem.barrier_all. Each update becomes
    shmemx_defer_<op>(target, value, pe), which appends an 8- or 16-byte record
    to a per-owner buffer (runtime/shmemx_defer.c, the bounded superstep
    runtime). shmemx_defer_begin() is inserted before the epoch and
    shmemx_defer_flush() before its quiet; the flush delivers the records and
    each owner applies them with plain loads and stores. Updates to the calling
    PE are applied at once.

    Legality (per epoch; any failure declines the whole epoch):
      * the update's result is unused and its operation commutes: every
        deferred update to the same base object uses the same operation;
      * no OpenSHMEM op and no call that may communicate in the epoch (other
        than the updates), so nothing observes the targets remotely before the
        closing sync;
      * no load, store, or pointer-passing call in the epoch touches a target's
        base object, or any pointer not proven to address another object
        (`assume-noalias` asserts it, as in the other aggregation passes), so
        the local PE cannot observe the delay;
      * no return / goto / break / continue leaves the epoch, so every PE that
        reaches the closing barrier has run begin() and reaches flush().
    The inserted flush is collective. That every PE reaches this epoch's
    barrier_all together (textually aligned barriers) is the programmer
    assertion `aligned-epochs`, as `collective` is for the bucketed
    inspector-executor; the pass does nothing without it.
  }];
  let constructor = "mlir::openshmem::cir::createDeferUpdatesPass()";
  let dependentDialects = ["openshmem::OpenSHMEMDialect"];
  let options = [
    Option<"alignedEpochs", "aligned-epochs", "bool", "false",
           "Programmer assertion: every PE reaches each epoch-closing "
           "barrier_all at the same program point (SPMD-aligned), so the "
           "inserted collective flush is matched on all PEs.">,
    Option<"updates", "updates", "std::string",
           "\"shmem_long_min=min_i64,shmem_ulong_bor=or_u64\"",
           "Comma-separated callee=op list of functions known to perform a "
           "non-fetching atomic update (*target op= value at PE pe); op is one "
           "of min_i64, max_i64, or_u64, and_u64, xor_u64, add_i64.">,
    Option<"fusePairs", "fuse-pairs", "bool", "true",
           "Derived pair fusion: two updates of one iteration to the same PE, the "
           "second an OR into baseB[i >> s] where i is the first's index, travel "
           "as one record; the owner derives the second target from the first.">,
    Option<"elideSync", "elide-sync", "bool", "true",
           "Drop the epoch's closing quiet + barrier_all (the inserted flush "
           "already ends with a quiet and a barrier on every PE).">,
    Option<"elideAlignedBarriers", "elide-aligned-barriers", "bool", "false",
           "Programmer assertion, for the whole module and not only the deferred "
           "epochs: every PE runs the same barrier_all operations in the same "
           "program order. Then also drop any barrier_all reached from an "
           "earlier one through stack-only code (nothing another PE can "
           "observe). If it does not hold, the program deadlocks.">,
    Option<"assumeNoAlias", "assume-noalias", "bool", "false",
           "Programmer assertion: pointers not derived from one another address "
           "different objects, as if every pointer were `restrict` (ClangIR does "
           "not carry the C qualifier). Without it, accesses through two "
           "unrelated pointers conflict unless they are traced to different "
           "local arrays, globals or allocations.">
  ];
}

#endif // OPENSHMEMCIR_PASSES
