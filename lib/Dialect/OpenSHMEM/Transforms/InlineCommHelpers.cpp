//===- InlineCommHelpers.cpp - Inline OpenSHMEM comm wrappers -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// First stage of the message-aggregation pipeline (before
// --openshmem-scalar-to-bulk / --openshmem-inspector-executor).
//
// OpenSHMEM gets/puts are typically hidden behind small wrapper functions
// (e.g. fetch_from_seq, assign_score). They are `internal private` and are NOT
// inlined by the upstream pipeline, so the actual openshmem ops never appear in
// the communication loop where the later aggregation/vectorization passes look.
//
// ClangIR (`cir`) does not implement MLIR's DialectInlinerInterface, so the
// generic `--inline` pass cannot dissolve these wrappers. This pass performs a
// targeted, manual inline of the thin communication wrappers, using only
// generic Operation* APIs (no dependency on the CIR dialect library — matching
// the string-based style already used in this Transforms library).
//
// An "inline target" is a function that is:
//   * a `cir.func` with a body,
//   * private (an internal helper, not an externally visible entry point),
//   * a single straight-line block terminated by `cir.return`,
//   * small (<= max-ops operations, nested ones included),
//   * not recursive, directly or through other targets, and
//   * directly containing at least one OpenSHMEM RMA op (get/put/getmem/...).
// Every call to such a function is replaced by a clone of its body.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace openshmem {

#define GEN_PASS_DEF_INLINECOMMHELPERSPASS
#include "mlir/Dialect/OpenSHMEM/Transforms/Passes.h.inc"

namespace {

// Names used to match CIR ops generically (the Transforms library does not link
// the CIR dialect, so we match by op-name string like the other passes here).
constexpr llvm::StringLiteral kCirFunc = "cir.func";
constexpr llvm::StringLiteral kCirCall = "cir.call";
constexpr llvm::StringLiteral kCirReturn = "cir.return";

// True for an OpenSHMEM remote get/put of any flavour (typed/mem, blocking/nbi,
// ctx). These are the ops a communication wrapper exists to perform.
bool isOpenSHMEMRMA(Operation *op) {
  StringRef name = op->getName().getStringRef();
  if (!name.starts_with("openshmem."))
    return false;
  return name.contains("get") || name.contains("put");
}

bool hasBody(Operation *funcOp) {
  return funcOp->getNumRegions() >= 1 && !funcOp->getRegion(0).empty();
}

StringRef symName(Operation *funcOp) {
  if (auto attr = dyn_cast_or_null<StringAttr>(
          funcOp->getAttrDictionary().get("sym_name")))
    return attr.getValue();
  return {};
}

bool isPrivate(Operation *funcOp) {
  auto vis = dyn_cast_or_null<StringAttr>(
      funcOp->getAttrDictionary().get("sym_visibility"));
  return vis && vis.getValue() == "private";
}

StringRef calleeOf(Operation *callOp) {
  if (auto ref = dyn_cast_or_null<FlatSymbolRefAttr>(
          callOp->getAttrDictionary().get("callee")))
    return ref.getValue();
  return {};
}

// A function is an inline target if it is a small, private, single-block
// wrapper that directly performs an OpenSHMEM RMA op.
bool isInlineTarget(Operation *funcOp, int64_t maxOps) {
  if (funcOp->getName().getStringRef() != kCirFunc || !hasBody(funcOp))
    return false;
  if (!isPrivate(funcOp))
    return false;
  Region &body = funcOp->getRegion(0);
  if (!llvm::hasSingleElement(body)) // exactly one block: straight-line only
    return false;
  Block &block = body.front();
  Operation *term = block.getTerminator();
  if (!term || term->getName().getStringRef() != kCirReturn)
    return false;

  // Count, and look for calls, at every depth: a call under a cir.if is still
  // a call. A return below the top level leaves from the middle of the body,
  // which splicing the body into the caller cannot express.
  int64_t numOps = 0;
  bool hasRMA = false;
  bool hasCall = false;
  bool earlyReturn = false;
  block.walk([&](Operation *op) {
    StringRef name = op->getName().getStringRef();
    ++numOps;
    hasRMA |= isOpenSHMEMRMA(op);
    hasCall |= name == kCirCall;
    earlyReturn |= name == kCirReturn && op != term;
  });
  if (earlyReturn)
    return false;
  // (a) thin communication wrappers (those performing an RMA op).
  if (hasRMA && numOps <= maxOps)
    return true;
  // (b) small leaf helpers with no calls of their own — e.g. the index/PE math
  // helpers (global_index_to_rank / _to_local_index) that compute n/L and n%L
  // feeding a get/put. Exposing them lets the loop vectorizer see the affine
  // address and PE expressions. Kept small to avoid disturbing larger code.
  if (!hasCall && numOps <= 32)
    return true;
  return false;
}

// Drop every target that can reach itself through calls to other targets
// (directly, mutually, from inside an if or a loop). Inlining such a function
// always exposes another call to inline, so the fixpoint would never end. What
// is left forms an acyclic call graph.
void dropRecursiveTargets(llvm::DenseMap<StringRef, Operation *> &targets) {
  llvm::DenseMap<StringRef, llvm::SmallVector<StringRef>> callees;
  for (auto &[name, func] : targets)
    func->walk([&, caller = name](Operation *op) {
      if (op->getName().getStringRef() == kCirCall &&
          targets.contains(calleeOf(op)))
        callees[caller].push_back(calleeOf(op));
    });

  llvm::SmallVector<StringRef> recursive;
  for (auto &entry : targets) {
    llvm::DenseSet<StringRef> seen;
    llvm::SmallVector<StringRef> work(callees.lookup(entry.first));
    while (!work.empty()) {
      StringRef callee = work.pop_back_val();
      if (seen.insert(callee).second)
        llvm::append_range(work, callees.lookup(callee));
    }
    if (seen.contains(entry.first))
      recursive.push_back(entry.first);
  }
  for (StringRef name : recursive)
    targets.erase(name);
}

// Replace `callOp` with a clone of `target`'s body. `target` must be a single
// block terminated by cir.return; its block arguments are mapped to the call's
// operands, and the cir.return operands replace the call's results.
void inlineCallSite(Operation *callOp, Operation *target) {
  Block &body = target->getRegion(0).front();
  Operation *term = body.getTerminator();

  IRMapping map;
  Block::BlockArgListType args = body.getArguments();
  ValueRange operands = callOp->getOperands();
  for (auto [arg, operand] : llvm::zip(args, operands))
    map.map(arg, operand);

  OpBuilder builder(callOp);
  for (Operation &op : body.without_terminator())
    builder.clone(op, map);

  // Wire up returned values (void wrappers have none).
  for (auto [result, retVal] :
       llvm::zip(callOp->getResults(), term->getOperands()))
    result.replaceAllUsesWith(map.lookupOrDefault(retVal));

  callOp->erase();
}

struct InlineCommHelpersPass
    : public impl::InlineCommHelpersPassBase<InlineCommHelpersPass> {
  using impl::InlineCommHelpersPassBase<
      InlineCommHelpersPass>::InlineCommHelpersPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // Index the inline-target wrappers by symbol name.
    llvm::DenseMap<StringRef, Operation *> targets;
    module.walk([&](Operation *op) {
      if (isInlineTarget(op, maxOps))
        targets[symName(op)] = op;
    });
    dropRecursiveTargets(targets);
    if (targets.empty())
      return;

    // Inline every call to a target, to a fixpoint (handles wrappers that call
    // other wrappers). New calls exposed by inlining are picked up on re-walk.
    bool changed = true;
    while (changed) {
      changed = false;
      llvm::SmallVector<Operation *> callsToInline;
      module.walk([&](Operation *op) {
        if (op->getName().getStringRef() != kCirCall)
          return;
        auto it = targets.find(calleeOf(op));
        if (it != targets.end())
          callsToInline.push_back(op);
      });
      for (Operation *call : callsToInline) {
        inlineCallSite(call, targets.lookup(calleeOf(call)));
        changed = true;
      }
    }

    // Erase now-dead private wrappers, but ONLY if no op anywhere still
    // references the symbol via ANY attribute — not just calls. A function
    // whose address is taken (e.g. a comparator passed to qsort via
    // cir.get_global) must be kept even though it has no direct callers.
    llvm::DenseSet<StringRef> referenced;
    module.walk([&](Operation *op) {
      if (targets.count(symName(op)) &&
          op->getName().getStringRef() == kCirFunc)
        return; // a target's own definition is not a "use"
      for (NamedAttribute attr : op->getAttrDictionary()) {
        if (auto sym = dyn_cast<FlatSymbolRefAttr>(attr.getValue()))
          referenced.insert(sym.getValue());
      }
    });
    for (auto &entry : targets) {
      Operation *funcOp = entry.second;
      if (!referenced.contains(symName(funcOp)))
        funcOp->erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createInlineCommHelpersPass() {
  return std::make_unique<InlineCommHelpersPass>();
}

} // namespace openshmem
} // namespace mlir
