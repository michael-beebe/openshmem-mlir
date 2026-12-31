//===- ScalarToBulk.cpp - Aggregate fine-grained OpenSHMEM RMA in loops ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// CIR-level communication-aggregation passes. All three operate on structured
// ClangIR loops (`cir.for`) carrying OpenSHMEM dialect ops, i.e. after
// --convert-cir-to-openshmem and before --cir-flatten-cfg:
//
//   --openshmem-scalar-to-bulk       regular, affine per-element get/put
//                                    -> bulk (strip-mined per PE) transfers
//   --openshmem-inspector-executor   irregular, data-dependent gather A[B[i]]
//                                    -> Bulk / Pack / destination-bucketed
//   --openshmem-defer-updates        commutative remote updates in an epoch
//                                    -> per-owner buffered records, applied at
//                                       the epoch's closing synchronization
//
// The legality screens (synchronization, opaque calls, early exits, conflicting
// accesses) are shared by all three. The bucketed inspector-executor and
// defer-updates call small runtime libraries found in runtime/.
//
// scalar-to-bulk: for a counted loop `for (i = lo; i <= hi; i++)` the pass
// coalesces every eligible scalar OpenSHMEM get/put in the body into ONE bulk
// transfer:
//   * the remote index may be any affine function s*i + b of the IV (s = +/-1,
//     b loop-invariant) — e.g. i, i-1, idx-i;
//   * GETs are gathered into a local buffer hoisted BEFORE the loop and the
//     in-loop reads are rewritten to buffer reads; PUTs accumulate into a
//     buffer and are flushed by ONE bulk transfer AFTER the loop;
//   * the target PE may be loop-invariant (one transfer) OR an index-dependent
//     `n / L` with local index `n % L` — in which case the range is strip-mined
//     across PEs (one bulk transfer per PE);
//   * multiple independent ops in one loop body are each handled.
//
// Legality: by default a GET is coalesced only if its array is not written in
// the loop, and a PUT only if its array is not otherwise accessed (so arrays
// that are both read and written — which need a real dependence analysis to
// prove safe — are declined unless proven). `prove-independence` proves a read
// and a write of the same array disjoint (rolling-buffer row analysis plus a
// constant-distance test); `assume-independent` lets the programmer assert the
// loop carries no dependence through the remote arrays (true for a wavefront
// sweep such as SSCA1).
//
// Only ops executed unconditionally every iteration (no enclosing cir.if /
// nested loop, no early exit from the loop) are eligible, so the bulk transfer
// covers exactly the elements the scalar version touched. Set the environment
// variable OPENSHMEM_STB_DEBUG to print why each candidate loop is declined.
//
//===----------------------------------------------------------------------===//

#include "OpenSHMEMCIR/Passes.h"
#include <cstdlib>

#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace openshmem {
namespace cir {

#define GEN_PASS_DEF_SCALARTOBULK
#define GEN_PASS_DEF_INSPECTOREXECUTOR
#define GEN_PASS_DEF_DEFERUPDATES
#include "OpenSHMEMCIR/Passes.h.inc"

namespace {

using ::cir::AllocaOp;
using ::cir::BinOp;
using ::cir::BinOpKind;
using ::cir::BoolType;
using ::cir::CmpOp;
using ::cir::CmpOpKind;
using ::cir::ConditionOp;
using ::cir::ConstantOp;
using ::cir::ForOp;
using ::cir::GetElementOp;
using ::cir::GetGlobalOp;
using ::cir::GetMemberOp;
using ::cir::IfOp;
using ::cir::IntAttr;
using ::cir::IntType;
using ::cir::LoadOp;
using ::cir::PointerType;
using ::cir::PtrStrideOp;
using ::cir::SelectOp;
using ::cir::StackRestoreOp;
using ::cir::StackSaveOp;
using ::cir::StoreOp;
using ::cir::YieldOp;

//===----------------------------------------------------------------------===//
// Small IR helpers
//===----------------------------------------------------------------------===//

Value stripCasts(Value v) {
  while (auto cast = v.getDefiningOp<UnrealizedConversionCastOp>())
    if (cast.getInputs().size() == 1)
      v = cast.getInputs().front();
    else
      break;
  return v;
}

static void stbDebug(const char *where, const char *why) {
  if (getenv("OPENSHMEM_STB_DEBUG"))
    llvm::errs() << "scalar-to-bulk: " << where << ": " << why << "\n";
}
Value loadedFromAlloca(Value v) {
  v = stripCasts(v);
  if (auto load = v.getDefiningOp<LoadOp>())
    return load.getAddr();
  return {};
}

bool isStoredIn(Value allocaPtr, mlir::Region &region) {
  bool stored = false;
  region.walk([&](StoreOp st) {
    if (st.getAddr() == allocaPtr)
      stored = true;
  });
  return stored;
}

std::optional<int64_t> cirConstantInt(Value v) {
  v = stripCasts(v);
  while (auto c = v.getDefiningOp<::cir::CastOp>())
    v = c.getSrc();
  if (auto k = v.getDefiningOp<ConstantOp>())
    if (auto ia = dyn_cast<IntAttr>(k.getValue()))
      return ia.getSInt();
  return std::nullopt;
}

// True if `slot` is a stack slot whose address never leaves the function's
// plain loads and stores, so the StoreOps naming it are its only writers.
bool slotIsPrivate(Value slot) {
  if (!slot.getDefiningOp<AllocaOp>())
    return false;
  for (OpOperand &use : slot.getUses()) {
    if (isa<LoadOp>(use.getOwner()))
      continue;
    auto st = dyn_cast<StoreOp>(use.getOwner());
    if (!st || st.getValue() == slot)
      return false;
  }
  return true;
}

// True if `store` has always run by the time `user` does, in the same pass
// through their common block: only cir.scope may enclose the store there.
bool storeReaches(Operation *store, Operation *user) {
  for (Operation *s = store; s; s = s->getParentOp()) {
    if (Operation *u = s->getBlock()->findAncestorOpInBlock(*user))
      return s != u && s->isBeforeInBlock(u);
    if (s->getParentOp()->getName().getStringRef() != "cir.scope")
      return false;
  }
  return false;
}

// The value `ld` reads, if its slot is private and stored exactly once in
// `region`, ahead of the load. (A load ahead of the store would see the
// previous iteration's value.)
Value storedOnceIn(LoadOp ld, mlir::Region &region) {
  if (!slotIsPrivate(ld.getAddr()))
    return {};
  StoreOp only;
  for (Operation *user : ld.getAddr().getUsers())
    if (auto st = dyn_cast<StoreOp>(user);
        st && region.isAncestor(st->getParentRegion())) {
      if (only)
        return {};
      only = st;
    }
  return only && storeReaches(only, ld) ? only.getValue() : Value();
}

// Resolve a pointer value to the underlying stack slot (cir.alloca), peeling
// casts and the inlined out/value-parameter indirection (a pointer loaded from
// a single-store alloca). Returns the AllocaOp result, or null.
Value resolveToAlloca(Value v, mlir::Region &body) {
  for (unsigned i = 0; i < 16; ++i) {
    v = stripCasts(v);
    if (auto c = v.getDefiningOp<::cir::CastOp>()) {
      v = c.getSrc();
      continue;
    }
    if (v.getDefiningOp<AllocaOp>())
      return v;
    if (auto ld = v.getDefiningOp<LoadOp>()) {
      Value sv = storedOnceIn(ld, body);
      if (!sv)
        return {};
      v = sv;
      continue;
    }
    return {};
  }
  return {};
}

// Peel casts and loads of single-store scratch allocas (the -O0 memory traffic)
// to reach the underlying computed value, but never past the IV alloca's load.
Value resolveScalar(Value v, mlir::Region &body, Value ivAlloca) {
  for (unsigned i = 0; i < 24; ++i) {
    v = stripCasts(v);
    if (auto c = v.getDefiningOp<::cir::CastOp>()) { // width/sign casts
      // Not a truncation below 32 bits: that changes the value of an index.
      auto to = dyn_cast<IntType>(c.getType());
      auto from = dyn_cast<IntType>(c.getSrc().getType());
      if (!to || !from ||
          (to.getWidth() < from.getWidth() && to.getWidth() < 32))
        return v;
      v = c.getSrc();
      continue;
    }
    auto ld = v.getDefiningOp<LoadOp>();
    if (!ld || ld.getAddr() == ivAlloca)
      return v;
    Value sv = storedOnceIn(ld, body);
    if (!sv)
      return v;
    v = sv;
  }
  return v;
}

static bool isAllocationCall(Operation *op);

// Structural equality of two scalar values, resolving through single-store
// scratch allocas (the -O0 / inlined-helper memory traffic). Two loads of one
// address count as the same expression even if a store separates them, so this
// answers "may these name the same object?", not "are these values equal?" --
// use sameValue for that.
bool sameSource(Value a, Value b, mlir::Region &body, Value ivAlloca,
                unsigned depth = 0) {
  if (depth > 24)
    return false;
  a = resolveScalar(a, body, ivAlloca);
  b = resolveScalar(b, body, ivAlloca);
  if (a == b)
    return true;
  Operation *da = a.getDefiningOp(), *db = b.getDefiningOp();
  // Two allocations are two objects, even of the same size.
  if (!da || !db || da->getName() != db->getName() || isa<AllocaOp>(da) ||
      isAllocationCall(da))
    return false;
  if (da->getNumOperands() != db->getNumOperands() ||
      da->getNumResults() != 1 || db->getNumResults() != 1)
    return false;
  if (da->getAttrDictionary() != db->getAttrDictionary())
    return false;
  for (auto [x, y] : llvm::zip(da->getOperands(), db->getOperands()))
    if (!sameSource(x, y, body, ivAlloca, depth + 1))
      return false;
  return true;
}

//===----------------------------------------------------------------------===//
// Memory model: which objects may two pointers address, and what does an op
// touch?
//===----------------------------------------------------------------------===//

// The assume-noalias pass option, for the pass running on this thread: the
// programmer asserts that pointers not derived from one another address
// different objects, as if each were `restrict`. (ClangIR drops `restrict`, so
// the passes cannot see it on the parameters themselves.)
static thread_local bool assumeNoAliasFlag = false;
struct AssumeNoAliasScope {
  bool saved = assumeNoAliasFlag;
  explicit AssumeNoAliasScope(bool on) { assumeNoAliasFlag = on; }
  ~AssumeNoAliasScope() { assumeNoAliasFlag = saved; }
};

// True for a call that returns memory no other live pointer addresses.
static bool isAllocationCall(Operation *op) {
  StringRef n = op->getName().getStringRef();
  if (n == "openshmem.malloc" || n == "openshmem.calloc" ||
      n == "openshmem.align" || n == "openshmem.malloc_with_hints")
    return true;
  if (auto c = dyn_cast<::cir::CallOp>(op))
    if (auto callee = c.getCallee()) {
      static const llvm::StringSet<> names = {"malloc",        "calloc",
                                              "aligned_alloc", "shmem_malloc",
                                              "shmem_calloc",  "shmem_align"};
      return names.contains(*callee);
    }
  return false;
}

// Follow a pointer back to where it comes from, through casts, address
// arithmetic, and private slots the function stores exactly once. The result is
// an identified object if its defining op is an alloca, a get_global or an
// allocation; otherwise (parameter, pointer loaded from memory) it is opaque.
static Value objectRoot(Value v) {
  for (unsigned i = 0; v && i < 48; ++i) {
    v = stripCasts(v);
    if (auto c = v.getDefiningOp<::cir::CastOp>()) {
      if (!isa<PointerType>(c.getSrc().getType()))
        return v; // int -> pointer
      v = c.getSrc();
    } else if (auto ps = v.getDefiningOp<PtrStrideOp>()) {
      v = ps.getBase();
    } else if (auto e = v.getDefiningOp<GetElementOp>()) {
      v = e.getBase();
    } else if (auto m = v.getDefiningOp<GetMemberOp>()) {
      v = m.getAddr();
    } else if (auto ld = v.getDefiningOp<LoadOp>()) {
      Value slot = ld.getAddr();
      if (!slotIsPrivate(slot))
        return v;
      StoreOp only;
      for (Operation *u : slot.getUsers())
        if (auto st = dyn_cast<StoreOp>(u)) {
          if (only)
            return v;
          only = st;
        }
      if (!only)
        return v;
      v = only.getValue();
    } else {
      return v;
    }
  }
  return {};
}

static bool isIdentified(Value root) {
  Operation *d = root ? root.getDefiningOp() : nullptr;
  return d && (isa<AllocaOp, GetGlobalOp>(d) || isAllocationCall(d));
}

// True if some pointer to stack object `v` may be stored or passed away, so
// that an opaque pointer could address it.
static bool stackAddressEscapes(Value v, unsigned depth = 0) {
  if (depth > 12)
    return true;
  for (OpOperand &use : v.getUses()) {
    Operation *o = use.getOwner();
    if (isa<LoadOp>(o) ||
        (o->getDialect() && o->getDialect()->getNamespace() == "openshmem"))
      continue;
    if (auto st = dyn_cast<StoreOp>(o); st && st.getValue() != v)
      continue;
    if (isa<::cir::CastOp, PtrStrideOp, GetElementOp, GetMemberOp,
            UnrealizedConversionCastOp>(o) &&
        o->getNumResults() == 1) {
      if (stackAddressEscapes(o->getResult(0), depth + 1))
        return true;
      continue;
    }
    return true;
  }
  return false;
}

// May the objects `a` and `b` point into overlap? Only a proof says no: two
// different identified objects, or a stack object against a symmetric one or
// against a pointer that cannot have received its address. Everything else may
// alias unless the programmer passed assume-noalias.
static bool mayAlias(Value a, Value b, mlir::Region &body,
                     bool bIsSymmetric = false) {
  if (!a || !b)
    return true;
  if (sameSource(a, b, body, Value()))
    return true;
  Value ra = objectRoot(a), rb = objectRoot(b);
  if (!ra || !rb)
    return true;
  if (sameSource(ra, rb, body, Value()))
    return true;
  bool ia = isIdentified(ra), ib = isIdentified(rb);
  if (ia && ib) {
    auto ga = ra.getDefiningOp<GetGlobalOp>(),
         gb = rb.getDefiningOp<GetGlobalOp>();
    return ga && gb && ga.getName() == gb.getName();
  }
  if (ra.getDefiningOp<AllocaOp>() &&
      (bIsSymmetric || !stackAddressEscapes(ra)))
    return false;
  if (rb.getDefiningOp<AllocaOp>() && !stackAddressEscapes(rb))
    return false;
  return !assumeNoAliasFlag;
}

// Library routines known not to communicate or synchronize, and to touch only
// memory reachable from their pointer arguments.
static bool isKnownLibraryCall(StringRef name) {
  static const llvm::StringSet<> names = {
      // libm
      "sqrt", "sqrtf", "cbrt", "fabs", "fabsf", "pow", "powf", "exp", "expf",
      "exp2", "log", "logf", "log2", "log10", "sin", "sinf", "cos", "cosf",
      "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "floor",
      "floorf", "ceil", "ceilf", "round", "trunc", "fmod", "fmin", "fmax",
      "hypot", "lround", "llround", "rint", "nearbyint", "fma",
      // stdlib / string
      "abs", "labs", "llabs", "malloc", "calloc", "realloc", "free", "memcpy",
      "memmove", "memset", "memcmp", "strlen", "strcmp", "strncmp", "strcpy",
      "strncpy", "atoi", "atol", "rand", "srand", "rand_r", "random", "srandom",
      "drand48", "lrand48", "srand48",
      // stdio
      "printf", "fprintf", "sprintf", "snprintf", "puts", "putchar", "fputs",
      "fputc", "fflush",
      // timing, OpenMP queries
      "clock", "time", "clock_gettime", "gettimeofday", "omp_get_wtime",
      "omp_get_thread_num", "omp_get_num_threads", "omp_get_max_threads"};
  return names.contains(name);
}

// The definition or declaration a direct call refers to, or null.
static ::cir::FuncOp calleeOf(::cir::CallOp call) {
  if (!call.getCallee())
    return {};
  return SymbolTable::lookupNearestSymbolFrom<::cir::FuncOp>(
      call.getOperation(), call.getCalleeAttr());
}

// Collect the pointers `op` itself (not the ops nested in it) reads and writes
// through. Returns false if it may touch memory that no such pointer names.
static bool memoryTouched(Operation *op, llvm::SmallVectorImpl<Value> &reads,
                          llvm::SmallVectorImpl<Value> &writes,
                          unsigned depth = 0) {
  if (auto ld = dyn_cast<LoadOp>(op)) {
    reads.push_back(ld.getAddr());
    return true;
  }
  if (auto st = dyn_cast<StoreOp>(op)) {
    writes.push_back(st.getAddr());
    return true;
  }
  StringRef n = op->getName().getStringRef();
  if (n.starts_with("openshmem.")) {
    if (isa<openshmem::GetOp, openshmem::PutOp, openshmem::GetNbiOp>(op)) {
      writes.push_back(op->getOperand(0));
      reads.push_back(op->getOperand(1));
      return true;
    }
    return n == "openshmem.n_pes" || n == "openshmem.my_pe";
  }
  if (auto call = dyn_cast<::cir::CallOp>(op)) {
    if (call.getSideEffect() == ::cir::SideEffect::Const)
      return true;
    auto f = calleeOf(call);
    bool external = f && f.isDeclaration();
    if (external && !isKnownLibraryCall(f.getName()))
      return false;
    if (!f || depth > 4)
      return false;
    if (!external) {
      // A function of this module: fine if it only uses its own stack slots.
      bool local = true;
      f.walk([&](Operation *o) {
        llvm::SmallVector<Value> r, w;
        if (!local || o == f.getOperation())
          return;
        if (!memoryTouched(o, r, w, depth + 1))
          local = false;
        for (Value v : llvm::concat<Value>(r, w)) {
          Value root = objectRoot(v);
          if (!root || !root.getDefiningOp<AllocaOp>())
            local = false;
        }
      });
      return local;
    }
    for (Value a : call.getArgOperands())
      if (isa<PointerType>(a.getType())) {
        reads.push_back(a);
        writes.push_back(a);
      }
    return true;
  }
  if (n == "cir.copy" || n.starts_with("cir.libc.mem") ||
      n.starts_with("cir.memcpy") || n.starts_with("cir.memset")) {
    for (Value a : op->getOperands())
      if (isa<PointerType>(a.getType())) {
        reads.push_back(a);
        writes.push_back(a);
      }
    return true;
  }
  if (n == "cir.asm")
    return false;
  if (op->getNumRegions() || op->hasTrait<OpTrait::IsTerminator>() ||
      isMemoryEffectFree(op))
    return true;
  // CIR ops without memory-effect annotations that only compute.
  static const llvm::StringSet<> pureOps = {
      "cir.alloca",     "cir.get_element", "cir.get_member",   "cir.ptr_diff",
      "cir.ptr_stride", "cir.get_global",  "cir.cast",         "cir.const",
      "cir.cmp",        "cir.binop",       "cir.unary",        "cir.shift",
      "cir.select",     "cir.stack_save",  "cir.stack_restore"};
  return pureOps.contains(n);
}

static bool isDirectSlot(Value ptr) {
  return (bool)stripCasts(ptr).getDefiningOp<AllocaOp>();
}

static Value accessBase(Value ptr, mlir::Region &body);

// True if anything in `region` may write (or, with `reads`, read) the object
// `base` addresses. `symmetric`: the object is remotely accessible, so it is
// never on a stack. Direct loads and stores of scalar stack slots are ignored:
// callers track those with storedOnceIn.
static bool regionTouches(mlir::Region &region, Value base, bool reads,
                          bool symmetric, Operation *skip = nullptr) {
  if (!base)
    return true;
  bool hit = false;
  region.walk([&](Operation *op) {
    if (hit || op == skip)
      return;
    llvm::SmallVector<Value> r, w;
    if (!memoryTouched(op, r, w)) {
      hit = true;
      return;
    }
    for (Value ptr : reads ? r : w)
      if (!isDirectSlot(ptr) &&
          mayAlias(accessBase(ptr, region), base, region, symmetric))
        hit = true;
  });
  return hit;
}

// True if something in `region` other than a plain store naming it may write
// the stack slot `slot` (a get into &slot, a call given its address, a store
// through a pointer to it).
static bool slotWrittenIndirectly(mlir::Region &region, Value slot) {
  if (slotIsPrivate(slot))
    return false;
  bool hit = false;
  region.walk([&](Operation *op) {
    llvm::SmallVector<Value> r, w;
    if (hit)
      return;
    if (!memoryTouched(op, r, w)) {
      hit = true;
      return;
    }
    for (Value ptr : w)
      if (!(isa<StoreOp>(op) && isDirectSlot(ptr)) &&
          mayAlias(ptr, slot, region))
        hit = true;
  });
  return hit;
}

// True if a load of `addr` gives the same value everywhere in `region`.
static bool unwrittenIn(mlir::Region &region, Value addr) {
  addr = stripCasts(addr);
  if (addr.getDefiningOp<AllocaOp>())
    return !isStoredIn(addr, region) && !slotWrittenIndirectly(region, addr);
  return !regionTouches(region, accessBase(addr, region), /*reads=*/false,
                        /*symmetric=*/false);
}

// True if `a` and `b` are proven to hold equal values within one iteration of
// `body`: the same pure expression over memory `body` does not write.
bool sameValue(Value a, Value b, mlir::Region &body, Value ivAlloca,
               unsigned depth = 0) {
  if (depth > 24)
    return false;
  a = resolveScalar(a, body, ivAlloca);
  b = resolveScalar(b, body, ivAlloca);
  if (a == b)
    return true;
  Operation *da = a.getDefiningOp(), *db = b.getDefiningOp();
  if (!da || !db || da->getName() != db->getName() ||
      da->getNumOperands() != db->getNumOperands() ||
      da->getNumResults() != 1 || db->getNumResults() != 1 ||
      da->getAttrDictionary() != db->getAttrDictionary())
    return false;
  if (auto ld = dyn_cast<LoadOp>(da)) {
    if (!unwrittenIn(body, ld.getAddr()))
      return false;
  } else if (isa<AllocaOp>(da) || da->getNumRegions()) {
    return false;
  } else {
    llvm::SmallVector<Value> r, w;
    if (isa<::cir::CallOp>(da) || !memoryTouched(da, r, w) || !r.empty() ||
        !w.empty())
      return false;
  }
  for (auto [x, y] : llvm::zip(da->getOperands(), db->getOperands()))
    if (!sameValue(x, y, body, ivAlloca, depth + 1))
      return false;
  return true;
}

// True if v's resolved computation reads from an ARRAY (a load whose address is
// a ptr_stride, e.g. index[i]) — i.e. the value is genuinely data-dependent /
// irregular, not an affine function of the IV nor a loop-invariant loaded once
// outside the loop. Distinguishes the inspector-executor niche (data-dependent
// PE/index) from scalar-to-bulk's affine/invariant-PE cases.
bool containsArrayLoad(Value v, mlir::Region &body, Value ivAlloca,
                       unsigned depth = 0);

// True if v is defined outside forOp (and therefore dominates the preheader).
bool definedOutside(Value v, ForOp forOp) {
  Operation *def = v.getDefiningOp();
  if (!def)
    return true; // block argument from an outer block
  return !forOp->isAncestor(def);
}

bool containsArrayLoad(Value v, mlir::Region &body, Value ivAlloca,
                       unsigned depth) {
  if (depth > 40)
    return false;
  v = resolveScalar(v, body, ivAlloca);
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (auto ld = dyn_cast<LoadOp>(def))
    return (bool)stripCasts(ld.getAddr()).getDefiningOp<PtrStrideOp>();
  for (Value o : def->getOperands())
    if (containsArrayLoad(o, body, ivAlloca, depth + 1))
      return true;
  return false;
}

// Read a compile-time integer constant, peeling casts/loads of single-store
// allocas.
std::optional<int64_t> constIntOf(Value v, mlir::Region &body, Value ivAlloca) {
  v = resolveScalar(v, body, ivAlloca);
  if (auto cst = v.getDefiningOp<ConstantOp>())
    if (auto ia = dyn_cast<IntAttr>(cst.getValue()))
      return ia.getValue().getSExtValue();
  return std::nullopt;
}

// A folded invariant row offset `row*L` where row == (idx + c) % M — SSCA1's
// rolling buffer.  Used to prove two same-array accesses hit different rows.
struct RollingRow {
  Value idx;
  int64_t c;
  int64_t M;
  Value L;
};
std::optional<RollingRow> rollingRow(Value rowTerm, mlir::Region &body,
                                     Value ivAlloca) {
  if (!rowTerm)
    return std::nullopt;
  Value t = resolveScalar(rowTerm, body, ivAlloca);
  auto mul = t.getDefiningOp<BinOp>(); // row*L
  if (!mul || mul.getKind() != BinOpKind::Mul)
    return std::nullopt;
  auto isRem = [&](Value v) {
    auto b = v.getDefiningOp<BinOp>();
    return b && b.getKind() == BinOpKind::Rem;
  };
  Value lhs = resolveScalar(mul.getLhs(), body, ivAlloca);
  Value rhs = resolveScalar(mul.getRhs(), body, ivAlloca);
  Value rowV, Lv;
  if (isRem(lhs)) {
    rowV = lhs;
    Lv = mul.getRhs();
  } else if (isRem(rhs)) {
    rowV = rhs;
    Lv = mul.getLhs();
  } else
    return std::nullopt;
  auto rem = rowV.getDefiningOp<BinOp>(); // row == rem(Y, M)
  auto Mopt = constIntOf(rem.getRhs(), body, ivAlloca);
  if (!Mopt || *Mopt <= 0)
    return std::nullopt;
  int64_t M = *Mopt;
  Value Y = resolveScalar(rem.getLhs(), body, ivAlloca); // Y == idx (+/- k)
  // Peel residue-preserving rolling-buffer normalizations of the mod argument
  // (they don't change (idx+c) mod M, so disjointness is unaffected). SSCA1
  // emits these for reads like (idx-2)%3 that could otherwise go negative:
  //   rem(Z, M)          (idempotent double mod)  -> Z
  //   add(rem(Z, M), M)  (negative-safe wrap)     -> Z (via the two peels
  //   above)
  for (int i = 0; i < 4; ++i) {
    auto b = Y.getDefiningOp<BinOp>();
    if (!b)
      break;
    if (b.getKind() == BinOpKind::Rem) {
      auto m2 = constIntOf(b.getRhs(), body, ivAlloca);
      if (!m2 || *m2 != M)
        break;
      Y = resolveScalar(b.getLhs(), body, ivAlloca);
    } else if (b.getKind() == BinOpKind::Add) {
      auto k = constIntOf(b.getRhs(), body, ivAlloca);
      if (!k || *k != M)
        break;
      Y = resolveScalar(b.getLhs(), body, ivAlloca);
    } else {
      break;
    }
  }
  Value idxV = Y;
  int64_t c = 0;
  if (auto ab = Y.getDefiningOp<BinOp>()) {
    if (ab.getKind() == BinOpKind::Sub) {
      if (auto k = constIntOf(ab.getRhs(), body, ivAlloca)) {
        idxV = ab.getLhs();
        c = -*k;
      }
    } else if (ab.getKind() == BinOpKind::Add) {
      if (auto k = constIntOf(ab.getRhs(), body, ivAlloca)) {
        idxV = ab.getLhs();
        c = *k;
      } else if (auto k2 = constIntOf(ab.getLhs(), body, ivAlloca)) {
        idxV = ab.getRhs();
        c = *k2;
      }
    }
  }
  return RollingRow{idxV, c, M, Lv};
}

//===----------------------------------------------------------------------===//
// Rematerialization of loop-invariant values into the preheader
//===----------------------------------------------------------------------===//

// Recreate `v` just before `forOp` if it is loop-invariant, returning the new
// (or reused) value, or null if it cannot be proven invariant / rematerialized.
Value remat(Value v, OpBuilder &pre, Location loc, ForOp forOp,
            unsigned depth = 0) {
  if (!v || depth > 12)
    return {};
  if (definedOutside(v, forOp))
    return v; // already dominates the loop
  Operation *def = v.getDefiningOp();
  if (!def)
    return {};

  // Constants: re-create.
  if (auto k = dyn_cast<ConstantOp>(def))
    return ConstantOp::create(pre, loc, k.getValue());

  // Loads: if the alloca is written exactly once in the loop with a value that
  // is itself invariant (the common case for an inlined helper's parameter
  // copy, e.g. `in = match_seq`), rematerialize that stored value. Otherwise
  // the load is invariant only if its address is invariant and never written in
  // the loop.
  if (auto ld = dyn_cast<LoadOp>(def)) {
    Value addr = ld.getAddr();
    if (Value sv = storedOnceIn(ld, forOp.getBody()))
      if (Value r = remat(sv, pre, loc, forOp, depth + 1))
        return r;
    if (!unwrittenIn(forOp.getBody(), addr) ||
        isStoredIn(addr, forOp.getStep()))
      return {};
    Value newAddr = remat(addr, pre, loc, forOp, depth + 1);
    if (!newAddr)
      return {};
    return LoadOp::create(pre, loc, newAddr);
  }

  // Pure pointer/arithmetic ops with no side effects: clone with rematerialized
  // operands (covers cir.cast, cir.ptr_stride, cir.binop, cir.get_member, ...).
  StringRef opName = def->getName().getStringRef();
  bool cloneable = isPure(def) || isa<UnrealizedConversionCastOp>(def) ||
                   opName == "cir.get_member" || opName == "cir.ptr_stride" ||
                   opName == "cir.cast" || opName == "cir.binop" ||
                   opName == "cir.const" || opName == "cir.cmp" ||
                   opName == "cir.select" || opName == "cir.get_global";
  if (cloneable && def->getNumResults() == 1) {
    IRMapping map;
    for (Value operand : def->getOperands()) {
      Value r = remat(operand, pre, loc, forOp, depth + 1);
      if (!r)
        return {};
      map.map(operand, r);
    }
    Operation *clone = pre.clone(*def, map);
    return clone->getResult(0);
  }
  return {};
}

//===----------------------------------------------------------------------===//
// Loop recognition
//===----------------------------------------------------------------------===//

struct LoopInfo {
  Value ivAlloca;
  Value lo;
  Value hiAlloca;
  bool inclusive;
  Type ivType;
};

// True if the step region is exactly `iv = iv + 1`: every element between the
// bounds is visited once, in order, and nothing else happens.
static bool stepIsIncrement(mlir::Region &step, Value ivAlloca) {
  if (!step.hasOneBlock())
    return false;
  StoreOp store;
  for (Operation &op : step.front()) {
    if (auto st = dyn_cast<StoreOp>(op)) {
      if (store || st.getAddr() != ivAlloca)
        return false;
      store = st;
    } else if (!isa<LoadOp, ConstantOp, ::cir::UnaryOp, BinOp, ::cir::CastOp,
                    YieldOp>(op)) {
      return false;
    }
  }
  if (!store)
    return false;
  unsigned ivWidth = 0;
  if (auto t = dyn_cast<IntType>(store.getValue().getType()))
    ivWidth = t.getWidth();
  auto peel = [&](Value v) { // casts that cannot lose bits of the IV
    while (auto c = v.getDefiningOp<::cir::CastOp>()) {
      auto to = dyn_cast<IntType>(c.getType());
      auto from = dyn_cast<IntType>(c.getSrc().getType());
      if (!to || !from || to.getWidth() < ivWidth || from.getWidth() < ivWidth)
        break;
      v = c.getSrc();
    }
    return v;
  };
  auto isIv = [&](Value v) {
    auto ld = peel(v).getDefiningOp<LoadOp>();
    return ld && ld.getAddr() == ivAlloca;
  };
  auto isOne = [&](Value v) { return cirConstantInt(v) == 1; };
  Value next = peel(store.getValue());
  if (auto u = next.getDefiningOp<::cir::UnaryOp>())
    return u.getKind() == ::cir::UnaryOpKind::Inc && isIv(u.getInput());
  if (auto b = next.getDefiningOp<BinOp>())
    return b.getKind() == BinOpKind::Add &&
           ((isIv(b.getLhs()) && isOne(b.getRhs())) ||
            (isOne(b.getLhs()) && isIv(b.getRhs())));
  return false;
}

std::optional<LoopInfo> analyzeLoop(ForOp forOp) {
  mlir::Region &cond = forOp.getCond();
  if (!cond.hasOneBlock()) {
    stbDebug("analyzeLoop", "cond not one block");
    return std::nullopt;
  }
  for (Operation &op : cond.front())
    if (!isa<LoadOp, ConstantOp, CmpOp, ::cir::CastOp, ConditionOp>(op)) {
      stbDebug("analyzeLoop", "cond does more than compare");
      return std::nullopt;
    }
  auto condTerm = dyn_cast<ConditionOp>(cond.front().getTerminator());
  if (!condTerm) {
    stbDebug("analyzeLoop", "no condition op");
    return std::nullopt;
  }
  auto cmp = condTerm.getCondition().getDefiningOp<CmpOp>();
  if (!cmp) {
    stbDebug("analyzeLoop", "cond not cmp");
    return std::nullopt;
  }
  bool inclusive;
  if (cmp.getKind() == CmpOpKind::le)
    inclusive = true;
  else if (cmp.getKind() == CmpOpKind::lt)
    inclusive = false;
  else {
    stbDebug("analyzeLoop", "cmp not lt/le");
    return std::nullopt;
  }

  Value ivAlloca = loadedFromAlloca(cmp.getLhs());
  Value hiAlloca = loadedFromAlloca(cmp.getRhs());
  if (!ivAlloca || !hiAlloca) {
    stbDebug("analyzeLoop", "iv/hi not loaded from alloca");
    return std::nullopt;
  }
  // Only the step may write the IV: its address must not be taken.
  if (!slotIsPrivate(ivAlloca) || isStoredIn(ivAlloca, forOp.getBody())) {
    stbDebug("analyzeLoop", "iv may be written in the body");
    return std::nullopt;
  }
  if (!stepIsIncrement(forOp.getStep(), ivAlloca)) {
    stbDebug("analyzeLoop", "step is not iv = iv + 1");
    return std::nullopt;
  }
  if (hiAlloca == ivAlloca || !hiAlloca.getDefiningOp<AllocaOp>() ||
      !unwrittenIn(forOp.getBody(), hiAlloca)) {
    stbDebug("analyzeLoop", "upper bound may change in the loop");
    return std::nullopt;
  }

  // The last store to the IV ahead of the loop, if it is unconditional.
  Value lo;
  for (Operation &op : *forOp->getBlock()) {
    if (&op == forOp.getOperation())
      break;
    if (auto st = dyn_cast<StoreOp>(&op)) {
      if (st.getAddr() == ivAlloca)
        lo = st.getValue();
    } else {
      op.walk([&](StoreOp st) {
        if (st.getAddr() == ivAlloca)
          lo = {};
      });
    }
  }
  if (!lo) {
    stbDebug("analyzeLoop", "no lo store before loop");
    return std::nullopt;
  }
  auto ivTy = dyn_cast<IntType>(lo.getType());
  if (!ivTy) {
    stbDebug("analyzeLoop", "iv not int");
    return std::nullopt;
  }
  return LoopInfo{ivAlloca, lo, hiAlloca, inclusive, ivTy};
}

//===----------------------------------------------------------------------===//
// Affine index matching:  value == stride*iv + offset  (stride in {+1,-1})
//===----------------------------------------------------------------------===//

struct Affine {
  int stride;
  Value offset; // materialized in preheader; null means 0
};

std::optional<Affine> matchAffine(Value v, const LoopInfo &info, OpBuilder &pre,
                                  Location loc, ForOp forOp,
                                  unsigned depth = 0) {
  if (depth > 8)
    return std::nullopt;
  v = resolveScalar(v, forOp.getBody(), info.ivAlloca);
  if (loadedFromAlloca(v) == info.ivAlloca)
    return Affine{1, Value()};

  auto bop = v.getDefiningOp<BinOp>();
  if (!bop)
    return std::nullopt;
  Value lhs = bop.getLhs(), rhs = bop.getRhs();

  auto combine = [&](Value invariant, Value affineSide, bool subtract,
                     bool affineIsRhs) -> std::optional<Affine> {
    auto a = matchAffine(affineSide, info, pre, loc, forOp, depth + 1);
    if (!a)
      return std::nullopt;
    Value inv = remat(invariant, pre, loc, forOp);
    if (!inv)
      return std::nullopt;
    if (!subtract) { // affine + inv
      Value off = a->offset ? BinOp::create(pre, loc, info.ivType,
                                            BinOpKind::Add, a->offset, inv)
                            : inv;
      return Affine{a->stride, off};
    }
    if (!affineIsRhs) { // affine - inv  =>  stride*iv + (b - inv)
      Value zero = a->offset ? a->offset
                             : ConstantOp::create(pre, loc,
                                                  IntAttr::get(info.ivType, 0));
      Value off =
          BinOp::create(pre, loc, info.ivType, BinOpKind::Sub, zero, inv);
      // (b - inv): if b was null we built (0 - inv) = -inv, correct.
      if (a->offset)
        off = BinOp::create(pre, loc, info.ivType, BinOpKind::Sub, a->offset,
                            inv);
      else
        off = BinOp::create(
            pre, loc, info.ivType, BinOpKind::Sub,
            ConstantOp::create(pre, loc, IntAttr::get(info.ivType, 0)), inv);
      return Affine{a->stride, off};
    }
    // inv - affine  =>  -stride*iv + (inv - b)
    Value off = a->offset ? BinOp::create(pre, loc, info.ivType, BinOpKind::Sub,
                                          inv, a->offset)
                          : inv;
    return Affine{-a->stride, off};
  };

  if (bop.getKind() == BinOpKind::Add) {
    if (auto r = combine(rhs, lhs, /*sub=*/false, /*affineIsRhs=*/false))
      return r;
    if (auto r = combine(lhs, rhs, /*sub=*/false, /*affineIsRhs=*/true))
      return r;
  } else if (bop.getKind() == BinOpKind::Sub) {
    if (auto r = combine(rhs, lhs, /*sub=*/true, /*affineIsRhs=*/false))
      return r; // affine(lhs) - inv(rhs)
    if (auto r = combine(lhs, rhs, /*sub=*/true, /*affineIsRhs=*/true))
      return r; // inv(lhs) - affine(rhs)
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Per-op coalescing
//===----------------------------------------------------------------------===//

// Common: an op is eligible only if executed unconditionally every iteration:
// every region between it and the loop body must be a cir.scope (no cir.if /
// cir.ternary / nested cir.for).
bool isUnconditional(Operation *op, ForOp forOp) {
  Operation *p = op->getParentOp();
  while (p && p != forOp.getOperation()) {
    StringRef n = p->getName().getStringRef();
    if (n != "cir.scope")
      return false;
    p = p->getParentOp();
  }
  return p == forOp.getOperation();
}

enum class Dir { Get, Put };

struct Candidate {
  Operation *op;
  Dir dir;
  Value scalarAlloca; // get: dst local; put: src local
  Value globalIdx;    // in-loop value n = stride*iv + b  (== affine input)
  Affine affine;      // stride + preheader offset for n
  Value base;         // remat'd remote base pointer (preheader)
  PointerType cirPtrTy;
  Type elemTy; // builtin element type for memref
  IntType cirElemTy;
  bool stripMine;
  Value L;        // remat'd local_length (preheader), if stripMine
  Value origL;    // ORIGINAL in-loop local_length (n%L divisor), if stripMine
  Value pe;       // remat'd invariant pe (preheader), if !stripMine
  Value origBase; // in-loop base pointer (for structural array-identity)
  Value
      rowTerm; // in-loop invariant row offset (row*L) folded into base, if any
               // (for the prove-independence rolling-buffer disjointness check)
};

// PROVE two same-array accesses (a read and a write, or two writes) touch
// disjoint memory, so gather-before-loop / scatter-after-loop is sound WITHOUT
// the assume-independent assertion. Sound because: both are strip-mined, so
// each PE's local index is n%L < L — every access stays within one L-sized row
// [row*L, row*L + L); and if the two rolling-buffer rows (idx+c1)%M and
// (idx+c2)%M (same idx, same modulus M) never coincide — (c1-c2) mod M != 0 —
// the per-PE regions are disjoint. Requires the row stride L to equal the
// strip-mine block size (so n%L < L keeps each access inside its row).
bool provablyDisjointRows(const Candidate &a, const Candidate &b,
                          mlir::Region &body, Value ivAlloca) {
  if (!a.stripMine || !b.stripMine)
    return false;
  auto ra = rollingRow(a.rowTerm, body, ivAlloca);
  auto rb = rollingRow(b.rowTerm, body, ivAlloca);
  if (!ra || !rb || ra->M != rb->M)
    return false;
  if (!sameValue(ra->idx, rb->idx, body, ivAlloca))
    return false;
  // row stride == strip-mine block size (so the per-PE local index n%L < L
  // bounds each access within its own row)
  if (!sameValue(ra->L, a.origL, body, ivAlloca) ||
      !sameValue(rb->L, b.origL, body, ivAlloca))
    return false;
  int64_t M = ra->M;
  int64_t d = ((ra->c - rb->c) % M + M) % M;
  return d != 0; // rows (idx+ca)%M and (idx+cb)%M provably never coincide
}

//===----------------------------------------------------------------------===//
// Loop-wide legality screens (shared by every transformation in this file)
//===----------------------------------------------------------------------===//

static bool legalityDebug() { return getenv("OPENSHMEM_STB_DEBUG") != nullptr; }
static bool declineLoop(const char *pass, const char *why) {
  if (legalityDebug())
    llvm::errs() << pass << ": declined loop: " << why << "\n";
  return false;
}

// True if `f` (a function defined in this module) may communicate or
// synchronize: it contains an OpenSHMEM-dialect op, an indirect call, a call to
// an external function not known to be harmless, or (transitively,
// depth-limited) a call to such a function.
static bool funcMayCommunicate(::cir::FuncOp f, unsigned depth = 0);
static bool callMayCommunicate(::cir::CallOp call, unsigned depth) {
  auto f = calleeOf(call);
  if (!f)
    return true; // indirect call or unknown symbol
  if (!f.isDeclaration())
    return funcMayCommunicate(f, depth + 1);
  // Declared only: its body is in another file and may well synchronize.
  return call.getSideEffect() != ::cir::SideEffect::Const &&
         !isKnownLibraryCall(f.getName());
}
static bool funcMayCommunicate(::cir::FuncOp f, unsigned depth) {
  if (depth > 6)
    return true;
  bool may = false;
  f.walk([&](Operation *op) {
    if (auto *d = op->getDialect(); d && d->getNamespace() == "openshmem") {
      StringRef nm = op->getName().getStringRef();
      if (nm != "openshmem.n_pes" && nm != "openshmem.my_pe")
        may = true;
    }
    if (auto c = dyn_cast<::cir::CallOp>(op))
      if (callMayCommunicate(c, depth))
        may = true;
  });
  return may;
}

// The loop may be transformed only if nothing in it (at any depth) synchronizes
// or communicates other than the plain per-element get/put the transformation
// reasons about: no barrier, quiet, fence, wait, atomic, collective,
// non-blocking op, and no call that could hide one. `allowGet`/`allowPut` say
// which RMA ops the caller handles itself. Hoisting a get above a barrier (or
// sinking a put below one) changes which remote writes it observes, so any of
// these declines.
static bool loopIsSyncFree(ForOp forOp, bool allowGet, bool allowPut,
                           const char *pass) {
  const char *why = nullptr;
  forOp.getBody().walk([&](Operation *op) {
    if (why)
      return;
    // Early exits: a transfer covering the whole trip count would touch
    // elements of iterations that never run (a put would WRITE them).
    // break/continue of a nested loop are fine; return/goto anywhere in the
    // body are not.
    StringRef opn = op->getName().getStringRef();
    if (opn == "cir.return" || opn == "cir.goto" || opn == "cir.label") {
      why = "loop body contains return/goto";
      return;
    }
    if (opn == "cir.break" || opn == "cir.continue") {
      Operation *p = op->getParentOp();
      while (p && !isa<ForOp>(p) &&
             p->getName().getStringRef() != "cir.while" &&
             p->getName().getStringRef() != "cir.do" &&
             p->getName().getStringRef() != "cir.switch")
        p = p->getParentOp();
      if (p == forOp.getOperation() ||
          (opn == "cir.continue" && p &&
           p->getName().getStringRef() == "cir.switch")) {
        why = "loop body contains break/continue of this loop";
        return;
      }
    }
    if (auto *d = op->getDialect(); d && d->getNamespace() == "openshmem") {
      if (isa<openshmem::GetOp>(op) && allowGet)
        return;
      if (isa<openshmem::PutOp>(op) && allowPut)
        return;
      StringRef nm = op->getName().getStringRef();
      if (nm == "openshmem.n_pes" || nm == "openshmem.my_pe")
        return;
      why = "loop contains a synchronizing or other OpenSHMEM op";
      return;
    }
    if (auto c = dyn_cast<::cir::CallOp>(op))
      if (callMayCommunicate(c, 0))
        why = "loop contains a call that may communicate or synchronize";
  });
  if (why)
    return declineLoop(pass, why);
  return true;
}

// Peel casts, the inlined by-value pointer-parameter indirection (a load of a
// single-store slot), and pointer arithmetic, down to the base object a pointer
// addresses. Returns null if it cannot be determined.
static Value accessBase(Value ptr, mlir::Region &body) {
  Value v = ptr;
  for (unsigned i = 0; i < 24; ++i) {
    v = stripCasts(v);
    if (auto c = v.getDefiningOp<::cir::CastOp>()) {
      v = c.getSrc();
      continue;
    }
    if (auto ps = v.getDefiningOp<PtrStrideOp>()) {
      v = ps.getBase();
      continue;
    }
    if (auto ld = v.getDefiningOp<LoadOp>()) {
      Value sv = storedOnceIn(ld, body);
      if (!sv)
        return v; // a pointer loaded from memory: that load is the base
      v = sv;
      continue;
    }
    return v;
  }
  return {};
}

// a - b as a compile-time constant, if it is one (both affine in the same
// values). Peels +/- constant terms on either side.
static std::optional<int64_t> constDiff(Value a, Value b, mlir::Region &body,
                                        Value ivAlloca, unsigned depth = 0) {
  if (depth > 12)
    return std::nullopt;
  a = resolveScalar(a, body, ivAlloca);
  b = resolveScalar(b, body, ivAlloca);
  if (sameValue(a, b, body, ivAlloca))
    return 0;
  auto ka = constIntOf(a, body, ivAlloca), kb = constIntOf(b, body, ivAlloca);
  if (ka && kb)
    return *ka - *kb;
  if (auto ab = a.getDefiningOp<BinOp>()) {
    if (ab.getKind() == BinOpKind::Add) {
      if (auto k = constIntOf(ab.getRhs(), body, ivAlloca))
        if (auto d = constDiff(ab.getLhs(), b, body, ivAlloca, depth + 1))
          return *d + *k;
      if (auto k = constIntOf(ab.getLhs(), body, ivAlloca))
        if (auto d = constDiff(ab.getRhs(), b, body, ivAlloca, depth + 1))
          return *d + *k;
    } else if (ab.getKind() == BinOpKind::Sub) {
      if (auto k = constIntOf(ab.getRhs(), body, ivAlloca))
        if (auto d = constDiff(ab.getLhs(), b, body, ivAlloca, depth + 1))
          return *d - *k;
    }
  }
  if (auto bb = b.getDefiningOp<BinOp>()) {
    if (bb.getKind() == BinOpKind::Add) {
      if (auto k = constIntOf(bb.getRhs(), body, ivAlloca))
        if (auto d = constDiff(a, bb.getLhs(), body, ivAlloca, depth + 1))
          return *d - *k;
      if (auto k = constIntOf(bb.getLhs(), body, ivAlloca))
        if (auto d = constDiff(a, bb.getRhs(), body, ivAlloca, depth + 1))
          return *d - *k;
    } else if (bb.getKind() == BinOpKind::Sub) {
      if (auto k = constIntOf(bb.getRhs(), body, ivAlloca))
        if (auto d = constDiff(a, bb.getLhs(), body, ivAlloca, depth + 1))
          return *d + *k;
    }
  }
  return std::nullopt;
}

// Program order of two ops inside the loop body: compare their ancestors in the
// first block that holds both. Returns false if it cannot be decided.
static bool executesBefore(Operation *a, Operation *b) {
  for (Operation *x = a; x; x = x->getParentOp())
    for (Operation *y = b; y; y = y->getParentOp())
      if (x->getBlock() && x->getBlock() == y->getBlock())
        return x != y && x->isBeforeInBlock(y);
  return false;
}

// Exact dependence test for a read candidate `r` and a write candidate `w` of
// the same array (same row term, same PE mapping, unit stride s in both): at
// iteration i the read touches n_r(i) and at iteration j the write touches
// n_w(j). They coincide when j - i = (n_r - n_w)/s = d/s. Gathering the read
// before the loop is wrong only if an EARLIER write reaches it (j < i, i.e. d/s
// < 0), or the same iteration writes before it reads (d == 0 and the write
// precedes the read). d/s > 0 is an anti-dependence (the read sees the old
// value either way) and is safe; a non-constant d is not proven and is
// declined.
bool distanceProvesNoFlow(const Candidate &r, const Candidate &w,
                          mlir::Region &body, Value ivAlloca) {
  if (r.stripMine != w.stripMine || r.affine.stride != w.affine.stride)
    return false;
  if (r.stripMine) {
    if (!sameValue(r.origL, w.origL, body, ivAlloca))
      return false;
  } else if (!sameValue(r.pe, w.pe, body, ivAlloca)) {
    return false;
  }
  if ((bool)r.rowTerm != (bool)w.rowTerm)
    return false;
  if (r.rowTerm && !sameValue(r.rowTerm, w.rowTerm, body, ivAlloca))
    return false;
  auto d = constDiff(r.globalIdx, w.globalIdx, body, ivAlloca);
  if (!d)
    return false;
  int64_t dist = *d * r.affine.stride; // (n_r - n_w) / s, s = +/-1
  if (dist > 0)
    return true;
  if (dist == 0)
    return executesBefore(r.op, w.op);
  return false;
}

// Every remote or local access in the loop that could touch the same memory as
// a candidate. Candidates themselves are included (cand != null) so pairs can
// be tested exactly; anything else (a conditional, nested or non-affine
// get/put, a plain load or store, a call) is opaque and conflicts with any
// candidate whose array it may touch.
struct Access {
  Operation *op;
  bool write;
  Value base; // null = unknown (may alias anything)
  const Candidate *cand;
};

// True if the loop body may write the object `base` addresses.
static bool loopWritesBase(ForOp forOp, Value base, bool symmetric) {
  return regionTouches(forOp.getBody(), base, /*reads=*/false, symmetric);
}

// Backward slice, inside the loop body, of the values an issue loop needs to
// recompute a get's remote address and PE: through SSA, and through stack slots
// (a load from a slot pulls in every store to that slot in the body). Fails if
// the slice contains a call, or loads memory the loop writes (the issue loop
// runs before every iteration's writes, so it would see different data).
// `outerSlots` receives slots defined OUTSIDE the loop that the slice stores to
// (loop-carried scalars): the caller saves and restores them around the issue
// loop so the executor starts from the original values.
static bool addressSlice(ForOp forOp, llvm::ArrayRef<Value> roots,
                         llvm::SmallPtrSetImpl<Operation *> &keep,
                         llvm::SmallVectorImpl<Value> &outerSlots) {
  mlir::Region &body = forOp.getBody();
  auto inBody = [&](Operation *op) {
    return op && body.isAncestor(op->getParentRegion());
  };
  llvm::SmallVector<Value> work(roots.begin(), roots.end());
  bool changed = true;
  while (changed) {
    changed = false;
    while (!work.empty()) {
      Value v = work.pop_back_val();
      Operation *def = v.getDefiningOp();
      if (!inBody(def) || !keep.insert(def).second)
        continue;
      changed = true;
      if (isa<::cir::CallOp>(def))
        return declineLoop("inspector-executor(pack)",
                           "address slice contains a call");
      for (Value o : def->getOperands())
        work.push_back(o);
      auto ld = dyn_cast<LoadOp>(def);
      if (!ld)
        continue;
      Value addr = stripCasts(ld.getAddr());
      if (auto slot = addr.getDefiningOp<AllocaOp>()) {
        bool stored = false;
        body.walk([&](StoreOp st) {
          if (stripCasts(st.getAddr()) != addr)
            return;
          stored = true;
          if (keep.insert(st).second) {
            work.push_back(st.getValue());
            changed = true;
          }
        });
        if (stored && !inBody(slot) && !llvm::is_contained(outerSlots, addr))
          outerSlots.push_back(addr);
        if (slotWrittenIndirectly(body, addr))
          return declineLoop(
              "inspector-executor(pack)",
              "address slice depends on a value the loop fetches");
      } else if (loopWritesBase(forOp, accessBase(ld.getAddr(), body),
                                /*symmetric=*/false)) {
        return declineLoop("inspector-executor(pack)",
                           "address slice reads memory the loop writes");
      }
    }
    // Keep the structure (scopes, ifs) around every kept op, and slice its
    // operands (an if's condition) too.
    llvm::SmallVector<Operation *> snapshot(keep.begin(), keep.end());
    for (Operation *op : snapshot)
      for (Operation *p = op->getParentOp(); p && p != forOp.getOperation();
           p = p->getParentOp())
        if (keep.insert(p).second) {
          changed = true;
          for (Value o : p->getOperands())
            work.push_back(o);
        }
  }
  return true;
}

// Erase everything in `r` that is not in `keep` and has no remaining use;
// terminators stay. Reverse order, so users go before their definitions.
static void pruneToSlice(mlir::Region &r,
                         const llvm::SmallPtrSetImpl<Operation *> &keep) {
  for (Block &blk : r)
    for (Operation &op : llvm::make_early_inc_range(llvm::reverse(blk))) {
      if (op.hasTrait<OpTrait::IsTerminator>())
        continue;
      if (keep.contains(&op)) {
        for (mlir::Region &sub : op.getRegions())
          pruneToSlice(sub, keep);
        continue;
      }
      if (op.use_empty())
        op.erase();
    }
}

static llvm::SmallVector<Access>
collectAccesses(ForOp forOp, llvm::ArrayRef<Candidate> plans) {
  mlir::Region &body = forOp.getBody();
  llvm::SmallVector<Access> acc;
  auto candOf = [&](Operation *op) -> const Candidate * {
    for (const Candidate &c : plans)
      if (c.op == op)
        return &c;
    return nullptr;
  };
  forOp.getBody().walk([&](Operation *op) {
    llvm::SmallVector<Value> reads, writes;
    if (!memoryTouched(op, reads, writes)) {
      acc.push_back({op, true, Value(), nullptr}); // may touch anything
      return;
    }
    const Candidate *cand = candOf(op);
    auto add = [&](Value ptr, bool write) {
      // Direct accesses of a stack slot are scratch, never a remote object.
      if (!isDirectSlot(ptr))
        acc.push_back({op, write, accessBase(ptr, body), cand});
    };
    for (Value ptr : reads)
      add(ptr, false);
    for (Value ptr : writes)
      add(ptr, true);
  });
  return acc;
}

Value toSymMemRef(OpBuilder &b, Location loc, Value cirPtr, Type elemTy) {
  auto space = SymmetricMemorySpaceAttr::get(b.getContext());
  auto ty = MemRefType::get({ShapedType::kDynamic}, elemTy,
                            MemRefLayoutAttrInterface{}, space);
  return b.create<UnrealizedConversionCastOp>(loc, ty, cirPtr).getResult(0);
}
Value toIndex(OpBuilder &b, Location loc, Value v) {
  // `index` lowers to i64; a narrower CIR int must be widened with a real
  // cast first, or the unrealized cast chain (i32 -> !s32i -> index -> i64)
  // never reconciles (seen with a 32-bit `int L` on the GPU route).
  if (auto it = dyn_cast<IntType>(v.getType()); it && it.getWidth() != 64) {
    auto s64 = IntType::get(b.getContext(), 64, /*isSigned=*/true);
    v = ::cir::CastOp::create(
        b, loc, s64,
        ::cir::CastKindAttr::get(b.getContext(), ::cir::CastKind::integral), v);
  }
  return b.create<UnrealizedConversionCastOp>(loc, b.getIndexType(), v)
      .getResult(0);
}
Value toI32(OpBuilder &b, Location loc, Value v) {
  return b.create<UnrealizedConversionCastOp>(loc, b.getIntegerType(32), v)
      .getResult(0);
}

// Convert a CIR-integer PE value to the i32 the OpenSHMEM op expects. The PE
// may be wider than 32 bits (e.g. the loop IV is index_t/u64), so truncate
// through a real cir.cast first — a width-changing unrealized_conversion_cast
// cannot lower.
Value peToI32(OpBuilder &b, Location loc, Value pe) {
  // Already the builtin i32 the op wants (the simple invariant-PE case).
  if (pe.getType() == b.getIntegerType(32))
    return pe;
  // A CIR integer wider than 32 bits (the strip-mine PE counter is index_t):
  // truncate through a real cir.cast before the i32 materialization cast.
  if (auto it = dyn_cast<IntType>(pe.getType()); it && it.getWidth() != 32) {
    auto s32 = ::cir::IntType::get(b.getContext(), 32, /*isSigned=*/true);
    pe = ::cir::CastOp::create(
        b, loc, s32,
        ::cir::CastKindAttr::get(b.getContext(), ::cir::CastKind::integral),
        pe);
  }
  return toI32(b, loc, pe);
}

Type cirPointeeAsBuiltin(Value cirPtr, MLIRContext *ctx) {
  auto ptrTy = dyn_cast<PointerType>(cirPtr.getType());
  if (!ptrTy)
    return {};
  if (auto intTy = dyn_cast<IntType>(ptrTy.getPointee()))
    return IntegerType::get(ctx, intTy.getWidth());
  return {};
}

// Build a Candidate for a get/put op, or nullopt if it cannot be coalesced.
std::optional<Candidate> analyzeOp(Operation *op, const LoopInfo &info,
                                   ForOp forOp, OpBuilder &pre, Location loc) {
  auto fail = [&](const char *why) -> std::optional<Candidate> {
    if (getenv("OPENSHMEM_STB_DEBUG"))
      llvm::errs() << "scalar-to-bulk: declined " << op->getName() << ": "
                   << why << "\n";
    return std::nullopt;
  };
  Candidate c;
  c.op = op;
  Value remote, local;
  if (auto g = dyn_cast<openshmem::GetOp>(op)) {
    c.dir = Dir::Get;
    remote = g.getSource();
    local = g.getDest();
    c.pe = g.getPe();
    if (auto n = cirConstantInt(g.getNelems()); !n || *n != 1)
      return fail("get nelems!=1");
  } else if (auto p = dyn_cast<openshmem::PutOp>(op)) {
    c.dir = Dir::Put;
    remote = p.getDest();
    local = p.getSource();
    c.pe = p.getPe();
    if (auto n = cirConstantInt(p.getNelems()); !n || *n != 1)
      return fail("put nelems!=1");
  } else {
    return fail("not get/put");
  }

  // The remote pointer may arrive through an inlined helper's by-value pointer
  // parameter (a load from a single-store alloca): peel that indirection.
  Value rem = stripCasts(remote);
  for (unsigned i = 0; i < 16 && !rem.getDefiningOp<PtrStrideOp>(); ++i) {
    rem = stripCasts(rem);
    if (auto cst = rem.getDefiningOp<::cir::CastOp>()) {
      rem = cst.getSrc();
      continue;
    }
    if (auto ld = rem.getDefiningOp<LoadOp>()) {
      Value sv = storedOnceIn(ld, forOp.getBody());
      if (!sv)
        break;
      rem = sv;
      continue;
    }
    break;
  }
  auto stride = rem.getDefiningOp<PtrStrideOp>();
  if (!stride)
    return fail("no ptr_stride");
  c.cirPtrTy = dyn_cast<PointerType>(stride.getBase().getType());
  if (!c.cirPtrTy)
    return fail("no cirPtrTy");
  c.elemTy = cirPointeeAsBuiltin(stride.getBase(), op->getContext());
  c.cirElemTy = dyn_cast<IntType>(c.cirPtrTy.getPointee());
  if (!c.elemTy || !c.cirElemTy)
    return fail("no elemTy");
  c.origBase = stride.getBase();

  // Local scalar (the &v / &value), resolved through the inlined out/value
  // parameter indirection to its underlying stack slot.
  c.scalarAlloca = resolveToAlloca(local, forOp.getBody());
  if (!c.scalarAlloca)
    return fail("scalar not alloca");

  mlir::Region &body = forOp.getBody();
  auto resolve = [&](Value v) { return resolveScalar(v, body, info.ivAlloca); };
  auto binopOf = [&](Value v, BinOpKind k) -> std::pair<Value, Value> {
    if (auto b = resolve(v).getDefiningOp<BinOp>(); b && b.getKind() == k)
      return {b.getLhs(), b.getRhs()};
    return {Value(), Value()};
  };

  // The remote address offset.  It may carry an invariant additive term (e.g.
  // SSCA1's row*L in a 2-D `row*L + col` index); fold that into the base so the
  // remaining index is purely the per-element column expression.
  Value idx = resolve(stride.getStride());
  Value foldedBase; // rematerialized base + invariant row offset, if any
  if (auto add = idx.getDefiningOp<BinOp>();
      add && add.getKind() == BinOpKind::Add) {
    Value invOff, varSide;
    Value rowTermOrig; // the ORIGINAL in-loop invariant side (row*L), for the
                       // analysis
    if (Value r = remat(add.getLhs(), pre, loc, forOp)) {
      invOff = r;
      varSide = add.getRhs();
      rowTermOrig = add.getLhs();
    } else if (Value r = remat(add.getRhs(), pre, loc, forOp)) {
      invOff = r;
      varSide = add.getLhs();
      rowTermOrig = add.getRhs();
    }
    if (invOff) {
      Value rbase = remat(stride.getBase(), pre, loc, forOp);
      if (!rbase)
        return std::nullopt;
      foldedBase = PtrStrideOp::create(pre, loc, c.cirPtrTy, rbase, invOff);
      idx = resolve(varSide);
      c.rowTerm = rowTermOrig;
    }
  }

  // strip-mine:  idx == n % L  and  pe stored as  n / L  (same n, same L).
  Value affineInput;
  auto [remN, remL] = binopOf(idx, BinOpKind::Rem);
  auto peLoad = stripCasts(c.pe).getDefiningOp<LoadOp>();
  if (remN && peLoad) {
    if (Value peStored = storedOnceIn(peLoad, body)) {
      auto [divN, divL] = binopOf(peStored, BinOpKind::Div);
      if (divN && sameValue(remN, divN, body, info.ivAlloca) &&
          sameValue(remL, divL, body, info.ivAlloca)) {
        c.stripMine = true;
        affineInput = remN;
        c.origL =
            remL; // original in-loop L (for the disjointness L-equality check)
        c.L = remat(remL, pre, loc, forOp);
        if (!c.L)
          return fail("L not invariant");
      }
    }
  }
  if (!affineInput) {
    c.stripMine = false;
    affineInput = idx;
    Value pev = remat(c.pe, pre, loc, forOp);
    if (!pev)
      return fail("pe not invariant");
    c.pe = pev;
  }

  auto aff = matchAffine(affineInput, info, pre, loc, forOp);
  if (!aff)
    return fail("index not affine");
  c.affine = *aff;
  c.globalIdx = affineInput; // in-loop value of n; pos = n - pmin
  c.base = foldedBase ? foldedBase : remat(stride.getBase(), pre, loc, forOp);
  if (!c.base)
    return fail("base not invariant");
  return c;
}

// Emit one bulk transfer for `c` covering the global index range [pmin, pmax].
// `bufAt(k)` builds &buf[k]; uses pmin/count already computed.
void emitBulk(OpBuilder &b, Location loc, Candidate &c, Value buf, Value pmin,
              Value count, const LoopInfo &info, bool nbi = false) {
  auto one = [&](OpBuilder &bb) {
    return ConstantOp::create(bb, loc, IntAttr::get(info.ivType, 1));
  };
  auto doTransfer = [&](OpBuilder &bb, Value bufSlice, Value remoteSlice,
                        Value n, Value pe) {
    if (c.dir == Dir::Get) {
      // Split-phase gather: issue the transfer non-blocking so several bulk
      // gathers (across arrays and strip-mined PEs) pipeline concurrently in
      // the network; a single openshmem.quiet before the loop completes them
      // all.
      if (nbi)
        openshmem::GetNbiOp::create(bb, loc,
                                    toSymMemRef(bb, loc, bufSlice, c.elemTy),
                                    toSymMemRef(bb, loc, remoteSlice, c.elemTy),
                                    toIndex(bb, loc, n), peToI32(bb, loc, pe));
      else
        openshmem::GetOp::create(bb, loc,
                                 toSymMemRef(bb, loc, bufSlice, c.elemTy),
                                 toSymMemRef(bb, loc, remoteSlice, c.elemTy),
                                 toIndex(bb, loc, n), peToI32(bb, loc, pe));
    } else
      openshmem::PutOp::create(bb, loc,
                               toSymMemRef(bb, loc, remoteSlice, c.elemTy),
                               toSymMemRef(bb, loc, bufSlice, c.elemTy),
                               toIndex(bb, loc, n), peToI32(bb, loc, pe));
  };

  if (!c.stripMine) {
    Value remoteStart = PtrStrideOp::create(b, loc, c.cirPtrTy, c.base, pmin);
    doTransfer(b, buf, remoteStart, count, c.pe);
    return;
  }

  // Strip-mine over PEs of [pmin, pmax].
  Value L = c.L;
  Value pmax = BinOp::create(
      b, loc, info.ivType, BinOpKind::Add, pmin,
      BinOp::create(b, loc, info.ivType, BinOpKind::Sub, count, one(b)));
  Value peLo = BinOp::create(b, loc, info.ivType, BinOpKind::Div, pmin, L);
  Value peHi = BinOp::create(b, loc, info.ivType, BinOpKind::Div, pmax, L);
  auto boolTy = BoolType::get(b.getContext());
  Value pAlloca = AllocaOp::create(
      b, loc, PointerType::get(b.getContext(), info.ivType), info.ivType,
      "shmem_agg_pe", b.getI64IntegerAttr((c.cirElemTy.getWidth() + 7) / 8));
  StoreOp::create(b, loc, peLo, pAlloca);
  ForOp::create(
      b, loc,
      [&](OpBuilder &bb, Location l) {
        Value p = LoadOp::create(bb, l, pAlloca);
        ConditionOp::create(
            bb, l, CmpOp::create(bb, l, boolTy, CmpOpKind::le, p, peHi));
      },
      [&](OpBuilder &bb, Location l) {
        Value p = LoadOp::create(bb, l, pAlloca);
        Value pL = BinOp::create(bb, l, info.ivType, BinOpKind::Mul, p, L);
        Value chunkLo = SelectOp::create(
            bb, l, info.ivType,
            CmpOp::create(bb, l, boolTy, CmpOpKind::gt, pmin, pL), pmin, pL);
        Value pHiBound = BinOp::create(
            bb, l, info.ivType, BinOpKind::Sub,
            BinOp::create(bb, l, info.ivType, BinOpKind::Add, pL, L), one(bb));
        Value chunkHi = SelectOp::create(
            bb, l, info.ivType,
            CmpOp::create(bb, l, boolTy, CmpOpKind::lt, pmax, pHiBound), pmax,
            pHiBound);
        Value cnt = BinOp::create(
            bb, l, info.ivType, BinOpKind::Add,
            BinOp::create(bb, l, info.ivType, BinOpKind::Sub, chunkHi, chunkLo),
            one(bb));
        Value localStart =
            BinOp::create(bb, l, info.ivType, BinOpKind::Sub, chunkLo, pL);
        Value bufOff =
            BinOp::create(bb, l, info.ivType, BinOpKind::Sub, chunkLo, pmin);
        Value remoteSlice =
            PtrStrideOp::create(bb, l, c.cirPtrTy, c.base, localStart);
        Value bufSlice = PtrStrideOp::create(bb, l, c.cirPtrTy, buf, bufOff);
        doTransfer(bb, bufSlice, remoteSlice, cnt, p);
        YieldOp::create(bb, l);
      },
      [&](OpBuilder &bb, Location l) {
        Value p = LoadOp::create(bb, l, pAlloca);
        StoreOp::create(
            bb, l,
            BinOp::create(bb, l, info.ivType, BinOpKind::Add, p, one(bb)),
            pAlloca);
        YieldOp::create(bb, l);
      });
}

// Apply a coalescing plan: allocate the buffer, emit the gather (before) or
// scatter (after) the loop, rewrite the in-loop scalar access, and erase the
// op. Returns {the shmem_agg_buf alloca, the post-loop op that last uses it}.
// The second is the scatter (for PUTs) or null (for GETs, whose last buffer use
// is the in-loop read); the caller uses them to bracket the buffer with
// stack_save/restore.
std::pair<Operation *, Operation *>
apply(Candidate &c, ForOp forOp, const LoopInfo &info, bool nbiGather = false) {
  Location loc = c.op->getLoc();
  OpBuilder pre(forOp);
  auto one = ConstantOp::create(pre, loc, IntAttr::get(info.ivType, 1));

  Value hi = LoadOp::create(pre, loc, info.hiAlloca);
  auto boolTy = BoolType::get(pre.getContext());

  // The inner loop may be EMPTY (SSCA1 sets lo=1, hi=0 when a PE owns no part
  // of the antidiagonal). Then hi-lo+1 wraps to 0 and pmin+count-1 underflows,
  // which would make the strip-mine PE loop gather a huge out-of-range region
  // (the OFI transport rejects it: shmem_transport_ofi_get_mr). Guard every
  // transfer on a non-empty trip count, and clamp the buffer size to 0 when
  // empty.
  Value nonEmpty = CmpOp::create(pre, loc, boolTy,
                                 info.inclusive ? CmpOpKind::le : CmpOpKind::lt,
                                 info.lo, hi);
  Value countRaw =
      BinOp::create(pre, loc, info.ivType, BinOpKind::Sub, hi, info.lo);
  if (info.inclusive)
    countRaw =
        BinOp::create(pre, loc, info.ivType, BinOpKind::Add, countRaw, one);
  Value zero = ConstantOp::create(pre, loc, IntAttr::get(info.ivType, 0));
  Value count =
      SelectOp::create(pre, loc, info.ivType, nonEmpty, countRaw, zero);

  // pmin = min over endpoints of (stride*i + offset).
  auto endpoint = [&](Value i) -> Value {
    Value si = c.affine.stride == 1
                   ? i
                   : BinOp::create(pre, loc, info.ivType, BinOpKind::Sub,
                                   ConstantOp::create(
                                       pre, loc, IntAttr::get(info.ivType, 0)),
                                   i);
    if (!c.affine.offset)
      return si;
    return BinOp::create(pre, loc, info.ivType, BinOpKind::Add, si,
                         c.affine.offset);
  };
  Value e0 = endpoint(info.lo);
  // The last iteration is hi for `<=` but hi-1 for `<`; with a negative stride
  // it is the one that gives pmin.
  Value last = info.inclusive ? hi
                              : BinOp::create(pre, loc, info.ivType,
                                              BinOpKind::Sub, hi, one)
                                    .getResult();
  Value e1 = endpoint(last);
  Value pmin = SelectOp::create(
      pre, loc, info.ivType,
      CmpOp::create(pre, loc, boolTy, CmpOpKind::lt, e0, e1), e0, e1);

  Value buf =
      AllocaOp::create(pre, loc, c.cirPtrTy, c.cirElemTy, "shmem_agg_buf",
                       pre.getI64IntegerAttr((c.cirElemTy.getWidth() + 7) / 8),
                       /*dynAllocSize=*/count);
  // Post-loop op that last uses `buf` (the scatter, for PUTs); stays null for
  // GETs.
  Operation *postOp = nullptr;

  if (c.dir == Dir::Get) // gather BEFORE the loop, guarded on non-empty trip
    IfOp::create(pre, loc, nonEmpty, /*withElseRegion=*/false,
                 [&](OpBuilder &tb, Location l) {
                   emitBulk(tb, l, c, buf, pmin, count, info,
                            /*nbi=*/nbiGather);
                   YieldOp::create(tb, l);
                 });

  // The element's slot, buf[(stride*i + offset) - pmin], from a fresh IV load.
  MLIRContext *ctx = forOp.getContext();
  auto bufElemPtr = [&](OpBuilder &lb, Location l) -> Value {
    Value i = LoadOp::create(lb, l, info.ivAlloca);
    Value n =
        c.affine.stride == 1
            ? i
            : BinOp::create(
                  lb, l, info.ivType, BinOpKind::Sub,
                  ConstantOp::create(lb, l, IntAttr::get(info.ivType, 0)), i);
    if (c.affine.offset)
      n = BinOp::create(lb, l, info.ivType, BinOpKind::Add, n, c.affine.offset);
    Value pos = BinOp::create(lb, l, info.ivType, BinOpKind::Sub, n, pmin);
    return PtrStrideOp::create(lb, l, c.cirPtrTy, buf, pos);
  };
  // The scalar, viewed as one remote element (its own type may differ in
  // signedness, or be an array the op transfers the first element of).
  auto scalarPtr = [&](OpBuilder &lb, Location l) -> Value {
    if (c.scalarAlloca.getType() == c.cirPtrTy)
      return c.scalarAlloca;
    return ::cir::CastOp::create(
        lb, l, c.cirPtrTy,
        ::cir::CastKindAttr::get(ctx, ::cir::CastKind::bitcast),
        c.scalarAlloca);
  };
  // Copy between the scalar and its buffer slot AT the original op, leaving
  // every other access to the scalar alone. The loop may modify a fetched value
  // (SSCA1's `G += W`), store the scalar several times before a put, or read it
  // afterwards; all of those must keep working on the scalar itself.
  OpBuilder at(c.op);
  Location al = c.op->getLoc();
  if (c.dir == Dir::Get) {
    Value v = LoadOp::create(at, al, bufElemPtr(at, al));
    StoreOp::create(at, al, v, scalarPtr(at, al));
  } else {
    Value v = LoadOp::create(at, al, scalarPtr(at, al));
    StoreOp::create(at, al, v, bufElemPtr(at, al));
    OpBuilder post(forOp->getNextNode() ? forOp->getNextNode() : forOp);
    post.setInsertionPointAfter(forOp);
    postOp = IfOp::create(post, loc, nonEmpty, /*withElseRegion=*/false,
                          [&](OpBuilder &tb, Location l) {
                            emitBulk(tb, l, c, buf, pmin, count,
                                     info); // scatter AFTER loop
                            YieldOp::create(tb, l);
                          })
                 .getOperation();
  }

  c.op->erase();
  return {buf.getDefiningOp(), postOp};
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

bool vectorizeLoop(ForOp forOp, bool assumeIndependent, bool nonblockingGather,
                   bool proveIndependence, bool stackBracket = true) {
  auto infoOpt = analyzeLoop(forOp);
  if (!infoOpt)
    return false;
  LoopInfo info = *infoOpt;

  // Gather unconditional get/put ops directly in this loop (not nested loops).
  llvm::SmallVector<Operation *> ops;
  forOp.getBody().walk([&](Operation *op) {
    if (!isa<openshmem::GetOp, openshmem::PutOp>(op))
      return;
    // Skip ops owned by a nested cir.for.
    for (Operation *p = op->getParentOp(); p && p != forOp.getOperation();
         p = p->getParentOp())
      if (isa<ForOp>(p))
        return;
    if (isUnconditional(op, forOp))
      ops.push_back(op);
  });
  if (ops.empty())
    return false;

  OpBuilder pre(forOp);
  Location loc = forOp.getLoc();
  llvm::SmallVector<Candidate> plans;
  for (Operation *op : ops) {
    auto c = analyzeOp(op, info, forOp, pre, loc);
    if (!c)
      continue;
    plans.push_back(*c);
  }
  if (plans.empty())
    return false;

  // Loop-wide screen (every mode, including assume-independent): no barrier,
  // quiet, fence, atomic, collective or call that could hide one. Moving a get
  // above (or a put below) a synchronization point changes what it observes.
  if (!loopIsSyncFree(forOp, /*allowGet=*/true, /*allowPut=*/true,
                      "scalar-to-bulk"))
    return false;

  // Dependence legality. Gathering a read before the loop / scattering a write
  // after it is safe only if no access in the loop orders against it through
  // memory. The conflict set is EVERY access in the loop that may touch the
  // same array (mayAlias: different arrays only if proven, or asserted with
  // assume-noalias): all gets and puts at any depth -- conditional, nested and
  // non-affine ones included -- plus plain loads, stores and calls. A candidate
  // conflicts with any other access on its base where at least one side writes.
  // By default every such conflict declines. prove-independence discharges a
  // conflict between two candidates when it is PROVEN harmless: rolling-buffer
  // rows that never coincide (provablyDisjointRows), or, for a read/write pair
  // on the same row and PE map, an exact constant-distance test showing no
  // earlier iteration's write reaches a later read (distanceProvesNoFlow).
  // Opaque accesses are never discharged. assume-independent skips the
  // dependence test (programmer's assertion) but not the screen above.
  mlir::Region &body = forOp.getBody();
  if (!assumeIndependent) {
    auto accesses = collectAccesses(forOp, plans);
    auto pairSafe = [&](const Candidate &c, const Access &a) {
      if (!a.cand || !proveIndependence)
        return false;
      const Candidate &d = *a.cand;
      if (provablyDisjointRows(c, d, body, info.ivAlloca))
        return true;
      if (c.dir == Dir::Put && d.dir == Dir::Put)
        return false; // two scatters of one array: order not preserved
      const Candidate &r = c.dir == Dir::Get ? c : d;
      const Candidate &w = c.dir == Dir::Get ? d : c;
      return distanceProvesNoFlow(r, w, body, info.ivAlloca);
    };
    llvm::SmallVector<Candidate> safe;
    for (auto &c : plans) {
      Value cb = accessBase(c.origBase, body);
      bool conflict = false;
      for (const Access &a : accesses) {
        if (a.op == c.op)
          continue;
        if (!(a.write || c.dir == Dir::Put))
          continue; // two reads never conflict
        if (mayAlias(a.base, cb, body, /*bIsSymmetric=*/true) &&
            !pairSafe(c, a)) {
          conflict = true;
          if (legalityDebug())
            llvm::errs() << "scalar-to-bulk: declined " << c.op->getName()
                         << ": conflicts with " << a.op->getName()
                         << (a.cand ? " (unproven)" : " (opaque access)")
                         << "\n";
          break;
        }
      }
      if (!conflict)
        safe.push_back(c);
    }
    plans = std::move(safe);
  }
  if (plans.empty())
    return false;

  bool anyGet = false;
  llvm::SmallVector<Operation *> bufAllocas; // dynamic shmem_agg_buf allocas
  llvm::SmallVector<Operation *>
      postOps; // post-loop scatters (last buffer uses)
  for (Candidate &c : plans) {
    auto created = apply(c, forOp, info, nonblockingGather);
    bufAllocas.push_back(created.first);
    if (created.second)
      postOps.push_back(created.second);
    if (c.dir == Dir::Get)
      anyGet = true;
  }
  // Split-phase completion: one quiet after all non-blocking gathers, before
  // the loop body reads the gathered buffers. The gathers overlap each other in
  // the network instead of each blocking in turn.
  if (nonblockingGather && anyGet) {
    OpBuilder pre(forOp);
    openshmem::QuietOp::create(pre, forOp.getLoc());
  }

  // Bracket the per-iteration aggregation buffers with
  // stack_save/stack_restore. The shmem_agg_buf allocas are dynamically sized
  // and sit in the parent block of this (inner) loop; when that loop is nested
  // in an outer loop (SSCA1's per-anti-diagonal sweep) they re-run every outer
  // iteration and, absent a restore, grow the stack without bound (the scale-24
  // timeout). Saving the stack before the first buffer and restoring it after
  // the loop/scatters reclaims them each iteration: bounded stack, and every
  // iteration reuses the SAME stack addresses — the allocate-once locality of
  // the hand-written aggregation, without needing an outer-loop-invariant
  // max-size bound. A single bracket around all candidates keeps save/restore
  // LIFO-correct.
  if (stackBracket && !bufAllocas.empty()) {
    Operation *firstBuf = bufAllocas.front();
    for (Operation *a : bufAllocas)
      if (a->isBeforeInBlock(firstBuf))
        firstBuf = a;
    Operation *lastOp = forOp.getOperation();
    for (Operation *s : postOps)
      if (lastOp->isBeforeInBlock(s))
        lastOp = s;
    MLIRContext *ctx = forOp.getContext();
    auto u8Ptr =
        PointerType::get(ctx, IntType::get(ctx, 8, /*isSigned=*/false));
    OpBuilder sb(firstBuf); // immediately before the first buffer alloca
    Value tok = StackSaveOp::create(sb, forOp.getLoc(), u8Ptr);
    OpBuilder rb(lastOp);
    rb.setInsertionPointAfter(lastOp);
    StackRestoreOp::create(rb, forOp.getLoc(), tok);
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Inspector-executor: irregular gather  A[B[i]]  (bale indexgather / Arkouda)
//===----------------------------------------------------------------------===//
//
// Target: a counted loop whose body is a single per-element openshmem.get where
// the owner PE is DATA-DEPENDENT — `pe = g / L`, local index `g % L`, SAME `g`,
// and `g` is a per-iteration memory load `index[i]` (NOT affine in the IV).
// This is exactly the shape scalar-to-bulk declines (matchAffine on the index
// fails).
//
// Transform (Titanium "Bulk" fetch method, Su & Yelick JavaPDC'04): gather
// every PE's whole L-element block into a local mirror with one bulk get per PE
// BEFORE the loop (inspector/communication), then rewrite the in-loop
// per-element get to a local load `mirror[g]` (executor). N tiny latency-bound
// gets -> n_pes bulk block transfers. Sound & bit-identical iff the remote
// table is read-only in the loop and there is no synchronization inside the
// loop.
//
// The original loop reads only the elements the index names, while the mirror
// reads whole blocks, so two things must be known that the loop does not show:
//   * how much of the table is there. The extent must be visible (a global
//   array
//     or a constant-size allocation), and at most that many elements are read
//     per PE. Otherwise the caller falls back to Pack.
//   * that a mirror is affordable. The mirror is used only if it fits in
//     `maxBytes`; otherwise, and for an empty loop, the original loop runs.

// Number of `elem`s known to exist at `base`, if it is the start of a global
// array or of a constant-size allocation.
static std::optional<int64_t> knownExtent(Value base, IntType elem) {
  Value v = base;
  for (unsigned i = 0; i < 24; ++i) { // objectRoot, but offset 0 only
    Value next = stripCasts(v);
    if (auto c = next.getDefiningOp<::cir::CastOp>();
        c && isa<PointerType>(c.getSrc().getType()))
      next = c.getSrc();
    else if (auto e = next.getDefiningOp<GetElementOp>();
             e && cirConstantInt(e.getIndex()) == 0)
      next = e.getBase();
    else if (auto ld = next.getDefiningOp<LoadOp>()) {
      Value root = objectRoot(ld);
      StoreOp only;
      if (root != ld.getResult())
        for (Operation *u : ld.getAddr().getUsers())
          if (auto st = dyn_cast<StoreOp>(u))
            only = st; // objectRoot saw exactly one
      if (!only)
        return std::nullopt;
      next = only.getValue();
    }
    if (next == v)
      break;
    v = next;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (isa<GetGlobalOp>(def)) {
    Type t = cast<PointerType>(v.getType()).getPointee();
    int64_t n = 1;
    while (auto a = dyn_cast<::cir::ArrayType>(t)) {
      n *= a.getSize();
      t = a.getElementType();
    }
    auto it = dyn_cast<IntType>(t);
    if (!it || it.getWidth() != elem.getWidth() || n < 1)
      return std::nullopt;
    return n;
  }
  if (!isAllocationCall(def) ||
      def->getName().getStringRef() != "openshmem.malloc")
    return std::nullopt;
  auto bytes = constIntOf(def->getOperand(0), *def->getParentRegion(), Value());
  int64_t esz = elem.getWidth() / 8;
  if (!bytes || esz < 1 || *bytes < esz)
    return std::nullopt;
  return *bytes / esz;
}

bool ieGather(ForOp forOp, int64_t maxBytes) {
  auto infoOpt = analyzeLoop(forOp);
  if (!infoOpt)
    return false;
  LoopInfo info = *infoOpt;
  mlir::Region &body = forOp.getBody();

  // Exactly one unconditional openshmem.get directly in this loop; and NO other
  // openshmem op (put/atomic/barrier/quiet/fence) anywhere in the loop — the
  // read-only, sync-free precondition that makes snapshot-before-executor
  // sound.
  openshmem::GetOp theGet;
  int nGet = 0;
  bool bad = false;
  body.walk([&](Operation *op) {
    if (auto g = dyn_cast<openshmem::GetOp>(op)) {
      for (Operation *p = op->getParentOp(); p && p != forOp.getOperation();
           p = p->getParentOp())
        if (isa<ForOp>(p))
          return; // owned by a nested loop — ignore
      if (!isUnconditional(op, forOp))
        bad = true;
      theGet = g;
      ++nGet;
      return;
    }
    if (auto *d = op->getDialect(); d && d->getNamespace() == "openshmem")
      bad = true; // any non-get openshmem op in the loop -> decline
  });
  if (bad || nGet != 1 || !theGet)
    return false;
  if (auto n = cirConstantInt(theGet.getNelems()); !n || *n != 1)
    return false;

  Value remote = theGet.getSource();
  Value local = theGet.getDest();
  Value peV = theGet.getPe();

  auto stride = stripCasts(remote).getDefiningOp<PtrStrideOp>();
  if (!stride)
    return false;
  // Snapshot legality beyond the op scan above: no call that may communicate,
  // and the table must not be written in the loop by a plain store or a call
  // either (the mirror is a snapshot taken before the loop).
  if (!loopIsSyncFree(forOp, /*allowGet=*/true, /*allowPut=*/false,
                      "inspector-executor(bulk)"))
    return false;
  if (loopWritesBase(forOp, accessBase(remote, body), /*symmetric=*/true))
    return declineLoop("inspector-executor(bulk)",
                       "remote table written in loop");
  auto cirPtrTy = dyn_cast<PointerType>(stride.getBase().getType());
  if (!cirPtrTy)
    return false;
  Type elemTy = cirPointeeAsBuiltin(stride.getBase(), forOp.getContext());
  auto cirElemTy = dyn_cast<IntType>(cirPtrTy.getPointee());
  if (!elemTy || !cirElemTy)
    return false;
  Value scalarAlloca = resolveToAlloca(local, body);
  if (!scalarAlloca)
    return false;

  auto resolve = [&](Value v) { return resolveScalar(v, body, info.ivAlloca); };
  auto binopOf = [&](Value v, BinOpKind k) -> std::pair<Value, Value> {
    if (auto b = resolve(v).getDefiningOp<BinOp>(); b && b.getKind() == k)
      return {b.getLhs(), b.getRhs()};
    return {Value(), Value()};
  };

  // local index == g % L ,  pe == g / L ,  same g, same L.
  auto [remN, remL] = binopOf(stride.getStride(), BinOpKind::Rem);
  auto [divN, divL] = binopOf(peV, BinOpKind::Div);
  if (!remN || !remL || !divN || !divL)
    return false;
  if (!sameValue(remN, divN, body, info.ivAlloca) ||
      !sameValue(remL, divL, body, info.ivAlloca))
    return false;

  // Differentiator vs scalar-to-bulk: g must be DATA-DEPENDENT — a
  // per-iteration memory load index[...] — not an affine function of the IV.
  // resolveScalar peels the single-store `g` scratch slot to the underlying
  // index[i] load.
  Value gVal = resolve(remN);
  auto gLoad = gVal.getDefiningOp<LoadOp>();
  if (!gLoad)
    return false;
  if (!stripCasts(gLoad.getAddr()).getDefiningOp<PtrStrideOp>())
    return false;
  if (definedOutside(gVal, forOp))
    return false; // must actually vary per iteration

  // L (block size) and the symmetric table base must be loop-invariant.
  OpBuilder pre(forOp);
  Location loc = theGet.getLoc();
  Value Linv = remat(remL, pre, loc, forOp);
  Value tableBase = remat(stride.getBase(), pre, loc, forOp);
  if (!Linv || !tableBase)
    return false;

  auto extent = knownExtent(stride.getBase(), cirElemTy);
  if (!extent)
    return declineLoop("inspector-executor(bulk)",
                       "readable extent of the table is not known");

  // All sizes in 64 bits: n_pes * L must not wrap.
  MLIRContext *ctx = forOp.getContext();
  auto boolTy = BoolType::get(ctx);
  auto s32 = IntType::get(ctx, 32, /*isSigned=*/true);
  auto s64 = IntType::get(ctx, 64, /*isSigned=*/true);
  auto toS64 = [&](OpBuilder &b, Location l, Value v) -> Value {
    if (v.getType() == s64)
      return v;
    return ::cir::CastOp::create(
        b, l, s64, ::cir::CastKindAttr::get(ctx, ::cir::CastKind::integral), v);
  };
  auto k64 = [&](OpBuilder &b, Location l, int64_t v) -> Value {
    return ConstantOp::create(b, l, IntAttr::get(s64, v));
  };
  auto cmp = [&](OpBuilder &b, Location l, CmpOpKind k, Value x, Value y) {
    return CmpOp::create(b, l, boolTy, k, x, y).getResult();
  };
  const int64_t esz = (cirElemTy.getWidth() + 7) / 8;
  Value np = toS64(pre, loc, openshmem::NPesOp::create(pre, loc, s32));
  Value L = toS64(pre, loc, Linv);
  Value limit = BinOp::create(pre, loc, s64, BinOpKind::Div,
                              k64(pre, loc, maxBytes / esz), np);
  Value hi = LoadOp::create(pre, loc, info.hiAlloca);
  Value f = ConstantOp::create(pre, loc, ::cir::BoolAttr::get(ctx, false));
  // useMirror = loop not empty && 0 < L && L <= limit
  Value useMirror = cmp(
      pre, loc, info.inclusive ? CmpOpKind::le : CmpOpKind::lt, info.lo, hi);
  for (Value c : {cmp(pre, loc, CmpOpKind::gt, L, k64(pre, loc, 0)),
                  cmp(pre, loc, CmpOpKind::le, L, limit)})
    useMirror = SelectOp::create(pre, loc, boolTy, useMirror, c, f);

  ForOp mirrored;
  IRMapping map;
  auto vers = IfOp::create(
      pre, loc, useMirror, /*withElseRegion=*/true,
      [&](OpBuilder &tb, Location l) {
        // ---- Communication phase: one bulk get per PE ----
        auto u8Ptr =
            PointerType::get(ctx, IntType::get(ctx, 8, /*isSigned=*/false));
        Value tok = StackSaveOp::create(tb, l, u8Ptr);
        Value total = BinOp::create(tb, l, s64, BinOpKind::Mul, np, L);
        Value mirror =
            AllocaOp::create(tb, l, cirPtrTy, cirElemTy, "shmem_ie_mirror",
                             tb.getI64IntegerAttr(esz),
                             /*dynAllocSize=*/total);
        // Never read past the table: in-range accesses are below its extent.
        Value ext = k64(tb, l, *extent);
        Value blk = SelectOp::create(tb, l, s64,
                                     cmp(tb, l, CmpOpKind::lt, L, ext), L, ext);
        Value pAlloca =
            AllocaOp::create(tb, l, PointerType::get(ctx, s64), s64,
                             "shmem_ie_pe", tb.getI64IntegerAttr(8));
        StoreOp::create(tb, l, k64(tb, l, 0), pAlloca);
        ForOp::create(
            tb, l,
            [&](OpBuilder &bb, Location l) {
              Value p = LoadOp::create(bb, l, pAlloca);
              ConditionOp::create(bb, l, cmp(bb, l, CmpOpKind::lt, p, np));
            },
            [&](OpBuilder &bb, Location l) {
              Value p = LoadOp::create(bb, l, pAlloca);
              Value pL = BinOp::create(bb, l, s64, BinOpKind::Mul, p, L);
              Value dst = PtrStrideOp::create(bb, l, cirPtrTy, mirror, pL);
              openshmem::GetOp::create(bb, l, toSymMemRef(bb, l, dst, elemTy),
                                       toSymMemRef(bb, l, tableBase, elemTy),
                                       toIndex(bb, l, blk), peToI32(bb, l, p));
              YieldOp::create(bb, l);
            },
            [&](OpBuilder &bb, Location l) {
              Value p = LoadOp::create(bb, l, pAlloca);
              StoreOp::create(
                  bb, l,
                  BinOp::create(bb, l, s64, BinOpKind::Add, p, k64(bb, l, 1)),
                  pAlloca);
              YieldOp::create(bb, l);
            });

        // ---- Executor: table[g % L] on PE g / L is mirror[g] ----
        mirrored = cast<ForOp>(tb.clone(*forOp.getOperation(), map));
        Operation *get = map.lookup(theGet.getOperation());
        OpBuilder gb(get);
        Value melem = PtrStrideOp::create(gb, l, cirPtrTy, mirror,
                                          map.lookupOrDefault(gVal));
        Value to = map.lookupOrDefault(scalarAlloca);
        if (to.getType() != cirPtrTy)
          to = ::cir::CastOp::create(
              gb, l, cirPtrTy,
              ::cir::CastKindAttr::get(ctx, ::cir::CastKind::bitcast), to);
        StoreOp::create(gb, l, LoadOp::create(gb, l, melem), to);
        get->erase();
        StackRestoreOp::create(tb, l, tok);
        YieldOp::create(tb, l);
      },
      [&](OpBuilder &eb, Location l) { YieldOp::create(eb, l); });
  // ---- Otherwise the original loop, untouched ----
  forOp->moveBefore(vers.getElseRegion().front().getTerminator());
  return true;
}

// PACK fetch method (Su & Yelick "Gather"): split-phase gather of EXACTLY the
// accessed elements, layout-agnostic. Unlike ieGather's Bulk (replicate the
// whole table), Pack fetches only the touched element of each iteration — one
// non-blocking get per request into a local cache, issued as a single
// split-phase wave (one openshmem.quiet), then an executor pass reads the
// cache. Moves only the touched bytes (no over-fetch) and works for ANY
// data-dependent layout (block, cyclic, …) because it clones the loop's own
// address/PE computation.
//
// Implementation: clone the loop into an ISSUE loop (before the original),
// whose per-iteration blocking get is replaced by `get_nbi(&cache[i-lo], <same
// remote>, 1, <same pe>)`; then `quiet`; reset the shared induction variable;
// and rewrite the ORIGINAL loop's get to `cache[i-lo]` (the EXECUTOR). Sound &
// bit-identical when the remote array is read-only in the loop and there is no
// synchronization inside it. Declines an invariant/affine-PE loop
// (scalar-to-bulk handles those).
bool iePackGather(ForOp forOp) {
  auto infoOpt = analyzeLoop(forOp);
  if (!infoOpt)
    return false;
  LoopInfo info = *infoOpt;
  mlir::Region &body = forOp.getBody();

  openshmem::GetOp theGet;
  int nGet = 0;
  bool bad = false;
  body.walk([&](Operation *op) {
    if (auto g = dyn_cast<openshmem::GetOp>(op)) {
      for (Operation *p = op->getParentOp(); p && p != forOp.getOperation();
           p = p->getParentOp())
        if (isa<ForOp>(p))
          return;
      if (!isUnconditional(op, forOp))
        bad = true;
      theGet = g;
      ++nGet;
      return;
    }
    if (auto *d = op->getDialect(); d && d->getNamespace() == "openshmem") {
      // Pure queries (n_pes/my_pe) are harmless; only communication/sync ops
      // (put/atomic/barrier/quiet/fence/…) break the read-only-snapshot
      // legality.
      StringRef nm = op->getName().getStringRef();
      if (nm != "openshmem.n_pes" && nm != "openshmem.my_pe")
        bad = true;
    }
  });
  if (bad || nGet != 1 || !theGet)
    return false;
  if (auto n = cirConstantInt(theGet.getNelems()); !n || *n != 1)
    return false;

  // Element type / cache pointer type come from the DEST scalar (what the get
  // fetches), NOT the remote address expression — so Pack is robust to any
  // remote addressing (e.g. bale's byte-offset `(char*)addr + (idx/np)*8`
  // behind a cast).
  Value scalarAlloca = resolveToAlloca(theGet.getDest(), body);
  if (!scalarAlloca)
    return false;
  auto cirPtrTy = dyn_cast<PointerType>(scalarAlloca.getType());
  if (!cirPtrTy)
    return false;
  auto cirElemTy = dyn_cast<IntType>(cirPtrTy.getPointee());
  Type elemTy = cirElemTy
                    ? IntegerType::get(forOp.getContext(), cirElemTy.getWidth())
                    : Type();
  if (!cirElemTy || !elemTy)
    return false;
  // Irregular niche: the target PE must be DATA-DEPENDENT — read from an array
  // (index[i]) — not an affine function of the IV nor a loop-invariant PE. An
  // invariant/affine PE is scalar-to-bulk's job, not Pack's.
  if (!containsArrayLoad(theGet.getPe(), body, info.ivAlloca))
    return false;

  // Legality beyond the op scan above: no call that may communicate, and the
  // remote table must not be written in the loop by any means (plain stores or
  // calls included), so every get may complete before the executor runs.
  if (!loopIsSyncFree(forOp, /*allowGet=*/true, /*allowPut=*/false,
                      "inspector-executor(pack)"))
    return false;
  if (loopWritesBase(forOp, accessBase(theGet.getSource(), body),
                     /*symmetric=*/true))
    return declineLoop("inspector-executor(pack)",
                       "remote table written in loop");

  // The issue loop must recompute ONLY the get's address and PE. Cloning the
  // whole body would re-execute its other side effects (an accumulator would be
  // added twice). Compute that slice on the original loop now, before creating
  // anything, so a decline leaves the IR untouched.
  llvm::SmallPtrSet<Operation *, 32> sliceOrig;
  llvm::SmallVector<Value> outerSlots;
  if (!addressSlice(forOp,
                    {theGet.getSource(), theGet.getPe(), theGet.getNelems()},
                    sliceOrig, outerSlots))
    return false;

  MLIRContext *ctx = forOp.getContext();
  Type ivTy = info.ivType;
  auto boolTy = BoolType::get(ctx);
  OpBuilder pre(forOp);
  Location loc = theGet.getLoc();
  Value one = ConstantOp::create(pre, loc, IntAttr::get(ivTy, 1));

  // cache[trip count] (guarded so an empty loop allocates 0, not a wrapped
  // size).
  Value hi = LoadOp::create(pre, loc, info.hiAlloca);
  Value nonEmpty = CmpOp::create(pre, loc, boolTy,
                                 info.inclusive ? CmpOpKind::le : CmpOpKind::lt,
                                 info.lo, hi);
  Value countRaw = BinOp::create(pre, loc, ivTy, BinOpKind::Sub, hi, info.lo);
  if (info.inclusive)
    countRaw = BinOp::create(pre, loc, ivTy, BinOpKind::Add, countRaw, one);
  Value zero = ConstantOp::create(pre, loc, IntAttr::get(ivTy, 0));
  Value count = SelectOp::create(pre, loc, ivTy, nonEmpty, countRaw, zero);
  Value cache =
      AllocaOp::create(pre, loc, cirPtrTy, cirElemTy, "shmem_ie_cache",
                       pre.getI64IntegerAttr((cirElemTy.getWidth() + 7) / 8),
                       /*dynAllocSize=*/count);

  auto cacheSlot = [&](OpBuilder &b, Location l) -> Value {
    Value iv = LoadOp::create(b, l, info.ivAlloca);
    Value pos = BinOp::create(b, l, ivTy, BinOpKind::Sub, iv, info.lo);
    return PtrStrideOp::create(b, l, cirPtrTy, cache, pos);
  };

  // Loop-carried scalars the address slice updates: save them before the issue
  // loop and restore them after it, so the executor sees the original values.
  llvm::SmallVector<std::pair<Value, Value>> saved;
  for (Value slot : outerSlots)
    saved.push_back({slot, LoadOp::create(pre, loc, slot)});

  // ISSUE loop: clone the loop (shares info.ivAlloca, which is defined
  // outside), replace its blocking get with a non-blocking get into
  // cache[i-lo], and prune the clone's body to the address slice.
  IRMapping map;
  auto issueLoop = cast<ForOp>(pre.clone(*forOp.getOperation(), map));
  auto clGet = cast<openshmem::GetOp>(map.lookup(theGet.getOperation()));
  llvm::SmallPtrSet<Operation *, 32> keepClone;
  for (Operation *op : sliceOrig)
    if (Operation *c = map.lookupOrNull(op))
      keepClone.insert(c);
  {
    OpBuilder gb(clGet);
    Location gl = clGet.getLoc();
    auto nbi = openshmem::GetNbiOp::create(
        gb, gl, toSymMemRef(gb, gl, cacheSlot(gb, gl), elemTy),
        clGet.getSource(), clGet.getNelems(), clGet.getPe());
    keepClone.insert(nbi.getOperation());
    for (Operation *p = nbi->getParentOp(); p && p != issueLoop.getOperation();
         p = p->getParentOp())
      keepClone.insert(p);
    clGet.erase();
  }
  pruneToSlice(issueLoop.getBody(), keepClone);
  // Complete the split-phase wave, then reset the shared IV for the executor
  // (the issue loop left it at hi+1; both loops share info.ivAlloca).
  openshmem::QuietOp::create(pre, loc);
  for (auto &[slot, val] : saved)
    StoreOp::create(pre, loc, val, slot);
  StoreOp::create(pre, loc, info.lo, info.ivAlloca);

  // EXECUTOR: rewrite the original get to read cache[i-lo].
  {
    OpBuilder gb(theGet);
    Location gl = theGet.getLoc();
    Value slot = cacheSlot(gb, gl);
    Value ptr = slot;
    if (ptr.getType() != scalarAlloca.getType())
      ptr = ::cir::CastOp::create(
          gb, gl, scalarAlloca.getType(),
          ::cir::CastKindAttr::get(ctx, ::cir::CastKind::bitcast), slot);
    Value v = LoadOp::create(gb, gl, ptr);
    StoreOp::create(gb, gl, v, scalarAlloca);
  }
  theGet.erase();

  auto u8Ptr = PointerType::get(ctx, IntType::get(ctx, 8, /*isSigned=*/false));
  OpBuilder sb(cache.getDefiningOp());
  Value tok = StackSaveOp::create(sb, loc, u8Ptr);
  OpBuilder rb(forOp);
  rb.setInsertionPointAfter(forOp);
  StackRestoreOp::create(rb, loc, tok);
  return true;
}

// Declare (once) an external runtime function in the module.
static void declareRuntimeFunc(ForOp forOp, StringRef name,
                               ::cir::FuncType ty) {
  auto module = forOp->getParentOfType<mlir::ModuleOp>();
  if (SymbolTable::lookupSymbolIn(module, name))
    return;
  OpBuilder mb(module.getBodyRegion());
  mb.setInsertionPointToStart(module.getBody());
  auto f = ::cir::FuncOp::create(mb, forOp.getLoc(), name, ty);
  f->setAttr("extra_attrs",
             ::cir::ExtraFuncAttributesAttr::get(mb.getDictionaryAttr({})));
  SymbolTable::setSymbolVisibility(f, SymbolTable::Visibility::Private);
}

// A direct call to a runtime function, with the attributes CIR requires.
static ::cir::CallOp rtCall(OpBuilder &b, Location loc, StringRef name,
                            Type res, ValueRange args) {
  auto c = ::cir::CallOp::create(
      b, loc, mlir::FlatSymbolRefAttr::get(b.getContext(), name), res, args);
  c->setAttr("extra_attrs",
             ::cir::ExtraFuncAttributesAttr::get(b.getDictionaryAttr({})));
  return c;
}

// DESTINATION-BUCKETED inspector-executor (bucket=true, requires
// collective=true). Same recognition and legality as Pack (one unconditional
// single-element get with a data-dependent PE, read-only table, no
// synchronization, address slice with no calls and no reads of memory the loop
// writes), plus a loop-invariant base object for the remote address. Codegen:
//   h = shmemx_ie_begin(count)
//   INSPECTOR = the loop pruned to the address slice, whose get becomes
//               shmemx_ie_add(h, i-lo, (char*)src - (char*)base, pe)
//   shmemx_ie_exchange(h, base, sizeof(elem))     -- collective bulk exchange
//   EXECUTOR  = the original loop, get replaced by a load of result[i-lo]
//   shmemx_ie_end(h)
bool ieBucketGather(ForOp forOp, bool collective) {
  if (!collective)
    return declineLoop("inspector-executor(bucket)",
                       "bucket=true requires the collective=true assertion");
  auto infoOpt = analyzeLoop(forOp);
  if (!infoOpt)
    return false;
  LoopInfo info = *infoOpt;
  mlir::Region &body = forOp.getBody();

  openshmem::GetOp theGet;
  int nGet = 0;
  bool bad = false;
  body.walk([&](Operation *op) {
    if (auto g = dyn_cast<openshmem::GetOp>(op)) {
      for (Operation *p = op->getParentOp(); p && p != forOp.getOperation();
           p = p->getParentOp())
        if (isa<ForOp>(p))
          return;
      if (!isUnconditional(op, forOp))
        bad = true;
      theGet = g;
      ++nGet;
      return;
    }
    if (auto *d = op->getDialect(); d && d->getNamespace() == "openshmem") {
      StringRef nm = op->getName().getStringRef();
      if (nm != "openshmem.n_pes" && nm != "openshmem.my_pe")
        bad = true;
    }
  });
  if (bad || nGet != 1 || !theGet)
    return false;
  if (auto n = cirConstantInt(theGet.getNelems()); !n || *n != 1)
    return false;
  Value scalarAlloca = resolveToAlloca(theGet.getDest(), body);
  if (!scalarAlloca)
    return false;
  auto cirPtrTy = dyn_cast<PointerType>(scalarAlloca.getType());
  if (!cirPtrTy)
    return false;
  auto cirElemTy = dyn_cast<IntType>(cirPtrTy.getPointee());
  if (!cirElemTy)
    return false;
  if (!containsArrayLoad(theGet.getPe(), body, info.ivAlloca))
    return false;
  if (!loopIsSyncFree(forOp, /*allowGet=*/true, /*allowPut=*/false,
                      "inspector-executor(bucket)"))
    return false;
  Value srcPtr = stripCasts(theGet.getSource());
  Value baseIn = accessBase(srcPtr, body);
  if (!baseIn || !isa<PointerType>(baseIn.getType()))
    return declineLoop("inspector-executor(bucket)",
                       "no base object for the remote address");
  if (loopWritesBase(forOp, baseIn, /*symmetric=*/true))
    return declineLoop("inspector-executor(bucket)",
                       "remote table written in loop");
  llvm::SmallPtrSet<Operation *, 32> sliceOrig;
  llvm::SmallVector<Value> outerSlots;
  if (!addressSlice(forOp, {theGet.getSource(), theGet.getPe()}, sliceOrig,
                    outerSlots))
    return false;

  MLIRContext *ctx = forOp.getContext();
  Type ivTy = info.ivType;
  auto boolTy = BoolType::get(ctx);
  auto s64 = IntType::get(ctx, 64, /*isSigned=*/true);
  auto s32 = IntType::get(ctx, 32, /*isSigned=*/true);
  auto voidTy = ::cir::VoidType::get(ctx);
  auto vptr = PointerType::get(ctx, voidTy);
  OpBuilder pre(forOp);
  Location loc = theGet.getLoc();
  Value baseInv = remat(baseIn, pre, loc, forOp);
  if (!baseInv)
    return declineLoop("inspector-executor(bucket)",
                       "remote base not loop-invariant");

  declareRuntimeFunc(forOp, "shmemx_ie_begin",
                     ::cir::FuncType::get({s64}, vptr));
  declareRuntimeFunc(forOp, "shmemx_ie_add",
                     ::cir::FuncType::get({vptr, s64, s64, s32}, voidTy));
  declareRuntimeFunc(forOp, "shmemx_ie_exchange",
                     ::cir::FuncType::get({vptr, vptr, s64}, voidTy));
  declareRuntimeFunc(forOp, "shmemx_ie_result",
                     ::cir::FuncType::get({vptr}, vptr));
  declareRuntimeFunc(forOp, "shmemx_ie_end",
                     ::cir::FuncType::get({vptr}, voidTy));
  auto toS64 = [&](OpBuilder &b, Location l, Value v) -> Value {
    if (v.getType() == s64)
      return v;
    return ::cir::CastOp::create(
        b, l, s64, ::cir::CastKindAttr::get(ctx, ::cir::CastKind::integral), v);
  };
  auto ptrToS64 = [&](OpBuilder &b, Location l, Value p) -> Value {
    return ::cir::CastOp::create(
        b, l, s64, ::cir::CastKindAttr::get(ctx, ::cir::CastKind::ptr_to_int),
        p);
  };

  Value one = ConstantOp::create(pre, loc, IntAttr::get(ivTy, 1));
  Value hi = LoadOp::create(pre, loc, info.hiAlloca);
  Value nonEmpty = CmpOp::create(pre, loc, boolTy,
                                 info.inclusive ? CmpOpKind::le : CmpOpKind::lt,
                                 info.lo, hi);
  Value countRaw = BinOp::create(pre, loc, ivTy, BinOpKind::Sub, hi, info.lo);
  if (info.inclusive)
    countRaw = BinOp::create(pre, loc, ivTy, BinOpKind::Add, countRaw, one);
  Value zero = ConstantOp::create(pre, loc, IntAttr::get(ivTy, 0));
  Value count = SelectOp::create(pre, loc, ivTy, nonEmpty, countRaw, zero);
  Value h = rtCall(pre, loc, "shmemx_ie_begin", vptr,
                   ValueRange{toS64(pre, loc, count)})
                .getResult();

  llvm::SmallVector<std::pair<Value, Value>> saved;
  for (Value slot : outerSlots)
    saved.push_back({slot, LoadOp::create(pre, loc, slot)});

  // INSPECTOR: the loop pruned to the address slice; the get records a request.
  IRMapping map;
  auto insp = cast<ForOp>(pre.clone(*forOp.getOperation(), map));
  auto clGet = cast<openshmem::GetOp>(map.lookup(theGet.getOperation()));
  llvm::SmallPtrSet<Operation *, 32> keepClone;
  for (Operation *op : sliceOrig)
    if (Operation *c = map.lookupOrNull(op))
      keepClone.insert(c);
  {
    OpBuilder gb(clGet);
    Location gl = clGet.getLoc();
    Value iv = LoadOp::create(gb, gl, info.ivAlloca);
    Value k =
        toS64(gb, gl, BinOp::create(gb, gl, ivTy, BinOpKind::Sub, iv, info.lo));
    Value off = BinOp::create(gb, gl, s64, BinOpKind::Sub,
                              ptrToS64(gb, gl, stripCasts(clGet.getSource())),
                              ptrToS64(gb, gl, baseInv));
    Value pe = stripCasts(clGet.getPe());
    if (pe.getType() != s32)
      pe = ::cir::CastOp::create(
          gb, gl, s32, ::cir::CastKindAttr::get(ctx, ::cir::CastKind::integral),
          pe);
    auto add =
        rtCall(gb, gl, "shmemx_ie_add", voidTy, ValueRange{h, k, off, pe});
    keepClone.insert(add.getOperation());
    for (Operation *p = add->getParentOp(); p && p != insp.getOperation();
         p = p->getParentOp())
      keepClone.insert(p);
    clGet.erase();
  }
  pruneToSlice(insp.getBody(), keepClone);

  // Collective exchange, then the executor reads the results.
  Value baseV = ::cir::CastOp::create(
      pre, loc, vptr, ::cir::CastKindAttr::get(ctx, ::cir::CastKind::bitcast),
      baseInv);
  Value esz = ConstantOp::create(
      pre, loc, IntAttr::get(s64, (cirElemTy.getWidth() + 7) / 8));
  rtCall(pre, loc, "shmemx_ie_exchange", voidTy, ValueRange{h, baseV, esz});
  Value resV =
      rtCall(pre, loc, "shmemx_ie_result", vptr, ValueRange{h}).getResult();
  Value res = ::cir::CastOp::create(
      pre, loc, cirPtrTy,
      ::cir::CastKindAttr::get(ctx, ::cir::CastKind::bitcast), resV);
  for (auto &[slot, val] : saved)
    StoreOp::create(pre, loc, val, slot);
  StoreOp::create(pre, loc, info.lo, info.ivAlloca);
  {
    OpBuilder gb(theGet);
    Location gl = theGet.getLoc();
    Value iv = LoadOp::create(gb, gl, info.ivAlloca);
    Value pos = BinOp::create(gb, gl, ivTy, BinOpKind::Sub, iv, info.lo);
    Value slotPtr = PtrStrideOp::create(gb, gl, cirPtrTy, res, pos);
    Value v = LoadOp::create(gb, gl, slotPtr);
    StoreOp::create(gb, gl, v, scalarAlloca);
  }
  theGet.erase();
  OpBuilder post(forOp);
  post.setInsertionPointAfter(forOp);
  rtCall(post, loc, "shmemx_ie_end", voidTy, ValueRange{h});
  return true;
}

//===----------------------------------------------------------------------===//
// Block coalescing: naive fixed-size-block halo (tmLQCD's xchange_field.c)
//===----------------------------------------------------------------------===//

// Match a block index n == C * iv (element stride C, offset 0): a multiply of
// the IV load by the compile-time constant C. Returns true on match.
bool isBlockIndex(Value idx, mlir::Region &body, Value ivAlloca, int64_t C) {
  idx = resolveScalar(idx, body, ivAlloca);
  auto mul = idx.getDefiningOp<BinOp>();
  if (!mul || mul.getKind() != BinOpKind::Mul)
    return false;
  auto isIv = [&](Value v) { return loadedFromAlloca(v) == ivAlloca; };
  if (isIv(mul.getLhs())) {
    auto k = cirConstantInt(mul.getRhs());
    return k && *k == C;
  }
  if (isIv(mul.getRhs())) {
    auto k = cirConstantInt(mul.getLhs());
    return k && *k == C;
  }
  return false;
}

// Coalesce a counted loop whose body is a single unconditional openshmem get/
// put of a fixed-size CONTIGUOUS block — nelems == C (compile-time constant),
// both the remote and local address == base + C*iv (so consecutive iterations
// touch consecutive, non-overlapping C-element blocks), PE loop-invariant —
// into ONE bulk transfer of count*C elements hoisted before the loop. This is
// the naive fixed-size-block halo of tmLQCD's xchange_field.c (one spinor / one
// lattice row per put) in its contiguous-source form.
bool coalesceBlockLoop(ForOp forOp) {
  auto infoOpt = analyzeLoop(forOp);
  if (!infoOpt)
    return false;
  LoopInfo info = *infoOpt;
  mlir::Region &body = forOp.getBody();

  // exactly one unconditional get/put directly in this loop (not a nested loop)
  llvm::SmallVector<Operation *> ops;
  body.walk([&](Operation *op) {
    if (!isa<openshmem::GetOp, openshmem::PutOp>(op))
      return;
    for (Operation *p = op->getParentOp(); p && p != forOp.getOperation();
         p = p->getParentOp())
      if (isa<ForOp>(p))
        return;
    if (isUnconditional(op, forOp))
      ops.push_back(op);
  });
  if (ops.size() != 1)
    return false;
  Operation *op = ops.front();
  // Legality: this must be the ONLY remote access in the loop (conditional and
  // nested ones counted too), nothing in the loop may synchronize, and neither
  // the remote block nor the local block may be written by a plain store or
  // call (hoisting a get / sinking a put reorders it against those writes).
  {
    int all = 0;
    body.walk([&](Operation *o) {
      if (isa<openshmem::GetOp, openshmem::PutOp>(o))
        ++all;
    });
    if (all != 1)
      return declineLoop("block-coalesce",
                         "more than one remote access in loop");
    if (!loopIsSyncFree(forOp, true, true, "block-coalesce"))
      return false;
    Value r = isa<openshmem::GetOp>(op) ? cast<openshmem::GetOp>(op).getSource()
                                        : cast<openshmem::PutOp>(op).getDest();
    Value l = isa<openshmem::GetOp>(op)
                  ? cast<openshmem::GetOp>(op).getDest()
                  : cast<openshmem::PutOp>(op).getSource();
    bool isGet = isa<openshmem::GetOp>(op);
    Value rb = accessBase(r, body), lb = accessBase(l, body);
    if (mayAlias(lb, rb, body, /*bIsSymmetric=*/true))
      return declineLoop("block-coalesce", "source and target may overlap");
    auto touched = [&](Value base, bool reads, bool symmetric) {
      return regionTouches(body, base, reads, symmetric, /*skip=*/op);
    };
    if (touched(rb, false, true) || (!isGet && touched(rb, true, true)))
      return declineLoop("block-coalesce", "remote block accessed in loop");
    // A hoisted get overwrites blocks the loop may not have read yet.
    if (touched(lb, false, false) || (isGet && touched(lb, true, false)))
      return declineLoop("block-coalesce", "local block accessed in loop");
  }

  Dir dir;
  Value remote, local, pe, nelemsV;
  if (auto g = dyn_cast<openshmem::GetOp>(op)) {
    dir = Dir::Get;
    remote = g.getSource();
    local = g.getDest();
    pe = g.getPe();
    nelemsV = g.getNelems();
  } else {
    auto p = cast<openshmem::PutOp>(op);
    dir = Dir::Put;
    remote = p.getDest();
    local = p.getSource();
    pe = p.getPe();
    nelemsV = p.getNelems();
  }
  auto Copt = cirConstantInt(nelemsV);
  if (!Copt || *Copt < 1)
    return false;
  int64_t C = *Copt;

  auto sr = stripCasts(remote).getDefiningOp<PtrStrideOp>();
  auto sl = stripCasts(local).getDefiningOp<PtrStrideOp>();
  if (!sr || !sl)
    return false;
  auto cirPtrTy = dyn_cast<PointerType>(sr.getBase().getType());
  Type elemTy = cirPointeeAsBuiltin(sr.getBase(), op->getContext());
  if (!cirPtrTy || !elemTy)
    return false;
  // The remote (contiguous) side is required: consecutive C-blocks form one
  // contiguous region for a single bulk transfer. The local side may be
  // contiguous (direct collapse) or GATHERED (tmLQCD's g_field_z_ipt[k] index)
  // — in which case we gather the scattered blocks into a contiguous buffer
  // first.
  if (!isBlockIndex(sr.getStride(), body, info.ivAlloca, C))
    return false;
  bool localContig = isBlockIndex(sl.getStride(), body, info.ivAlloca, C);

  auto cirElemTy = dyn_cast<IntType>(cirPtrTy.getPointee());
  if (!localContig && (dir != Dir::Put || !cirElemTy))
    return false; // gathered path currently handles PUTs of an integer element
                  // type

  OpBuilder pre(forOp);
  Location loc = op->getLoc();
  Value baseR = remat(sr.getBase(), pre, loc, forOp);
  Value peV = remat(pe, pre, loc, forOp);
  Value baseL = localContig ? remat(sl.getBase(), pre, loc, forOp) : Value();
  if (!baseR || !peV || (localContig && !baseL))
    return false;

  // Trip count, then every size and offset in 64 bits: count * C can overflow
  // the loop counter's type. An empty loop transfers nothing.
  MLIRContext *ctx = forOp.getContext();
  auto s64 = IntType::get(ctx, 64, /*isSigned=*/true);
  auto toS64 = [&](OpBuilder &b, Value v) -> Value {
    if (v.getType() == s64)
      return v;
    return ::cir::CastOp::create(
        b, loc, s64, ::cir::CastKindAttr::get(ctx, ::cir::CastKind::integral),
        v);
  };
  auto k64 = [&](OpBuilder &b, int64_t v) -> Value {
    return ConstantOp::create(b, loc, IntAttr::get(s64, v));
  };
  auto bin = [&](OpBuilder &b, BinOpKind k, Value x, Value y) -> Value {
    return BinOp::create(b, loc, s64, k, x, y);
  };
  Value hi = LoadOp::create(pre, loc, info.hiAlloca);
  Value nonEmpty = CmpOp::create(pre, loc, BoolType::get(ctx),
                                 info.inclusive ? CmpOpKind::le : CmpOpKind::lt,
                                 info.lo, hi);
  Value lo64 = toS64(pre, info.lo);
  Value trips = bin(pre, BinOpKind::Sub, toS64(pre, hi), lo64);
  if (info.inclusive)
    trips = bin(pre, BinOpKind::Add, trips, k64(pre, 1));
  Value count = SelectOp::create(pre, loc, s64, nonEmpty, trips, k64(pre, 0));
  Value nAgg = bin(pre, BinOpKind::Mul, count, k64(pre, C));
  Value idxLo = bin(pre, BinOpKind::Mul, lo64, k64(pre, C));

  // One transfer of the whole region, skipped when the loop is empty.
  auto transfer = [&](OpBuilder &b, Value localBase, bool offsetLocal) {
    return IfOp::create(
        b, loc, nonEmpty, /*withElseRegion=*/false,
        [&](OpBuilder &tb, Location l) {
          Value startR = PtrStrideOp::create(tb, l, cirPtrTy, baseR, idxLo);
          Value startL = offsetLocal ? PtrStrideOp::create(tb, l, cirPtrTy,
                                                           localBase, idxLo)
                                           .getResult()
                                     : localBase;
          Value r = toSymMemRef(tb, l, startR, elemTy);
          Value loc = toSymMemRef(tb, l, startL, elemTy);
          Value n = toIndex(tb, l, nAgg), p = peToI32(tb, l, peV);
          if (dir == Dir::Get)
            openshmem::GetOp::create(tb, l, loc, r, n, p);
          else
            openshmem::PutOp::create(tb, l, r, loc, n, p);
          YieldOp::create(tb, l);
        });
  };

  if (localContig) {
    // Direct collapse: one bulk transfer, source region is also contiguous.
    transfer(pre, baseL, /*offsetLocal=*/true);
    op->erase();
    return true;
  }

  // GATHERED source (tmLQCD X/Y/Z): a contiguous local buffer holds count*C
  // elements; the existing loop is repurposed to gather each scattered C-block
  // into it (buf[remoteIdx - idxLo .. +C] = source-block), then ONE bulk put of
  // the whole buffer to the contiguous remote region runs after the loop. This
  // is exactly the pack-then-send the code's MPI path does by hand. The stack
  // is saved before the buffer is allocated, so the restore releases it.
  auto u8Ptr = PointerType::get(ctx, IntType::get(ctx, 8, /*isSigned=*/false));
  Value tok = StackSaveOp::create(pre, loc, u8Ptr);
  Value buf =
      AllocaOp::create(pre, loc, cirPtrTy, cirElemTy, "shmem_agg_buf",
                       pre.getI64IntegerAttr((cirElemTy.getWidth() + 7) / 8),
                       /*dynAllocSize=*/nAgg);

  // In-loop gather: at the put site, copy the C-element source block into the
  // buffer at position (remoteIdx - idxLo). C is a compile-time constant, so
  // unroll the copy (no inner loop needed).
  OpBuilder ib(op);
  Value bufPos = bin(ib, BinOpKind::Sub, toS64(ib, sr.getStride()), idxLo);
  for (int64_t j = 0; j < C; ++j) {
    Value jc = k64(ib, j);
    Value bufE = PtrStrideOp::create(ib, loc, cirPtrTy, buf,
                                     bin(ib, BinOpKind::Add, bufPos, jc));
    Value srcE = PtrStrideOp::create(ib, loc, cirPtrTy, sl, jc);
    Value v = LoadOp::create(ib, loc, srcE);
    StoreOp::create(ib, loc, v, bufE);
  }
  op->erase();

  OpBuilder post(forOp);
  post.setInsertionPointAfter(forOp);
  transfer(post, buf, /*offsetLocal=*/false);
  StackRestoreOp::create(post, loc, tok);
  return true;
}

// The loops the aggregation passes look at, innermost included. `array[i]` on a
// real array is a cir.get_element; rewrite it, in loops that communicate, to
// the equivalent decayed pointer plus cir.ptr_stride that pointer indexing
// produces, so the matchers need to know only one form.
static llvm::SmallVector<ForOp> collectLoops(mlir::ModuleOp module) {
  llvm::SmallVector<ForOp> loops;
  llvm::SetVector<GetElementOp> elements;
  module.walk([&](ForOp f) {
    loops.push_back(f);
    bool communicates = f.walk([](Operation *op) {
                           return isa<openshmem::GetOp, openshmem::PutOp>(op)
                                      ? WalkResult::interrupt()
                                      : WalkResult::advance();
                         }).wasInterrupted();
    if (communicates)
      f.walk([&](GetElementOp e) { elements.insert(e); });
  });
  for (GetElementOp e : elements) {
    OpBuilder b(e);
    Value first = ::cir::CastOp::create(
        b, e.getLoc(), e.getType(),
        ::cir::CastKindAttr::get(b.getContext(),
                                 ::cir::CastKind::array_to_ptrdecay),
        e.getBase());
    Value elem =
        PtrStrideOp::create(b, e.getLoc(), e.getType(), first, e.getIndex());
    e.replaceAllUsesWith(elem);
    e.erase();
  }
  return loops;
}

struct ScalarToBulkPass : public impl::ScalarToBulkBase<ScalarToBulkPass> {
  using impl::ScalarToBulkBase<ScalarToBulkPass>::ScalarToBulkBase;
  void runOnOperation() override {
    AssumeNoAliasScope noalias(assumeNoAlias);
    for (ForOp f : collectLoops(getOperation())) {
      if (coalesceBlockLoop(
              f)) // naive fixed-size-block halo → one bulk transfer
        continue;
      (void)vectorizeLoop(f, assumeIndependent, nonblockingGather,
                          proveIndependence, stackBracket);
    }
  }
};

struct InspectorExecutorPass
    : public impl::InspectorExecutorBase<InspectorExecutorPass> {
  using impl::InspectorExecutorBase<
      InspectorExecutorPass>::InspectorExecutorBase;
  void runOnOperation() override {
    AssumeNoAliasScope noalias(assumeNoAlias);
    for (ForOp f : collectLoops(getOperation()))
      if (bucket)
        (void)ieBucketGather(f, collective);
      else if (pack || !ieGather(f, maxMirrorBytes))
        (void)iePackGather(f);
  }
};

// ===== defer-updates: deferred, destination-bucketed commutative updates =====
//
// A non-fetching commutative update (*target = *target OP value at PE pe) whose
// target nobody reads until the epoch's closing quiet + barrier_all can be
// buffered per owner and applied by the owner inside that sync. See the pass
// description in Passes.td for the legality conditions.

struct DeferSite {
  ::cir::CallOp call;
  std::string rtName; // shmemx_defer_<op>
  Value base;         // base object of the target pointer
};

static bool isCirLoop(Operation *op) {
  StringRef n = op->getName().getStringRef();
  return n == "cir.for" || n == "cir.while" || n == "cir.do";
}

// An op with no observable effect: nothing in it calls, loads, stores,
// communicates or leaves (e.g. the empty `do { } while (0)` of a disabled
// macro). Such ops may sit between an epoch and its closing quiet.
static bool isInertOp(Operation *op) {
  bool inert = true;
  op->walk([&](Operation *o) {
    StringRef n = o->getName().getStringRef();
    if (isa<::cir::CallOp, LoadOp, StoreOp>(o) || n == "cir.return" ||
        n == "cir.goto" || n == "cir.label" || n == "cir.break" ||
        n == "cir.continue" ||
        (o->getDialect() && o->getDialect()->getNamespace() == "openshmem"))
      inert = false;
  });
  return inert;
}

// The epoch of an update: the innermost ancestor X such that a loop lies
// between X (inclusive) and the update, and X is followed (past inert ops) by
// openshmem.quiet and then openshmem.barrier_all. `quiet` receives the quiet.
static Operation *deferEpochOf(Operation *call, Operation *&quiet) {
  bool sawLoop = false;
  for (Operation *op = call->getParentOp(); op && !isa<::cir::FuncOp>(op);
       op = op->getParentOp()) {
    if (isCirLoop(op))
      sawLoop = true;
    Operation *q = op->getNextNode();
    while (q && !isa<openshmem::QuietOp>(q) && isInertOp(q))
      q = q->getNextNode();
    if (sawLoop && q && isa<openshmem::QuietOp>(q) && q->getNextNode() &&
        isa<openshmem::BarrierAllOp>(q->getNextNode())) {
      quiet = q;
      return op;
    }
  }
  return nullptr;
}

static bool declineEpoch(const char *why) {
  return declineLoop("defer-updates", why);
}

// Legality of deferring every site of one epoch X (see Passes.td).
static bool deferEpochLegal(Operation *X, mlir::Region &R,
                            llvm::ArrayRef<DeferSite> sites) {
  llvm::SmallPtrSet<Operation *, 8> siteOps;
  for (const DeferSite &s : sites) {
    if (!s.base)
      return declineEpoch("update target has no identifiable base object");
    siteOps.insert(const_cast<::cir::CallOp &>(s.call).getOperation());
  }
  // One operation per target object, so all deferred updates to it commute.
  for (const DeferSite &a : sites)
    for (const DeferSite &b : sites)
      if (a.rtName != b.rtName && mayAlias(a.base, b.base, R))
        return declineEpoch(
            "two different update operations may hit one object");
  auto touchesTarget = [&](Value ptr) {
    if (isDirectSlot(ptr))
      return false; // a stack slot is never a symmetric target
    Value b = accessBase(ptr, R);
    return llvm::any_of(sites, [&](const DeferSite &s) {
      return mayAlias(b, s.base, R, /*bIsSymmetric=*/true);
    });
  };
  const char *why = nullptr;
  X->walk([&](Operation *op) {
    if (why || siteOps.count(op))
      return;
    StringRef opn = op->getName().getStringRef();
    if (opn == "cir.return" || opn == "cir.goto" || opn == "cir.label") {
      why = "epoch contains return/goto";
      return;
    }
    if (opn == "cir.break" || opn == "cir.continue") {
      Operation *p = op->getParentOp();
      while (
          p && !isCirLoop(p) &&
          !(opn == "cir.break" && p->getName().getStringRef() == "cir.switch"))
        p = p->getParentOp();
      if (!p || !X->isProperAncestor(p))
        why = "break/continue leaves the epoch";
      return;
    }
    if (auto *d = op->getDialect(); d && d->getNamespace() == "openshmem") {
      if (opn != "openshmem.n_pes" && opn != "openshmem.my_pe")
        why = "epoch contains an OpenSHMEM op besides the updates";
      return;
    }
    if (auto c = dyn_cast<::cir::CallOp>(op)) {
      if (callMayCommunicate(c, 0)) {
        why = "epoch contains a call that may communicate or synchronize";
        return;
      }
    }
    llvm::SmallVector<Value> reads, writes;
    if (!memoryTouched(op, reads, writes))
      why = "the epoch may access an update target";
    else if (llvm::any_of(reads, touchesTarget))
      why = "the epoch may read an update target";
    else if (llvm::any_of(writes, touchesTarget))
      why = "the epoch may write an update target";
  });
  if (why)
    return declineEpoch(why);
  return true;
}

static void declareRuntimeFuncAt(Operation *at, StringRef name,
                                 ::cir::FuncType ty) {
  auto module = at->getParentOfType<mlir::ModuleOp>();
  if (SymbolTable::lookupSymbolIn(module, name))
    return;
  OpBuilder mb(module.getBodyRegion());
  mb.setInsertionPointToStart(module.getBody());
  auto f = ::cir::FuncOp::create(mb, at->getLoc(), name, ty);
  f->setAttr("extra_attrs",
             ::cir::ExtraFuncAttributesAttr::get(mb.getDictionaryAttr({})));
  SymbolTable::setSymbolVisibility(f, SymbolTable::Visibility::Private);
}

// ---- derived pair fusion
// ------------------------------------------------------- Two deferred updates
// A and B of one epoch become ONE record when (1) they run together (same
// iteration, nothing between them can exit, write memory or call), (2) they go
// to the same PE (structurally equal PE expressions), and (3) B's target index
// is A's target index shifted right by a constant: B = OR into baseB[idxA >> s]
// (the owner of a vertex marking its bit in a bitmap). The owner then applies A
// at baseA[i] and B at baseB[i >> s] from one record; B's value travels as a
// bit index (runtime falls back to two records if it is not one bit).

static bool is64Int(Type t) {
  auto it = dyn_cast<IntType>(t);
  return it && it.getWidth() == 64;
}

// Peel 64->64 integral casts and loads of single-store slots.
static Value peel64(Value v, mlir::Region &R) {
  for (unsigned i = 0; i < 24; ++i) {
    if (auto c = v.getDefiningOp<::cir::CastOp>()) {
      if (is64Int(c.getSrc().getType()) && is64Int(c.getType())) {
        v = c.getSrc();
        continue;
      }
      return v;
    }
    if (auto ld = v.getDefiningOp<LoadOp>()) {
      Value sv = storedOnceIn(ld, R);
      if (!sv)
        return v;
      v = sv;
      continue;
    }
    return v;
  }
  return v;
}

// target == &base[idx]: peel casts and single-store slots down to a ptr_stride.
static bool strideOf(Value t, mlir::Region &R, Value &base, Value &idx) {
  Value v = t;
  for (unsigned i = 0; i < 16; ++i) {
    v = stripCasts(v);
    if (auto ps = v.getDefiningOp<PtrStrideOp>()) {
      base = ps.getBase();
      idx = ps.getStride();
      return true;
    }
    if (auto ld = v.getDefiningOp<LoadOp>()) {
      Value sv = storedOnceIn(ld, R);
      if (!sv)
        return false;
      v = sv;
      continue;
    }
    return false;
  }
  return false;
}

// Every load in v's (resolved) expression tree reads a global or a stack slot
// defined outside `a` and `b`, so structural equality of two such trees means
// equal values (sameSource compares slots structurally, which would equate two
// distinct same-named slots of the two scopes).
static bool exprLoadsShared(Value v, mlir::Region &R, Operation *a,
                            Operation *b, unsigned depth = 0) {
  if (depth > 32)
    return false;
  v = resolveScalar(v, R, Value());
  Operation *d = v.getDefiningOp();
  if (!d)
    return true; // block argument: same on both sides
  if (auto ld = dyn_cast<LoadOp>(d)) {
    Value addr = stripCasts(ld.getAddr());
    if (auto al = addr.getDefiningOp<AllocaOp>())
      if (a->isAncestor(al) || b->isAncestor(al))
        return false;
  }
  for (Value o : d->getOperands())
    if (!exprLoadsShared(o, R, a, b, depth + 1))
      return false;
  return true;
}

// idxB == idxA >> s (unsigned): returns s.
static std::optional<int> derivedShift(Value idxA, Value idxB,
                                       mlir::Region &R) {
  Value a = peel64(idxA, R), b = peel64(idxB, R);
  if (!is64Int(a.getType()) || !is64Int(b.getType()))
    return std::nullopt;
  int s = 0;
  for (unsigned i = 0; i < 8; ++i) {
    b = peel64(b, R);
    if (auto bo = b.getDefiningOp<BinOp>()) {
      auto ty = dyn_cast<IntType>(bo.getType());
      auto k = constIntOf(bo.getRhs(), R, Value());
      if (ty && !ty.isSigned() && bo.getKind() == BinOpKind::Div && k &&
          *k > 1 && (*k & (*k - 1)) == 0) {
        s += llvm::Log2_64(*k);
        b = bo.getLhs();
        continue;
      }
    }
    if (auto sh = b.getDefiningOp<::cir::ShiftOp>()) {
      auto ty = dyn_cast<IntType>(sh.getType());
      auto k = constIntOf(sh.getAmount(), R, Value());
      if (ty && !ty.isSigned() && !sh.getIsShiftleft() && k && *k > 0) {
        s += *k;
        b = sh.getValue();
        continue;
      }
    }
    break;
  }
  b = peel64(b, R);
  if (s <= 0 || s > 63 || !is64Int(b.getType()) ||
      !sameSource(a, b, R, Value()))
    return std::nullopt;
  return s;
}

// The ancestor of `op` that sits directly in `block`, if every op between them
// is a cir.scope (so `op` runs exactly when that ancestor does).
static Operation *scopeChainTo(Operation *op, Block *block) {
  Operation *cur = op;
  while (cur && cur->getBlock() != block) {
    Operation *p = cur->getParentOp();
    if (!p || p->getName().getStringRef() != "cir.scope")
      return nullptr;
    cur = p;
  }
  return cur;
}

// Nothing in `op` exits, calls, or stores to memory other than stack slots
// declared inside `a` or `b`.
static bool quietBetween(Operation *op, Operation *a, Operation *b,
                         Operation *skipA, Operation *skipB) {
  bool ok = true;
  op->walk([&](Operation *o) {
    if (!ok || o == skipA || o == skipB)
      return;
    StringRef n = o->getName().getStringRef();
    if (n == "cir.return" || n == "cir.goto" || n == "cir.label" ||
        n == "cir.break" || n == "cir.continue" || isa<::cir::CallOp>(o) ||
        (o->getDialect() && o->getDialect()->getNamespace() == "openshmem"))
      ok = false;
    if (auto st = dyn_cast<StoreOp>(o)) {
      auto al = stripCasts(st.getAddr()).getDefiningOp<AllocaOp>();
      if (!al || !(a->isAncestor(al) || b->isAncestor(al)))
        ok = false;
    }
  });
  return ok;
}

struct DeferPair {
  unsigned a, b; // indices into the epoch's sites
  int shift;
  Value baseA, baseB; // loop-invariant base loads (inside the epoch)
};

// Can sites A (earlier) and B be fused?
static std::optional<DeferPair> matchPair(Operation *X, mlir::Region &R,
                                          llvm::ArrayRef<DeferSite> sites,
                                          unsigned ia, unsigned ib) {
  const DeferSite &A = sites[ia], &B = sites[ib];
  if (B.rtName != "shmemx_defer_or_u64")
    return std::nullopt;
  auto ca = const_cast<::cir::CallOp &>(A.call),
       cb = const_cast<::cir::CallOp &>(B.call);
  // (1) co-execution: lowest common block, scope-only chains, quiet in between
  Block *blk = nullptr;
  for (Operation *p = ca.getOperation(); p && p != X; p = p->getParentOp())
    if (p->getBlock() && p->getBlock()->getParentOp()->isAncestor(cb)) {
      blk = p->getBlock();
      break;
    }
  if (!blk)
    return std::nullopt;
  Operation *a = scopeChainTo(ca, blk), *b = scopeChainTo(cb, blk);
  if (!a || !b || a == b || !a->isBeforeInBlock(b))
    return std::nullopt;
  for (Operation *o = a; o; o = o->getNextNode()) {
    if (!quietBetween(o, a, b, ca, cb))
      return std::nullopt;
    if (o == b)
      break;
  }
  // (2) same PE
  Value pa = ca.getArgOperands()[2], pb = cb.getArgOperands()[2];
  if (!sameSource(pa, pb, R, Value()) || !exprLoadsShared(pa, R, a, b) ||
      !exprLoadsShared(pb, R, a, b))
    return std::nullopt;
  // (3) B's index = A's index >> s, both bases loop-invariant loads of slots
  Value baseA, idxA, baseB, idxB;
  if (!strideOf(ca.getArgOperands()[0], R, baseA, idxA) ||
      !strideOf(cb.getArgOperands()[0], R, baseB, idxB))
    return std::nullopt;
  if (!exprLoadsShared(idxA, R, a, b) || !exprLoadsShared(idxB, R, a, b))
    return std::nullopt;
  auto s = derivedShift(idxA, idxB, R);
  if (!s)
    return std::nullopt;
  for (Value base : {baseA, baseB}) {
    auto ld = base.getDefiningOp<LoadOp>();
    if (!ld)
      return std::nullopt;
    Operation *slot = stripCasts(ld.getAddr()).getDefiningOp();
    if (!slot || X->isAncestor(slot) ||
        !(isa<AllocaOp>(slot) ||
          slot->getName().getStringRef() == "cir.get_global"))
      return std::nullopt;
    bool stored = false;
    X->walk([&](StoreOp st) {
      if (stripCasts(st.getAddr()) == stripCasts(ld.getAddr()))
        stored = true;
    });
    if (stored)
      return std::nullopt;
  }
  return DeferPair{ia, ib, *s, baseA, baseB};
}

static int deferOpCode(StringRef rtName) {
  return llvm::StringSwitch<int>(rtName)
      .Case("shmemx_defer_min_i64", 0)
      .Case("shmemx_defer_max_i64", 1)
      .Case("shmemx_defer_or_u64", 2)
      .Case("shmemx_defer_and_u64", 3)
      .Case("shmemx_defer_xor_u64", 4)
      .Default(5);
}

// Nothing in `op` touches anything but stack slots: only allocas, loads/stores
// of slots, constants, casts, arithmetic, and scopes. Such code is invisible to
// every other PE.
static bool stackOnly(Operation *op) {
  bool ok = true;
  op->walk([&](Operation *o) {
    StringRef n = o->getName().getStringRef();
    if (auto ld = dyn_cast<LoadOp>(o)) {
      if (!stripCasts(ld.getAddr()).getDefiningOp<AllocaOp>())
        ok = false;
      return;
    }
    if (auto st = dyn_cast<StoreOp>(o)) {
      if (!stripCasts(st.getAddr()).getDefiningOp<AllocaOp>())
        ok = false;
      return;
    }
    if (!(n == "cir.alloca" || n == "cir.const" || n == "cir.cast" ||
          n == "cir.binop" || n == "cir.unary" || n == "cir.cmp" ||
          n == "cir.scope" || n == "cir.yield" || n == "cir.ptr_stride"))
      ok = false;
  });
  return ok;
}

// A barrier_all whose block, going back, reaches another barrier_all through
// stack-only code is redundant IF every PE runs the two together: they have all
// met at the earlier barrier, and nothing since then is observable by another
// PE. (E.g. Graph500 swaps two local pointers between pairs of barriers.) If
// some PE runs a different sequence of barriers, dropping one here unbalances
// them, so this needs the elide-aligned-barriers assertion.
static unsigned elideRedundantBarriers(mlir::ModuleOp module) {
  llvm::SmallVector<Operation *> dead;
  module.walk([&](openshmem::BarrierAllOp bar) {
    for (Operation *p = bar->getPrevNode(); p; p = p->getPrevNode()) {
      if (isa<openshmem::BarrierAllOp>(p)) {
        dead.push_back(bar);
        return;
      }
      if (!stackOnly(p))
        return;
    }
  });
  for (Operation *b : dead)
    b->erase();
  return dead.size();
}

static unsigned deferUpdates(mlir::ModuleOp module, StringRef spec,
                             bool aligned, bool fusePairs, bool elideSync) {
  // callee name -> runtime entry point
  llvm::StringMap<std::string> table;
  llvm::SmallVector<StringRef> entries;
  spec.split(entries, ',', -1, false);
  for (StringRef e : entries) {
    auto [name, op] = e.trim().split('=');
    if (op == "min_i64" || op == "max_i64" || op == "or_u64" ||
        op == "and_u64" || op == "xor_u64" || op == "add_i64")
      table[name.trim()] = ("shmemx_defer_" + op).str();
  }
  llvm::MapVector<Operation *, llvm::SmallVector<DeferSite>> epochs;
  llvm::DenseMap<Operation *, Operation *>
      closing; // epoch -> its closing quiet
  module.walk([&](::cir::CallOp call) {
    auto callee = call.getCallee();
    if (!callee || !table.count(*callee))
      return;
    // void f(T *target, T value, int pe) with a 64-bit T
    if (call.getNumResults() != 0 || call.getArgOperands().size() != 3)
      return;
    auto args = call.getArgOperands();
    auto pty = dyn_cast<PointerType>(args[0].getType());
    auto vty = dyn_cast<::cir::IntType>(args[1].getType());
    auto ety = dyn_cast<::cir::IntType>(args[2].getType());
    if (!pty || !vty || vty.getWidth() != 64 || pty.getPointee() != vty ||
        !ety || ety.getWidth() != 32) {
      (void)declineEpoch(
          "update call does not have the void(T*, T, int) shape");
      return;
    }
    Operation *quiet = nullptr;
    Operation *X = deferEpochOf(call, quiet);
    if (!X) {
      (void)declineEpoch(
          "update is not in a loop inside a quiet+barrier_all epoch");
      return;
    }
    mlir::Region *R = nullptr;
    for (mlir::Region &r : X->getRegions())
      if (r.isAncestor(call->getParentRegion()))
        R = &r;
    epochs[X].push_back({call, table[*callee], accessBase(args[0], *R)});
    closing[X] = quiet;
  });
  if (!aligned) {
    if (!epochs.empty())
      (void)declineEpoch("aligned-epochs not asserted");
    return 0;
  }
  unsigned n = 0;
  for (auto &[X, sites] : epochs) {
    mlir::Region *R = nullptr;
    for (mlir::Region &r : X->getRegions())
      if (r.isAncestor(sites[0].call->getParentRegion()))
        R = &r;
    bool oneRegion = llvm::all_of(sites, [&](const DeferSite &s) {
      return R->isAncestor(
          const_cast<::cir::CallOp &>(s.call)->getParentRegion());
    });
    if (!oneRegion) {
      (void)declineEpoch("updates in different regions of the epoch");
      continue;
    }
    if (!deferEpochLegal(X, *R, sites))
      continue;
    MLIRContext *ctx = module.getContext();
    auto voidTy = ::cir::VoidType::get(ctx);
    auto unitFn = ::cir::FuncType::get({}, voidTy);
    declareRuntimeFuncAt(X, "shmemx_defer_begin", unitFn);
    declareRuntimeFuncAt(X, "shmemx_defer_flush", unitFn);
    // Derived pairs (greedy, in program order; at most 2 per epoch: the runtime
    // has 2 pair sites).
    llvm::SmallVector<DeferPair> pairs;
    llvm::SmallVector<bool> paired(sites.size(), false);
    for (unsigned i = 0; fusePairs && i < sites.size(); ++i)
      for (unsigned j = i + 1;
           j < sites.size() && !paired[i] && pairs.size() < 2; ++j)
        if (!paired[j])
          if (auto pr = matchPair(X, *R, sites, i, j)) {
            pairs.push_back(*pr);
            paired[i] = paired[j] = true;
          }
    OpBuilder pre(X);
    rtCall(pre, X->getLoc(), "shmemx_defer_begin", voidTy, ValueRange{});
    auto s32 = IntType::get(ctx, 32, true);
    auto func = X->getParentOfType<::cir::FuncOp>();
    for (unsigned k = 0; k < pairs.size(); ++k) {
      DeferPair &pr = pairs[k];
      ::cir::CallOp ca = sites[pr.a].call, cb = sites[pr.b].call;
      Location loc = cb.getLoc();
      auto aArgs = ca.getArgOperands(), bArgs = cb.getArgOperands();
      Type tAty = aArgs[0].getType(), vAty = aArgs[1].getType();
      bool signedA = cast<IntType>(vAty).isSigned();
      std::string sfx = signedA ? "i64" : "u64";
      // register the pair site before the epoch: bases are loop-invariant slot
      // loads
      std::string reg = "shmemx_defer_pair_site_" + sfx;
      declareRuntimeFuncAt(
          X, reg,
          ::cir::FuncType::get(
              {s32, pr.baseA.getType(), pr.baseB.getType(), s32, s32}, voidTy));
      auto la = pr.baseA.getDefiningOp<LoadOp>(),
           lb = pr.baseB.getDefiningOp<LoadOp>();
      Value bA = LoadOp::create(pre, loc, la.getAddr()),
            bB = LoadOp::create(pre, loc, lb.getAddr());
      rtCall(
          pre, loc, reg, voidTy,
          ValueRange{ConstantOp::create(pre, loc, IntAttr::get(s32, k)), bA, bB,
                     ConstantOp::create(pre, loc, IntAttr::get(s32, pr.shift)),
                     ConstantOp::create(
                         pre, loc,
                         IntAttr::get(s32, deferOpCode(sites[pr.a].rtName)))});
      // carry A's target and value to B through two fresh stack slots
      OpBuilder eb(&func.getBody().front(), func.getBody().front().begin());
      Value tSlot =
          AllocaOp::create(eb, loc, PointerType::get(ctx, tAty), tAty,
                           "shmem_defer_pair_t", eb.getI64IntegerAttr(8));
      Value vSlot =
          AllocaOp::create(eb, loc, PointerType::get(ctx, vAty), vAty,
                           "shmem_defer_pair_v", eb.getI64IntegerAttr(8));
      OpBuilder ab(ca);
      StoreOp::create(ab, loc, aArgs[0], tSlot);
      StoreOp::create(ab, loc, aArgs[1], vSlot);
      std::string push = "shmemx_defer_pair_" + sfx;
      declareRuntimeFuncAt(
          X, push,
          ::cir::FuncType::get({s32, tAty, vAty, bArgs[0].getType(),
                                bArgs[1].getType(), bArgs[2].getType()},
                               voidTy));
      OpBuilder bb(cb);
      rtCall(bb, loc, push, voidTy,
             ValueRange{ConstantOp::create(bb, loc, IntAttr::get(s32, k)),
                        LoadOp::create(bb, loc, tSlot),
                        LoadOp::create(bb, loc, vSlot), bArgs[0], bArgs[1],
                        bArgs[2]});
      ca.erase();
      cb.erase();
      n += 2;
    }
    for (unsigned i = 0; i < sites.size(); ++i) {
      if (paired[i])
        continue;
      DeferSite &s = sites[i];
      auto args = s.call.getArgOperands();
      declareRuntimeFuncAt(
          X, s.rtName,
          ::cir::FuncType::get(
              {args[0].getType(), args[1].getType(), args[2].getType()},
              voidTy));
      OpBuilder b(s.call);
      rtCall(b, s.call.getLoc(), s.rtName, voidTy,
             ValueRange{args[0], args[1], args[2]});
      s.call.erase();
      ++n;
    }
    OpBuilder post(closing[X]); // before the closing openshmem.quiet
    rtCall(post, X->getLoc(), "shmemx_defer_flush", voidTy, ValueRange{});
    // The flush ends with shmem_quiet + shmem_barrier_all on every PE, so the
    // epoch's own closing quiet + barrier_all, immediately after it, are
    // redundant: drop them.
    if (elideSync) {
      Operation *q = closing[X], *bar = q->getNextNode();
      bar->erase();
      q->erase();
    }
  }
  return n;
}

struct DeferUpdatesPass : public impl::DeferUpdatesBase<DeferUpdatesPass> {
  using impl::DeferUpdatesBase<DeferUpdatesPass>::DeferUpdatesBase;
  void runOnOperation() override {
    AssumeNoAliasScope noalias(assumeNoAlias);
    if (deferUpdates(getOperation(), updates, alignedEpochs, fusePairs,
                     elideSync) &&
        elideAlignedBarriers)
      (void)elideRedundantBarriers(getOperation());
  }
};

} // namespace

std::unique_ptr<Pass> createScalarToBulkPass() {
  return std::make_unique<ScalarToBulkPass>();
}

std::unique_ptr<Pass> createInspectorExecutorPass() {
  return std::make_unique<InspectorExecutorPass>();
}

std::unique_ptr<Pass> createDeferUpdatesPass() {
  return std::make_unique<DeferUpdatesPass>();
}

} // namespace cir
} // namespace openshmem
} // namespace mlir
