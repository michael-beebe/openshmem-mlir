// OpenSHMEM GPU auxiliary draft v0.2, sections 13 and 16.
include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEMBase.td"

def ShmemgPtr : Type<CPred<"$_self == ::mlir::LLVM::LLVMPointerType::get($_self.getContext())">,
                     "generic LLVM pointer", "::mlir::LLVM::LLVMPointerType">;
def ShmemgScalar : AnyTypeOf<[I8, I16, I32, I64, F32, F64]>;

// Keep the C type name: e.g. long, int64 and ptrdiff have identical IR types.
// Unknown effects are intentional, including on queries and synchronization.
class ShmemgOp<string name, dag args, dag results_ = (outs),
               string family = "None", bit ctx = 0, bit groups = 0,
               bit host = 0> : OpenSHMEM_Op<"shmemg." # name> {
  let arguments = !con(!if(ctx, (ins Optional<ShmemgPtr>:$ctx), (ins)), args,
                       !if(!eq(family, "None"), (ins), (ins StrAttr:$kind)),
                       !if(groups, (ins OptionalAttr<StrAttr>:$scope), (ins)));
  let results = results_;
  // With zero operands, functional-type parses but never resolves extra inputs.
  let assemblyFormat = !if(!and(!not(ctx), !empty(args)),
      "`(` `)` attr-dict `:` `(` `)` `->` type(results)",
      "`(` operands `)` attr-dict `:` functional-type(operands, results)");
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    static constexpr bool isHost = }] # host # [{;
    static constexpr unsigned requiredOperands = }] # !size(args) # [{;
  }];
  let extraClassDefinition = [{
    ::mlir::LogicalResult $cppClass::verify() {
      return verifyShmemg(getOperation(), isHost, Family::}] # family # ", " # groups # [{);
    }
  }];
}

def ShmemgMallocOp : ShmemgOp<"malloc", (ins I64:$size), (outs ShmemgPtr), host=1>;
def ShmemgCallocOp : ShmemgOp<"calloc", (ins I64:$count, I64:$size), (outs ShmemgPtr), host=1>;
def ShmemgAlignOp : ShmemgOp<"align", (ins I64:$alignment, I64:$size), (outs ShmemgPtr), host=1>;
def ShmemgFreeOp : ShmemgOp<"free", (ins ShmemgPtr:$ptr), host=1>;

def ShmemgMyPeOp : ShmemgOp<"my_pe", (ins), (outs I32)>;
def ShmemgNPesOp : ShmemgOp<"n_pes", (ins), (outs I32)>;
def ShmemgPtrOp : ShmemgOp<"ptr", (ins ShmemgPtr:$dest, I32:$pe), (outs ShmemgPtr)>;

class Transfer<string name, dag signal = (ins)> : ShmemgOp<name,
    !con((ins ShmemgPtr:$dest, ShmemgPtr:$source, I64:$bytes), signal,
         (ins I32:$pe)), ctx=1, groups=1>;
def ShmemgPutmemOp : Transfer<"putmem">;
def ShmemgGetmemOp : Transfer<"getmem">;
def ShmemgPutmemNbiOp : Transfer<"putmem_nbi">;
def ShmemgGetmemNbiOp : Transfer<"getmem_nbi">;
class SignalTransfer<string name> : Transfer<name,
    (ins ShmemgPtr:$signalAddr, I64:$signal, I32:$signalOp)>;
def ShmemgPutmemSignalOp : SignalTransfer<"putmem_signal">;
def ShmemgPutmemSignalNbiOp : SignalTransfer<"putmem_signal_nbi">;
def ShmemgSignalFetchOp : ShmemgOp<"signal_fetch", (ins ShmemgPtr:$addr), (outs I64)>;

def ShmemgPOp : ShmemgOp<"p", (ins ShmemgPtr:$dest, ShmemgScalar:$value, I32:$pe),
                         family="RMA", ctx=1>;
def ShmemgGOp : ShmemgOp<"g", (ins ShmemgPtr:$source, I32:$pe),
                         (outs ShmemgScalar), "RMA", ctx=1>;

class Atomic<string name, dag values, string family = "Standard",
             bit fetching = 0, bit nbi = 0> : ShmemgOp<"atomic_" # name,
    !con(!if(nbi, (ins ShmemgPtr:$fetch), (ins)), (ins ShmemgPtr:$dest),
         values, (ins I32:$pe)),
    !if(fetching, (outs ShmemgScalar), (outs)), family, ctx=1>;

multiclass Fetching<string name, dag values, string family = "Standard"> {
  def Op : Atomic<name, values, family, fetching=1>;
  def NbiOp : Atomic<name # "_nbi", values, family, nbi=1>;
}
multiclass Update<string name> {
  def Op : Atomic<name, (ins ShmemgScalar:$value)>;
  defm Fetch : Fetching<"fetch_" # name, (ins ShmemgScalar:$value)>;
}
defm ShmemgAtomicAdd : Update<"add">;
defm ShmemgAtomicAnd : Update<"and">;
defm ShmemgAtomicOr : Update<"or">;
defm ShmemgAtomicXor : Update<"xor">;
def ShmemgAtomicIncOp : Atomic<"inc", (ins)>;
defm ShmemgAtomicFetchInc : Fetching<"fetch_inc", (ins)>;
defm ShmemgAtomicCompareSwap : Fetching<"compare_swap",
    (ins ShmemgScalar:$cond, ShmemgScalar:$value)>;
def ShmemgAtomicSetOp : Atomic<"set", (ins ShmemgScalar:$value), "Extended">;
defm ShmemgAtomicFetch : Fetching<"fetch", (ins), "Extended">;
defm ShmemgAtomicSwap : Fetching<"swap", (ins ShmemgScalar:$value), "Extended">;

class Poll<string name, dag result> : ShmemgOp<name,
    (ins ShmemgPtr:$ivar, I32:$cmp, ShmemgScalar:$value), result, "P2P", groups=1>;
def ShmemgWaitUntilOp : Poll<"wait_until", (outs)>;
def ShmemgTestOp : Poll<"test", (outs I32)>;
def ShmemgSignalWaitUntilOp : ShmemgOp<"signal_wait_until",
    (ins ShmemgPtr:$addr, I32:$cmp, I64:$value), (outs I64), groups=1>;
def ShmemgFenceOp : ShmemgOp<"fence", (ins), ctx=1, groups=1>;
def ShmemgQuietOp : ShmemgOp<"quiet", (ins), ctx=1, groups=1>;
def ShmemgSyncAllOp : ShmemgOp<"sync_all", (ins), (outs I32), groups=1>;
def ShmemgTeamSyncOp : ShmemgOp<"team_sync", (ins ShmemgPtr:$team), (outs I32), groups=1>;
