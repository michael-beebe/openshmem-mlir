# Recognizing OpenSHMEM calls in ClangIR

The prototype extends [shmem-mlir-opt](../tools/shmem-mlir-opt/shmem-mlir-opt.cpp)
to represent OpenSHMEM calls explicitly in MLIR without changing the C
program's behavior. Recognize direct host calls in ClangIR (CIR), keep
their C types through conversion and emit the same runtime calls. This is
a proposal, not a claim that the typed examples work today. No optimization,
new runtime, GPU changes or full API coverage.

[Pipeline](#pipeline) | [Recognition](#recognition) | [Representation](#representation) |
[Control flow](#control-flow) | [Examples](#examples) | [Validation](#validation) |
[Implementation](#implementation)

## Pipeline

Keep the existing pass order. Numbers match the artifacts produced by
[test_end_to_end.sh](../scripts/test_end_to_end.sh).

```text
C + shmem.h
  1  -fclangir -emit-cir          -> CIR calls and declarations
  2  --convert-cir-to-openshmem   -> CIR + OpenSHMEM ops  (recognition)
  3  --cir-to-llvm                -> LLVM dialect + OpenSHMEM ops
  4  --convert-openshmem-to-llvm  -> LLVM dialect calls + temporary casts
  5  --reconcile-unrealized-casts -> LLVM dialect
  6  --mlir-to-llvmir             -> LLVM IR
  7-9  llc and oshcc              -> executable linked to existing runtime
```

**Why stage 2?** `cir.call` and its declaration expose signed integers and
typed pointers after header expansion. That lets us reject a declaration
of `shmem_uint_max_reduce` with `int *` buffers. Importing ordinary
Clang LLVM IR and matching `llvm.call` instead avoids ClangIR and mixed CIR
types. The two max symbols still distinguish the operations, but opaque
pointers and signless integers no longer establish the source signature.
Stage 3 here lowers surrounding code; it is not a second recognizer.

Reconsider LLVM dialect recognition if a required header or control-flow
construct cannot lower on the pinned CIR revision, or mixed operations
require maintaining a Clang fork. First demonstrate that ordinary Clang
preserves the required symbols, calling conventions and uses through import,
and run the same negative and two-PE cases. If a source check becomes
impossible, require independent declaration evidence or narrow the contract
explicitly. Do not silently switch paths.

## Recognition

**Today.** The [module pass](../cir/lib/Passes.cpp) makes `cir.call`
dynamically illegal using a name map plus substring and suffix tests.
The [registered patterns](../cir/lib/Rewriters/RewriteOpenSHMEMCalls.cpp)
match narrower spellings. A typed name can therefore require a rewrite
that no pattern implements. The separate `--openshmem-recognition` pass
walks `func.call`, not `cir.call`; it is not a prerequisite.

**Proposed.** Define one Clang-independent table keyed by exact external
symbol, with operation, element kind, ordered argument roles and result.
Share it with lowering, which reuses the key as the runtime name.
Keep CIR type inspection in `cir/`.
Require a unique reverse mapping from operation and kind. Use the same
lookup for preflight, dynamic legality and pattern dispatch:

1. Resolve the direct callee in its symbol table. Match the emitted name,
   not the C macro: `shmem_put` expanding to `shmem_int_put` takes the
   typed path. Strip typedef sugar, not symbol prefixes. Do not follow
   aliases, profiling names, wrappers or function pointers. Leave those,
   local definitions and unrelated or unsupported calls legal and intact.
   Keep exact existing non-prototype rewrites, including literal generic
   calls, on their own path; no substring fallback.
2. For a selected external symbol require a resolved, nonvariadic C
   declaration. Compare declaration, actual operands and results against
   the [signature](#representation), including address spaces and ABI
   attributes. Reject missing or conflicting declarations, wrong arity,
   unsupported calling conventions and mismatched types before indexing
   operands. Report the call location, symbol, expected and actual types
   and a note at the declaration when available.
3. Make validated calls illegal until replaced in place. Leave other CIR
   operations legal. Run partial conversion; on failure signal pass failure
   **and return** before cleanup. Check no selected calls remain.
   A fixture expecting a typed call must also prove it
   existed at stage 1; an unrecognized header alias is not a successful test.

### Declaration lifetime

Today cleanup erases private bodyless matches without checking symbol uses.
Instead retain selected declarations through stage 3 so ClangIR lowers the
prototype, including any address-taken uses. Never erase definitions or
declarations still referenced by aliases, globals or untouched calls. If
cleanup is necessary, limit it to replaced declarations with proven empty
symbol use lists; unknown use information means keep.

At stage 4 look up the symbol in the module before inserting anything.
The current [helper](../lib/Conversion/OpenSHMEMToLLVM/OpenSHMEMConversionUtils.cpp)
reuses an LLVM function by name without checking its type. Require a
compatible external declaration, including linkage, calling convention,
parameter and return attributes, or diagnose the conflict. Reject a
non-function or unexpected definition. If absent, create one declaration
from the validated ABI and reuse it across functions. Never rename around
a collision. Preserve call-site ABI attributes or reject unsupported ones
at stage 2.

## Representation

**Existing constraints.** [Setup ODS](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMSetup.td)
allows `AnyType` for `my_pe` and `n_pes`. The [CIR rewriter](../cir/lib/Rewriters/RewriteSetup.cpp)
copies the call result type, so [stage 3](../examples/3.hello_shmem.partial-llvm.mlir)
still shows signed CIR results bridged to `i32`. [Stage 4](../lib/Conversion/OpenSHMEMToLLVM/SetupOpsToLLVM.cpp)
emits `i32` calls. The table below proposes `i32` **at stage 2** for
these queries, bridging back to existing CIR users without narrowing
the ODS constraint for other producers.

[Barrier recognition](../cir/lib/Rewriters/RewriteSync.cpp)
and [lowering](../lib/Conversion/OpenSHMEMToLLVM/SyncOpsToLLVM.cpp) already
agree on `shmem_barrier_all`. The data operations need more than new names:

- [RMA rewriting](../cir/lib/Rewriters/RewriteRMA.cpp) casts both pointers
  to symmetric dynamic `i8` memrefs. [RMA ODS](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMRMAOps.td)
  requires symmetry only for put destination or get source.
  [RMA lowering](../lib/Conversion/OpenSHMEMToLLVM/RMAOpsToLLVM.cpp)
  selects sized names from that operand's element width: `i8` selects
  `shmem_put8`, not `shmem_int_put`. Changing the width alone still
  produces `shmem_put32` on a 32-bit `int` target.
- [Max rewriting](../cir/lib/Rewriters/RewriteCollectives.cpp) matches
  `shmem_max_reduce` and forwards the operands. [Collective ODS](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMCollectives.td)
  expects `openshmem.maxreduce` with `!openshmem.team`, two symmetric
  memrefs, `index` and an `i32` result, not raw CIR values.
  [Collective lowering](../lib/Conversion/OpenSHMEMToLLVM/CollectiveOpsToLLVM.cpp)
  calls `shmem_max_reduce`, not either typed symbol.

**Proposed host operations.** Add `c_put`, `c_get` and `c_max_reduce` in
the RMA and collective ODS files included by [OpenSHMEMOps.td](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMOps.td).
Use LLVM pointer operands and a required, verified string `kind`, following
the [dialect precedent](../include/mlir/Dialect/OpenSHMEM/IR/ShmemgOps.td)
without depending on GPU operations. Leave existing memref syntax and
lowering unchanged. All operations below have the `openshmem.` prefix.
The first column is both the input symbol and the exact output callee.

| C symbol | Operation and kind | Ordered operands -> result |
| --- | --- | --- |
| `shmem_init` | `init` | `() -> void` |
| `shmem_my_pe` | `my_pe` | `() -> i32` |
| `shmem_n_pes` | `n_pes` | `() -> i32` |
| `shmem_barrier_all` | `barrier_all` | `() -> void` |
| `shmem_finalize` | `finalize` | `() -> void` |
| `shmem_int_put` | `c_put`, `int` | `(dst:P, src:P, count:N, pe:i32) -> void` |
| `shmem_int_get` | `c_get`, `int` | `(dst:P, src:P, count:N, pe:i32) -> void` |
| `shmem_int_max_reduce` | `c_max_reduce`, `int` | `(team:T, dst:P, src:P, count:N) -> i32` |
| `shmem_uint_max_reduce` | `c_max_reduce`, `uint` | `(team:T, dst:P, src:P, count:N) -> i32` |

### Why separate pointer operations?

Adding `kind` to existing ops would preserve the C name but not solve
the operand mismatch. Accepting both pointers and memrefs would require
every verifier, lowering and consumer to distinguish the two forms.
Building memrefs instead needs a sound view of the buffer: a transfer
count does not describe the allocation, layout or ownership. A cast
alone supplies none of that information.

Separate ops preserve existing memref constraints and sized-symbol
lowering. The cost is another set of patterns and tests. Analyses and
optimizations matching only `put`, `get` or `maxreduce` would miss the
new forms; they cannot assume memref shape or alias facts for raw
pointers. When a consumer needs both, share an operation interface for
buffer roles, element kind, count and effects. Merge the forms only if
one representation can verify both contracts and reproduce both sets
of runtime symbols without changing existing IR.

The `c_*` split, `kind` encoding and module ABI dictionary are provisional.
Exact typed symbols, SSA uses, ordering and legacy compatibility are not.

### ABI and verification

Use the target triple, data layout and declarations emitted with the
selected `shmem.h`. Confirm them against ordinary Clang LLVM IR for the
same translation unit. Reject an ambiguous or unsupported ABI.

- **P:** Check both pointees against `kind` before erasing types. Accept
  a writable destination and read-only source contract; check qualifiers
  where represented. Initially require address space zero (`!llvm.ptr`).
  Preserve the computed pointer including offsets. Never synthesize a
  descriptor, erase an address space or infer symmetry from a pointer.
  The caller supplies a symmetric remote operand and symmetric reduction
  buffers; ordinary local RMA buffers need not be symmetric.
- **N:** Preserve the unsigned `size_t` element count as signless `i32`
  or `i64` of the same width, not bytes or an assumed `index`. Keep the
  C conversions preceding the call. No extra scaling, extension or
  truncation. Require 32-bit C `int` and `unsigned int` for this prototype.
- **T:** Pass the actual `shmem_team_t` value, including the header's
  expansion of `SHMEM_TEAM_WORLD`. Support a verified default-space
  pointer or a scalar integer of 32 or 64 bits at its original width.
  Reject aggregates and indirect ABI arguments. Do not invent a world
  constant or use the [generic converter](../lib/Conversion/OpenSHMEMToLLVM/OpenSHMEMToLLVM.cpp)
  assumption that every team lowers to a pointer.
- **Results:** Use `i32` for queries and reduction status. Replace every
  SSA use, including stores, branches and returns. A reduction writes its
  value through `dst`; its return is not that value. Keep the call even
  when the status is unused.

At stage 2 materialize one-to-one `builtin.unrealized_conversion_cast`
bridges from CIR operands to the types above and from results back to CIR
users. Permit only pairs whose CIR lowering gives exactly the same LLVM
type. Stage 3 must lower producers and consumers without rewriting the
OpenSHMEM operations. Stage 4 uses converted operands and selects symbols
by operation and `kind`, never by width. Reconcile identity or inverse
bridges at stage 5; any remaining cast fails acceptance. The
[hello snapshot](../examples/4.hello_shmem.llvm-with-casts.mlir) illustrates
inverse casts, not proof that pointer or team conversion works.

Use ODS for operand and result constraints and [custom verifiers](../lib/Dialect/OpenSHMEM/IR/OpenSHMEMOps.cpp)
for allowed kinds and target consistency. Propose a module dictionary
`openshmem.c_abi` with `size_t_bits` and, for reductions, `team_type`
(the lowered MLIR type). Populate it from validated declarations before
building typed ops; reject missing or conflicting fields. Verify
handwritten IR too. Opaque pointers cannot prove pointee signedness:
that check belongs before bridging. Keep CIR classes out of the core
dialect and LLVM lowering.

### Stage 3 feasibility check

Before implementing the full table, try one registered `c_max_reduce`
with a minimal rewrite and lowering. Emit real CIR for a C helper that
passes `out + 1` and `in + 1` to `shmem_uint_max_reduce` with a dynamic
count and returns the status. Use the selected header's world team.
Check the following round-trip on the pinned toolchain:

```text
CIR pointer arithmetic -> bridged operands -> c_max_reduce {kind="uint"}
CIR return             <- bridged status   <- i32 result
```

Run the driver's `--cir-to-llvm` on the verified stage 2 module. The
registered op and temporary bridges must be legal during conversion,
without allowing unregistered dialects. Reparse and verify stage 3:
the pointer computations and return must lower, the op, kind and ABI
metadata must survive, and the same offsets, team, count and status
must reach their uses. After stages 4-5 require the exact typed call,
its result feeding the return, and no remaining bridges or CIR types.

Reconciliation can cancel identity or inverse casts. It cannot build
a descriptor, change address spaces, resize integers or repair lost
SSA uses. If the check fails, defer the split. Try explicit conversion
patterns for the mixed operands and results in the driver and repeat
the check. If that requires a Clang fork, revisit [recognition](#pipeline).

## Control flow

Treat all calls as side-effecting, including queries and barriers. Keep
unknown effects rather than claiming purity. Preserve source locations,
block order, branch conditions, loop iterations and ordering against
loads, stores, other calls and synchronization. Do not insert completion
operations or move communication across a barrier.

**CIR input.** Remove both the setup rewriter's wrapping pattern and the
module pass's post-conversion wrapper. Both give `openshmem.region` the
init location and `openshmem.yield` the finalize location. Region lowering
discards the yield and uses the region location for both calls.

Instead replace each call in place with `openshmem.init` or
`openshmem.finalize` at its own source location, even in straight-line
code. Preserve each location through stage 3 and use it on the corresponding
stage 4 `llvm.call`. Do not move intervening operations, pair endpoints
across blocks or duplicate them on exits. This preserves SSA uses after
finalize. The [hello snapshot](../examples/2.hello_shmem.openshmem.mlir)
shows the old wrapper, not the proposed stage 2 output.

**Handwritten MLIR.** Keep `openshmem.region` and its implicit endpoints.
Clarify the [ODS description](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMSetup.td)
to allow standalone ops. Keep the [dialect round-trip](../test/Dialect/openshmemops.mlir)
expectation, but split the [lowering fixture](../test/Conversion/OpenSHMEMToLLVM/setup-lower.mlir)
into standalone endpoints and a region without explicit endpoints. Check
one init/finalize pair per case and no region after lowering.

## Examples

These traces are **schematic**, not parseable MLIR or captured output.
Assume 64-bit `size_t` and a pointer team. Primes denote bridged values.

```text
C  shmem_int_put(&slot, &value, 1, peer);
1  cir.call @shmem_int_put(slot, value, 1u64, peer:s32)
2  openshmem.c_put(slot', value', 1:i64, peer':i32) {kind="int"}
3  same op; LLVM addresses of slot and value, LLVM peer value
4  llvm.call @shmem_int_put(ptr slot, ptr value, i64 1, i32 peer)
```

The count stays one, not four. For `shmem_int_get(&reply, &slot, 1, peer)`
the same stages produce `c_get` and `llvm.call @shmem_int_get`; the
remote buffer is now the second operand. Neither call returns a value.

```text
C  rc = shmem_uint_max_reduce(SHMEM_TEAM_WORLD, &out, &in, 1);
1  r:s32 = cir.call @shmem_uint_max_reduce(world, out:u32*, in:u32*, 1u64)
2  s:i32 = openshmem.c_max_reduce(world', out', in', 1:i64) {kind="uint"}
   r:s32 = bridge(s); cir.store r, rc
3  same op with LLVM pointers; status feeds the converted store
4  s:i32 = llvm.call @shmem_uint_max_reduce(ptr world, ptr out, ptr in, i64 1)
5  llvm.store s, rc
```

Changing `uint` to `int` leaves this LLVM function type unchanged but
selects the wrong comparison. With `UINT_MAX` and `1`, signed comparison
would choose `1` on a two's-complement target. Reject signed pointees on
the unsigned declaration at stage 2; catch a later kind swap by checking
both the emitted symbol and the value on each PE.

## Validation

### Build and reproduce

[CMake](../CMakeLists.txt) requires Clang even without CIR. Both branches
of [build_toolchain.sh](../scripts/build_toolchain.sh) request CIR; neither
toolchain name guarantees availability. Use separate build directories
with matching LLVM, MLIR and Clang packages. Check `TARGET clangCIR`,
`HAVE_CLANGIR`, the [driver build](../tools/shmem-mlir-opt/CMakeLists.txt)
and `shmem-mlir-opt --help` together.

| Configuration | Required evidence |
| --- | --- |
| With ClangIR | `ENABLE_CLANGIR`, linked CIR rewriters and direct lowering; all three conversion flags in the figure. Emit real CIR and use this driver for stages 2-4, not the script's `cir-opt` fallback. |
| Without ClangIR | No CIR headers or libraries required by the dialect or lowering. Both CIR flags absent and rejected; `--convert-openshmem-to-llvm` still lowers valid typed and legacy MLIR and diagnoses invalid input. |

Record project and toolchain commits, configure commands, tool paths and
versions, target layout, header and runtime versions, wrapper expansion,
input hashes, pass arguments and launcher settings. Save each numbered
artifact, diagnostics and exit status in a fresh output directory.
For example, with a configured incubator build:

```sh
./scripts/test_conversion.sh --toolchain incubator
./scripts/test_end_to_end.sh --toolchain incubator --test HelloWorld
```

Use explicit C paths for the proposed ping-pong and max fixtures.
[test_conversion.sh](../scripts/test_conversion.sh) checks exit status,
uses `--split-input-file --verify-diagnostics` for `*-invalid.mlir` and
can skip CIR. It does not run FileCheck. The existing [RMA fixture](../test/Conversion/CIRToOpenSHMEM/rma-cir-convert.mlir)
uses generic calls and the [collective fixture](../test/Conversion/CIRToOpenSHMEM/collectives-convert.mlir)
uses `func.call`. Neither demonstrates typed CIR recognition.

### Acceptance matrix

Add FileCheck assertions on saved outputs with separate stage prefixes,
function labels and captured SSA operands. Check exact call counts within
each function, not declaration matches. Fail on a missing artifact,
unexpected skip, failed producer or failed check.

For example, in the hello output directory with the proposed checks in
`hello.check`, the first command must succeed and the second must fail
because the original CIR lacks the required OpenSHMEM ops:

```sh
FileCheck hello.check --check-prefix=REWRITE < 2.hello_shmem.openshmem.mlir
FileCheck hello.check --check-prefix=REWRITE < 1.hello_shmem.mlir
```

| Input or control | Required observation |
| --- | --- |
| Each C fixture | Stage 1 contains intended direct calls. Stage 2 replaces each exactly once, with explicit setup ops, no generated region and no selected `cir.call` left. `printf` survives. |
| [Hello](../test/EndToEnd/HelloWorld/hello_shmem.c) with source locations | Emit CIR with locations and use `--mlir-print-debuginfo` on each driver invocation. Check init and finalize against their original C lines (5 and 14) at stages 1-3 and on exactly one corresponding `llvm.call` each at stage 4. Missing or shared locations fail. |
| Bypass stage 2 deliberately | Feed unconverted CIR to the stage 2 checks. They must fail even if ordinary lowering could link and run. |
| Alias, indirect call, `shmem_vendor_put`, address taken alongside a direct call | Untouched uses and declarations survive; only the supported direct call becomes an op. Repeated calls share one declaration. |
| Wrong prototype or address space, missing kind, incompatible existing symbol | Require diagnostics at recognition, op verification and LLVM lowering respectively; no fallback or duplicate declaration. |
| Dynamic count, 64-bit count above `UINT32_MAX`, integer and pointer teams | IR-only: preserve widths and SSA values through stage 3 and calls at stage 4. Reject unsupported profiles. Never execute an oversized transfer. |
| Query result used after finalize, conditional RMA, multiple blocks | Verify SSA dominance, conditional execution, call order and status uses without moving endpoints. |
| Final translation | Stage 3 retains kinds; stage 4 has exact typed calls and no OpenSHMEM ops. Stage 5 has no CIR operations, CIR types or unrealized casts. Translate and verify LLVM IR; compare declarations and calls against ordinary Clang. |
| Legacy MLIR | Preserve [sized RMA symbols](../test/Conversion/OpenSHMEMToLLVM/rma-symbols.mlir) and existing setup and collective lowering in both builds. |

### Two-PE comparisons

The end-to-end script can stop at LLVM IR and does not launch the binary.
Compile each identical source normally with `oshcc` and through stages
1-9 using the same underlying Clang, target, headers, flags where applicable
and runtime. Run each executable separately with `timeout 60s oshrun -n 2`
followed by its path, under a launcher that cleans up both PEs on timeout.
Require successful launcher and PE exits and complete per-PE records.
Compare by PE and case, not print order, against both the reference and
these independent expectations:

| Program | Expected on two PEs |
| --- | --- |
| [Hello](../test/EndToEnd/HelloWorld/hello_shmem.c) | Exactly one greeting each from PE 0 and PE 1, both reporting size 2. |
| Typed RMA | Extend the [one-way example](../test/EndToEnd/RMA/shmem_put.c) as below. PE 1 observes 42; PE 0 gets 43. Initialize buffers to distinct sentinels. |
| World-team max | Both PEs reduce one element in the same order using separate symmetric buffers. PE 0 supplies `-1`, then `UINT_MAX`; PE 1 supplies `1` twice. Both report signed `1`, unsigned `UINT_MAX` and both statuses zero. |

```text
PE 0                                      PE 1
initialize static symmetric slot          initialize static symmetric slot
------------------- shmem_barrier_all -------------------
put one int (42) to PE 1             ->   slot
------------------- shmem_barrier_all -------------------
                                          record slot; store 43 in slot
------------------- shmem_barrier_all -------------------
get one int from PE 1                <-   slot stays live
record reply                              ready to finalize
-------------------- shmem_finalize ---------------------
```

The put permits local source reuse on return; the next barrier establishes
remote completion before PE 1 reads. The third barrier orders the reply
store before the get. A blocking get makes the local result available on
return. Record failures without skipping later collective calls. A timeout,
missing PE, or unavailable runtime is not a successful comparison.

## Implementation

1. **Establish inputs.** Capture ordinary Clang and CIR output for the
   same headers. Confirm exact exported symbols, team ABI and control flow.
   Run the [stage 3 feasibility check](#stage-3-feasibility-check) before
   committing to the representation. Independently add the stage checks
   and demonstrate the bypass failure.
2. **Define the typed path.** With those signatures, implement the shared
   table, ODS, verifiers and checked LLVM declarations. Prove direct MLIR
   lowering without ClangIR. In parallel, test explicit CIR endpoints and
   handwritten region lowering independently of typed RMA.
3. **Connect CIR.** Replace heuristic legality and cleanup, add typed
   patterns and exercise stage 3 with real pointers, teams and status uses.
   Verify module ABI metadata survives until checked at stage 4, then
   remove it. If direct lowering drops it or leaves nonidentity bridges,
   resolve the type conversion in the driver before proceeding.
4. **Qualify the path.** Require both build configurations and the paired
   runs. If headers emit wrappers instead of direct calls, the runtime lacks
   a typed symbol or ClangIR rejects the fixture, report the specific gap.
   Revisit [the recognition decision](#pipeline) rather than count a
   passthrough, substitute a sized call or change the runtime.
