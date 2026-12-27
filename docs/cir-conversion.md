# Recognizing OpenSHMEM calls in ClangIR

The prototype extends [shmem-mlir-opt](../tools/shmem-mlir-opt/shmem-mlir-opt.cpp)
to represent OpenSHMEM calls explicitly in MLIR without changing the C
program's behavior. It recognizes direct host calls in ClangIR (CIR),
checks their C types before conversion and emits the same runtime calls.
The [two-PE comparisons](#two-pe-comparisons) cover setup, typed integer
RMA and signed and unsigned maximum reduction with SOS 1.5.2. This path
does not introduce an optimization, new runtime, GPU changes or full API
coverage.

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

**Why exact names?** The [module pass](../cir/lib/Passes.cpp) previously
made `cir.call` dynamically illegal using substring and suffix tests.
The [registered patterns](../cir/lib/Rewriters/RewriteOpenSHMEMCalls.cpp)
matched narrower spellings. A typed name could therefore require a rewrite
that no pattern implemented. The separate `--openshmem-recognition` pass
walks `func.call`, not `cir.call`. It can annotate typed and sized APIs
such as `shmem_float_get` and `shmem_put32` without requiring a CIR rewrite.

**Implemented path.** The [Clang-independent table](../lib/Dialect/OpenSHMEM/IR/CABI.cpp)
maps each exact external symbol to an operation, element kind, ordered
argument roles and result. Lowering reuses the key as the runtime name.
A compile-time check requires a unique reverse mapping from operation and
kind. The [CIR rewriter](../cir/lib/Rewriters/RewriteHostCalls.cpp) and the
module pass use `lookupCSignature` for preflight, dynamic legality and
pattern dispatch:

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

The pass retains selected declarations through stage 3 so ClangIR lowers
the prototype, including any address-taken uses. Private visibility and
an empty body do not prove a declaration is unused. The
[symbol-use fixture](../test/Conversion/CIRToOpenSHMEM/c-host.mlir)
combines direct calls with an indirect use, an alias, a local definition
and a vendor call. Recognition must not erase or retarget any of them.

At stage 4 look up the symbol in the module before inserting anything.
The [host lowering](../lib/Conversion/OpenSHMEMToLLVM/OpenSHMEMToLLVM.cpp)
checks existing symbols before using the generic declaration helper.
Require a compatible external declaration, including linkage, calling convention,
parameter and return attributes, or diagnose the conflict. Reject a
non-function or unexpected definition. If absent, create one declaration
from the validated ABI and reuse it across functions. Never rename around
a collision. Preserve call-site ABI attributes or reject unsupported ones
at stage 2. The runtime **callee** must use the C calling convention.
The enclosing host **caller** may use another convention such as `fastcc`;
device functions and device target triples are not supported.

## Representation

**Existing constraints.** [Setup ODS](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMSetup.td)
allows `AnyType` for `my_pe` and `n_pes`. The historical
[stage 3 snapshot](../examples/3.hello_shmem.partial-llvm.mlir) shows
signed CIR results bridged to `i32`. The current rewriter emits `i32`
**at stage 2** for these queries, bridging back to existing CIR users.
Stage 4 accepts `i32` and the legacy `!cir.int<s, 32>` representation.
It rejects other result types even if the query has no users. Otherwise
replacing an unused result with an `i32` call could hide an invalid type.

`shmem_barrier_all` follows the same checked host path as setup and
queries. The data operations need more than new names:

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

**Host operations.** `c_put`, `c_get` and `c_max_reduce` are defined in
the RMA and collective ODS files included by [OpenSHMEMOps.td](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMOps.td).
They use LLVM pointer operands and a required, verified string `kind`, following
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
The [ABI verifier](../lib/Dialect/OpenSHMEM/IR/CABI.cpp) supports
little-endian GNU/Linux x86, x86-64 and AArch64 profiles with matching
pointer size, alignment and index width, and four-byte `int` alignment.
Queries check any explicit target even without a typed transfer or reduction.
The paired runs exercise x86-64 with a pointer team and 64-bit `size_t`,
not every accepted ABI.

- **P:** Check both pointees against `kind` before erasing types. Accept
  a writable destination and read-only source contract; check qualifiers
  where represented. Initially require address space zero (`!llvm.ptr`).
  Preserve the computed pointer including offsets. Never synthesize a
  descriptor, erase an address space or infer symmetry from a pointer.
  The caller supplies a symmetric remote operand and symmetric reduction
  buffers; ordinary local RMA buffers need not be symmetric.
  ClangIR 21 does not encode non-default pointer address spaces in its
  pointer type. Do not use this path for address-space-qualified C inputs
  or rely on recognition to recover qualifiers or ABI attributes the
  frontend did not emit. Nonzero LLVM address spaces are rejected.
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
type. Stage 3 lowers producers and consumers without rewriting the
OpenSHMEM operations. Stage 4 uses converted operands and selects symbols
by operation and `kind`, never by width. Stage 3 reconciles the CIR
bridges; stage 5 still reconciles casts introduced by LLVM lowering.
Any remaining cast fails acceptance. The historical
[hello snapshot](../examples/4.hello_shmem.llvm-with-casts.mlir) illustrates
inverse casts, not proof that pointer or team conversion works.

Use ODS for operand and result constraints and [custom verifiers](../lib/Dialect/OpenSHMEM/IR/OpenSHMEMOps.cpp)
for allowed kinds and target consistency. Stage 2 creates a module dictionary
`openshmem.c_abi` with `size_t_bits` and, for reductions, `team_type`
(the lowered MLIR type). Populate it from validated declarations before
building typed ops; reject missing or conflicting fields. Verify
handwritten IR too. Opaque pointers cannot prove pointee signedness:
that check belongs before bridging. Keep CIR classes out of the core
dialect and LLVM lowering.

### Stage 3 feasibility check

The [IR-only probe](../test/Conversion/CIRToOpenSHMEM/offset.c) isolates
one registered `c_max_reduce`. Emit real CIR for the C helper that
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

**ClangIR 21.1.8.** Direct lowering alone rejects `cir.scope` and marks
preexisting builtin casts illegal. The [driver pipeline](../cir/lib/Passes.cpp)
uses ClangIR's alloca hoisting and CFG flattening first, then temporarily
represents the one-to-one casts as registered `openshmem.cir_bridge` ops.
Direct lowering converts the surrounding CIR and materializes inverse casts.
Its return pattern has no type converter, so a directly returned query or
status uses the existing `i32` on the input side of the bridge in an
`llvm.return` at the original location.

The pipeline restores builtin casts and reconciles them before stage 3
is printed. Unsupported or unresolved conversions fail. Reconciliation
can cancel identity or inverse casts. It cannot build a descriptor, change
address spaces, resize integers or repair lost SSA uses. If a future
toolchain requires a Clang fork, revisit [recognition](#pipeline) rather
than bypassing the mixed-IR check.

The legacy `shmem_malloc` and `shmem_free` rewrites produce `index` and
memref casts that stage 3 cannot lower. This includes a typed put into a
`shmem_malloc` buffer. The two-PE fixtures use static symmetric storage.

The probe checks the same team, pointer computations, dynamic count and
status at stage 3 and after LLVM translation. `opt -passes=mem2reg` on a
copy of the LLVM IR exposes the two one-element `i32` offsets and the
original count at the call without changing the executable pipeline.

## Control flow

Treat all calls as side-effecting, including queries and barriers. Keep
unknown effects rather than claiming purity. Preserve source locations,
block order, branch conditions, loop iterations and ordering against
loads, stores, other calls and synchronization. Do not insert completion
operations or move communication across a barrier.

**CIR input.** The old setup rewriter's wrapping pattern and the module
pass's post-conversion wrapper both gave `openshmem.region` the
init location and `openshmem.yield` the finalize location. Region lowering
discards the yield and uses the region location for both calls.

Instead replace each call in place with `openshmem.init` or
`openshmem.finalize` at its own source location, even in straight-line
code. Preserve each location through stage 3 and use it on the corresponding
stage 4 `llvm.call`. Do not move intervening operations, pair endpoints
across blocks or duplicate them on exits. This preserves SSA uses after
finalize. The [hello snapshot](../examples/2.hello_shmem.openshmem.mlir)
shows the old wrapper, not the current stage 2 output.

**Handwritten MLIR.** Keep `openshmem.region` and its implicit endpoints.
The [ODS description](../include/mlir/Dialect/OpenSHMEM/IR/OpenSHMEMSetup.td)
also permits standalone ops. The [dialect round-trip](../test/Dialect/openshmemops.mlir)
preserves both forms. The [lowering fixture](../test/Conversion/OpenSHMEMToLLVM/setup-lower.mlir)
checks standalone endpoints and a region without explicit endpoints:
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
For example, with complete LLVM 21.1.8 packages installed at the paths
below, run from the project root. The CIR prefix needs generated and
source CIR headers, `MLIRCIRTransforms` and direct lowering, plus
`clang -fclangir`, `llc`, `mlir-opt`, `mlir-translate`, `opt` and
`FileCheck` in `bin`. Use a separate prefix without CIR for `plain`.

```sh
set -eo pipefail
for config in cir plain; do
  prefix=/opt/llvm-21-$config
  cmake -S . -B build/$config -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_C_COMPILER="$prefix/bin/clang" \
    -DCMAKE_CXX_COMPILER="$prefix/bin/clang++" -DCMAKE_BUILD_TYPE=Release
  cmake --build build/$config --target shmem-mlir-opt
  driver=build/$config/bin/shmem-mlir-opt
  "$driver" --help > "build/$config/help"
  grep -E '^[[:blank:]]+--convert-openshmem-to-llvm[[:blank:]]' "build/$config/help"
  for pass in convert-cir-to-openshmem cir-to-llvm; do
    if [[ $config == cir ]]; then
      grep -E "^[[:blank:]]+--$pass[[:blank:]]" "build/$config/help"
    else
      if grep -E "^[[:blank:]]+--$pass[[:blank:]]" "build/$config/help"; then exit 1; fi
      if "$driver" "--$pass" </dev/null 2>build/plain/error; then exit 1; fi
      grep -F "Unknown command line argument '--$pass'" build/plain/error
    fi
  done
  BUILD_DIR="$PWD/build/$config" ./scripts/test_conversion.sh --toolchain upstream
  lower=test/Conversion/OpenSHMEMToLLVM
  dialect=test/Dialect/openshmemops.mlir
  "$driver" "$dialect" | "$driver" | "$prefix/bin/FileCheck" "$dialect"
  "$driver" "$lower/collectives-lower.mlir" --convert-openshmem-to-llvm |
    "$prefix/bin/FileCheck" "$lower/collectives-lower.mlir"
  "$driver" "$lower/rma-symbols.mlir" --convert-openshmem-to-llvm --verify-diagnostics |
    "$prefix/bin/FileCheck" "$lower/rma-symbols.mlir"
  "$driver" test/Dialect/c-host-invalid.mlir --split-input-file --verify-diagnostics -o /dev/null
  "$driver" "$lower/c-host.mlir" --convert-openshmem-to-llvm |
    "$prefix/bin/mlir-opt" --reconcile-unrealized-casts |
    "$prefix/bin/mlir-translate" --mlir-to-llvmir |
    "$prefix/bin/FileCheck" "$lower/c-host.mlir" --implicit-check-not='call {{.*}}@shmem_'
  "$driver" "$lower/c-host-targets.mlir" --split-input-file --convert-openshmem-to-llvm |
    "$prefix/bin/FileCheck" "$lower/c-host-targets.mlir" --implicit-check-not=openshmem. \
      --implicit-check-not=unrealized_conversion_cast --implicit-check-not='llvm.call @shmem_'
  setup=$lower/setup-lower.mlir
  "$driver" "$setup" --convert-openshmem-to-llvm |
    "$prefix/bin/FileCheck" "$setup" --implicit-check-not=openshmem.region \
      --implicit-check-not='llvm.call @shmem_'
done
./scripts/test_cir_host.sh build/cir /opt/llvm-21-cir /opt/sos build/host
```

The last command requires a **new** output directory and two local CPU PEs.
[test_cir_host.sh](../scripts/test_cir_host.sh) pins the project driver,
checks its flags and passes explicit C paths to the end-to-end script.
It runs the offset probe with `--ir-only`, checks the integer-team and
legacy query IR from stages 2 and 3, then builds HelloWorld, PingPong and
MaxReduce. Each case has a subdirectory with numbered artifacts and a deliberate bypass
diagnostic. `opt -passes=verify` checks translated LLVM IR. `native.abi`
and `converted.abi` compare runtime declarations and ordered call signatures,
ignoring SSA names, operand values and `noundef`; the SSA and runtime
checks below cover the values separately.

[test_conversion.sh](../scripts/test_conversion.sh) checks exit status,
uses `--split-input-file --verify-diagnostics` for `*-invalid.mlir` and
can skip CIR. It does not run FileCheck. The existing [RMA fixture](../test/Conversion/CIRToOpenSHMEM/rma-cir-convert.mlir)
uses generic calls and the [collective fixture](../test/Conversion/CIRToOpenSHMEM/collectives-convert.mlir)
uses `func.call`. Neither demonstrates typed CIR recognition.

### Acceptance matrix

Run FileCheck on saved outputs with separate stage prefixes,
function labels and captured SSA operands. Check exact call counts within
each function, not declaration matches. Fail on a missing artifact,
unexpected skip, failed producer or failed check.

For example, from the project root with the CIR tools on `PATH`, the
first FileCheck command must succeed and the second must fail
because the original CIR lacks the required OpenSHMEM ops:

```sh
checks=test/EndToEnd/HelloWorld/hello.check
FileCheck "$checks" --check-prefixes=REWRITE,LOC < build/host/HelloWorld/2.hello_shmem.openshmem.mlir
FileCheck "$checks" --check-prefixes=REWRITE,LOC < build/host/HelloWorld/1.hello_shmem.mlir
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
| Unused query results | Reject `i64` and `!llvm.ptr` for both queries in either build. With CIR, lower the legacy signed `!cir.int<s, 32>` results and check their stores after reconciliation. |
| Final translation | Stage 3 retains kinds; stage 4 has exact typed calls and no OpenSHMEM ops. Stage 5 has no CIR operations, CIR types or unrealized casts. Translate and verify LLVM IR; compare declarations and calls against ordinary Clang. |
| Legacy MLIR | Preserve [sized RMA symbols](../test/Conversion/OpenSHMEMToLLVM/rma-symbols.mlir) and existing setup and collective lowering in both builds. |

### Two-PE comparisons

The end-to-end script alone can stop at LLVM IR and does not launch the
binary. The host script invokes [test_two_pe.sh](../scripts/test_two_pe.sh)
for each executable. To repeat just one comparison:

```sh
./scripts/test_two_pe.sh --sos-dir /opt/sos --clang /opt/llvm-21-cir/bin/clang \
  PingPong build/host/PingPong/9.ping_pong
```

The runner verifies that the supplied executable exists and that
`oshcc -show` selects the requested compiler before starting a reference.
It checks output, not the build provenance of a separately supplied binary.
Compile each identical source normally with `oshcc` and through stages
1-9 using the same underlying Clang, target, headers, flags where applicable
and runtime. Run each executable separately with `timeout -k 5s 60s oshrun -n 2`
followed by its path, under a launcher that cleans up both PEs on timeout.
Require successful launcher and PE exits and complete per-PE records.
Compare by PE and case, not print order, against both the reference and
these independent expectations:

| Program | Expected on two PEs |
| --- | --- |
| [Hello](../test/EndToEnd/HelloWorld/hello_shmem.c) | Exactly one greeting each from PE 0 and PE 1, both reporting size 2. |
| [Typed RMA](../test/EndToEnd/PingPong/ping_pong.c) | Extends the [one-way example](../test/EndToEnd/RMA/shmem_put.c) as below. PE 1 observes 42; PE 0 gets 43. Initialize buffers to distinct sentinels. |
| [World-team max](../test/EndToEnd/MaxReduce/max_reduce.c) | Both PEs reduce one element in the same order using separate symmetric buffers. PE 0 supplies `-1`, then `UINT_MAX`; PE 1 supplies `1` twice. Both report signed `1`, unsigned `UINT_MAX` and both statuses zero. |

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

Use these steps when extending the supported signatures or changing the
ClangIR revision. They separate recognition evidence from executable
behavior: a working program alone does not prove that stage 2 ran.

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
