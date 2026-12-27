# Recognizing OpenSHMEM calls in ClangIR

`shmem-mlir-opt` converts direct host C calls to OpenSHMEM operations and
back to calls to the same runtime symbols. This is not a new runtime or
an optimization. The typed path covers the signatures below, not arbitrary
OpenSHMEM APIs or GPU calls.

## Pipeline

Numbers match [test_end_to_end.sh](../scripts/test_end_to_end.sh).

```text
C + shmem.h
  1  clang -fclangir -emit-cir    -> CIR calls and declarations
  2  --convert-cir-to-openshmem   -> CIR + OpenSHMEM ops and type bridges
  3  --cir-to-llvm                -> LLVM dialect + OpenSHMEM ops
  4  --convert-openshmem-to-llvm  -> LLVM dialect calls
  5  --reconcile-unrealized-casts -> LLVM dialect
  6  --mlir-to-llvmir             -> LLVM IR
  7-9  llc and oshcc              -> executable linked to the runtime
```

## Recognition

Stage 2 sees the emitted name after macro expansion and the signedness
of pointer elements before LLVM erases it. The [module pass](../cir/lib/Passes.cpp)
and [host rewriter](../cir/lib/Rewriters/RewriteHostCalls.cpp) use the same
[signature table](../lib/Dialect/OpenSHMEM/IR/CABI.cpp) as stage 4.
`--openshmem-recognition` annotates `func.call` and is not a prerequisite.

Only direct calls to declarations are selected. Definitions, aliases,
indirect calls, profiling names and unknown names such as `shmem_vendor_put`
are not followed. Exact legacy rewrites, including literal `shmem_put`,
remain separate. Invalid selected calls fail rather than falling back.
The CIR verifier resolves symbol uses and checks call types. Preflight
also checks the nonvariadic external C prototype, actual operands, results
and represented attributes before rewriting. Retaining declarations lets
ClangIR lower address-taken uses and repeated calls against one prototype.
Stage 4 requires a compatible external LLVM declaration or creates one if
absent. It rejects conflicts rather than renaming the symbol.

## Representation

All operations have the `openshmem.` prefix. `P` is `!llvm.ptr`, `N` is
the target `size_t` width, and `T` is the header's team representation.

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

### ABI and verification

Typed calls require the [supported host triple and data layout](../lib/Dialect/OpenSHMEM/IR/CABI.cpp).
Stage 2 records `openshmem.c_abi` with `size_t_bits` and, for reductions,
`team_type`. Stage 3 preserves the dictionary; stage 4 consumes it.
Both buffer pointees must match `kind` (32-bit signed or unsigned).
The unsigned element count becomes signless `i32` or `i64` without
scaling or resizing. Teams are actual pointer or 32/64-bit integer
values, not synthesized constants. Reduction status is distinct from
the value written through the destination pointer.

ClangIR 21 represents only default-space CIR pointers. Do not use this
path for address-space-qualified buffers or non-C conventions not
represented by the frontend. The dialect rejects nonzero LLVM address
spaces. Opaque pointers cannot prove element signedness, qualifiers or
symmetry. Callers must provide symmetric remote operands and reduction
buffers. A count does not describe a memref's layout or ownership;
legacy memref operations keep their own checks and sized symbols.

### Stage 3 feasibility check

Stage 2 uses one-to-one `builtin.unrealized_conversion_cast` operations.
ClangIR 21 marks preexisting builtin casts illegal. The driver temporarily
represents these as registered `openshmem.cir_bridge` operations between
ClangIR's CFG preparation and direct conversion. A directly returned status
uses the original `i32` value because ClangIR 21's return pattern does not
convert its operands. The driver reconciles the bridges with ClangIR's
inverse casts. Unsupported or unresolved casts fail stage 3. No second
call recognizer or unregistered dialect is needed.

The [IR-only probe](../test/Conversion/CIRToOpenSHMEM/offset.c) checks
`shmem_uint_max_reduce(SHMEM_TEAM_WORLD, out + 1, in + 1, n)`. After
`mem2reg` on a copy of the translated IR, the call must receive the loaded
team, both one-element offsets and the original `i64` count, and its
status must feed the return. The [integer-team case](../test/Conversion/CIRToOpenSHMEM/c-host.mlir)
uses a count above `UINT32_MAX` and is never executed.

## Control flow

Each call remains at its own location, including standalone `init` and
`finalize`. No pairing, movement across branches or implied completion
is introduced. Handwritten `openshmem.region` still supplies implicit
endpoints; do not add explicit endpoints inside it. The historical
`examples/` snapshots use the old wrapper.

## Validation

Use separate LLVM 21.1.8 installations with matching MLIR and Clang
packages. The CIR build needs ClangIR headers, generated headers,
`clangCIR`, `MLIRCIRTransforms` and direct lowering. The non-CIR build
still needs Clang but not CIR. Example with complete installed packages:

```sh
for config in cir plain; do
  prefix=/opt/llvm-21-$config
  cmake -S . -B build/$config -DCMAKE_PREFIX_PATH="$prefix" \
    -DCMAKE_C_COMPILER="$prefix/bin/clang" \
    -DCMAKE_CXX_COMPILER="$prefix/bin/clang++" -DCMAKE_BUILD_TYPE=Release
  cmake --build build/$config --target shmem-mlir-opt
  build/$config/bin/shmem-mlir-opt --help | grep -E 'cir-to-|convert-openshmem-to-llvm'
  BUILD_DIR="$PWD/build/$config" scripts/test_conversion.sh --toolchain upstream
done
```

Only the CIR driver should accept the two CIR flags; both must support
`--convert-openshmem-to-llvm`. The conversion runner checks exit status
and `*-invalid.mlir` diagnostics. For stage-specific FileCheck assertions
and local two-PE runs, use an LLVM tree with `clang -fclangir`, `FileCheck`,
`mlir-opt`, `mlir-translate`, `opt` and `llc` in `bin`. SOS 1.5.2
`oshcc -show` must select that same Clang. Use fresh output directories.

```sh
scripts/test_cir_host.sh build/cir /opt/llvm-21-cir /opt/sos build/host
```

The script requires the project driver for stages 2-4, prints debug
locations at each stage and checks the numbered artifacts. It verifies
LLVM IR and compares OpenSHMEM declarations and call signatures with
ordinary Clang, ignoring SSA names, values and `noundef`. Each stage 2
check must reject the original stage 1 file, even if ordinary lowering
could link it. HelloWorld checks lines 5 and 14 at stages 1-4. PingPong
checks the conditional operations, barriers and query use after finalize.
MaxReduce checks both kinds and status stores.

### Two-PE comparisons

To repeat a comparison without rebuilding the candidate:

```sh
scripts/test_two_pe.sh --sos-dir /opt/sos --clang /opt/llvm-21-cir/bin/clang \
  PingPong build/host/PingPong/9.ping_pong
```

The runner builds the same source normally and launches each binary with
`timeout -k 5s 60s oshrun -n 2`. Use a local launcher that propagates PE
failures and cleans up on termination. Each sorted output must match the
independent expectation, including both PE records:

| Program | Required result |
| --- | --- |
| HelloWorld | One greeting per PE, IDs 0 and 1, size 2 |
| PingPong | PE 1 observes 42; PE 0 gets 43 |
| MaxReduce | Both PEs report signed 1, unsigned 4294967295 and two zero statuses |

PingPong's first barrier follows initialization. The second completes the
put before PE 1 reads the slot. The third orders PE 1's reply store before
PE 0's blocking get. MaxReduce uses `-1` versus `1`, then `UINT_MAX` versus
`1`, so an incorrect signed comparison is observable despite identical
LLVM function types.
