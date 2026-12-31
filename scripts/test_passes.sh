#!/bin/bash
#
# Run the pass tests: the dialect-level tests in test/Dialect (*.mlir), the
# C-source transformation tests in test/Transforms (*.c), and the conversion
# tests that check API recognition and runtime symbol names.
#
# Each test has lit-style `// RUN:` lines and FileCheck `CHECK` lines. A
# Transforms test compiles its C source with ClangIR, runs
# --convert-cir-to-openshmem, applies the pass under test and FileChecks the
# result. lit is not wired into this out-of-tree build yet, so this script
# expands the usual substitutions itself and runs each RUN line with bash:
#
#   %s            the test file            %t        a per-test temp prefix
#   %cir_stage    clang -fclangir -emit-cir + cir-opt (structured cir.for loops)
#   %cir_stage_flat   as above, then --cir-flatten-cfg (CFG form)
#   shmem-mlir-opt (also openshmem-opt, mlir-opt), FileCheck
#                 resolved to the project/toolchain binaries
#
# Usage: ./scripts/test_passes.sh [--toolchain <id>] [test.c ...]
# Environment overrides: BUILD_DIR, SHMEM_INC (OpenSHMEM headers),
#                        CLANG, CIR_OPT, FILECHECK.

set -uo pipefail
shopt -u patsub_replacement 2>/dev/null || true

TOOLCHAIN="${TOOLCHAIN:-incubator}"
TESTS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --toolchain) TOOLCHAIN="$2"; shift 2 ;;
    --help|-h) sed -n '2,20p' "$0"; exit 0 ;;
    *) TESTS+=("$1"); shift ;;
  esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${PROJECT_ROOT}/scripts/lib/toolchain.sh"
toolchain_resolve "${TOOLCHAIN}"

BUILD_DIR="${BUILD_DIR:-${TC_PROJECT_BUILD_DIR_DEFAULT}}"
SHMEM_OPT="${BUILD_DIR}/bin/shmem-mlir-opt"
CLANG="${CLANG:-${TC_CLANG}}"
CIR_OPT="${CIR_OPT:-${TC_CIR_OPT}}"
FILECHECK="${FILECHECK:-${TC_BIN_DIR}/FileCheck}"
SHMEM_INC="${SHMEM_INC:-$(ls -d "${PROJECT_ROOT}"/openshmem-runtime/SOS-*/include 2>/dev/null | head -n1)}"

for tool in "${SHMEM_OPT}" "${CLANG}" "${CIR_OPT}" "${FILECHECK}"; do
  if [[ ! -x "${tool}" ]]; then
    echo "ERROR: required tool not found: ${tool}" >&2
    exit 1
  fi
done
if [[ -z "${SHMEM_INC}" || ! -f "${SHMEM_INC}/shmem.h" ]]; then
  echo "ERROR: shmem.h not found; build SOS (./scripts/build_sos.sh) or set SHMEM_INC" >&2
  exit 1
fi

if [[ ${#TESTS[@]} -eq 0 ]]; then
  mapfile -t TESTS < <(ls "${PROJECT_ROOT}"/test/Dialect/*.mlir \
                          "${PROJECT_ROOT}"/test/Transforms/*.c \
                          "${PROJECT_ROOT}"/test/Conversion/CIRToOpenSHMEM/*.c \
                          "${PROJECT_ROOT}"/test/Conversion/OpenSHMEMToLLVM/{runtime-prefix,typenames-lower}.mlir)
fi

TMPDIR_T="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_T}"' EXIT

STAGE="${CLANG} -std=c99 -O0 -fclangir -emit-cir -I${SHMEM_INC}"
pass=0; fail=0; failed=()
for test in "${TESTS[@]}"; do
  name="$(basename "${test}")"; name="${name%.*}"
  t="${TMPDIR_T}/${name}"
  ok=1
  while IFS= read -r line; do
    cmd="${line#*RUN: }"
    cmd="${cmd//%cir_stage_flat/__STAGE_FLAT__}"
    cmd="${cmd//%cir_stage/__STAGE__}"
    cmd="${cmd//__STAGE_FLAT__/${STAGE} %s -o %t.cir && ${CIR_OPT} --cir-goto-solver --cir-flatten-cfg --cir-abi-lowering %t.cir}"
    cmd="${cmd//__STAGE__/${STAGE} %s -o %t.cir && ${CIR_OPT} --cir-goto-solver %t.cir}"
    cmd="${cmd//%s/${test}}"
    cmd="${cmd//%t/${t}}"
    # shmem-mlir-opt is this project's dialect-aware driver; older tests spell
    # it openshmem-opt or mlir-opt (lit would map these via tool substitution).
    cmd="$(sed -E 's#(^|[[:space:]|])(shmem-mlir-opt|openshmem-opt|mlir-opt)([[:space:]]|$)#\1__SHMEM_OPT__\3#g' <<<"${cmd}")"
    cmd="${cmd//__SHMEM_OPT__/${SHMEM_OPT}}"
    cmd="${cmd//FileCheck/${FILECHECK}}"
    if ! out="$(bash -o pipefail -c "${cmd}" 2>&1)"; then
      ok=0
      echo "--- ${name}: RUN line failed:"
      echo "    ${line#*RUN: }"
      echo "${out}" | tail -n 20 | sed 's/^/    /'
      break
    fi
  done < <(grep -E '^\s*//\s*RUN:' "${test}")
  if [[ ${ok} -eq 1 ]]; then
    echo "PASS: ${name}"; pass=$((pass + 1))
  else
    echo "FAIL: ${name}"; fail=$((fail + 1)); failed+=("${name}")
  fi
done

echo ""
echo "Pass tests: ${pass} passed, ${fail} failed"
[[ ${fail} -eq 0 ]]
