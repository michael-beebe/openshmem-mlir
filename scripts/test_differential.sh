#!/bin/bash
#
# Differential tests: does a pass change what the program computes?
#
# Each test/Differential/*.c is built natively (oshcc), through the MLIR pipeline
# with no optimization pass, and once per `// DIFF: <marker> | <passes>` line.
# Every build runs at several PE counts and must finish before the timeout and
# print exactly what the native build printed. The tests dump all local and
# symmetric data, guard elements included.
#
# <marker> keeps a test honest: the IR after the passes must contain it, or, as
# !marker, must not (the pass has to decline). ANY checks nothing.
#
# Usage: ./scripts/test_differential.sh [test.c ...]
# Environment: SHMEM_OPT (shmem-mlir-opt), TOOLCHAIN_BIN (clang, cir-opt,
#              mlir-translate, llc), CLANG_FLAGS, OSHCC, OSHRUN, NPES (default
#              "1 2 4"), TEST_TIMEOUT (seconds per run, default 60)

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/lib/multi_pe.sh"
if [[ -z "${SHMEM_OPT:-}" || -z "${TOOLCHAIN_BIN:-}" ]]; then
  source "${ROOT}/scripts/lib/toolchain.sh"
  toolchain_resolve "${TOOLCHAIN:-incubator}"
  SHMEM_OPT="${SHMEM_OPT:-${TC_PROJECT_BUILD_DIR_DEFAULT}/bin/shmem-mlir-opt}"
  TOOLCHAIN_BIN="${TOOLCHAIN_BIN:-${TC_BIN_DIR}}"
fi
SHMEM_INC="${SHMEM_INC:-$(cd "$(dirname "${OSHCC}")/../include" && pwd)}"
SRC="${ROOT}/test/Differential"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# compile <test.c> <passes> <stem>: the full pipeline, leaving <stem>.opt.mlir
compile() {
  local mid="--allow-unregistered-dialect"
  "${TOOLCHAIN_BIN}/clang" ${CLANG_FLAGS:-} -std=c99 -O0 -fclangir -emit-cir -w \
      -I"${SHMEM_INC}" -I"${SRC}" "$1" -o "$3.cir" &&
  "${TOOLCHAIN_BIN}/cir-opt" --cir-goto-solver "$3.cir" -o "$3.solved.cir" &&
  eval "\"${SHMEM_OPT}\" ${mid} --convert-cir-to-openshmem $2 \"$3.solved.cir\"" >"$3.opt.mlir" &&
  "${SHMEM_OPT}" ${mid} --cir-flatten-cfg --cir-abi-lowering \
      --convert-openshmem-to-llvm --cir-to-llvm --reconcile-unrealized-casts \
      "$3.opt.mlir" -o "$3.llvm.mlir" &&
  "${TOOLCHAIN_BIN}/mlir-translate" ${mid} --mlir-to-llvmir "$3.llvm.mlir" -o "$3.ll" &&
  "${TOOLCHAIN_BIN}/llc" -O2 -relocation-model=pic -filetype=obj "$3.ll" -o "$3.o" &&
  "${OSHCC}" -w -I"${SRC}" "$3.o" "${SRC}/driver.c" "${ROOT}"/runtime/*.c -o "$3.exe"
}

# check <label> <exe> <reference prefix>: run at every PE count and compare
check() {
  local np
  for np in ${NPES}; do
    rm -f "$2".pe*
    if ! DIFF_OUT="$2" run_pes "${np}" "$2" >"$2.err" 2>&1; then
      echo "FAIL: $1 np=${np} (crash or timeout)"; tail -n 5 "$2.err"; return 1
    fi
    cat "$2".pe* >"$2.out"
    if [[ -n "$3" ]] && ! diff "$3.${np}" "$2.out" >"$2.diff"; then
      echo "FAIL: $1 np=${np} (< native, > pipeline)"; head -n 8 "$2.diff"; [[ -z "${KEEP_DIFF:-}" ]] || cp "$2.diff" "${KEEP_DIFF}"; return 1
    fi
    [[ -n "$3" ]] || cp "$2.out" "$2.ref.${np}"
  done
  echo "PASS: $1"
}

TESTS=("$@")
if [[ ${#TESTS[@]} -eq 0 ]]; then
  for f in "${SRC}"/*.c; do [[ "${f}" == */driver.c ]] || TESTS+=("${f}"); done
fi
fail=0
for t in "${TESTS[@]}"; do
  name="$(basename "${t}" .c)"; stem="${TMP}/${name}"
  if ! "${OSHCC}" -w -O1 -I"${SRC}" "${t}" "${SRC}/driver.c" -o "${stem}.native" ||
     ! check "${name}: native" "${stem}.native" ""; then
    echo "FAIL: ${name}: no native reference"; fail=1; continue
  fi
  n=0
  while IFS= read -r line; do
    marker="${line%% |*}"; passes="${line#*| }"; n=$((n + 1)); s="${stem}.${n}"
    if ! compile "${t}" "${passes}" "${s}" 2>"${s}.log"; then
      echo "FAIL: ${name}: ${passes:-no passes} (compile)"; tail -n 8 "${s}.log"; fail=1; continue
    fi
    bad=""
    case "${marker}" in
      ANY) ;;
      '!'*) grep -q "${marker#!}" "${s}.opt.mlir" && bad="did not decline: found ${marker#!}" ;;
      *) grep -q "${marker}" "${s}.opt.mlir" || bad="did not fire: no ${marker}" ;;
    esac
    if [[ -n "${bad}" ]]; then echo "FAIL: ${name}: ${passes} (${bad})"; fail=1; continue; fi
    check "${name}: ${passes:-no passes}" "${s}.exe" "${stem}.native.ref" || fail=1
  done < <(echo "ANY | "; sed -n 's|^// DIFF: ||p' "${t}")
done
exit ${fail}
