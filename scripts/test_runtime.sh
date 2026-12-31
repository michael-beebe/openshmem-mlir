#!/bin/bash
#
# Multi-PE tests of the runtime files in runtime/ (no MLIR toolchain needed):
# each test/Runtime/*.c is linked with both runtime files, run at several PE
# counts, and must exit 0 before the timeout. A hang (a mismatched collective)
# is a failure.
#
# Usage: ./scripts/test_runtime.sh [test.c ...]
# Environment: OSHCC, OSHRUN, NPES (default "1 2 4"), TEST_TIMEOUT (default 60 s)

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT}/scripts/lib/multi_pe.sh"

TESTS=("$@")
[[ ${#TESTS[@]} -gt 0 ]] || TESTS=("${ROOT}"/test/Runtime/*.c)
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
fail=0
for src in "${TESTS[@]}"; do
  name="$(basename "${src}" .c)"
  if ! "${OSHCC}" -w -O2 -I"${ROOT}/test/Runtime" "${src}" "${ROOT}"/runtime/*.c \
       -o "${TMP}/${name}" 2>"${TMP}/log"; then
    echo "FAIL: ${name} (compile)"; tail -n 20 "${TMP}/log"; fail=1; continue
  fi
  for np in ${NPES}; do
    if run_pes "${np}" "${TMP}/${name}" >"${TMP}/log" 2>&1; then
      echo "PASS: ${name} np=${np}"
    else
      echo "FAIL: ${name} np=${np}"; head -n 20 "${TMP}/log"; fail=1
    fi
  done
done
exit ${fail}
