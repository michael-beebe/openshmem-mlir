#!/bin/bash
# shellcheck shell=bash
# Shared by the multi-PE test scripts: locate oshcc/oshrun, run with a timeout.
_SOS_BIN="$(ls -d "${ROOT}"/openshmem-runtime/SOS-*/bin 2>/dev/null | head -n1)"
_find_osh() { if [[ -n "${_SOS_BIN}" && -x "${_SOS_BIN}/$1" ]]; then echo "${_SOS_BIN}/$1"; else command -v "$1"; fi; }
OSHCC="${OSHCC:-$(_find_osh oshcc)}"
OSHRUN="${OSHRUN:-$(_find_osh oshrun)}"
NPES="${NPES:-1 2 4}"
TEST_TIMEOUT="${TEST_TIMEOUT:-60}"
if [[ -z "${OSHCC}" || -z "${OSHRUN}" ]]; then
  echo "ERROR: oshcc/oshrun not found; run ./scripts/build_sos.sh or set OSHCC and OSHRUN" >&2
  exit 1
fi

# run_pes <np> <binary>: nonzero on failure or timeout. (macOS has no timeout(1).)
run_pes() {
  perl -e 'my $t = shift; my $p = fork; if (!$p) { setpgrp; exec @ARGV or exit 127 }
           $SIG{ALRM} = sub { kill "TERM", -$p; sleep 1; kill "KILL", -$p; print STDERR "TIMEOUT\n"; exit 124 };
           alarm $t; waitpid $p, 0; exit($? & 127 ? 1 : $? >> 8)' \
    "${TEST_TIMEOUT}" "${OSHRUN}" -np "$1" "$2" </dev/null
}
