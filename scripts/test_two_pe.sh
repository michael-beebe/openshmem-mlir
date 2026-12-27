#!/bin/bash
set -euo pipefail

# Use a local CPU oshrun that propagates PE failures and cleans up on SIGTERM.
# The pipeline caller owns source, flags and executable provenance.
usage() {
  echo "Usage: $0 [--sos-dir DIR --clang PATH] {HelloWorld|PingPong|MaxReduce} [executable]" >&2
  echo "Comparing an executable requires both options and a matching oshcc -show." >&2
  exit 2
}

sos_dir=
clang=
while [[ $# -ge 2 ]]; do
  case "$1" in
    --sos-dir) sos_dir=$(realpath -e -- "$2") ;;
    --clang) clang=$(realpath -e -- "$2") ;;
    *) break ;;
  esac
  shift 2
done

[[ $# == 1 || $# == 2 ]] || usage
case "$1" in
  HelloWorld)
    source_file=hello_shmem.c
    expected=("Hello from PE 0 of 2" "Hello from PE 1 of 2")
    ;;
  PingPong)
    source_file=ping_pong.c
    expected=("PE 0: reply = 43" "PE 1: observed = 42")
    ;;
  MaxReduce)
    source_file=max_reduce.c
    expected=("PE 0: signed = 1 (rc = 0), unsigned = 4294967295 (rc = 0)"
              "PE 1: signed = 1 (rc = 0), unsigned = 4294967295 (rc = 0)")
    ;;
  *) usage ;;
esac

if [[ $# == 2 ]]; then
  executable=$(realpath -e -- "$2")
  [[ -f $executable && -x $executable ]] || {
    echo "Not an executable file: $executable" >&2
    exit 1
  }
fi

if [[ -n $sos_dir || -n $clang || $# == 2 ]]; then
  [[ -n $sos_dir && -n $clang ]] || usage
  oshcc="$sos_dir/bin/oshcc"
  oshrun="$sos_dir/bin/oshrun"
  export LD_LIBRARY_PATH="$sos_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  expansion=$("$oshcc" -show)
  compiler=${expansion%% *}
  if ! resolved=$(command -v -- "$compiler") || [[ ! $resolved -ef $clang ]]; then
    echo "Compiler mismatch: $oshcc uses $compiler, expected $clang" >&2
    exit 1
  fi
  echo "Using Clang: $clang" >&2
else
  oshcc=$(command -v oshcc) || { echo "oshcc not found in PATH" >&2; exit 127; }
  oshrun="$(dirname "$oshcc")/oshrun"
fi
echo "Using $oshcc and $oshrun" >&2

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f "$work"/{reference,expected,stdout,actual}; rmdir "$work"' EXIT

run() {
  echo "Running $1" >&2
  timeout -k 5s 60s "$oshrun" -n 2 "$1" > "$work/stdout" || {
    status=$?
    cat "$work/stdout" >&2
    if [[ $status == 124 ]]; then
      echo "Two-PE run timed out" >&2
    else
      echo "Two-PE run failed (status $status)" >&2
    fi
    exit "$status"
  }
  sort "$work/stdout" > "$work/actual"
  diff -u "$work/expected" "$work/actual"
  cat "$work/actual"
}

"$oshcc" "$root/test/EndToEnd/$1/$source_file" -o "$work/reference"
printf '%s\n' "${expected[@]}" > "$work/expected"
run "$work/reference"
if [[ $# == 2 ]]; then
  echo "Checking supplied executable output only; build provenance not verified." >&2
  run "$executable"
fi
