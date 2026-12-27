#!/bin/bash
set -euo pipefail

# Use a local CPU oshrun that propagates PE failures and cleans up on SIGTERM.
# With a converted executable, check it against the same freshly built reference.
usage() {
  echo "Usage: $0 {HelloWorld|PingPong|MaxReduce} [converted-executable]" >&2
  exit 2
}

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

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f "$work"/{reference,expected,stdout,actual}; rmdir "$work"' EXIT

run() {
  echo "Running $1" >&2
  timeout -k 5s 60s oshrun -n 2 "$1" > "$work/stdout" || {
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

oshcc "$root/test/EndToEnd/$1/$source_file" -o "$work/reference"
printf '%s\n' "${expected[@]}" > "$work/expected"
run "$work/reference"
if [[ $# == 2 ]]; then
  converted=$(realpath -e -- "$2")
  run "$converted"
fi
