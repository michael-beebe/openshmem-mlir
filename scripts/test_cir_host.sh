#!/bin/bash
set -euo pipefail

if [[ $# != 4 ]]; then
  echo "Usage: $0 PROJECT_BUILD LLVM_BUILD SOS_DIR NEW_OUTPUT_DIR" >&2
  exit 2
fi
project=$(realpath -e "$1")
llvm=$(realpath -e "$2")
sos=$(realpath -e "$3")
mkdir "$4"
out=$(realpath "$4")
cd "$(dirname "$0")/.."
driver=$project/bin/shmem-mlir-opt
check=$llvm/bin/FileCheck
"$driver" --help > "$out/help"
for pass in convert-cir-to-openshmem cir-to-llvm convert-openshmem-to-llvm; do
  grep -E "^[[:blank:]]+--$pass[[:blank:]]" "$out/help"
done
"$sos/bin/oshcc" -show
"$llvm/bin/clang" --version

# Compare the C signatures and call order, not local SSA numbering or
# Clang's noundef annotations. Retain ABI attributes such as signext.
signatures() {
  local records
  records=$(sed -En '/(declare |call ).*@shmem_/ {
    s/^.*call /call /
    s/ noundef//g
    s/ [@%][-_.a-zA-Z0-9]+([,)])/\1/g
    s/ -?[0-9]+([,)])/\1/g
    s/ #[0-9]+$//
    p
  }' "$1")
  sed -n '/^call /p' <<< "$records"
  sed -n '/^declare /p' <<< "$records" | sort
}

run() {
  local name=$1 src=$2 checks=$3 dir=$out/$1 base loc= lower=REWRITE
  local flags=()
  base=$(basename "$src" .c)
  if [[ $name == offset ]]; then
    flags+=(--ir-only)
    lower=LOWER
  elif [[ $name == HelloWorld ]]; then
    loc=,LOC
  fi
  sha256sum "$src"
  PROJECT_BUILD_DIR="$project" LLVM_BUILD="$llvm" CIR_TO_LLVM_TOOL="$driver" \
    CIR_TO_LLVM_PASSES=--cir-to-llvm \
    scripts/test_end_to_end.sh --sos-dir "$sos" --output-dir "$dir" \
      "${flags[@]}" "$src"
  local input=$dir/1.$base.mlir rewrite=$dir/2.$base.openshmem.mlir
  local mixed=$dir/3.$base.partial-llvm.mlir calls=$dir/4.$base.llvm-with-casts.mlir
  local ir=$dir/6.$base.ll
  local no_extra=(--implicit-check-not='call @shmem_' --implicit-check-not='call @printf('
    --implicit-check-not='openshmem.{{(init|finalize|barrier_all|my_pe|n_pes|region|c_get|c_put|c_max_reduce)}}')
  "$check" "$checks" "${no_extra[@]}" --check-prefixes="CIR$loc" < "$input"
  "$check" "$checks" "${no_extra[@]}" --check-prefixes="REWRITE$loc" < "$rewrite"
  if "$check" "$checks" --check-prefixes="REWRITE$loc" < "$input" 2>"$dir/bypass.err"; then
    echo "Unconverted $name input passed recognition checks" >&2
    exit 1
  fi
  grep -q 'expected string not found' "$dir/bypass.err"
  "$check" "$checks" "${no_extra[@]}" --check-prefixes="$lower$loc" < "$mixed"
  "$check" "$checks" "${no_extra[@]}" --check-prefixes="LLVM$loc" < "$calls"
  test -s "$dir/5.$base.llvm.mlir"
  if grep -E '(^|[[:space:]!#])openshmem\.|!cir\.|[[:space:]]cir\.[a-z]+ |unrealized_conversion_cast' \
      "$calls" "$dir/5.$base.llvm.mlir"; then
    echo "Incomplete lowering of $name" >&2
    exit 1
  fi
  "$llvm/bin/opt" -passes=verify -disable-output "$ir"
  "$sos/bin/oshcc" -S -emit-llvm "$src" -o "$dir/native.ll"
  signatures "$dir/native.ll" > "$dir/native.abi"
  signatures "$ir" > "$dir/converted.abi"
  diff -u "$dir/native.abi" "$dir/converted.abi"
  if [[ $name != HelloWorld ]]; then
    "$llvm/bin/opt" -S -passes=mem2reg "$ir" | "$check" "$checks" --check-prefix=IR
  fi
  if [[ $name != offset ]]; then
    scripts/test_two_pe.sh --sos-dir "$sos" --clang "$llvm/bin/clang" "$name" "$dir/9.$base"
  fi
}

probe=test/Conversion/CIRToOpenSHMEM/offset.c
run offset "$probe" "$probe"
mixed=test/Conversion/CIRToOpenSHMEM/mixed.mlir
"$driver" "$mixed" --openshmem-recognition --convert-cir-to-openshmem \
  -o "$out/mixed.mlir"
"$check" "$mixed" < "$out/mixed.mlir"
fixture=test/Conversion/CIRToOpenSHMEM/c-host.mlir
"$driver" "$fixture" --convert-cir-to-openshmem -o "$out/uses.mlir"
"$check" "$fixture" --implicit-check-not=openshmem.region \
  --implicit-check-not='cir.call @shmem_int_' \
  --implicit-check-not='openshmem.c_{{(put|get|max_reduce)}}' < "$out/uses.mlir"
"$driver" "$out/uses.mlir" --cir-to-llvm --convert-openshmem-to-llvm \
  -o "$out/uses.llvm.mlir"
"$check" "$fixture" --check-prefix=LLVM --implicit-check-not='llvm.call @shmem_' \
  < "$out/uses.llvm.mlir"
"$driver" "${fixture%.mlir}-invalid.mlir" --convert-cir-to-openshmem \
  --split-input-file --verify-diagnostics -o /dev/null
"$driver" test/Conversion/CIRToLLVM/bridges-invalid.mlir --cir-to-llvm \
  --split-input-file --verify-diagnostics -o /dev/null
"$driver" examples/2.hello_shmem.openshmem.mlir --cir-to-llvm \
  -o "$out/legacy.partial-llvm.mlir"
for input in "$out/legacy.partial-llvm.mlir" examples/3.hello_shmem.partial-llvm.mlir; do
  "$driver" "$input" --convert-openshmem-to-llvm --reconcile-unrealized-casts |
    "$check" test/EndToEnd/HelloWorld/hello.check --check-prefix=LEGACY \
      --implicit-check-not=unrealized_conversion_cast
done
run HelloWorld test/EndToEnd/HelloWorld/{hello_shmem.c,hello.check}
run PingPong test/EndToEnd/PingPong/{ping_pong.c,ping.check}
run MaxReduce test/EndToEnd/MaxReduce/{max_reduce.c,max.check}
