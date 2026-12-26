#!/bin/bash

# Comprehensive OpenSHMEM MLIR Conversion Test Script
# Tests the complete pipeline: CIR → OpenSHMEM MLIR → LLVM MLIR

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Parse command line arguments
usage() {
        local script_name
        script_name="$(basename "$0")"
        cat <<EOF
Usage: ./${script_name} [options]

Options:
    --toolchain <id>  Select LLVM toolchain (upstream, incubator, or auto)
    --verbose, -v     Enable verbose conversion output
    --help, -h        Show this help message

Environment overrides:
    TOOLCHAIN         Default toolchain selection (defaults to incubator)
    BUILD_DIR         Project build directory (defaults to helper-provided path)
EOF
}

VERBOSE=0
TOOLCHAIN="${TOOLCHAIN:-incubator}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verbose|-v)
            VERBOSE=1
            shift
            ;;
        --toolchain)
            if [[ -z "${2:-}" ]]; then
                echo "ERROR: --toolchain requires an argument" >&2
                usage >&2
                exit 1
            fi
            TOOLCHAIN="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        --*)
            echo "ERROR: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            echo "ERROR: Unexpected positional argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# Get the project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${PROJECT_ROOT}/scripts/lib/toolchain.sh"

if [[ "${TOOLCHAIN}" == "auto" ]]; then
    DETECTED_TOOLCHAIN=""
    for candidate in incubator upstream; do
        toolchain_resolve "${candidate}"
        if [[ -x "${TC_CLANG}" ]]; then
            TOOLCHAIN="${candidate}"
            DETECTED_TOOLCHAIN="${candidate}"
            break
        fi
    done
    if [[ -z "${DETECTED_TOOLCHAIN}" ]]; then
        echo "ERROR: --toolchain auto could not find a usable clang toolchain." >&2
        echo "Run ./scripts/build_toolchain.sh --toolchain <id> first." >&2
        exit 1
    fi
else
    toolchain_require "${TOOLCHAIN}"
fi

toolchain_resolve "${TOOLCHAIN}"

DEFAULT_BUILD_DIR="${TC_PROJECT_BUILD_DIR_DEFAULT}"
ENV_BUILD_DIR="${BUILD_DIR:-}"
BUILD_DIR="${ENV_BUILD_DIR:-${DEFAULT_BUILD_DIR}}"
TEST_DIR="${PROJECT_ROOT}/test"
SHMEM_MLIR_OPT_CANDIDATES=(
    "${BUILD_DIR}/bin/shmem-mlir-opt"
    "${BUILD_DIR}/tools/shmem-mlir-opt/shmem-mlir-opt"
)
SHMEM_MLIR_OPT=""
for candidate in "${SHMEM_MLIR_OPT_CANDIDATES[@]}"; do
    if [[ -x "${candidate}" ]]; then
        SHMEM_MLIR_OPT="${candidate}"
        break
    fi
done
if [[ -z "${SHMEM_MLIR_OPT}" ]]; then
    SHMEM_MLIR_OPT="${SHMEM_MLIR_OPT_CANDIDATES[0]}"
fi

LLVM_BUILD_DIR="${TC_BIN_DIR%/bin}"
echo "Using LLVM toolchain (${TOOLCHAIN}): ${LLVM_BUILD_DIR}"
echo "Using project build       : ${BUILD_DIR}"
echo ""

echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║   OpenSHMEM MLIR Comprehensive Conversion Test Suite       ║${NC}"
echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo ""

if [[ ${VERBOSE} -eq 1 ]]; then
    echo -e "${CYAN}Verbose mode: ON${NC}"
    echo ""
fi

# Check if shmem-mlir-opt exists
if [[ ! -x "${SHMEM_MLIR_OPT}" ]]; then
    echo -e "${RED}Error: shmem-mlir-opt not found${NC}"
    echo "Please build the project first: ./scripts/build_openshmem_mlir.sh"
    echo "Checked the following locations:"
    for candidate in "${SHMEM_MLIR_OPT_CANDIDATES[@]}"; do
        echo "  - ${candidate}"
    done
    exit 1
fi

if ! driver_help=$("${SHMEM_MLIR_OPT}" --help); then
    echo "Error: failed to query ${SHMEM_MLIR_OPT} --help" >&2
    exit 1
fi

has_pass() {
    [[ "${driver_help}" =~ (^|$'\n')[[:blank:]]*"$1"([[:space:]]|$) ]]
}

if ! has_pass --convert-openshmem-to-llvm; then
    echo "Error: ${SHMEM_MLIR_OPT} does not register --convert-openshmem-to-llvm" >&2
    exit 1
fi

# Test counters
total_tests=0
passed_tests=0
failed_tests=0
missing_suites=0

# Function to run a test
run_test() {
    local test_file="$1"
    local pass_flags=("$2")
    local test_name="$(basename "${test_file}")"
    if [[ "${test_name}" == *-invalid.mlir ]]; then
        pass_flags+=(--split-input-file --verify-diagnostics)
    fi
    
    total_tests=$((total_tests + 1))
    
    # Run the test
    local output
    if output=$("${SHMEM_MLIR_OPT}" "${test_file}" "${pass_flags[@]}" 2>&1); then
        echo -e "  ${GREEN}✓${NC} ${test_name}"
        
        # If verbose mode, show before and after
        if [[ ${VERBOSE} -eq 1 ]]; then
            echo ""
            echo -e "    ${CYAN}━━━ Input MLIR ━━━${NC}"
            cat "${test_file}" | head -30
            if [[ $(wc -l < "${test_file}") -gt 30 ]]; then
                echo -e "    ${CYAN}... ($(wc -l < "${test_file}") total lines, showing first 30) ...${NC}"
            fi
            echo ""
            echo -e "    ${CYAN}━━━ Converted MLIR ━━━${NC}"
            echo "${output}" | head -30
            if [[ $(echo "${output}" | wc -l) -gt 30 ]]; then
                echo -e "    ${CYAN}... ($(echo "${output}" | wc -l) total lines, showing first 30) ...${NC}"
            fi
            echo ""
        fi
        
        passed_tests=$((passed_tests + 1))
    else
        echo -e "  ${RED}✗${NC} ${test_name}"
        
        # If verbose mode, show error
        if [[ ${VERBOSE} -eq 1 ]]; then
            echo ""
            echo -e "    ${RED}━━━ Error Output ━━━${NC}"
            echo "${output}"
            echo ""
        fi
        
        failed_tests=$((failed_tests + 1))
    fi
}

run_suite() {
    local suite_dir="${TEST_DIR}/Conversion/$1"
    local pass_flag="$2"
    local start_count="${total_tests}"
    local test_file

    for test_file in "${suite_dir}"/*.mlir; do
        [[ -f "${test_file}" ]] || continue
        run_test "${test_file}" "${pass_flag}"
    done
    if [[ ${total_tests} -eq ${start_count} ]]; then
        echo "Error: no conversion tests found in ${suite_dir}" >&2
        missing_suites=$((missing_suites + 1))
    fi
}

# Test Stage 1: CIR → OpenSHMEM MLIR Conversion
echo -e "${YELLOW}═══ Stage 1: CIR → OpenSHMEM MLIR Conversion ═══${NC}"
echo ""

if has_pass --convert-cir-to-openshmem; then
    run_suite CIRToOpenSHMEM --convert-cir-to-openshmem
else
    echo -e "${YELLOW}  Skipping CIR conversion tests: --convert-cir-to-openshmem unsupported by ${SHMEM_MLIR_OPT}${NC}"
fi

echo ""

# Test Stage 2: OpenSHMEM MLIR → LLVM MLIR Lowering
echo -e "${YELLOW}═══ Stage 2: OpenSHMEM MLIR → LLVM MLIR Lowering ═══${NC}"
echo ""

run_suite OpenSHMEMToLLVM --convert-openshmem-to-llvm

echo ""

# Summary
echo ""
echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
echo -e "${BLUE}                    Test Summary                           ${NC}"
echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
echo -e "  Total tests:  ${total_tests}"
echo -e "  ${GREEN}Passed:${NC}       ${passed_tests}"
echo -e "  ${RED}Failed:${NC}       ${failed_tests}"
echo ""

if [[ ${missing_suites} -ne 0 ]]; then
    echo "Error: ${missing_suites} supported conversion suite(s) had no tests" >&2
    exit 1
elif [[ ${failed_tests} -eq 0 ]]; then
    echo -e "${GREEN}✓ All tests passed!${NC}"
    echo ""
    if [[ ${VERBOSE} -eq 0 ]]; then
        echo -e "  ${CYAN}Tip: Run with --verbose to see conversion output${NC}"
    fi
    exit 0
else
    echo -e "${RED}✗ Some tests failed${NC}"
    exit 1
fi
