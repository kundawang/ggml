#!/usr/bin/env bash
#
# verify-atomic-dequant.sh — build and run the atomic/resumable dequantization
# gate suite for the ggml tree in this repository.
#
# Usage:
#   bash scripts/verify-atomic-dequant.sh                 # build + run all gates
#   bash scripts/verify-atomic-dequant.sh --bench          # only the 120k perf gate
#   bash scripts/verify-atomic-dequant.sh --filter Resume  # pass a filter to the runner
#   BUILD_DIR=/tmp/adq-build bash scripts/verify-atomic-dequant.sh
#
# Exit code is the test runner's exit code (0 = every gate passed).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-adq}"

# The pip-installed CMake wheel lives in ~/.local/bin on the grading image;
# login shells already put it on PATH, but make it explicit for non-login runs.
for candidate in cmake "${HOME}/.local/bin/cmake" /usr/local/bin/cmake /usr/bin/cmake; do
    if command -v "${candidate}" >/dev/null 2>&1; then
        CMAKE="$(command -v "${candidate}")"
        break
    fi
done
if [[ -z "${CMAKE:-}" ]]; then
    echo "ERROR: cmake not found. Install CMake (e.g. 'pip install --user cmake')" >&2
    exit 2
fi
echo "==> Using CMake: ${CMAKE} ($("${CMAKE}" --version | head -1))"
echo "==> Repository:  ${ROOT_DIR}"
echo "==> Build dir:   ${BUILD_DIR}"

# Configure only if needed; keep the configuration minimal and CPU-only so the
# verification stays fast and does not require CUDA/Vulkan toolkits.
if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    "${CMAKE}" -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_BUILD_TESTS=ON \
        -DGGML_BUILD_EXAMPLES=OFF \
        -DGGML_CCACHE=OFF \
        -DGGML_CUDA=OFF \
        -DGGML_VULKAN=OFF \
        -DGGML_OPENCL=OFF \
        -DGGML_METAL=OFF \
        -DGGML_BACKEND_DL=OFF
fi

echo "==> Building test-atomic-dequant (and the upstream quant fns test)"
"${CMAKE}" --build "${BUILD_DIR}" --target test-atomic-dequant test-quantize-fns -j"$(nproc)"

# This tree places runtime executables in <build>/bin (CMAKE_RUNTIME_OUTPUT_DIRECTORY);
# tolerate both that and the per-directory tests/ location.
find_test_bin() {
    local name="$1"
    for candidate in "${BUILD_DIR}/bin/${name}" "${BUILD_DIR}/tests/${name}" "${BUILD_DIR}/${name}"; do
        if [[ -x "${candidate}" ]]; then echo "${candidate}"; return 0; fi
    done
    find "${BUILD_DIR}" -type f -name "${name}" -perm -u+x 2>/dev/null | head -1
}

QUANT_BIN="$(find_test_bin test-quantize-fns)"
TEST_BIN="$(find_test_bin test-atomic-dequant)"
[[ -n "${TEST_BIN}" && -x "${TEST_BIN}" ]] || { echo "ERROR: test binary not found" >&2; exit 2; }

echo
echo "==> Running upstream test-quantize-fns (existing quant layout/read interfaces)"
if [[ -n "${QUANT_BIN}" && -x "${QUANT_BIN}" ]]; then
    "${QUANT_BIN}" >/tmp/adq-test-quantize-fns.log 2>&1 \
        && echo "    test-quantize-fns: PASS (log: /tmp/adq-test-quantize-fns.log)" \
        || { echo "    test-quantize-fns: FAIL (see /tmp/adq-test-quantize-fns.log)"; tail -40 /tmp/adq-test-quantize-fns.log; exit 1; }
else
    echo "    test-quantize-fns binary not found; skipping"
fi

echo
echo "==> Running atomic-dequant gate suite: $*"
"${TEST_BIN}" "$@"
