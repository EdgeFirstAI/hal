#!/usr/bin/env bash
# Open the Linux DMA system heap to the job user, check the DMA heaps, and arm
# the HAL_TEST_REQUIRE_DMA gate when the DMA tests must run.
#
# Makes the node world read-write when it can (root, or passwordless sudo) on
# a GitHub-hosted runner, then runs `hal-preflight dma-heap`
# (crates/test-env), which allocates, maps and reads back one page from each
# heap in turn. HAL_TEST_REQUIRE_DMA=1, which makes a DMA test that would skip
# fail (see crates/tensor/TESTING.md), is set when a heap allocates and when a
# heap is present but fails. A heap that refuses the job user permission is a
# warning, and no heap is a skip.
#
# Runs $HAL_PREFLIGHT when it is set, and otherwise builds hal-preflight from
# this checkout with cargo. Without either it checks nothing: each Rust test
# binary that uses the DMA gate makes the same check when it starts.
#
# Never fails the job itself: it prints the state and leaves the failing to the
# tests.
#
# Exports, via $GITHUB_ENV when it is set and to this shell otherwise:
#   HAL_TEST_REQUIRE_DMA=1   when a heap allocates or fails
#   HAL_CI_DMA_STATE=required|failing|denied|unavailable|unchecked|n/a
# Appends one line to $GITHUB_STEP_SUMMARY when it is set.
#
#   DMA_HEAP_NODE   heap to open to the job user (default /dev/dma_heap/system)
#   HAL_PREFLIGHT   a hal-preflight binary to run instead of building one
set -uo pipefail

node="${DMA_HEAP_NODE:-/dev/dma_heap/system}"

persist() {
    if [[ -n "${GITHUB_ENV:-}" ]]; then
        echo "$1=$2" >> "${GITHUB_ENV}"
    fi
    export "$1=$2"
}

report() {
    local state="$1" line="$2"
    persist HAL_CI_DMA_STATE "${state}"
    echo "dma-heap-setup: ${line}"
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        echo "${line}" >> "${GITHUB_STEP_SUMMARY}"
    fi
}

if [[ "$(uname -s)" != Linux* ]]; then
    report n/a "DMA: n/a (no DMA heap on $(uname -s))"
    exit 0
fi

# Permissions are changed on a GitHub-hosted runner only; elsewhere the
# script only probes.
if [[ ! -e "${node}" ]]; then
    echo "dma-heap-setup: ${node} does not exist"
elif [[ ! -r "${node}" || ! -w "${node}" ]] && [[ "${RUNNER_ENVIRONMENT:-}" != "github-hosted" ]]; then
    echo "dma-heap-setup: ${node} is not read-write for $(id -un); not changing permissions outside a GitHub-hosted runner"
elif [[ ! -r "${node}" || ! -w "${node}" ]]; then
    if [[ "$(id -u)" == 0 ]]; then
        chmod a+rw "${node}" || true
    elif command -v sudo > /dev/null 2>&1 && sudo -n true > /dev/null 2>&1; then
        sudo -n chmod a+rw "${node}" || true
    else
        echo "dma-heap-setup: ${node} is not read-write for $(id -un) and there is no passwordless sudo"
    fi
fi
ls -l "$(dirname "${node}")" || true

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Runs `hal-preflight dma-heap`; returns 127 when there is no way to run it.
preflight() {
    if [[ -n "${HAL_PREFLIGHT:-}" ]]; then
        "${HAL_PREFLIGHT}" dma-heap
    elif command -v cargo > /dev/null 2>&1 && [[ -f "${root}/crates/test-env/Cargo.toml" ]]; then
        CARGO_TARGET_DIR="${root}/target/preflight" cargo run --quiet --locked \
            --manifest-path "${root}/Cargo.toml" -p edgefirst-test-env --bin hal-preflight -- dma-heap
    else
        return 127
    fi
}

probe_output="$(preflight 2>&1)"
probe_status=$?
reason="$(printf '%s' "${probe_output}" | tail -n 1)"
reason="${reason:-hal-preflight exited with status ${probe_status}}"

case ${probe_status} in
    0)
        persist HAL_TEST_REQUIRE_DMA 1
        if [[ "${RUNNER_ENVIRONMENT:-}" == "github-hosted" ]]; then
            report required "DMA: required (${reason}, host-coherent)"
        else
            report required "DMA: required (${reason})"
        fi
        ;;
    3)
        echo "::warning::no permission to use a DMA heap; DMA tests skipped (${reason})"
        report denied "DMA: denied — DMA tests skipped (${reason})"
        ;;
    4)
        report unavailable "DMA: unavailable — DMA tests skipped (${reason})"
        ;;
    127)
        report unchecked "DMA: not checked here (no hal-preflight and no cargo); each test binary checks the heap when it starts"
        ;;
    *)
        persist HAL_TEST_REQUIRE_DMA 1
        report failing "DMA: failing — DMA tests run and fail (${reason})"
        ;;
esac
exit 0
