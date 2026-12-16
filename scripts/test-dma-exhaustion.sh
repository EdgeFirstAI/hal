#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Runs edgefirst-tensor's CMA-exhaustion test on its own. The test holds the
# whole CMA heap while it runs, and other CMA allocations on the system fail
# meanwhile. Exits 0 with a SKIPPED line where no CMA heap opens; fails when
# the test fails or does not run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "${ROOT}"
TEST=dma::tests::an_exhausted_cma_heap_falls_through_and_refuses_contiguous_images
HEAP=/dev/dma_heap/linux,cma
[ -e "${HEAP}" ] || HEAP=/dev/dma_heap/reserved
[ -e "${HEAP}" ] || HEAP=/dev/dma_heap/cma

skip() {
  echo "SKIPPED: ${TEST}: $1"
  exit 0
}

[[ "$(uname -s)" == Linux ]] || skip "needs Linux"
( : <>"${HEAP}" ) 2>/dev/null || skip "${HEAP} does not open"

out="$(cargo test -p edgefirst-tensor --lib -- --exact --ignored --test-threads=1 "${TEST}" 2>&1)" \
  || { echo "${out}"; echo "FAIL: ${TEST}"; exit 1; }
echo "${out}"
grep -q "test result: ok. 1 passed" <<<"${out}" || { echo "FAIL: ${TEST} did not run"; exit 1; }
if grep -q "SKIPPED: " <<<"${out}"; then
  skip "the test skipped itself"
fi
echo "PASS: ${TEST}"
