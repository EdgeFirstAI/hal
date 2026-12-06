#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Runs edgefirst-tensor's SHM-full test in a user and mount namespace whose
# /dev/shm is a 1 MiB tmpfs. Exits 0 with a SKIPPED line where that namespace
# cannot be set up; fails when the test fails or does not run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "${ROOT}"
TEST=shm_creation_fails_cleanly_when_dev_shm_is_full
MOUNT='mount -t tmpfs -o size=1M tmpfs /dev/shm'

skip() {
  echo "SKIPPED: ${TEST}: $1"
  exit 0
}

[[ "$(uname -s)" == Linux ]] || skip "needs Linux"
command -v unshare >/dev/null 2>&1 || skip "unshare is not installed"
unshare -rm sh -c "${MOUNT}" >/dev/null 2>&1 \
  || skip "cannot mount a tmpfs over /dev/shm in a user and mount namespace"

exe="$(cargo test -p edgefirst-tensor --test alloc_failure --no-run --message-format=json \
  | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' | tail -n 1)"
[[ -x "${exe}" ]] || { echo "FAIL: no alloc_failure test executable"; exit 1; }

out="$(unshare -rm sh -c "${MOUNT} && exec \"\$0\" --ignored --exact \"\$1\"" "${exe}" "${TEST}" 2>&1)" \
  || { echo "${out}"; echo "FAIL: ${TEST}"; exit 1; }
echo "${out}"
grep -q "test result: ok. 1 passed" <<<"${out}" || { echo "FAIL: ${TEST} did not run"; exit 1; }
echo "PASS: ${TEST}"
