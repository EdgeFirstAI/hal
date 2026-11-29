#!/bin/sh
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# known-issue: https://github.com/EdgeFirstAI/hal/issues/337
# Links libedgefirst_tensor.so with GNU ld, with and without lld selected for
# the version script.
#
# Run from the repository root by scripts/known-issues-audit.sh, which sets
# KNOWN_ISSUE_MODE.

set -eu
if [ "$(uname -sm)" != "Linux aarch64" ]; then
  echo "known-issue-probe: skipped: not an aarch64 Linux host"
  exit 0
fi
mode="${KNOWN_ISSUE_MODE:-on}"
linker=$(cc -Wl,--version 2>&1 | grep -m 1 -E '^(GNU ld|GNU gold|LLD|mold)' || true)
echo "known-issue-note: $(rustc --version); cc links with: ${linker:-unknown}"
case "$linker" in
  "GNU ld"*) ;;
  *)
    echo "known-issue-probe: skipped: cc does not link with GNU ld"
    exit 0
    ;;
esac
if ! command -v ld.lld >/dev/null 2>&1; then
  echo "known-issue-probe: skipped: lld is not installed"
  exit 0
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/known-issue-version-script.XXXXXX")
trap 'rm -rf "$out"' EXIT
unset CARGO_ENCODED_RUSTFLAGS RUSTFLAGS EF_SKIP_VERSION_SCRIPT
if [ "$mode" = off ]; then
  CARGO_ENCODED_RUSTFLAGS="-Clink-arg=-Wl,--version-script=$PWD/crates/tensor-capi/exports.map" \
    cargo build --release --manifest-path crates/tensor-capi/Cargo.toml \
    --target aarch64-unknown-linux-gnu --target-dir "$out"
else
  cargo build --release --manifest-path crates/tensor-capi/Cargo.toml \
    --target aarch64-unknown-linux-gnu --target-dir "$out"
fi
lib="$out/aarch64-unknown-linux-gnu/release/libedgefirst_tensor.so"
echo "known-issue-note: linked by: $(readelf -p .comment "$lib" 2>/dev/null | grep -o 'Linker: [^ ]* [^ ]*' | head -n 1)"
echo "known-issue-metric: exported_symbols=$(nm -D --defined-only "$lib" | wc -l | tr -d ' ')"
echo "known-issue-metric: exported_symbols_outside_ef=$(nm -D --defined-only "$lib" | awk '{print $NF}' | grep -vc '^ef_' || true)"
