#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Checks that every #[pymethods] and #[pyfunction] attribute, path-qualified
# or with arguments, is directly preceded by #[py_guard] on the line above.
# Prints file:line for each one that is not and exits 1; exits 0 when all are
# guarded.
#
# Usage: scripts/check-py-guard.sh [FILE...]
#   With no FILE, scans the Rust sources under crates/python-*/src.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -gt 0 ]]; then
  files=("$@")
else
  files=()
  while IFS= read -r f; do
    files+=("${f}")
  done < <(find "${ROOT}"/crates/python-*/src -name '*.rs' | sort)
fi

status=0
for file in "${files[@]}"; do
  if ! awk -v file="${file}" '
    /^[[:space:]]*#\[([A-Za-z0-9_]+::)*(pymethods|pyfunction)([^A-Za-z0-9_]|$)/ {
      if (prev !~ /^[[:space:]]*#\[py_guard\][[:space:]]*$/) {
        print file ":" NR ": " $0 " is not preceded by #[py_guard]"
        bad = 1
      }
    }
    { prev = $0 }
    END { exit bad }
  ' "${file}"; then
    status=1
  fi
done

if [[ ${status} -eq 0 ]]; then
  echo "check-py-guard: ${#files[@]} files, every entry point guarded"
fi
exit "${status}"
