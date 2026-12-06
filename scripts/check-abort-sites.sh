#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Checks that every `// ABORT:` comment in a crate's Rust sources outside
# tests/ is listed in that crate's ARCHITECTURE.md, and that every entry there
# names comments that exist.
#
# The list is the section headed "Calls that can still end the process". An
# entry is a list item that starts with a source path relative to the crate,
# in backticks, and carries "(N call)" or "(N calls)". The counts of a file's
# entries add up to the number of comments in that file.
#
# Prints each mismatch and exits 1; exits 0 when every list matches.
#
# Usage: scripts/check-abort-sites.sh [ROOT]
#   ROOT is the repository root; it defaults to this script's repository.
set -euo pipefail
ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

status=0
sites=0
files=0
for crate in "${ROOT}"/crates/*/; do
  crate="${crate%/}"
  name="${crate##*/}"
  doc="${crate}/ARCHITECTURE.md"

  report=$(
    {
      while IFS= read -r -d '' file; do
        n=$(grep -c '// ABORT:' "${file}" || true)
        if [[ ${n} -gt 0 ]]; then
          printf 'F\t%s\t%s\n' "${file#"${crate}"/}" "${n}"
        fi
      done < <(find "${crate}" -name '*.rs' -not -path '*/tests/*' -not -path '*/target/*' -print0)
      if [[ -f "${doc}" ]]; then
        awk '
          /^#+ Calls that can still end the process[[:space:]]*$/ { inside = 1; next }
          inside && /^#/ { inside = 0 }
          inside && /^- `/ {
            path = $0
            sub(/^- `/, "", path)
            sub(/`.*/, "", path)
            if (match($0, /\([0-9]+ calls?\)/)) {
              n = substr($0, RSTART + 1, RLENGTH - 2)
              sub(/ .*/, "", n)
              print "L\t" path "\t" n
            } else {
              print "N\t" path
            }
          }
        ' "${doc}"
      fi
    } | awk -F '\t' -v name="${name}" '
      $1 == "F" { found[$2] += $3; nfiles++; nsites += $3 }
      $1 == "L" { listed[$2] += $3 }
      $1 == "N" { print name "/ARCHITECTURE.md: entry for " $2 " has no \"(N calls)\" count" }
      END {
        for (p in found) {
          want = (p in listed) ? listed[p] : 0
          if (want != found[p]) {
            print name "/" p ": " found[p] " ABORT comments, " want " listed in " name "/ARCHITECTURE.md"
          }
        }
        for (p in listed) {
          if (!(p in found)) {
            print name "/ARCHITECTURE.md: " p " is listed with " listed[p] " calls but has no ABORT comment"
          }
        }
        print "COUNT\t" nsites + 0 "\t" nfiles + 0
      }
    '
  )

  while IFS= read -r line; do
    case "${line}" in
      COUNT*)
        sites=$((sites + $(printf '%s\n' "${line}" | cut -f2)))
        files=$((files + $(printf '%s\n' "${line}" | cut -f3)))
        ;;
      *)
        echo "${line}"
        status=1
        ;;
    esac
  done <<<"${report}"
done

if [[ ${status} -eq 0 ]]; then
  echo "check-abort-sites: ${sites} ABORT comments in ${files} files, every one listed"
fi
exit "${status}"
