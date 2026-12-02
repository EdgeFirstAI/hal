#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Checks that the known-issue tags in the tracked files, the ISSUES.md index,
# the probe manifest and the issue tracker agree. Prints a PASS line for each check that holds and a
# WARN line for each problem found, as a warning annotation under GitHub Actions.
# Exits 0 whatever it finds.
#
# Usage: scripts/check-known-issues.sh [--offline]
#   --offline   skip the checks that query GitHub
#
# Env:
#   KNOWN_ISSUES_REPO      owner/name of the issue tracker (default: EdgeFirstAI/hal)
#   KNOWN_ISSUES_EXCLUDE   space-separated paths not scanned for tags
#                          (default: ISSUES.md CHANGELOG.md CONTRIBUTING.md
#                          .github/ISSUE_TEMPLATE scripts/check-known-issues.sh)
#   GH_TOKEN               token for the online checks (CI: github.token)
set -uo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "${ROOT}"

OFFLINE=0
for arg in "$@"; do
  case "${arg}" in
    --offline) OFFLINE=1 ;;
    *) echo "usage: $0 [--offline]" >&2; exit 2 ;;
  esac
done

WARNINGS=0
pass() { echo "PASS $*"; }
# warn <file> <line> <message>; file and line may be empty.
warn() {
  local file="$1" line="$2" params=""; shift 2
  WARNINGS=$((WARNINGS + 1))
  if [[ "${GITHUB_ACTIONS:-}" == "true" ]]; then
    [[ -n "${file}" ]] && params=" file=${file}"
    [[ -n "${line}" ]] && params="${params},line=${line}"
    echo "::warning${params}::$*"
  else
    echo "WARN $*"
  fi
}
finish() { echo "${WARNINGS} warning(s)"; exit 0; }

REPO="${KNOWN_ISSUES_REPO:-EdgeFirstAI/hal}"
if [[ ! "${REPO}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  warn "" "" "issue tracker: KNOWN_ISSUES_REPO is not owner/name (got '${REPO}')"
  finish
fi
PREFIX="https://github.com/${REPO}/issues/"
PREFIX_RE="https://github\\.com/${REPO//./\\.}/issues/"
INDEX="ISSUES.md"
EXCLUDE="${KNOWN_ISSUES_EXCLUDE:-ISSUES.md CHANGELOG.md CONTRIBUTING.md .github/ISSUE_TEMPLATE scripts/check-known-issues.sh}"

WORK="$(mktemp -d)"; trap 'rm -rf "${WORK}"' EXIT

pathspec=(.)
for p in ${EXCLUDE}; do pathspec+=(":(exclude)${p}"); done

# Every line that mentions the tag: path<TAB>line<TAB>text
git grep -n -I -F 'known-issue:' -- "${pathspec[@]}" \
  | awk '{ i = index($0, ":"); r = substr($0, i + 1); j = index(r, ":");
           printf "%s\t%s\t%s\n", substr($0, 1, i - 1), substr(r, 1, j - 1), substr(r, j + 1) }' \
  > "${WORK}/lines" || true
TAG_RE="^[[:space:]]+${PREFIX_RE}([0-9]+)[[:space:]]*(-->)?[[:space:]]*\$"
ROW_RE="\(${PREFIX_RE}([0-9]+)\)"

# 1. Tag format. The value after "known-issue:" must be exactly the issue URL,
#    optionally followed by a Markdown comment closer.
: > "${WORK}/tags"; bad=0
while IFS=$'\t' read -r path line text; do
  value="${text#*known-issue:}"
  if [[ "${value}" =~ ${TAG_RE} ]]; then
    printf '%s\t%s\n' "${BASH_REMATCH[1]}" "${path}" >> "${WORK}/tags"
  else
    warn "${path}" "${line}" "tag format: ${path}:${line}: expected 'known-issue: ${PREFIX}<N>'"
    bad=1
  fi
done < "${WORK}/lines"
[[ ${bad} -eq 0 ]] && pass "tag format: $(wc -l < "${WORK}/lines" | tr -d ' ') tags well formed"
sort -u "${WORK}/tags" -o "${WORK}/tags"               # number<TAB>path
cut -f1 "${WORK}/tags" | sort -u > "${WORK}/tagged"    # numbers

# Index rows: number<TAB>path, one line per listed path; "none" lists no path.
if [[ ! -f "${INDEX}" ]]; then
  if [[ -s "${WORK}/tagged" ]]; then
    warn "" "" "index: ${INDEX} is missing but the code carries tags"
  else
    pass "index: no ${INDEX} and no tags"
  fi
  finish
fi
: > "${WORK}/rows"; : > "${WORK}/rownums"; badrow=0
while IFS= read -r row; do
  [[ "${row}" == \|* ]] || continue
  first="$(cut -d'|' -f2 <<< "${row}")"
  [[ "${first}" == *"/issues/"* ]] || continue
  if [[ ! "${first}" =~ ${ROW_RE} ]]; then
    warn "${INDEX}" "" "index: row does not link an issue in ${REPO}: ${first}"
    badrow=1; continue
  fi
  n="${BASH_REMATCH[1]}"
  echo "${n}" >> "${WORK}/rownums"
  code="$(awk -F'|' '{print $(NF-1)}' <<< "${row}")"
  paths="$(grep -o '`[^`]*`' <<< "${code}" | tr -d '`' || true)"
  if [[ -z "${paths}" && "${code}" != *none* ]]; then
    warn "${INDEX}" "" "index: #${n}: Code column must list backticked paths or 'none'"
    badrow=1
  fi
  while IFS= read -r p; do
    [[ -n "${p}" ]] && printf '%s\t%s\n' "${n}" "${p}" >> "${WORK}/rows"
  done <<< "${paths}"
done < "${INDEX}"
sort -u "${WORK}/rows" -o "${WORK}/rows"
sort "${WORK}/rownums" > "${WORK}/rownums.sorted"
sort -u "${WORK}/rownums" > "${WORK}/indexed"
[[ ${badrow} -eq 0 ]] && pass "index: $(wc -l < "${WORK}/indexed" | tr -d ' ') rows parsed"

# 2. Every tagged issue has a row.
missing="$(comm -23 "${WORK}/tagged" "${WORK}/indexed")"
if [[ -n "${missing}" ]]; then
  for n in ${missing}; do warn "${INDEX}" "" "index: #${n} is tagged in the code but has no row in ${INDEX}"; done
else
  pass "index: every tagged issue has a row"
fi

# 3. Each row's Code column names exactly the files that carry its tag.
drift=0
while IFS=$'\t' read -r n p; do
  warn "${p}" "" "sites: #${n}: ${p} carries the tag but is not in its ${INDEX} row"; drift=1
done < <(comm -23 "${WORK}/tags" "${WORK}/rows")
while IFS=$'\t' read -r n p; do
  if [[ -e "${p}" ]]; then
    warn "${INDEX}" "" "sites: #${n}: ${INDEX} lists ${p}, which carries no tag for it"
  else
    warn "${INDEX}" "" "sites: #${n}: ${INDEX} lists ${p}, which does not exist"
  fi
  drift=1
done < <(comm -13 "${WORK}/tags" "${WORK}/rows")
[[ ${drift} -eq 0 ]] && pass "sites: every row matches the tagged files"

# 4. No issue in two rows.
dups="$(uniq -d "${WORK}/rownums.sorted")"
if [[ -n "${dups}" ]]; then
  for n in ${dups}; do warn "${INDEX}" "" "index: #${n} has more than one row"; done
else
  pass "index: no duplicate rows"
fi

# 5. Every row has a probe in the manifest, and every probe's issue has a row.
PROBES="known-issues/probes.json"
if [[ -f "${PROBES}" ]]; then
  grep -o '"issue": *[0-9][0-9]*' "${PROBES}" | grep -o '[0-9][0-9]*$' | sort -u > "${WORK}/probed" || true
  drift=0
  for n in $(comm -23 "${WORK}/indexed" "${WORK}/probed"); do
    warn "${PROBES}" "" "probes: #${n} has a row in ${INDEX} but no probe in ${PROBES}"; drift=1
  done
  for n in $(comm -13 "${WORK}/indexed" "${WORK}/probed"); do
    warn "${PROBES}" "" "probes: ${PROBES} has a probe for #${n}, which has no row in ${INDEX}"; drift=1
  done
  [[ ${drift} -eq 0 ]] && pass "probes: every row has a probe"
fi

if [[ ${OFFLINE} -eq 1 ]]; then
  echo "SKIP online checks (--offline)"
  finish
fi

# 6. Every referenced number is an open issue labelled known-issue.
if ! gh issue list --repo "${REPO}" --label known-issue --state all --limit 1000 \
    --json number,state --jq '.[] | "\(.number)\t\(.state)"' > "${WORK}/remote"; then
  warn "" "" "tracker: cannot list known-issue issues in ${REPO}"
  finish
fi
sort -u "${WORK}/remote" -o "${WORK}/remote"
sort -u "${WORK}/tagged" "${WORK}/indexed" > "${WORK}/referenced"
bad=0
for n in $(cat "${WORK}/referenced"); do
  state="$(awk -F'\t' -v n="${n}" '$1 == n {print $2}' "${WORK}/remote")"
  if [[ "${state}" == "OPEN" ]]; then continue; fi
  if [[ "${state}" == "CLOSED" ]]; then
    warn "" "" "tracker: #${n} is closed; remove its tags and ${INDEX} row, or reopen it"
  elif kind="$(gh api "repos/${REPO}/issues/${n}" --jq 'if .pull_request then "a pull request" else "an issue without the known-issue label" end' 2>/dev/null)"; then
    warn "" "" "tracker: #${n} is ${kind}"
  else
    warn "" "" "tracker: #${n} does not exist in ${REPO}"
  fi
  bad=1
done
[[ ${bad} -eq 0 ]] && pass "tracker: every referenced issue is open and labelled known-issue"

# 7. Every open known-issue has a row.
unlisted="$(awk -F'\t' '$2 == "OPEN" {print $1}' "${WORK}/remote" | sort -u | comm -23 - "${WORK}/indexed")"
if [[ -n "${unlisted}" ]]; then
  for n in ${unlisted}; do warn "${INDEX}" "" "index: open known-issue #${n} has no row in ${INDEX}"; done
else
  pass "index: every open known-issue has a row"
fi

finish
