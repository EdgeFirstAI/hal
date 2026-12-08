#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Runs the known-issue audit on boards reached over SSH: cross-builds an audit
# bundle with scripts/on-target-bundle.sh, and for each board stops its CI
# runner service, deploys the bundle, runs scripts/known-issues-audit.sh,
# fetches the report, removes the bundle and starts the runner service again.
#
# Usage:
#   ./scripts/known-issues-sweep.sh <board>=<ssh-host> [<board>=<ssh-host>...]
#
# <board> is a board name from known-issues/probes.json. <ssh-host> is any
# host `ssh <host>` reaches.
#
# Env:
#   ISSUES        space-separated issue numbers to run (default: all)
#   IDS           space-separated probe ids to run (default: all)
#   ALLOW_HANG    1 to also run the probes marked hang_risk (default: 0)
#   RUN_AS_ROOT   1 to run the audit through `sudo -n` on a host whose SSH user
#                 is not root, for the probes that read the kernel log, debugfs
#                 or root-only devices (default: 0)
#   GLIBC         glibc floor for the build (default: the project floor)
#   SKIP_BUILD    1 to reuse the bundle of the last run (default: 0)
#   REMOTE_DIR    remote bundle dir (default: /tmp/hal-known-issues)
#   RUNNER_UNITS  glob of the systemd units to stop during the run
#                 (default: actions.runner.*.service)
#   OUT           local directory the reports are fetched into
#                 (default: target/known-issues-audit)
#
# A board whose runner is executing a job, or that another on-target run has
# locked, is reported as BUSY and left alone. The runner units a run stopped
# are enabled and started again when the run ends, however it ends, with one
# exception: when a probe left the board needing a reboot (the report carries
# `needs_reboot`), or an ALLOW_HANG=1 run was interrupted or ended without a
# readable report, the units stay disabled and the board is reported as NEEDS-REBOOT. Reboot it,
# check it, then enable the units by hand.
#
# Writes <OUT>/<board>/report.json and logs/. Exits
# non-zero when a board could not be audited or a runner unit did not come
# back.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

ISSUES="${ISSUES:-}"
IDS="${IDS:-}"
ALLOW_HANG="${ALLOW_HANG:-0}"
RUN_AS_ROOT="${RUN_AS_ROOT:-0}"
GLIBC="${GLIBC:-2.35}"
SKIP_BUILD="${SKIP_BUILD:-0}"
REMOTE_DIR="${REMOTE_DIR:-/tmp/hal-known-issues}"
RUNNER_UNITS="${RUNNER_UNITS:-actions.runner.*.service}"
RESULTS="${OUT:-${ROOT}/target/known-issues-audit}"
BUNDLES="${ROOT}/target/on-target-bundle"
# The lock scripts/on-target-test.sh takes on a host.
LOCK="/tmp/hal-ontarget.lock"

if [[ $# -eq 0 ]]; then
  echo "usage: $0 <board>=<ssh-host> [<board>=<ssh-host>...]" >&2
  exit 2
fi

ssh_q() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$@"; }

BOARDS=(); HOSTS=(); ARCHS=()
SUMMARY=()
overall=0
echo "==> probing $# host(s)"
for pair in "$@"; do
  board="${pair%%=*}"; host="${pair#*=}"
  if [[ "${pair}" != *=* || -z "${board}" || -z "${host}" ]]; then
    echo "error: '${pair}' is not <board>=<ssh-host>" >&2
    exit 2
  fi
  arch="$(ssh_q "${host}" uname -m 2>/dev/null)"
  case "${arch}" in
    aarch64|x86_64)
      printf '    %-14s %s\n' "${board}" "${arch}"
      BOARDS+=("${board}"); HOSTS+=("${host}"); ARCHS+=("${arch}") ;;
    "")
      printf '    %-14s unreachable\n' "${board}"
      SUMMARY+=("${board}|UNREACHABLE|-"); overall=1 ;;
    *)
      printf '    %-14s unsupported arch %s\n' "${board}" "${arch}"
      SUMMARY+=("${board}|BADARCH|${arch}"); overall=1 ;;
  esac
done
if [[ ${#BOARDS[@]} -eq 0 ]]; then
  echo "no usable hosts" >&2
  exit 1
fi

if [[ "${SKIP_BUILD}" != "1" ]]; then
  for arch in aarch64 x86_64; do
    needed=0
    for a in "${ARCHS[@]}"; do [[ "$a" == "${arch}" ]] && needed=1; done
    [[ ${needed} -eq 1 ]] || continue
    GLIBC="${GLIBC}" "${ROOT}/scripts/on-target-bundle.sh" audit "${arch}" "${BUNDLES}/audit-${arch}" || exit 1
  done
fi

HELD_HOST=""; HELD_OWNER=""; STOPPED_UNITS=""; KEEP_STOPPED=""

# Starts the runner units this run stopped on the held host, removes the
# bundle and releases the lock. Leaves the units disabled when KEEP_STOPPED
# holds the reason the board needs a reboot.
restore_host() {
  [[ -n "${HELD_HOST}" ]] || return 0
  local host="${HELD_HOST}" unit
  ssh_q "${host}" "rm -rf '${REMOTE_DIR}' 2>/dev/null || sudo -n rm -rf '${REMOTE_DIR}'" > /dev/null 2>&1
  for unit in ${STOPPED_UNITS}; do
    if [[ -n "${KEEP_STOPPED}" ]]; then
      echo "NEEDS-REBOOT: ${host}: ${KEEP_STOPPED}; runner unit ${unit} is left disabled." >&2
      echo "              After the reboot: systemctl enable --now ${unit}" >&2
      overall=1
    elif ssh_q "${host}" "\$( [ \"\$(id -u)\" = 0 ] || echo sudo -n ) systemctl enable --now '${unit}'" > /dev/null 2>&1 \
        && [[ "$(ssh_q "${host}" "systemctl is-active '${unit}'" 2>/dev/null)" == active ]]; then
      echo "    runner unit ${unit} is active again"
    else
      echo "ERROR: runner unit ${unit} on ${host} did not come back; start it by hand" >&2
      overall=1
    fi
  done
  ssh_q "${host}" "[ \"\$(cat '${LOCK}/owner' 2>/dev/null)\" = '${HELD_OWNER}' ] && rm -rf '${LOCK}'" > /dev/null 2>&1
  HELD_HOST=""; HELD_OWNER=""; STOPPED_UNITS=""; KEEP_STOPPED=""
  return 0
}
trap restore_host EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for i in "${!BOARDS[@]}"; do
  restore_host
  board="${BOARDS[$i]}"; host="${HOSTS[$i]}"; arch="${ARCHS[$i]}"
  echo
  echo "==> ${board} (${arch})"

  owner="$(hostname) pid $$ since $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  ssh_q "${host}" "mkdir '${LOCK}' 2>/dev/null || exit 3; echo '${owner}' > '${LOCK}/owner'"
  case $? in
    0) HELD_HOST="${host}"; HELD_OWNER="${owner}" ;;
    3) echo "BUSY: another on-target run holds ${LOCK}"
       SUMMARY+=("${board}|BUSY|another on-target run holds the board"); overall=1; continue ;;
    *) echo "SKIP: could not take ${LOCK}"
       SUMMARY+=("${board}|UNREACHABLE|lost while taking the lock"); overall=1; continue ;;
  esac

  if ssh_q "${host}" "pgrep -f '[R]unner.Worker' > /dev/null"; then
    echo "BUSY: the CI runner is executing a job"
    SUMMARY+=("${board}|BUSY|the CI runner is executing a job"); overall=1; continue
  fi
  units="$(ssh_q "${host}" "systemctl list-units --type=service --state=active --no-legend --plain '${RUNNER_UNITS}' | awk '{print \$1}'" 2>/dev/null | tr '\n' ' ')"
  stop_failed=0
  for unit in ${units}; do
    if ssh_q "${host}" "\$( [ \"\$(id -u)\" = 0 ] || echo sudo -n ) systemctl disable --now '${unit}'" > /dev/null 2>&1; then
      STOPPED_UNITS+="${unit} "
      echo "    stopped runner unit ${unit}"
    else
      echo "SKIP: could not stop runner unit ${unit}"
      stop_failed=1
    fi
  done
  if [[ ${stop_failed} -eq 1 ]]; then
    SUMMARY+=("${board}|SKIP|could not stop the CI runner"); overall=1; continue
  fi
  if ssh_q "${host}" "pgrep -f '[R]unner.Worker' > /dev/null"; then
    echo "BUSY: the CI runner started a job"
    SUMMARY+=("${board}|BUSY|the CI runner started a job"); overall=1; continue
  fi

  ssh_q "${host}" "rm -rf '${REMOTE_DIR}' && mkdir -p '${REMOTE_DIR}'"
  if ssh_q "${host}" "command -v rsync" > /dev/null 2>&1; then
    rsync -az --info=none "${BUNDLES}/audit-${arch}/" "${host}:${REMOTE_DIR}/"
  else
    tar -C "${BUNDLES}/audit-${arch}" -cf - . | ssh_q "${host}" "tar -C '${REMOTE_DIR}' -xf -"
  fi
  if [[ $? -ne 0 ]]; then
    echo "SKIP: bundle sync failed"
    SUMMARY+=("${board}|SYNCFAIL|-"); overall=1; continue
  fi

  args=(--board "${board}" --out "${REMOTE_DIR}/report")
  for n in ${ISSUES}; do args+=(--issue "${n}"); done
  for n in ${IDS}; do args+=(--id "${n}"); done
  [[ "${ALLOW_HANG}" == "1" ]] && args+=(--allow-hang)
  as_root=""
  [[ "${RUN_AS_ROOT}" == "1" ]] && as_root="\$( [ \"\$(id -u)\" = 0 ] || echo sudo -n )"
  [[ "${ALLOW_HANG}" == "1" ]] && KEEP_STOPPED="the hang-risk run did not finish"
  ssh_q "${host}" "${as_root} '${REMOTE_DIR}/scripts/known-issues-audit.sh' $(printf '%q ' "${args[@]}")"
  rc=$?

  out_dir="${RESULTS}/${board}"
  rm -rf "${out_dir}"; mkdir -p "${out_dir}"
  ssh_q "${host}" "tar -C '${REMOTE_DIR}/report' -cf - ." 2>/dev/null | tar -C "${out_dir}" -xf - 2>/dev/null
  if [[ ! -s "${out_dir}/report.json" ]]; then
    if [[ "${ALLOW_HANG}" == "1" ]]; then
      KEEP_STOPPED="the hang-risk run exited ${rc} without a report"
      SUMMARY+=("${board}|NEEDS-REBOOT|${KEEP_STOPPED}"); overall=1; continue
    fi
    SUMMARY+=("${board}|FAIL|the audit exited ${rc} without a report"); overall=1; continue
  fi
  if ! hung="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("needs_reboot", ""))' "${out_dir}/report.json" 2>/dev/null)"; then
    if [[ "${ALLOW_HANG}" == "1" ]]; then
      KEEP_STOPPED="the hang-risk run left a report that cannot be read"
      SUMMARY+=("${board}|NEEDS-REBOOT|${KEEP_STOPPED}"); overall=1; continue
    fi
    SUMMARY+=("${board}|FAIL|the report cannot be read"); overall=1; continue
  fi
  counts="$(python3 -c '
import json, sys
tally = {}
for r in json.load(open(sys.argv[1]))["results"]:
    tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
print(", ".join("%d %s" % (n, v) for v, n in sorted(tally.items())) or "no probes")' "${out_dir}/report.json")"
  if [[ -n "${hung}" ]]; then
    KEEP_STOPPED="probe ${hung} left the board needing a reboot"
    SUMMARY+=("${board}|NEEDS-REBOOT|${counts}"); overall=1; continue
  fi
  KEEP_STOPPED=""
  SUMMARY+=("${board}|DONE|${counts}")
  [[ ${rc} -eq 0 ]] || overall=1
done
restore_host

echo
echo "==> summary"
for line in "${SUMMARY[@]}"; do
  IFS='|' read -r board result detail <<< "${line}"
  printf '    %-14s %-12s %s\n' "${board}" "${result}" "${detail}"
done
echo "==> reports: ${RESULTS}/<board>/report.json"
exit ${overall}
