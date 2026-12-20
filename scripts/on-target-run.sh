#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Run HAL's full test suite on the board this runs on, from inside a tests
# bundle built by scripts/on-target-bundle.sh. scripts/on-target-test.sh runs
# it over ssh; the hardware-test workflow runs it on a self-hosted runner.
#
# Usage (from anywhere; the bundle is this script's parent directory):
#   <bundle>/scripts/on-target-run.sh <results-dir>
#
# Env:
#   FILTER                      test-name filter passed to every binary. It
#                               matches the test function name; a filter that
#                               matches nothing makes every binary run zero
#                               tests, reported as NO-TESTS.
#   HAL_BOARD_ENTRY             the board entry this run is for, recorded in
#                               summary.json for the fleet roll-up
#   HAL_ONTARGET_REQUIRE_GPU    1 to fail, as NO-GPU, on a board without a
#                               DRM render node
#   HAL_ONTARGET_REQUIRE_DMA    1 to fail, as NO-DMA, on a board where no DMA
#                               heap allocates, and to set
#                               HAL_TEST_REQUIRE_DMA=1 for every test
#   HAL_ONTARGET_TEST_THREADS   test threads per binary; unset uses libtest's
#                               default, one per CPU
#   HAL_ONTARGET_GDB            1 to run each test binary under `gdb -batch`,
#                               which prints every thread's backtrace and the
#                               loaded shared libraries with their addresses
#                               into the binary's log if the binary is killed
#                               by a signal or hangs
#   HAL_ONTARGET_GDB_TIMEOUT    seconds a binary may run under gdb before it
#                               counts as hung (default: 900). A hung binary
#                               gets SIGINT, which stops it in gdb for the
#                               backtraces, and SIGKILL 120 s later if gdb is
#                               still running
#
# Sets the test gates from what the board has: HAL_TEST_REQUIRE_GL with a
# render node, HAL_TEST_REQUIRE_G2D with libg2d.so.2,
# and HAL_TEST_REQUIRE_DMA when HAL_ONTARGET_REQUIRE_DMA=1 or the bundle's
# `tools/hal-preflight dma-heap` finds a heap that allocates or one that is
# present but fails. A heap that refuses permission is a warning, and no heap
# a skip.
#
# Writes one log per binary, check-single-home.log,
# test_two_library_user.log, test_codec_api.log, python-codec.log,
# capabilities.txt, diagnostics.txt (core pattern, core size limit, gdb,
# coredumpctl), summary.txt (`RESULT|detail`, one line) and summary.json into
# <results-dir>. A test binary killed by a signal also gets
# <binary>.crash.txt, with the signal and whatever backtrace coredumpctl or a
# core file and gdb can give. A binary that hangs under gdb gets
# <binary>.crash.txt with each thread's name, wait channel and kernel stack and
# the last kernel messages. Exits 0 on PASS, 1 on FAIL, NO-TESTS, NO-GPU or
# NO-DMA.
#
# Needs bash and the POSIX tools (awk, grep, sed, sort). python3 is used for
# the Python codec tests only, and only its standard library.

set -uo pipefail

BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="${1:?usage: $0 <results-dir>}"
FILTER="${FILTER:-}"
REQUIRE_GPU="${HAL_ONTARGET_REQUIRE_GPU:-0}"
REQUIRE_DMA="${HAL_ONTARGET_REQUIRE_DMA:-0}"
THREADS_ARG=()
[[ -n "${HAL_ONTARGET_TEST_THREADS:-}" ]] && THREADS_ARG=(--test-threads="${HAL_ONTARGET_TEST_THREADS}")

rm -rf "${RESULTS}"
mkdir -p "${RESULTS}"
RESULTS="$(cd "${RESULTS}" && pwd)"
cd "${BUNDLE}"

arch="$(uname -m)"
heaps="$(ls /dev/dma_heap 2>/dev/null | tr '\n' ',')"
render="$(ls /dev/dri 2>/dev/null | grep -c render)"
galcore="$([[ -e /dev/galcore ]] && echo yes || echo no)"
neutron="$([[ -e /dev/neutron0 ]] && echo yes || echo no)"
caps="dma_heap=${heaps:-none} render=${render} galcore=${galcore} neutron=${neutron}"
echo "${caps}" > "${RESULTS}/capabilities.txt"
echo "    ${caps}"

# Lets test binaries dump core, and records what the board offers for crash
# backtraces.
ulimit -c unlimited 2>/dev/null || true
have_gdb="$(command -v gdb >/dev/null 2>&1 && echo yes || echo no)"
have_coredumpctl="$(command -v coredumpctl >/dev/null 2>&1 && echo yes || echo no)"
diag="core_pattern=$(cat /proc/sys/kernel/core_pattern 2>/dev/null || echo unknown) core_limit=$(ulimit -c) gdb=${have_gdb} coredumpctl=${have_coredumpctl}"
echo "${diag}" > "${RESULTS}/diagnostics.txt"
echo "    ${diag}"
DEBUGGER=()
if [[ "${HAL_ONTARGET_GDB:-0}" == "1" ]]; then
  if [[ "${have_gdb}" == yes ]]; then
    DEBUGGER=(gdb -q -batch -return-child-result -ex run -ex "thread apply all bt" \
      -ex "info sharedlibrary" --args)
  else
    echo "    HAL_ONTARGET_GDB=1 but the board has no gdb"
  fi
fi

# Writes <results>/<name>.crash.txt for a test binary `bin` (pid `pid`) that
# exited with status `rc` > 128.
collect_crash() {
  local bin="$1" pid="$2" rc="$3"
  local name out core
  name="$(basename "${bin}")"
  out="${RESULTS}/${name}.crash.txt"
  echo "${name} (pid ${pid}) was killed by signal $((rc - 128))" > "${out}"
  if [[ "${have_coredumpctl}" == yes ]]; then
    # Retries for up to 10 s while systemd-coredump records the dump.
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      if coredumpctl --no-pager info "${pid}" >> "${out}" 2>&1; then
        break
      fi
      sleep 1
    done
  fi
  for core in "core.${pid}" core; do
    [[ -f "${core}" ]] || continue
    if [[ "${have_gdb}" == yes ]]; then
      gdb -q -batch -ex "thread apply all bt" -ex "info sharedlibrary" "${bin}" "${core}" \
        >> "${out}" 2>&1
      rm -f "${core}"
    else
      echo "core file ${BUNDLE}/${core} left on the board; no gdb to read it" >> "${out}"
    fi
    break
  done
}

GDB_TIMEOUT="${HAL_ONTARGET_GDB_TIMEOUT:-900}"

# Prints the pids of the processes whose parent is `parent`.
children_of() {
  local parent="$1" stat ppid
  for stat in /proc/[0-9]*/stat; do
    read -r _ ppid _ < <(sed 's/.*) //' "${stat}" 2>/dev/null) || continue
    [[ "${ppid}" == "${parent}" ]] && basename "$(dirname "${stat}")"
  done
  return 0
}

# Handles test binary `name` still running under gdb (pid `gdb_pid`) after
# GDB_TIMEOUT seconds: writes <results>/<name>.crash.txt, sends the binary
# SIGINT, and sends SIGKILL if it is still running 120 s later.
on_hang() {
  local name="$1" gdb_pid="$2" out="${RESULTS}/$1.crash.txt" child task
  for child in $(children_of "${gdb_pid}"); do
    {
      echo "${name} (pid ${child}) hung: still running after ${GDB_TIMEOUT} s"
      for task in /proc/"${child}"/task/*; do
        echo "--- thread ${task##*/} $(cat "${task}/comm" 2>/dev/null) wchan=$(cat "${task}/wchan" 2>/dev/null)"
        cat "${task}/stack" 2>/dev/null
      done
      echo "--- dmesg"
      dmesg 2>/dev/null | tail -n 100
    } > "${out}"
    kill -INT "${child}" 2>/dev/null
  done
  sleep 120 & nap=$!
  wait "${nap}"
  for child in $(children_of "${gdb_pid}"); do
    kill -KILL "${child}" 2>/dev/null
  done
}

extra_env=()
[[ "${render}" -gt 0 ]] && extra_env+=(HAL_TEST_REQUIRE_GL=1)
if compgen -G "/usr/lib/libg2d.so.2*" >/dev/null || compgen -G "/usr/lib/*/libg2d.so.2*" >/dev/null; then
  extra_env+=(HAL_TEST_REQUIRE_G2D=1)
fi

# Checks each DMA heap: allocates, maps and reads back one page.
dma_state=unavailable
dma_allocated=no
if [[ -x tools/hal-preflight ]]; then
  tools/hal-preflight dma-heap > "${RESULTS}/dma-heap.log" 2>&1
  case $? in
    0) dma_state=required; dma_allocated=yes ;;
    3) dma_state=denied ;;
    4) dma_state=unavailable ;;
    *) dma_state=failing ;;
  esac
else
  echo "the bundle has no tools/hal-preflight" > "${RESULTS}/dma-heap.log"
fi
dma_reason="$(tail -n 1 "${RESULTS}/dma-heap.log")"
dma_reason="${dma_reason:-hal-preflight printed no reason}"
if [[ "${REQUIRE_DMA}" == "1" || "${dma_state}" == required || "${dma_state}" == failing ]]; then
  extra_env+=(HAL_TEST_REQUIRE_DMA=1)
fi
if [[ "${dma_state}" == denied ]]; then
  echo "    WARNING: no permission to use a DMA heap; DMA tests skip (${dma_reason})"
fi
echo "    gates: ${extra_env[*]:-none} (dma ${dma_state}: ${dma_reason})"

# Writes summary.txt and summary.json.
write_summary() {
  local result="$1" detail="$2"
  echo "${result}|${detail}" > "${RESULTS}/summary.txt"
  local logs=("${RESULTS}"/*.log)
  [[ -e "${logs[0]}" ]] || logs=()
  # Passes the values to awk through the environment.
  SUMMARY_RESULT="${result}" SUMMARY_DETAIL="${detail}" SUMMARY_ARCH="${arch}" \
    SUMMARY_CAPS="${caps}" SUMMARY_DMA="${dma_state}" \
    SUMMARY_HOST="$(uname -n)" SUMMARY_MANIFEST="${BUNDLE}/MANIFEST" \
    awk '
      function json(s,    out, i, c) {
        out = ""
        for (i = 1; i <= length(s); i++) {
          c = substr(s, i, 1)
          if (c == "\\" || c == "\"") out = out "\\" c
          else if (c in control) out = out control[c]
          else out = out c
        }
        return "\"" out "\""
      }
      BEGIN {
        for (i = 1; i < 32; i++) control[sprintf("%c", i)] = sprintf("\\u%04x", i)
        manifest = ENVIRON["SUMMARY_MANIFEST"]
        while ((getline line < manifest) > 0) {
          if (line == "") continue
          eq = index(line, "=")
          key = eq ? substr(line, 1, eq - 1) : line
          if (!(key in bundle)) keys[++nkeys] = key
          bundle[key] = eq ? substr(line, eq + 1) : ""
        }
      }
      /^test result: [A-Za-z]+\. [0-9]+ passed; [0-9]+ failed; [0-9]+ ignored/ {
        passed += $4; failed += $6; ignored += $8
      }
      /SKIPPED/ { skipped++ }
      END {
        printf "{\n"
        printf "  \"result\": %s,\n", json(ENVIRON["SUMMARY_RESULT"])
        printf "  \"detail\": %s,\n", json(ENVIRON["SUMMARY_DETAIL"])
        printf "  \"arch\": %s,\n", json(ENVIRON["SUMMARY_ARCH"])
        printf "  \"capabilities\": %s,\n", json(ENVIRON["SUMMARY_CAPS"])
        printf "  \"dma\": %s,\n", json(ENVIRON["SUMMARY_DMA"])
        printf "  \"host\": %s,\n", json(ENVIRON["SUMMARY_HOST"])
        printf "  \"entry\": %s,\n", json(ENVIRON["HAL_BOARD_ENTRY"])
        printf "  \"runner\": %s,\n", json(ENVIRON["RUNNER_NAME"])
        printf "  \"tests\": {\"passed\": %d, \"failed\": %d, \"ignored\": %d, \"skipped\": %d},\n",
          passed, failed, ignored, skipped
        printf "  \"bundle\": {"
        for (k = 1; k <= nkeys; k++)
          printf "%s\n    %s: %s", (k > 1 ? "," : ""), json(keys[k]), json(bundle[keys[k]])
        printf "%s}\n}\n", (nkeys ? "\n  " : "")
      }
    ' /dev/null ${logs[@]+"${logs[@]}"} > "${RESULTS}/summary.json"
  return 0
}

if [[ "${REQUIRE_GPU}" == "1" && "${render}" -eq 0 ]]; then
  echo "     NO-GPU: no DRM render node, so every GPU test would skip"
  write_summary NO-GPU "no DRM render node (/dev/dri/renderD*); GPU tests cannot run"
  exit 1
fi
if [[ "${REQUIRE_DMA}" == "1" && "${dma_allocated}" != yes ]]; then
  echo "     NO-DMA: no DMA heap allocates (${dma_reason}); see dma-heap.log"
  write_summary NO-DMA "no DMA heap allocates (${dma_reason}); DMA tests cannot run"
  exit 1
fi

bins=()
for bin in bin/*; do
  [[ -f "${bin}" && -x "${bin}" ]] && bins+=("${bin}")
done
if [[ ${#bins[@]} -eq 0 ]]; then
  write_summary FAIL "bundle has no test binaries"
  exit 1
fi

pass=0; fail=0; failed_bins=(); ran_nothing=0
for bin in "${bins[@]}"; do
  name="$(basename "${bin}")"
  echo "  -- ${name}"
  log="${RESULTS}/${name}.log"
  # shellcheck disable=SC2086
  env EDGEFIRST_TESTDATA_DIR="${BUNDLE}/testdata" ${extra_env[@]+"${extra_env[@]}"} \
    ${DEBUGGER[@]+"${DEBUGGER[@]}"} "./${bin}" ${THREADS_ARG[@]+"${THREADS_ARG[@]}"} ${FILTER} \
    > "${log}" 2>&1 &
  pid=$!
  watchdog=""
  if [[ ${#DEBUGGER[@]} -gt 0 ]]; then
    (
      nap=""
      trap 'kill "${nap}" 2>/dev/null; exit 0' TERM
      sleep "${GDB_TIMEOUT}" & nap=$!
      wait "${nap}"
      on_hang "${name}" "${pid}"
    ) &
    watchdog=$!
  fi
  wait "${pid}"
  rc=$?
  if [[ -n "${watchdog}" ]]; then
    kill "${watchdog}" 2>/dev/null
    wait "${watchdog}" 2>/dev/null
  fi
  hung=no
  [[ -n "${watchdog}" && -f "${RESULTS}/${name}.crash.txt" ]] && hung=yes
  if [[ ${rc} -eq 0 && "${hung}" == no ]]; then
    pass=$((pass + 1))
    # Reports the skips of a binary that passed.
    if grep -q "SKIPPED" "${log}"; then
      echo "     ok, but $(grep -c "SKIPPED" "${log}") skipped"
    fi
    # Counts a binary that ran no test.
    if grep -q "^running 0 tests" "${log}"; then
      ran_nothing=$((ran_nothing + 1))
      echo "     ok, but ran 0 tests${FILTER:+ (FILTER=\"${FILTER}\" matched no test name)}"
    fi
  else
    fail=$((fail + 1))
    if [[ "${hung}" == yes ]]; then failed_bins+=("${name} (hung)"); else failed_bins+=("${name}"); fi
    echo "     FAILED (see ${log})"
    grep -E "^(test .* FAILED|failures:|error)" "${log}" | head -8 | sed 's/^/     /'
    if [[ "${hung}" == yes ]]; then
      echo "     hung after ${GDB_TIMEOUT} s; see ${RESULTS}/${name}.crash.txt"
    elif [[ ${rc} -gt 128 ]]; then
      collect_crash "${bin}" "${pid}" "${rc}"
      echo "     killed by signal $((rc - 128)); see ${RESULTS}/${name}.crash.txt"
    fi
  fi
done

# Runs the checks of check-single-home.sh that apply to a deployed bundle. A
# board without the binary tools the checks read with reports a skip.
echo "  -- check-single-home.sh"
single_home_log="${RESULTS}/check-single-home.log"
./scripts/check-single-home.sh --on-target > "${single_home_log}" 2>&1
single_home_rc=$?
if [[ ${single_home_rc} -eq 0 ]]; then
  pass=$((pass + 1))
elif [[ ${single_home_rc} -eq 2 ]]; then
  reason="$(sed -n 's/^CANNOT MEASURE: //p' "${single_home_log}")"
  echo "WARNING: SKIPPED: check-single-home.sh - ${reason}" >> "${single_home_log}"
  echo "     SKIPPED: ${reason}"
else
  fail=$((fail + 1)); failed_bins+=("check-single-home.sh")
  echo "     FAILED"
  grep -E 'FAIL' "${single_home_log}" | sed 's/^/     /'
fi

# Runs the two-library C program.
echo "  -- test_two_library_user"
two_lib_log="${RESULTS}/test_two_library_user.log"
if env ${extra_env[@]+"${extra_env[@]}"} ./target/debug/test_two_library_user \
    > "${two_lib_log}" 2>&1; then
  pass=$((pass + 1))
else
  fail=$((fail + 1)); failed_bins+=("test_two_library_user")
  echo "     FAILED"
  sed 's/^/     /' "${two_lib_log}"
fi

# Runs test_codec_api and rewrites its `SKIP: <reason>` lines as
# `WARNING: SKIPPED:` lines.
echo "  -- test_codec_api"
codeclog="${RESULTS}/test_codec_api.log"
env ${extra_env[@]+"${extra_env[@]}"} ./target/debug/test_codec_api 2>&1 \
  | sed 's/^SKIP: /WARNING: SKIPPED: test_codec_api - /' > "${codeclog}"
if [[ "${PIPESTATUS[0]}" -eq 0 ]]; then
  pass=$((pass + 1))
  grep -q "SKIPPED" "${codeclog}" && echo "     ok, but $(grep -c "SKIPPED" "${codeclog}") skipped"
else
  fail=$((fail + 1)); failed_bins+=("test_codec_api")
  echo "     FAILED"
  sed 's/^/     /' "${codeclog}"
fi

# Runs the Python codec tests on the bundle's wheels alone: python3 -S skips
# site-packages, the user site and .pth files, so sys.path holds the standard
# library, the bundle's python/ and the bundle's python-cpXY/ for the
# interpreter's version. Skips them, with the reason, on a board without a
# python3 of 3.11 or newer, in a bundle built without wheels and in a bundle
# without wheels for the board's CPython. Writes each of pytest's
# `SKIPPED [N]` lines N times as `WARNING: SKIPPED:` lines.
echo "  -- Python codec tests"
pylog="${RESULTS}/python-codec.log"
py_skip=""
py_tag="$(python3 -S -c 'import sys; v = sys.version_info; print("cp%d%d" % v[:2]) if v >= (3, 11) else None' 2>/dev/null || true)"
if [[ ! -d python ]]; then
  py_skip="the bundle has no wheels (built without PYTHON_WHEELS)"
elif [[ -z "${py_tag}" ]]; then
  py_skip="no python3 3.11+ on this board"
elif [[ ! -d "python-${py_tag}" ]]; then
  py_skip="the bundle has no wheels for ${py_tag}"
fi
if [[ -n "${py_skip}" ]]; then
  echo "WARNING: SKIPPED: Python codec tests - ${py_skip}" > "${pylog}"
  echo "     skipped: ${py_skip}"
else
  env PYTHONPATH="${BUNDLE}/python:${BUNDLE}/python-${py_tag}" ${extra_env[@]+"${extra_env[@]}"} \
    python3 -S -m pytest tests/codec -q -rs -p no:cacheprovider 2>&1 \
    | awk '
        match($0, /^SKIPPED \[[0-9]+\] /) {
          n = substr($0, 10, RLENGTH - 11) + 0
          for (i = 0; i < n; i++) print "WARNING: SKIPPED: " substr($0, RLENGTH + 1)
          next
        }
        { print }' > "${pylog}"
  if [[ "${PIPESTATUS[0]}" -eq 0 ]]; then
    pass=$((pass + 1))
    echo "     ok -- $(tail -n 1 "${pylog}")"
  else
    fail=$((fail + 1)); failed_bins+=("python-codec")
    echo "     FAILED (see ${pylog})"
    grep -E "^(FAILED|ERROR)|Error" "${pylog}" | head -8 | sed 's/^/     /'
  fi
fi

skipped="$(cat "${RESULTS}"/*.log 2>/dev/null | grep -c "SKIPPED")"
# Writes every distinct test warning to warnings.txt, most frequent first.
grep -h "WARNING: " "${RESULTS}"/*.log 2>/dev/null | sed 's/.*WARNING: //' | sort | uniq -c | sort -rn > "${RESULTS}/warnings.txt" || true
if [[ -s "${RESULTS}/warnings.txt" ]]; then
  echo "  -- test warnings"
  sed 's/^/     /' "${RESULTS}/warnings.txt"
fi
if [[ ${fail} -gt 0 ]]; then
  write_summary FAIL "${pass} ok, ${fail} failed: ${failed_bins[*]}"
  exit 1
elif [[ ${ran_nothing} -eq ${#bins[@]} ]]; then
  write_summary NO-TESTS "all ${ran_nothing} binaries ran 0 tests${FILTER:+ -- FILTER=\"${FILTER}\" matched no test name}"
  exit 1
fi
detail="${pass} binaries, ${skipped} tests skipped"
[[ ${ran_nothing} -gt 0 ]] && detail="${detail}, ${ran_nothing} ran 0 tests"
write_summary PASS "${detail}"
exit 0
