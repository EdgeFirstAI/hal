# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""Tests for what the board-side runner reports, scripts/on-target-run.sh.

A board's result is read from three files: `summary.txt` by
scripts/on-target-test.sh, `summary.json` by the fleet roll-up, and
`warnings.txt` by whoever audits the skips. These tests run the runner over a
stand-in bundle whose programs are shell stubs and pin what those readers
depend on: the summary is written on a board with no Python interpreter, it is
valid JSON whatever characters its fields carry, and every skipped test counts
once.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the runner is a POSIX shell script for boards"
)

RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "on-target-run.sh"
BASH = shutil.which("bash") or "bash"

MANIFEST = {
    "commit": "60208bd0",
    "features": "edgefirst-image/opengl",
    "built": 'by "ci" on a\\b, FILTER=none',
}

LIBTEST_BINARY = """\
if [[ $# -gt 1 ]]; then
  echo 'running 0 tests'
  echo
  echo 'test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out'
  exit 0
fi
echo 'running 3 tests'
echo 'WARNING: SKIPPED: fake::needs_gpu - no render node'
echo 'test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out'
"""

CODEC_C_PROGRAM = """\
echo 'SKIP: no H.264 encoder on this board'
echo 'test_codec_api: ok'
"""

# Stands in for a board with no usable interpreter: every call fails, as a
# missing python3 does.
NO_PYTHON = "exit 127\n"

# Stands in for a board whose pytest run skipped five tests, four of them
# sharing a location and reason, which pytest reports on one line.
PYTEST_WITH_GROUPED_SKIPS = """\
[[ "$1" == -S ]] && shift
if [[ "$1" == -c ]]; then
  echo cp311
  exit 0
fi
if [[ "$1" == -m && "$2" == pytest ]]; then
  echo 'ssss.s                                                         [100%]'
  echo '==================== short test summary info ===================='
  echo 'SKIPPED [4] tests/codec/test_codec_api.py:41: no H.264 encoder here'
  echo 'SKIPPED [1] tests/codec/test_codec_api.py:77: no MJPEG decoder'
  echo '1 passed, 5 skipped in 0.01s'
  exit 0
fi
exit 97
"""


# Stands in for hal-preflight on a board whose DMA heap refuses permission.
DMA_CHECK_DENIED = """\
[[ "$1" == dma-heap ]] || exit 2
echo "/dev/dma_heap/system: Permission denied (os error 13)"
exit 3
"""

# Stands in for hal-preflight on a board with no DMA heap.
DMA_CHECK_ABSENT = """\
[[ "$1" == dma-heap ]] || exit 2
echo "/dev/dma_heap/system: No such file or directory (os error 2)"
exit 4
"""

# Stands in for hal-preflight on a board whose DMA heap is present but fails.
DMA_CHECK_FAILING = """\
[[ "$1" == dma-heap ]] || exit 2
echo "/dev/dma_heap/system: Inappropriate ioctl for device (os error 25)"
exit 1
"""

# Stands in for hal-preflight on a board whose DMA heap allocates.
DMA_CHECK_ALLOCATES = """\
[[ "$1" == dma-heap ]] || exit 2
echo "/dev/dma_heap/system"
"""

# Stands in for a test binary that reports the DMA gate it was given.
DMA_GATE_BINARY = """\
echo "running 1 test"
echo "gate HAL_TEST_REQUIRE_DMA=${HAL_TEST_REQUIRE_DMA:-unset}"
echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"
"""


def _stub(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\n" + body, newline="\n")
    path.chmod(0o755)


def _run(
    tmp_path,
    python3,
    env=None,
    with_wheels=True,
    binary=LIBTEST_BINARY,
    tools=None,
    dma_check=DMA_CHECK_DENIED,
):
    """Run the runner over a stand-in bundle, with `binary` as its test binary,
    `tools` ({name: body}) as extra programs on PATH and `dma_check` as the
    bundle's hal-preflight (None for a bundle without one); return (process, results dir)."""
    bundle = tmp_path / "bundle"
    (bundle / "scripts").mkdir(parents=True)
    shutil.copy(RUNNER, bundle / "scripts" / "on-target-run.sh")
    if dma_check is not None:
        _stub(bundle / "tools" / "hal-preflight", dma_check)
    _stub(
        bundle / "scripts" / "check-single-home.sh",
        "echo '  PASS  the libraries share one tensor implementation'\n",
    )
    _stub(bundle / "bin" / "edgefirst_fake-0123456789abcdef", binary)
    _stub(bundle / "target" / "debug" / "test_two_library_user", "exit 0\n")
    _stub(bundle / "target" / "debug" / "test_codec_api", CODEC_C_PROGRAM)
    if with_wheels:
        (bundle / "python").mkdir()
        (bundle / "python-cp311").mkdir()
    (bundle / "MANIFEST").write_text(
        "".join(f"{k}={v}\n" for k, v in MANIFEST.items()), newline="\n"
    )
    tools_dir = tmp_path / "tools"
    _stub(tools_dir / "python3", python3)
    for name, body in (tools or {}).items():
        _stub(tools_dir / name, body)

    results = tmp_path / "results"
    run_env = {
        **{
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("HAL_TEST_REQUIRE_", "HAL_ONTARGET_"))
        },
        "PATH": f"{tools_dir}{os.pathsep}{os.environ['PATH']}",
        "FILTER": "",
        "HAL_ONTARGET_REQUIRE_GPU": "0",
        "HAL_BOARD_ENTRY": "imx95-evk",
        "RUNNER_NAME": "imx95evk-02",
        **(env or {}),
    }
    proc = subprocess.run(
        [
            BASH,
            (bundle / "scripts" / "on-target-run.sh").as_posix(),
            results.as_posix(),
        ],
        env=run_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return proc, results


def _summary_txt(results):
    result, _, detail = (
        (results / "summary.txt").read_text().rstrip("\n").partition("|")
    )
    return result, detail


def _warnings(results):
    """warnings.txt as {warning: count}."""
    counts = {}
    for line in (results / "warnings.txt").read_text().splitlines():
        count, warning = line.split(None, 1)
        counts[warning] = int(count)
    return counts


def test_a_board_without_python_still_reports_its_result(tmp_path):
    proc, results = _run(tmp_path, NO_PYTHON)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _summary_txt(results)[0] == "PASS"
    summary = json.loads((results / "summary.json").read_text())
    assert summary["result"] == "PASS"
    assert summary["detail"] == _summary_txt(results)[1]
    assert summary["entry"] == "imx95-evk"
    assert summary["runner"] == "imx95evk-02"
    assert summary["bundle"] == MANIFEST
    # One skip each from the test binary, the C program and the Python tests
    # the board could not run.
    assert summary["tests"] == {"passed": 3, "failed": 0, "ignored": 1, "skipped": 3}
    skipped_python = [w for w in _warnings(results) if "Python codec tests" in w]
    assert len(skipped_python) == 1, _warnings(results)


def test_a_bundle_without_wheels_skips_the_python_tests(tmp_path):
    proc, results = _run(tmp_path, NO_PYTHON, with_wheels=False)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((results / "summary.json").read_text())
    assert summary["tests"]["skipped"] == 3
    assert any("PYTHON_WHEELS" in w for w in _warnings(results))


def test_grouped_pytest_skips_count_once_per_test(tmp_path):
    proc, results = _run(tmp_path, PYTEST_WITH_GROUPED_SKIPS)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    warnings = _warnings(results)
    assert (
        warnings["SKIPPED: tests/codec/test_codec_api.py:41: no H.264 encoder here"]
        == 4
    )
    assert warnings["SKIPPED: tests/codec/test_codec_api.py:77: no MJPEG decoder"] == 1
    summary = json.loads((results / "summary.json").read_text())
    # The binary's skip, the C program's, and pytest's five.
    assert summary["tests"]["skipped"] == 7
    assert "7 tests skipped" in summary["detail"]


def test_summary_json_survives_quotes_and_backslashes(tmp_path):
    proc, results = _run(
        tmp_path,
        NO_PYTHON,
        env={
            "FILTER": 'no "such" test\\name',
            "HAL_BOARD_ENTRY": 'imx95-frdm+"ara240"',
            "RUNNER_NAME": "lab\\imx95\tfrdm",
        },
    )

    # A filter that matches no test name is NO-TESTS, and its detail quotes
    # the filter.
    assert proc.returncode == 1, proc.stdout + proc.stderr
    result, detail = _summary_txt(results)
    assert result == "NO-TESTS"
    assert '"such"' in detail
    summary = json.loads((results / "summary.json").read_text())
    assert summary["result"] == "NO-TESTS"
    assert summary["detail"] == detail
    assert summary["entry"] == 'imx95-frdm+"ara240"'
    assert summary["runner"] == "lab\\imx95\tfrdm"
    assert summary["bundle"] == MANIFEST


# Stands in for a test binary that leaves a core file in the bundle and is
# killed by SIGSEGV.
CRASHING_BINARY = """\
echo 'running 1 test'
: > "core.$$"
kill -SEGV $$
"""

# Answers at once, as coredumpctl does for a dump it has recorded.
COREDUMPCTL = "echo 'PID: stand-in dump'\n"


def _bundle_cores(tmp_path):
    return sorted(p.name for p in (tmp_path / "bundle").glob("core*"))


def _crash_report(results):
    reports = list(results.glob("*.crash.txt"))
    assert len(reports) == 1, reports
    return reports[0].read_text()


def test_a_core_is_removed_once_gdb_has_read_it(tmp_path):
    proc, results = _run(
        tmp_path,
        NO_PYTHON,
        binary=CRASHING_BINARY,
        tools={"gdb": 'echo "backtrace read from $8"\n', "coredumpctl": COREDUMPCTL},
    )

    assert _summary_txt(results)[0] == "FAIL", proc.stdout + proc.stderr
    report = _crash_report(results)
    assert "backtrace read from core." in report, report
    assert _bundle_cores(tmp_path) == []


@pytest.mark.skipif(
    shutil.which("gdb") is not None,
    reason="gdb is installed, so the runner reads the core",
)
def test_a_core_stays_on_a_board_without_gdb(tmp_path):
    proc, results = _run(
        tmp_path,
        NO_PYTHON,
        binary=CRASHING_BINARY,
        tools={"coredumpctl": COREDUMPCTL},
    )

    assert _summary_txt(results)[0] == "FAIL", proc.stdout + proc.stderr
    cores = _bundle_cores(tmp_path)
    assert len(cores) == 1 and cores[0].startswith("core."), cores
    report = _crash_report(results)
    assert f"{cores[0]} left on the board; no gdb to read it" in report, report


def _dma_gate(results):
    log = (results / "edgefirst_fake-0123456789abcdef.log").read_text()
    return next(line for line in log.splitlines() if line.startswith("gate "))


def test_a_required_dma_heap_that_cannot_allocate_fails_the_run(tmp_path):
    proc, results = _run(
        tmp_path,
        NO_PYTHON,
        env={"HAL_ONTARGET_REQUIRE_DMA": "1"},
        binary=DMA_GATE_BINARY,
    )

    assert proc.returncode == 1, proc.stdout + proc.stderr
    result, detail = _summary_txt(results)
    assert result == "NO-DMA"
    assert "no DMA heap allocates" in detail
    assert "/dev/dma_heap/system: Permission denied" in detail
    summary = json.loads((results / "summary.json").read_text())
    assert summary["result"] == "NO-DMA"
    assert not (results / "edgefirst_fake-0123456789abcdef.log").exists()


def test_a_bundle_without_the_dma_check_fails_a_run_that_requires_dma(tmp_path):
    proc, results = _run(
        tmp_path,
        NO_PYTHON,
        env={"HAL_ONTARGET_REQUIRE_DMA": "1"},
        binary=DMA_GATE_BINARY,
        dma_check=None,
    )

    assert proc.returncode == 1, proc.stdout + proc.stderr
    result, detail = _summary_txt(results)
    assert result == "NO-DMA"
    assert "the bundle has no tools/hal-preflight" in detail


def test_an_unrequired_dma_heap_that_refuses_permission_warns_and_lets_dma_tests_skip(
    tmp_path,
):
    proc, results = _run(tmp_path, NO_PYTHON, binary=DMA_GATE_BINARY)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _summary_txt(results)[0] == "PASS"
    assert _dma_gate(results) == "gate HAL_TEST_REQUIRE_DMA=unset"
    assert "WARNING: no permission to use a DMA heap" in proc.stdout, proc.stdout


def test_a_board_without_a_dma_heap_lets_dma_tests_skip_without_a_warning(tmp_path):
    proc, results = _run(
        tmp_path, NO_PYTHON, binary=DMA_GATE_BINARY, dma_check=DMA_CHECK_ABSENT
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _dma_gate(results) == "gate HAL_TEST_REQUIRE_DMA=unset"
    assert "WARNING: no permission" not in proc.stdout, proc.stdout


def test_a_dma_heap_that_is_present_but_fails_requires_the_dma_tests(tmp_path):
    proc, results = _run(
        tmp_path, NO_PYTHON, binary=DMA_GATE_BINARY, dma_check=DMA_CHECK_FAILING
    )

    assert _dma_gate(results) == "gate HAL_TEST_REQUIRE_DMA=1"
    assert "dma failing" in proc.stdout, proc.stdout


@pytest.mark.parametrize("required", ["0", "1"])
def test_a_dma_heap_that_allocates_requires_the_dma_tests(tmp_path, required):
    proc, results = _run(
        tmp_path,
        NO_PYTHON,
        env={"HAL_ONTARGET_REQUIRE_DMA": required},
        binary=DMA_GATE_BINARY,
        dma_check=DMA_CHECK_ALLOCATES,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _summary_txt(results)[0] == "PASS"
    assert _dma_gate(results) == "gate HAL_TEST_REQUIRE_DMA=1"
