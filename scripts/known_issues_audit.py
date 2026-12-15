#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
"""Runs the known-issue probes that apply to one board and writes a JSON report.

Usage:
    known_issues_audit.py --board <name> [--issue <N>]... [--id <probe-id>]...
                          [--allow-hang] [--out <dir>] [--list]
                          [--manifest <file>] [--bin-dir <dir>]

Runs from a deployed audit bundle (scripts/on-target-bundle.sh audit) or from a
checkout. The root is this script's parent directory:

    <root>/known-issues/probes.json   the probe manifest
    <root>/bin/                       the probe binaries (--bin-dir overrides)
    <root>/testdata/                  exported as EDGEFIRST_TESTDATA_DIR
    <root>/MANIFEST                   the bundle's commit and version, if present

Each probe runs in mode `on`, then in mode `off`, each in its own process group
with the probe's timeout. A probe with `"workaround": false` documents a problem
the code does not work around: it runs once, and its verdict is `reproduced`
when the run shows the bug. The runner sets KNOWN_ISSUE_MODE and KNOWN_ISSUE for
every run and adds the manifest's `env.both` and `env.<mode>` variables.

Lines a probe prints for the runner, at the start of a line or after libtest's
`test <name> ... `:
    known-issue-probe: skipped: <reason>
    known-issue-metric: <name>=<value>
    known-issue-note: <text>

Probes marked `hang_risk` are skipped unless --allow-hang is given. With it
they run last, those whose documented failure is a hang after the others, and
those marked `reboot_after_off` after all of them. When one of them hangs, a
`reboot_after_off` probe runs its `off` mode, or any probe leaves a process
that cannot be killed, the remaining probes are skipped and the report carries
`needs_reboot` with that probe's id.

Writes <out>/report.json and <out>/logs/<id>-<mode>[-<run>].log. Exits 0 when
every selected probe got a verdict, 2 on a usage or manifest error.

Needs python3 3.8 or newer, standard library only.
"""

import argparse
import datetime
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

SKIP_LINE = re.compile(r"(?:^|\.\.\. )known-issue-probe: skipped: (.*)$", re.MULTILINE)
METRIC_LINE = re.compile(
    r"(?:^|\.\.\. )known-issue-metric: ([A-Za-z0-9_.-]+)=([-+0-9.eE]+)$", re.MULTILINE
)
NOTE_LINE = re.compile(r"(?:^|\.\.\. )known-issue-note: (.*)$", re.MULTILINE)
NO_TESTS = re.compile(r"^running 0 tests$", re.MULTILINE)
KILL_GRACE_S = 10


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def die(message):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(2)


def load_manifest(path):
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as err:
        die(f"cannot read the manifest {path}: {err}")
    if manifest.get("schema") != 1:
        die(f"{path}: unsupported schema {manifest.get('schema')!r}")
    seen = set()
    for probe in manifest.get("probes", []):
        for field in ("issue", "id", "kind", "boards", "command"):
            if field not in probe:
                die(f"{path}: a probe lacks `{field}`: {probe.get('id', probe)}")
        if probe["id"] in seen:
            die(f"{path}: duplicate probe id {probe['id']}")
        seen.add(probe["id"])
        if probe["kind"] not in ("probe", "benchmark"):
            die(f"{path}: {probe['id']}: unknown kind {probe['kind']!r}")
        if probe["kind"] == "probe" and "bug" not in probe:
            die(f"{path}: {probe['id']}: a probe needs `bug`")
        if probe["kind"] == "benchmark" and "metric" not in probe:
            die(f"{path}: {probe['id']}: a benchmark needs `metric`")
    return manifest


def read_bundle_manifest(root):
    values = {}
    try:
        with open(os.path.join(root, "MANIFEST"), encoding="utf-8") as handle:
            for line in handle:
                key, sep, value = line.strip().partition("=")
                if sep:
                    values[key] = value
    except OSError:
        pass
    return values


def git_output(root, *args):
    try:
        done = subprocess.run(
            ["git", "-C", root, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stdout.decode("utf-8", "replace").strip()
    return text if done.returncode == 0 and text else None


def workspace_version(root):
    try:
        with open(os.path.join(root, "Cargo.toml"), encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return None
    section = re.search(
        r"^\[workspace\.package\]$(.*?)(?=^\[)", text, re.MULTILINE | re.DOTALL
    )
    found = re.search(
        r'^version\s*=\s*"([^"]+)"', section.group(1) if section else text, re.MULTILINE
    )
    return found.group(1) if found else None


def capabilities():
    """Returns the hardware a probe's `needs` can name, as found on this host.

    Returns None off Linux, where `needs` is not checked.
    """
    if not sys.platform.startswith("linux"):
        return None
    found = set()
    if glob.glob("/dev/dri/renderD*"):
        found.add("gpu")
    if glob.glob("/dev/dma_heap/*"):
        found.add("dma")
    if os.path.exists("/dev/galcore"):
        found.add("galcore")
    if os.path.exists("/dev/neutron0"):
        found.add("neutron")
    if glob.glob("/dev/video*"):
        found.add("v4l2")
    if glob.glob("/usr/lib/libg2d.so.2*") or glob.glob("/usr/lib/*/libg2d.so.2*"):
        found.add("g2d")
    cuda = glob.glob("/usr/local/cuda*/targets/*/lib/libcudart.so*") + glob.glob(
        "/usr/lib/*/libcudart.so*"
    )
    if cuda:
        found.add("cuda")
    return found


def board_facts(commands):
    facts = {}
    for name, command in sorted(commands.items()):
        try:
            done = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            facts[name] = None
            continue
        text = done.stdout.decode("utf-8", "replace").strip()
        facts[name] = text if done.returncode == 0 and text else None
    return facts


def resolve_command(command, root, bin_dir):
    """Replaces a leading `bin/<stem>` with the one executable of that stem."""
    first = command[0]
    if not first.startswith("bin/"):
        return list(command), None
    stem = first[len("bin/") :]
    exact = os.path.join(bin_dir, stem)
    matches = [exact] if os.path.isfile(exact) else []
    if not matches:
        pattern = re.compile(re.escape(stem) + r"-[0-9a-f]{16}(\.exe)?$")
        matches = sorted(
            os.path.join(bin_dir, name)
            for name in (os.listdir(bin_dir) if os.path.isdir(bin_dir) else [])
            if pattern.match(name) and os.access(os.path.join(bin_dir, name), os.X_OK)
        )
    if not matches:
        return None, f"no binary `{stem}` in {bin_dir}"
    if len(matches) > 1:
        return None, f"{len(matches)} binaries match `{stem}` in {bin_dir}"
    return [matches[0], *command[1:]], None


def kernel_log_length():
    try:
        done = subprocess.run(
            ["dmesg"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, []
    if done.returncode != 0:
        return None, []
    lines = done.stdout.decode("utf-8", "replace").splitlines()
    return len(lines), lines


def kill_group(process):
    """Kills the probe's process group. Returns False when a member will not die."""
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except OSError:
        pass
    deadline = time.monotonic() + KILL_GRACE_S
    try:
        process.wait(timeout=KILL_GRACE_S)
    except subprocess.TimeoutExpired:
        return False
    if os.name != "posix":
        return True
    while group_has_members(process.pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def group_has_members(pgid):
    """Returns whether any process is left in process group `pgid`."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def run_mode(probe, mode, argv, root, log_path, timeout_s):
    """Runs one mode once and classifies how the process ended."""
    env = dict(os.environ)
    testdata = os.path.join(root, "testdata")
    if os.path.isdir(testdata):
        env.setdefault("EDGEFIRST_TESTDATA_DIR", testdata)
    extra = probe.get("env", {})
    env.update({k: str(v) for k, v in extra.get("both", {}).items()})
    env.update({k: str(v) for k, v in extra.get(mode, {}).items()})
    env["KNOWN_ISSUE_MODE"] = mode
    env["KNOWN_ISSUE"] = str(probe["issue"])

    kernel_patterns = [
        bug["dmesg"] for bug in bug_alternatives(probe) if bug.get("dmesg")
    ]
    watch_kernel = bool(kernel_patterns)
    before, _ = kernel_log_length() if watch_kernel else (None, [])

    started = time.monotonic()
    result = {
        "log": os.path.relpath(log_path, os.path.dirname(os.path.dirname(log_path)))
    }
    with open(log_path, "wb") as log:
        try:
            process = subprocess.Popen(
                argv,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
        except OSError as err:
            result.update(outcome="error", seconds=0.0, reason=f"cannot start: {err}")
            return result, ""
        try:
            code = process.wait(timeout=timeout_s)
            hung = False
        except subprocess.TimeoutExpired:
            hung = True
            result["killed"] = kill_group(process)
            code = process.returncode
    result["seconds"] = round(time.monotonic() - started, 2)

    with open(log_path, "rb") as log:
        output = log.read().decode("utf-8", "replace")

    if hung:
        result["outcome"] = "hang"
    elif code == 0:
        result["outcome"] = "pass"
    elif code is not None and code < 0:
        result["outcome"] = "crash"
        result["signal"] = -code
    elif (
        os.name == "posix"
        and code is not None
        and code > 128
        and "panicked at" not in output
    ):
        result["outcome"] = "crash"
        result["signal"] = code - 128
    else:
        result["outcome"] = "fail"
        result["exit"] = code

    metrics = {name: float(value) for name, value in METRIC_LINE.findall(output)}
    if metrics:
        result["metrics"] = metrics
    notes = NOTE_LINE.findall(output)
    if notes:
        result["notes"] = notes
    skipped = SKIP_LINE.search(output)
    if skipped:
        result["probe_skipped"] = skipped.group(1).strip()
    if result["outcome"] == "pass" and NO_TESTS.search(output):
        result["ran_nothing"] = True

    if watch_kernel and before is not None:
        after, lines = kernel_log_length()
        if after is not None:
            fresh = lines[before:] if after >= before else lines
            patterns = [re.compile(pattern) for pattern in kernel_patterns]
            hits = [line for line in fresh if any(p.search(line) for p in patterns)]
            if hits:
                result["kernel"] = hits[:20]
    return result, output


def bug_alternatives(probe):
    """Returns the documented failures of a probe: `bug` is one or a list."""
    bug = probe.get("bug", [])
    return bug if isinstance(bug, list) else [bug]


def shows_bug(probe, result, output, only=None):
    """Whether one run ended in one of the ways the issue documents.

    `only` restricts the check to the alternatives with that outcome.
    """
    for bug in bug_alternatives(probe):
        wanted = bug.get("outcome", "fail")
        if only and wanted != only:
            continue
        if bug.get("dmesg") and result.get("kernel"):
            return True
        pattern = bug.get("output")
        matched = bool(re.search(pattern, output, re.MULTILINE)) if pattern else True
        if wanted == "output":
            if result["outcome"] == "pass" and bool(pattern) and matched:
                return True
        elif result["outcome"] == wanted and matched:
            return True
    return False


def run_probe(probe, root, bin_dir, logs, allow_hang, have):
    entry = {"issue": probe["issue"], "id": probe["id"], "kind": probe["kind"]}

    def finish(verdict, reason=None):
        entry["verdict"] = verdict
        if reason:
            entry["reason"] = reason
        return entry

    missing = sorted(set(probe.get("needs", [])) - have) if have is not None else []
    if missing:
        return finish("skipped", f"this board lacks: {', '.join(missing)}")
    if probe.get("hang_risk") and not allow_hang:
        return finish("skipped", "hang risk; run with --allow-hang")
    argv, problem = resolve_command(probe["command"], root, bin_dir)
    if problem:
        return finish("error", problem)
    timeout_s = probe.get("timeout_s", 300)

    def one(mode, run=None):
        suffix = f"-{run}" if run is not None else ""
        log_path = os.path.join(logs, f"{probe['id']}-{mode}{suffix}.log")
        print(f"     {mode}{suffix} ...", end=" ", flush=True)
        result, output = run_mode(probe, mode, argv, root, log_path, timeout_s)
        print(f"{result['outcome']} ({result['seconds']} s)", flush=True)
        return result, output

    on, on_output = one("on")
    entry["on"] = on
    if on.get("killed") is False:
        entry["unkillable"] = True
        return finish("error", "the `on` run hung and could not be killed")
    if on.get("probe_skipped"):
        return finish("skipped", on["probe_skipped"])
    if on.get("ran_nothing"):
        return finish("error", "the `on` run executed no test")

    if probe.get("workaround") is False:
        if shows_bug(probe, on, on_output):
            return finish("reproduced")
        if on["outcome"] == "pass":
            return finish("not-reproduced")
        return finish("different-failure", f"the run ended in {on['outcome']}")

    if probe["kind"] == "benchmark":
        if on["outcome"] != "pass":
            return finish("error", f"the `on` run ended in {on['outcome']}")
        off, off_output = one("off")
        entry["off"] = off
        if off.get("killed") is False:
            entry["unkillable"] = True
        if off.get("probe_skipped"):
            return finish("skipped", off["probe_skipped"])
        pattern = re.compile(probe["metric"]["output"], re.MULTILINE)
        for result, output in ((on, on_output), (off, off_output)):
            found = pattern.search(output)
            if found:
                result["metric"] = float(found.group(1))
        if off["outcome"] != "pass":
            return finish("error", f"the `off` run ended in {off['outcome']}")
        if "metric" not in on or "metric" not in off:
            return finish(
                "error", f"no `{probe['metric']['name']}` metric in the output"
            )
        return finish("measured")

    if on["outcome"] != "pass":
        if shows_bug(probe, on, on_output):
            return finish(
                "workaround-ineffective", "the `on` run shows the documented failure"
            )
        return finish("error", f"the `on` run ended in {on['outcome']}")
    if shows_bug(probe, on, on_output, only="output"):
        return finish(
            "workaround-ineffective", "the `on` run shows the documented output"
        )

    repeat = max(1, int(probe.get("repeat", 1)))
    runs = []
    reproduced = False
    for index in range(1, repeat + 1):
        off, off_output = one("off", index if repeat > 1 else None)
        runs.append(off)
        if off.get("killed") is False:
            entry["unkillable"] = True
        if off.get("probe_skipped"):
            entry["off"] = off
            return finish("skipped", off["probe_skipped"])
        if shows_bug(probe, off, off_output):
            reproduced = True
            break
        if entry.get("unkillable"):
            break
        if probe.get("hang_risk") and off["outcome"] == "hang":
            break
    entry["off"] = runs[-1]
    if repeat > 1:
        entry["off_runs"] = len(runs)
        entry["off_outcomes"] = [run["outcome"] for run in runs]
    if reproduced:
        return finish("reproduced")
    if all(run["outcome"] == "pass" for run in runs):
        if any(run.get("ran_nothing") for run in runs):
            return finish("error", "the `off` run executed no test")
        return finish("not-reproduced")
    return finish("different-failure", f"the `off` run ended in {runs[-1]['outcome']}")


def documents_hang(probe):
    """Returns whether a hang is one of the probe's documented failures."""
    return any(bug.get("outcome") == "hang" for bug in bug_alternatives(probe))


def run_order(probe):
    """Sort key: hang-risk probes last, those that document a hang after the
    rest, and those that need a reboot after their `off` mode after all."""
    risky = bool(probe.get("hang_risk"))
    return (
        risky,
        bool(probe.get("reboot_after_off")),
        risky and documents_hang(probe),
        probe["issue"],
        probe["id"],
    )


def left_board_hung(probe, entry):
    """Returns whether the probe's run means the board needs a reboot."""
    if entry.get("unkillable"):
        return True
    if probe.get("reboot_after_off") and "off" in entry and not entry["off"].get("probe_skipped"):
        return True
    if not probe.get("hang_risk"):
        return False
    outcomes = [entry.get(mode, {}).get("outcome") for mode in ("on", "off")]
    return "hang" in outcomes + entry.get("off_outcomes", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--board", required=True)
    parser.add_argument("--issue", type=int, action="append", default=[])
    parser.add_argument("--id", action="append", default=[])
    parser.add_argument("--allow-hang", action="store_true")
    parser.add_argument("--out", default="known-issues-report")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--manifest")
    parser.add_argument("--bin-dir")
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    manifest_path = args.manifest or os.path.join(root, "known-issues", "probes.json")
    bin_dir = os.path.abspath(args.bin_dir or os.path.join(root, "bin"))
    manifest = load_manifest(manifest_path)

    selected = [
        probe
        for probe in manifest["probes"]
        if (args.board in probe["boards"] or "*" in probe["boards"])
        and (not args.issue or probe["issue"] in args.issue)
        and (not args.id or probe["id"] in args.id)
    ]
    if args.list:
        json.dump(selected, sys.stdout, indent=2)
        print()
        return 0

    out = os.path.abspath(args.out)
    logs = os.path.join(out, "logs")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(logs)

    bundle = read_bundle_manifest(root)
    report = {
        "schema": 1,
        "repo": manifest.get("repo"),
        "commit": bundle.get("commit") or git_output(root, "rev-parse", "HEAD"),
        "version": bundle.get("version") or workspace_version(root),
        "board": {
            "name": args.board,
            "facts": board_facts(manifest.get("board_facts", {})),
        },
        "started": utc_now(),
        "results": [],
    }
    if bundle.get("dirty") == "yes":
        report["dirty"] = True
    have = capabilities()
    if have is not None:
        report["board"]["capabilities"] = sorted(have)

    wedged = None
    for probe in sorted(selected, key=run_order):
        print(f"  -- #{probe['issue']} {probe['id']}", flush=True)
        if wedged:
            entry = {
                "issue": probe["issue"],
                "id": probe["id"],
                "kind": probe["kind"],
                "verdict": "skipped",
                "reason": f"`{wedged}` left the board needing a reboot; reboot it before this probe",
            }
        else:
            entry = run_probe(probe, root, bin_dir, logs, args.allow_hang, have)
            if left_board_hung(probe, entry):
                wedged = probe["id"]
        print(
            f"     => {entry['verdict']}"
            + (f": {entry['reason']}" if entry.get("reason") else ""),
            flush=True,
        )
        report["results"].append(entry)

    if wedged:
        report["needs_reboot"] = wedged
    report["finished"] = utc_now()
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    counts = {}
    for entry in report["results"]:
        counts[entry["verdict"]] = counts.get(entry["verdict"], 0) + 1
    summary = ", ".join(
        f"{count} {verdict}" for verdict, count in sorted(counts.items())
    )
    print(f"==> {args.board}: {len(report['results'])} probes: {summary or 'none'}")
    if wedged:
        print(
            f"==> {args.board}: `{wedged}` left the board needing a reboot;"
            " reboot it before any other use"
        )
    print(f"==> report: {os.path.join(out, 'report.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
