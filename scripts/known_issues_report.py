#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
"""Merges known-issue audit reports by issue and renders them as Markdown.

Usage:
    known_issues_report.py [--out <dir>] [--manifest <file>] <report.json>...

Reads the report.json files scripts/known-issues-audit.sh wrote. When several
reports name the same board, each probe is taken from the last report that ran
it. Results of probes the manifest no longer lists are left out. Writes into <out> (default: target/known-issues-audit/summary):

    issue-<N>.md   one comment per issue: the commit and version, and a table
                   with one row per board and probe
    summary.md     the verdict counts, the overall result of every issue and
                   the issues no report covers
    summary.json   the same, for tools

An issue's overall result considers every board that ran one of its probes:
`reproduced` when any probe reproduced it, `not-reproduced` when every probe
that ran passed in both modes, `measured` for benchmarks, otherwise the most
severe of the remaining verdicts.

Board names are printed through the manifest's `board_names` table.

Needs python3 3.8 or newer, standard library only.
"""

import argparse
import json
import os
import sys

FACT_ORDER = (
    "os",
    "kernel",
    "galcore",
    "galcore_recovery",
    "libg2d",
    "mali_gpu",
    "mali_kbase",
    "mesa",
    "l4t",
    "nvidia",
    "qcom_adreno",
    "libgbm_msm",
    "msm_kgsl",
    "iris_vpu",
)
SEVERITY = (
    "workaround-ineffective",
    "different-failure",
    "error",
    "reproduced",
    "not-reproduced",
    "measured",
    "skipped",
)


def facts_text(facts):
    shown = []
    for key in FACT_ORDER:
        value = facts.get(key)
        if value:
            shown.append(value if key == "os" else f"{key} {value}")
    return "; ".join(shown) or "not recorded"


def number(value):
    return f"{value:.3g}" if isinstance(value, float) else str(value)


def mode_text(mode):
    if not mode:
        return "not run"
    text = mode["outcome"]
    if "signal" in mode:
        text += f" (signal {mode['signal']})"
    if "metric" in mode:
        text += f", {number(mode['metric'])}"
    else:
        text += f", {mode.get('seconds', 0)} s"
    return text


def detail_text(result):
    parts = []
    if result.get("reason"):
        parts.append(result["reason"])
    if result.get("off_runs"):
        parts.append(
            f"{result['off_runs']} `off` runs: {', '.join(result['off_outcomes'])}"
        )
    for mode in ("on", "off"):
        extra = {
            name: value
            for name, value in (result.get(mode) or {}).get("metrics", {}).items()
            if value != (result.get(mode) or {}).get("metric")
        }
        if extra:
            parts.append(
                f"{mode}: "
                + ", ".join(
                    f"{name}={number(value)}" for name, value in sorted(extra.items())
                )
            )
    notes = {mode: (result.get(mode) or {}).get("notes", []) for mode in ("on", "off")}
    for mode, other in (("on", "off"), ("off", "on")):
        for note in notes[mode]:
            if note not in notes[other]:
                parts.append(f"{mode}: {note}")
            elif mode == "on":
                parts.append(note)
        for line in (result.get(mode) or {}).get("kernel", [])[:3]:
            parts.append(f"{mode} kernel log: {line}")
    return "<br>".join(part.replace("|", "\\|") for part in parts)


def overall(verdicts):
    ran = [v for v in verdicts if v != "skipped"]
    if not ran:
        return "skipped"
    if "reproduced" in ran:
        return "reproduced"
    for verdict in SEVERITY:
        if verdict in ran:
            return verdict
    return ran[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("reports", nargs="+")
    parser.add_argument(
        "--out", default=os.path.join("target", "known-issues-audit", "summary")
    )
    parser.add_argument(
        "--manifest", default=os.path.join("known-issues", "probes.json")
    )
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    names = manifest.get("board_names", {})
    listed = {}
    known = set()
    for probe in manifest["probes"]:
        listed.setdefault(probe["issue"], set()).update(probe["boards"])
        known.add(probe["id"])

    latest = {}
    builds = set()
    boards = []
    for path in args.reports:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        board = report["board"]["name"]
        if board not in boards:
            boards.append(board)
        for result in report["results"]:
            if result["id"] not in known:
                continue
            key = (board, result["id"])
            ran_before = key in latest and latest[key][2]["verdict"] != "skipped"
            if result["verdict"] == "skipped" and ran_before:
                continue
            latest[key] = (board, report, result)
    by_issue = {}
    for board, report, result in latest.values():
        builds.add(
            (report.get("version"), report.get("commit"), bool(report.get("dirty")))
        )
        by_issue.setdefault(result["issue"], []).append((board, report, result))

    os.makedirs(args.out, exist_ok=True)
    build_text = "; ".join(
        f"HAL {version or 'unknown'} at `{(commit or 'unknown')[:12]}`"
        + (" with local changes" if dirty else "")
        for version, commit, dirty in sorted(builds, key=str)
    )

    summary = {"build": build_text, "boards": boards, "issues": {}, "not_covered": []}
    for issue in sorted(listed):
        rows = by_issue.get(issue, [])
        verdicts = [result["verdict"] for _, _, result in rows]
        if not [v for v in verdicts if v != "skipped"]:
            summary["not_covered"].append(issue)
        summary["issues"][issue] = {
            "overall": overall(verdicts) if rows else "not-covered",
            "boards": {
                f"{board}:{result['id']}": result["verdict"]
                for board, _, result in rows
            },
            "listed": sorted(listed[issue]),
        }
        if not rows:
            continue
        lines = [
            f"Hardware audit, {build_text}.",
            "",
            "| Board | Environment | Probe | Workaround on | Workaround off | Verdict | Detail |",
            "|---|---|---|---|---|---|---|",
        ]
        for board, report, result in sorted(
            rows, key=lambda row: (row[0], row[2]["id"])
        ):
            lines.append(
                "| {board} | {facts} | `{probe}` | {on} | {off} | **{verdict}** | {detail} |".format(
                    board=names.get(board, board),
                    facts=facts_text(report["board"].get("facts", {})),
                    probe=result["id"],
                    on=mode_text(result.get("on")),
                    off=mode_text(result.get("off")),
                    verdict=result["verdict"],
                    detail=detail_text(result),
                )
            )
        missing = sorted(listed[issue] - {board for board, _, _ in rows} - {"*"})
        if missing:
            lines += [
                "",
                "Not run on: " + ", ".join(names.get(b, b) for b in missing) + ".",
            ]
        with open(
            os.path.join(args.out, f"issue-{issue}.md"), "w", encoding="utf-8"
        ) as handle:
            handle.write("\n".join(lines) + "\n")

    counts = {}
    for entry in summary["issues"].values():
        counts[entry["overall"]] = counts.get(entry["overall"], 0) + 1
    lines = [
        f"Known-issue audit, {build_text}.",
        "",
        "Boards: " + ", ".join(names.get(b, b) for b in boards) + ".",
        "",
        "| Overall result | Issues |",
        "|---|---|",
    ]
    for verdict in sorted(counts):
        which = ", ".join(
            f"#{n}"
            for n, e in sorted(summary["issues"].items())
            if e["overall"] == verdict
        )
        lines.append(f"| {verdict} ({counts[verdict]}) | {which} |")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
