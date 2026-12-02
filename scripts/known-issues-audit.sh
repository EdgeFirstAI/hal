#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
#
# Runs the known-issue probes that apply to the board this runs on and writes
# a JSON report. Runs from an audit bundle built by
# `scripts/on-target-bundle.sh audit`, or from a checkout with --bin-dir.
#
# Usage:
#   known-issues-audit.sh --board <name> [--issue <N>]... [--id <probe-id>]...
#                         [--allow-hang] [--out <dir>] [--list]
#                         [--manifest <file>] [--bin-dir <dir>]
#
#   --board       the board's name in known-issues/probes.json
#   --issue       run only this issue's probes (repeatable)
#   --id          run only this probe (repeatable)
#   --allow-hang  also run the probes marked hang_risk, last
#   --out         report directory, replaced (default: known-issues-report)
#   --list        print the probes that apply to the board as JSON; run nothing
#
# Exits 0 when every selected probe got a verdict, whatever the verdicts are.
#
# Needs python3 3.8 or newer (standard library only).

set -euo pipefail
exec python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/known_issues_audit.py" "$@"
