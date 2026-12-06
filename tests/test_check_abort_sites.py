# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""scripts/check-abort-sites.sh matches ``// ABORT:`` comments to each crate's list."""

import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check-abort-sites.sh"

SOURCE = """\
fn a() {
    // ABORT: the dependency allocates.
    dep::call();
    // ABORT: the dependency allocates again.
    dep::call();
}
"""

DOC = """\
# demo

## Calls that can still end the process

- `src/lib.rs`, `dep::call` in `a` ({count}): ends the process.

## Next section

- `src/other.rs` (9 calls): outside the list, not an entry.
"""


LISTED = DOC.format(count="2 calls")


def _tree(tmp_path, source=SOURCE, doc=LISTED):
    crate = tmp_path / "crates" / "demo"
    (crate / "src").mkdir(parents=True)
    (crate / "src" / "lib.rs").write_text(source)
    if doc is not None:
        (crate / "ARCHITECTURE.md").write_text(doc)
    return crate


def _run(root):
    result = subprocess.run(
        ["bash", str(SCRIPT), str(root)], capture_output=True, text=True, check=False
    )
    return result.returncode, result.stdout + result.stderr


def test_every_comment_listed_passes(tmp_path):
    _tree(tmp_path)
    code, out = _run(tmp_path)
    assert code == 0, out
    assert "2 ABORT comments in 1 files" in out


def test_a_comment_missing_from_the_list_fails(tmp_path):
    _tree(tmp_path, doc=DOC.format(count="1 call"))
    code, out = _run(tmp_path)
    assert code != 0
    assert "demo/src/lib.rs: 2 ABORT comments, 1 listed" in out


def test_an_entry_without_a_comment_fails(tmp_path):
    _tree(tmp_path, source="fn a() {}\n")
    code, out = _run(tmp_path)
    assert code != 0
    assert "src/lib.rs is listed with 2 calls but has no ABORT comment" in out


def test_an_entry_without_a_count_fails(tmp_path):
    _tree(tmp_path, doc=DOC.format(count="twice"))
    code, out = _run(tmp_path)
    assert code != 0
    assert 'entry for src/lib.rs has no "(N calls)" count' in out


def test_a_crate_without_a_list_fails(tmp_path):
    _tree(tmp_path, doc=None)
    code, out = _run(tmp_path)
    assert code != 0
    assert "demo/src/lib.rs: 2 ABORT comments, 0 listed" in out


def test_comments_under_tests_are_ignored(tmp_path):
    crate = _tree(tmp_path)
    (crate / "tests").mkdir()
    (crate / "tests" / "it.rs").write_text(SOURCE)
    code, out = _run(tmp_path)
    assert code == 0, out
