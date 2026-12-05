# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""scripts/check-py-guard.sh fails on an entry point without ``#[py_guard]``."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check-py-guard.sh"

GUARDED = """\
#[py_guard]
#[pymethods]
impl Thing {
    fn get(&self) -> usize { 0 }
}

#[py_guard]
#[pyfunction]
#[pyo3(signature = (x=None))]
fn free(x: Option<u8>) {}

#[cfg(feature = "codec")]
#[py_guard]
#[pyo3::pyfunction]
pub fn qualified() {}
"""


def _run(tmp_path, source):
    path = tmp_path / "lib.rs"
    path.write_text(source)
    return subprocess.run(
        ["bash", str(SCRIPT), str(path)], capture_output=True, text=True, check=False
    )


def test_guarded_entry_points_pass(tmp_path):
    result = _run(tmp_path, GUARDED)
    assert result.returncode == 0, result.stdout + result.stderr


def test_unguarded_pymethods_fails(tmp_path):
    source = GUARDED + "\n#[pymethods]\nimpl Other {\n    fn get(&self) {}\n}\n"
    result = _run(tmp_path, source)
    assert result.returncode != 0
    assert "lib.rs:17" in result.stdout + result.stderr


def test_unguarded_pyfunction_fails(tmp_path):
    source = GUARDED + "\n#[pyo3::pyfunction]\nfn bare() {}\n"
    result = _run(tmp_path, source)
    assert result.returncode != 0
    assert "lib.rs:17" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "attribute",
    [
        '#[pyfunction(name = "x")]',
        "#[pyfunction] // comment",
        "#[pyo3::prelude::pymethods]",
    ],
)
def test_unguarded_qualified_or_annotated_attribute_fails(tmp_path, attribute):
    source = GUARDED + f"\n{attribute}\nfn bare() {{}}\n"
    result = _run(tmp_path, source)
    assert result.returncode != 0
    assert "lib.rs:17" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "attribute",
    [
        '#[pyfunction(name = "x")]',
        "#[pyfunction] // comment",
        "#[pyo3::prelude::pymethods]",
    ],
)
def test_guarded_qualified_or_annotated_attribute_passes(tmp_path, attribute):
    source = GUARDED + f"\n#[py_guard]\n{attribute}\nfn bare() {{}}\n"
    result = _run(tmp_path, source)
    assert result.returncode == 0, result.stdout + result.stderr


def test_guard_separated_by_another_attribute_fails(tmp_path):
    source = GUARDED + "\n#[py_guard]\n#[cfg(test)]\n#[pyfunction]\nfn split() {}\n"
    result = _run(tmp_path, source)
    assert result.returncode != 0
    assert "lib.rs:19" in result.stdout + result.stderr
