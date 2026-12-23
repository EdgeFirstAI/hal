# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""GPU test policy.

Linux skips when the destination is host memory, and fails instead where the GL
tests must run (``tests.host_env.requirement("gl")``). Windows skips unless
``HAL_TEST_REQUIRE_GL=1`` opts in (ANGLE configured via ``EDGEFIRST_ANGLE_PATH``), in
which case it must run and pass like macOS; the destination is normally ``DMA_BUF`` (a
D3D11 texture), falling back to PBO for dtypes the display cannot render into. macOS
must run and pass via ANGLE.
"""

from __future__ import annotations

import os
import sys

import pytest

from tests.host_env import requirement


def skip_unless_gpu_backed(dst) -> None:
    """Enforce the GPU test policy on a ``create_image()`` result.

    - Windows: skip unless ``HAL_TEST_REQUIRE_GL=1`` (ANGLE configured via
      ``EDGEFIRST_ANGLE_PATH``); once opted in, require a GPU-backed tensor, normally
      ``DMA_BUF`` (a D3D11 texture), or PBO for dtypes the display cannot render into.
    - Linux: skip when the destination is host memory, or fail where the GL tests
      must run.
    - macOS: require a GPU-backed tensor.
    """
    mem = str(dst.memory)
    host = mem in ("TensorMemory.MEM", "TensorMemory.SHM")
    if sys.platform == "win32":
        if os.environ.get("HAL_TEST_REQUIRE_GL") != "1":
            pytest.skip(
                "Windows: ANGLE not configured (set HAL_TEST_REQUIRE_GL=1 with "
                "EDGEFIRST_ANGLE_PATH)"
            )
        assert not host, (
            f"create_image() yielded {dst.memory!r} on Windows with "
            "HAL_TEST_REQUIRE_GL=1; GPU-backed (DMA_BUF texture or PBO) is "
            "required when ANGLE is configured"
        )
        return
    if sys.platform.startswith("linux"):
        if host:
            cause = requirement("gl")
            if cause is not None:
                pytest.fail(
                    f"create_image() yielded {dst.memory!r}, and GPU tests must "
                    f"run here because {cause}"
                )
            pytest.skip("no GPU here; create_image() fell back to host memory")
        return
    if sys.platform == "darwin":
        assert not host, (
            f"create_image() yielded {dst.memory!r} on macOS; GPU-backed "
            "(IOSurface/PBO) is required when ANGLE is configured"
        )
        return
    pytest.skip(f"GPU tests are not defined for platform {sys.platform!r}")
