# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""Skip DMA-BUF tests on a host without a usable DMA heap.

A ``TensorMemory.DMABUF`` allocation that fails skips the test when
``is_gpu_buffer_available()`` is false, or on Windows when the allocation is not
an image, and fails it otherwise. The skip is a failure where the DMA tests
must run (``tests.host_env.requirement("dma")``). ``skip_unless_no_dma()``
skips a test of behaviour without a heap on a host that has one.
"""

from __future__ import annotations

import os
import sys

import pytest
from edgefirst.tensor import (
    Tensor,
    TensorMemory,
    is_dma_available,
    is_gpu_buffer_available,
)

from tests.host_env import requirement


def skip_dma(reason: str) -> None:
    """Skip a DMA-BUF test, or fail it where the DMA tests must run."""
    cause = requirement("dma")
    if cause is not None:
        pytest.fail(
            f"a DMA test would have skipped: {reason}; it must run here because {cause}"
        )
    pytest.skip(reason)


def dma_unavailable(exc: BaseException) -> bool:
    """True when this host cannot serve the ``TensorMemory.DMABUF`` allocation that raised ``exc``."""
    if not is_gpu_buffer_available():
        return True
    return sys.platform == "win32" and "NotImplemented" in str(exc)


def skip_if_dma_unavailable(exc: BaseException) -> None:
    if dma_unavailable(exc):
        skip_dma(f"DMA-BUF unavailable on this host: {exc}")
    raise exc


def skip_unless_no_dma() -> None:
    """Skip on a host with a usable DMA heap, or fail under ``HAL_TEST_REQUIRE_NO_DMA=1``."""
    if not is_dma_available():
        return
    reason = "this host has a usable DMA heap"
    if os.environ.get("HAL_TEST_REQUIRE_NO_DMA") == "1":
        pytest.fail(
            f"HAL_TEST_REQUIRE_NO_DMA=1 but a no-DMA test would have skipped: {reason}"
        )
    pytest.skip(reason)


def image_or_skip_dma(*args, **kwargs):
    """``Tensor.image(...)`` that skips on a host without a usable DMA heap."""
    try:
        return Tensor.image(*args, **kwargs)
    except Exception as exc:
        mem = kwargs.get("mem")
        if mem == TensorMemory.DMABUF or (
            len(args) >= 4 and args[3] == TensorMemory.DMABUF
        ):
            skip_if_dma_unavailable(exc)
        raise


def tensor_or_skip_dma(*args, **kwargs):
    """``Tensor(...)`` constructor that skips on a host without a usable DMA heap."""
    try:
        return Tensor(*args, **kwargs)
    except Exception as exc:
        mem = kwargs.get("mem")
        if mem == TensorMemory.DMABUF:
            skip_if_dma_unavailable(exc)
        raise
