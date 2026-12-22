# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""Host checks a Python test makes, with the rules of ``edgefirst-test-env``.

A feature's tests must run, and fail where they cannot, when the lane sets
``HAL_TEST_REQUIRE_<FEATURE>=1`` or the host check finds the feature present
or failing; they skip when it is denied this user, absent or unchecked.
``HAL_TEST_REQUIRE_NO_DMA=1`` lifts the DMA requirement.

The checks use the standard library only and run once per process.
"""

from __future__ import annotations

import errno
import functools
import mmap
import os
import struct
import sys

PRESENT = "present"
FAILING = "failing"
DENIED = "denied"
ABSENT = "absent"
UNCHECKED = "unchecked"

DMA_HEAPS = ("/dev/dma_heap/linux,cma", "/dev/dma_heap/system")
DMA_CHECK_BYTES = 4096

# _IOWR('H', 0, struct dma_heap_allocation_data { u64 len; u32 fd;
# u32 fd_flags; u64 heap_flags; })
_DMA_HEAP_IOCTL_ALLOC = 0xC0184800
_DMA_HEAP_ALLOCATION = "=QIIQ"

_VARIABLES = {
    "dma": "HAL_TEST_REQUIRE_DMA",
    "gl": "HAL_TEST_REQUIRE_GL",
}
_NAMES = {
    "dma": "a DMA heap",
    "gl": "a GPU render node",
}


def _first_of(items, check):
    """``(state, detail)`` for the first of ``items`` that ``check`` passes,
    or for what their errors amount to."""
    denied = failing = False
    failures = []
    for item in items:
        try:
            check(item)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                pass
            elif exc.errno in (errno.EACCES, errno.EPERM):
                denied = True
            else:
                failing = True
            failures.append(f"{item}: {exc}")
            continue
        return PRESENT, item
    detail = "; ".join(failures)
    if failing:
        return FAILING, detail
    if denied:
        return DENIED, detail
    return ABSENT, detail


def _listing_error(directory, exc):
    """``(state, detail)`` for ``exc`` from listing ``directory``."""
    if exc.errno == errno.ENOENT:
        return ABSENT, f"no {directory}"
    if exc.errno in (errno.EACCES, errno.EPERM):
        return DENIED, f"{directory}: {exc}"
    return FAILING, f"{directory}: {exc}"


def _check_heap(path):
    """Allocates DMA_CHECK_BYTES from the heap at ``path``, maps them, writes a
    pattern and reads it back."""
    import fcntl

    heap = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    try:
        request = bytearray(
            struct.pack(
                _DMA_HEAP_ALLOCATION, DMA_CHECK_BYTES, 0, os.O_RDWR | os.O_CLOEXEC, 0
            )
        )
        fcntl.ioctl(heap, _DMA_HEAP_IOCTL_ALLOC, request, True)
        buf = struct.unpack(_DMA_HEAP_ALLOCATION, bytes(request))[1]
        try:
            view = mmap.mmap(buf, DMA_CHECK_BYTES)
            pattern = bytes(range(256)) * (DMA_CHECK_BYTES // 256)
            view[:] = pattern
            intact = view[:] == pattern
            view.close()
        finally:
            os.close(buf)
    finally:
        os.close(heap)
    if not intact:
        raise OSError(
            errno.EIO, "the mapped buffer did not read back what was written to it"
        )


def _open_read_write(path):
    os.close(os.open(path, os.O_RDWR | os.O_CLOEXEC))


@functools.lru_cache(maxsize=None)
def host(feature):
    """``(state, detail)`` of the host check for ``feature``: ``"dma"`` or
    ``"gl"``."""
    if not sys.platform.startswith("linux"):
        return UNCHECKED, f"no {feature} check on {sys.platform}"
    if feature == "dma":
        return _first_of(DMA_HEAPS, _check_heap)
    if feature == "gl":
        try:
            nodes = sorted(n for n in os.listdir("/dev/dri") if n.startswith("renderD"))
        except OSError as exc:
            return _listing_error("/dev/dri", exc)
        if not nodes:
            return ABSENT, "no /dev/dri/renderD* node"
        return _first_of([f"/dev/dri/{n}" for n in nodes], _open_read_write)
    raise ValueError(f"no host check for {feature!r}")


def requirement(feature):
    """Why this process's tests of ``feature`` must run rather than skip, or
    ``None`` when they may skip."""
    if feature == "dma" and os.environ.get("HAL_TEST_REQUIRE_NO_DMA") == "1":
        return None
    variable = _VARIABLES[feature]
    if os.environ.get(variable) == "1":
        return f"{variable}=1 is set"
    state, detail = host(feature)
    if state == PRESENT:
        return f"{_NAMES[feature]} is on this host ({detail})"
    if state == FAILING:
        return f"{_NAMES[feature]} on this host fails ({detail})"
    return None
