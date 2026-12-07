# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""Tensors and ImageProcessor on a Linux host without a usable DMA heap.

Each test runs only when ``is_dma_available()`` is false, and skips otherwise;
``HAL_TEST_REQUIRE_NO_DMA=1`` turns that skip into a failure. ``make
test-no-dma`` runs them under each ``/dev/dma_heap`` layout without a usable
heap.
"""

import sys

import numpy as np
import pytest
from edgefirst.image import ImageProcessor
from edgefirst.tensor import PixelFormat, Tensor, TensorMemory

from tests.dma_skip import skip_unless_no_dma

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="DMA heaps are Linux only"
)

W, H = 640, 480


@pytest.fixture(autouse=True)
def _no_dma():
    skip_unless_no_dma()


def test_a_default_tensor_is_host_memory():
    t = Tensor([4096], dtype="uint8")
    assert t.memory == TensorMemory.MEM
    with t.map() as m:
        np.asarray(m.numpy())[:] = 0xA5
    with t.map() as m:
        assert (np.asarray(m.numpy()) == 0xA5).all()


@pytest.mark.parametrize("fmt", [PixelFormat.Rgba, PixelFormat.Nv12])
def test_a_default_image_is_host_memory(fmt):
    t = Tensor.image(W, H, fmt)
    assert t.memory == TensorMemory.MEM
    assert t.format == fmt


def test_an_explicit_dma_tensor_raises():
    with pytest.raises(RuntimeError, match="IoError"):
        Tensor([4096], dtype="uint8", mem=TensorMemory.DMABUF)


def test_the_processor_allocates_host_images():
    processor = ImageProcessor()
    for fmt in (PixelFormat.Rgba, PixelFormat.Rgb, PixelFormat.Nv12):
        t = processor.create_image(W, H, fmt)
        assert t.memory != TensorMemory.DMABUF, fmt


def test_the_processor_converts_host_images():
    src = Tensor.image(W, H, PixelFormat.Rgba)
    x = np.arange(W, dtype=np.uint16)[None, :]
    y = np.arange(H, dtype=np.uint16)[:, None]
    pattern = np.stack(
        np.broadcast_arrays(x // 3, y // 2, (x + y) // 5, np.full_like(x, 255)),
        axis=-1,
    ).astype(np.uint8)
    with src.map() as m:
        np.asarray(m.numpy())[:] = pattern
    dst = Tensor.image(W, H, PixelFormat.Rgb)
    ImageProcessor().convert(src, dst)
    with dst.map() as m:
        got = np.asarray(m.numpy()).astype(np.int16)
    assert np.abs(got - pattern[..., :3]).max() <= 3
