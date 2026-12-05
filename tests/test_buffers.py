# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""The bindings raise ``RuntimeError`` for a caught panic and ``MemoryError``
for a failed allocation, and report and release their internal buffers."""

import importlib
import threading
from pathlib import Path

import numpy as np
import pytest

TESTDATA = Path(__file__).resolve().parents[1] / "testdata"

EXTENSIONS = [
    f"edgefirst.{name}._{name}"
    for name in ("tensor", "codec", "image", "decoder", "tracker", "kernels")
]

MEMORY_NAMES = {"heap", "shm", "dmabuf", "gpu_texture", "driver_mapped", "other"}


@pytest.mark.parametrize("name", EXTENSIONS)
def test_caught_panic_raises_runtime_error(name):
    module = importlib.import_module(name)
    assert hasattr(module, "_test_panic"), (
        f"{name} was built without the test-hooks feature"
    )
    with pytest.raises(Exception) as caught:
        module._test_panic()
    assert caught.type is RuntimeError
    assert str(caught.value) == "internal error"


def test_overflowing_shape_raises_memory_error():
    from edgefirst.tensor import Tensor, TensorMemory

    with pytest.raises(MemoryError, match="bytes"):
        Tensor([2**62, 2**62], dtype="uint8", mem=TensorMemory.MEM)


def test_sequence_too_long_to_reserve_raises_memory_error():
    from edgefirst.tensor import Tensor

    with pytest.raises(MemoryError, match="bytes"):
        Tensor(range(2**61), dtype="uint8")


def test_tracker_rejects_boxes_with_too_few_columns():
    from edgefirst.tracker import ByteTrack

    tracker = ByteTrack()
    boxes = np.zeros((2, 3), dtype=np.float32)
    scores = np.ones(2, dtype=np.float32)
    labels = np.zeros(2, dtype=np.uintp)
    with pytest.raises(ValueError, match="4 columns"):
        tracker.update(boxes, scores, labels, 0)


def _check_fields(stats):
    for s in stats:
        assert isinstance(s.backend, str) and s.backend
        assert isinstance(s.name, str) and s.name
        assert s.memory in MEMORY_NAMES
        assert isinstance(s.bytes, int) and s.bytes >= 0
        assert isinstance(s.allocations, int) and s.allocations >= 0
        assert isinstance(s.uses, int) and s.uses >= 0
        assert repr(s).startswith("BufferStats(")


def test_image_processor_buffer_stats_and_release(monkeypatch):
    monkeypatch.setenv("EDGEFIRST_FORCE_BACKEND", "cpu")
    from edgefirst.image import ImageProcessor, PixelFormat, Tensor, TensorMemory

    processor = ImageProcessor()
    src = Tensor.image(1920, 1080, PixelFormat.Nv12, mem=TensorMemory.MEM)
    dst = Tensor.image(640, 640, PixelFormat.Rgb, mem=TensorMemory.MEM)
    processor.convert(src, dst)

    stats = processor.buffer_stats()
    _check_fields(stats)
    cpu = [s for s in stats if s.backend == "cpu"]
    assert cpu, "no CPU buffers listed"
    assert sum(s.bytes for s in cpu) > 0, "the CPU convert held no buffer"
    allocations = {(s.backend, s.name): s.allocations for s in stats}

    processor.release_buffers()
    released = processor.buffer_stats()
    assert released, "no buffers listed after a release"
    assert all(s.bytes == 0 for s in released)
    for s in released:
        assert s.allocations == allocations[(s.backend, s.name)]

    processor.convert(src, dst)
    assert sum(s.bytes for s in processor.buffer_stats() if s.backend == "cpu") > 0


def test_image_decoder_buffer_stats_and_release(monkeypatch):
    monkeypatch.setenv("EDGEFIRST_CODEC_ENGINE", "cpu")
    from edgefirst import codec

    data = (TESTDATA / "zidane.jpg").read_bytes()
    dst = codec.Tensor.image(1280, 720, codec.PixelFormat.Nv12)
    codec.decode_into(dst, data)

    stats = codec.buffer_stats()
    _check_fields(stats)
    assert sum(s.bytes for s in stats) > 0, "the decode held no buffer"

    codec.release_buffers()
    released = codec.buffer_stats()
    assert released, "no buffers listed after a release"
    assert all(s.bytes == 0 for s in released)

    codec.decode_into(dst, data)
    assert sum(s.bytes for s in codec.buffer_stats()) > 0


def test_mask_copy_failure_raises_memory_error_with_bytes():
    decoder = importlib.import_module("edgefirst.decoder._decoder")
    mask = decoder._mask_to_numpy(240, 320, 1, 0)
    assert mask.shape == (240, 320, 1)
    assert mask.dtype == np.uint8
    assert not mask.any()
    with pytest.raises(MemoryError, match=f"cannot allocate {240 * 320} bytes"):
        decoder._mask_to_numpy(240, 320, 1, 64 * 1024)


def test_rotation_rejects_an_angle_that_is_not_a_multiple_of_90():
    from edgefirst.image import Rotation

    assert Rotation.degrees_clockwise(450) == Rotation.Clockwise90
    with pytest.raises(ValueError, match="45"):
        Rotation.degrees_clockwise(45)


def test_guarded_methods_return_values_and_raise_on_panic():
    probe = importlib.import_module("edgefirst.image._image")._PanicProbe()
    assert probe.value(False) == 7
    assert probe.result(False, False) == 7
    with pytest.raises(RuntimeError, match="^internal error$"):
        probe.value(True)
    with pytest.raises(RuntimeError, match="^internal error$"):
        probe.result(True, False)
    with pytest.raises(RuntimeError, match="_PanicProbe.result failed"):
        probe.result(False, True)


@pytest.mark.parametrize("name", ["edgefirst.image", "edgefirst.codec"])
def test_buffer_stats_class_names_its_module(name):
    cls = importlib.import_module(name).BufferStats
    assert cls.__module__ == name
    assert importlib.import_module(cls.__module__).BufferStats is cls


def test_image_decoder_buffers_are_per_thread(monkeypatch):
    monkeypatch.setenv("EDGEFIRST_CODEC_ENGINE", "cpu")
    from edgefirst import codec

    data = (TESTDATA / "zidane.jpg").read_bytes()
    dst = codec.Tensor.image(1280, 720, codec.PixelFormat.Nv12)
    codec.decode_into(dst, data)
    assert sum(s.bytes for s in codec.buffer_stats()) > 0

    seen = []
    thread = threading.Thread(target=lambda: seen.append(codec.buffer_stats()))
    thread.start()
    thread.join()
    assert seen[0]
    assert all(s.bytes == 0 for s in seen[0])
    assert sum(s.bytes for s in codec.buffer_stats()) > 0
