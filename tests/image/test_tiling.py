# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0

"""Tests for SAHI-style input tiling bindings.

The grid geometry and config validation are pure (no GPU). The
``tile_into`` round-trip is GPU-gated and skips when no backend can render.
"""

import os
import select
import sys

import numpy as np
import pytest
from edgefirst.image import (
    ConvertOptions,
    ImageProcessor,
    PixelFormat,
    Region,
    TilingConfig,
    tile_grid,
)

# --- grid geometry (pure, no GPU) ----------------------------------------


def test_tile_grid_axis_worked_example():
    # A 1920x640 frame with a 640x640 tile has a single row; read the column
    # origins.
    specs = tile_grid(1920, 640, 640, 640, 0.1)
    xs = [s.source.x for s in specs]
    assert xs[0] == 0
    assert xs[-1] == 1920 - 640  # 1280
    assert xs == sorted(xs)
    assert xs == [0, 427, 853, 1280]


def test_tile_grid_4k_is_32_tiles():
    specs = tile_grid(3840, 2160, 640, 640, 0.2)
    assert len(specs) == 8 * 4  # 32 tiles
    for s in specs:
        assert s.source.width == 640
        assert s.source.height == 640
        assert s.source.x + 640 <= 3840
        assert s.source.y + 640 <= 2160
    # Row-major: index 0 at origin, index 8 starts row 1.
    assert (specs[0].source.x, specs[0].source.y) == (0, 0)
    assert specs[0].index == 0 and specs[0].row == 0 and specs[0].col == 0
    assert specs[8].row == 1 and specs[8].col == 0


def test_tile_grid_frame_smaller_than_tile_single():
    specs = tile_grid(500, 400, 640, 640, 0.2)
    assert len(specs) == 1
    s = specs[0].source
    assert (s.x, s.y, s.width, s.height) == (0, 0, 500, 400)


def test_tile_grid_rejects_bad_config():
    # A degenerate overlap or tile size raises.
    with pytest.raises(RuntimeError, match="overlap_ratio must be in"):
        tile_grid(1920, 1080, 640, 640, 1.0)
    with pytest.raises(RuntimeError, match="overlap_ratio must be in"):
        tile_grid(1920, 1080, 640, 640, -0.1)
    with pytest.raises(RuntimeError, match="tile size must be non-zero"):
        tile_grid(1920, 1080, 0, 640, 0.2)


# --- config ---------------------------------------------------------------


def test_tiling_config_getters_and_chaining():
    cfg = TilingConfig(640, 480, overlap=0.3)
    assert cfg.tile_w == 640
    assert cfg.tile_h == 480
    assert cfg.overlap == pytest.approx(0.3)
    assert repr(cfg.options) == repr(ConvertOptions())

    letterbox = ConvertOptions(letterbox=(114, 114, 114, 255))
    cfg2 = cfg.with_overlap(0.1).with_options(letterbox)
    assert cfg2.overlap == pytest.approx(0.1)
    assert repr(cfg2.options) == repr(letterbox)
    # Original is unchanged (chainable returns copies).
    assert cfg.overlap == pytest.approx(0.3)
    assert repr(cfg.options) == repr(ConvertOptions())


def test_tiling_config_letterbox_options():
    options = ConvertOptions(letterbox=(0, 1, 2, 3))
    cfg = TilingConfig(640, 640, options=options)
    assert repr(cfg.options) == repr(options)
    # A frame shorter than the tile letterboxes it; stretch leaves no region.
    (placement,) = ImageProcessor().plan_tiles(640, 320, cfg)
    assert placement.content_region == pytest.approx((0.0, 0.25, 1.0, 0.75))
    (stretched,) = ImageProcessor().plan_tiles(640, 320, TilingConfig(640, 640))
    assert stretched.content_region is None


def test_plan_tiles_counts_match_grid():
    proc = ImageProcessor()
    cfg = TilingConfig(640, 640, overlap=0.2)
    placements = proc.plan_tiles(3840, 2160, cfg)
    assert len(placements) == 32
    counts = {p.count for p in placements}
    assert counts == {32}
    indices = sorted(p.index for p in placements)
    assert indices == list(range(32))
    # Every placement records the full-frame dims.
    for p in placements:
        assert p.frame_dims == (3840.0, 2160.0)
        assert p.crop_size == (640.0, 640.0)


def test_plan_tiles_rejects_bad_overlap():
    proc = ImageProcessor()
    too_high = TilingConfig(640, 640, overlap=1.0)
    with pytest.raises(RuntimeError, match="overlap_ratio must be in"):
        proc.plan_tiles(1920, 1080, too_high)
    too_low = TilingConfig(640, 640, overlap=-0.1)
    with pytest.raises(RuntimeError, match="overlap_ratio must be in"):
        proc.plan_tiles(1920, 1080, too_low)


def test_alloc_tile_batch_rejects_zero_tile_size():
    proc = ImageProcessor()
    zero_tile = TilingConfig(0, 640)
    with pytest.raises(RuntimeError, match="tile size must be non-zero"):
        proc.alloc_tile_batch(4, zero_tile)


# --- GPU round-trip (gated) ----------------------------------------------


def test_tile_into_round_trip():
    """tile_into returns one placement per tile and a vertically stacked parent."""
    proc = ImageProcessor()
    cfg = TilingConfig(64, 64, overlap=0.0)

    # 128x64 frame, 64x64 tile, no overlap => 2 tiles side by side.
    try:
        src = proc.create_image(128, 64, PixelFormat.Rgba, access="readwrite")
        placements = proc.plan_tiles(128, 64, cfg)
        n = len(placements)
        dst = proc.alloc_tile_batch(n, cfg, PixelFormat.Rgba, access="readwrite")
    except (RuntimeError, AttributeError) as e:
        pytest.skip(f"GPU/image backend unavailable: {e}")

    assert n == 2

    # Skip unless the source is CPU-mappable and at least its logical size.
    try:
        with src.map() as m:
            buf = np.asarray(m.numpy())
            assert buf.size >= 128 * 64 * 4
    except (RuntimeError, NotImplementedError) as e:
        pytest.skip(f"source not CPU-mappable: {e}")

    try:
        out = proc.tile_into(src, dst, cfg)
    except RuntimeError as e:
        pytest.skip(f"tile_into render unavailable: {e}")

    assert len(out) == 2
    assert out[0].index == 0
    assert out[1].index == 1
    # The packed parent stacks n tiles of tile_h vertically.
    assert dst.width == 64
    assert dst.height == n * 64


@pytest.mark.parametrize("frame", [(64, 64), (60, 40)])
@pytest.mark.parametrize("fmt", [PixelFormat.PlanarRgb, PixelFormat.Rgb])
def test_tile_one_single_tile_plan_matches_convert(frame, fmt):
    """tile_one of a single-tile plan into a tile-sized slot matches convert."""
    fw, fh = frame
    proc = ImageProcessor()
    cfg = TilingConfig(64, 64, overlap=0.1)
    try:
        src = proc.create_image(fw, fh, PixelFormat.Rgba, access="readwrite")
        tile = proc.create_image(64, 64, fmt, access="readwrite")
        direct = proc.create_image(64, 64, fmt, access="readwrite")
    except (RuntimeError, AttributeError) as e:
        pytest.skip(f"GPU/image backend unavailable: {e}")

    try:
        with src.map() as m:
            buf = np.asarray(m.numpy())
            buf[...] = (np.arange(buf.size) % 251).astype(np.uint8).reshape(buf.shape)
    except (RuntimeError, NotImplementedError) as e:
        pytest.skip(f"source not CPU-mappable: {e}")

    placements = proc.plan_tiles(fw, fh, cfg)
    assert len(placements) == 1
    proc.tile_one(src, tile, placements[0], cfg)
    proc.flush()
    proc.convert(src, direct, options=cfg.options.source(Region(0, 0, fw, fh)))

    with tile.map() as a, direct.map() as b:
        assert np.array_equal(np.asarray(a.numpy()), np.asarray(b.numpy()))


def _wait_and_close(fence):
    """Wait up to five seconds for a completion handle to signal, then close it."""
    if fence is None:
        return
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        try:
            waited = kernel32.WaitForSingleObject(ctypes.c_void_p(fence), 5000)
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(fence))
        assert waited == 0, "the fence was not set within 5 seconds"
    else:
        try:
            ready, _, _ = select.select([fence], [], [], 5.0)
        finally:
            os.close(fence)
        assert ready, "the fence did not signal within 5 seconds"


def test_tile_into_with_fence_matches_tile_into():
    """tile_into_with_fence returns tile_into's placements and pixels, with a
    fence or None."""
    proc = ImageProcessor()
    cfg = TilingConfig(64, 64, overlap=0.0)
    try:
        src = proc.create_image(128, 64, PixelFormat.Rgba, access="readwrite")
        n = len(proc.plan_tiles(128, 64, cfg))
        plain = proc.alloc_tile_batch(n, cfg, PixelFormat.Rgba, access="readwrite")
        fenced = proc.alloc_tile_batch(n, cfg, PixelFormat.Rgba, access="readwrite")
    except (RuntimeError, AttributeError) as e:
        pytest.skip(f"GPU/image backend unavailable: {e}")

    try:
        with src.map() as m:
            buf = np.asarray(m.numpy())
            buf[...] = (np.arange(buf.size) % 251).astype(np.uint8).reshape(buf.shape)
    except (RuntimeError, NotImplementedError) as e:
        pytest.skip(f"source not CPU-mappable: {e}")

    try:
        want = proc.tile_into(src, plain, cfg)
    except RuntimeError as e:
        pytest.skip(f"tile_into render unavailable: {e}")
    got, fence = proc.tile_into_with_fence(src, fenced, cfg)
    assert fence is None or isinstance(fence, int)
    _wait_and_close(fence)

    assert [(p.index, p.origin) for p in got] == [(p.index, p.origin) for p in want]
    with plain.map() as a, fenced.map() as b:
        assert np.array_equal(np.asarray(a.numpy()), np.asarray(b.numpy()))


def test_tile_into_with_fence_rejects_an_undersized_destination():
    """tile_into_with_fence refuses a destination too short for every tile."""
    proc = ImageProcessor()
    cfg = TilingConfig(64, 64, overlap=0.0)
    try:
        src = proc.create_image(128, 64, PixelFormat.Rgba, access="readwrite")
        small = proc.alloc_tile_batch(1, cfg, PixelFormat.Rgba, access="readwrite")
    except (RuntimeError, AttributeError) as e:
        pytest.skip(f"GPU/image backend unavailable: {e}")
    with pytest.raises(RuntimeError, match="count\\*tile_h"):
        proc.tile_into_with_fence(src, small, cfg)
