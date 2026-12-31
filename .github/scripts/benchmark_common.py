"""Shared utilities, constants, and configs for benchmark scripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_data_dir(description: str, args=None) -> Path:
    """Parse --data-dir argument and return the benchmark data directory."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "benchmarks",
        help="Directory containing benchmark JSON data (default: <repo>/benchmarks/)",
    )
    parsed = parser.parse_args(args)
    return parsed.data_dir


def load_json(data_dir: Path, platform: str, name: str) -> dict | None:
    """Load a benchmark JSON file, returning None if it doesn't exist."""
    path = data_dir / platform / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def get_bench(data: dict | None, name: str) -> float | None:
    """Extract median_us for a benchmark by name."""
    if data is None:
        return None
    for b in data["benchmarks"]:
        if b["name"] == name:
            return b["median_us"]
    return None


def fmt_us(val: float | None) -> str:
    """Format microseconds with auto-scaling (us/ms)."""
    if val is None:
        return "—"
    if val < 10:
        return f"{val:.1f} us"
    if val < 1000:
        return f"{val:.0f} us"
    if val < 100000:
        return f"{val / 1000:.1f} ms"
    return f"{val / 1000:.0f} ms"


def fmt_ms(val: float | None) -> str:
    """Format microseconds as milliseconds."""
    if val is None:
        return "—"
    return f"{val / 1000:.1f} ms"


def print_section(title: str):
    """Print a section header for the extract script."""
    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"{'=' * 80}\n")


# Consistent platform ordering
PLATFORMS = [
    "imx8mp-frdm",
    "imx8mp-evk",
    "imx95-pro",
    "imx95-evk",
    "rpi5-hailo",
    "jetson-orin-nano",
    "iq9075-evk",
    "sl1680-luna",
    "rk3588-cm3588",
    "mt8390-tungsten",
    "x86-desktop",
    "mbp-m2-max",
]

# All compute backends for iteration
ALL_BACKENDS = ["auto", "cpu", "g2d", "opengl"]

# Pipeline configs: (platform, compute_label, buffer_label, json_file)
PIPELINE_CONFIGS = [
    ("imx8mp-frdm", "G2D", "DMA", "pipeline-g2d"),
    ("imx8mp-frdm", "GL", "DMA", "pipeline-opengl"),
    ("imx8mp-frdm", "CPU", "Heap", "pipeline-cpu"),
    ("imx8mp-evk", "G2D", "DMA", "pipeline-g2d"),
    ("imx8mp-evk", "GL", "DMA", "pipeline-opengl"),
    ("imx8mp-evk", "CPU", "Heap", "pipeline-cpu"),
    ("imx95-pro", "G2D", "DMA", "pipeline-g2d"),
    ("imx95-pro", "GL", "DMA", "pipeline-opengl"),
    ("imx95-pro", "CPU", "Heap", "pipeline-cpu"),
    ("imx95-evk", "G2D", "DMA", "pipeline-g2d"),
    ("imx95-evk", "GL", "DMA", "pipeline-opengl"),
    ("imx95-evk", "CPU", "Heap", "pipeline-cpu"),
    ("rpi5-hailo", "GL", "DMA", "pipeline-opengl"),
    ("rpi5-hailo", "CPU", "Heap", "pipeline-cpu"),
    ("jetson-orin-nano", "GL", "PBO", "pipeline-opengl"),
    ("jetson-orin-nano", "CPU", "Heap", "pipeline-cpu"),
    ("iq9075-evk", "GL", "DMA", "pipeline-opengl"),
    ("iq9075-evk", "CPU", "Heap", "pipeline-cpu"),
    ("sl1680-luna", "GL", "DMA", "pipeline-opengl"),
    ("sl1680-luna", "CPU", "Heap", "pipeline-cpu"),
    ("rk3588-cm3588", "GL", "DMA", "pipeline-opengl"),
    ("rk3588-cm3588", "CPU", "Heap", "pipeline-cpu"),
    ("mt8390-tungsten", "GL", "DMA", "pipeline-opengl"),
    ("mt8390-tungsten", "CPU", "Heap", "pipeline-cpu"),
    ("x86-desktop", "GL", "PBO", "pipeline-opengl"),
    ("x86-desktop", "CPU", "Heap", "pipeline-cpu"),
    ("mbp-m2-max", "GL", "IOSurface", "pipeline-opengl"),
    ("mbp-m2-max", "CPU", "Heap", "pipeline-cpu"),
]

# Mask configs: (platform, compute_label, buffer_label, json_file)
MASK_CONFIGS = [
    ("imx8mp-frdm", "GL", "DMA", "mask-opengl"),
    ("imx8mp-frdm", "CPU", "Heap", "mask-cpu"),
    ("imx8mp-evk", "GL", "DMA", "mask-opengl"),
    ("imx8mp-evk", "CPU", "Heap", "mask-cpu"),
    ("imx95-pro", "GL", "DMA", "mask-opengl"),
    ("imx95-pro", "CPU", "Heap", "mask-cpu"),
    ("imx95-evk", "GL", "DMA", "mask-opengl"),
    ("imx95-evk", "CPU", "Heap", "mask-cpu"),
    ("rpi5-hailo", "GL", "DMA", "mask-opengl"),
    ("rpi5-hailo", "CPU", "Heap", "mask-cpu"),
    ("jetson-orin-nano", "GL", "PBO", "mask-opengl"),
    ("jetson-orin-nano", "CPU", "Heap", "mask-cpu"),
    ("iq9075-evk", "GL", "DMA", "mask-opengl"),
    ("iq9075-evk", "CPU", "Heap", "mask-cpu"),
    ("sl1680-luna", "GL", "DMA", "mask-opengl"),
    ("sl1680-luna", "CPU", "Heap", "mask-cpu"),
    ("rk3588-cm3588", "GL", "DMA", "mask-opengl"),
    ("rk3588-cm3588", "CPU", "Heap", "mask-cpu"),
    ("mt8390-tungsten", "GL", "DMA", "mask-opengl"),
    ("mt8390-tungsten", "CPU", "Heap", "mask-cpu"),
    ("x86-desktop", "GL", "PBO", "mask-opengl"),
    ("x86-desktop", "CPU", "Heap", "mask-cpu"),
    ("mbp-m2-max", "GL", "IOSurface", "mask-opengl"),
    ("mbp-m2-max", "CPU", "Heap", "mask-cpu"),
]

# Tensor configs: (platform, buffer_types)
TENSOR_CONFIGS = [
    ("imx8mp-frdm", ["mem", "shm", "dma"]),
    ("imx8mp-evk", ["mem", "shm", "dma"]),
    ("imx95-pro", ["mem", "shm", "dma"]),
    ("imx95-evk", ["mem", "shm", "dma"]),
    ("rpi5-hailo", ["mem", "shm", "dma"]),
    ("jetson-orin-nano", ["mem", "shm", "dma"]),
    ("iq9075-evk", ["mem", "shm", "dma"]),
    ("sl1680-luna", ["mem", "shm", "dma"]),
    ("rk3588-cm3588", ["mem", "shm", "dma"]),
    ("mt8390-tungsten", ["mem", "shm", "dma"]),
    ("x86-desktop", ["mem", "shm"]),
    ("mbp-m2-max", ["mem", "shm", "dma"]),
]
