#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
"""RKNN NC1HWC2 decoder fixture generator.

Packs one image's outputs of an RKNN per-scale split model, captured on the
target, into a ``.safetensors`` fixture holding each output twice:

- ``native.<name>``: the bytes of the runtime buffer bound with the output's
  native attributes (``RKNN_QUERY_NATIVE_OUTPUT_ATTR``), in the shape those
  attributes give, NC1HWC2 for the split head of an int8 model.
- ``nchw.<name>``: the same output as ``rknn_outputs_get`` returns it with
  ``want_float`` set, in the shape of the output attributes
  (``RKNN_QUERY_OUTPUT_ATTR``, NCHW), quantized back to the output's dtype.

Each value of ``nchw.<name>`` must equal the value the NC1HWC2 layout places
at the same logical index of ``native.<name>``; the script fails otherwise.

The ``__metadata__`` table holds ``schema_nchw``, the model's
``edgefirst.json`` with each child in the shape of its output attributes and
no ``layout``, and ``schema_nc1hwc2``, the same with the native shape and
``layout`` set on each NC1HWC2 child, as an engine binding the native
outputs supplies it to the decoder.

INPUTS
------
``--dumps`` is a directory with ``attrs.txt``, one line per tensor attribute
set (``ATTR <set> <index> <name> dims=... fmt=... type=... zp=... scale=...``,
with ``<set>`` ``output`` or ``native_output``), and for the image stem
``<stem>.rgb.native<i>.bin`` and ``<stem>.rgb.float<i>.bin`` for every output
index ``i``.

USAGE
-----
    python scripts/decoder_generate_rknn_fixture.py \\
        --dumps DIR --image 000000087244 --schema edgefirst.json \\
        --model yolov8n-det-split-int8.rknn \\
        --output testdata/decoder/yolov8n-det-rknn-int8_nc1hwc2.safetensors
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

DTYPES = {"INT8": np.int8, "UINT8": np.uint8, "INT16": np.int16, "FLOAT16": np.float16}


def parse_attrs(path: Path) -> tuple[dict, dict[tuple[str, str], dict]]:
    header: dict[str, str] = {}
    attrs: dict[tuple[str, str], dict] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("ATTR "):
            header.update(re.findall(r"(\w+)=(\S+)", line))
            continue
        _, kind, index, name, rest = line.split(" ", 4)
        fields = dict(re.findall(r"(\w+)=(\S+)", rest))
        attrs[(kind, name)] = {
            "index": int(index),
            "dims": [int(d) for d in fields["dims"].split(",")],
            "fmt": fields["fmt"],
            "type": fields["type"],
            "zp": int(fields["zp"]),
            "scale": float(fields["scale"]),
            "size": int(fields["size"]),
        }
    return header, attrs


def nc1hwc2_to_nchw(native: np.ndarray, channels: int) -> np.ndarray:
    n, c1, h, w, c2 = native.shape
    nchw = native.transpose(0, 1, 4, 2, 3).reshape(n, c1 * c2, h, w)
    return nchw[:, :channels]


def requantize(values: np.ndarray, attr: dict) -> np.ndarray:
    dtype = DTYPES[attr["type"]]
    if attr["type"] == "FLOAT16":
        return values.astype(dtype)
    q = np.rint(values / np.float32(attr["scale"]) + attr["zp"])
    info = np.iinfo(dtype)
    if q.min() < info.min or q.max() > info.max:
        raise ValueError("requantized value out of range")
    back = (q - attr["zp"]) * np.float32(attr["scale"])
    if not np.allclose(back, values, rtol=0, atol=np.float32(attr["scale"]) * 1e-3):
        raise ValueError("float output is not on the quantization grid")
    return q.astype(dtype)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", type=Path, required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--schema", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)

    header, attrs = parse_attrs(args.dumps / "attrs.txt")
    schema = json.loads(args.schema.read_text())
    schema_nchw = copy.deepcopy(schema)
    schema_native = copy.deepcopy(schema)
    tensors: dict[str, np.ndarray] = {}

    for parent_nchw, parent_native in zip(schema_nchw["outputs"], schema_native["outputs"]):
        for child_nchw, child_native in zip(parent_nchw["outputs"], parent_native["outputs"]):
            name = child_nchw["name"]
            out = attrs[("output", name)]
            nat = attrs[("native_output", name)]
            stem = f"{args.image}.rgb"
            raw = (args.dumps / f"{stem}.native{nat['index']}.bin").read_bytes()
            native = np.frombuffer(raw[: nat["size"]], dtype=DTYPES[nat["type"]])
            native = native.reshape(nat["dims"])
            floats = np.fromfile(args.dumps / f"{stem}.float{out['index']}.bin", dtype=np.float32)
            nchw = requantize(floats.reshape(out["dims"]), out)

            child_nchw["shape"] = out["dims"]
            child_nchw.pop("layout", None)
            child_native["shape"] = nat["dims"]
            if nat["fmt"] == "NC1HWC2":
                child_native["layout"] = "nc1hwc2"
                logical = nc1hwc2_to_nchw(native, out["dims"][1])
            else:
                child_native.pop("layout", None)
                logical = native.reshape(out["dims"])
            mismatches = int(np.count_nonzero(logical != nchw))
            if mismatches:
                print(f"{name}: {mismatches} values differ between the two passes", file=sys.stderr)
                return 1
            tensors[f"native.{name}"] = np.ascontiguousarray(native)
            tensors[f"nchw.{name}"] = np.ascontiguousarray(nchw)
            print(f"{name}: native {nat['dims']} {nat['fmt']}, nchw {out['dims']}, identical")

    metadata = {
        "format_version": "1",
        "image": args.image,
        "model": args.model.name,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "runtime": " ".join(f"{k}={v}" for k, v in header.items() if k.endswith("version")),
        "schema_nchw": json.dumps(schema_nchw),
        "schema_nc1hwc2": json.dumps(schema_native),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output), metadata=metadata)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
