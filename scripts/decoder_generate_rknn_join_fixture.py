#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
# SPDX-License-Identifier: Apache-2.0
"""RKNN joined-output decoder fixture generator.

Packs one image's outputs of an RKNN model whose logical detection output is
split along its anchor axis, captured on the target, into a ``.safetensors``
fixture:

- ``output.<name>``: each physical child of the logical output, in the
  child's logical shape and the output's dtype. The values are the first
  ``prod(shape)`` elements of the runtime buffer bound with the output's
  native attributes (``RKNN_QUERY_NATIVE_OUTPUT_ATTR``), whose layout is the
  logical one with padding channels after the last logical channel.
- ``reference.output0``: the source model's unsplit logical output for the
  same input, as float16.

Each child must equal the output ``rknn_outputs_get`` returns with
``want_float`` set, quantized back to the output's dtype; the script fails
otherwise.

The ``__metadata__`` table holds ``schema``, the model's ``edgefirst.json``,
and the image, model, model SHA-256, runtime versions and reference source.

INPUTS
------
``--dumps`` is a directory with ``attrs.txt``, one line per tensor attribute
set (``ATTR <set> <index> <name> dims=... fmt=... type=... zp=... scale=...``,
with ``<set>`` ``output`` or ``native_output``), and for the image stem
``<stem>.rgb.native<i>.bin`` and ``<stem>.rgb.float<i>.bin`` for every output
index ``i``. ``--reference`` is a ``.npz`` holding ``output0``.

USAGE
-----
    python scripts/decoder_generate_rknn_join_fixture.py \\
        --dumps DIR --image 000000376322 --schema edgefirst.json \\
        --model yolo11n-det-int8-logical.rk3588.rknn \\
        --reference 000000376322.npz --reference-source yolo11n-det-fp32.onnx \\
        --output testdata/decoder/yolo11n-det-rknn-int8_logical_join.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

DTYPES = {"INT8": np.int8, "UINT8": np.uint8, "INT16": np.int16, "FP16": np.float16}


def key_values(text: str) -> dict[str, str]:
    """The ``key=value`` tokens of ``text``, split on whitespace."""
    return {k: v for k, sep, v in (tok.partition("=") for tok in text.split()) if sep}


def parse_attrs(path: Path) -> tuple[dict, dict[tuple[str, str], dict]]:
    header: dict[str, str] = {}
    attrs: dict[tuple[str, str], dict] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("ATTR "):
            header.update(key_values(line))
            continue
        _, kind, index, name, rest = line.split(" ", 4)
        fields = key_values(rest)
        attrs[(kind, name)] = {
            "index": int(index),
            "dims": [int(d) for d in fields["dims"].split(",")],
            "type": fields["type"],
            "zp": int(fields["zp"]),
            "scale": float(fields["scale"]),
        }
    return header, attrs


def requantize(values: np.ndarray, attr: dict) -> np.ndarray:
    dtype = DTYPES[attr["type"]]
    if attr["type"] == "FP16":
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
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--reference-source", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)

    header, attrs = parse_attrs(args.dumps / "attrs.txt")
    schema = json.loads(args.schema.read_text())
    tensors: dict[str, np.ndarray] = {}
    stem = f"{args.image}.rgb"

    for logical in schema["outputs"]:
        if "join_axis" not in logical:
            continue
        for child in logical["outputs"]:
            name = child["name"]
            out = attrs[("output", name)]
            nat = attrs[("native_output", name)]
            if out["dims"] != child["shape"] or nat["dims"] != child["shape"]:
                print(f"{name}: runtime dims differ from the schema shape", file=sys.stderr)
                return 1
            count = int(np.prod(child["shape"]))
            raw = np.fromfile(args.dumps / f"{stem}.native{nat['index']}.bin", dtype=DTYPES[nat["type"]])
            native = raw[:count].reshape(child["shape"])
            floats = np.fromfile(args.dumps / f"{stem}.float{out['index']}.bin", dtype=np.float32)
            expected = requantize(floats.reshape(out["dims"]), out)
            mismatches = int(np.count_nonzero(native != expected))
            if mismatches:
                print(f"{name}: {mismatches} values differ between the two passes", file=sys.stderr)
                return 1
            tensors[f"output.{name}"] = np.ascontiguousarray(native)
            print(f"{name}: {child['shape']} of a {raw.size}-element native buffer, identical")

    reference = np.load(args.reference)["output0"]
    tensors["reference.output0"] = np.ascontiguousarray(reference.astype(np.float16))

    metadata = {
        "format_version": "1",
        "image": args.image,
        "model": args.model.name,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "runtime": " ".join(f"{k}={v}" for k, v in header.items() if k.endswith("version")),
        "reference_source": args.reference_source,
        "schema": json.dumps(schema),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output), metadata=metadata)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
