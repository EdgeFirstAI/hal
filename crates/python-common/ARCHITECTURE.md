<!--
SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
SPDX-License-Identifier: Apache-2.0
-->

# EdgeFirst HAL Python Bindings — Architecture

## Overview

The Python bindings are **independent extension modules**, one per package. `python-common` is the rlib holding the shared PyO3 binding code; each `python-<pkg>` crate is a thin `cdylib` that selects the parts it needs by cargo feature and registers them into one module.

```
crates/python-common/          rlib — all binding code, feature-gated
  src/tensor.rs                PyTensor, PyTensorMap, PyPixelFormat, PyRegion
  src/colorimetry.rs           PyColorimetry
  src/image.rs                 PyImageProcessor
  src/tiling.rs                SAHI tiling bindings
  src/decoder.rs               PyDecoder
  src/tracker.rs               PyTracker
  src/kernels.rs               PySoftmaxI8Plan, PySigmoidPlan, PyDflBoxPlan, … (kernel plans)

crates/python-tensor/          cdylib -> edgefirst.tensor      (_tensor.so)
crates/python-codec/           cdylib -> edgefirst.codec       (_codec.so)
crates/python-image/           cdylib -> edgefirst.image       (_image.so)
crates/python-decoder/         cdylib -> edgefirst.decoder     (_decoder.so)
crates/python-tracker/         cdylib -> edgefirst.tracker     (_tracker.so)
crates/python-kernels/         cdylib -> edgefirst.kernels     (_kernels.so)
```

Each sibling extension **links `libedgefirst_tensor.so`**. Tensor
implementation lives in that one shared library; the other wheels do not
embed a second copy. `edgefirst-tensor`'s wheel ships it under its SONAME
(`libedgefirst_tensor.so.0`) only; codec/image/decoder set `DT_NEEDED` +
`RUNPATH=$ORIGIN/../tensor`. Tracker does not link tensor: it consumes
plain detection values. Kernels does not either: its plans read and write
borrowed numpy buffers through the buffer protocol and release the GIL for `run`. On Windows the same library is `edgefirst_tensor.dll`
(no `lib` prefix, no SONAME) and there is no rpath: codec/image/decoder's
`__init__.py` call `os.add_dll_directory()` on `edgefirst/tensor/` before
importing their `.pyd`.

These four extensions are built with edgefirst-tensor's dynamic backend,
selected by the `.cargo/config.toml` in each crate directory: maturin and
pip run from there (`make wheel`, `make install-python`), and release.yml,
which runs maturin from the root, passes `--config .cargo/tensor-dynamic.toml`.
A build without either fails in `build.rs` rather than quietly producing a wheel with its own tensor
copy. Each extension reports `__tensor_backend__`. The one exception is the
static comparison build, opted into with `EDGEFIRST_TENSOR_STATIC_COMPARISON=1`.
The link, rpath and nested `tensor-capi` build logic lives in `crates/build-support`.

A JPEG-only user installs `edgefirst-codec` + `edgefirst-tensor`. An
image-only user installs `edgefirst-image` + `edgefirst-tensor` and does
not pull the model decoder.

`maturin` is invoked with `--auditwheel skip` so auditwheel does not vendor
a second tensor copy into every wheel.

## Per-module type identity

Each extension module caches its own `#[pyclass]` type objects in its own
`static LazyTypeObject`. So:

```python
edgefirst.tensor.Tensor is edgefirst.image.Tensor  # False — by design
```

Cross-package handoff is **duck-typed** through the
`__edgefirst_tensor__` capsule protocol rather than an `isinstance` check.
A producer exposes `__edgefirst_tensor__()` returning a `PyCapsule` named
`edgefirst_tensor_v2` wrapping a `#[repr(C)] TensorDesc` and its
quantization; a consumer reads
the descriptor without ever naming the producer's type.

The capsule owns both the descriptor **and** the producer's `HostPin`, so
the address stays valid for the capsule's life.

For a PBO-backed tensor the descriptor's `ptr` names a `PboOpsVtable` rather than a host address, and that vtable embeds an `ef_client_state` (an opaque context plus a `retain`/`release` pair) beside the map and unmap function pointers. A consumer's reconstruction takes its own reference on that channel, so it does not depend on the producer's keepalive still being held. The capsule name is `edgefirst_tensor_v2`; see INTEROP.md § Versioning.

## PEP 420 namespace

There is no `edgefirst/__init__.py` in any wheel. `edgefirst` is an implicit
namespace package, which is what lets independently-installed distributions
contribute submodules to it. A single regular `__init__.py` anywhere would
shadow the namespace and make the others unimportable —
`tests/packaging/test_namespace.py` gates exactly this.

## Stable ABI / abi3

All packages build against the limited API. CI uses `abi3-py311`; the
release pipeline additionally builds `abi3-py38`. They **must agree** — a
mixed set silently forks the supported interpreter range, so the
wheel-layout gate compares the full `(python, abi, platform)` tag triple.

The buffer protocol is py311-only, which is why `abi3-py38` builds omit it.

## NumPy → Tensor copy strategy

`python-common/src/tensor.rs` holds `copy_numpy_to_tensor_dyn`, which
inspects the source array's strides and dispatches three ways:

| Path | Source layout | Strategy | Cost |
|------|---------------|----------|------|
| 1 | Fully contiguous | `copy_from_slice` (memcpy), rayon-parallel ≥ 256 KiB | Lower bound |
| 2 | Strided with contiguous inner rows | Per-row memcpy over outer dims | ≈ 5 % of Path 1 |
| 3 | Fully strided (transposed, every-other) | `np.ascontiguousarray()` then Path 1 | ≈ 4× Path 1 |

`from_numpy` **copies**; it is not zero-copy. For a genuinely zero-copy
handoff use the capsule protocol or a pinned tensor.

A stride-padded **destination** is handled ahead of all three: a DMA-BUF or
PBO allocated with GPU pitch alignment exposes `stride × rows` while the
logical element count is smaller, so the copy places `row_elems` per row and
steps the padding. `rows` is derived from the mapping, not from the image
height: it is `H` per packed image, `C × H` per planar one and the combined
`H·k` per semi-planar one, times any batch.

Reads use the same geometry. `memoryview`, `np.asarray` and `TensorMap.numpy()`
take their strides from `edgefirst_tensor::protocol::c_byte_strides`, the
convention the descriptor, blob and C API report (see
`crates/tensor/ARCHITECTURE.md` § Shape, strides and planes), so a padded planar
tensor puts the pitch on the row dimension and `pitch × H` on the plane
dimension. A tight `W*C` read of a padded tensor shears every row after the
first.

## Mapping, pinning and sync

`Tensor.map()` returns a `TensorMap` context manager that unmaps on exit —
required because `Pbo` and `Dma` mappings hold driver state that must be
released deterministically.

The tensor core separates **address** from **coherency**: `pin_host()`
yields a `HostPin` that borrows nothing and outlives any guard, and
`sync_for_cpu` / `sync_for_device` bracket CPU access independently.

## Errors and panics

Every `#[pymethods]` block and `#[pyfunction]` carries `#[py_guard]` (the `edgefirst-py-guard` proc-macro) on the line directly above it; `make lint-py-guard` (`scripts/check-py-guard.sh`) fails on one that does not. The attribute runs each body under `catch_unwind`, so a panic raises `RuntimeError("internal error")` instead of PyO3's `PanicException`, and leaves the Python-visible signature unchanged. A body that releases the GIL does so inside the guarded closure. The getters PyO3 generates for a `#[pyclass(get_all)]` (`Capability`, `EncodedFrame`, `EncoderInfo`, `StreamInfo`, `ImageInfo` and `D3d11Layout`) have no `#[pymethods]` body and run outside the guard; each clones a field into a Python object.

An allocation failure in the bindings or in a wrapped crate (`AllocationFailed`, nested ones included) raises `MemoryError("cannot allocate N bytes")`. The `alloc` module holds the fallible helpers for caller- or data-sized allocations, and `SeqArg<T>` takes the place of a `Vec<T>` argument so a sequence's length is reserved fallibly during extraction.

The `test-hooks` feature adds `_test_panic()` to each extension module, `_PanicProbe` to `edgefirst.image` and `_mask_to_numpy()` to `edgefirst.decoder`, and installs `edgefirst-alloc-fault`'s `FailingAllocator` as the extension's global allocator, which `_mask_to_numpy()` arms. `make test-python` and the differential venvs build with it; release wheels do not.

### Calls that can still end the process

Each site below carries an `// ABORT:` comment at the call. PyO3 also copies every `str` argument into a `String` with the infallible allocator during extraction, before the guard runs; those copies are not listed per site.

- `src/infer.rs`, PyO3's extraction of the `metadata` dict into a `BTreeMap<String, String>`, in `model_signals_from_object` and in `infer_ultralytics_schema`'s argument (2 calls): allocates each map node and copied string with the infallible allocator, and ends the process when the allocator refuses one.

## Buffer statistics

`edgefirst.image.ImageProcessor.buffer_stats()` and `release_buffers()` wrap `ImageProcessor::buffer_stats` and `release_buffers`; the GL worker round trip runs with the GIL released. `edgefirst.codec.buffer_stats()` and `release_buffers()` are module functions acting on the calling thread's image decoder, the one `decode_into`, `decode_file_into` and `Tensor.decode_image` share; a thread that has not decoded lists the same entries, each with `bytes` 0. Both return `BufferStats` objects (`buffer_stats.rs`) with read-only `backend`, `name`, `memory`, `bytes`, `allocations` and `uses`. `memory` is one of `"heap"`, `"shm"`, `"dmabuf"`, `"gpu_texture"`, `"driver_mapped"` and `"other"`. Each wheel registers its own `BufferStats` type, whose `__module__` is `edgefirst.image` or `edgefirst.codec`.

## Process-shutdown safety

The image crate's GL backend installs a defence-in-depth shutdown strategy
to survive Python's non-deterministic finalization order — see
[`crates/image/ARCHITECTURE.md#process-shutdown-resource-cleanup`](https://github.com/EdgeFirstAI/hal/blob/main/crates/image/ARCHITECTURE.md#process-shutdown-resource-cleanup).
The bindings inherit it; they add no Python-specific finalizers and rely on
the Rust `Drop` chain.

## Build

```bash
maturin develop -m crates/python-tensor/Cargo.toml   # editable, one package
make build-python                                    # all packages
make wheels                                          # + layout gate
```

`module-name` in each `pyproject.toml` uses the dotted path
(`edgefirst.tensor._tensor`) with `python-source` pointing at the package's
`python/` tree.

## Cross-References

- Testing: [TESTING.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/python-common/TESTING.md)
- Tensor core: [../tensor/ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor/ARCHITECTURE.md)
- C ABI: [../tensor-capi/ARCHITECTURE.md](https://github.com/EdgeFirstAI/hal/blob/main/crates/tensor-capi/ARCHITECTURE.md)
