<!--
SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
SPDX-License-Identifier: Apache-2.0
-->

# edgefirst-image-capi — Architecture

C ABI for `edgefirst-image`. Ships as **`libedgefirst_image`** with `edgefirst/image.h`.

This library mints tensors (`ef_image_processor_create_image`) and converts, resizes, letterboxes and draws. It links `libedgefirst_tensor.so` dynamically. Detection primitives used when drawing live in header-only `edgefirst/detect.h` (`Requires.private: edgefirst-decoder-abi`). pkg-config: `Requires: edgefirst-tensor`.

Exported symbols are `ef_*` only. Tensor accessors are not re-exported.

**ABI versioning.** `ef_image_abi_version()` returns `6`. The rules that govern when it moves, when a by-value struct may gain a field in place, and what mixing versions across the five libraries is allowed to do are in [§ C ABI Stability and Versioning](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#c-abi-stability-and-versioning). `image.h` declares two by-value structs (`ef_tiling_config`, `ef_tile_spec`) and, unlike `tensor` and `decoder`, has **no** `tests/c/test_layout_goldens.c` pinning them — a gap to close before 1.0.

**The C error convention.** Every exported function runs under one of the guards in `last_error.rs` (`shield_status`, `shield_value`, `shield_ptr`, `shield_const_ptr`, `shield_void`), ported from the tensor library's. An `int` status is `0` on success and `-1` with `errno` set on failure; a pointer is `NULL` with `errno` set; a value-returning function returns a documented sentinel with `errno` set, and where the sentinel is also a valid value its header doc says to clear `errno` before the call. `EINVAL` is an invalid argument, `ENOMEM` an allocation failure, `EIO` an internal error, and `ENOTSUP`, `EACCES` and `ENOSPC` keep their meanings. A guard catches any panic: the function returns its failure value, `errno` is `EIO` and the last error is `"internal error"`; a `void` function records the same. A success leaves `errno` and the last error unchanged. On Windows a failure sets the C runtime's `errno` and then `GetLastError()`. The first guarded call installs a process-wide panic hook that logs the payload at `error` level through the `log` facade instead of printing it, and chains to the previous hook only when `EF_PANIC_VERBOSE=1`. `ef_image_last_error_message` is the thread-local, advisory reason for the calling thread's last failure, and `ef_image_last_error_bytes` the size of the allocation it could not make. Caller-sized copies (boxes, masks, mask views) are allocated fallibly.

**Buffer statistics.** `ef_image_processor_buffer_stats` copies `ImageProcessor::buffer_stats` into a caller array of `ef_buffer_stats`, and `ef_image_processor_release_buffers` calls `ImageProcessor::release_buffers`. The `backend` and `name` strings come from static tables in `stats.rs`, which a unit test checks against every buffer name and backend in `crates/image/src`. A name missing from them reads as `"unknown"`. `ef_buffer_stats` and `ef_buffer_memory` are declared in `tensor-abi` and emitted into `tensor.h`, so any library reporting its buffers shares them; `edgefirst-tensor` maps `BufferMemory` to `ef_buffer_memory` one to one, with `EF_BUFFER_MEMORY_OTHER` (255) for a variant added later.

`ef_convert_options_from_spec` consumes the `ef_preprocess_spec` the decoder library produces, interpolation included; the struct is described in [the decoder's ARCHITECTURE.md](../decoder-capi/ARCHITECTURE.md).

See [README.md](README.md) for usage and [tests/c/](tests/c/) for the link-and-run consumer.
