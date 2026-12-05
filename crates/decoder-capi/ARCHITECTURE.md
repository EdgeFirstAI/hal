<!--
SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
SPDX-License-Identifier: Apache-2.0
-->

# edgefirst-decoder-capi — Architecture

C ABI for `edgefirst-decoder`. Ships as **`libedgefirst_decoder`** with `edgefirst/decoder.h`.

This library turns model-output tensors into `ef_detect_box` lists and segmentation masks. Box / mask / tile layouts are declared in header-only `edgefirst/detect.h`. It links `libedgefirst_tensor.so` dynamically. pkg-config: `Requires: edgefirst-tensor` and `Requires.private: edgefirst-decoder-abi`.

Exported symbols are `ef_*` only. Tiled merge helpers (`ef_tiled_frame_accumulator`, `ef_lift_tile_boxes`, `ef_merge_tiled_detections`) live here; tile *planning* that needs an `ImageProcessor` stays on `libedgefirst_image`.

**ABI versioning.** `ef_decoder_abi_version()` returns `5`. The rules that govern when it moves, when a by-value struct may gain a field in place, and what mixing versions across the five libraries is allowed to do are in [§ C ABI Stability and Versioning](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#c-abi-stability-and-versioning). Layouts declared in `detect.h`, including `ef_preprocess_spec`, are pinned by [`tests/c/test_layout_goldens.c`](tests/c/test_layout_goldens.c).

**The C error convention.** Every exported function runs under one of the guards in `last_error.rs` (`shield_status`, `shield_value`, `shield_ptr`, `shield_const_ptr`, `shield_void`), ported from the tensor library's. An `int` status is `0` on success and `-1` with `errno` set on failure; a pointer is `NULL` with `errno` set; a value-returning function returns a documented sentinel with `errno` set, and where the sentinel is also a valid value its header doc says to clear `errno` before the call. `EINVAL` is an invalid argument, `ENOMEM` an allocation failure, `EIO` an internal error, and `EACCES`, `EBADMSG`, `ENODATA`, `ENOENT`, `ENOTSUP`, `ERANGE` and the errno of a failed file read keep their meanings. A guard catches any panic: the function returns its failure value, `errno` is `EIO` and the last error is `"internal error"`; a `void` function records the same. A success leaves `errno` and the last error unchanged. On Windows a failure sets the C runtime's `errno` and then `GetLastError()`. The first guarded call installs a process-wide panic hook that logs the payload at `error` level through the `log` facade instead of printing it, and chains to the previous hook only when `EF_PANIC_VERBOSE=1`. `ef_decoder_last_error_message` is the thread-local, advisory reason for the calling thread's last failure, and `ef_decoder_last_error_bytes` the size of the allocation it could not make. Caller-sized copies (strings, shapes, anchors, boxes, tracks, mask views) are allocated fallibly. `ef_decoder_decode_tracked` updates the tracker before it copies the results out; a failure after the update leaves the tracker advanced by that frame.

**Model configuration.** `ef_model_config_resolve` wraps `edgefirst_decoder::model_config`. Its preprocessing leaves as an `ef_preprocess_spec`, a plain value declared in header-only `detect.h` together with the `EF_FIT_*`, `EF_LETTERBOX_PLACEMENT_*`, `EF_PAD_SPACE_*` and `EF_INTERPOLATION_*` codes it carries, so `libedgefirst_image` consumes it without either library linking the other. Like every by-value struct here it has no `struct_size` handshake: it grows by major bump or successor type, as the root ARCHITECTURE.md sets out, and its layout is pinned by the decoder's layout goldens.

### Calls that can still end the process

Each site below carries an `// ABORT:` comment at the call. They are on setup paths, sized by the caller's configuration.

- `src/decode.rs`, `ConfigOutput` clones in `ef_decoder_new` (1 call): each clone copies the output's shape, dshape and anchors, and ends the process when that allocation fails.
- `src/model_config.rs`, the `ModelOverrides` clone in `ef_model_overrides_set` (1 call): copies the overrides, whose labels are sized by the caller's earlier calls, and ends the process when that allocation fails.
- `src/infer.rs`, the signals clone in `EfInferSignals::to_signals`, used by `ef_model_config_resolve` (1 call): copies the signals' tensors and metadata, sized by the caller's earlier calls, and ends the process when that allocation fails.

See [README.md](README.md) for usage and [tests/c/](tests/c/) for the link-and-run consumer.
