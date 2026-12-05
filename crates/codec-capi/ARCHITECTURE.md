<!--
SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
SPDX-License-Identifier: Apache-2.0
-->

# edgefirst-codec-capi — Architecture

C ABI for `edgefirst-codec`. Ships as **`libedgefirst_codec`** with `edgefirst/codec.h`.

This library decodes JPEG/PNG into a caller-supplied `ef_tensor`, encodes JPEG from one, and runs the video encoders and decoders. It links `libedgefirst_tensor.so` (`DT_NEEDED` + `RUNPATH $ORIGIN`) instead of embedding a private tensor copy. pkg-config: `Requires: edgefirst-tensor`.

Exported symbols are `ef_*` only (version script / exported-symbols list). Constructors (`ef_image_decoder_new`, `ef_video_decoder_new`, …) live here; tensor accessors live only in `libedgefirst_tensor`.

## Modules

| Module | C surface |
|---|---|
| `error.rs` | errno mapping of `CodecError`, the thread-local `ef_codec_last_error_message` and `ef_codec_last_error_bytes`, and the guards every entry point runs in |
| `engine.rs` | `ef_codec`, `ef_codec_engine`, `ef_codec_direction`, `ef_codec_transfer`, names, and the `ef_codec_capabilities` list |
| `decoder.rs` | `ef_image_decoder`, the availability probes, `ef_codec_save_jpeg`, `ef_codec_colorimetry_from_v4l2` |
| `encoder.rs` | `ef_image_encoder` |
| `stats.rs` | `ef_image_decoder_buffer_stats` and `ef_image_decoder_release_buffers` |
| `video.rs` | `ef_video_encoder_config`, `ef_video_encoder`, `ef_video_decoder`, `ef_video_frame` |

Enums cross the ABI as `uint32_t` and are checked on the way in, so a value outside an enum is `EINVAL` rather than undefined behaviour in Rust.

## Video: push in, pull out

The Rust encoder returns access units from `encode` and `flush`, and the decoder returns `DecodeEvent`s from `decode` and `flush`. The C objects queue them, and the caller pulls one at a time (`ef_video_encoder_next_packet`, `ef_video_decoder_next_event`), so no call hands back a caller-freed array. A batch the queue cannot grow to take is held whole beside it and pulled after the queued results; while one is held, `encode`, `flush` and `decode` first move it into the queue and, when that fails, return `ENOMEM` without calling the codec, so a call that returns 0 has queued everything it produced. A packet points into the encoder and lives until the next pull. A frame is its own object owning the `DecodedFrame`, so its pool buffer stays out of the pool until `ef_video_frame_free`; `ef_video_frame_tensor` lends the frame's tensor handle (`TensorDyn::as_raw`) without taking a reference, so the pool's slot accounting is unchanged. `ef_video_decoder_stream_info` returns the info of the last `RECONFIGURED` event pulled, not the backend's newest, so it always describes the frames being pulled.

`ef_video_decoder_new_with_pool` takes over the caller's reference to each tensor only on success: it retains each, opens the decoder, and releases the caller's references after. Taking them over rather than sharing them keeps each pool tensor's handle count at one, which the tensor library requires for the CPU write maps software decoders make.

## Structs

`ef_codec_capability`, `ef_video_packet`, `ef_video_encoder_info` and `ef_video_stream_info` are owned by the library and read through the pointers it returns, so fields may be appended without breaking callers. `ef_codec_region` is the one struct a caller fills (a crop passed by pointer); it is four `uint32_t` and does not change.

**ABI versioning.** `ef_codec_abi_version()` returns `4`. The rules that govern when it moves, and what mixing versions across the five libraries is allowed to do, are in [§ C ABI Stability and Versioning](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#c-abi-stability-and-versioning).

**The C error convention.** Every exported function runs under one of the guards in `error.rs` (`guard`, `guard_value`, `guard_new`, `guard_ptr`, `guard_const_ptr`, `guard_void`), the same convention the tensor, image and decoder libraries follow. An `int` status is `0` on success and `-1` with `errno` set on failure; a pointer is `NULL` with `errno` set; a value-returning function returns a documented sentinel with `errno` set, and where the sentinel is also a valid value its header doc says to clear `errno` before the call. `EINVAL` is an invalid argument, `ENOMEM` an allocation failure, `EIO` an internal error; `ENODEV`, `ENOTSUP`, `EAGAIN`, `ETIMEDOUT`, `EBADMSG`, `ENOSPC`, `EACCES` and `ENOENT` keep their meanings. A guard catches any panic: the function returns its failure value, `errno` is `EIO` and the last error is `"internal error"`; a `void` function records the same. A success leaves `errno` as the caller set it, even when the work inside the call made a system call that failed, and leaves the last error unchanged. On Windows a failure sets the C runtime's `errno` and then `GetLastError()`. The first guarded call installs a process-wide panic hook that logs the payload at `error` level through the `log` facade instead of printing it, and chains to the previous hook only when `EF_PANIC_VERBOSE=1`. `ef_codec_last_error_message` is the thread-local, advisory reason for the calling thread's last failure, and `ef_codec_last_error_bytes` the size of the allocation it could not make. Strings the library hands out (capability devices and formats, encoder info, stream info) and the decoder pool's handle list are allocated fallibly, and a failure detail repeats at most 64 bytes of a caller's string.

**Buffer statistics.** `ef_image_decoder_buffer_stats` copies `ImageDecoder::buffer_stats` into a caller array of `ef_buffer_stats`, and `ef_image_decoder_release_buffers` calls `ImageDecoder::release_buffers`, with the image library's contract. Every entry names the backend `"codec"`. The `backend` and `name` strings come from static tables in `stats.rs`, which a unit test checks against every buffer name and backend in `crates/codec/src`. A name missing from them reads as `"unknown"`. `ef_buffer_stats` and `ef_buffer_memory` are declared in `tensor.h`; the V4L2 JPEG decoder's OUTPUT buffer is `EF_BUFFER_MEMORY_DRIVER_MAPPED`.

See [README.md](README.md) for usage and [tests/c/](tests/c/) for the consumers; `tests/c/test_codec_api.c` runs the whole surface, including an H.264 round trip where the machine has hardware for it.
