<!--
SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
SPDX-License-Identifier: Apache-2.0
-->

# edgefirst-tracker-capi — Architecture

C ABI for `edgefirst-tracker`. Ships as **`libedgefirst_tracker`** with `edgefirst/tracker.h`.

ByteTrack. Detections cross as a plain `ef_detect_box` array, so this library has **no** `DT_NEEDED` on tensor or decoder. `tracker.h` includes `edgefirst/detect.h` for the type; pkg-config uses `Requires.private: edgefirst-decoder` so Cflags arrive without forcing a dynamic link.

Exported symbols are `ef_*` only.

Source layout: `bytetrack.rs` (entry points), `error.rs` (errno plus thread-local last error and refused-allocation size, errno-preserving `catch_unwind` guards).

Every entry point is guarded: a panic is caught and never unwinds into C. Pointer-returning functions return `NULL` and status functions return -1, with `errno` set; a successful call leaves `errno` exactly as the caller set it. `EINVAL` is a NULL argument, a NULL detection array with a nonzero count, or an out-of-range track index; `ENOMEM` is a refused allocation, whether copying the caller's detections in or the tracks out; `EIO` is a caught panic (message "internal error"). The first guarded call installs a process-wide panic hook that logs the payload at `error` level through the `log` facade instead of printing it, and chains to the previous hook only when `EF_PANIC_VERBOSE=1`. `ef_tracker_last_error_message()` returns the thread's last failure message, `""` when none has failed, and a successful call leaves it unchanged. `ef_tracker_last_error_bytes()` returns the byte count the last `ENOMEM` failure was refused, or 0. `ef_track_info_list_len` returns 0 for a NULL list with `errno` `EINVAL`. A failing `ef_bytetrack_update` leaves the tracker unchanged, so the frame may be submitted again.

**ABI versioning.** `ef_tracker_abi_version()` returns `2`; the rules that govern when it moves, when a by-value struct may gain a field in place, and what mixing versions across the five libraries is allowed to do are in [§ C ABI Stability and Versioning](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#c-abi-stability-and-versioning). `tracker.h` declares one by-value struct (`ef_track_info`) and has **no** `tests/c/test_layout_goldens.c` pinning it — a gap to close before 1.0.

See [README.md](README.md) for usage and [tests/c/](tests/c/) for the link-and-run consumer.
