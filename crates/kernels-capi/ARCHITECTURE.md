<!--
SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
SPDX-License-Identifier: Apache-2.0
-->

# edgefirst-kernels-capi — Architecture

C ABI for `edgefirst-kernels`. Ships as **`libedgefirst_kernels`** with `edgefirst/kernels.h`.

Tensors cross as caller-owned `ef_kernel_view`s, so this library has **no** `DT_NEEDED` on tensor or any other sibling; `scripts/check-single-home.sh` checks the built library for it.

Source layout: `types.rs` (the `#[repr(C)]` values), `view.rs` (view to tensor conversion), `pool.rs` (C pool to `Pool` trampoline), `error.rs` (errno plus thread-local last error and refused-allocation size, errno-preserving `catch_unwind` guards), `plans.rs` (entry points).

Every entry point is guarded: a panic is caught and never unwinds into C. The first guarded call installs a process-wide panic hook that logs the payload at `error` level through the `log` facade instead of printing it, and chains to the previous hook only when `EF_PANIC_VERBOSE=1`. Status entry points return 0 or -1 with `errno` set, and every guard leaves `errno` exactly as the caller set it when the call succeeds: `EINVAL` for NULL pointers (a NULL array with a nonzero count included), unknown dtype, box-format, binary-op, activation or TFLite-kernels values, rank above 6, a view whose `data` is not aligned to its element type, an output whose memory span overlaps any input's (interleaved views of one buffer included; inputs may overlap each other), an attention scratch built for another shape or kernel, `InvalidArgument`; `EIO` for a caught panic, including a panicking pool task (message "internal error"); `ENOTSUP` for `Unsupported` and `ForcedTierUnavailable`; `ENOMEM` when an allocation fails, whether copying a params array (levels, requantizations, bias, weights) or building an attention scratch. `ef_kernels_last_error_message()` returns the thread's last failure message, `""` when none has failed, and a successful call leaves it unchanged; the pointer stays valid until that thread's next failing call. `ef_kernels_last_error_bytes()` returns the byte count the last `ENOMEM` failure was refused, or 0. A failed `plan_new` always leaves `*out` NULL when `out` is non-NULL. `plan_free` returns nothing, treats NULL as a no-op, and, like every entry point, absorbs a panic instead of unwinding into C.

`plan_run` allocates nothing on success; attention's packing buffers live in the caller's `ef_attention_scratch`, made once per call shape by `ef_attention_scratch_new` and freed by `ef_attention_scratch_free`. `f16` tensors cross as `uint16_t` storage. Before building any slice it computes the views' byte spans (`edgefirst_kernels::ByteSpan`) from the data pointers and the validated layouts and rejects an output overlapping any input, because a Rust `&[T]` and `&mut [T]` over shared bytes would be undefined behaviour even where the views address disjoint elements.

**Pools.** `pool.rs` hands the C `run` a trampoline that catches a panicking task instead of unwinding into C. Such a task's block was already claimed and is not rerun, so the adapter records the panic and `plan_run` returns -1 / `EIO` / "internal error" rather than 0 with partial output. Worker threads need about 64 KiB of stack headroom for the kernels' staging buffers.

**ABI versioning.** `ef_kernels_abi_version()` returns `2`. Any change to a C type's layout, including a field added to any params struct, or to the meaning of a return value, bumps it; the governing rules are in [§ C ABI Stability and Versioning](https://github.com/EdgeFirstAI/hal/blob/main/ARCHITECTURE.md#c-abi-stability-and-versioning).

See [README.md](README.md) for usage and [tests/c/](tests/c/) for the link-and-run consumer.
