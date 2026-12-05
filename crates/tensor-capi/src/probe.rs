// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Process-wide capability probes and telemetry counters.

use std::ffi::{c_char, c_int, CStr};

use edgefirst_tensor::{DType, PixelFormat};

use crate::last_error::{echo, invalid, shield_value};

/// Whether CUDA interop symbols resolved. Declared and answered on every
/// platform; `1` only where a CUDA runtime loaded.
///
/// @return 1 or 0, or -1 with `errno` set to `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_is_cuda_available() -> c_int {
    shield_value(-1, || Ok(i32::from(edgefirst_tensor::is_cuda_available())))
}

/// Whether Linux DMA-BUF allocation is available. Declared and answered on
/// every platform; `1` only on Linux. `ef_is_gpu_buffer_available` is the
/// portable question.
///
/// @return 1 or 0, or -1 with `errno` set to `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_is_dma_available() -> c_int {
    shield_value(-1, || Ok(i32::from(edgefirst_tensor::is_dma_available())))
}

/// Whether a platform GPU-coherent buffer kind can be allocated: a DMA-BUF on
/// Linux, an IOSurface on macOS and iOS, an AHardwareBuffer on Android, a
/// D3D11 texture on Windows. Declared and answered on every platform.
///
/// @return 1 or 0, or -1 with `errno` set to `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_is_gpu_buffer_available() -> c_int {
    shield_value(-1, || {
        Ok(i32::from(edgefirst_tensor::is_gpu_buffer_available()))
    })
}

/// Whether IOSurface allocation is available. Declared and answered on every
/// platform; `1` only on macOS and iOS. `ef_is_gpu_buffer_available` is the
/// portable question.
///
/// @return 1 or 0, or -1 with `errno` set to `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_is_iosurface_available() -> c_int {
    shield_value(-1, || {
        Ok(i32::from(edgefirst_tensor::is_iosurface_available()))
    })
}

/// Whether POSIX shared memory allocation is available. Declared and answered
/// on every platform; `1` only where `/dev/shm` is writable, so not on
/// Windows.
///
/// @return 1 or 0, or -1 with `errno` set to `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_is_shm_available() -> c_int {
    shield_value(-1, || Ok(i32::from(edgefirst_tensor::is_shm_available())))
}

/// Whether this platform can honour a tile-compression request for `format`/`dtype`.
///
/// `format` is a wire code (`"NV12"`, `"rgba8"`).
///
/// @return 1 when a request can be honoured, 0 otherwise, or -1 with
///         `errno` set: `EINVAL` for a `NULL`, non-UTF-8 or unknown
///         `format`, or an unknown `dtype`; `EIO` on an internal error.
///
/// # Safety
/// `format` must be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_platform_compression_support(
    format: *const c_char,
    dtype: u32,
) -> c_int {
    shield_value(-1, || {
        if format.is_null() {
            return Err(invalid("platform_compression_support: null format"));
        }
        // SAFETY: `format` is non-null and NUL-terminated by this
        // function's contract.
        let Ok(s) = (unsafe { CStr::from_ptr(format) }).to_str() else {
            return Err(invalid("platform_compression_support: format is not UTF-8"));
        };
        let Some(fmt) = PixelFormat::from_str_code(s) else {
            return Err(invalid(&format!(
                "platform_compression_support: unknown format {:?}",
                echo(s)
            )));
        };
        let Some(dt) = DType::from_code(dtype) else {
            return Err(invalid(&format!(
                "platform_compression_support: unknown dtype code {dtype}"
            )));
        };
        Ok(i32::from(edgefirst_tensor::compression_support(fmt, dt)))
    })
}

/// Number of `EF_COMPRESSION_REQUEST_ANY` requests that fell back to a
/// linear layout.
///
/// @return the count, or 0 with `errno` set to `EIO` on an internal error.
///         0 is also a count: set `errno` to 0 before the call to tell the
///         two apart.
#[no_mangle]
pub extern "C" fn ef_compression_fallback_count() -> u64 {
    shield_value(0, || Ok(edgefirst_tensor::compression_fallback_count()))
}
