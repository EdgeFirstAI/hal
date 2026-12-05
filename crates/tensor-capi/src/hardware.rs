// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! AHardwareBuffer and IOSurface accessors.

use std::ffi::{c_char, c_int, c_void};

#[cfg(any(target_os = "android", target_os = "macos", target_os = "ios"))]
use crate::handle::tensor_arg;
#[cfg(target_os = "android")]
use crate::handle::{into_handle, read_dims};
#[cfg(target_os = "android")]
use crate::last_error::{fail, invalid};
#[cfg(target_os = "android")]
use edgefirst_tensor::{DType, TensorDyn};
#[cfg(target_os = "android")]
use std::ffi::CStr;

use crate::handle::EfTensor;
use crate::last_error::{set_last_error, shield_int, shield_ptr};

/// Platforms: Android.
///
/// Wrap an AHardwareBuffer.
///
/// @return a new tensor the caller must free with `ef_tensor_free`, or
///         `NULL` with `errno` set: `EINVAL` for a `NULL` `buffer`/`dims`,
///         `ndim` of 0 or above 8, or an unknown `dtype`; `ENOTSUP` off
///         Android; `ENOMEM` when an allocation fails; `EIO` on an internal
///         error; or another errno translated from the backend's error.
///
/// # Safety
/// `buffer` and `dims` must be valid when non-NULL.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_from_hardware_buffer(
    dtype: u32,
    buffer: *mut c_void,
    dims: *const u64,
    ndim: u32,
    name: *const c_char,
) -> *mut EfTensor {
    shield_ptr(|| {
        #[cfg(not(target_os = "android"))]
        {
            let _ = (dtype, buffer, dims, ndim, name);
            set_last_error("from_hardware_buffer: AHardwareBuffer is Android only");
            Err(libc::ENOTSUP)
        }
        #[cfg(target_os = "android")]
        {
            if buffer.is_null() || ndim > 8 {
                return Err(invalid(
                    "from_hardware_buffer: null buffer or more than 8 dimensions",
                ));
            }
            // SAFETY: this function's own contract.
            let shape = unsafe { read_dims(dims, ndim, "from_hardware_buffer") }?;
            let Some(dt) = DType::from_code(dtype) else {
                return Err(invalid(&format!(
                    "from_hardware_buffer: unknown dtype code {dtype}"
                )));
            };
            let name_opt = if name.is_null() {
                None
            } else {
                // SAFETY: `name` is non-null and NUL-terminated by this
                // function's contract.
                unsafe { CStr::from_ptr(name) }.to_str().ok()
            };
            // SAFETY: this function's own contract.
            let t = unsafe { TensorDyn::from_hardware_buffer(buffer, &shape, dt, name_opt) }
                .map_err(|e| fail("from_hardware_buffer", &e))?;
            into_handle(t)
        }
    })
}

/// Platforms: Android.
///
/// Borrowed AHardwareBuffer pointer.
///
/// @return the pointer, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         handle, `ENOTSUP` for a tensor with no AHardwareBuffer and off
///         Android, `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_hardware_buffer_ptr(t: *const EfTensor) -> *mut c_void {
    shield_ptr(|| {
        #[cfg(not(target_os = "android"))]
        {
            let _ = t;
            set_last_error("hardware_buffer_ptr: AHardwareBuffer is Android only");
            Err(libc::ENOTSUP)
        }
        #[cfg(target_os = "android")]
        {
            let inner = tensor_arg(t, "hardware_buffer_ptr")?;
            inner.hardware_buffer_ptr().ok_or_else(|| {
                set_last_error("hardware_buffer_ptr: not an AHardwareBuffer tensor");
                libc::ENOTSUP
            })
        }
    })
}

/// Platforms: Android.
///
/// Physical AHardwareBuffer dimensions in texels.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle, `width` or `height`; `ENOTSUP` for a tensor with no
///         AHardwareBuffer and off Android; `EIO` on an internal error.
///
/// # Safety
/// `width` and `height` must be writable when non-NULL.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_hardware_buffer_physical_dims(
    t: *const EfTensor,
    width: *mut usize,
    height: *mut usize,
) -> c_int {
    shield_int(|| {
        #[cfg(not(target_os = "android"))]
        {
            let _ = (t, width, height);
            set_last_error("hardware_buffer_physical_dims: AHardwareBuffer is Android only");
            libc::ENOTSUP
        }
        #[cfg(target_os = "android")]
        {
            if width.is_null() || height.is_null() {
                return invalid("hardware_buffer_physical_dims: null width or height");
            }
            let inner = match tensor_arg(t, "hardware_buffer_physical_dims") {
                Ok(inner) => inner,
                Err(rc) => return rc,
            };
            match inner.hardware_buffer_physical_dims() {
                Some((w, h)) => {
                    // SAFETY: both are non-null and writable by this
                    // function's contract.
                    unsafe {
                        *width = w;
                        *height = h;
                    }
                    0
                }
                None => {
                    set_last_error("hardware_buffer_physical_dims: not an AHardwareBuffer tensor");
                    libc::ENOTSUP
                }
            }
        }
    })
}

/// Platforms: macOS, iOS.
///
/// Borrowed IOSurfaceRef.
///
/// @return the reference, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         handle, `ENOTSUP` for a tensor with no IOSurface and off Apple
///         platforms, `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_iosurface_ref(t: *const EfTensor) -> *mut c_void {
    shield_ptr(|| {
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = t;
            set_last_error("iosurface_ref: IOSurface is Apple-platform only");
            Err(libc::ENOTSUP)
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let inner = tensor_arg(t, "iosurface_ref")?;
            inner.iosurface_ref().ok_or_else(|| {
                set_last_error("iosurface_ref: not an IOSurface tensor");
                libc::ENOTSUP
            })
        }
    })
}
