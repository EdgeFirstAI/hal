// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Windows D3D11 texture tensor surface.
//!
//! Every export here exists on every platform and fails with `ENOTSUP` off
//! Windows.
//!
//! The two constructors take `dims` as the tensor's shape, read
//! `width`/`height` from the texture, and fail with `EINVAL` when the shape
//! does not match the texture.

use std::ffi::{c_char, c_int, c_void};

use edgefirst_tensor_abi::EfD3d11Layout;

use crate::handle::EfTensor;
use crate::last_error::{set_last_error, shield_int, shield_ptr, shield_value};

#[cfg(target_os = "windows")]
use crate::handle::{into_handle, read_dims, tensor_arg};
#[cfg(target_os = "windows")]
use crate::last_error::{echo, fail, invalid, set_last_error_classified};

/// Record that a D3D11 export was called off Windows, under `what`, and
/// return `ENOTSUP`.
#[cfg(not(target_os = "windows"))]
fn windows_only(what: &str) -> c_int {
    set_last_error(&format!("{what}: D3D11 is Windows only"));
    libc::ENOTSUP
}

/// Platforms: Windows.
///
/// The process `ID3D11Device*`, created on first call. Borrowed: no
/// reference is transferred. A caller that keeps the pointer past this
/// library's lifetime must `AddRef` it, and must not `Release` the pointer
/// returned here.
///
/// Every texture tensor this library allocates lives on this device.
///
/// @retval `NULL` with `errno` set: `EIO` when no device could be created
///         (no adapter, or `D3D11CreateDevice` failed --
///         `ef_tensor_last_error_message` carries the reason) or on an
///         internal error, `ENOTSUP` off Windows.
#[no_mangle]
pub extern "C" fn ef_d3d11_device() -> *mut c_void {
    shield_ptr(|| {
        #[cfg(target_os = "windows")]
        {
            match edgefirst_tensor::d3d11::device() {
                Ok(d) => Ok(d.raw()),
                Err(e) => {
                    set_last_error(&format!("d3d11_device: {e}"));
                    Err(libc::EIO)
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(windows_only("d3d11_device"))
        }
    })
}

/// Platforms: Windows.
///
/// Adopt a host-owned `ID3D11Device*` as the process device. The reference
/// stays the caller's; this library takes its own when it first uses the
/// device.
///
/// Must be called before anything that creates the device --
/// `ef_d3d11_device`, `ef_is_gpu_buffer_available`, or any texture
/// allocation. Once the device exists it cannot be replaced.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for `NULL` or a
///         pointer that is not a live `ID3D11Device`, `EBUSY` when the
///         device is already initialized, `ENOTSUP` off Windows, `EIO` on an
///         internal error.
///
/// # Safety
/// `device` must be `NULL` or a live `ID3D11Device *`.
#[no_mangle]
pub unsafe extern "C" fn ef_d3d11_use_external_device(device: *mut c_void) -> c_int {
    shield_int(|| {
        #[cfg(target_os = "windows")]
        {
            // SAFETY: `device` is NULL or a live `ID3D11Device *`.
            match unsafe { edgefirst_tensor::d3d11::use_external_device(device) } {
                Ok(()) => 0,
                Err(e) => {
                    let rc = match &e {
                        edgefirst_tensor::Error::InvalidOperation(_) => libc::EBUSY,
                        _ => libc::EINVAL,
                    };
                    fail("d3d11_use_external_device", &e);
                    rc
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = device;
            windows_only("d3d11_use_external_device")
        }
    })
}

/// Platforms: Windows.
///
/// The `ID3D11Texture2D*` backing this tensor. Borrowed: valid while the
/// tensor lives, and never `Release`d by the caller. To hand the texture to
/// another device or process use [`ef_tensor_d3d11_shared_handle`].
///
/// @retval `NULL` with `errno` set: `EINVAL` for a `NULL` tensor, `ENOTSUP`
///         for a tensor that is not a D3D11 texture and off Windows, `EIO`
///         on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_d3d11_texture(t: *const EfTensor) -> *mut c_void {
    shield_ptr(|| {
        #[cfg(target_os = "windows")]
        {
            let inner = tensor_arg(t, "d3d11_texture")?;
            inner.d3d11_texture().ok_or_else(|| {
                set_last_error("d3d11_texture: not a D3D11 texture tensor");
                libc::ENOTSUP
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = t;
            Err(windows_only("d3d11_texture"))
        }
    })
}

/// Platforms: Windows.
///
/// The texture geometry the HAL chose for this image: DXGI format, texel
/// dimensions, bytes per texel, and the matching GL internal format. The
/// dimensions are the texture's, which differ from the image's for
/// semi-planar and packed-YUV formats (see `ef_d3d11_layout`).
///
/// `out` is written only on success.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         tensor or `out`, `ENOTSUP` for a tensor that is not a D3D11
///         texture and off Windows, `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle; `out` must be writable for one
/// `ef_d3d11_layout`.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_d3d11_layout(
    t: *const EfTensor,
    out: *mut EfD3d11Layout,
) -> c_int {
    shield_int(|| {
        #[cfg(target_os = "windows")]
        {
            if out.is_null() {
                return invalid("d3d11_layout: null out");
            }
            let inner = match tensor_arg(t, "d3d11_layout") {
                Ok(inner) => inner,
                Err(rc) => return rc,
            };
            let Some(l) = inner.d3d11_layout() else {
                set_last_error("d3d11_layout: not a D3D11 texture tensor");
                return libc::ENOTSUP;
            };
            // SAFETY: `out` is non-null and writable for one `EfD3d11Layout`.
            unsafe {
                *out = EfD3d11Layout {
                    dxgi_format: l.dxgi_format,
                    texture_width: l.texture_width as u32,
                    texture_height: l.texture_height as u32,
                    bytes_per_texel: l.bytes_per_texel as u32,
                    gl_internal_format: l.gl_internal_format,
                };
            }
            0
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (t, out);
            windows_only("d3d11_layout")
        }
    })
}

/// Platforms: Windows.
///
/// An owned duplicate of the texture's NT shared handle; close it with
/// `CloseHandle`. It can be opened on a D3D12 device, on another D3D11
/// device, in CUDA, or duplicated into another process. Closing it does not
/// affect the tensor.
///
/// @retval `NULL` with `errno` set: `EINVAL` for a `NULL` tensor, `ENOTSUP`
///         for a tensor that is not a D3D11 texture and off Windows, `EIO`
///         on an internal error, or another errno translated from the
///         backend's error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_d3d11_shared_handle(t: *const EfTensor) -> *mut c_void {
    shield_ptr(|| {
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::IntoRawHandle;
            let inner = tensor_arg(t, "d3d11_shared_handle")?;
            inner
                .d3d11_shared_handle()
                .map(|h| h.into_raw_handle().cast::<c_void>())
                .map_err(|e| fail("d3d11_shared_handle", &e))
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = t;
            Err(windows_only("d3d11_shared_handle"))
        }
    })
}

/// Platforms: Windows.
///
/// The fence a GPU consumer waits on before reading this texture, and the
/// timeline value to wait for.
///
/// `*fence` and `*value` are set to `NULL`/0 first and stay that way on
/// every failure path. When no write has been recorded the call returns 0
/// with `*fence == NULL`.
///
/// When a write is recorded, `*fence` is an owned duplicate of the shared
/// fence's NT handle; close it with `CloseHandle`. Open it with
/// `ID3D12Device::OpenSharedHandle`, `ID3D11Device5::OpenSharedFence`, or
/// `cudaImportExternalSemaphore`, and wait for `*value`.
///
/// @return 0 on success, whether or not a write is recorded; or -1 with
///         `errno` set: `EINVAL` for a `NULL` tensor, `fence` or `value`;
///         `ENOTSUP` for a tensor that is not a D3D11 texture and off
///         Windows; `EIO` on an internal error; or another errno translated
///         from the backend's error.
///
/// # Safety
/// `t` must be `NULL` or a live handle; `fence` and `value` must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_gpu_completion(
    t: *const EfTensor,
    fence: *mut *mut c_void,
    value: *mut u64,
) -> c_int {
    shield_int(|| {
        if fence.is_null() || value.is_null() {
            set_last_error("gpu_completion: null fence or value");
            return libc::EINVAL;
        }
        // SAFETY: `fence` and `value` are non-null and writable.
        unsafe {
            *fence = std::ptr::null_mut();
            *value = 0;
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::IntoRawHandle;
            let inner = match tensor_arg(t, "gpu_completion") {
                Ok(inner) => inner,
                Err(rc) => return rc,
            };
            match inner.gpu_completion() {
                Ok(None) => 0,
                Ok(Some(c)) => {
                    // SAFETY: as above.
                    unsafe {
                        *fence = c.fence.into_raw_handle().cast::<c_void>();
                        *value = c.value;
                    }
                    0
                }
                Err(e) => fail("gpu_completion", &e),
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = t;
            windows_only("gpu_completion")
        }
    })
}

/// Platforms: Windows.
///
/// The fence value of the newest GPU write recorded on this tensor, or 0 when
/// there is none: the `*value` [`ef_tensor_gpu_completion`] reports, without
/// the duplicated fence handle.
///
/// @return the recorded value, or 0 with `errno` set: `EINVAL` for a `NULL`
///         tensor, `ENOTSUP` for a tensor that is not a D3D11 texture and
///         off Windows, `EIO` on an internal error. A texture with no
///         recorded write returns 0 and leaves `errno` unchanged: set
///         `errno` to 0 before the call to tell the two apart.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_gpu_write_value(t: *const EfTensor) -> u64 {
    shield_value(0, || {
        #[cfg(target_os = "windows")]
        {
            let inner = tensor_arg(t, "gpu_write_value")?;
            if inner.d3d11_texture().is_none() {
                set_last_error("gpu_write_value: not a D3D11 texture tensor");
                return Err(libc::ENOTSUP);
            }
            Ok(inner.gpu_write_value())
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = t;
            Err(windows_only("gpu_write_value"))
        }
    })
}

/// Platforms: Windows.
///
/// Record that the GPU work writing this texture completes at `value` of the
/// process device's shared fence -- the value a later
/// [`ef_tensor_gpu_completion`] reports. Monotonic: an older value never
/// displaces a newer one.
///
/// May be called while other threads hold the same handle and read the
/// tensor; it needs no exclusive access.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         tensor, `ENOTSUP` for a tensor that is not a D3D11 texture and
///         off Windows, `EIO` on an internal error, or another errno
///         translated from the backend's error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_set_gpu_write(t: *mut EfTensor, value: u64) -> c_int {
    shield_int(|| {
        #[cfg(target_os = "windows")]
        {
            let inner = match tensor_arg(t, "set_gpu_write") {
                Ok(inner) => inner,
                Err(rc) => return rc,
            };
            match inner.set_gpu_write(value) {
                Ok(()) => 0,
                Err(e) => fail("set_gpu_write", &e),
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (t, value);
            windows_only("set_gpu_write")
        }
    })
}

/// Platforms: Windows.
///
/// Wrap an existing `ID3D11Texture2D` as a tensor. The texture must live on
/// the process device ([`ef_d3d11_device`]) and match the layout the HAL
/// would have chosen for `format` at the texture's own dimensions.
/// Ownership stays with the caller: this takes its own reference, and the
/// tensor releases it when freed.
///
/// `dims`/`ndim` describe the tensor's grid: the allocation shape --
/// `[height, width, channels]` packed, `[channels, height, width]` planar,
/// `[combined_height, width]` semi-planar -- or the addressing shape. The
/// width and height are read from the texture description; a `dims` that
/// matches neither shape is `EINVAL`. The returned tensor carries the
/// allocation shape.
///
/// `format` is the wire descriptor (`"NV12"`, `"rgba8"`); `dtype` is an
/// `EF_DTYPE_*` code; `access` is an `EF_CPU_ACCESS_*` code and decides
/// whether a CPU staging texture is created alongside: `EF_CPU_ACCESS_NONE`
/// creates none. `name` may be `NULL`.
///
/// A semi-planar texture (`"NV12"`, `"NV16"`, `"NV24"`) carries the image's
/// row stride as its width, and is accepted only when that width is even
/// and equal to the staging row pitch the driver gives a texture of that
/// width; anything else is `EINVAL` with both numbers in the message.
///
/// @retval a new tensor the caller must free with `ef_tensor_free`.
/// @retval `NULL` with `errno` set: `EINVAL` for a `NULL`/unshaped argument,
///         an unknown format/dtype/access code, a non-UTF-8 `name`, or a
///         `dims` the texture does not have; the errno the backend's own
///         failure maps to when the import itself fails; `ENOMEM` when an
///         allocation fails; `ENOTSUP` off Windows; `EIO` on an internal
///         error.
///         `ef_tensor_last_error_message` carries the reason.
///
/// # Safety
/// `texture` must be a live `ID3D11Texture2D *` created on the process
/// device; `dims` must point to `ndim` readable `uint64_t`; `format` and
/// `name` must be `NULL` or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_from_d3d11_texture(
    texture: *mut c_void,
    dtype: u32,
    dims: *const u64,
    ndim: u32,
    format: *const c_char,
    access: u32,
    name: *const c_char,
) -> *mut EfTensor {
    shield_ptr(|| {
        #[cfg(target_os = "windows")]
        {
            let what = "from_d3d11_texture";
            // SAFETY: the caller contracts these pointers.
            let args = unsafe { ImportArgs::read(dims, ndim, format, dtype, access, name, what) }?;
            if texture.is_null() {
                return Err(invalid("from_d3d11_texture: null texture"));
            }
            // `dims` supplies the image width of a semi-planar texture.
            // SAFETY: the caller contracts `texture` is a live
            // `ID3D11Texture2D` on the process device.
            let geometry = unsafe {
                edgefirst_tensor::d3d11_texture_geometry(texture, args.format, Some(&args.shape))
            };
            let (width, height) = args.check_geometry(geometry, what)?;
            // SAFETY: as above; the constructor takes its own reference.
            let built = unsafe {
                edgefirst_tensor::TensorDyn::from_d3d11_texture(
                    texture,
                    width,
                    height,
                    args.format,
                    args.dtype,
                    args.access,
                    args.name.as_deref(),
                )
            };
            into_handle(built.map_err(|e| fail(what, &e))?)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (texture, dtype, dims, ndim, format, access, name);
            Err(windows_only("from_d3d11_texture"))
        }
    })
}

/// Platforms: Windows.
///
/// Open a shared D3D11 texture by its NT handle on the process device.
///
/// `handle` stays owned by the caller: this opens its own texture from it,
/// and the caller closes the handle with `CloseHandle`. When `fence` is
/// non-`NULL` it names a shared fence whose value `fence_value` is waited
/// for on the process device's immediate context; the fence handle is
/// duplicated and stays owned by the caller. Pass `NULL`/0 when there is
/// nothing to wait for.
///
/// `dims`, `format`, `dtype`, `access` and `name` follow
/// [`ef_tensor_from_d3d11_texture`], geometry check included.
///
/// @retval a new tensor the caller must free with `ef_tensor_free`.
/// @retval `NULL` with `errno` set, as [`ef_tensor_from_d3d11_texture`].
///
/// # Safety
/// `handle` must be an NT shared handle of a D3D11 texture, valid in this
/// process, and `fence` `NULL` or a shared-fence NT handle; `dims` must
/// point to `ndim` readable `uint64_t`; `format` and `name` must be `NULL`
/// or NUL-terminated.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ef_tensor_from_d3d11_shared_handle(
    handle: *mut c_void,
    dtype: u32,
    dims: *const u64,
    ndim: u32,
    format: *const c_char,
    access: u32,
    fence: *mut c_void,
    fence_value: u64,
    name: *const c_char,
) -> *mut EfTensor {
    shield_ptr(|| {
        #[cfg(target_os = "windows")]
        {
            let what = "from_d3d11_shared_handle";
            // SAFETY: the caller contracts these pointers.
            let args = unsafe { ImportArgs::read(dims, ndim, format, dtype, access, name, what) }?;
            if handle.is_null() {
                return Err(invalid("from_d3d11_shared_handle: null handle"));
            }
            // `dims` supplies the image width of a semi-planar texture.
            // SAFETY: the caller contracts `handle` is a live NT shared
            // handle of a D3D11 texture.
            let geometry = unsafe {
                edgefirst_tensor::d3d11_shared_handle_geometry(
                    handle,
                    args.format,
                    Some(&args.shape),
                )
            };
            let (width, height) = args.check_geometry(geometry, what)?;
            let completion = (!fence.is_null()).then_some((fence, fence_value));
            // SAFETY: as above; the constructor duplicates what it keeps.
            let built = unsafe {
                edgefirst_tensor::TensorDyn::from_d3d11_shared_handle(
                    handle,
                    width,
                    height,
                    args.format,
                    args.dtype,
                    args.access,
                    completion,
                    args.name.as_deref(),
                )
            };
            into_handle(built.map_err(|e| fail(what, &e))?)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (
                handle,
                dtype,
                dims,
                ndim,
                format,
                access,
                fence,
                fence_value,
                name,
            );
            Err(windows_only("from_d3d11_shared_handle"))
        }
    })
}

/// The arguments the two constructors share, decoded once.
#[cfg(target_os = "windows")]
struct ImportArgs {
    shape: Vec<usize>,
    format: edgefirst_tensor::PixelFormat,
    dtype: edgefirst_tensor::DType,
    access: edgefirst_tensor::CpuAccess,
    name: Option<String>,
}

#[cfg(target_os = "windows")]
impl ImportArgs {
    /// Decode `dims`/`format`/`dtype`/`access`/`name`.
    ///
    /// # Errors
    /// `EINVAL` for the first bad one and `ENOMEM` when the shape cannot be
    /// allocated, with the reason recorded under `what`.
    ///
    /// # Safety
    /// `dims` must be `NULL` or point to `ndim` readable `uint64_t`;
    /// `format` and `name` must be `NULL` or NUL-terminated.
    unsafe fn read(
        dims: *const u64,
        ndim: u32,
        format: *const c_char,
        dtype: u32,
        access: u32,
        name: *const c_char,
        what: &str,
    ) -> Result<Self, c_int> {
        // SAFETY: the caller contracts `dims`.
        let shape = unsafe { read_dims(dims, ndim, what) }?;
        if format.is_null() {
            return Err(invalid(&format!("{what}: null format")));
        }
        // SAFETY: the caller contracts `format` is NUL-terminated.
        let format_str = unsafe { std::ffi::CStr::from_ptr(format) }.to_str().ok();
        let Some(fmt) = format_str.and_then(edgefirst_tensor::PixelFormat::from_str_code) else {
            return Err(invalid(&format!(
                "{what}: unknown pixel format {:?}",
                format_str.map(echo)
            )));
        };
        let Some(dt) = edgefirst_tensor::DType::from_code(dtype) else {
            return Err(invalid(&format!("{what}: unknown dtype code {dtype}")));
        };
        // Decode `access` as a declaration, which accepts
        // `EF_CPU_ACCESS_NONE`.
        let Some(acc) = crate::codes::declared_cpu_access_from_code(access) else {
            return Err(invalid(&format!("{what}: unknown access code {access}")));
        };
        let name = if name.is_null() {
            None
        } else {
            // SAFETY: the caller contracts `name` is NUL-terminated.
            Some(unsafe { crate::builder::cstr(name, what) }?)
        };
        Ok(ImportArgs {
            shape,
            format: fmt,
            dtype: dt,
            access: acc,
            name,
        })
    }

    /// Check the caller's `dims` against the geometry read off the texture.
    /// Either the allocation shape or the addressing shape is accepted.
    ///
    /// # Errors
    /// The errno the geometry failure maps to, or `EINVAL` for a `dims` that
    /// matches neither shape, with the reason recorded under `what`.
    fn check_geometry(
        &self,
        geometry: edgefirst_tensor::Result<(usize, usize)>,
        what: &str,
    ) -> Result<(usize, usize), c_int> {
        let (width, height) = geometry.map_err(|e| fail(what, &e))?;
        let allocation = self.format.allocation_shape(width, height);
        let addressing = self.format.addressing_shape(width, height);
        let matches = [&allocation, &addressing]
            .into_iter()
            .flatten()
            .any(|s| s.as_slice() == self.shape.as_slice());
        if !matches {
            set_last_error_classified(
                edgefirst_tensor_abi::EfErrorClass::InvalidShape,
                &format!(
                    "{what}: dims {:?} describe neither the allocation shape {:?} nor the \
                     addressing shape {:?} of this {}x{} {:?} texture",
                    self.shape, allocation, addressing, width, height, self.format
                ),
            );
            return Err(libc::EINVAL);
        }
        Ok((width, height))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "windows")]
    use crate::codes::EfStorageKind;
    use crate::codes::{EfCpuAccess, EfDtype};
    use crate::last_error::outcome;
    use edgefirst_tensor_abi::EfTensorView;

    /// Wire codes, spelled by name.
    const U8: u32 = EfDtype::U8 as u32;
    const READ: u32 = EfCpuAccess::Read as u32;
    const READ_WRITE: u32 = EfCpuAccess::ReadWrite as u32;
    #[cfg(target_os = "windows")]
    const DMA_BUF: u32 = EfStorageKind::DmaBuf as u32;

    /// The calling thread's `errno`.
    fn current_errno() -> i32 {
        errno::errno().0
    }

    /// Clear `errno`.
    fn clear_errno() {
        errno::set_errno(errno::Errno(0));
    }

    /// The errno a `NULL` tensor produces: `EINVAL` on Windows, `ENOTSUP`
    /// elsewhere.
    fn null_tensor_errno() -> i32 {
        if cfg!(target_os = "windows") {
            libc::EINVAL
        } else {
            libc::ENOTSUP
        }
    }

    /// Every export refuses a `NULL` handle, on every platform.
    #[test]
    fn every_export_refuses_a_null_tensor() {
        let mut layout = EfD3d11Layout::default();

        clear_errno();
        assert!(unsafe { ef_tensor_d3d11_texture(std::ptr::null()) }.is_null());
        assert_eq!(current_errno(), null_tensor_errno());

        assert_ne!(
            unsafe { ef_tensor_d3d11_layout(std::ptr::null(), &mut layout) },
            0
        );

        clear_errno();
        assert!(unsafe { ef_tensor_d3d11_shared_handle(std::ptr::null()) }.is_null());
        assert_eq!(current_errno(), null_tensor_errno());

        let mut fence = std::ptr::null_mut();
        let mut value = 0u64;
        assert_ne!(
            unsafe { ef_tensor_gpu_completion(std::ptr::null(), &mut fence, &mut value) },
            0
        );
        assert_ne!(
            unsafe { ef_tensor_set_gpu_write(std::ptr::null_mut(), 1) },
            0
        );

        clear_errno();
        assert_eq!(unsafe { ef_tensor_gpu_write_value(std::ptr::null()) }, 0);
        assert_eq!(current_errno(), null_tensor_errno());
    }

    /// `gpu_completion` clears the caller's out-parameters on a failing
    /// call.
    #[test]
    fn gpu_completion_clears_its_out_parameters_before_failing() {
        let mut fence = std::ptr::dangling_mut::<c_void>();
        let mut value = 7u64;
        assert_ne!(
            unsafe { ef_tensor_gpu_completion(std::ptr::null(), &mut fence, &mut value) },
            0
        );
        assert!(fence.is_null());
        assert_eq!(value, 0);
    }

    /// A null `fence`/`value` is `EINVAL`.
    #[test]
    fn gpu_completion_rejects_null_out_parameters() {
        let mut value = 0u64;
        assert_eq!(
            outcome(unsafe {
                ef_tensor_gpu_completion(std::ptr::null(), std::ptr::null_mut(), &mut value)
            }),
            libc::EINVAL
        );
    }

    /// A tensor that is not a D3D11 texture fails the accessors with
    /// `ENOTSUP`.
    #[test]
    fn a_host_memory_tensor_is_not_a_d3d11_texture() {
        let dims = [4u64, 4, 4];
        let t = unsafe { crate::handle::ef_tensor_new(U8, dims.as_ptr(), 3) };
        assert!(!t.is_null());

        clear_errno();
        assert!(unsafe { ef_tensor_d3d11_texture(t) }.is_null());
        assert_eq!(current_errno(), libc::ENOTSUP);

        let mut layout = EfD3d11Layout::default();
        assert_eq!(
            outcome(unsafe { ef_tensor_d3d11_layout(t, &mut layout) }),
            libc::ENOTSUP
        );

        clear_errno();
        assert!(unsafe { ef_tensor_d3d11_shared_handle(t) }.is_null());
        assert_eq!(current_errno(), libc::ENOTSUP);

        assert_eq!(
            outcome(unsafe { ef_tensor_set_gpu_write(t, 1) }),
            libc::ENOTSUP
        );

        clear_errno();
        assert_eq!(unsafe { ef_tensor_gpu_write_value(t) }, 0);
        assert_eq!(current_errno(), libc::ENOTSUP);
        unsafe { crate::handle::ef_tensor_free(t) };
    }

    /// `ef_tensor_try_map` behaves as `ef_tensor_map` on a backing with no
    /// GPU copy to wait for.
    #[test]
    fn try_map_succeeds_on_host_memory() {
        let dims = [4u64];
        let t = unsafe { crate::handle::ef_tensor_new(U8, dims.as_ptr(), 1) };
        let mut view = EfTensorView {
            ptr: std::ptr::null_mut(),
            len: 0,
        };
        assert_eq!(
            unsafe { crate::map::ef_tensor_try_map(t, READ_WRITE, &mut view) },
            0
        );
        assert_eq!(view.len, 4);
        assert_eq!(unsafe { crate::map::ef_tensor_unmap(t) }, 0);
        unsafe { crate::handle::ef_tensor_free(t) };
    }

    /// A non-null pointer the constructors under test never dereference.
    fn not_reached() -> *mut c_void {
        std::ptr::dangling_mut::<c_void>()
    }

    /// The errno a malformed argument produces: `EINVAL` on Windows,
    /// `ENOTSUP` elsewhere.
    fn bad_argument_errno() -> i32 {
        if cfg!(target_os = "windows") {
            libc::EINVAL
        } else {
            libc::ENOTSUP
        }
    }

    /// The two constructors reject bad arguments on every platform.
    #[test]
    fn the_constructors_reject_bad_arguments() {
        let dims = [32u64, 64, 4];
        let rgba = std::ffi::CString::new("rgba8").unwrap();
        let bogus = std::ffi::CString::new("no-such-format").unwrap();

        // Null dims.
        clear_errno();
        assert!(unsafe {
            ef_tensor_from_d3d11_texture(
                not_reached(),
                U8,
                std::ptr::null(),
                0,
                rgba.as_ptr(),
                READ,
                std::ptr::null(),
            )
        }
        .is_null());
        assert_eq!(current_errno(), bad_argument_errno());

        // Unknown format name.
        clear_errno();
        assert!(unsafe {
            ef_tensor_from_d3d11_texture(
                not_reached(),
                U8,
                dims.as_ptr(),
                3,
                bogus.as_ptr(),
                READ,
                std::ptr::null(),
            )
        }
        .is_null());
        assert_eq!(current_errno(), bad_argument_errno());

        // Unknown dtype code.
        clear_errno();
        assert!(unsafe {
            ef_tensor_from_d3d11_texture(
                not_reached(),
                999,
                dims.as_ptr(),
                3,
                rgba.as_ptr(),
                READ,
                std::ptr::null(),
            )
        }
        .is_null());
        assert_eq!(current_errno(), bad_argument_errno());

        // A name that is not UTF-8.
        let bad_name = std::ffi::CString::new(vec![0xFFu8, 0xFE]).unwrap();
        clear_errno();
        assert!(unsafe {
            ef_tensor_from_d3d11_texture(
                not_reached(),
                U8,
                dims.as_ptr(),
                3,
                rgba.as_ptr(),
                READ,
                bad_name.as_ptr(),
            )
        }
        .is_null());
        assert_eq!(current_errno(), bad_argument_errno());

        // An access code outside the vocabulary.
        clear_errno();
        assert!(unsafe {
            ef_tensor_from_d3d11_shared_handle(
                not_reached(),
                U8,
                dims.as_ptr(),
                3,
                rgba.as_ptr(),
                99,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        }
        .is_null());
        assert_eq!(current_errno(), bad_argument_errno());
    }

    /// Both constructors accept `EF_CPU_ACCESS_NONE`, and the map refuses
    /// it.
    #[cfg(target_os = "windows")]
    #[test]
    fn the_constructors_accept_no_cpu_access_and_the_map_still_refuses_it() {
        let Some(src) = texture_tensor("rgba8", 32, 16, READ_WRITE) else {
            return;
        };
        let texture = unsafe { ef_tensor_d3d11_texture(src) };
        assert!(!texture.is_null());
        let dims: [u64; 3] = [16, 32, 4];
        let rgba = std::ffi::CString::new("rgba8").unwrap();

        clear_errno();
        let wrapped = unsafe {
            ef_tensor_from_d3d11_texture(
                texture,
                U8,
                dims.as_ptr(),
                3,
                rgba.as_ptr(),
                EfCpuAccess::None as u32,
                std::ptr::null(),
            )
        };
        assert!(
            !wrapped.is_null(),
            "EF_CPU_ACCESS_NONE is a declaration, not a map direction (errno {})",
            current_errno()
        );

        let handle = unsafe { ef_tensor_d3d11_shared_handle(src) };
        assert!(!handle.is_null());
        let opened = unsafe {
            ef_tensor_from_d3d11_shared_handle(
                handle,
                U8,
                dims.as_ptr(),
                3,
                rgba.as_ptr(),
                EfCpuAccess::None as u32,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        };
        assert!(!opened.is_null(), "errno {}", current_errno());

        // The map refuses the same code.
        let mut view = EfTensorView {
            ptr: std::ptr::null_mut(),
            len: 0,
        };
        clear_errno();
        assert_ne!(
            unsafe { crate::map::ef_tensor_map(wrapped, EfCpuAccess::None as u32, &mut view) },
            0
        );

        unsafe {
            crate::handle::ef_tensor_free(opened);
            crate::handle::ef_tensor_free(wrapped);
            crate::handle::ef_tensor_free(src);
        }
        close_handle(handle);
    }

    /// Allocate a texture tensor, read its layout and texture, share it,
    /// record and read a completion, and wrap the shared handle back into a
    /// second tensor that sees the same bytes.
    #[cfg(target_os = "windows")]
    #[test]
    fn a_texture_tensor_round_trips_through_the_exports() {
        let Some(t) = texture_tensor("rgba8", 64, 32, READ_WRITE) else {
            return;
        };
        assert_eq!(unsafe { crate::handle::ef_tensor_storage_kind(t) }, DMA_BUF);

        let mut layout = EfD3d11Layout::default();
        assert_eq!(unsafe { ef_tensor_d3d11_layout(t, &mut layout) }, 0);
        assert_eq!(layout.texture_width, 64);
        assert_eq!(layout.texture_height, 32);
        assert_eq!(layout.bytes_per_texel, 4);

        let texture = unsafe { ef_tensor_d3d11_texture(t) };
        assert!(!texture.is_null());

        // Fill through the map window.
        let mut view = EfTensorView {
            ptr: std::ptr::null_mut(),
            len: 0,
        };
        assert_eq!(
            unsafe { crate::map::ef_tensor_map(t, READ_WRITE, &mut view) },
            0
        );
        // SAFETY: the map window is outstanding and writable.
        unsafe { std::ptr::write_bytes(view.ptr, 0x3C, view.len) };
        assert_eq!(unsafe { crate::map::ef_tensor_unmap(t) }, 0);

        // No write is recorded, then one is, and the fence comes back owned.
        let mut fence = std::ptr::dangling_mut::<c_void>();
        let mut value = 1u64;
        assert_eq!(
            unsafe { ef_tensor_gpu_completion(t, &mut fence, &mut value) },
            0
        );
        assert!(fence.is_null() && value == 0);
        assert_eq!(unsafe { ef_tensor_gpu_write_value(t) }, 0);

        let borrowed_before = unsafe { ef_tensor_d3d11_texture(t) };
        assert_eq!(unsafe { ef_tensor_set_gpu_write(t, 42) }, 0);
        let borrowed_after = unsafe { ef_tensor_d3d11_texture(t) };
        assert_eq!(borrowed_before, borrowed_after);
        assert_eq!(
            unsafe { ef_tensor_gpu_completion(t, &mut fence, &mut value) },
            0
        );
        assert!(!fence.is_null());
        assert_eq!(value, 42);
        close_handle(fence);
        assert_eq!(unsafe { ef_tensor_gpu_write_value(t) }, value);

        // An older value does not displace the newer one.
        assert_eq!(unsafe { ef_tensor_set_gpu_write(t, 7) }, 0);
        assert_eq!(
            unsafe { ef_tensor_gpu_completion(t, &mut fence, &mut value) },
            0
        );
        assert_eq!(value, 42);
        close_handle(fence);

        let shared = unsafe { ef_tensor_d3d11_shared_handle(t) };
        assert!(!shared.is_null());
        let dims = [32u64, 64, 4];
        let rgba = std::ffi::CString::new("rgba8").unwrap();
        let name = std::ffi::CString::new("again").unwrap();
        let again = unsafe {
            ef_tensor_from_d3d11_shared_handle(
                shared,
                U8,
                dims.as_ptr(),
                3,
                rgba.as_ptr(),
                READ,
                std::ptr::null_mut(),
                0,
                name.as_ptr(),
            )
        };
        assert!(!again.is_null(), "reopening the shared handle failed");
        assert_eq!(
            unsafe { crate::map::ef_tensor_map(again, READ, &mut view) },
            0
        );
        // SAFETY: the map window is outstanding.
        assert_eq!(unsafe { *view.ptr }, 0x3C);
        assert_eq!(unsafe { crate::map::ef_tensor_unmap(again) }, 0);
        unsafe { crate::handle::ef_tensor_free(again) };

        // The borrowed texture wraps back into a tensor of the same shape.
        let wrapped = unsafe {
            ef_tensor_from_d3d11_texture(
                texture,
                U8,
                dims.as_ptr(),
                3,
                rgba.as_ptr(),
                READ,
                std::ptr::null(),
            )
        };
        assert!(!wrapped.is_null(), "re-wrapping the texture failed");
        // SAFETY: `wrapped` is live and rank 3.
        let shape =
            unsafe { std::slice::from_raw_parts(crate::handle::ef_tensor_shape(wrapped), 3) };
        assert_eq!(shape, &[32, 64, 4]);
        unsafe { crate::handle::ef_tensor_free(wrapped) };

        // A shape the texture does not have is refused.
        let wrong = [16u64, 16, 4];
        clear_errno();
        assert!(unsafe {
            ef_tensor_from_d3d11_texture(
                texture,
                U8,
                wrong.as_ptr(),
                3,
                rgba.as_ptr(),
                READ,
                std::ptr::null(),
            )
        }
        .is_null());
        assert_eq!(current_errno(), libc::EINVAL);

        // `try_map` returns 0, or -1 with `errno` `EAGAIN`.
        let rc = outcome(unsafe { crate::map::ef_tensor_try_map(t, READ, &mut view) });
        assert!(
            rc == 0 || rc == libc::EAGAIN,
            "try_map failed with errno {rc}"
        );
        if rc == 0 {
            assert_eq!(unsafe { crate::map::ef_tensor_unmap(t) }, 0);
        }

        close_handle(shared);
        unsafe { crate::handle::ef_tensor_free(t) };
    }

    /// Both the allocation shape `[72, 64]` and the addressing shape
    /// `[48, 64]` of a 64x48 NV12 texture are accepted; `[47, 64]` is
    /// refused.
    #[cfg(target_os = "windows")]
    #[test]
    fn either_shape_spelling_names_the_same_nv12_texture() {
        let Some(t) = texture_tensor("NV12", 64, 48, READ) else {
            return;
        };
        let shared = unsafe { ef_tensor_d3d11_shared_handle(t) };
        assert!(!shared.is_null());
        let nv12 = std::ffi::CString::new("NV12").unwrap();

        let open = |dims: &[u64]| unsafe {
            ef_tensor_from_d3d11_shared_handle(
                shared,
                U8,
                dims.as_ptr(),
                dims.len() as u32,
                nv12.as_ptr(),
                READ,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        };

        let allocation = open(&[72, 64]);
        assert!(!allocation.is_null(), "the allocation shape was refused");
        unsafe { crate::handle::ef_tensor_free(allocation) };

        let addressing = open(&[48, 64]);
        assert!(!addressing.is_null(), "the addressing shape was refused");
        unsafe { crate::handle::ef_tensor_free(addressing) };

        clear_errno();
        let neither = open(&[47, 64]);
        assert!(
            neither.is_null(),
            "a shape that is neither spelling must be refused, not reinterpreted"
        );
        assert_eq!(current_errno(), libc::EINVAL);

        close_handle(shared);
        unsafe { crate::handle::ef_tensor_free(t) };
    }

    /// Allocate a texture-backed image tensor through the image-desc
    /// builder, or return `None` with a printed reason when this host has no
    /// D3D11 device.
    #[cfg(target_os = "windows")]
    fn texture_tensor(
        format: &str,
        width: usize,
        height: usize,
        access: u32,
    ) -> Option<*mut EfTensor> {
        if crate::probe::ef_is_gpu_buffer_available() == 0 {
            crate::artifacts::skip("no D3D11 device on this host");
            return None;
        }
        let f = std::ffi::CString::new(format).unwrap();
        let d = unsafe { crate::desc::ef_tensor_image_desc_new(width, height, f.as_ptr(), U8) };
        assert!(!d.is_null());
        assert_eq!(
            unsafe { crate::desc::ef_tensor_image_desc_set_memory(d, DMA_BUF) },
            0
        );
        assert_eq!(
            unsafe { crate::desc::ef_tensor_image_desc_set_access(d, access) },
            0
        );
        let t = unsafe { crate::desc::ef_tensor_image_desc_alloc(d) };
        unsafe { crate::desc::ef_tensor_image_desc_free(d) };
        assert!(!t.is_null(), "{format} {width}x{height} allocation failed");
        Some(t)
    }

    /// Close an owned NT handle with `CloseHandle`.
    #[cfg(target_os = "windows")]
    fn close_handle(h: *mut c_void) {
        extern "system" {
            fn CloseHandle(h: *mut c_void) -> i32;
        }
        // SAFETY: `h` is an owned NT handle.
        assert_ne!(unsafe { CloseHandle(h) }, 0);
    }
}
