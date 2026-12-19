// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Image construction and identity-sharing sub-views:
//! `ef_tensor_image_alloc`, `ef_tensor_image_with_stride_alloc`,
//! `ef_tensor_view_region`, `ef_tensor_from_planes`.
//!
//! Every constructor here forwards to the matching `TensorDyn`/`Tensor<T>`
//! method, which computes the platform-specific image geometry.
//!
//! `ef_tensor_image_desc_alloc` (the `EfTensorImageDesc`-driven variant)
//! lives in `desc.rs`.

use std::ffi::{c_char, c_int, CStr};
use std::sync::atomic::Ordering;

use edgefirst_tensor::{CpuAccess, DType, PixelFormat, Region, Tensor, TensorDyn, TensorMemory};

use crate::handle::{impl_of, into_handle, tensor_arg, EfTensor, EfTensorImpl};
use crate::last_error::{fail, invalid, set_last_error, shield_ptr, shield_value};

/// Parse a `NUL`-terminated `PixelFormat` wire string.
unsafe fn parse_format(f: *const c_char) -> Option<PixelFormat> {
    unsafe {
        if f.is_null() {
            return None;
        }
        PixelFormat::from_str_code(CStr::from_ptr(f).to_str().ok()?)
    }
}

/// Decode a 0..=3 CPU access code, `CpuAccess::None` included.
fn parse_access(access: u32) -> Option<CpuAccess> {
    CpuAccess::from_code(access)
}

/// Decode a `(has_memory, memory)` pair: `Ok(None)` for host memory, and
/// `Err(())` for an unrecognized `memory` code when `has_memory != 0`.
fn parse_memory(has_memory: c_int, memory: u32) -> Result<Option<TensorMemory>, ()> {
    if has_memory == 0 {
        return Ok(None);
    }
    TensorMemory::from_code(memory).map(Some).ok_or(())
}

/// The decoded arguments both image constructors take.
struct ImageArgs {
    format: PixelFormat,
    dtype: DType,
    memory: Option<TensorMemory>,
    access: CpuAccess,
}

/// Decode the arguments both image constructors take.
///
/// # Errors
/// `EINVAL`, with the reason recorded under `what`, for the first bad one.
///
/// # Safety
/// `format` must be `NULL` or a NUL-terminated string.
unsafe fn image_args(
    format: *const c_char,
    dtype: u32,
    has_memory: c_int,
    memory: u32,
    access: u32,
    what: &str,
) -> Result<ImageArgs, c_int> {
    // SAFETY: the caller's contract.
    let Some(format) = (unsafe { parse_format(format) }) else {
        return Err(invalid(&format!(
            "{what}: null, non-UTF8, or unrecognized format string"
        )));
    };
    let Some(dtype) = DType::from_code(dtype) else {
        return Err(invalid(&format!("{what}: unknown dtype code")));
    };
    let Ok(memory) = parse_memory(has_memory, memory) else {
        return Err(invalid(&format!("{what}: unknown memory code")));
    };
    let Some(access) = parse_access(access) else {
        return Err(invalid(&format!("{what}: unknown access code")));
    };
    Ok(ImageArgs {
        format,
        dtype,
        memory,
        access,
    })
}

/// Allocate an image tensor of `width` x `height` in `format`/`dtype`. See
/// [`edgefirst_tensor::TensorDyn::image`].
///
/// @retval a new tensor the caller must free with `ef_tensor_free`, on
///         success.
/// @retval `NULL` with `errno` set: `EINVAL` for a `NULL`/unrecognized
///         `format`, an unknown `dtype` or `memory` code, or an
///         unrecognized `access` code; `ENOMEM` when the allocation fails;
///         `EIO` on an internal error; or the errno the backend's failure
///         maps to (invalid `width`x`height` for `format`, or the requested
///         `memory` is unavailable) -- `ef_tensor_last_error_message`
///         carries the reason.
///
/// # Safety
/// `format` must be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_image_alloc(
    width: usize,
    height: usize,
    format: *const c_char,
    dtype: u32,
    has_memory: c_int,
    memory: u32,
    access: u32,
) -> *mut EfTensor {
    shield_ptr(|| {
        // SAFETY: this function's own contract.
        let a = unsafe { image_args(format, dtype, has_memory, memory, access, "image_alloc") }?;
        let t = TensorDyn::image(width, height, a.format, a.dtype, a.memory, a.access)
            .map_err(|e| fail("image_alloc", &e))?;
        into_handle(t)
    })
}

/// Allocate a DMA-backed image tensor with an explicit row stride, for a
/// pitch wider than the format's natural `width * channels * sizeof(dtype)`
/// (GPU pitch alignment). See
/// [`edgefirst_tensor::TensorDyn::image_with_stride`].
///
/// @retval a new tensor the caller must free with `ef_tensor_free`, on
///         success.
/// @retval `NULL` with `errno` set, for the same reasons as
///         [`ef_tensor_image_alloc`], plus the errno the backend's failure
///         maps to for a `row_stride_bytes` smaller than the format's
///         minimum row size, a non-packed `format` (only packed layouts
///         support a padded stride), or non-DMA `memory` --
///         `ef_tensor_last_error_message` carries the reason.
///
/// # Safety
/// `format` must be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_image_with_stride_alloc(
    width: usize,
    height: usize,
    format: *const c_char,
    dtype: u32,
    row_stride_bytes: usize,
    has_memory: c_int,
    memory: u32,
    access: u32,
) -> *mut EfTensor {
    shield_ptr(|| {
        let what = "image_with_stride_alloc";
        // SAFETY: this function's own contract.
        let a = unsafe { image_args(format, dtype, has_memory, memory, access, what) }?;
        let t = TensorDyn::image_with_stride(
            width,
            height,
            a.format,
            a.dtype,
            row_stride_bytes,
            a.memory,
            a.access,
        )
        .map_err(|e| fail(what, &e))?;
        into_handle(t)
    })
}

/// Borrow a rectangular `(x, y, width, height)` pixel sub-region of `t` as a
/// new, independent handle that shares `t`'s underlying allocation and
/// identity (zero-copy). See [`edgefirst_tensor::TensorDyn::view`].
///
/// @retval a new tensor the caller must free with `ef_tensor_free`
///         (independently of `t`; both stay valid, sharing the same
///         backing), on success.
/// @retval `NULL` with `errno` set: `EINVAL` for a `NULL` `t` or a region
///         that does not fit within `t`'s frame (class
///         `EF_ERROR_CLASS_REGION_OUT_OF_BOUNDS`); `ENOMEM` when the handle
///         cannot be allocated; `EIO` on an internal error; or another
///         errno the backend's failure maps to --
///         `ef_tensor_last_error_message` carries the reason.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_view_region(
    t: *const EfTensor,
    x: u64,
    y: u64,
    width: u64,
    height: u64,
) -> *mut EfTensor {
    shield_ptr(|| {
        let inner = tensor_arg(t, "view_region")?;
        let region = Region::new(x as usize, y as usize, width as usize, height as usize);
        let v = inner.view(region).map_err(|e| fail("view_region", &e))?;
        into_handle(v)
    })
}

/// Borrow batch element `n` of a batched tensor (leading `N` dimension) as a
/// new, independent handle that shares `t`'s underlying allocation and
/// identity (zero-copy). See [`edgefirst_tensor::TensorDyn::batch`].
///
/// The result has `t`'s shape with the leading dimension dropped. A tensor
/// whose leading dimension is not a batch axis is refused.
///
/// @retval a new tensor the caller must free with `ef_tensor_free`
///         (independently of `t`; both stay valid, sharing the same
///         backing), on success.
/// @retval `NULL` with `errno` set: `EINVAL` for a `NULL` `t` or an `n`
///         outside the leading dimension (class
///         `EF_ERROR_CLASS_BATCH_INDEX_OUT_OF_BOUNDS`); `ENOMEM` when the
///         handle cannot be allocated; `EIO` on an internal error; or
///         another errno the backend's failure maps to --
///         `ef_tensor_last_error_message` carries the reason.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_batch(t: *const EfTensor, n: u64) -> *mut EfTensor {
    shield_ptr(|| {
        let inner = tensor_arg(t, "batch")?;
        let Ok(n) = usize::try_from(n) else {
            return Err(invalid(
                "batch: index is out of range for this host's usize",
            ));
        };
        let v = inner.batch(n).map_err(|e| fail("batch", &e))?;
        into_handle(v)
    })
}

/// Combine separate luma and chroma plane tensors into one semi-planar
/// (NV12, NV16 or MM21) tensor. See
/// [`edgefirst_tensor::Tensor::from_planes`].
///
/// Consumes both `luma` and `chroma` once the precondition checks pass:
/// from that point both handles are invalid whether the call succeeds or
/// fails. A failed precondition check leaves both handles valid.
///
/// @retval a new tensor the caller must free with `ef_tensor_free`, on
///         success (`luma`/`chroma` consumed).
/// @retval `NULL` with `errno` set to `EINVAL`, `luma`/`chroma` left valid
///         and unconsumed -- a `NULL`/invalid `luma` or `chroma`, `luma`
///         and `chroma` the same handle, an unrecognized `format`, a
///         `luma`/`chroma` element-type mismatch, or an outstanding
///         `ef_tensor_retain`/`ef_tensor_map` on either handle.
/// @retval `NULL` with `errno` set, `luma`/`chroma` consumed -- every
///         precondition above passed but `Tensor::from_planes` refused (it
///         accepts only NV12, NV16 and MM21, matching luma/chroma widths, and
///         the format-specific plane geometry), with the errno that failure maps
///         to; or `ENOMEM` when the handle cannot be allocated.
/// @retval `NULL` with `errno` set to `EIO` on an internal error.
///
/// Every `NULL` case sets `ef_tensor_last_error_message` with the reason.
///
/// # Safety
/// `luma` and `chroma` must each be `NULL` or a live handle; `format` must
/// be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_from_planes(
    luma: *mut EfTensor,
    chroma: *mut EfTensor,
    format: *const c_char,
) -> *mut EfTensor {
    shield_ptr(|| {
        if luma.is_null() || chroma.is_null() {
            return Err(invalid("from_planes: null or invalid luma/chroma handle"));
        }
        if luma == chroma {
            return Err(invalid("from_planes: luma and chroma are the same handle"));
        }
        // SAFETY: this function's own contract.
        let Some(fmt) = (unsafe { parse_format(format) }) else {
            return Err(invalid(
                "from_planes: null, non-UTF8, or unrecognized format string",
            ));
        };
        // SAFETY: both are non-null and live by this function's contract.
        let (Some(limp), Some(cimp)) = (unsafe { impl_of(luma) }, unsafe { impl_of(chroma) })
        else {
            return Err(invalid("from_planes: could not resolve luma/chroma handle"));
        };
        // Preconditions, checked before either handle is consumed.
        if limp.refs.load(Ordering::Acquire) != 1 || cimp.refs.load(Ordering::Acquire) != 1 {
            return Err(invalid(
                "from_planes: luma and chroma must each have no outstanding ef_tensor_retain",
            ));
        }
        let outstanding_map = |imp: &EfTensorImpl| {
            imp.map_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_some()
        };
        if outstanding_map(limp) || outstanding_map(cimp) {
            return Err(invalid(
                "from_planes: luma and chroma must each have no outstanding ef_tensor_map",
            ));
        }
        if limp.inner.dtype() != cimp.inner.dtype() {
            return Err(invalid(
                "from_planes: luma and chroma tensors must have the same element type",
            ));
        }

        // Consume both handles: `luma` and `chroma` are invalid on every
        // path from here.
        // SAFETY: both came from `into_handle` and have one reference each.
        let luma_box = unsafe { Box::from_raw(luma as *mut EfTensorImpl) };
        // SAFETY: as above.
        let chroma_box = unsafe { Box::from_raw(chroma as *mut EfTensorImpl) };
        let result = match (luma_box.inner, chroma_box.inner) {
            (TensorDyn::U8(l), TensorDyn::U8(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::I8(l), TensorDyn::I8(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::U16(l), TensorDyn::U16(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::I16(l), TensorDyn::I16(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::U32(l), TensorDyn::U32(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::I32(l), TensorDyn::I32(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::U64(l), TensorDyn::U64(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::I64(l), TensorDyn::I64(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::F16(l), TensorDyn::F16(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::F32(l), TensorDyn::F32(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            (TensorDyn::F64(l), TensorDyn::F64(c)) => {
                Tensor::from_planes(l, c, fmt).map(TensorDyn::from)
            }
            _ => Err(edgefirst_tensor::Error::InvalidArgument(
                "from_planes: luma and chroma tensors must have the same element type".into(),
            )),
        };
        let t = result.map_err(|e| fail("from_planes", &e))?;
        into_handle(t)
    })
}

/// Whether `t` was assembled from separate luma/chroma allocations.
///
/// @retval 1 `t` is a two-allocation NV12, NV16 or MM21 tensor (`Tensor::from_planes`).
/// @retval 0 `t` is a single contiguous buffer.
/// @retval -1 with `errno` set: `EINVAL` for a `NULL` `t`, `EIO` on an
///         internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_is_multiplane(t: *const EfTensor) -> c_int {
    shield_value(-1, || {
        let inner = tensor_arg(t, "is_multiplane")?;
        Ok(c_int::from(inner.is_multiplane()))
    })
}

/// Retained handle to the chroma plane of a multiplane tensor.
///
/// The result is an independent handle the caller must free with
/// `ef_tensor_free`. Geometry mutations (`ef_tensor_set_row_stride_unchecked`,
/// `ef_tensor_set_plane_offset`) apply to this handle. Stride/offset that
/// must live on the combined tensor are set on the chroma input before
/// `ef_tensor_from_planes`.
///
/// @retval a new tensor on success.
/// @retval `NULL` with `errno` set: `EINVAL` if `t` is `NULL` or not
///         multiplane; `ENOMEM` when the handle cannot be allocated; `EIO`
///         on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_chroma(t: *const EfTensor) -> *mut EfTensor {
    shield_ptr(|| {
        let inner = tensor_arg(t, "chroma")?;
        match inner.chroma_dyn() {
            Some(chroma) => into_handle(chroma),
            None => {
                set_last_error("chroma: tensor is not multiplane");
                Err(libc::EINVAL)
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::{ef_tensor_free, ef_tensor_new, inner_of};

    fn u8_c(s: &str) -> std::ffi::CString {
        std::ffi::CString::new(s).unwrap()
    }

    #[test]
    fn image_alloc_allocates_a_real_image_tensor() {
        let fmt = u8_c("mono8");
        let t = unsafe { ef_tensor_image_alloc(64, 48, fmt.as_ptr(), 0, 0, 0, 0) }; // U8, auto memory, CpuAccess::None
        if t.is_null() {
            let msg = unsafe {
                std::ffi::CStr::from_ptr(crate::last_error::ef_tensor_last_error_message())
            };
            panic!("image_alloc failed: {}", msg.to_str().unwrap());
        }
        assert_eq!(inner_of(t).format(), Some(PixelFormat::Grey));
        assert_eq!(inner_of(t).width(), Some(64));
        assert_eq!(inner_of(t).height(), Some(48));
        unsafe { ef_tensor_free(t) };
    }

    #[test]
    fn image_alloc_rejects_unknown_format() {
        let fmt = u8_c("not-a-format");
        let t = unsafe { ef_tensor_image_alloc(64, 48, fmt.as_ptr(), 0, 0, 0, 0) };
        assert!(t.is_null());
    }

    #[test]
    fn image_with_stride_alloc_reports_the_padded_pitch() {
        if !crate::dma_require::available_or_skip(
            edgefirst_tensor::is_dma_available(),
            "image_with_stride_alloc_reports_the_padded_pitch",
        ) {
            return;
        }
        let fmt = u8_c("rgba8");
        // Natural pitch is 64*4=256; pad to 320.
        let t = unsafe { ef_tensor_image_with_stride_alloc(64, 64, fmt.as_ptr(), 0, 320, 1, 2, 3) };
        assert!(
            !t.is_null(),
            "a usable DMA heap must allocate a padded-stride image"
        );
        assert_eq!(inner_of(t).effective_row_stride(), Some(320));
        unsafe { ef_tensor_free(t) };
    }

    #[test]
    fn view_region_shares_identity_with_its_parent() {
        let dims = [8u64, 8, 1]; // [H, W, C] -- Grey/mono8 is a packed format
        let parent = unsafe { ef_tensor_new(0, dims.as_ptr(), 3) };
        let grey = u8_c("mono8");
        assert_eq!(
            unsafe { crate::mutate::ef_tensor_set_format(parent, grey.as_ptr()) },
            0
        );
        let view = unsafe { ef_tensor_view_region(parent, 0, 0, 4, 4) };
        assert!(!view.is_null());
        assert_eq!(
            inner_of(parent).buffer_identity().id(),
            inner_of(view).buffer_identity().id(),
            "a view must share its parent's BufferIdentity, never mint a fresh one"
        );
        unsafe {
            ef_tensor_free(view);
            ef_tensor_free(parent);
        }
    }

    #[test]
    fn view_region_out_of_bounds_is_rejected() {
        let dims = [4u64, 4, 1];
        let parent = unsafe { ef_tensor_new(0, dims.as_ptr(), 3) };
        let grey = u8_c("mono8");
        unsafe { crate::mutate::ef_tensor_set_format(parent, grey.as_ptr()) };
        let view = unsafe { ef_tensor_view_region(parent, 0, 0, 100, 100) };
        assert!(view.is_null());
        unsafe { ef_tensor_free(parent) };
    }

    #[test]
    fn from_planes_combines_two_own_mint_handles() {
        // NV12: chroma height is luma height / 2, same width.
        let luma_dims = [8u64, 8];
        let chroma_dims = [4u64, 8];
        let luma = unsafe { ef_tensor_new(0, luma_dims.as_ptr(), 2) };
        let chroma = unsafe { ef_tensor_new(0, chroma_dims.as_ptr(), 2) };
        let nv12 = u8_c("NV12");
        let combined = unsafe { ef_tensor_from_planes(luma, chroma, nv12.as_ptr()) };
        assert!(!combined.is_null());
        assert_eq!(inner_of(combined).format(), Some(PixelFormat::Nv12));
        assert_eq!(unsafe { ef_tensor_is_multiplane(combined) }, 1);
        let chroma_h = unsafe { ef_tensor_chroma(combined) };
        assert!(
            !chroma_h.is_null(),
            "Mem chroma must clone through ef_tensor_chroma"
        );
        unsafe {
            ef_tensor_free(chroma_h);
            ef_tensor_free(combined);
        }
    }

    #[test]
    fn from_planes_rejects_a_retained_luma() {
        let luma_dims = [8u64, 8];
        let chroma_dims = [4u64, 8];
        let luma = unsafe { ef_tensor_new(0, luma_dims.as_ptr(), 2) };
        let chroma = unsafe { ef_tensor_new(0, chroma_dims.as_ptr(), 2) };
        assert_eq!(unsafe { crate::handle::ef_tensor_retain(luma) }, 0);
        let nv12 = u8_c("NV12");
        let combined = unsafe { ef_tensor_from_planes(luma, chroma, nv12.as_ptr()) };
        assert!(combined.is_null(), "a retained luma must not be consumed");
        // Both handles remain valid: release the retain, then free normally.
        unsafe {
            ef_tensor_free(luma);
            ef_tensor_free(luma);
            ef_tensor_free(chroma);
        }
    }

    #[test]
    fn from_planes_rejects_one_handle_passed_as_both_planes() {
        let dims = [8u64, 8];
        let t = unsafe { ef_tensor_new(0, dims.as_ptr(), 2) };
        let nv12 = u8_c("NV12");
        errno::set_errno(errno::Errno(0));
        let combined = unsafe { ef_tensor_from_planes(t, t, nv12.as_ptr()) };
        assert!(combined.is_null());
        assert_eq!(errno::errno().0, libc::EINVAL);
        assert_eq!(inner_of(t).shape(), &[8, 8], "the handle stays valid");
        unsafe { ef_tensor_free(t) };
    }

    #[test]
    fn from_planes_rejects_mismatched_element_types() {
        let luma_dims = [8u64, 8];
        let chroma_dims = [4u64, 8];
        let luma = unsafe { ef_tensor_new(0, luma_dims.as_ptr(), 2) }; // U8
        let chroma = unsafe { ef_tensor_new(1, chroma_dims.as_ptr(), 2) }; // I8
        let nv12 = u8_c("NV12");
        let combined = unsafe { ef_tensor_from_planes(luma, chroma, nv12.as_ptr()) };
        assert!(combined.is_null());
        unsafe {
            ef_tensor_free(luma);
            ef_tensor_free(chroma);
        }
    }
}
