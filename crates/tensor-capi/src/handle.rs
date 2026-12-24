// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The tensor handle and its accessors.
//!
//! [`EfTensor`] is an opaque zero-sized marker: C holds a
//! `*mut EfTensor`/`*const EfTensor` and passes it back through an exported
//! accessor. The allocation behind it is [`EfTensorImpl`], reached by
//! reinterpreting the same pointer.

use std::ffi::{c_char, c_int, CString};

use edgefirst_tensor::{DType, TensorDyn, TensorMemory};
pub use edgefirst_tensor_abi::{EfCompression, EfContiguity, EfTensorPlane, EfViewOrigin};

use crate::last_error::{
    fail, invalid, shield_const_ptr, shield_int, shield_ptr, shield_value, shield_void,
};

/// An opaque tensor handle.
///
/// C holds a pointer to this and passes it back through an exported
/// accessor.
#[repr(C)]
pub struct EfTensor {
    _private: [u8; 0],
}

/// The allocation behind an [`EfTensor`].
///
/// `shape_u64`, `strides_i64` and `format_c` are the C-visible forms of the
/// tensor's shape, byte strides and format. `map_state` holds the
/// outstanding `ef_tensor_map` guard, if any.
#[repr(C)]
pub(crate) struct EfTensorImpl {
    pub(crate) map_state: std::sync::Mutex<Option<crate::map::MapState>>,
    pub(crate) inner: TensorDyn,
    shape_u64: Vec<u64>,
    strides_i64: Vec<i64>,
    format_c: CString,
    /// CPU-side handle count.
    pub(crate) refs: std::sync::atomic::AtomicUsize,
    /// Packed colorimetry (`Colorimetry::pack`'s wire form), read by
    /// [`ef_tensor_colorimetry`] and written by [`ef_tensor_set_colorimetry`].
    /// Seeded from `inner` in [`into_handle`].
    colorimetry: std::sync::atomic::AtomicU32,
}

/// Recover the implementation behind a handle.
///
/// # Safety
/// `t` must be a live handle produced by [`into_handle`].
unsafe fn imp<'a>(t: *const EfTensor) -> Option<&'a EfTensorImpl> {
    unsafe {
        if t.is_null() {
            return None;
        }
        Some(&*(t as *const EfTensorImpl))
    }
}

/// Recover the implementation behind a handle for exclusive mutation.
///
/// # Safety
/// `t` must be a live handle produced by [`into_handle`]. No other
/// `tensor-capi` accessor may run on the same handle, from any thread, while
/// the returned reference is live.
pub(crate) unsafe fn imp_mut<'a>(t: *mut EfTensor) -> Option<&'a mut EfTensorImpl> {
    unsafe {
        if t.is_null() {
            return None;
        }
        Some(&mut *(t as *mut EfTensorImpl))
    }
}

/// The implementation behind a handle, or `EINVAL` with `what` recorded for
/// a `NULL` handle.
///
/// # Safety
/// `t` must be `NULL` or a live handle produced by [`into_handle`].
unsafe fn live<'a>(t: *const EfTensor, what: &str) -> Result<&'a EfTensorImpl, c_int> {
    // SAFETY: this function's own contract.
    unsafe { imp(t) }.ok_or_else(|| invalid(&format!("{what}: null tensor")))
}

/// Number of dimensions in the addressing grid.
///
/// @return the rank (`>= 1`), or 0 with `errno` set to `EINVAL` for a
///         `NULL` handle, or `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_ndim(t: *const EfTensor) -> u32 {
    shield_value(0, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "ndim") }?;
        Ok(i.shape_u64.len() as u32)
    })
}

/// Borrowed pointer to `ndim` dimension extents, valid while `t` lives.
///
/// @return the extents, or `NULL` with `errno` set to `EINVAL` for a `NULL`
///         handle, or `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_shape(t: *const EfTensor) -> *const u64 {
    shield_const_ptr(|| {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "shape") }?;
        Ok(i.shape_u64.as_ptr())
    })
}

/// Borrowed pointer to `ndim` strides in bytes, valid while `t` lives.
///
/// @return the strides, or `NULL` with `errno` set to `EINVAL` for a `NULL`
///         handle, or `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_strides(t: *const EfTensor) -> *const i64 {
    shield_const_ptr(|| {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "strides") }?;
        Ok(i.strides_i64.as_ptr())
    })
}

/// The `ef_dtype` code of the addressing grid's element type.
///
/// @return the code, or 0 with `errno` set to `EINVAL` for a `NULL` handle,
///         or `EIO` on an internal error. 0 is also `EF_DTYPE_U8`: set
///         `errno` to 0 before the call to tell the two apart.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_dtype(t: *const EfTensor) -> u32 {
    shield_value(0, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "dtype") }?;
        Ok(i.inner.dtype().code())
    })
}

/// The `ef_storage_kind` code of the backing store.
///
/// @return the code, or 0 with `errno` set to `EINVAL` for a `NULL` handle,
///         or `EIO` on an internal error. 0 is also `EF_STORAGE_KIND_MEM`:
///         set `errno` to 0 before the call to tell the two apart.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_storage_kind(t: *const EfTensor) -> u32 {
    shield_value(0, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "storage_kind") }?;
        Ok(i.inner.memory().code())
    })
}

/// Number of planes; 1 for a bare (formatless) tensor.
///
/// @return the count (`>= 1`), or 0 with `errno` set to `EINVAL` for a
///         `NULL` handle, or `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_plane_count(t: *const EfTensor) -> u32 {
    shield_value(0, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "plane_count") }?;
        Ok(match i.inner.format() {
            None => 1,
            Some(edgefirst_tensor::PixelFormat::Mm21) => 2,
            Some(f) => {
                let stride = i.inner.effective_row_stride().unwrap_or(0);
                let shape = i.inner.shape();
                let (w, h) = if shape.len() >= 2 {
                    (shape[1], shape[0])
                } else {
                    (0, 0)
                };
                f.plane_table(w, h, stride)
                    .map(|p| p.len() as u32)
                    .unwrap_or(1)
            }
        })
    })
}

/// Borrowed format descriptor, `""` when this is not an image.
///
/// @return the descriptor, or `NULL` with `errno` set to `EINVAL` for a
///         `NULL` handle, or `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_format(t: *const EfTensor) -> *const c_char {
    shield_const_ptr(|| {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "format") }?;
        Ok(i.format_c.as_ptr())
    })
}

/// Packed colorimetry (`space | transfer<<8 | encoding<<16 | range<<24`),
/// or 0 when undefined. See `edgefirst_tensor::Colorimetry::pack`.
///
/// @return the packed value, or 0 with `errno` set to `EINVAL` for a `NULL`
///         handle, or `EIO` on an internal error. 0 is also "undefined": set
///         `errno` to 0 before the call to tell the two apart.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_colorimetry(t: *const EfTensor) -> u32 {
    shield_value(0, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "colorimetry") }?;
        Ok(i.colorimetry.load(std::sync::atomic::Ordering::Relaxed))
    })
}

/// Describe plane `index`.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle or `out`, or an `index` at or past `ef_tensor_plane_count`;
///         `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_plane_at(
    t: *const EfTensor,
    index: u32,
    out: *mut EfTensorPlane,
) -> c_int {
    shield_int(|| {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "plane_at") };
        let i = match i {
            Ok(i) => i,
            Err(rc) => return rc,
        };
        if out.is_null() {
            return invalid("plane_at: null out");
        }
        let at = |g: &edgefirst_tensor::PlaneGeometry| EfTensorPlane {
            handle: native_handle(&i.inner),
            offset: g.offset,
            stride: g.stride,
            size: g.size,
            used: g.size,
            modifier: 0,
        };
        let plane = match i.inner.format() {
            Some(edgefirst_tensor::PixelFormat::Mm21) => mm21_plane(&i.inner, index),
            Some(f) => {
                let shape = i.inner.shape();
                let (w, h) = if shape.len() >= 2 {
                    (shape[1], shape[0])
                } else {
                    (0, 0)
                };
                let stride = i.inner.effective_row_stride().unwrap_or(w);
                let Some(planes) = f.plane_table(w, h, stride) else {
                    return invalid("plane_at: no plane table for this geometry");
                };
                planes.get(index as usize).map(at)
            }
            // A bare (formatless) tensor is one plane spanning its whole
            // allocation: `size` is the allocation's byte count, and
            // `stride` is the recorded row stride or, when none is set, the
            // same byte count.
            None => {
                let cap = i.inner.capacity_bytes() as u64;
                let whole = edgefirst_tensor::PlaneGeometry {
                    offset: 0,
                    stride: i.inner.row_stride().map(|s| s as u64).unwrap_or(cap),
                    size: cap,
                };
                (index == 0).then(|| at(&whole))
            }
        };
        let Some(plane) = plane else {
            return invalid(&format!("plane_at: no plane {index}"));
        };
        // SAFETY: `out` is non-null and writable by this function's contract.
        unsafe { *out = plane };
        0
    })
}

/// Bytes of the underlying allocation, which is `>=` the tensor's logical
/// size.
///
/// @return the allocation's byte count (`>= 0`), or -1 with `errno` set:
///         `EINVAL` for a `NULL` handle, `ERANGE` for a count past
///         `INT64_MAX`, `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_capacity_bytes(t: *const EfTensor) -> i64 {
    shield_value(-1, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "capacity_bytes") }?;
        i64::try_from(i.inner.capacity_bytes()).map_err(|_| libc::ERANGE)
    })
}

/// The recorded row stride in bytes.
///
/// `ef_tensor_plane_at`'s `stride` is the effective pitch: the recorded one
/// when there is one, else a pitch computed from the format and width.
///
/// @return the recorded row stride (`>= 0`); -1 when none is recorded
///         (tightly packed), leaving `errno` unchanged; or -1 with `errno`
///         set to `EINVAL` for a `NULL` handle, or `EIO` on an internal
///         error. Set `errno` to 0 before the call to tell "none recorded"
///         from a failure.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_row_stride(t: *const EfTensor) -> i64 {
    shield_value(-1, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "row_stride") }?;
        Ok(i.inner
            .row_stride()
            .and_then(|s| i64::try_from(s).ok())
            .unwrap_or(-1))
    })
}

/// The vendor tile-compression scheme this tensor's allocation resolved to,
/// as an `ef_compression` code; `EF_COMPRESSION_NONE` (0) for a linear
/// layout. Non-zero only for an Android AHardwareBuffer allocation that
/// requested compression and received it.
///
/// @return the code, or `EF_COMPRESSION_NONE` (0) with `errno` set to
///         `EINVAL` for a `NULL` handle, or `EIO` on an internal error. Set
///         `errno` to 0 before the call to tell a linear layout from a
///         failure.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_compression(t: *const EfTensor) -> u32 {
    shield_value(EfCompression::None as u32, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "compression") }?;
        Ok(crate::codes::compression_code(i.inner.compression()))
    })
}

/// The CPU access declared for this tensor, as an `ef_cpu_access` code: set
/// at allocation, possibly narrowed by `ef_tensor_restrict_cpu_access`. A
/// map, copy or sync bracket whose direction it does not cover fails with
/// `EACCES`.
///
/// @return the code, or `EF_CPU_ACCESS_NONE` (0) with `errno` set to
///         `EINVAL` for a `NULL` handle, or `EIO` on an internal error. Set
///         `errno` to 0 before the call to tell a `NONE` declaration from a
///         failure.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_cpu_access(t: *const EfTensor) -> u32 {
    shield_value(edgefirst_tensor::CpuAccess::None.code(), || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "cpu_access") }?;
        Ok(i.inner.cpu_access().code())
    })
}

/// Narrow this tensor's declared CPU access to the directions both it and
/// `access` (an `ef_cpu_access` code) cover, on the chroma plane too.
/// Never widens: a code wider than the declaration leaves it unchanged and
/// is not an error.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle or an unknown code, `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle with no concurrent `tensor-capi`
/// calls on it.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_restrict_cpu_access(t: *mut EfTensor, access: u32) -> c_int {
    shield_int(|| {
        let Some(access) = edgefirst_tensor::CpuAccess::from_code(access) else {
            return invalid("restrict_cpu_access: unknown access code");
        };
        // SAFETY: this function's own contract.
        let Some(i) = (unsafe { imp_mut(t) }) else {
            return invalid("restrict_cpu_access: null tensor");
        };
        i.inner.restrict_cpu_access(access);
        0
    })
}

/// Whether this tensor's memory is known to be physically contiguous, as an
/// `ef_contiguity` code: contiguous for DMA-BUF allocated from the CMA heap,
/// non-contiguous for the system heap, unknown for an imported fd and every
/// other kind of memory.
///
/// @return the code, or `EF_CONTIGUITY_UNKNOWN` (0) with `errno` set to
///         `EINVAL` for a `NULL` handle, or `EIO` on an internal error. Set
///         `errno` to 0 before the call to tell "unknown" from a failure.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_contiguity(t: *const EfTensor) -> u32 {
    shield_value(EfContiguity::Unknown as u32, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "contiguity") }?;
        Ok(i.inner.contiguity().code())
    })
}

/// Describe this tensor's parent-region snapshot, if it is a `view`/`batch`
/// sub-region. `out->has_origin` is 0 for a whole tensor, in which case the
/// rest of `out` is zeroed and unused.
///
/// @return 0 on success (`out` always written), or -1 with `errno` set:
///         `EINVAL` for a `NULL` handle or `out`, `EIO` on an internal
///         error.
///
/// # Safety
/// `t` must be `NULL` or a live handle; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_view_origin(
    t: *const EfTensor,
    out: *mut EfViewOrigin,
) -> c_int {
    shield_int(|| {
        // SAFETY: this function's own contract.
        let i = match unsafe { live(t, "view_origin") } {
            Ok(i) => i,
            Err(rc) => return rc,
        };
        if out.is_null() {
            return invalid("view_origin: null out");
        }
        let origin = match i.inner.view_origin() {
            Some(vo) => EfViewOrigin {
                parent_width: vo.parent_width as u64,
                parent_height: vo.parent_height as u64,
                parent_row_stride: vo.parent_row_stride as u64,
                x: vo.x as u64,
                y: vo.y as u64,
                has_origin: 1,
            },
            None => EfViewOrigin::default(),
        };
        // SAFETY: `out` is non-null and writable by this function's contract.
        unsafe { *out = origin };
        0
    })
}

/// Whether this tensor addresses part of a larger buffer: a `view`/`batch`
/// sub-region, or a tensor rebuilt from one's descriptor and marked with
/// `ef_tensor_mark_view`. A CPU write into such a tensor maps read-write.
///
/// @return 1 for a view, 0 for a whole tensor, or -1 with `errno` set to
///         `EINVAL` for a `NULL` handle, or `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_is_view(t: *const EfTensor) -> c_int {
    shield_value(-1, || {
        // SAFETY: this function's own contract.
        let i = unsafe { live(t, "is_view") }?;
        Ok(c_int::from(i.inner.is_view()))
    })
}

/// Record that this tensor addresses part of a larger buffer, which
/// `ef_tensor_is_view` then reports. Never cleared.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle, `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle with no concurrent `tensor-capi`
/// calls on it.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_mark_view(t: *mut EfTensor) -> c_int {
    shield_int(|| {
        // SAFETY: this function's own contract.
        let Some(i) = (unsafe { imp_mut(t) }) else {
            return invalid("mark_view: null tensor");
        };
        i.inner.mark_view();
        0
    })
}

/// Plane `index` of an MM21 tensor: luma, then chroma, each in its own
/// buffer and holding its tile-padded rows.
fn mm21_plane(t: &TensorDyn, index: u32) -> Option<EfTensorPlane> {
    let TensorDyn::U8(luma) = t else {
        return None;
    };
    let stride = luma.effective_row_stride()?;
    let (luma_rows, chroma_rows) =
        edgefirst_tensor::PixelFormat::Mm21.tile_padded_rows(luma.height()?)?;
    let (plane, rows, handle) = match index {
        0 => (luma, luma_rows, native_handle(t)),
        1 => {
            let chroma = luma.chroma()?;
            (chroma, chroma_rows, dmabuf_handle(chroma))
        }
        _ => return None,
    };
    let size = (stride * rows) as u64;
    Some(EfTensorPlane {
        handle,
        offset: plane.plane_offset().unwrap_or(0) as u64,
        stride: stride as u64,
        size,
        used: size,
        modifier: 0,
    })
}

/// The DMA-BUF fd of `t`, or -1 when it has none.
fn dmabuf_handle(t: &edgefirst_tensor::Tensor<u8>) -> i64 {
    #[cfg(target_os = "linux")]
    if edgefirst_tensor::TensorTrait::memory(t) == TensorMemory::DmaBuf {
        use std::os::fd::AsRawFd;
        return t.dmabuf().map(|fd| fd.as_raw_fd() as i64).unwrap_or(-1);
    }
    let _ = t;
    -1
}

/// This tensor's shareable native handle, or -1 when it has none.
fn native_handle(t: &TensorDyn) -> i64 {
    match t.memory() {
        #[cfg(target_os = "linux")]
        edgefirst_tensor::TensorMemory::DmaBuf => {
            use std::os::fd::AsRawFd;
            t.dmabuf().map(|fd| fd.as_raw_fd() as i64).unwrap_or(-1)
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        edgefirst_tensor::TensorMemory::DmaBuf => {
            t.iosurface_id().map(|id| id as i64).unwrap_or(-1)
        }
        _ => -1,
    }
}

/// Drop one reference; destroy at zero.
unsafe fn release_own(t: *mut EfTensor) {
    unsafe {
        let imp = &*(t as *const EfTensorImpl);
        if imp.refs.fetch_sub(1, std::sync::atomic::Ordering::Release) == 1 {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            // Drop an outstanding `ef_tensor_map` guard and log a warning.
            let mut slot = imp
                .map_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.take().is_some() {
                #[cfg(test)]
                crate::map::test_support::FREED_WITH_OUTSTANDING_MAP
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                log::warn!(
                    "ef_tensor_free: tensor freed with an outstanding \
                 ef_tensor_map still held -- the caller leaked the map; \
                 dropping the mapping guard now so its sync bracket \
                 still runs"
                );
            }
            drop(slot);
            drop(Box::from_raw(t as *mut EfTensorImpl));
        }
    }
}

/// Write the C-visible shape and byte strides of `inner` into `shape_u64`
/// and `strides_i64`, reusing their capacity.
///
/// # Errors
/// [`edgefirst_tensor::Error::AllocationFailed`] when the buffers cannot
/// grow to the tensor's rank; both are left empty.
fn fill_caches(
    inner: &TensorDyn,
    shape_u64: &mut Vec<u64>,
    strides_i64: &mut Vec<i64>,
) -> edgefirst_tensor::Result<()> {
    shape_u64.clear();
    strides_i64.clear();
    let rank = inner.shape().len();
    reserve_rank(shape_u64, strides_i64, rank)?;
    shape_u64.extend(inner.shape().iter().map(|d| *d as u64));
    strides_i64.extend(std::iter::repeat_n(0i64, rank));
    edgefirst_tensor::protocol::fill_c_byte_strides(
        shape_u64,
        inner.dtype().size() as i64,
        inner.format().map(|f| f.layout()),
        inner.row_stride(),
        strides_i64,
    );
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Makes [`reserve_rank`] request an impossible capacity.
    pub(crate) static REFUSE_CACHES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Grow `shape_u64` and `strides_i64` to hold `rank` entries each.
fn reserve_rank(
    shape_u64: &mut Vec<u64>,
    strides_i64: &mut Vec<i64>,
    rank: usize,
) -> edgefirst_tensor::Result<()> {
    let need = |len: usize| {
        #[cfg(test)]
        if REFUSE_CACHES.with(std::cell::Cell::get) {
            return usize::MAX;
        }
        rank.saturating_sub(len)
    };
    shape_u64.try_reserve(need(shape_u64.len())).map_err(|_| {
        edgefirst_tensor::Error::AllocationFailed {
            bytes: rank.saturating_mul(std::mem::size_of::<u64>()),
        }
    })?;
    strides_i64
        .try_reserve(need(strides_i64.len()))
        .map_err(|_| edgefirst_tensor::Error::AllocationFailed {
            bytes: rank.saturating_mul(std::mem::size_of::<i64>()),
        })
}

/// The NUL-terminated format descriptor of `inner`, `""` when it has none.
fn format_cstring(inner: &TensorDyn) -> CString {
    CString::new(inner.format().map(|f| f.as_str()).unwrap_or("")).unwrap_or_default()
}

/// Wrap a Rust tensor in a C handle. The caller owns the result.
///
/// # Errors
/// `ENOMEM`, with the failure recorded, when the handle's shape and stride
/// caches cannot be allocated; `inner` is dropped.
pub(crate) fn into_handle(inner: TensorDyn) -> Result<*mut EfTensor, c_int> {
    let mut shape_u64 = Vec::new();
    let mut strides_i64 = Vec::new();
    fill_caches(&inner, &mut shape_u64, &mut strides_i64).map_err(|e| fail("tensor handle", &e))?;
    let format_c = format_cstring(&inner);
    let colorimetry = inner.colorimetry().map(|c| c.pack()).unwrap_or(0);
    let boxed = Box::new(EfTensorImpl {
        map_state: std::sync::Mutex::new(None),
        inner,
        shape_u64,
        strides_i64,
        format_c,
        refs: std::sync::atomic::AtomicUsize::new(1),
        colorimetry: std::sync::atomic::AtomicU32::new(colorimetry),
    });
    Ok(Box::into_raw(boxed) as *mut EfTensor)
}

/// Grow `imp`'s shape and stride caches to hold `rank` entries, so that a
/// later [`refresh_caches`] at that rank allocates nothing.
///
/// # Errors
/// `ENOMEM`, with `what` and the failure recorded.
pub(crate) fn reserve_caches(imp: &mut EfTensorImpl, rank: usize, what: &str) -> Result<(), c_int> {
    reserve_rank(&mut imp.shape_u64, &mut imp.strides_i64, rank).map_err(|e| fail(what, &e))
}

/// Re-derive `shape_u64`/`strides_i64`/`format_c` from `imp.inner`'s
/// current shape, row stride and format. Does not touch `colorimetry`.
///
/// # Errors
/// `ENOMEM`, with `what` and the failure recorded, when the caches cannot
/// grow to the new rank; the handle then reports a rank of 0.
pub(crate) fn refresh_caches(imp: &mut EfTensorImpl, what: &str) -> Result<(), c_int> {
    fill_caches(&imp.inner, &mut imp.shape_u64, &mut imp.strides_i64)
        .map_err(|e| fail(what, &e))?;
    imp.format_c = format_cstring(&imp.inner);
    Ok(())
}

/// The tensor behind a handle, for in-crate tests.
#[cfg(test)]
pub(crate) fn inner_of<'a>(t: *const EfTensor) -> &'a TensorDyn {
    // SAFETY: `t` came from `into_handle` in the same test.
    unsafe { &(*(t as *const EfTensorImpl)).inner }
}

/// The tensor behind a handle, for this crate's own entry points.
pub(crate) fn tensor_of<'a>(t: *const EfTensor) -> Option<&'a TensorDyn> {
    // SAFETY: `imp` checks `t` for null; `t` came from `into_handle`.
    unsafe { imp(t).map(|i| &i.inner) }
}

/// The tensor behind a handle, or `EINVAL` with `what` recorded for a
/// `NULL` handle.
pub(crate) fn tensor_arg<'a>(t: *const EfTensor, what: &str) -> Result<&'a TensorDyn, c_int> {
    tensor_of(t).ok_or_else(|| invalid(&format!("{what}: null tensor")))
}

/// The full implementation behind a handle, for this crate's own entry
/// points.
///
/// # Safety
/// `t` must be `NULL` or a live handle produced by [`into_handle`].
pub(crate) unsafe fn impl_of<'a>(t: *const EfTensor) -> Option<&'a EfTensorImpl> {
    unsafe { imp(t) }
}

/// Allocate a host-memory tensor.
///
/// @return a new tensor the caller must free with `ef_tensor_free`, or
///         `NULL` with `errno` set: `EINVAL` for a `NULL` `dims`,
///         `ndim == 0`, an unknown `dtype` or a dimension past `SIZE_MAX`;
///         `ENOMEM` when the allocation fails or its size overflows; `EIO`
///         on an internal error.
///
/// # Safety
/// `dims` must point to `ndim` readable `uint64_t`.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_new(dtype: u32, dims: *const u64, ndim: u32) -> *mut EfTensor {
    shield_ptr(|| {
        // SAFETY: this function's own contract.
        let shape = unsafe { read_dims(dims, ndim, "new") }?;
        let Some(dt) = DType::from_code(dtype) else {
            return Err(invalid(&format!("new: unknown dtype code {dtype}")));
        };
        let t = TensorDyn::new(&shape, dt, Some(TensorMemory::Mem), None)
            .map_err(|e| fail("new", &e))?;
        into_handle(t)
    })
}

/// Caller-owned debug name. Free with [`ef_tensor_string_free`].
///
/// A NUL byte in the name is returned as `?`.
///
/// @return the name, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         handle, `ENOMEM` when the copy cannot be allocated, `EIO` on an
///         internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_name(t: *const EfTensor) -> *mut c_char {
    shield_ptr(|| {
        let inner = tensor_arg(t, "name")?;
        let name = inner.name();
        let need = name.len().saturating_add(1);
        let mut bytes = Vec::new();
        if bytes
            .try_reserve_exact(crate::builder::copy_capacity(need))
            .is_err()
        {
            return Err(fail(
                "name",
                &edgefirst_tensor::Error::AllocationFailed { bytes: need },
            ));
        }
        bytes.extend(name.bytes().map(|b| if b == 0 { b'?' } else { b }));
        // SAFETY: every NUL byte was replaced.
        Ok(unsafe { CString::from_vec_unchecked(bytes) }.into_raw())
    })
}

/// Free a string this library returned, such as the result of
/// [`ef_tensor_name`]. Freeing `NULL` is a no-op.
///
/// Returns nothing. An internal error leaves the last error
/// `"internal error"` and `errno` `EIO`.
///
/// # Safety
/// `s` must be `NULL` or a string returned by an `ef_tensor_*` function
/// that names this function as its release, not yet freed.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_string_free(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    // SAFETY: `s` came from `CString::into_raw` by this function's contract.
    shield_void(|| drop(unsafe { CString::from_raw(s) }));
}

/// Wrap a caller-owned host allocation as a tensor that aliases it, without
/// copying or owning it.
///
/// `capacity` is the allocation's size in bytes, which is `>=` the tight
/// footprint `dims` implies. Pass 0 for the tight footprint.
///
/// The returned tensor does not keep `ptr` alive: it is valid only while
/// the caller keeps that memory alive.
///
/// @return a new tensor the caller must free with `ef_tensor_free`, or
///         `NULL` with `errno` set: `EINVAL` for a `NULL` `ptr`/`dims`,
///         `ndim == 0` or an unrecognized `dtype`
///         (`ef_tensor_last_error_class` is
///         `EF_ERROR_CLASS_INVALID_ARGUMENT`); the errno the backend's
///         failure maps to, `EINVAL` for a `capacity` the tensor does not
///         fit; `ENOMEM` when the tight footprint overflows or the handle
///         cannot be allocated; `EIO` on an internal error.
///
/// # Safety
/// `ptr` must be non-null, aligned for `dtype`, and valid for
/// `max(capacity, product(dims) * sizeof(dtype))` bytes for as long as the
/// returned tensor and every view/map sharing its backing is used. `dims`
/// must point to `ndim` readable `uint64_t`.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_wrap_host(
    ptr: *mut u8,
    capacity: usize,
    dtype: u32,
    dims: *const u64,
    ndim: u32,
) -> *mut EfTensor {
    shield_ptr(|| {
        // SAFETY: this function's own contract.
        let shape = unsafe { read_dims(dims, ndim, "wrap_host") }?;
        if ptr.is_null() {
            return Err(invalid("wrap_host: null pointer"));
        }
        let Some(dt) = DType::from_code(dtype) else {
            return Err(invalid(&format!("wrap_host: unknown dtype code {dtype}")));
        };
        // A `capacity` of 0 selects the tight footprint.
        let capacity = if capacity == 0 {
            shape
                .iter()
                .try_fold(dt.size(), |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    fail(
                        "wrap_host",
                        &edgefirst_tensor::Error::AllocationFailed { bytes: usize::MAX },
                    )
                })?
        } else {
            capacity
        };
        // SAFETY: this function's own contract.
        let t = unsafe { TensorDyn::from_raw_host_with_capacity(ptr, &shape, capacity, dt, None) }
            .map_err(|e| fail("wrap_host", &e))?;
        into_handle(t)
    })
}

/// Platforms: macOS, iOS.
///
/// Wrap a live IOSurface, named by its cross-process `IOSurfaceID`, as a
/// tensor.
///
/// The symbol is exported on every platform and fails with `ENOTSUP` off
/// Apple platforms.
///
/// @return a new tensor the caller must free with `ef_tensor_free`, which
///         holds its own retain on the surface; or `NULL` with `errno` set:
///         `EINVAL` for a `NULL` `dims`, `ndim == 0` or an unrecognized
///         `dtype`; `ENOTSUP` off Apple platforms; the errno the backend's
///         failure maps to for an `id` no live surface has; `ENOMEM` when
///         the handle cannot be allocated; `EIO` on an internal error.
///
/// # Safety
/// `dims` must point to `ndim` readable `uint64_t`.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_from_iosurface_id(
    id: u32,
    dtype: u32,
    dims: *const u64,
    ndim: u32,
) -> *mut EfTensor {
    shield_ptr(|| {
        // SAFETY: this function's own contract.
        let shape = unsafe { read_dims(dims, ndim, "from_iosurface_id") }?;
        let Some(dt) = DType::from_code(dtype) else {
            return Err(invalid(&format!(
                "from_iosurface_id: unknown dtype code {dtype}"
            )));
        };
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let t = TensorDyn::from_iosurface_id(id, &shape, dt, None)
                .map_err(|e| fail("from_iosurface_id", &e))?;
            into_handle(t)
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (id, dt, shape);
            crate::last_error::set_last_error_classified(
                edgefirst_tensor_abi::EfErrorClass::NotSupported,
                "from_iosurface_id: IOSurface import is Apple-platform only",
            );
            Err(libc::ENOTSUP)
        }
    })
}

/// Read a `(dims, ndim)` pair into a shape.
///
/// # Errors
/// `EINVAL` for a `NULL` `dims`, `ndim == 0` or a dimension past `usize`;
/// `ENOMEM` when the shape cannot be allocated. The failure is recorded
/// with `what`.
///
/// # Safety
/// `dims` must be `NULL` or point to `ndim` readable `uint64_t`.
pub(crate) unsafe fn read_dims(
    dims: *const u64,
    ndim: u32,
    what: &str,
) -> Result<Vec<usize>, c_int> {
    if dims.is_null() || ndim == 0 {
        return Err(invalid(&format!("{what}: null dims or zero ndim")));
    }
    // SAFETY: the caller contracts `dims` is readable for `ndim` entries.
    let raw = unsafe { std::slice::from_raw_parts(dims, ndim as usize) };
    let mut shape =
        edgefirst_tensor::alloc::try_vec_with_capacity(raw.len()).map_err(|e| fail(what, &e))?;
    for d in raw {
        let Ok(d) = usize::try_from(*d) else {
            return Err(invalid(&format!(
                "{what}: a dimension is out of range for this host's usize"
            )));
        };
        shape.push(d);
    }
    Ok(shape)
}

/// Release one reference to a tensor handle. Freeing `NULL` is a no-op.
///
/// `ef_tensor` is refcounted: `ef_tensor_retain` adds a reference and this
/// function releases one. The tensor is destroyed when the last reference
/// is released. A handle the caller holds a reference to remains valid
/// after another reference's `ef_tensor_free` call returns.
///
/// Accepts a handle from any EdgeFirst library.
///
/// Returns nothing. An internal error leaves the last error
/// `"internal error"` and `errno` `EIO`.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library. `t` must
/// not be used after the release of the caller's own last reference to it.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_free(t: *mut EfTensor) {
    if t.is_null() {
        return;
    }
    // SAFETY: `t` is a live handle by this function's contract.
    shield_void(|| unsafe { release_own(t) });
}

/// Add one reference, keeping the tensor alive until a matching
/// `ef_tensor_free` releases it.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle, `EIO` on an internal error.
///
/// # Safety
/// `t` must be NULL or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_retain(t: *mut EfTensor) -> c_int {
    shield_int(|| {
        // SAFETY: this function's own contract.
        let i = match unsafe { live(t, "retain") } {
            Ok(i) => i,
            Err(rc) => return rc,
        };
        i.refs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0
    })
}

/// Set or clear colorimetry metadata on a live handle. `packed` is
/// `Colorimetry::pack`'s wire form; 0 clears it.
///
/// This function and [`ef_tensor_colorimetry`] may be called concurrently
/// on the same handle from any number of threads, with no external locking.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle, `EIO` on an internal error.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_set_colorimetry(t: *mut EfTensor, packed: u32) -> c_int {
    shield_int(|| {
        // SAFETY: this function's own contract.
        let i = match unsafe { live(t, "set_colorimetry") } {
            Ok(i) => i,
            Err(rc) => return rc,
        };
        i.colorimetry
            .store(packed, std::sync::atomic::Ordering::Relaxed);
        0
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::last_error::outcome;

    #[test]
    fn a_tensor_whose_size_overflows_usize_is_null_with_enomem() {
        let dims = [u64::MAX / 2, 4];
        errno::set_errno(errno::Errno(0));
        let t = unsafe { ef_tensor_new(0, dims.as_ptr(), 2) };
        assert!(t.is_null());
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_ne!(
            unsafe { crate::last_error::ef_tensor_last_error_bytes() },
            0
        );
    }

    #[test]
    fn a_refused_allocation_reports_its_size_until_the_next_failure() {
        const BYTES: u64 = 1 << 50;
        let dims = [BYTES];
        errno::set_errno(errno::Errno(0));
        let t = unsafe { ef_tensor_new(0, dims.as_ptr(), 1) };
        assert!(t.is_null());
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(
            unsafe { crate::last_error::ef_tensor_last_error_class() },
            edgefirst_tensor_abi::EfErrorClass::AllocationFailed as u32
        );
        assert_eq!(
            unsafe { crate::last_error::ef_tensor_last_error_bytes() },
            BYTES as usize
        );
        let ok = unsafe { ef_tensor_new(0, [4u64].as_ptr(), 1) };
        assert!(!ok.is_null());
        assert_eq!(
            unsafe { crate::last_error::ef_tensor_last_error_bytes() },
            BYTES as usize
        );
        assert_eq!(
            outcome(unsafe { ef_tensor_mark_view(std::ptr::null_mut()) }),
            libc::EINVAL
        );
        assert_eq!(
            unsafe { crate::last_error::ef_tensor_last_error_bytes() },
            0
        );
        unsafe { ef_tensor_free(ok) };
    }

    #[test]
    fn a_name_that_cannot_be_copied_is_enomem_with_its_size() {
        let t = edgefirst_tensor::TensorDyn::new(
            &[4],
            edgefirst_tensor::DType::U8,
            Some(edgefirst_tensor::TensorMemory::Mem),
            Some("a\0b"),
        )
        .unwrap();
        let need = t.name().len() + 1;
        let t = into_handle(t).unwrap();
        unsafe {
            crate::builder::REFUSE_STRING_COPY.with(|r| r.set(true));
            errno::set_errno(errno::Errno(0));
            let refused = ef_tensor_name(t);
            crate::builder::REFUSE_STRING_COPY.with(|r| r.set(false));
            assert!(refused.is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            assert_eq!(crate::last_error::ef_tensor_last_error_bytes(), need);

            let name = ef_tensor_name(t);
            assert!(!name.is_null());
            assert_eq!(std::ffi::CStr::from_ptr(name).to_bytes(), b"a?b");
            ef_tensor_string_free(name);
            ef_tensor_free(t);
        }
    }

    #[test]
    fn a_name_is_released_with_the_string_free() {
        let t = unsafe { ef_tensor_new(0, [4u64].as_ptr(), 1) };
        let name = unsafe { ef_tensor_name(t) };
        assert!(!name.is_null());
        unsafe {
            ef_tensor_string_free(name);
            ef_tensor_string_free(std::ptr::null_mut());
            ef_tensor_free(t);
        }
    }

    #[test]
    fn freeing_a_null_handle_is_survivable() {
        unsafe { ef_tensor_free(std::ptr::null_mut()) };
    }

    #[test]
    fn restrict_cpu_access_never_widens_and_rejects_bad_codes() {
        use edgefirst_tensor::CpuAccess;
        let t = edgefirst_tensor::TensorDyn::image(
            4,
            4,
            edgefirst_tensor::PixelFormat::Rgba,
            edgefirst_tensor::DType::U8,
            Some(edgefirst_tensor::TensorMemory::Mem),
            CpuAccess::Read,
        )
        .expect("Read-declared image");
        let h = into_handle(t).unwrap();
        unsafe {
            assert_eq!(
                ef_tensor_restrict_cpu_access(h, CpuAccess::ReadWrite.code()),
                0
            );
            assert_eq!(ef_tensor_cpu_access(h), CpuAccess::Read.code());
            assert_eq!(outcome(ef_tensor_restrict_cpu_access(h, 4)), libc::EINVAL);
            assert_eq!(ef_tensor_cpu_access(h), CpuAccess::Read.code());
            assert_eq!(
                outcome(ef_tensor_restrict_cpu_access(
                    std::ptr::null_mut(),
                    CpuAccess::Read.code()
                )),
                libc::EINVAL
            );
            assert_eq!(ef_tensor_restrict_cpu_access(h, CpuAccess::Write.code()), 0);
            assert_eq!(ef_tensor_cpu_access(h), CpuAccess::None.code());
            ef_tensor_free(h);
        }
    }

    #[test]
    fn mark_view_is_reported_and_rejects_a_null_handle() {
        let t = edgefirst_tensor::TensorDyn::image(
            4,
            4,
            edgefirst_tensor::PixelFormat::Rgba,
            edgefirst_tensor::DType::U8,
            Some(edgefirst_tensor::TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::Write,
        )
        .expect("Write-declared image");
        let h = into_handle(t).unwrap();
        unsafe {
            assert_eq!(ef_tensor_is_view(h), 0);
            assert_eq!(ef_tensor_mark_view(h), 0);
            assert_eq!(ef_tensor_is_view(h), 1);
            assert_eq!(outcome(ef_tensor_is_view(std::ptr::null())), libc::EINVAL);
            assert_eq!(
                outcome(ef_tensor_mark_view(std::ptr::null_mut())),
                libc::EINVAL
            );
            ef_tensor_free(h);
        }
    }

    #[test]
    fn retain_extends_a_tensors_life_and_free_releases() {
        let dims = [4u64];
        let t = unsafe { ef_tensor_new(0, dims.as_ptr(), 1) };
        assert!(!t.is_null());
        assert_eq!(unsafe { ef_tensor_retain(t) }, 0);
        // The first free releases the retained reference.
        unsafe { ef_tensor_free(t) };
        assert_eq!(unsafe { ef_tensor_ndim(t) }, 1);
        // The second free destroys the tensor.
        unsafe { ef_tensor_free(t) };
    }

    #[test]
    fn concurrent_colorimetry_read_and_write_do_not_race() {
        // One thread sets colorimetry while another reads it through a
        // second reference to the same handle.
        let dims = [4u64];
        let t = unsafe { ef_tensor_new(0, dims.as_ptr(), 1) };
        assert!(!t.is_null());
        assert_eq!(unsafe { ef_tensor_retain(t) }, 0);

        let addr = t as usize;
        const ITERS: u32 = 200_000;

        let writer = std::thread::spawn(move || {
            let t = addr as *mut EfTensor;
            for i in 0..ITERS {
                unsafe { ef_tensor_set_colorimetry(t, i) };
            }
        });
        let reader = std::thread::spawn(move || {
            let t = addr as *const EfTensor;
            for _ in 0..ITERS {
                let _ = unsafe { ef_tensor_colorimetry(t) };
            }
        });

        writer.join().expect("writer thread must not panic");
        reader.join().expect("reader thread must not panic");

        // Release both references.
        unsafe { ef_tensor_free(t) };
        unsafe { ef_tensor_free(t) };
    }

    #[test]
    fn mm21_planes_are_described_one_per_buffer() {
        use edgefirst_tensor::{PixelFormat, Tensor, TensorTrait};
        let plane = |rows: usize, visible: usize| {
            let mut t = Tensor::<u8>::new(&[rows, 64], Some(TensorMemory::Mem), None).unwrap();
            t.set_logical_shape(&[visible, 48]).unwrap();
            t.set_row_stride_unchecked(64);
            t
        };
        let mm21 = Tensor::from_planes(plane(64, 40), plane(32, 20), PixelFormat::Mm21).unwrap();
        let t = into_handle(TensorDyn::from(mm21)).unwrap();
        assert_eq!(unsafe { ef_tensor_plane_count(t) }, 2);
        let mut planes = [EfTensorPlane::default(); 2];
        for (index, plane) in planes.iter_mut().enumerate() {
            assert_eq!(unsafe { ef_tensor_plane_at(t, index as u32, plane) }, 0);
        }
        let geometry = planes.map(|p| (p.offset, p.stride, p.size));
        assert_eq!(geometry, [(0, 64, 64 * 64), (0, 64, 64 * 32)]);
        let mut past = EfTensorPlane::default();
        assert_eq!(unsafe { ef_tensor_plane_at(t, 2, &mut past) }, -1);
        unsafe { ef_tensor_free(t) };
    }
}
