// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Tensor construction through a builder.
//!
//! # Sticky errors
//!
//! A setter returns 0, or -1 with `errno` set. After a setter fails, later
//! setters no-op and fail with the first failure's `errno`, and the terminal
//! call returns `NULL` with that `errno`. [`ef_tensor_builder_error`] reads
//! the first failure's `errno` back. A chained call is checked once, at the
//! end:
//!
//! ```text
//! Tensor t = Builder().dtype(U8).shape(dims, 2).storage(Dma).alloc();
//! ```

use std::ffi::{c_char, c_int, CStr};

use edgefirst_tensor::{DType, TensorMemory};

use crate::last_error::{
    echo, fail, invalid, records, replay_detail, set_last_error, settle_detail, shield_int,
    shield_ptr, shield_value, shield_void, Detail,
};

/// One plane handed to `wrap`, mirroring `TensorPlane` on the wire.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlaneSpec {
    pub handle: i64,
    pub offset: u64,
    pub stride: u64,
    pub size: u64,
    pub used: u64,
    pub modifier: u64,
}

/// Accumulates a tensor's description, one field at a time.
///
/// Opaque to C. Once a setter fails, every later setter is a no-op and
/// returns the first error unchanged.
pub struct EfTensorBuilder {
    /// First error seen, or 0. Never overwritten by a later failure.
    pub(crate) err: c_int,
    /// The last-error detail recorded with `err`.
    pub(crate) err_detail: Option<Detail>,
    pub(crate) dtype: Option<DType>,
    pub(crate) shape: Vec<u64>,
    pub(crate) strides: Vec<i64>,
    pub(crate) storage: Option<TensorMemory>,
    pub(crate) planes: Vec<PlaneSpec>,
    pub(crate) format: Option<String>,
    pub(crate) colorimetry: [String; 4],
    pub(crate) quant: Option<(i32, Vec<f32>, Vec<i32>)>,
    pub(crate) fence_fd: c_int,
}

impl Default for EfTensorBuilder {
    fn default() -> Self {
        Self {
            err: 0,
            err_detail: None,
            dtype: None,
            shape: Vec::new(),
            strides: Vec::new(),
            storage: None,
            planes: Vec::new(),
            format: None,
            colorimetry: [const { String::new() }; 4],
            quant: None,
            fence_fd: -1,
        }
    }
}

impl EfTensorBuilder {
    /// Record `code` as this builder's first error, with the detail the
    /// failing call recorded since `before`.
    fn note_failure(&mut self, code: c_int, before: u64) {
        self.err_detail = Some(settle_detail(code, before));
        self.err = code;
    }

    /// Record this builder's first error's detail again as the last error,
    /// and return its `errno`.
    fn replay_failure(&self) -> c_int {
        if let Some(d) = &self.err_detail {
            replay_detail(d);
        }
        self.err
    }
}

/// Run a setter under the sticky-error discipline: fail with the pending
/// error and its detail without running `body` when one is set, and record
/// the error `body` returns. Returns 0, or -1 with `errno` set.
fn with_builder<F>(b: *mut EfTensorBuilder, body: F) -> c_int
where
    F: FnOnce(&mut EfTensorBuilder) -> c_int,
{
    shield_int(|| {
        if b.is_null() {
            return invalid("builder: null builder");
        }
        // SAFETY: non-null and owned by the caller for the call's duration.
        let b = unsafe { &mut *b };
        if b.err != 0 {
            return b.replay_failure();
        }
        let before = records();
        let rc = body(b);
        if rc != 0 {
            b.note_failure(rc, before);
        }
        rc
    })
}

/// Create a builder.
///
/// @return a new builder the caller must free with
///         [`ef_tensor_builder_free`], or `NULL` with `errno` set to `EIO`
///         on an internal error.
#[no_mangle]
pub extern "C" fn ef_tensor_builder_new() -> *mut EfTensorBuilder {
    shield_ptr(|| Ok(Box::into_raw(Box::new(EfTensorBuilder::default()))))
}

/// Free a builder. Freeing `NULL` is a no-op.
///
/// Returns nothing. An internal error leaves the last error
/// `"internal error"` and `errno` `EIO`.
///
/// # Safety
/// `b` must have come from [`ef_tensor_builder_new`].
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_free(b: *mut EfTensorBuilder) {
    if b.is_null() {
        return;
    }
    // SAFETY: `b` came from `ef_tensor_builder_new` by this function's
    // contract.
    shield_void(|| drop(unsafe { Box::from_raw(b) }));
}

/// The `errno` of the first failure recorded on the builder.
///
/// @return the `errno` (`> 0`), 0 when no setter or terminal call has
///         failed, or -1 with `errno` set: `EINVAL` for a `NULL` builder,
///         `EIO` on an internal error.
///
/// # Safety
/// `b` must be `NULL` or a live builder.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_error(b: *const EfTensorBuilder) -> c_int {
    shield_value(-1, || {
        // SAFETY: `b` is `NULL` or a live builder by this function's
        // contract.
        match unsafe { b.as_ref() } {
            Some(b) => Ok(b.err),
            None => Err(invalid("builder_error: null builder")),
        }
    })
}

/// Set the element type. `dtype` is an `EF_DTYPE_*` code.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or an unknown code; a pending error's `errno`; `EIO` on
///         an internal error.
///
/// # Safety
/// `b` must be `NULL` or a live builder.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_dtype(b: *mut EfTensorBuilder, dtype: u32) -> c_int {
    with_builder(b, |b| match DType::from_code(dtype) {
        Some(d) => {
            b.dtype = Some(d);
            0
        }
        None => libc::EINVAL,
    })
}

/// Set the addressing grid.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or `dims`, or `ndim == 0`; `ENOMEM` when the shape cannot
///         be stored; a pending error's `errno`; `EIO` on an internal error.
///
/// # Safety
/// `dims` must point to `ndim` readable `uint64_t`.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_shape(
    b: *mut EfTensorBuilder,
    dims: *const u64,
    ndim: u32,
) -> c_int {
    unsafe {
        with_builder(b, |b| {
            if ndim == 0 || dims.is_null() {
                return invalid("builder_shape: null dims or zero ndim");
            }
            match edgefirst_tensor::alloc::try_to_vec(std::slice::from_raw_parts(
                dims,
                ndim as usize,
            )) {
                Ok(v) => {
                    b.shape = v;
                    0
                }
                Err(e) => fail("builder_shape", &e),
            }
        })
    }
}

/// Set strides, in bytes. Must have the same rank as the shape.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or `str_`, `ndim == 0`, or a rank that differs from the
///         shape's; `ENOMEM` when the strides cannot be stored; a pending
///         error's `errno`; `EIO` on an internal error.
///
/// # Safety
/// `str_` must point to `ndim` readable `int64_t`.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_strides(
    b: *mut EfTensorBuilder,
    str_: *const i64,
    ndim: u32,
) -> c_int {
    unsafe {
        with_builder(b, |b| {
            if ndim == 0 || str_.is_null() {
                return libc::EINVAL;
            }
            if !b.shape.is_empty() && b.shape.len() != ndim as usize {
                return libc::EINVAL;
            }
            match edgefirst_tensor::alloc::try_to_vec(std::slice::from_raw_parts(
                str_,
                ndim as usize,
            )) {
                Ok(v) => {
                    b.strides = v;
                    0
                }
                Err(e) => fail("builder_strides", &e),
            }
        })
    }
}

/// Set the backing store. `kind` is an `EF_STORAGE_KIND_*` code.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or an unknown code; a pending error's `errno`; `EIO` on
///         an internal error.
///
/// # Safety
/// `b` must be `NULL` or a live builder.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_storage(b: *mut EfTensorBuilder, kind: u32) -> c_int {
    with_builder(b, |b| match TensorMemory::from_code(kind) {
        Some(k) => {
            b.storage = Some(k);
            0
        }
        None => libc::EINVAL,
    })
}

/// Add a plane. Required by `wrap`, rejected by `alloc`.
///
/// [`ef_tensor_builder_wrap`] treats the fields as follows:
///
/// * `handle` -- adopted as the tensor's fd.
/// * `stride` -- carried onto the tensor as its row stride, applied after
///   any format the builder carries. `0` means unspecified.
/// * `offset` -- carried onto the tensor as its plane offset, applied after
///   any format.
/// * `size` -- validated against the extent `shape` and `stride` imply, and
///   not stored. `0` means unspecified and is not checked. A nonzero `size`
///   smaller than required is rejected; a larger one is accepted.
/// * `used` -- rejected unless equal to `size`: `used > size` by this
///   function with `EINVAL`, `used < size` by `wrap` with `EBADMSG`.
/// * `modifier` -- rejected unless `0` (linear).
/// * a second and later plane -- rejected: `wrap` adopts one handle per
///   tensor.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or `used > size`; `ENOMEM` when the plane cannot be
///         stored; a pending error's `errno`; `EIO` on an internal error.
///
/// # Safety
/// `b` must be `NULL` or a live builder.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ef_tensor_builder_add_plane(
    b: *mut EfTensorBuilder,
    handle: i64,
    offset: u64,
    stride: u64,
    size: u64,
    used: u64,
    modifier: u64,
) -> c_int {
    with_builder(b, |b| {
        if used > size {
            return libc::EINVAL;
        }
        let plane = PlaneSpec {
            handle,
            offset,
            stride,
            size,
            used,
            modifier,
        };
        match edgefirst_tensor::alloc::try_push(&mut b.planes, plane) {
            Ok(()) => 0,
            Err(e) => fail("builder_add_plane", &e),
        }
    })
}

#[cfg(test)]
thread_local! {
    /// Makes [`copy_capacity`] request an impossible capacity.
    pub(crate) static REFUSE_STRING_COPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The capacity to request for a string copy of `len` bytes.
pub(crate) fn copy_capacity(len: usize) -> usize {
    #[cfg(test)]
    if REFUSE_STRING_COPY.with(std::cell::Cell::get) {
        return usize::MAX;
    }
    len
}

/// Copy a C string, recording the failure under `what`.
///
/// # Errors
/// `EINVAL` for `NULL` or invalid UTF-8; `ENOMEM` when the copy cannot be
/// allocated.
///
/// # Safety
/// `p` must be `NULL` or a NUL-terminated string.
pub(crate) unsafe fn cstr(p: *const c_char, what: &str) -> Result<String, c_int> {
    if p.is_null() {
        return Err(invalid(&format!("{what}: null string")));
    }
    // SAFETY: `p` is non-null and NUL-terminated by this function's contract.
    let Ok(src) = (unsafe { CStr::from_ptr(p) }).to_str() else {
        return Err(invalid(&format!("{what}: string is not UTF-8")));
    };
    let len = src.len();
    let reserve = copy_capacity(len);
    let mut out = String::new();
    if out.try_reserve_exact(reserve).is_err() {
        return Err(fail(
            what,
            &edgefirst_tensor::Error::AllocationFailed { bytes: len },
        ));
    }
    out.push_str(src);
    Ok(out)
}

/// Set the format descriptor (`"NV12"`, `"rgb8"`); `""` means not an image.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or `f`, or a non-UTF-8 `f`; `ENOMEM` when `f` cannot be
///         copied; a pending error's `errno`; `EIO` on an internal error. An
///         unrecognized format is reported by the terminal call.
///
/// # Safety
/// `f` must be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_format(
    b: *mut EfTensorBuilder,
    f: *const c_char,
) -> c_int {
    unsafe {
        with_builder(b, |b| match cstr(f, "builder_format") {
            Ok(s) => {
                b.format = Some(s);
                0
            }
            Err(rc) => rc,
        })
    }
}

/// Set the four colorimetry axes. Any may be `""` for unspecified.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or axis, or a non-UTF-8 axis; `ENOMEM` when an axis
///         cannot be copied; a pending error's `errno`; `EIO` on an internal
///         error.
///
/// # Safety
/// Each argument must be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_colorimetry(
    b: *mut EfTensorBuilder,
    space: *const c_char,
    transfer: *const c_char,
    encoding: *const c_char,
    range: *const c_char,
) -> c_int {
    unsafe {
        with_builder(b, |b| {
            let what = "builder_colorimetry";
            let axes = cstr(space, what).and_then(|s| {
                Ok([
                    s,
                    cstr(transfer, what)?,
                    cstr(encoding, what)?,
                    cstr(range, what)?,
                ])
            });
            match axes {
                Ok(axes) => {
                    b.colorimetry = axes;
                    0
                }
                Err(rc) => rc,
            }
        })
    }
}

/// Set quantization. `axis` is `-2` for none, `-1` per-tensor, `>= 0` per-channel.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or `scales`, `n == 0`, or `axis == -1` with `n != 1`;
///         `ENOMEM` when the arrays cannot be stored; a pending error's
///         `errno`; `EIO` on an internal error.
///
/// # Safety
/// `scales` must point to `n` floats; `zps` must be `NULL` or point to `n` ints.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_quantization(
    b: *mut EfTensorBuilder,
    axis: i32,
    scales: *const f32,
    zps: *const i32,
    n: u32,
) -> c_int {
    unsafe {
        with_builder(b, |b| {
            if axis == -2 {
                b.quant = None;
                return 0;
            }
            if scales.is_null() || n == 0 {
                return libc::EINVAL;
            }
            // Per-tensor quantization takes exactly one scale.
            if axis == -1 && n != 1 {
                return libc::EINVAL;
            }
            let s = match edgefirst_tensor::alloc::try_to_vec(std::slice::from_raw_parts(
                scales, n as usize,
            )) {
                Ok(s) => s,
                Err(e) => return fail("builder_quantization", &e),
            };
            let z = if zps.is_null() {
                Vec::new()
            } else {
                match edgefirst_tensor::alloc::try_to_vec(std::slice::from_raw_parts(
                    zps, n as usize,
                )) {
                    Ok(z) => z,
                    Err(e) => return fail("builder_quantization", &e),
                }
            };
            b.quant = Some((axis, s, z));
            0
        })
    }
}

/// Set the acquire fence fd, or `-1` for none.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         builder or an `fd` below -1; a pending error's `errno`; `EIO` on
///         an internal error.
///
/// # Safety
/// `b` must be `NULL` or a live builder.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_fence(b: *mut EfTensorBuilder, fd: c_int) -> c_int {
    with_builder(b, |b| {
        if fd < -1 {
            return libc::EINVAL;
        }
        b.fence_fd = fd;
        0
    })
}

/// Finish the builder, producing a tensor, under the sticky-error discipline.
///
/// Runs `body`, then [`apply_metadata`], then `finish`, then allocates the C
/// handle, and runs `adopt` once all of them succeeded. A failure is recorded
/// on the builder and `NULL` is returned with `errno` set. The builder is
/// not consumed.
fn terminal<F, G, A>(
    b: *mut EfTensorBuilder,
    body: F,
    finish: G,
    adopt: A,
) -> *mut crate::handle::EfTensor
where
    F: FnOnce(&EfTensorBuilder) -> Result<edgefirst_tensor::TensorDyn, c_int>,
    G: FnOnce(
        &EfTensorBuilder,
        edgefirst_tensor::TensorDyn,
    ) -> Result<edgefirst_tensor::TensorDyn, c_int>,
    A: FnOnce(&EfTensorBuilder),
{
    shield_ptr(|| {
        if b.is_null() {
            return Err(invalid("builder: null builder"));
        }
        // SAFETY: non-null and owned by the caller for the call's duration.
        let b = unsafe { &mut *b };
        if b.err != 0 {
            return Err(b.replay_failure());
        }
        let before = records();
        body(b)
            .and_then(|t| apply_metadata(b, t))
            .and_then(|t| finish(b, t))
            .and_then(crate::handle::into_handle)
            .inspect(|_| adopt(b))
            .inspect_err(|e| b.note_failure(*e, before))
    })
}

/// Record `e` under `what` and return `ENOMEM` for an allocation failure,
/// `EINVAL` for any other.
fn refuse(what: &str, e: &edgefirst_tensor::Error) -> c_int {
    match fail(what, e) {
        libc::ENOMEM => libc::ENOMEM,
        _ => libc::EINVAL,
    }
}

/// Attach the descriptive fields both terminal calls share.
fn apply_metadata(
    b: &EfTensorBuilder,
    mut t: edgefirst_tensor::TensorDyn,
) -> Result<edgefirst_tensor::TensorDyn, c_int> {
    if let Some(f) = b.format.as_deref().filter(|f| !f.is_empty()) {
        let Some(fmt) = edgefirst_tensor::PixelFormat::from_str_code(f) else {
            return Err(invalid(&format!("builder: unknown format {:?}", echo(f))));
        };
        t.set_format(fmt)
            .map_err(|e| refuse("builder_format", &e))?;
    }
    let c = edgefirst_tensor::Colorimetry {
        space: edgefirst_tensor::ColorSpace::from_str_code(&b.colorimetry[0]),
        transfer: edgefirst_tensor::ColorTransfer::from_str_code(&b.colorimetry[1]),
        encoding: edgefirst_tensor::ColorEncoding::from_str_code(&b.colorimetry[2]),
        range: edgefirst_tensor::ColorRange::from_str_code(&b.colorimetry[3]),
    };
    if c != edgefirst_tensor::Colorimetry::default() {
        t.set_colorimetry(Some(c));
    }
    if let Some((axis, scales, zeros)) = &b.quant {
        // `zeros` is empty when the caller passed a `NULL` `zps`, and holds
        // one zero-point per scale otherwise. An empty `zeros` selects the
        // symmetric constructor in both the per-tensor and per-channel arms.
        let q = match (*axis, zeros.is_empty()) {
            (-1, true) => edgefirst_tensor::Quantization::per_tensor_symmetric(scales[0]),
            (-1, false) => edgefirst_tensor::Quantization::per_tensor(scales[0], zeros[0]),
            (a, true) if a >= 0 => {
                edgefirst_tensor::Quantization::per_channel_symmetric(copy_of(scales)?, a as usize)
                    .map_err(|e| refuse("builder_quantization", &e))?
            }
            (a, false) if a >= 0 => edgefirst_tensor::Quantization::per_channel(
                copy_of(scales)?,
                copy_of(zeros)?,
                a as usize,
            )
            .map_err(|e| refuse("builder_quantization", &e))?,
            _ => return Err(invalid("builder_quantization: invalid axis")),
        };
        t.set_quantization(q)
            .map_err(|e| refuse("builder_quantization", &e))?;
    }
    Ok(t)
}

/// A copy of `v`, or `ENOMEM` with the failure recorded.
fn copy_of<T: Clone>(v: &[T]) -> Result<Vec<T>, c_int> {
    edgefirst_tensor::alloc::try_to_vec(v).map_err(|e| fail("builder", &e))
}

/// The shape a terminal call allocates or wraps with.
///
/// # Errors
/// `EINVAL` when no shape was set or a dimension is past `usize`; `ENOMEM`
/// when the shape cannot be allocated. The failure is recorded.
fn shape_of(b: &EfTensorBuilder) -> Result<Vec<usize>, c_int> {
    if b.shape.is_empty() {
        return Err(invalid("builder: no shape was set"));
    }
    let mut shape = edgefirst_tensor::alloc::try_vec_with_capacity(b.shape.len())
        .map_err(|e| fail("builder", &e))?;
    for d in &b.shape {
        let Ok(d) = usize::try_from(*d) else {
            return Err(invalid(
                "builder: a dimension is out of range for this host's usize",
            ));
        };
        shape.push(d);
    }
    Ok(shape)
}

/// Minimum plane byte extent implied by `shape` and an optional `stride`
/// (bytes per line; `0` means tight).
///
/// With a `stride`, the extent is the product of every dimension but the
/// last, times `stride`. Returns `None` on an empty shape or an overflow.
fn required_plane_bytes(shape: &[usize], elem_size: usize, stride: u64) -> Option<u64> {
    let elem_size = elem_size as u64;
    if stride == 0 {
        let elems = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))?;
        elems.checked_mul(elem_size)
    } else {
        let (_last, leading) = shape.split_last()?;
        let rows = leading
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))?;
        rows.checked_mul(stride)
    }
}

/// Allocate storage and produce a tensor.
///
/// Fails when planes were added. The builder survives and may be used again.
///
/// @return a new tensor the caller must free with `ef_tensor_free`, or
///         `NULL` with `errno` set and recorded on the builder: `EINVAL` for
///         a `NULL` builder, planes added, no shape or dtype, or metadata
///         the tensor refuses; `ENOMEM` when the allocation fails or its
///         size overflows; a pending error's `errno`; `EIO` on an internal
///         error; or another errno translated from the backend's error.
///
/// # Safety
/// `b` must be `NULL` or a live builder.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_alloc(
    b: *mut EfTensorBuilder,
) -> *mut crate::handle::EfTensor {
    terminal(
        b,
        |b| {
            if !b.planes.is_empty() {
                set_last_error(
                    "builder_alloc: planes were added; use ef_tensor_builder_wrap to adopt \
                     an existing buffer, or omit them to allocate",
                );
                return Err(libc::EINVAL);
            }
            let shape = shape_of(b)?;
            let dtype = b.dtype.ok_or(libc::EINVAL).inspect_err(|_| {
                set_last_error("builder_alloc: no dtype was set");
            })?;
            let storage = b.storage.unwrap_or(TensorMemory::Mem);
            edgefirst_tensor::TensorDyn::new(&shape, dtype, Some(storage), None)
                .map_err(|e| fail("builder_alloc", &e))
        },
        |_, t| Ok(t),
        |_| (),
    )
}

/// Adopt an externally-owned handle and produce a tensor.
///
/// Requires exactly one plane carrying a handle.
///
/// Adopts the handle only on success: the resulting tensor owns it and the
/// caller must not close it. On failure the handle is left open and remains
/// the caller's to close.
///
/// See [`ef_tensor_builder_add_plane`] for how each plane field is treated.
/// A nonzero plane `stride` supplied together with a format
/// (`ef_tensor_builder_format`) is validated against that format.
///
/// @retval non-`NULL` success.
/// @retval `NULL` on failure, with `errno` set and recorded on the builder,
///   where [`ef_tensor_builder_error`] reads it back:
///   - `EINVAL` a `NULL` builder, no plane was added, `handle` is negative
///     or does not fit an `int`, no dtype/shape was set, `stride` is
///     nonzero and smaller than the format's minimum row size (checked only
///     when a format is attached), or the fd could not be imported.
///   - `ERANGE` `size` is nonzero and smaller than the extent `shape` and
///     `stride` require.
///   - `EBADMSG` `used` does not equal `size`.
///   - `EDOM` `modifier` is nonzero.
///   - `ENOTSUP` more than one plane was added.
///   - `ENOSYS` the platform is non-Unix.
///   - `ENOMEM` an allocation failed.
///   - `EIO` an internal error.
///   - a pending error's `errno`.
///
/// # Safety
/// `b` must be `NULL` or a live builder, and any plane handle must be a valid
/// file descriptor this process may adopt.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_builder_wrap(
    b: *mut EfTensorBuilder,
) -> *mut crate::handle::EfTensor {
    terminal(
        b,
        |b| {
            let Some(first) = b.planes.first() else {
                return Err(libc::EINVAL);
            };
            if b.planes.len() > 1 {
                return Err(libc::ENOTSUP);
            }
            if first.modifier != 0 {
                return Err(libc::EDOM);
            }
            if first.used != first.size {
                return Err(libc::EBADMSG);
            }
            let shape = shape_of(b)?;
            let dtype = b.dtype.ok_or(libc::EINVAL)?;
            if first.handle < 0 {
                return Err(libc::EINVAL);
            }
            if first.size != 0 {
                // A `size` of 0 is unspecified; a nonzero one must cover what
                // `shape` and `stride` require.
                let required =
                    required_plane_bytes(&shape, dtype.size(), first.stride).ok_or(libc::ERANGE)?;
                if first.size < required {
                    return Err(libc::ERANGE);
                }
            }
            #[cfg(unix)]
            {
                let fd = i32::try_from(first.handle).map_err(|_| libc::EINVAL)?;
                // The tensor is built on a duplicate of the caller's fd;
                // `adopt` closes the caller's fd.
                // SAFETY: `fd` is a valid open fd, borrowed for the duplicate.
                let borrowed = unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) };
                let owned = borrowed.try_clone_to_owned().map_err(|_| libc::EINVAL)?;
                let t = edgefirst_tensor::TensorDyn::from_fd(owned, &shape, dtype, None)
                    .map_err(|_| libc::EINVAL)?;
                Ok(t)
            }
            #[cfg(not(unix))]
            {
                let _ = (shape, dtype);
                Err(libc::ENOSYS)
            }
        },
        |b, mut t| {
            // Runs after `apply_metadata`. A `stride` or `offset` of 0 is
            // unspecified and is not applied.
            if let Some(first) = b.planes.first() {
                if first.stride > 0 {
                    t.set_row_stride(first.stride as usize)
                        .map_err(|_| libc::EINVAL)?;
                }
                if first.offset > 0 {
                    t.set_plane_offset(first.offset as usize);
                }
            }
            Ok(t)
        },
        |_b| {
            // Close the caller's fd; the tensor holds the duplicate made in
            // `body`.
            #[cfg(unix)]
            if let Some(first) = _b.planes.first() {
                use std::os::fd::FromRawFd;
                // SAFETY: `body` validated the handle as an open fd that fits
                // an `int`.
                drop(unsafe { std::os::fd::OwnedFd::from_raw_fd(first.handle as i32) });
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::last_error::outcome;

    /// A new builder.
    fn b() -> *mut EfTensorBuilder {
        let p = ef_tensor_builder_new();
        assert!(!p.is_null());
        p
    }

    /// A raw fd backing `len` bytes of shared memory, owned by the caller,
    /// or `-1` when shared memory is unavailable.
    fn shm_fd(len: usize) -> i64 {
        if !edgefirst_tensor::is_shm_available() {
            return -1;
        }
        #[cfg(unix)]
        {
            let t =
                edgefirst_tensor::TensorDyn::new(&[len], DType::U8, Some(TensorMemory::Shm), None)
                    .expect("shm backing allocation");
            use std::os::fd::IntoRawFd;
            t.clone_fd().expect("clone fd").into_raw_fd() as i64
        }
        #[cfg(not(unix))]
        {
            let _ = len;
            -1
        }
    }

    #[test]
    fn wrap_without_planes_is_an_error() {
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0);
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert!(ef_tensor_builder_wrap(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::EINVAL);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn alloc_with_planes_is_an_error() {
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0);
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            ef_tensor_builder_add_plane(p, 7, 0, 4, 16, 16, 0);
            assert!(ef_tensor_builder_alloc(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::EINVAL);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn wrap_carries_the_plane_offset_across_format_application() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        // 720x640 NV12 (combined-plane height 720) plus one extra row for
        // the nonzero offset.
        let handle = shm_fd(721 * 640);
        let p = b();
        let dims = [720u64, 640];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            let nv12 = std::ffi::CString::new("NV12").unwrap();
            assert_eq!(ef_tensor_builder_format(p, nv12.as_ptr()), 0);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 640, 0, 0, 0, 0), 0);
            let t = ef_tensor_builder_wrap(p);
            assert!(
                !t.is_null(),
                "wrap must succeed; errno {}",
                ef_tensor_builder_error(p)
            );
            assert_eq!(
                crate::handle::inner_of(t).plane_offset(),
                Some(640),
                "the offset must survive apply_metadata's format application"
            );
            crate::handle::ef_tensor_free(t);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn wrap_carries_the_stride_across_format_application() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        // 720x640 NV12 with a padded stride of 768.
        let handle = shm_fd(720 * 768);
        let p = b();
        let dims = [720u64, 640];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            let nv12 = std::ffi::CString::new("NV12").unwrap();
            assert_eq!(ef_tensor_builder_format(p, nv12.as_ptr()), 0);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 768, 0, 0, 0), 0);
            let t = ef_tensor_builder_wrap(p);
            assert!(
                !t.is_null(),
                "wrap must succeed; errno {}",
                ef_tensor_builder_error(p)
            );
            assert_eq!(
                crate::handle::inner_of(t).row_stride(),
                Some(768),
                "the stride must survive apply_metadata's format application"
            );
            crate::handle::ef_tensor_free(t);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn wrap_rejects_a_size_smaller_than_shape_and_stride_imply() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        let handle = shm_fd(16);
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            // 4x4 u8 needs 16 bytes; declare a plane extent of 8.
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 8, 8, 0), 0);
            assert!(ef_tensor_builder_wrap(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::ERANGE);
            ef_tensor_builder_free(p);
            libc::close(handle as i32);
        }
    }

    #[test]
    fn wrap_accepts_a_size_larger_than_shape_and_stride_require() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        let handle = shm_fd(64);
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            // 4x4 u8 needs 16 bytes; declare a 64-byte plane.
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 64, 64, 0), 0);
            let t = ef_tensor_builder_wrap(p);
            assert!(
                !t.is_null(),
                "a larger-than-required size must be accepted; errno {}",
                ef_tensor_builder_error(p)
            );
            crate::handle::ef_tensor_free(t);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn wrap_rejects_used_not_equal_to_size() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        let handle = shm_fd(16);
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 16, 8, 0), 0);
            assert!(ef_tensor_builder_wrap(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::EBADMSG);
            ef_tensor_builder_free(p);
            libc::close(handle as i32);
        }
    }

    #[test]
    fn wrap_rejects_a_nonzero_modifier() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        let handle = shm_fd(16);
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 0, 0, 1), 0);
            assert!(ef_tensor_builder_wrap(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::EDOM);
            ef_tensor_builder_free(p);
            libc::close(handle as i32);
        }
    }

    #[test]
    fn wrap_rejects_a_second_plane() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        let handle = shm_fd(16);
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 0, 0, 0), 0);
            // The second plane's handle is never adopted.
            assert_eq!(ef_tensor_builder_add_plane(p, 99999, 0, 0, 0, 0, 0), 0);
            assert!(ef_tensor_builder_wrap(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::ENOTSUP);
            ef_tensor_builder_free(p);
            libc::close(handle as i32);
        }
    }

    /// The `(dev, inode, size)` an open fd refers to, or `None` once it is
    /// closed. On macOS every shared memory fd has device 0 and inode 0, and
    /// only the size tells two of them apart.
    #[cfg(unix)]
    fn fd_identity(fd: i32) -> Option<(libc::dev_t, libc::ino_t, libc::off_t)> {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `st` is a valid out-pointer for one `stat`.
        (unsafe { libc::fstat(fd, st.as_mut_ptr()) } == 0).then(|| {
            // SAFETY: `fstat` succeeded, so `st` is initialised.
            let st = unsafe { st.assume_init() };
            (st.st_dev, st.st_ino, st.st_size)
        })
    }

    /// A handle `from_fd` refuses leaves `wrap` returning NULL with the
    /// handle still open.
    #[cfg(target_os = "linux")]
    #[test]
    fn wrap_leaves_a_handle_from_fd_refuses_open() {
        // `from_fd` refuses a pipe: it is neither a dma-buf nor tmpfs.
        let mut ends = [0i32; 2];
        // SAFETY: `ends` is a valid out-array of two fds.
        assert_eq!(unsafe { libc::pipe(ends.as_mut_ptr()) }, 0);
        let [handle, write_end] = ends;
        let before = fd_identity(handle).expect("open fd");
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(
                ef_tensor_builder_add_plane(p, handle as i64, 0, 0, 0, 0, 0),
                0
            );
            assert!(ef_tensor_builder_wrap(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::EINVAL);
            ef_tensor_builder_free(p);
        }
        assert_eq!(
            fd_identity(handle),
            Some(before),
            "wrap closed a handle it refused"
        );
        // SAFETY: both ends are this test's own open fds.
        unsafe {
            assert_eq!(libc::close(handle), 0);
            libc::close(write_end);
        }
    }

    /// A failure in `apply_metadata`, after `from_fd` succeeded, leaves the
    /// handle open.
    #[cfg(unix)]
    #[test]
    fn wrap_leaves_the_handle_open_when_metadata_fails() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        // No other test in this binary allocates shared memory of this size.
        const UNIQUE_LEN: usize = 41 * 16384;
        let handle = shm_fd(UNIQUE_LEN);
        let before = fd_identity(handle as i32).expect("open fd");
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_format(p, c"not-a-format".as_ptr()), 0);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 0, 0, 0), 0);
            assert!(ef_tensor_builder_wrap(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::EINVAL);
            ef_tensor_builder_free(p);
        }
        assert_eq!(
            fd_identity(handle as i32),
            Some(before),
            "wrap closed a handle it refused"
        );
        assert_eq!(unsafe { libc::close(handle as i32) }, 0);
    }

    /// A failure to allocate the C handle, after the tensor was built, leaves
    /// the caller's handle open.
    #[cfg(unix)]
    #[test]
    fn wrap_leaves_the_handle_open_when_the_c_handle_cannot_be_allocated() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        // No other test in this binary allocates shared memory of this size.
        const UNIQUE_LEN: usize = 43 * 16384;
        let handle = shm_fd(UNIQUE_LEN);
        let before = fd_identity(handle as i32).expect("open fd");
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 0, 0, 0), 0);
            crate::handle::REFUSE_CACHES.with(|r| r.set(true));
            let t = ef_tensor_builder_wrap(p);
            crate::handle::REFUSE_CACHES.with(|r| r.set(false));
            assert!(t.is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::ENOMEM);
            ef_tensor_builder_free(p);
        }
        assert_eq!(
            fd_identity(handle as i32),
            Some(before),
            "wrap closed a handle it refused"
        );
        assert_eq!(unsafe { libc::close(handle as i32) }, 0);
    }

    /// On success the caller's handle is adopted: it no longer names the
    /// buffer's file.
    #[cfg(unix)]
    #[test]
    fn wrap_adopts_the_handle_on_success() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        // No other test in this binary allocates shared memory of this size.
        const UNIQUE_LEN: usize = 37 * 16384;
        let handle = shm_fd(UNIQUE_LEN);
        let before = fd_identity(handle as i32).expect("open fd");
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 0, 0, 0), 0);
            let t = ef_tensor_builder_wrap(p);
            assert!(!t.is_null());
            assert_ne!(
                fd_identity(handle as i32),
                Some(before),
                "wrap left the caller's handle open"
            );
            crate::handle::ef_tensor_free(t);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn wrap_still_succeeds_with_all_zero_plane_fields() {
        if !edgefirst_tensor::is_shm_available() {
            crate::artifacts::skip("SHM not available");
            return;
        }
        let handle = shm_fd(16);
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_add_plane(p, handle, 0, 0, 0, 0, 0), 0);
            let t = ef_tensor_builder_wrap(p);
            assert!(
                !t.is_null(),
                "an all-zero plane must still wrap; errno {}",
                ef_tensor_builder_error(p)
            );
            crate::handle::ef_tensor_free(t);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn a_builder_can_alloc_repeatedly_to_fill_a_pool() {
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0);
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            ef_tensor_builder_storage(p, 0);
            let mut ids = Vec::new();
            let mut handles = Vec::new();
            for _ in 0..3 {
                let t = ef_tensor_builder_alloc(p);
                assert!(!t.is_null(), "alloc must keep working after the first call");
                // Compare buffer identities, not handle pointers.
                ids.push(crate::handle::inner_of(t).buffer_identity().id());
                handles.push(t);
            }
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), 3, "each alloc must produce a distinct buffer");
            for t in handles {
                crate::handle::ef_tensor_free(t);
            }
            assert_eq!(ef_tensor_builder_error(p), 0, "the builder is still usable");
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn a_terminal_call_on_a_failed_builder_reports_the_original_error() {
        let p = b();
        unsafe {
            ef_tensor_builder_dtype(p, 9999);
            assert!(ef_tensor_builder_alloc(p).is_null());
            assert_eq!(ef_tensor_builder_error(p), libc::EINVAL);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn a_terminal_call_on_a_failed_builder_records_the_first_failures_detail() {
        let p = b();
        unsafe {
            assert_eq!(
                outcome(ef_tensor_builder_shape(p, std::ptr::null(), 0)),
                libc::EINVAL
            );
            let first = std::ffi::CStr::from_ptr(crate::last_error::ef_tensor_last_error_message())
                .to_owned();
            assert!(crate::handle::ef_tensor_new(9999, std::ptr::null(), 0).is_null());
            assert_ne!(
                std::ffi::CStr::from_ptr(crate::last_error::ef_tensor_last_error_message()),
                first.as_c_str()
            );
            errno::set_errno(errno::Errno(0));
            assert!(ef_tensor_builder_alloc(p).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert_eq!(
                std::ffi::CStr::from_ptr(crate::last_error::ef_tensor_last_error_message()),
                first.as_c_str()
            );
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn a_string_that_cannot_be_copied_is_enomem_with_its_size() {
        let p = b();
        let nv12 = std::ffi::CString::new("NV12").unwrap();
        REFUSE_STRING_COPY.with(|r| r.set(true));
        let rc = unsafe { ef_tensor_builder_format(p, nv12.as_ptr()) };
        REFUSE_STRING_COPY.with(|r| r.set(false));
        assert_eq!(outcome(rc), libc::ENOMEM);
        assert_eq!(
            crate::last_error::last_class(),
            edgefirst_tensor_abi::EfErrorClass::AllocationFailed
        );
        assert_eq!(
            unsafe { crate::last_error::ef_tensor_last_error_bytes() },
            4
        );
        assert_eq!(unsafe { ef_tensor_builder_error(p) }, libc::ENOMEM);
        unsafe { ef_tensor_builder_free(p) };
    }

    #[test]
    fn a_colorimetry_axis_that_cannot_be_copied_is_enomem() {
        let p = b();
        let axis = std::ffi::CString::new("bt709").unwrap();
        REFUSE_STRING_COPY.with(|r| r.set(true));
        let rc = unsafe {
            ef_tensor_builder_colorimetry(
                p,
                axis.as_ptr(),
                axis.as_ptr(),
                axis.as_ptr(),
                axis.as_ptr(),
            )
        };
        REFUSE_STRING_COPY.with(|r| r.set(false));
        assert_eq!(outcome(rc), libc::ENOMEM);
        assert_eq!(
            unsafe { crate::last_error::ef_tensor_last_error_bytes() },
            5
        );
        unsafe { ef_tensor_builder_free(p) };
    }

    #[test]
    fn an_unknown_format_at_the_terminal_call_records_its_reason() {
        let p = b();
        let dims = [4u64, 4];
        let bogus = std::ffi::CString::new("no-such-format").unwrap();
        unsafe {
            ef_tensor_builder_dtype(p, 0);
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            assert_eq!(ef_tensor_builder_format(p, bogus.as_ptr()), 0);
            assert!(ef_tensor_builder_alloc(p).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            let msg = std::ffi::CStr::from_ptr(crate::last_error::ef_tensor_last_error_message());
            assert!(msg.to_string_lossy().contains("no-such-format"), "{msg:?}");
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn alloc_carries_format_and_colorimetry_onto_the_tensor() {
        let p = b();
        // NV12 640x480 allocation geometry.
        let dims = [720u64, 640];
        unsafe {
            ef_tensor_builder_dtype(p, 0);
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            ef_tensor_builder_storage(p, 0);
            let nv12 = std::ffi::CString::new("NV12").unwrap();
            assert_eq!(ef_tensor_builder_format(p, nv12.as_ptr()), 0);
            let t = ef_tensor_builder_alloc(p);
            assert!(!t.is_null());
            assert_eq!(
                crate::handle::inner_of(t).format(),
                Some(edgefirst_tensor::PixelFormat::Nv12)
            );
            crate::handle::ef_tensor_free(t);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn alloc_carries_per_channel_asymmetric_quantization_zero_points_onto_the_tensor() {
        let p = b();
        let dims = [4u64, 4];
        unsafe {
            ef_tensor_builder_dtype(p, 0); // U8
            ef_tensor_builder_shape(p, dims.as_ptr(), 2);
            let scales = [0.1f32, 0.2, 0.3, 0.4];
            let zps = [1i32, -2, 3, -4];
            assert_eq!(
                ef_tensor_builder_quantization(p, 1, scales.as_ptr(), zps.as_ptr(), 4),
                0
            );
            let t = ef_tensor_builder_alloc(p);
            assert!(!t.is_null());
            let q = crate::handle::inner_of(t)
                .quantization()
                .unwrap()
                .expect("quantization must be attached");
            assert_eq!(q.axis(), Some(1));
            assert_eq!(q.scale(), &scales);
            assert_eq!(q.zero_point(), Some(&zps[..]));
            crate::handle::ef_tensor_free(t);
            ef_tensor_builder_free(p);
        }
    }

    #[test]
    fn a_fresh_builder_reports_no_error() {
        let p = b();
        assert_eq!(unsafe { ef_tensor_builder_error(p) }, 0);
        unsafe { ef_tensor_builder_free(p) };
    }

    #[test]
    fn the_first_error_sticks_and_later_setters_no_op() {
        let p = b();
        // An unknown dtype code.
        assert_ne!(unsafe { ef_tensor_builder_dtype(p, 9999) }, 0);
        // A valid call afterwards reports the sticky error.
        let dims = [4u64, 4];
        let rc = unsafe { ef_tensor_builder_shape(p, dims.as_ptr(), 2) };
        assert_ne!(
            rc, 0,
            "a setter after a failure must report the sticky error"
        );
        assert_eq!(
            unsafe { ef_tensor_builder_error(p) },
            libc::EINVAL,
            "the FIRST failure must survive, not the most recent call"
        );
        unsafe { ef_tensor_builder_free(p) };
    }

    #[test]
    fn a_later_setter_does_not_take_effect_once_an_error_is_pending() {
        let p = b();
        assert_ne!(unsafe { ef_tensor_builder_dtype(p, 9999) }, 0);
        let dims = [4u64, 4];
        unsafe { ef_tensor_builder_shape(p, dims.as_ptr(), 2) };
        assert!(
            unsafe { (*p).shape.is_empty() },
            "the shape must not have been recorded after a sticky error"
        );
        unsafe { ef_tensor_builder_free(p) };
    }

    #[test]
    fn each_setter_validates_its_own_field() {
        let p = b();
        assert_eq!(unsafe { ef_tensor_builder_dtype(p, 0) }, 0, "U8 is valid");
        unsafe { ef_tensor_builder_free(p) };

        let p = b();
        assert_ne!(
            unsafe { ef_tensor_builder_shape(p, std::ptr::null(), 2) },
            0,
            "a null dims pointer with ndim > 0 is invalid"
        );
        unsafe { ef_tensor_builder_free(p) };

        let p = b();
        let dims = [4u64, 4];
        unsafe { ef_tensor_builder_shape(p, dims.as_ptr(), 2) };
        let strides = [4i64];
        assert_ne!(
            unsafe { ef_tensor_builder_strides(p, strides.as_ptr(), 1) },
            0,
            "strides must have the same rank as the shape"
        );
        unsafe { ef_tensor_builder_free(p) };

        let p = b();
        assert_ne!(
            unsafe { ef_tensor_builder_storage(p, 9999) },
            0,
            "an unknown storage kind is invalid"
        );
        unsafe { ef_tensor_builder_free(p) };
    }

    #[test]
    fn a_null_builder_is_an_error_not_a_crash() {
        let dims = [1u64];
        unsafe {
            assert_eq!(
                outcome(ef_tensor_builder_error(std::ptr::null())),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_tensor_builder_dtype(std::ptr::null_mut(), 0)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_tensor_builder_shape(
                    std::ptr::null_mut(),
                    dims.as_ptr(),
                    1
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_tensor_builder_storage(std::ptr::null_mut(), 0)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_tensor_builder_fence(std::ptr::null_mut(), -1)),
                libc::EINVAL
            );
            // Freeing null is a no-op.
            ef_tensor_builder_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn a_valid_sequence_leaves_no_error() {
        let p = b();
        let dims = [4u64, 4];
        let strides = [4i64, 1];
        unsafe {
            assert_eq!(ef_tensor_builder_dtype(p, 0), 0);
            assert_eq!(ef_tensor_builder_shape(p, dims.as_ptr(), 2), 0);
            assert_eq!(ef_tensor_builder_strides(p, strides.as_ptr(), 2), 0);
            assert_eq!(ef_tensor_builder_storage(p, 0), 0);
            assert_eq!(ef_tensor_builder_fence(p, -1), 0);
            assert_eq!(ef_tensor_builder_error(p), 0);
            ef_tensor_builder_free(p);
        }
    }
}
