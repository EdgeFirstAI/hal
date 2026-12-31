// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The image processor: its lifecycle and the tensors it allocates.

use std::ffi::{c_char, c_int, c_void, CStr};

use edgefirst_decoder_abi::EfPreprocessSpec;
use edgefirst_image::{
    ConvertOptions, Crop, Fit, FitMode, Flip, ImageProcessor, Interpolation, LetterboxPlacement,
    Normalization, NormalizationPreset, PadSpace, PreprocessSpec, Rotation,
};
use edgefirst_tensor::{
    Compression, CpuAccess, DType, ImageDesc, PixelFormat, TensorDyn, TensorMemory,
};
use edgefirst_tensor_ffi::EfTensor;
use edgefirst_tensor_ffi::{
    ef_tensor_image_desc_contiguous, ef_tensor_image_desc_get, EfCompressionRequest,
    EfImageDescView, EfTensorImageDesc,
};

use crate::last_error::{
    echo, fail, fail_or, invalid, shield_ptr, shield_status, shield_value, shield_void,
};

/// An opaque image processor.
pub struct EfImageProcessor {
    pub(crate) inner: ImageProcessor,
}

/// The processor behind `p`, or `EINVAL` for `NULL`.
///
/// # Safety
/// `p` must be `NULL` or a live processor not otherwise borrowed for `'a`.
pub(crate) unsafe fn processor_mut<'a>(
    p: *mut EfImageProcessor,
    what: &str,
) -> Result<&'a mut ImageProcessor, c_int> {
    // SAFETY: the caller's contract.
    match unsafe { p.as_mut() } {
        Some(p) => Ok(&mut p.inner),
        None => Err(invalid(&format!("{what}: the processor is NULL"))),
    }
}

/// The processor behind `p`, read-only, or `EINVAL` for `NULL`.
///
/// # Safety
/// `p` must be `NULL` or a live processor not mutably borrowed for `'a`.
pub(crate) unsafe fn processor_ref<'a>(
    p: *const EfImageProcessor,
    what: &str,
) -> Result<&'a ImageProcessor, c_int> {
    // SAFETY: the caller's contract.
    match unsafe { p.as_ref() } {
        Some(p) => Ok(&p.inner),
        None => Err(invalid(&format!("{what}: the processor is NULL"))),
    }
}

/// Box `inner` as a processor handle.
fn new_handle(inner: ImageProcessor) -> *mut EfImageProcessor {
    Box::into_raw(Box::new(EfImageProcessor { inner }))
}

/// Create a processor, probing the platform's converters.
///
/// @return a processor to free with [`ef_image_processor_free`], or `NULL`
/// with `errno` set: `ENOMEM` when an allocation fails, `ENOTSUP` when no
/// converter is available, `EIO` on any other failure or an internal error.
#[no_mangle]
pub extern "C" fn ef_image_processor_new() -> *mut EfImageProcessor {
    shield_ptr(|| {
        ImageProcessor::new()
            .map(new_handle)
            .map_err(|e| fail("ef_image_processor_new", &e))
    })
}

/// Free a processor. `NULL` is a no-op.
///
/// A failure sets `errno` to `EIO` and records `"internal error"`.
///
/// # Safety
/// `p` must be `NULL` or have come from [`ef_image_processor_new`] or
/// [`ef_image_processor_new_with_backend`], and must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_free(p: *mut EfImageProcessor) {
    shield_void(|| {
        if !p.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(p) });
        }
    });
}

/// Read a C string argument named `name`: `EINVAL` for `NULL` or invalid
/// UTF-8.
///
/// # Safety
/// `p` must be `NULL` or a NUL-terminated string that outlives `'a`.
pub(crate) unsafe fn cstr<'a>(p: *const c_char, what: &str, name: &str) -> Result<&'a str, c_int> {
    if p.is_null() {
        return Err(invalid(&format!("{what}: {name} is NULL")));
    }
    // SAFETY: the caller's contract.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| invalid(&format!("{what}: {name} is not UTF-8")))
}

/// The pixel format a wire code names: `EINVAL` for `NULL` or an unknown
/// code.
///
/// # Safety
/// `p` must be `NULL` or a NUL-terminated string.
pub(crate) unsafe fn pixel_format_arg(p: *const c_char, what: &str) -> Result<PixelFormat, c_int> {
    // SAFETY: the caller's contract.
    let s = unsafe { cstr(p, what, "format") }?;
    PixelFormat::from_str_code(s)
        .ok_or_else(|| invalid(&format!("{what}: unknown format {:?}", echo(s))))
}

/// The dtype a code names: `EINVAL` for an unknown code.
pub(crate) fn dtype_arg(code: u32, what: &str) -> Result<DType, c_int> {
    DType::from_code(code).ok_or_else(|| invalid(&format!("{what}: unknown dtype {code}")))
}

/// The CPU access a code names: `EINVAL` for an unknown code.
pub(crate) fn access_arg(code: u32, what: &str) -> Result<CpuAccess, c_int> {
    cpu_access_from_code(code).ok_or_else(|| invalid(&format!("{what}: unknown access {code}")))
}

/// Allocate an image, returning a tensor.
///
/// `format` is the wire descriptor (`"NV12"`, `"rgb8"`) that
/// `ef_tensor_builder_format` takes. `dtype` and `access` are the shared
/// integer codes.
///
/// `storage` selects the backing; `EF_STORAGE_KIND_PBO` allocates a PBO. The
/// result is an `ef_tensor`: read it with `ef_tensor_shape`, release it with
/// `ef_tensor_free`.
///
/// The returned tensor's `ef_tensor_cpu_access` may be wider than `access`:
/// what this processor's own convert may do to it as a destination on the
/// CPU is added, `EF_CPU_ACCESS_WRITE` when it may fill the whole image and
/// `EF_CPU_ACCESS_READ_WRITE` for passes that read back or write part of it
/// (`EF_DTYPE_I8`, a CPU `bgra8` swizzle, a G2D `rgb8` letterbox border). A
/// PBO image is always `EF_CPU_ACCESS_READ_WRITE`. Nothing is added for use
/// as a convert source or for a CPU mask draw; declare those yourself.
///
/// `EF_CPU_ACCESS_NONE` and `EF_CPU_ACCESS_WRITE` DMA-BUF images come from
/// the uncached CMA heap where available (see `ef_cpu_access`). A display
/// canvas the GPU renders and a compositor shows, and an overlay the CPU
/// writes whole, are both such images:
///
/// ```c
/// ef_image_processor *p = ef_image_processor_new();
/// ef_tensor *frame = ef_image_processor_create_image(
///     p, 1920, 1080, "rgba8", EF_DTYPE_U8, EF_STORAGE_KIND_DMA_BUF, EF_CPU_ACCESS_NONE);
/// ef_tensor *canvas = ef_image_processor_create_image(
///     p, 1920, 1080, "rgba8", EF_DTYPE_U8, EF_STORAGE_KIND_DMA_BUF, EF_CPU_ACCESS_NONE);
///
/// const uint8_t colors[1][4] = {{255, 96, 0, 160}}; // translucent boxes
/// ef_image_processor_set_class_colors(p, colors, 1);
/// ef_image_processor_set_box_line_width(p, 2);
///
/// ef_image_processor_convert(p, camera, frame, NULL);
/// ef_image_processor_draw_decoded_masks(p, canvas, boxes, n_boxes, NULL, 0, frame,
///                                       1.0f, NULL, 0);
///
/// // Hand the canvas to the compositor (Wayland linux-dmabuf).
/// int fd = ef_tensor_clone_fd(canvas);
/// int64_t stride = ef_tensor_row_stride(canvas);
///
/// // A label strip the CPU renders: written whole, never read back.
/// ef_tensor *overlay = ef_image_processor_create_image(
///     p, 640, 64, "rgba8", EF_DTYPE_U8, EF_STORAGE_KIND_DMA_BUF, EF_CPU_ACCESS_WRITE);
/// struct ef_tensor_view v;
/// ef_tensor_map(overlay, EF_CPU_ACCESS_WRITE, &v); // EF_CPU_ACCESS_READ fails: EACCES
/// ```
///
/// @return a tensor the caller owns, or `NULL` with `errno` set: `EINVAL`
/// for a `NULL` processor, a zero size, or a `NULL` or unknown `format`,
/// `dtype` or `access`; `ENOMEM` when an allocation fails; `ENOTSUP` for an
/// image this platform cannot allocate; `EIO` on any other failure or an
/// internal error.
///
/// # Safety
/// `p` must be `NULL` or a live processor; `format` must be `NULL` or a
/// NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_create_image(
    p: *mut EfImageProcessor,
    width: usize,
    height: usize,
    format: *const c_char,
    dtype: u32,
    storage: u32,
    access: u32,
) -> *mut EfTensor {
    const WHAT: &str = "ef_image_processor_create_image";
    shield_ptr(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        if width == 0 || height == 0 {
            return Err(invalid(&format!("{WHAT}: zero size {width}x{height}")));
        }
        // SAFETY: the caller's contract.
        let fmt = unsafe { pixel_format_arg(format, WHAT) }?;
        let dt = dtype_arg(dtype, WHAT)?;
        let acc = access_arg(access, WHAT)?;
        // `None` lets the allocator choose the storage.
        let mem = TensorMemory::from_code(storage);
        proc.create_image(width, height, fmt, dt, mem, acc)
            .map(TensorDyn::into_raw)
            .map_err(|e| fail(WHAT, &e))
    })
}

/// Rebuild an `ImageDesc` from the scalar view `ef_tensor_image_desc_get`
/// fills. `None` for an unrecognized code.
fn image_desc_from_view(v: &EfImageDescView) -> Option<ImageDesc> {
    let fmt = PixelFormat::from_code(v.format)?;
    let dt = DType::from_code(v.dtype)?;
    let access = cpu_access_from_code(v.access)?;
    let mut desc = ImageDesc::new(v.width as usize, v.height as usize, fmt, dt).with_access(access);
    if v.has_memory != 0 {
        desc = desc.with_memory(Some(TensorMemory::from_code(v.memory)?));
    }
    if v.has_compression != 0 {
        // Refuses a compression request other than `Any`.
        if v.compression != EfCompressionRequest::Any as u32 {
            return None;
        }
        desc = desc.with_compression(Compression::Any);
    }
    Some(desc)
}

/// Allocate the image an `ef_tensor_image_desc` request describes.
///
/// The request is not consumed and may be reused.
///
/// The declared access is widened as for `ef_image_processor_create_image`,
/// except for a compression request, which keeps `EF_CPU_ACCESS_NONE`.
///
/// @return a tensor the caller owns, or `NULL` with `errno` set: `EINVAL`
/// for a `NULL` argument, an unrecognized code in the request, or a
/// compression request other than `EF_COMPRESSION_REQUEST_ANY`; the codes
/// [`ef_image_processor_create_image`] sets otherwise.
///
/// # Safety
/// `p` and `d` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_create_image_desc(
    p: *mut EfImageProcessor,
    d: *const EfTensorImageDesc,
) -> *mut EfTensor {
    const WHAT: &str = "ef_image_processor_create_image_desc";
    shield_ptr(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        if d.is_null() {
            return Err(invalid(&format!("{WHAT}: the request is NULL")));
        }
        let mut view = EfImageDescView::default();
        // SAFETY: `d` is live per the caller's contract; `view` is writable.
        if unsafe { ef_tensor_image_desc_get(d, &mut view) } != 0 {
            let code = errno::errno().0;
            crate::last_error::set_last_error(&format!(
                "{WHAT}: the request could not be read (errno {code})"
            ));
            return Err(code);
        }
        let Some(mut desc) = image_desc_from_view(&view) else {
            return Err(invalid(&format!(
                "{WHAT}: the request holds an unrecognized code"
            )));
        };
        // SAFETY: `d` is live per the caller's contract.
        if unsafe { ef_tensor_image_desc_contiguous(d) } == 1 {
            desc = desc.with_contiguous(true);
        }
        proc.create_image_desc(&desc)
            .map(TensorDyn::into_raw)
            .map_err(|e| fail(WHAT, &e))
    })
}

/// Map a `CpuAccess` code, `None` (0) included.
pub(crate) fn cpu_access_from_code(code: u32) -> Option<CpuAccess> {
    CpuAccess::from_code(code)
}

/// Borrow the `TensorDyn` behind a handle without taking ownership of it.
/// `EINVAL` for `NULL`, recorded as `what` naming `name`.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
pub(crate) unsafe fn with_tensor<R>(
    t: *const EfTensor,
    what: &str,
    name: &str,
    f: impl FnOnce(&TensorDyn) -> R,
) -> Result<R, c_int> {
    if t.is_null() {
        return Err(invalid(&format!("{what}: {name} is NULL")));
    }
    // SAFETY: the caller's contract; `t` is non-null.
    Ok(unsafe { TensorDyn::with_raw(t as *mut EfTensor, |td| f(td)) })
}

/// Borrow the `TensorDyn` behind a destination handle for mutation. `EINVAL`
/// for `NULL`, recorded as `what` naming `name`.
///
/// # Safety
/// `t` must be `NULL` or a live handle from an EdgeFirst library.
pub(crate) unsafe fn with_tensor_mut<R>(
    t: *mut EfTensor,
    what: &str,
    name: &str,
    f: impl FnOnce(&mut TensorDyn) -> R,
) -> Result<R, c_int> {
    if t.is_null() {
        return Err(invalid(&format!("{what}: {name} is NULL")));
    }
    // SAFETY: the caller's contract; `t` is non-null.
    Ok(unsafe { TensorDyn::with_raw(t, f) })
}

/// Run `f` on the processor, `src` and `dst`, recording a failure as `what`.
///
/// # Safety
/// `p`, `src` and `dst` must be `NULL` or live.
pub(crate) unsafe fn with_src_dst<R>(
    what: &str,
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    f: impl FnOnce(&mut ImageProcessor, &TensorDyn, &mut TensorDyn) -> edgefirst_image::Result<R>,
) -> Result<R, c_int> {
    // SAFETY: the caller's contract.
    unsafe {
        let proc = processor_mut(p, what)?;
        with_tensor(src, what, "src", |s| {
            with_tensor_mut(dst, what, "dst", |d| f(proc, s, d))
        })??
        .map_err(|e| fail(what, &e))
    }
}

/// Options for a convert, built with the `ef_convert_options_*` setters.
/// `NULL` anywhere one is accepted means the defaults: the whole source,
/// stretched, no rotation or flip, and float outputs mapped as `x / 255`.
pub struct EfConvertOptions {
    inner: ConvertOptions,
}

/// The options to use for a convert: `o`'s, or the defaults for `NULL`.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
pub(crate) unsafe fn options_from(o: *const EfConvertOptions) -> Option<ConvertOptions> {
    // SAFETY: the caller's contract.
    unsafe { o.as_ref() }.map(|o| o.inner)
}

/// Apply `f` to a live options handle, guarded. `EINVAL` for `NULL` or when
/// `f` returns `None`; the options are unchanged on failure.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
unsafe fn update(
    o: *mut EfConvertOptions,
    what: &str,
    f: impl FnOnce(ConvertOptions) -> Option<ConvertOptions>,
) -> c_int {
    shield_status(|| {
        // SAFETY: the caller's contract.
        let Some(o) = (unsafe { o.as_mut() }) else {
            return Err(invalid(&format!("{what}: the options are NULL")));
        };
        let next = f(o.inner).ok_or_else(|| invalid(&format!("{what}: invalid value")))?;
        o.inner = next;
        Ok(())
    })
}

/// New default convert options. Free with [`ef_convert_options_free`].
///
/// @return the options, or `NULL` with `errno` `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_convert_options_new() -> *mut EfConvertOptions {
    shield_ptr(|| {
        Ok(Box::into_raw(Box::new(EfConvertOptions {
            inner: ConvertOptions::new(),
        })))
    })
}

/// Free options from [`ef_convert_options_new`] or
/// [`ef_convert_options_from_spec`]. `NULL` is a no-op.
///
/// A failure sets `errno` to `EIO` and records `"internal error"`.
///
/// # Safety
/// `o` must be `NULL` or a live handle, not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_free(o: *mut EfConvertOptions) {
    shield_void(|| {
        if !o.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(o) });
        }
    });
}

/// Rotate the output: an `EF_ROTATION_*` code.
///
/// @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
/// `EIO` on an internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_rotation(
    o: *mut EfConvertOptions,
    rotation: u32,
) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_rotation", |c| {
            Some(c.rotation(Rotation::from_code(rotation)?))
        })
    }
}

/// Flip the output: an `EF_FLIP_*` code.
///
/// @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
/// `EIO` on an internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_flip(o: *mut EfConvertOptions, flip: u32) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_flip", |c| {
            Some(c.flip(Flip::from_code(flip)?))
        })
    }
}

/// Sample only this rectangle of the source, in pixels. A zero `width` or
/// `height` samples the whole source.
///
/// @return 0, or -1 with `errno` `EINVAL` for `NULL`, or `EIO` on an
/// internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_source(
    o: *mut EfConvertOptions,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> c_int {
    let region = (width != 0 && height != 0).then(|| {
        edgefirst_tensor::Region::new(x as usize, y as usize, width as usize, height as usize)
    });
    unsafe {
        update(o, "ef_convert_options_set_source", |c| {
            Some(c.source(region))
        })
    }
}

/// Letterbox: keep the source aspect ratio and pad the rest with the RGBA
/// pixel `pad`, mapped like the image. `NULL` stretches instead.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` handle, or `EIO` on an
/// internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle; `pad` `NULL` or four bytes.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_letterbox(
    o: *mut EfConvertOptions,
    pad: *const u8,
) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_letterbox", |c| {
            // SAFETY: the caller's contract.
            let pad = pad.cast::<[u8; 4]>().as_ref().copied();
            Some(match pad {
                Some(pad) => c.letterbox(pad),
                None => c.crop(Crop {
                    fit: Fit::Stretch,
                    ..c.get_crop()
                }),
            })
        })
    }
}

/// Where a letterboxed image sits: an `EF_LETTERBOX_PLACEMENT_*` code.
///
/// @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
/// `EIO` on an internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_letterbox_placement(
    o: *mut EfConvertOptions,
    placement: u32,
) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_letterbox_placement", |c| {
            Some(c.placement(LetterboxPlacement::from_code(placement)?))
        })
    }
}

/// Pad a letterbox with these four values as written to the destination
/// (after normalization; quantized for integer destinations) instead of
/// mapping the pixel pad.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` handle or `pad`, or
/// `EIO` on an internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle; `pad` must be `NULL` or four floats.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_pad_output(
    o: *mut EfConvertOptions,
    pad: *const f32,
) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_pad_output", |c| {
            // SAFETY: the caller's contract.
            let pad = pad.cast::<[f32; 4]>().as_ref().copied()?;
            Some(c.pad_output(pad))
        })
    }
}

/// Normalize with a preset: an `EF_NORMALIZATION_*` code.
///
/// @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
/// `EIO` on an internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_normalization_preset(
    o: *mut EfConvertOptions,
    preset: u32,
) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_normalization_preset", |c| {
            Some(c.normalization(NormalizationPreset::from_code(preset)?))
        })
    }
}

/// Normalize as `(x - mean) / std` on 0-255 values, `n` values each: 1 for
/// every channel or 3 for RGB.
///
/// @return 0, or -1 with `errno` `EINVAL` for `NULL`, another `n`, a
/// non-finite mean or a zero or non-finite std, or `EIO` on an internal
/// error.
///
/// # Safety
/// `o` must be `NULL` or a live handle; `mean` and `std` must be `NULL` or
/// hold `n` floats.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_normalization(
    o: *mut EfConvertOptions,
    mean: *const f32,
    std: *const f32,
    n: usize,
) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_normalization", |c| {
            if mean.is_null() || std.is_null() || !matches!(n, 1 | 3) {
                return None;
            }
            // SAFETY: the caller's contract; both checked non-null.
            let (mean, std) = (
                std::slice::from_raw_parts(mean, n),
                std::slice::from_raw_parts(std, n),
            );
            Some(c.normalization(Normalization::mean_std(mean, std).ok()?))
        })
    }
}

/// Resample with this interpolation when a convert with `o` resizes, instead
/// of the processor's (see [`ef_image_processor_set_interpolation`]): an
/// `EF_INTERPOLATION_*` code. `EF_INTERPOLATION_BICUBIC` and
/// `EF_INTERPOLATION_AREA` run as bilinear, logged once per mode. The
/// `EDGEFIRST_INTERPOLATION` environment variable, when set, overrides it.
///
/// @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`, or
/// `EIO` on an internal error.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_set_interpolation(
    o: *mut EfConvertOptions,
    mode: u32,
) -> c_int {
    unsafe {
        update(o, "ef_convert_options_set_interpolation", |c| {
            Some(c.interpolation(Interpolation::from_code(mode)?))
        })
    }
}

/// Read a caller's `ef_preprocess_spec`. `None` for `NULL` or an invalid
/// field.
///
/// # Safety
/// `spec` must be `NULL` or valid for reads.
pub(crate) unsafe fn spec_from_c(spec: *const EfPreprocessSpec) -> Option<PreprocessSpec> {
    // SAFETY: the caller's contract.
    let c = unsafe { spec.as_ref() }?;
    let mut out = PreprocessSpec::new();
    out.fit = FitMode::from_code(c.fit)?;
    out.placement = LetterboxPlacement::from_code(c.placement)?;
    out.pad_space = PadSpace::from_code(c.pad_space)?;
    out.interpolation = Interpolation::from_code(c.interpolation)?;
    out.normalization = Normalization::mean_std(&c.mean, &c.std).ok()?;
    out.pad = c.pad;
    out.size = (c.width != 0 && c.height != 0).then_some((c.width as usize, c.height as usize));
    Some(out)
}

/// Options that apply a model's preprocessing: its normalization, fit,
/// letterbox placement, pad and interpolation (bicubic and area run as
/// bilinear). `spec` usually comes from the decoder library's
/// `ef_model_config_preprocessing`.
///
/// @return options to free with [`ef_convert_options_free`], or `NULL` with
/// `errno` set: `EINVAL` for a `NULL` spec, an unknown code, a zero or
/// non-finite `std`, or a pad outside 0-255 in pixel space; `EIO` on an
/// internal error.
///
/// # Safety
/// `spec` must be `NULL` or valid for reads.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_from_spec(
    spec: *const EfPreprocessSpec,
) -> *mut EfConvertOptions {
    const WHAT: &str = "ef_convert_options_from_spec";
    shield_ptr(|| {
        // SAFETY: the caller's contract.
        let spec = unsafe { spec_from_c(spec) }
            .ok_or_else(|| invalid(&format!("{WHAT}: the spec is NULL or invalid")))?;
        let inner = ConvertOptions::from_spec(&spec).map_err(|e| fail(WHAT, &e))?;
        Ok(Box::into_raw(Box::new(EfConvertOptions { inner })))
    })
}

/// Where a convert with `o` puts the image content in a `dst_w`x`dst_h`
/// destination for a `src_w`x`src_h` source: the whole destination for a
/// stretch, the letterbox rectangle otherwise, the same pixels the convert
/// paints. Pass `normalized_out` to `ef_semantic_options_set_content_region`
/// or the draw functions' `content_region`.
///
/// `pixels_out` (`NULL` to skip) receives `[x, y, width, height]` in
/// destination pixels; `normalized_out` (`NULL` to skip) receives
/// `[xmin, ymin, xmax, ymax]` normalized by the destination size.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` handle, a zero
/// size, or a source crop outside the source; `EIO` on an internal error.
///
/// # Safety
/// `o` must be `NULL` or live; `pixels_out` and `normalized_out` `NULL` or
/// four writable elements.
#[no_mangle]
pub unsafe extern "C" fn ef_convert_options_content_region(
    o: *const EfConvertOptions,
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    pixels_out: *mut u32,
    normalized_out: *mut f32,
) -> c_int {
    const WHAT: &str = "ef_convert_options_content_region";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let Some(o) = (unsafe { o.as_ref() }) else {
            return Err(invalid(&format!("{WHAT}: the options are NULL")));
        };
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(invalid(&format!("{WHAT}: a size is zero")));
        }
        let region = o
            .inner
            .content_region(src_w, src_h, dst_w, dst_h)
            .map_err(|e| fail(WHAT, &e))?;
        let r = region.pixels;
        let pixels = [r.x, r.y, r.width, r.height].map(|v| u32::try_from(v).unwrap_or(u32::MAX));
        // SAFETY: the caller's contract: four writable elements when non-null.
        unsafe {
            if let Some(px) = pixels_out.cast::<[u32; 4]>().as_mut() {
                *px = pixels;
            }
            if let Some(n) = normalized_out.cast::<[f32; 4]>().as_mut() {
                *n = region.normalized;
            }
        }
        Ok(())
    })
}

/// The errno for a failed image operation: `EACCES` for a tensor whose
/// declared CPU access does not cover the work, `ENOMEM` for an allocation
/// failure, `EINVAL` for arguments that cannot apply, `ENOTSUP` for work no
/// backend supports, `EIO` otherwise.
pub(crate) fn image_errno(e: &edgefirst_image::Error) -> c_int {
    use edgefirst_image::Error as E;
    use edgefirst_tensor::Error as T;
    if e.cpu_access_denied().is_some() {
        return libc::EACCES;
    }
    match e {
        E::AllocationFailed { .. } | E::Tensor(T::AllocationFailed { .. }) => libc::ENOMEM,
        E::InvalidOptions(_)
        | E::CropInvalid(_)
        | E::InvalidShape(_)
        | E::NotAnImage
        | E::AliasedBuffers(_)
        | E::Tensor(
            T::InvalidArgument(_) | T::InvalidSize(_) | T::InvalidShape(_) | T::ShapeMismatch(_),
        ) => libc::EINVAL,
        E::UnsupportedFormat(_)
        | E::NotSupported(_)
        | E::NotImplemented(_)
        | E::NoConverter
        | E::ForcedBackendUnavailable(_)
        | E::Tensor(T::NotImplemented(_)) => libc::ENOTSUP,
        E::Io(io) => match io.raw_os_error() {
            Some(code) if code > 0 => code,
            _ => libc::EIO,
        },
        _ => libc::EIO,
    }
}

/// Convert `src` into `dst`, scaling, converting colour and rotating as needed.
///
/// `src` and `dst` may come from any EdgeFirst library. `options` may be
/// `NULL` for the defaults.
///
/// The processor keeps the intermediate buffers its converts need and
/// reuses them; `ef_image_processor_release_buffers` frees them. With the
/// OpenGL backend, a processor that has converted to more than four
/// destination sizes through its intermediate textures (packed RGB and NV12
/// destinations, and the two-pass routes to planar, grey and float
/// destinations) since that release can take longer to convert a destination
/// that shares a larger intermediate texture.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument,
/// options that cannot apply to `dst` (such as a normalization on an
/// integer destination without quantization), an invalid crop or shape, or
/// a tensor with no pixel format; `ENOTSUP` when no backend supports the
/// conversion; `EACCES` when a tensor's declared `ef_cpu_access` does not
/// cover the CPU pass, including when GL/G2D declined the convert and the
/// CPU fallback was refused; `ENOMEM` when an allocation fails; otherwise
/// `EIO` or the backend's errno.
///
/// # Safety
/// `p`, `src` and `dst` must be `NULL` or live handles; `options` `NULL` or
/// live.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_convert(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    options: *const EfConvertOptions,
) -> c_int {
    use edgefirst_image::ImageProcessorTrait as _;
    shield_status(|| unsafe {
        with_src_dst("ef_image_processor_convert", p, src, dst, |proc, s, d| {
            proc.convert(s, d, options_from(options))
        })
    })
}

/// Like [`ef_image_processor_convert`], but does not wait for the GPU.
///
/// @return 0, or -1 with the `errno` values [`ef_image_processor_convert`]
/// sets.
///
/// # Safety
/// `p`, `src` and `dst` must be `NULL` or live handles; `options` `NULL` or
/// live.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_convert_deferred(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    options: *const EfConvertOptions,
) -> c_int {
    use edgefirst_image::ImageProcessorTrait as _;
    shield_status(|| unsafe {
        with_src_dst(
            "ef_image_processor_convert_deferred",
            p,
            src,
            dst,
            |proc, s, d| proc.convert_deferred(s, d, options_from(options)),
        )
    })
}

/// DMA-BUF row pitch alignment the GL backend requires, in bytes.
///
/// @return the alignment, or 0 with `errno` `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_gpu_dma_buf_pitch_alignment_bytes() -> usize {
    shield_value(0, || Ok(edgefirst_image::GPU_DMA_BUF_PITCH_ALIGNMENT_BYTES))
}

/// Round `width` up so `width * bpp` meets the GPU pitch alignment. A zero
/// `width` or `bpp` returns `width`.
///
/// @return the aligned width, or 0 with `errno` `EIO` on an internal error.
/// A zero `width` also returns 0: set `errno` to 0 before the call to tell
/// the two apart.
#[no_mangle]
pub extern "C" fn ef_align_width_for_gpu_pitch(width: usize, bpp: usize) -> usize {
    shield_value(0, || {
        Ok(edgefirst_image::align_width_for_gpu_pitch(width, bpp))
    })
}

/// Align `width` for `format` (`"NV12"`, `"rgba8"`, …) and `dtype`. A
/// format with no primary plane returns `width`.
///
/// @return the aligned width, or 0 with `errno` set: `EINVAL` for a `NULL`
/// or unknown `format` or an unknown `dtype`, `EIO` on an internal error. A
/// zero `width` returns 0 and leaves `errno` unchanged: set `errno` to 0
/// before the call to tell the two apart.
///
/// # Safety
/// `format` must be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_align_width_for_pixel_format(
    width: usize,
    format: *const c_char,
    dtype: u32,
) -> usize {
    const WHAT: &str = "ef_align_width_for_pixel_format";
    shield_value(0, || {
        // SAFETY: the caller's contract.
        let fmt = unsafe { pixel_format_arg(format, WHAT) }?;
        let dt = dtype_arg(dtype, WHAT)?;
        Ok(match edgefirst_image::primary_plane_bpp(fmt, dt.size()) {
            Some(bpp) => edgefirst_image::align_width_for_gpu_pitch(width, bpp),
            None => width,
        })
    })
}

/// Create a processor forced to one backend.
///
/// `backend` is an `EF_COMPUTE_BACKEND_*` code. A forced backend disables the
/// fallback chain: the call fails when the backend is unavailable.
///
/// @return a processor to free with [`ef_image_processor_free`], or `NULL`
/// with `errno` set: `EINVAL` for an unknown code, `ENOTSUP` when the
/// backend is unavailable here, `ENOMEM` when an allocation fails, `EIO` on
/// any other failure or an internal error.
#[no_mangle]
pub extern "C" fn ef_image_processor_new_with_backend(backend: u32) -> *mut EfImageProcessor {
    const WHAT: &str = "ef_image_processor_new_with_backend";
    shield_ptr(|| {
        let b = edgefirst_image::ComputeBackend::from_code(backend)
            .ok_or_else(|| invalid(&format!("{WHAT}: unknown backend {backend}")))?;
        #[allow(clippy::needless_update)]
        let config = edgefirst_image::ImageProcessorConfig {
            backend: b,
            ..Default::default()
        };
        ImageProcessor::with_config(config)
            .map(new_handle)
            .map_err(|e| fail(WHAT, &e))
    })
}

/// Set the RGBA palette used when drawing class masks and boxes.
///
/// The palette is copied; the caller may free its array after the call.
///
/// The alpha byte sets the coverage of both the mask fill and the box
/// outline: each is blended over `dst` with `alpha / 255` scaled by the
/// draw's `opacity`, so `255` draws opaque boxes and lower values translucent
/// ones. The destination's alpha channel is left as the base layer set it.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument, zero
/// colours, or a palette a backend refuses; `EIO` on an internal error.
///
/// # Safety
/// `p` must be `NULL` or a live processor; `colors` must be `NULL` or point
/// to `count` RGBA quads.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_set_class_colors(
    p: *mut EfImageProcessor,
    colors: *const [u8; 4],
    count: usize,
) -> c_int {
    const WHAT: &str = "ef_image_processor_set_class_colors";
    use edgefirst_image::ImageProcessorTrait as _;
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        if colors.is_null() || count == 0 {
            return Err(invalid(&format!("{WHAT}: no colours")));
        }
        // SAFETY: the caller's contract; `colors` is non-null.
        let slice = unsafe { std::slice::from_raw_parts(colors, count) };
        proc.set_class_colors(slice)
            .map_err(|e| fail_or(WHAT, &e, libc::EINVAL))
    })
}

/// Set the thickness, in `dst` pixels, of the box outlines drawn by
/// `ef_image_processor_draw_decoded_masks` and
/// `ef_image_processor_draw_proto_masks`.
///
/// The outline is drawn outside the box edges and clipped at the image
/// border. The default is 3. Applies to every drawing backend the processor
/// holds.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or a
/// zero `width`, `ENOTSUP` when the processor's backend does not draw (G2D),
/// `EIO` on an internal error.
///
/// # Safety
/// `p` must be `NULL` or a live processor.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_set_box_line_width(
    p: *mut EfImageProcessor,
    width: u32,
) -> c_int {
    const WHAT: &str = "ef_image_processor_set_box_line_width";
    use edgefirst_image::ImageProcessorTrait as _;
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        proc.set_box_line_width(width).map_err(|e| fail(WHAT, &e))
    })
}

/// Set how `ef_image_processor_convert` resamples when it resizes, for
/// converts whose options do not set their own
/// ([`ef_convert_options_set_interpolation`]).
///
/// `mode` is an `EF_INTERPOLATION_*` code: `EF_INTERPOLATION_BILINEAR` (the
/// default; half-pixel centres, as OpenCV `INTER_LINEAR`) or
/// `EF_INTERPOLATION_NEAREST`. `EF_INTERPOLATION_BICUBIC` and
/// `EF_INTERPOLATION_AREA` are accepted and run as bilinear, logged once per
/// mode. Applies to every backend the processor holds; the
/// `EDGEFIRST_INTERPOLATION` environment variable (`nearest` | `bilinear`),
/// read when the processor is created, overrides it.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or an
/// unknown mode, `EIO` when a backend cannot apply the mode or on an
/// internal error.
///
/// # Safety
/// `p` must be `NULL` or a live processor.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_set_interpolation(
    p: *mut EfImageProcessor,
    mode: u32,
) -> c_int {
    const WHAT: &str = "ef_image_processor_set_interpolation";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        let mode = Interpolation::from_code(mode)
            .ok_or_else(|| invalid(&format!("{WHAT}: unknown mode {mode}")))?;
        proc.set_interpolation(mode)
            .map_err(|e| fail_or(WHAT, &e, libc::EIO))
    })
}

/// Set how `ef_image_processor_convert` trades accuracy for speed.
///
/// `mode` is an `EF_CONVERT_MODE_*` code. Under `EF_CONVERT_MODE_ACCURATE`
/// (the default) a convert takes only routes the library classes as
/// accurate. Under `EF_CONVERT_MODE_FAST` it may also take a faster route
/// whose output differs from the accurate route's by at most six 8-bit
/// levels per channel. Which routes sit behind the fast mode depends on the
/// backend and the GPU. At present there is one: the OpenGL backend on a
/// Vivante GPU draws a zero-copy YUYV source that is BT.601 limited range
/// through the driver's YUV sampler when the convert downscales under
/// bilinear interpolation.
///
/// The `EDGEFIRST_CONVERT_MODE` environment variable (`accurate` | `fast`,
/// in any case), read when the processor is created, takes precedence: when
/// it names a mode, this call keeps that mode. A processor without OpenGL
/// ignores the call.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or an
/// unknown mode, `EIO` when a backend cannot apply the mode or on an
/// internal error.
///
/// # Safety
/// `p` must be `NULL` or a live processor.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_set_convert_mode(
    p: *mut EfImageProcessor,
    mode: u32,
) -> c_int {
    const WHAT: &str = "ef_image_processor_set_convert_mode";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        let mode = edgefirst_image::ConvertMode::from_code(mode)
            .ok_or_else(|| invalid(&format!("{WHAT}: unknown mode {mode}")))?;
        proc.set_convert_mode(mode)
            .map_err(|e| fail_or(WHAT, &e, libc::EIO))
    })
}

/// Get the mode `ef_image_processor_convert` runs under.
///
/// `*mode_out` receives an `EF_CONVERT_MODE_*` code: the mode the
/// `EDGEFIRST_CONVERT_MODE` environment variable names, else the last one
/// `ef_image_processor_set_convert_mode` set, else
/// `EF_CONVERT_MODE_ACCURATE`. A processor without OpenGL reports
/// `EF_CONVERT_MODE_ACCURATE`.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or a
/// `NULL` `mode_out`, `EIO` on an internal error. `*mode_out` is unchanged
/// on failure.
///
/// # Safety
/// `p` must be `NULL` or a live processor; `mode_out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_convert_mode(
    p: *const EfImageProcessor,
    mode_out: *mut u32,
) -> c_int {
    const WHAT: &str = "ef_image_processor_convert_mode";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_ref(p, WHAT) }?;
        if mode_out.is_null() {
            return Err(invalid(&format!("{WHAT}: mode_out is NULL")));
        }
        // SAFETY: the caller's contract: writable when non-null.
        unsafe { mode_out.write(proc.convert_mode().code()) };
        Ok(())
    })
}

/// Set how int8 proto textures are sampled when the OpenGL backend draws
/// quantized (int8) proto segmentation masks.
///
/// `mode` is an `EF_INT8_INTERPOLATION_*` code:
/// `EF_INT8_INTERPOLATION_NEAREST`, `EF_INT8_INTERPOLATION_BILINEAR` or
/// `EF_INT8_INTERPOLATION_TWO_PASS`. A processor starts with two-pass on
/// Broadcom V3D, PowerVR and Mali GPUs and with bilinear on every other. A
/// processor without OpenGL ignores the call.
///
/// Platforms: Linux, macOS, iOS, Android, Windows.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor or an
/// unknown mode, `ENOTSUP` off the platforms above, `EIO` when the backend
/// cannot apply the mode or on an internal error.
///
/// # Safety
/// `p` must be `NULL` or a live processor.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_set_int8_interpolation(
    p: *mut EfImageProcessor,
    mode: u32,
) -> c_int {
    const WHAT: &str = "ef_image_processor_set_int8_interpolation";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        let mode = crate::codes::EfInt8Interpolation::from_code(mode)
            .ok_or_else(|| invalid(&format!("{WHAT}: unknown mode {mode}")))?;
        #[cfg(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "android",
            target_os = "windows"
        ))]
        {
            proc.set_int8_interpolation_mode(mode.into())
                .map_err(|e| fail_or(WHAT, &e, libc::EIO))
        }
        #[cfg(not(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "android",
            target_os = "windows"
        )))]
        {
            let _ = (proc, mode);
            Err(libc::ENOTSUP)
        }
    })
}

/// Flush any queued GPU work and wait for it.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor, `EIO`
/// when the flush fails or on an internal error.
///
/// # Safety
/// `p` must be `NULL` or a live processor.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_flush(p: *mut EfImageProcessor) -> c_int {
    const WHAT: &str = "ef_image_processor_flush";
    use edgefirst_image::ImageProcessorTrait as _;
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        proc.flush().map_err(|e| fail_or(WHAT, &e, libc::EIO))
    })
}

/// Platforms: Linux, macOS, iOS, Android.
///
/// Convert, returning a sync-fence fd instead of blocking on the GPU.
///
/// `*fence_fd` receives a descriptor the caller owns and must close, or `-1`
/// when the platform has no native fence and the convert completed
/// synchronously. Linux and Android return a descriptor where the EGL
/// display has `EGL_ANDROID_native_fence_sync`; macOS and iOS return `-1`.
///
/// The fence also covers the GPU's reads of `src`: keep the source
/// unmodified, and do not hand its buffer back to its producer (a V4L2
/// capture queue, for example), until the fence signals.
///
/// `options` as for [`ef_image_processor_convert`].
///
/// @return 0, or -1 with `errno` set: the values
/// [`ef_image_processor_convert`] sets, `EINVAL` for a `NULL` `fence_fd`,
/// and `ENOTSUP` off Unix. `*fence_fd` is `-1` on failure.
///
/// # Safety
/// `p`, `src`, `dst` must be `NULL` or live handles; `fence_fd` must be
/// `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_convert_fence(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    options: *const EfConvertOptions,
    fence_fd: *mut c_int,
) -> c_int {
    const WHAT: &str = "ef_image_processor_convert_fence";
    shield_status(|| unsafe {
        if !fence_fd.is_null() {
            *fence_fd = -1;
        }
        processor_mut(p, WHAT)?;
        if fence_fd.is_null() {
            return Err(invalid(&format!("{WHAT}: fence_fd is NULL")));
        }
        #[cfg(not(unix))]
        {
            let _ = (src, dst, options);
            crate::last_error::set_last_error(&format!("{WHAT}: not supported off Unix"));
            Err(libc::ENOTSUP)
        }
        #[cfg(unix)]
        {
            let fence = with_src_dst(WHAT, p, src, dst, |proc, s, d| {
                proc.convert_with_fence(s, d, options_from(options))
            })?;
            // `None`: no native fence, the convert completed synchronously.
            if let Some(owned) = fence {
                use std::os::fd::IntoRawFd;
                *fence_fd = owned.into_raw_fd();
            }
            Ok(())
        }
    })
}

/// Platforms: Windows.
///
/// Convert, returning an event handle instead of blocking on the GPU. The
/// event is set when the destination is complete; the caller owns it and
/// closes it with `CloseHandle`. `*fence` is `NULL` when the convert
/// completed synchronously (no fence on this display).
///
/// The fence also covers the GPU's reads of `src`: keep the source
/// unmodified, and do not hand its buffer back to its producer (a V4L2
/// capture queue, for example), until the fence signals.
///
/// `options` as for [`ef_image_processor_convert`].
///
/// @return 0, or -1 with `errno` set: the values
/// [`ef_image_processor_convert`] sets, `EINVAL` for a `NULL` `fence`, and
/// `ENOTSUP` off Windows. `*fence` is `NULL` on failure.
///
/// # Safety
/// `p`, `src`, `dst` must be `NULL` or live handles; `fence` must be `NULL`
/// or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_convert_fence_handle(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    options: *const EfConvertOptions,
    fence: *mut *mut c_void,
) -> c_int {
    const WHAT: &str = "ef_image_processor_convert_fence_handle";
    shield_status(|| unsafe {
        if !fence.is_null() {
            *fence = std::ptr::null_mut();
        }
        processor_mut(p, WHAT)?;
        if fence.is_null() {
            return Err(invalid(&format!("{WHAT}: fence is NULL")));
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (src, dst, options);
            crate::last_error::set_last_error(&format!("{WHAT}: not supported off Windows"));
            Err(libc::ENOTSUP)
        }
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::IntoRawHandle;
            let event = with_src_dst(WHAT, p, src, dst, |proc, s, d| {
                proc.convert_with_fence(s, d, options_from(options))
            })?;
            // `None`: no fence on this display, the convert completed synchronously.
            if let Some(owned) = event {
                *fence = owned.into_raw_handle();
            }
            Ok(())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::last_error::outcome;

    fn processor() -> *mut EfImageProcessor {
        let p = ef_image_processor_new();
        assert!(!p.is_null(), "the platform must provide some converter");
        p
    }

    #[test]
    fn convert_accepts_two_tensors_this_library_minted() {
        let p = processor();
        let rgb = std::ffi::CString::new("rgb8").unwrap();
        let nv12 = std::ffi::CString::new("NV12").unwrap();
        unsafe {
            let src = ef_image_processor_create_image(p, 64, 48, nv12.as_ptr(), 0, 0, 3);
            let dst = ef_image_processor_create_image(p, 64, 48, rgb.as_ptr(), 0, 0, 3);
            assert!(!src.is_null() && !dst.is_null());
            let rc = ef_image_processor_convert(p, src, dst, std::ptr::null());
            assert_eq!(rc, 0, "a same-library convert must succeed");
            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn align_width_for_pixel_format_follows_its_contract() {
        let rgba = std::ffi::CString::new("rgba8").unwrap();
        let bogus = std::ffi::CString::new("bogus").unwrap();
        unsafe {
            errno::set_errno(errno::Errno(libc::EEXIST));
            assert_eq!(
                ef_align_width_for_pixel_format(100, rgba.as_ptr(), 0),
                ef_align_width_for_gpu_pitch(100, 4)
            );
            assert_eq!(ef_align_width_for_pixel_format(0, rgba.as_ptr(), 0), 0);
            assert_eq!(errno::errno().0, libc::EEXIST, "success leaves errno");
            for (format, dtype) in [
                (std::ptr::null(), 0),
                (bogus.as_ptr(), 0),
                (rgba.as_ptr(), 999),
            ] {
                errno::set_errno(errno::Errno(0));
                assert_eq!(ef_align_width_for_pixel_format(100, format, dtype), 0);
                assert_eq!(errno::errno().0, libc::EINVAL);
            }
        }
    }

    #[test]
    fn image_errors_map_to_their_errno() {
        use edgefirst_image::Error as E;
        use edgefirst_tensor::Error as T;
        let s = || String::from("x");
        let cases = [
            (E::AllocationFailed { bytes: 1 }, libc::ENOMEM),
            (E::Tensor(T::AllocationFailed { bytes: 1 }), libc::ENOMEM),
            (E::InvalidOptions(s()), libc::EINVAL),
            (E::CropInvalid(s()), libc::EINVAL),
            (E::InvalidShape(s()), libc::EINVAL),
            (E::NotAnImage, libc::EINVAL),
            (E::AliasedBuffers(s()), libc::EINVAL),
            (E::Tensor(T::InvalidArgument(s())), libc::EINVAL),
            (E::Tensor(T::InvalidSize(0)), libc::EINVAL),
            (E::Tensor(T::InvalidShape(s())), libc::EINVAL),
            (E::Tensor(T::ShapeMismatch(s())), libc::EINVAL),
            (E::UnsupportedFormat(s()), libc::ENOTSUP),
            (E::NotSupported(s()), libc::ENOTSUP),
            (E::NotImplemented(s()), libc::ENOTSUP),
            (E::NoConverter, libc::ENOTSUP),
            (E::ForcedBackendUnavailable(s()), libc::ENOTSUP),
            (E::Tensor(T::NotImplemented(s())), libc::ENOTSUP),
            (
                E::Io(std::io::Error::from_raw_os_error(libc::ENOSPC)),
                libc::ENOSPC,
            ),
            (E::Io(std::io::Error::from_raw_os_error(0)), libc::EIO),
            (E::Io(std::io::ErrorKind::Other.into()), libc::EIO),
            (E::Internal(s()), libc::EIO),
            (
                E::Tensor(T::CpuAccessDenied {
                    declared: CpuAccess::Read,
                    requested: CpuAccess::Write,
                }),
                libc::EACCES,
            ),
        ];
        for (e, code) in cases {
            assert_eq!(image_errno(&e), code, "{e:?}");
        }
    }

    #[test]
    fn an_unknown_format_is_echoed_in_at_most_64_bytes() {
        let long = std::ffi::CString::new("x".repeat(4096)).unwrap();
        errno::set_errno(errno::Errno(0));
        assert_eq!(
            unsafe { ef_align_width_for_pixel_format(64, long.as_ptr(), 0) },
            0
        );
        assert_eq!(errno::errno().0, libc::EINVAL);
        let msg = crate::last_error::last_message();
        assert!(msg.contains(&"x".repeat(64)), "{msg}");
        assert!(!msg.contains(&"x".repeat(65)), "{msg}");
    }

    #[test]
    fn an_unknown_backend_is_refused_rather_than_falling_back() {
        assert!(ef_image_processor_new_with_backend(99).is_null());
        let p = ef_image_processor_new_with_backend(0);
        assert!(!p.is_null());
        unsafe { ef_image_processor_free(p) };
    }

    #[test]
    fn box_line_width_is_validated() {
        unsafe {
            assert_eq!(
                outcome(ef_image_processor_set_box_line_width(
                    std::ptr::null_mut(),
                    3
                )),
                libc::EINVAL
            );
            let p = processor();
            assert_eq!(
                outcome(ef_image_processor_set_box_line_width(p, 0)),
                libc::EINVAL
            );
            assert_eq!(ef_image_processor_set_box_line_width(p, 5), 0);
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn class_colors_are_copied_not_borrowed() {
        let p = processor();
        unsafe {
            {
                // Freed before the palette is used.
                let colors = [[255u8, 0, 0, 255], [0, 255, 0, 255]].to_vec();
                assert_eq!(
                    ef_image_processor_set_class_colors(p, colors.as_ptr(), colors.len()),
                    0
                );
            }
            assert_eq!(
                outcome(ef_image_processor_set_class_colors(p, std::ptr::null(), 2)),
                libc::EINVAL
            );
            let one = [[1u8, 2, 3, 4]];
            assert_eq!(
                outcome(ef_image_processor_set_class_colors(p, one.as_ptr(), 0)),
                libc::EINVAL,
                "an empty palette is a caller bug, not a reset"
            );
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn an_unknown_option_code_is_refused() {
        unsafe {
            let o = ef_convert_options_new();
            assert_eq!(
                outcome(ef_convert_options_set_rotation(o, 99)),
                libc::EINVAL
            );
            assert_eq!(outcome(ef_convert_options_set_flip(o, 99)), libc::EINVAL);
            assert_eq!(
                outcome(ef_convert_options_set_letterbox_placement(o, 2)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_convert_options_set_normalization_preset(o, 4)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_convert_options_set_rotation(std::ptr::null_mut(), 0)),
                libc::EINVAL
            );
            assert_eq!(
                (*o).inner,
                ConvertOptions::new(),
                "a refused code changes nothing"
            );
            assert_eq!(ef_convert_options_set_rotation(o, 1), 0);
            assert_eq!((*o).inner.get_rotation(), Rotation::Clockwise90);
            ef_convert_options_free(o);
            ef_convert_options_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn options_setters_build_the_rust_options() {
        unsafe {
            let o = ef_convert_options_new();
            assert_eq!(ef_convert_options_set_source(o, 1, 2, 0, 9), 0);
            assert_eq!(
                (*o).inner.get_crop().source,
                None,
                "a zero width is the whole source"
            );
            assert_eq!(ef_convert_options_set_source(o, 1, 2, 3, 4), 0);
            assert_eq!(
                ef_convert_options_set_letterbox(o, [0u8, 0, 0, 255].as_ptr()),
                0
            );
            assert_eq!(ef_convert_options_set_letterbox_placement(o, 1), 0);
            assert_eq!(
                ef_convert_options_set_pad_output(o, [0.0f32; 4].as_ptr()),
                0
            );
            assert_eq!(ef_convert_options_set_normalization_preset(o, 3), 0);
            let want = ConvertOptions::new()
                .source(Some(edgefirst_tensor::Region::new(1, 2, 3, 4)))
                .letterbox([0, 0, 0, 255])
                .placement(LetterboxPlacement::TopLeft)
                .pad_output([0.0; 4])
                .normalization(Normalization::imagenet());
            assert_eq!((*o).inner, want);
            let (mean, std) = ([0.0f32, 1.0], [1.0f32, 1.0]);
            assert_eq!(
                outcome(ef_convert_options_set_normalization(
                    o,
                    mean.as_ptr(),
                    std.as_ptr(),
                    2
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_convert_options_set_normalization(
                    o,
                    mean.as_ptr(),
                    [0.0f32].as_ptr(),
                    1
                )),
                libc::EINVAL
            );
            assert_eq!(ef_convert_options_set_letterbox(o, std::ptr::null()), 0);
            assert_eq!((*o).inner.get_crop().fit, Fit::Stretch);
            ef_convert_options_free(o);
        }
    }

    /// The spec a C caller fills for a centred letterbox with ImageNet.
    fn c_spec() -> EfPreprocessSpec {
        EfPreprocessSpec {
            width: 640,
            height: 640,
            fit: FitMode::Letterbox.code(),
            placement: LetterboxPlacement::Center.code(),
            pad_space: PadSpace::Pixel.code(),
            pad: [114.0; 3],
            mean: Normalization::imagenet().mean(),
            std: Normalization::imagenet().std(),
            interpolation: Interpolation::Bilinear.code(),
        }
    }

    #[test]
    fn a_spec_builds_the_options_the_rust_api_does() {
        let c = c_spec();
        let mut want = PreprocessSpec::new();
        want.normalization = Normalization::imagenet();
        want.size = Some((640, 640));
        assert_eq!(unsafe { spec_from_c(&c) }, Some(want));
        unsafe {
            let o = ef_convert_options_from_spec(&c);
            assert!(!o.is_null());
            assert_eq!((*o).inner, ConvertOptions::from_spec(&want).unwrap());
            ef_convert_options_free(o);
        }
    }

    #[test]
    fn an_invalid_spec_is_einval() {
        let bad = |edit: &dyn Fn(&mut EfPreprocessSpec)| {
            let mut c = c_spec();
            edit(&mut c);
            errno::set_errno(errno::Errno(0));
            let o = unsafe { ef_convert_options_from_spec(&c) };
            assert!(o.is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
        };
        bad(&|c| c.fit = 2);
        bad(&|c| c.placement = 2);
        bad(&|c| c.pad_space = 2);
        bad(&|c| c.interpolation = 4);
        bad(&|c| c.std = [0.0; 3]);
        bad(&|c| c.pad = [300.0; 3]);
        assert!(unsafe { ef_convert_options_from_spec(std::ptr::null()) }.is_null());
    }

    #[test]
    fn the_spec_interpolation_is_a_convert_option() {
        let mut c = c_spec();
        c.interpolation = Interpolation::Nearest.code();
        unsafe {
            let o = ef_convert_options_from_spec(&c);
            assert!(!o.is_null());
            assert_eq!((*o).inner.get_interpolation(), Some(Interpolation::Nearest));
            ef_convert_options_free(o);
        }
    }

    #[test]
    fn the_interpolation_setter_takes_every_code() {
        unsafe {
            let o = ef_convert_options_new();
            assert_eq!((*o).inner.get_interpolation(), None);
            for &mode in Interpolation::all() {
                assert_eq!(ef_convert_options_set_interpolation(o, mode.code()), 0);
                assert_eq!((*o).inner.get_interpolation(), Some(mode));
            }
            assert_eq!(
                outcome(ef_convert_options_set_interpolation(o, 4)),
                libc::EINVAL
            );
            assert_eq!(
                (*o).inner.get_interpolation(),
                Some(Interpolation::Area),
                "a refused code leaves the options unchanged"
            );
            assert_eq!(
                outcome(ef_convert_options_set_interpolation(
                    std::ptr::null_mut(),
                    0
                )),
                libc::EINVAL
            );
            ef_convert_options_free(o);
        }
    }

    #[test]
    fn every_interpolation_code_is_accepted() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null());
        unsafe {
            for &mode in Interpolation::all() {
                assert_eq!(ef_image_processor_set_interpolation(p, mode.code()), 0);
            }
            assert_eq!(
                outcome(ef_image_processor_set_interpolation(p, 4)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_processor_set_interpolation(
                    std::ptr::null_mut(),
                    0
                )),
                libc::EINVAL
            );
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn every_convert_mode_code_is_accepted() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null());
        unsafe {
            for &mode in edgefirst_image::ConvertMode::all() {
                assert_eq!(ef_image_processor_set_convert_mode(p, mode.code()), 0);
            }
            assert_eq!(
                outcome(ef_image_processor_set_convert_mode(p, 2)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_processor_set_convert_mode(std::ptr::null_mut(), 0)),
                libc::EINVAL
            );
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn a_processor_without_opengl_reports_the_accurate_convert_mode() {
        use edgefirst_image::ConvertMode;
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null());
        unsafe {
            let mut mode = u32::MAX;
            assert_eq!(ef_image_processor_convert_mode(p, &mut mode), 0);
            assert_eq!(mode, ConvertMode::Accurate.code());
            assert_eq!(
                ef_image_processor_set_convert_mode(p, ConvertMode::Fast.code()),
                0
            );
            mode = u32::MAX;
            assert_eq!(ef_image_processor_convert_mode(p, &mut mode), 0);
            assert_eq!(mode, ConvertMode::Accurate.code());

            assert_eq!(
                outcome(ef_image_processor_convert_mode(p, std::ptr::null_mut())),
                libc::EINVAL
            );
            mode = u32::MAX;
            assert_eq!(
                outcome(ef_image_processor_convert_mode(std::ptr::null(), &mut mode)),
                libc::EINVAL
            );
            assert_eq!(mode, u32::MAX, "a refused call leaves the output unchanged");
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn the_convert_mode_getter_reports_the_mode_set() {
        use edgefirst_image::ConvertMode;
        if std::env::var_os("EDGEFIRST_CONVERT_MODE").is_some() {
            crate::artifacts::skip("EDGEFIRST_CONVERT_MODE is set");
            return;
        }
        let p = ef_image_processor_new_with_backend(3);
        if p.is_null() {
            crate::artifacts::skip("no OpenGL processor on this host");
            return;
        }
        unsafe {
            let mut mode = u32::MAX;
            assert_eq!(ef_image_processor_convert_mode(p, &mut mode), 0);
            assert_eq!(mode, ConvertMode::Accurate.code());
            assert_eq!(
                ef_image_processor_set_convert_mode(p, ConvertMode::Fast.code()),
                0
            );
            assert_eq!(ef_image_processor_convert_mode(p, &mut mode), 0);
            if mode == ConvertMode::Accurate.code() {
                ef_image_processor_free(p);
                crate::artifacts::skip("the processor has no OpenGL backend");
                return;
            }
            assert_eq!(mode, ConvertMode::Fast.code());
            assert_eq!(
                ef_image_processor_set_convert_mode(p, ConvertMode::Accurate.code()),
                0
            );
            assert_eq!(ef_image_processor_convert_mode(p, &mut mode), 0);
            assert_eq!(mode, ConvertMode::Accurate.code());
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn every_int8_interpolation_code_is_accepted() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null());
        unsafe {
            for mode in crate::codes::EfInt8Interpolation::all() {
                assert_eq!(ef_image_processor_set_int8_interpolation(p, mode as u32), 0);
            }
            assert_eq!(
                outcome(ef_image_processor_set_int8_interpolation(p, 3)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_processor_set_int8_interpolation(
                    std::ptr::null_mut(),
                    0
                )),
                libc::EINVAL
            );
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn content_region_matches_the_rust_options() {
        let c = c_spec();
        unsafe {
            let o = ef_convert_options_from_spec(&c);
            let mut px = [0u32; 4];
            let mut norm = [0f32; 4];
            assert_eq!(
                ef_convert_options_content_region(
                    o,
                    1920,
                    1080,
                    640,
                    640,
                    px.as_mut_ptr(),
                    norm.as_mut_ptr()
                ),
                0
            );
            let want = (*o).inner.content_region(1920, 1080, 640, 640).unwrap();
            assert_eq!(px, [0, 140, 640, 360]);
            assert_eq!(norm, want.normalized);
            assert_eq!(
                ef_convert_options_content_region(
                    o,
                    1920,
                    1080,
                    640,
                    640,
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(
                outcome(ef_convert_options_content_region(
                    o,
                    0,
                    1080,
                    640,
                    640,
                    px.as_mut_ptr(),
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );
            assert_eq!(ef_convert_options_set_source(o, 1900, 0, 100, 100), 0);
            assert_eq!(
                outcome(ef_convert_options_content_region(
                    o,
                    1920,
                    1080,
                    640,
                    640,
                    px.as_mut_ptr(),
                    std::ptr::null_mut()
                )),
                libc::EINVAL,
                "a crop outside the source"
            );
            ef_convert_options_free(o);
            let stretch = ef_convert_options_new();
            assert_eq!(
                ef_convert_options_content_region(
                    stretch,
                    1920,
                    1080,
                    640,
                    640,
                    px.as_mut_ptr(),
                    norm.as_mut_ptr()
                ),
                0
            );
            assert_eq!((px, norm), ([0, 0, 640, 640], [0.0, 0.0, 1.0, 1.0]));
            ef_convert_options_free(stretch);
            assert_eq!(
                outcome(ef_convert_options_content_region(
                    std::ptr::null(),
                    1,
                    1,
                    1,
                    1,
                    px.as_mut_ptr(),
                    norm.as_mut_ptr()
                )),
                libc::EINVAL
            );
        }
    }

    #[test]
    fn integer_normalization_without_quantization_is_einval() {
        let p = processor();
        let rgba = std::ffi::CString::new("rgba8").unwrap();
        let rgb = std::ffi::CString::new("rgb8").unwrap();
        unsafe {
            let src = ef_image_processor_create_image(p, 16, 16, rgba.as_ptr(), 0, 0, 3);
            // dtype 1 is EF_DTYPE_I8.
            let dst = ef_image_processor_create_image(p, 16, 16, rgb.as_ptr(), 1, 0, 3);
            assert!(!src.is_null() && !dst.is_null());
            let o = ef_convert_options_new();
            assert_eq!(ef_convert_options_set_normalization_preset(o, 3), 0);
            assert_eq!(
                outcome(ef_image_processor_convert(p, src, dst, o)),
                libc::EINVAL
            );
            ef_convert_options_free(o);
            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            ef_image_processor_free(p);
        }
    }

    /// A CPU convert into a read-only destination or a CPU draw into a write-only one is `EACCES`.
    #[test]
    fn a_cpu_access_refusal_is_eacces() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null(), "the CPU backend exists everywhere");
        let rgba = std::ffi::CString::new("rgba8").unwrap();
        let image = |fmt, access| {
            TensorDyn::image(16, 16, fmt, DType::U8, Some(TensorMemory::Mem), access)
                .unwrap()
                .into_raw()
        };
        unsafe {
            let src = ef_image_processor_create_image(p, 16, 16, rgba.as_ptr(), 0, 0, 3);
            let read_only = image(PixelFormat::Rgb, CpuAccess::Read);
            let write_only = image(PixelFormat::Rgba, CpuAccess::Write);
            assert_eq!(
                outcome(ef_image_processor_convert(
                    p,
                    src,
                    read_only,
                    std::ptr::null()
                )),
                libc::EACCES
            );
            assert_eq!(
                outcome(crate::draw::ef_image_processor_draw_decoded_masks(
                    p,
                    write_only,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    1.0,
                    std::ptr::null(),
                    0,
                )),
                libc::EACCES
            );
            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(read_only);
            edgefirst_tensor_ffi::ef_tensor_free(write_only);
            ef_image_processor_free(p);
        }
        let fallback = edgefirst_image::Error::CpuFallbackDenied {
            declined: "opengl: unsupported source".into(),
            denied: edgefirst_tensor::Error::CpuAccessDenied {
                declared: CpuAccess::None,
                requested: CpuAccess::Write,
            },
        };
        assert_eq!(image_errno(&fallback), libc::EACCES);
        assert_eq!(
            image_errno(&edgefirst_image::Error::NotSupported("x".into())),
            libc::ENOTSUP
        );
    }

    /// A `create_image` destination requested with no CPU access takes the CPU backend's convert.
    #[test]
    fn create_image_none_then_cpu_convert_succeeds() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null(), "the CPU backend exists everywhere");
        let rgba = std::ffi::CString::new("rgba8").unwrap();
        let rgb = std::ffi::CString::new("rgb8").unwrap();
        unsafe {
            let src = ef_image_processor_create_image(p, 16, 16, rgba.as_ptr(), 0, 0, 3);
            let dst = ef_image_processor_create_image(p, 16, 16, rgb.as_ptr(), 0, 0, 0);
            assert!(!src.is_null() && !dst.is_null());
            assert_eq!(
                edgefirst_tensor_ffi::ef_tensor_cpu_access(dst),
                CpuAccess::Write.code()
            );
            assert_eq!(ef_image_processor_convert(p, src, dst, std::ptr::null()), 0);
            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            ef_image_processor_free(p);
        }
    }

    /// `tile_into` reports its failure through `errno`, a refusal as `EACCES`.
    #[test]
    fn tile_into_refusal_sets_errno() {
        use crate::tiling::{ef_image_processor_tile_into, ef_tiling_config_default};
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null(), "the CPU backend exists everywhere");
        let cfg = ef_tiling_config_default(16, 16);
        let image = |access| {
            TensorDyn::image(
                16,
                16,
                PixelFormat::Rgb,
                DType::U8,
                Some(TensorMemory::Mem),
                access,
            )
            .unwrap()
            .into_raw()
        };
        unsafe {
            let src = image(CpuAccess::ReadWrite);
            let read_only = image(CpuAccess::Read);
            errno::set_errno(errno::Errno(0));
            assert!(
                ef_image_processor_tile_into(p, src, read_only, &cfg, std::ptr::null()).is_null()
            );
            assert_eq!(errno::errno().0, libc::EACCES);
            errno::set_errno(errno::Errno(0));
            assert!(ef_image_processor_tile_into(
                std::ptr::null_mut(),
                src,
                read_only,
                &cfg,
                std::ptr::null()
            )
            .is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(read_only);
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn every_rotation_and_flip_code_maps_and_the_rest_do_not() {
        for (c, r) in [
            (0, edgefirst_image::Rotation::None),
            (1, edgefirst_image::Rotation::Clockwise90),
            (2, edgefirst_image::Rotation::Rotate180),
            (3, edgefirst_image::Rotation::CounterClockwise90),
        ] {
            assert_eq!(
                edgefirst_image::Rotation::from_code(c),
                Some(r),
                "rotation code {c}"
            );
        }
        assert_eq!(edgefirst_image::Rotation::from_code(4), None);
        for (c, f) in [
            (0, edgefirst_image::Flip::None),
            (1, edgefirst_image::Flip::Vertical),
            (2, edgefirst_image::Flip::Horizontal),
        ] {
            assert_eq!(
                edgefirst_image::Flip::from_code(c),
                Some(f),
                "flip code {c}"
            );
        }
        assert_eq!(edgefirst_image::Flip::from_code(3), None);
    }

    #[test]
    fn a_processor_can_be_created_and_freed() {
        let p = processor();
        unsafe { ef_image_processor_free(p) };
        unsafe { ef_image_processor_free(std::ptr::null_mut()) };
    }

    #[test]
    fn create_image_mints_a_real_usable_tensor() {
        let p = processor();
        let nv12 = std::ffi::CString::new("NV12").unwrap();
        let t = unsafe { ef_image_processor_create_image(p, 64, 48, nv12.as_ptr(), 0, 0, 3) };
        assert!(!t.is_null());
        let fmt = unsafe {
            std::ffi::CStr::from_ptr(edgefirst_tensor_ffi::ef_tensor_format(t))
                .to_str()
                .unwrap()
                .to_string()
        };
        assert_eq!(PixelFormat::from_str_code(&fmt), Some(PixelFormat::Nv12));
        unsafe { edgefirst_tensor_ffi::ef_tensor_free(t) };
        unsafe { ef_image_processor_free(p) };
    }

    #[test]
    fn a_null_processor_or_bad_argument_is_an_error_not_a_crash() {
        let nv12 = std::ffi::CString::new("NV12").unwrap();
        unsafe {
            assert!(ef_image_processor_create_image(
                std::ptr::null_mut(),
                64,
                48,
                nv12.as_ptr(),
                0,
                0,
                3
            )
            .is_null());
            let p = processor();
            // Zero dimensions, unknown format, unknown dtype, unknown access.
            assert!(ef_image_processor_create_image(p, 0, 48, nv12.as_ptr(), 0, 0, 3).is_null());
            let junk = std::ffi::CString::new("not-a-format").unwrap();
            assert!(ef_image_processor_create_image(p, 64, 48, junk.as_ptr(), 0, 0, 3).is_null());
            assert!(
                ef_image_processor_create_image(p, 64, 48, std::ptr::null(), 0, 0, 3).is_null()
            );
            assert!(
                ef_image_processor_create_image(p, 64, 48, nv12.as_ptr(), 9999, 0, 3).is_null()
            );
            assert!(
                ef_image_processor_create_image(p, 64, 48, nv12.as_ptr(), 0, 0, 9999).is_null()
            );
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn the_cpu_access_codes_match_the_rust_enum() {
        for &a in CpuAccess::all() {
            assert_eq!(cpu_access_from_code(a.code()), Some(a));
        }
        assert_eq!(cpu_access_from_code(CpuAccess::all().len() as u32), None);
    }

    /// A view with every field away from its default: 64x48 NV12 U8, `Shm`,
    /// `ReadWrite`, `Any` compression.
    fn full_view() -> EfImageDescView {
        EfImageDescView {
            width: 64,
            height: 48,
            format: PixelFormat::Nv12.code(),
            dtype: DType::U8.code(),
            access: CpuAccess::ReadWrite.code(),
            memory: TensorMemory::Shm.code(),
            has_memory: 1,
            compression: EfCompressionRequest::Any as u32,
            has_compression: 1,
        }
    }

    #[test]
    fn a_view_built_by_hand_reconstructs_correctly() {
        let d = image_desc_from_view(&full_view()).expect("a full view must decode");
        assert_eq!(d.width(), 64);
        assert_eq!(d.height(), 48);
        assert_eq!(d.format(), PixelFormat::Nv12);
        assert_eq!(d.dtype(), DType::U8);
        assert_eq!(d.access(), CpuAccess::ReadWrite);
        assert_eq!(d.memory(), Some(TensorMemory::Shm));
        assert_eq!(d.compression(), Some(Compression::Any));
    }

    #[test]
    fn an_empty_view_decodes_to_no_memory_or_compression_request() {
        let mut v = full_view();
        v.has_memory = 0;
        v.has_compression = 0;
        let d = image_desc_from_view(&v).expect("must still decode");
        assert_eq!(d.memory(), None);
        assert_eq!(d.compression(), None);
    }

    #[test]
    fn an_unrecognized_code_in_any_field_is_refused_not_guessed_at() {
        let mut v = full_view();
        v.format = 9999;
        assert!(image_desc_from_view(&v).is_none(), "bad format");

        let mut v = full_view();
        v.dtype = 9999;
        assert!(image_desc_from_view(&v).is_none(), "bad dtype");

        let mut v = full_view();
        v.access = 9999;
        assert!(image_desc_from_view(&v).is_none(), "bad access");

        let mut v = full_view();
        v.memory = 9999;
        assert!(image_desc_from_view(&v).is_none(), "bad memory code");

        let mut v = full_view();
        v.compression = 9999;
        assert!(image_desc_from_view(&v).is_none(), "bad compression code");
    }

    #[test]
    fn a_specific_compression_scheme_is_refused_here_too() {
        let mut v = full_view();
        v.compression = EfCompressionRequest::Scheme as u32;
        assert!(image_desc_from_view(&v).is_none());
    }

    /// A `NULL` processor or fence is `EINVAL`.
    #[test]
    fn convert_fence_refuses_a_null_processor_or_fence_and_clears_the_fence() {
        let mut fd: c_int = 7;
        unsafe {
            assert_eq!(
                outcome(ef_image_processor_convert_fence(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut fd,
                )),
                libc::EINVAL
            );
            assert_eq!(fd, -1, "a refused call clears the fence");
            let p = processor();
            assert_eq!(
                outcome(ef_image_processor_convert_fence(
                    p,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )),
                libc::EINVAL
            );
            ef_image_processor_free(p);
        }
    }

    /// A `NULL` processor or fence is `EINVAL`.
    #[test]
    fn convert_fence_handle_refuses_a_null_processor_or_fence() {
        let mut fence: *mut c_void = std::ptr::dangling_mut();
        unsafe {
            assert_eq!(
                outcome(ef_image_processor_convert_fence_handle(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &mut fence,
                )),
                libc::EINVAL
            );
            assert!(fence.is_null(), "a refused call clears the fence");
            let p = processor();
            assert_eq!(
                outcome(ef_image_processor_convert_fence_handle(
                    p,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )),
                libc::EINVAL,
                "a null fence out-param must be refused before it is written"
            );
            ef_image_processor_free(p);
        }
    }

    /// A fenced convert between texture-backed tensors returns an event that is set on completion.
    #[cfg(target_os = "windows")]
    #[test]
    fn convert_fence_handle_returns_an_owned_event_set_on_completion() {
        if !edgefirst_tensor::is_gpu_buffer_available() {
            crate::artifacts::skip("no D3D11 device on this host");
            return;
        }
        let p = processor();
        let rgba = std::ffi::CString::new("rgba8").unwrap();
        let rgb = std::ffi::CString::new("rgb8").unwrap();
        // A storage code outside the 0-5 vocabulary maps to `None`: `create_image` chooses.
        const AUTO: u32 = u32::MAX;
        unsafe {
            let src = ef_image_processor_create_image(p, 64, 48, rgba.as_ptr(), 0, AUTO, 3);
            let dst = ef_image_processor_create_image(p, 64, 48, rgb.as_ptr(), 0, AUTO, 3);
            assert!(!src.is_null() && !dst.is_null());

            let mut fence: *mut c_void = std::ptr::dangling_mut();
            let rc =
                ef_image_processor_convert_fence_handle(p, src, dst, std::ptr::null(), &mut fence);
            assert_eq!(rc, 0, "a same-library fenced convert must succeed");
            assert!(
                !fence.is_null(),
                "a texture destination on Windows must hand back a fence"
            );
            assert_eq!(
                wait_for_single_object(fence, 5000),
                0,
                "fence was not set within 5 seconds"
            );
            close_handle(fence);

            // The destination records the same completion the event signals.
            let mut dvalue: u64 = 0;
            let mut dfence: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                edgefirst_tensor_ffi::ef_tensor_gpu_completion(dst, &mut dfence, &mut dvalue),
                0
            );
            assert_ne!(dvalue, 0, "the fenced convert recorded a completion");
            if !dfence.is_null() {
                close_handle(dfence);
            }

            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            ef_image_processor_free(p);
        }
    }

    /// `WaitForSingleObject` on a raw handle.
    #[cfg(target_os = "windows")]
    fn wait_for_single_object(h: *mut c_void, millis: u32) -> u32 {
        extern "system" {
            fn WaitForSingleObject(h: *mut c_void, millis: u32) -> u32;
        }
        // SAFETY: `h` is a live NT event handle.
        unsafe { WaitForSingleObject(h, millis) }
    }

    #[cfg(target_os = "windows")]
    fn close_handle(h: *mut c_void) {
        extern "system" {
            fn CloseHandle(h: *mut c_void) -> i32;
        }
        // SAFETY: `h` is an owned NT handle.
        assert_ne!(unsafe { CloseHandle(h) }, 0);
    }
}
