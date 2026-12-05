// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Turning model output tensors into detections and masks.

use std::ffi::{c_char, c_int, CStr};

use edgefirst_decoder::{
    configs, dequantize_cpu_chunked, ConfigOutput, ConfigOutputs, DecoderBuilder, ProtoLayout,
    Quantization, Segmentation,
};
pub use edgefirst_decoder_abi::{EfDetectBox, EfSegmentation};
use edgefirst_tensor::alloc::{try_collect, try_push, try_to_vec, try_vec_filled};
use edgefirst_tensor::{BorrowedTensor, DetectBox, TensorDyn};
use edgefirst_tensor_ffi::EfTensor;

use crate::last_error::{
    fail, fail_alloc, fail_or, fail_tensor, fail_with, invalid, shield_const_ptr, shield_ptr,
    shield_status, shield_value, shield_void,
};

/// Maps a failed allocation helper to the `errno` it reports, recording its
/// detail under `what`.
pub(crate) fn tf(what: &'static str) -> impl Fn(edgefirst_tensor::Error) -> c_int {
    move |e| fail_tensor(what, &e)
}

/// An owned list of detections.
pub struct EfDetectBoxList {
    boxes: Vec<EfDetectBox>,
}

/// Create an empty detection list.
///
/// @return the list, or `NULL` with `errno` set.
#[no_mangle]
pub extern "C" fn ef_detect_box_list_new() -> *mut EfDetectBoxList {
    shield_ptr(|| {
        Ok(Box::into_raw(Box::new(EfDetectBoxList {
            boxes: Vec::new(),
        })))
    })
}

/// Append a detection.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL` list
///         or box; `ENOMEM` when the list cannot grow.
///
/// # Safety
/// `l` and `b` must be `NULL` or valid.
#[no_mangle]
pub unsafe extern "C" fn ef_detect_box_list_push(
    l: *mut EfDetectBoxList,
    b: *const EfDetectBox,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_detect_box_list_push";
            let (Some(l), Some(b)) = (l.as_mut(), b.as_ref()) else {
                return Err(invalid(&format!("{WHAT}: null list or box")));
            };
            try_push(&mut l.boxes, *b).map_err(tf(WHAT))
        })
    }
}

/// Decoder configuration, accumulated field by field.
pub struct EfDecoderParams {
    config_json: Option<String>,
    config_yaml: Option<String>,
    config_file: Option<String>,
    outputs: Vec<ConfigOutput>,
    decoder_version: Option<configs::DecoderVersion>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<configs::Nms>,
    /// `None` takes the library default (300, or 30 000 under multi-label).
    pre_nms_top_k: Option<usize>,
    max_det: usize,
    input_dims: Option<(usize, usize)>,
    multi_label: Option<bool>,
}

/// An opaque decoder.
pub struct EfDecoder {
    pub(crate) inner: edgefirst_decoder::Decoder,
}

/// An owned list of segmentation masks.
pub struct EfSegmentationList {
    masks: Vec<Segmentation>,
    /// Borrowed views handed to C, materialised on first request.
    views: Option<Vec<EfSegmentation>>,
    /// Host pins keeping the mask buffers mapped for the list's life.
    pins: Vec<edgefirst_tensor::HostPin<'static>>,
}

/// Create decoder parameters with the library's defaults.
///
/// @return the parameters, or `NULL` with `errno` set.
#[no_mangle]
pub extern "C" fn ef_decoder_params_new() -> *mut EfDecoderParams {
    shield_ptr(|| {
        Ok(Box::into_raw(Box::new(EfDecoderParams {
            config_json: None,
            config_yaml: None,
            config_file: None,
            outputs: Vec::new(),
            decoder_version: None,
            score_threshold: 0.5,
            iou_threshold: 0.5,
            nms: Some(configs::Nms::Auto),
            pre_nms_top_k: None,
            max_det: 300,
            input_dims: None,
            multi_label: None,
        })))
    })
}

/// Free decoder parameters. Freeing `NULL` is a no-op.
///
/// # Safety
/// `p` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_free(p: *mut EfDecoderParams) {
    unsafe {
        shield_void(|| {
            if !p.is_null() {
                drop(Box::from_raw(p));
            }
        })
    }
}

/// Run a setter, rejecting a null handle.
unsafe fn with_params<F>(what: &'static str, p: *mut EfDecoderParams, body: F) -> c_int
where
    F: FnOnce(&mut EfDecoderParams) -> Result<(), c_int>,
{
    unsafe {
        shield_status(|| {
            let Some(p) = p.as_mut() else {
                return Err(invalid(&format!("{what}: null parameters")));
            };
            body(p)
        })
    }
}

/// Minimum confidence for a detection to be kept.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
///
/// # Safety
/// `p` must be `NULL` or a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_score_threshold(
    p: *mut EfDecoderParams,
    v: f32,
) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_score_threshold", p, |p| {
            p.score_threshold = v;
            Ok(())
        })
    }
}

/// IoU above which NMS suppresses the lower-scoring box.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
///
/// # Safety
/// `p` must be `NULL` or a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_iou_threshold(
    p: *mut EfDecoderParams,
    v: f32,
) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_iou_threshold", p, |p| {
            p.iou_threshold = v;
            Ok(())
        })
    }
}

/// How many candidates survive into NMS, ranked by score; 0 is unbounded.
///
/// Unset, the cap is 300, or 30 000 when multi-label decode is on, from
/// `ef_decoder_params_set_multi_label` or the model config's
/// `nms_multi_label`.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
///
/// # Safety
/// `p` must be `NULL` or a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_pre_nms_top_k(
    p: *mut EfDecoderParams,
    v: usize,
) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_pre_nms_top_k", p, |p| {
            p.pre_nms_top_k = Some(v);
            Ok(())
        })
    }
}

/// Maximum detections returned per frame, on every decode path. Default 300.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle.
///
/// # Safety
/// `p` must be `NULL` or a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_max_det(p: *mut EfDecoderParams, v: usize) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_max_det", p, |p| {
            p.max_det = v;
            Ok(())
        })
    }
}

/// Set the model's input dimensions, when the config does not carry them.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or a
///         zero dimension.
///
/// # Safety
/// `p` must be `NULL` or a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_input_dims(
    p: *mut EfDecoderParams,
    width: usize,
    height: usize,
) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_input_dims", p, |p| {
            if width == 0 || height == 0 {
                return Err(invalid(
                    "ef_decoder_params_set_input_dims: a dimension is zero",
                ));
            }
            p.input_dims = Some((width, height));
            Ok(())
        })
    }
}

/// NMS mode, an `EF_NMS_*` code: `EF_NMS_OFF`, `EF_NMS_AUTO` (the model
/// config's mode, else class-aware), `EF_NMS_CLASS_AWARE` or
/// `EF_NMS_CLASS_AGNOSTIC`.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
///         any other value.
///
/// # Safety
/// `p` must be `NULL` or a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_nms(p: *mut EfDecoderParams, nms: u32) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_nms", p, |p| {
            let Some(nms) = configs::Nms::from_option_code(nms) else {
                return Err(invalid("ef_decoder_params_set_nms: unknown NMS mode"));
            };
            p.nms = nms;
            Ok(())
        })
    }
}

/// Multi-label decode: 1 emits one box per class above the score threshold,
/// 0 one per anchor. Overrides the model config's `nms_multi_label`; unset,
/// the config decides, else off. The candidates go through the NMS mode
/// unchanged: class-aware keeps every class of an anchor, class-agnostic
/// suppresses across them. Tracked decode always uses one label per box.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
///         any other value.
///
/// # Safety
/// `p` must be `NULL` or a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_multi_label(
    p: *mut EfDecoderParams,
    enabled: i32,
) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_multi_label", p, |p| {
            p.multi_label = Some(match enabled {
                0 => false,
                1 => true,
                _ => {
                    return Err(invalid(
                        "ef_decoder_params_set_multi_label: value is not 0 or 1",
                    ))
                }
            });
            Ok(())
        })
    }
}

/// Copy `src` into a new `String`, allocating fallibly.
pub(crate) fn copy_str(src: &str, what: &str) -> Result<String, c_int> {
    let mut out = String::new();
    if out.try_reserve_exact(src.len()).is_err() {
        return Err(fail_alloc(what, src.len()));
    }
    out.push_str(src);
    Ok(out)
}

/// Read a C string of `len` bytes, or NUL-terminated when `len` is 0.
///
/// `EINVAL` for a `NULL` or non-UTF-8 string, `ENOMEM` when it cannot be
/// copied.
pub(crate) unsafe fn read_str(p: *const c_char, len: usize, what: &str) -> Result<String, c_int> {
    unsafe {
        if p.is_null() {
            return Err(invalid(&format!("{what}: null string")));
        }
        let text = if len == 0 {
            CStr::from_ptr(p).to_str().ok()
        } else {
            #[allow(clippy::unnecessary_cast)]
            let bytes = std::slice::from_raw_parts(p as *const u8, len);
            std::str::from_utf8(bytes).ok()
        };
        match text {
            Some(t) => copy_str(t, what),
            None => Err(invalid(&format!("{what}: string is not UTF-8"))),
        }
    }
}

/// Configure from a JSON string. `len` may be 0 for NUL-terminated.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle or string, or a non-UTF-8 string; `ENOMEM` when the string
///         cannot be copied.
///
/// # Safety
/// `json` must be readable for `len` bytes, or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_config_json(
    p: *mut EfDecoderParams,
    json: *const c_char,
    len: usize,
) -> c_int {
    const WHAT: &str = "ef_decoder_params_set_config_json";
    unsafe {
        with_params(WHAT, p, |p| {
            p.config_json = Some(read_str(json, len, WHAT)?);
            Ok(())
        })
    }
}

/// Configure from a YAML string. `len` may be 0 for NUL-terminated.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle or string, or a non-UTF-8 string; `ENOMEM` when the string
///         cannot be copied.
///
/// # Safety
/// `yaml` must be readable for `len` bytes, or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_config_yaml(
    p: *mut EfDecoderParams,
    yaml: *const c_char,
    len: usize,
) -> c_int {
    const WHAT: &str = "ef_decoder_params_set_config_yaml";
    unsafe {
        with_params(WHAT, p, |p| {
            p.config_yaml = Some(read_str(yaml, len, WHAT)?);
            Ok(())
        })
    }
}

/// Configure from a file, JSON or YAML detected by extension and content.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle or path, or a non-UTF-8 path; `ENOMEM` when the path cannot
///         be copied. The file is read by `ef_decoder_new`.
///
/// # Safety
/// `path` must be a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_config_file(
    p: *mut EfDecoderParams,
    path: *const c_char,
) -> c_int {
    const WHAT: &str = "ef_decoder_params_set_config_file";
    unsafe {
        with_params(WHAT, p, |p| {
            p.config_file = Some(read_str(path, 0, WHAT)?);
            Ok(())
        })
    }
}

/// The `errno` of a failed file read.
pub(crate) fn io_errno(e: &std::io::Error) -> c_int {
    if e.kind() == std::io::ErrorKind::OutOfMemory {
        return libc::ENOMEM;
    }
    e.raw_os_error().unwrap_or(match e.kind() {
        std::io::ErrorKind::NotFound => libc::ENOENT,
        std::io::ErrorKind::IsADirectory => libc::EISDIR,
        std::io::ErrorKind::FileTooLarge => libc::EFBIG,
        std::io::ErrorKind::InvalidData => libc::EILSEQ,
        _ => libc::EIO,
    })
}

/// The size of the file at `path`, `usize::MAX` when it cannot be read.
pub(crate) fn file_len(path: &std::path::Path) -> usize {
    std::fs::metadata(path)
        .ok()
        .and_then(|m| usize::try_from(m.len()).ok())
        .unwrap_or(usize::MAX)
}

/// Record a failed read of the file at `path` and return its `errno`; an
/// out-of-memory read records the file's size.
pub(crate) fn fail_read(what: &str, path: &std::path::Path, e: &std::io::Error) -> c_int {
    let msg = format!(
        "{what}: cannot read {}: {e}",
        crate::last_error::echo(&path.to_string_lossy())
    );
    match io_errno(e) {
        libc::ENOMEM => crate::last_error::fail_sized(libc::ENOMEM, &msg, file_len(path)),
        code => fail_with(code, &msg),
    }
}

/// Build a decoder.
///
/// Exactly one configuration source must be set: JSON, YAML, a file, or
/// outputs added with `ef_decoder_params_add_output`. Supplying none or more
/// than one is an error.
///
/// The parameters are not consumed and may be reused.
///
/// @return the decoder, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         handle, no configuration source or more than one, or a
///         configuration the decoder rejects; the `errno` of a failed read of
///         a configuration file; `ENOMEM` when an allocation fails.
///
/// # Safety
/// `p` must be a live parameter set.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_new(p: *const EfDecoderParams) -> *mut EfDecoder {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_decoder_new";
            let Some(p) = p.as_ref() else {
                return Err(invalid(&format!("{WHAT}: null parameters")));
            };
            let sources = p.config_json.is_some() as u8
                + p.config_yaml.is_some() as u8
                + p.config_file.is_some() as u8
                + (!p.outputs.is_empty()) as u8;
            if sources != 1 {
                return Err(invalid(&format!(
                    "{WHAT}: exactly one configuration source is required"
                )));
            }
            let mut b = DecoderBuilder::new()
                .with_score_threshold(p.score_threshold)
                .with_iou_threshold(p.iou_threshold)
                .with_max_det(p.max_det)
                .with_nms(p.nms);
            if let Some(k) = p.pre_nms_top_k {
                b = b.with_pre_nms_top_k(k);
            }
            if let Some((w, h)) = p.input_dims {
                b = b.with_input_dims(w, h);
            }
            if let Some(v) = p.multi_label {
                b = b.with_multi_label(v);
            }
            if let Some(v) = p.decoder_version {
                b = b.with_decoder_version(v);
            }
            if let Some(j) = &p.config_json {
                b = b.with_config_json_str(copy_str(j, WHAT)?);
            } else if let Some(y) = &p.config_yaml {
                b = b.with_config_yaml_str(copy_str(y, WHAT)?);
            } else if !p.outputs.is_empty() {
                // ABORT: each `ConfigOutput` clone copies its shape, dshape and
                // anchors infallibly; sized by the caller's configured outputs.
                let outputs = try_collect(p.outputs.iter().cloned()).map_err(tf(WHAT))?;
                let mut config = ConfigOutputs::new(outputs);
                config.nms = p.nms;
                config.decoder_version = p.decoder_version;
                b = b.with_config(config);
            } else if let Some(f) = &p.config_file {
                let content = std::fs::read_to_string(f)
                    .map_err(|e| fail_read(WHAT, std::path::Path::new(f), &e))?;
                if f.ends_with(".json") || content.trim_start().starts_with('{') {
                    b = b.with_config_json_str(content);
                } else {
                    b = b.with_config_yaml_str(content);
                }
            }
            match b.build() {
                Ok(inner) => Ok(Box::into_raw(Box::new(EfDecoder { inner }))),
                Err(e) => Err(fail_or(WHAT, &e, libc::EINVAL)),
            }
        })
    }
}

/// Free a decoder. Freeing `NULL` is a no-op.
///
/// # Safety
/// `d` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_free(d: *mut EfDecoder) {
    unsafe {
        shield_void(|| {
            if !d.is_null() {
                drop(Box::from_raw(d));
            }
        })
    }
}

/// The model's input dimensions, when known.
///
/// @return 0 on success, or -1 with `errno` set: `ENODATA` when the
///         configuration did not declare them; `EINVAL` for a `NULL`
///         argument.
///
/// # Safety
/// `width` and `height` must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_input_dims(
    d: *const EfDecoder,
    width: *mut usize,
    height: *mut usize,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_decoder_input_dims";
            if d.is_null() || width.is_null() || height.is_null() {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            match (*d).inner.input_dims() {
                Some((w, h)) => {
                    *width = w;
                    *height = h;
                    Ok(())
                }
                None => Err(fail_with(
                    libc::ENODATA,
                    &format!("{WHAT}: the configuration declares no input dimensions"),
                )),
            }
        })
    }
}

/// Whether the model emits normalized box coordinates.
///
/// @return 1 yes, 0 no, or -1 with `errno` set: `ENODATA` when the
///         configuration does not say; `EINVAL` for a `NULL` `d`.
///
/// # Safety
/// `d` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_normalized_boxes(d: *const EfDecoder) -> c_int {
    unsafe {
        shield_value(-1, || {
            const WHAT: &str = "ef_decoder_normalized_boxes";
            let Some(d) = d.as_ref() else {
                return Err(invalid(&format!("{WHAT}: null decoder")));
            };
            match d.inner.normalized_boxes() {
                Some(v) => Ok(c_int::from(v)),
                None => Err(fail_with(
                    libc::ENODATA,
                    &format!("{WHAT}: the configuration does not say"),
                )),
            }
        })
    }
}

/// Whether `ef_decoder_decode` emits one box per class above the score
/// threshold instead of one per anchor. Tracked decode always uses one label
/// per box.
///
/// @return 1 yes, 0 no, or -1 with `errno` `EINVAL` when `d` is `NULL`.
///
/// # Safety
/// `d` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_multi_label(d: *const EfDecoder) -> c_int {
    unsafe {
        shield_value(-1, || {
            let Some(d) = d.as_ref() else {
                return Err(invalid("ef_decoder_multi_label: null decoder"));
            };
            Ok(c_int::from(d.inner.multi_label()))
        })
    }
}

/// Copy `s` into a NUL-terminated string the caller frees with
/// [`ef_decoder_string_free`]; a NUL in `s` becomes U+FFFD.
pub(crate) fn alloc_c_string(s: &str, what: &str) -> Result<*mut c_char, c_int> {
    const REPLACEMENT: &[u8] = "\u{FFFD}".as_bytes();
    let nuls = s.bytes().filter(|&b| b == 0).count();
    let need = nuls
        .checked_mul(REPLACEMENT.len() - 1)
        .and_then(|extra| s.len().checked_add(extra))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| fail_alloc(what, usize::MAX))?;
    let mut v: Vec<u8> = Vec::new();
    if v.try_reserve_exact(need).is_err() {
        return Err(fail_alloc(what, need));
    }
    for (i, part) in s.split('\0').enumerate() {
        if i > 0 {
            v.extend(REPLACEMENT.iter().copied());
        }
        v.extend(part.bytes());
    }
    match std::ffi::CString::new(v) {
        Ok(c) => Ok(c.into_raw()),
        Err(_) => Err(fail_with(libc::EIO, &format!("{what}: invalid string"))),
    }
}

/// The model type as a NUL-terminated string the caller must free with
/// [`ef_decoder_string_free`].
///
/// @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         `d`; `ENOMEM` when it cannot be allocated.
///
/// # Safety
/// `d` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_model_type(d: *const EfDecoder) -> *mut c_char {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_decoder_model_type";
            let Some(d) = d.as_ref() else {
                return Err(invalid(&format!("{WHAT}: null decoder")));
            };
            alloc_c_string(&format!("{:?}", d.inner.model_type()), WHAT)
        })
    }
}

/// Free a string this library returned. Freeing `NULL` is a no-op.
///
/// Every `char *` this library returns is freed with this function, never
/// with `free(3)`.
///
/// # Safety
/// `s` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_string_free(s: *mut c_char) {
    unsafe {
        shield_void(|| {
            if !s.is_null() {
                drop(std::ffi::CString::from_raw(s));
            }
        })
    }
}

/// Borrow `refs` of the caller's output tensors, allocating fallibly.
pub(crate) fn refs_of<'a>(
    borrowed: &'a [BorrowedTensor<'_>],
    what: &'static str,
) -> Result<Vec<&'a TensorDyn>, c_int> {
    try_collect(borrowed.iter().map(|t| &**t)).map_err(tf(what))
}

/// Convert decoded boxes to their C layout, allocating fallibly.
fn c_boxes(boxes: &[DetectBox], what: &'static str) -> Result<Vec<EfDetectBox>, c_int> {
    try_collect(boxes.iter().map(to_c_box)).map_err(tf(what))
}

/// Decode model outputs into detections and, for segmentation models, masks.
///
/// `out_masks` may be `NULL` when masks are not wanted.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         argument or zero `count`; `EACCES` when an output is not declared
///         CPU-readable; `ENOMEM` when an allocation fails; otherwise
///         `EBADMSG`. Both out-parameters are written only on success.
///
/// # Safety
/// `outputs` must point to `count` live tensor handles.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_decode(
    d: *const EfDecoder,
    outputs: *const *const EfTensor,
    count: usize,
    out_boxes: *mut *mut EfDetectBoxList,
    out_masks: *mut *mut EfSegmentationList,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_decoder_decode";
            if d.is_null() || outputs.is_null() || out_boxes.is_null() || count == 0 {
                return Err(invalid(&format!("{WHAT}: null argument or zero count")));
            }
            let borrowed = borrow_outputs(outputs, count)?;
            let refs = refs_of(&borrowed, WHAT)?;

            let mut boxes: Vec<DetectBox> = Vec::new();
            let mut masks: Vec<Segmentation> = Vec::new();
            (*d).inner
                .decode(&refs, &mut boxes, &mut masks)
                .map_err(|e| fail(WHAT, &e))?;

            let list = Box::new(EfDetectBoxList {
                boxes: c_boxes(&boxes, WHAT)?,
            });
            if !out_masks.is_null() {
                *out_masks = Box::into_raw(Box::new(EfSegmentationList {
                    masks,
                    views: None,
                    pins: Vec::new(),
                }));
            }
            *out_boxes = Box::into_raw(list);
            Ok(())
        })
    }
}

fn to_c_box(d: &DetectBox) -> EfDetectBox {
    EfDetectBox {
        xmin: d.bbox.xmin,
        ymin: d.bbox.ymin,
        xmax: d.bbox.xmax,
        ymax: d.bbox.ymax,
        score: d.score,
        label: d.label as u32,
    }
}

/// Wrap already-converted detections in an owned list.
pub(crate) fn box_list_from(boxes: Vec<EfDetectBox>) -> *mut EfDetectBoxList {
    Box::into_raw(Box::new(EfDetectBoxList { boxes }))
}

/// Number of detections.
///
/// @return the count, or 0 with `errno` `EINVAL` for a `NULL` list. Set
///         `errno` to 0 before the call to tell an empty list from a failure.
///
/// # Safety
/// `l` must be `NULL` or valid.
#[no_mangle]
pub unsafe extern "C" fn ef_detect_box_list_len(l: *const EfDetectBoxList) -> usize {
    unsafe {
        shield_value(0, || match l.as_ref() {
            Some(l) => Ok(l.boxes.len()),
            None => Err(invalid("ef_detect_box_list_len: null list")),
        })
    }
}

/// Copy detection `index` into `out`.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or
///         out-of-range index.
///
/// # Safety
/// `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_detect_box_list_get(
    l: *const EfDetectBoxList,
    index: usize,
    out: *mut EfDetectBox,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_detect_box_list_get";
            if l.is_null() || out.is_null() {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            let items = &(*l).boxes;
            match items.get(index) {
                Some(b) => {
                    *out = *b;
                    Ok(())
                }
                None => Err(invalid(&format!("{WHAT}: index {index} is out of range"))),
            }
        })
    }
}

/// Borrow the detections as a C array, for `ef_bytetrack_update`. An empty
/// list returns a non-`NULL` pointer that must not be dereferenced.
///
/// @return the first element, or `NULL` with `errno` set: `EINVAL` for a
///         `NULL` list, `EIO` on an internal error. Pair with
///         [`ef_detect_box_list_len`].
///
/// # Safety
/// `l` must be `NULL` or valid.
#[no_mangle]
pub unsafe extern "C" fn ef_detect_box_list_data(l: *const EfDetectBoxList) -> *const EfDetectBox {
    unsafe {
        shield_const_ptr(|| {
            let Some(l) = l.as_ref() else {
                return Err(invalid("ef_detect_box_list_data: null list"));
            };
            Ok(l.boxes.as_ptr())
        })
    }
}

/// Free a detection list. Freeing `NULL` is a no-op.
///
/// Frees an `ef_detect_box_list *` returned by any EdgeFirst entry point.
///
/// # Safety
/// `l` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_detect_box_list_free(l: *mut EfDetectBoxList) {
    unsafe {
        shield_void(|| {
            if !l.is_null() {
                drop(Box::from_raw(l));
            }
        })
    }
}

/// Number of masks.
///
/// @return the count, or 0 with `errno` `EINVAL` for a `NULL` list. Set
///         `errno` to 0 before the call to tell an empty list from a failure.
///
/// # Safety
/// `l` must be `NULL` or valid.
#[no_mangle]
pub unsafe extern "C" fn ef_segmentation_list_len(l: *const EfSegmentationList) -> usize {
    unsafe {
        shield_value(0, || match l.as_ref() {
            Some(l) => Ok(l.masks.len()),
            None => Err(invalid("ef_segmentation_list_len: null list")),
        })
    }
}

/// The mask region for entry `index`, in normalized coordinates.
///
/// The region is snapped to the proto grid and encloses the companion
/// detection's box.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or
///         bad index.
///
/// # Safety
/// All out-parameters must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_segmentation_list_get_bbox(
    l: *const EfSegmentationList,
    index: usize,
    xmin: *mut f32,
    ymin: *mut f32,
    xmax: *mut f32,
    ymax: *mut f32,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_segmentation_list_get_bbox";
            if l.is_null() || xmin.is_null() || ymin.is_null() || xmax.is_null() || ymax.is_null() {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            let items = &(*l).masks;
            match items.get(index) {
                Some(s) => {
                    *xmin = s.xmin;
                    *ymin = s.ymin;
                    *xmax = s.xmax;
                    *ymax = s.ymax;
                    Ok(())
                }
                None => Err(invalid(&format!("{WHAT}: index {index} is out of range"))),
            }
        })
    }
}

/// Borrow the masks as a C array.
///
/// The views are materialised on the first call and cached; every returned
/// pointer stays valid for the list's life. An empty list returns a
/// non-`NULL` pointer that must not be dereferenced.
///
/// @return the first element, or `NULL` with `errno` set: `EINVAL` for a
///         `NULL` list; `EACCES` when a mask is not declared CPU-readable;
///         `ENOMEM` when the views cannot be allocated; `EIO` on an internal
///         error. Pair with [`ef_segmentation_list_len`].
///
/// # Safety
/// `l` must be `NULL` or valid, and must outlive any use of the result.
#[no_mangle]
pub unsafe extern "C" fn ef_segmentation_list_data(
    l: *mut EfSegmentationList,
) -> *const EfSegmentation {
    unsafe {
        shield_const_ptr(|| {
            const WHAT: &str = "ef_segmentation_list_data";
            let Some(list) = l.as_mut() else {
                return Err(invalid(&format!("{WHAT}: null list")));
            };
            if list.views.is_none() {
                let mut views = edgefirst_tensor::alloc::try_vec_with_capacity(list.masks.len())
                    .map_err(tf(WHAT))?;
                let mut pins = edgefirst_tensor::alloc::try_vec_with_capacity(list.masks.len())
                    .map_err(tf(WHAT))?;
                for m in &list.masks {
                    let pin = m
                        .segmentation
                        .pin_host(edgefirst_tensor::CpuAccess::Read)
                        .map_err(|e| fail_tensor(WHAT, &e))?;
                    let shape = m.segmentation.shape();
                    let (h, w) = if shape.len() >= 2 {
                        (shape[0], shape[1])
                    } else {
                        (0, 0)
                    };
                    views.push(EfSegmentation {
                        xmin: m.xmin,
                        ymin: m.ymin,
                        xmax: m.xmax,
                        ymax: m.ymax,
                        mask: pin.as_mut_ptr(),
                        width: w as u32,
                        height: h as u32,
                    });
                    pins.push(pin);
                }
                list.pins = pins;
                list.views = Some(views);
            }
            Ok(list.views.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()))
        })
    }
}

/// Append a programmatic output spec.
///
/// `type_`: an `EF_OUTPUT_TYPE_*` code.
/// `decoder`: an `EF_DECODER_TYPE_*` code.
/// `dims`, when not NULL, holds `ndim` `EF_DIM_NAME_*` codes.
///
/// @return the new output's index, or -1 with `errno` set: `EINVAL` for a
///         `NULL` handle or `shape`, a zero `ndim`, or an unknown `type_`,
///         `decoder` or `dims` code; `ENOMEM` when an allocation fails.
///
/// # Safety
/// `shape` must point to `ndim` sizes; `dims` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_add_output(
    p: *mut EfDecoderParams,
    type_: u32,
    decoder: u32,
    shape: *const usize,
    dims: *const u32,
    ndim: usize,
) -> c_int {
    unsafe {
        shield_value(-1, || {
            const WHAT: &str = "ef_decoder_params_add_output";
            if p.is_null() || shape.is_null() || ndim == 0 {
                return Err(invalid(&format!(
                    "{WHAT}: null parameters or shape, or zero ndim"
                )));
            }
            let Some(decoder_type) = configs::DecoderType::from_code(decoder) else {
                return Err(invalid(&format!("{WHAT}: unknown decoder type {decoder}")));
            };
            let Some(output_type) = configs::OutputType::from_code(type_) else {
                return Err(invalid(&format!("{WHAT}: unknown output type {type_}")));
            };
            let shape_slice = std::slice::from_raw_parts(shape, ndim);
            let shape_vec = try_to_vec(shape_slice).map_err(tf(WHAT))?;
            let mut dshape: Vec<(configs::DimName, usize)> = Vec::new();
            if !dims.is_null() {
                dshape = edgefirst_tensor::alloc::try_vec_with_capacity(ndim).map_err(tf(WHAT))?;
                for (code, size) in std::slice::from_raw_parts(dims, ndim)
                    .iter()
                    .zip(shape_slice.iter())
                {
                    let Some(name) = configs::DimName::from_code(*code) else {
                        return Err(invalid(&format!("{WHAT}: unknown dimension name {code}")));
                    };
                    dshape.push((name, *size));
                }
            }
            let output = match output_type {
                configs::OutputType::Detection => ConfigOutput::Detection(configs::Detection {
                    decoder: decoder_type,
                    shape: shape_vec,
                    dshape,
                    ..Default::default()
                }),
                configs::OutputType::Boxes => ConfigOutput::Boxes(configs::Boxes {
                    decoder: decoder_type,
                    shape: shape_vec,
                    dshape,
                    ..Default::default()
                }),
                configs::OutputType::Scores => ConfigOutput::Scores(configs::Scores {
                    decoder: decoder_type,
                    shape: shape_vec,
                    dshape,
                    ..Default::default()
                }),
                configs::OutputType::Protos => ConfigOutput::Protos(configs::Protos {
                    decoder: decoder_type,
                    shape: shape_vec,
                    dshape,
                    ..Default::default()
                }),
                configs::OutputType::Segmentation => {
                    ConfigOutput::Segmentation(configs::Segmentation {
                        decoder: decoder_type,
                        shape: shape_vec,
                        dshape,
                        ..Default::default()
                    })
                }
                configs::OutputType::MaskCoefficients => {
                    ConfigOutput::MaskCoefficients(configs::MaskCoefficients {
                        decoder: decoder_type,
                        shape: shape_vec,
                        dshape,
                        ..Default::default()
                    })
                }
                configs::OutputType::Mask => ConfigOutput::Mask(configs::Mask {
                    decoder: decoder_type,
                    shape: shape_vec,
                    dshape,
                    ..Default::default()
                }),
                configs::OutputType::Classes => ConfigOutput::Classes(configs::Classes {
                    decoder: decoder_type,
                    shape: shape_vec,
                    dshape,
                    ..Default::default()
                }),
            };
            let outputs = &mut (*p).outputs;
            try_push(outputs, output).map_err(tf(WHAT))?;
            Ok((outputs.len() - 1) as c_int)
        })
    }
}

/// Set quantization on output `index`.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
///         an `index` that names no output.
///
/// # Safety
/// `p` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_output_set_quantization(
    p: *mut EfDecoderParams,
    index: c_int,
    scale: f32,
    zero_point: c_int,
) -> c_int {
    const WHAT: &str = "ef_decoder_params_output_set_quantization";
    unsafe {
        with_params(WHAT, p, |params| {
            let idx = index as usize;
            if idx >= params.outputs.len() {
                return Err(invalid(&format!("{WHAT}: no output {index}")));
            }
            let quant = Some(configs::QuantTuple(scale, zero_point));
            match &mut params.outputs[idx] {
                ConfigOutput::Detection(c) => c.quantization = quant,
                ConfigOutput::Boxes(c) => c.quantization = quant,
                ConfigOutput::Scores(c) => c.quantization = quant,
                ConfigOutput::Protos(c) => c.quantization = quant,
                ConfigOutput::Segmentation(c) => c.quantization = quant,
                ConfigOutput::MaskCoefficients(c) => c.quantization = quant,
                ConfigOutput::Mask(c) => c.quantization = quant,
                ConfigOutput::Classes(c) => c.quantization = quant,
            }
            Ok(())
        })
    }
}

/// Set anchors on a detection output. `anchors` is `num_anchors` pairs.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         handle or `anchors`, an `index` that names no output, or an output
///         that is not a detection; `ENOMEM` when the anchors cannot be
///         copied.
///
/// # Safety
/// `p` must be live; `anchors` must point to `num_anchors` pairs.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_output_set_anchors(
    p: *mut EfDecoderParams,
    index: c_int,
    anchors: *const [f32; 2],
    num_anchors: usize,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_decoder_params_output_set_anchors";
            if p.is_null() || anchors.is_null() {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            let params = &mut *p;
            let idx = index as usize;
            if idx >= params.outputs.len() {
                return Err(invalid(&format!("{WHAT}: no output {index}")));
            }
            let vec =
                try_to_vec(std::slice::from_raw_parts(anchors, num_anchors)).map_err(tf(WHAT))?;
            match &mut params.outputs[idx] {
                ConfigOutput::Detection(c) => c.anchors = Some(vec),
                _ => {
                    return Err(invalid(&format!(
                        "{WHAT}: output {index} is not a detection"
                    )))
                }
            }
            Ok(())
        })
    }
}

/// Mark a detection/boxes output as normalized (`1`) or pixel (`0`).
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle, an
///         `index` that names no output, or an output that is neither a
///         detection nor boxes.
///
/// # Safety
/// `p` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_output_set_normalized(
    p: *mut EfDecoderParams,
    index: c_int,
    normalized: c_int,
) -> c_int {
    const WHAT: &str = "ef_decoder_params_output_set_normalized";
    unsafe {
        with_params(WHAT, p, |params| {
            let idx = index as usize;
            if idx >= params.outputs.len() {
                return Err(invalid(&format!("{WHAT}: no output {index}")));
            }
            let norm = Some(normalized != 0);
            match &mut params.outputs[idx] {
                ConfigOutput::Detection(c) => c.normalized = norm,
                ConfigOutput::Boxes(c) => c.normalized = norm,
                _ => {
                    return Err(invalid(&format!(
                        "{WHAT}: output {index} is neither a detection nor boxes"
                    )))
                }
            }
            Ok(())
        })
    }
}

/// Decoder version, an `EF_DECODER_VERSION_*` code.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a `NULL` handle or
///         any other value.
///
/// # Safety
/// `p` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_params_set_decoder_version(
    p: *mut EfDecoderParams,
    version: u32,
) -> c_int {
    unsafe {
        with_params("ef_decoder_params_set_decoder_version", p, |params| {
            let Some(version) = configs::DecoderVersion::from_code(version) else {
                return Err(invalid(
                    "ef_decoder_params_set_decoder_version: unknown decoder version",
                ));
            };
            params.decoder_version = Some(version);
            Ok(())
        })
    }
}

/// Prototype tensors from [`ef_decoder_decode_proto`].
pub struct EfProtoData {
    protos: Option<edgefirst_tensor::TensorDyn>,
    mask_coefficients: Option<edgefirst_tensor::TensorDyn>,
    layout: ProtoLayout,
}

/// Decode detections and, for segmentation models, proto tensors.
///
/// @return the proto data, or `NULL`. `NULL` with `errno` set on failure:
///         `EINVAL` for a `NULL` argument or zero `count`; `EACCES` when an
///         output is not declared CPU-readable; `ENOMEM` when an allocation
///         fails; otherwise `EBADMSG`. `NULL` without an error when the
///         model has no prototypes, in which case `*out_boxes` is still
///         written: set `errno` to 0 before the call to tell the two apart.
///         `*out_boxes` is written only on success.
///
/// # Safety
/// `outputs` must point to `count` live handles.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_decode_proto(
    d: *const EfDecoder,
    outputs: *const *const EfTensor,
    count: usize,
    out_boxes: *mut *mut EfDetectBoxList,
) -> *mut EfProtoData {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_decoder_decode_proto";
            if d.is_null() || outputs.is_null() || out_boxes.is_null() || count == 0 {
                return Err(invalid(&format!("{WHAT}: null argument or zero count")));
            }
            let borrowed = borrow_outputs(outputs, count)?;
            let refs = refs_of(&borrowed, WHAT)?;
            let mut boxes: Vec<DetectBox> = Vec::new();
            let proto = (*d)
                .inner
                .decode_proto(&refs, &mut boxes)
                .map_err(|e| fail(WHAT, &e))?;
            let list = Box::new(EfDetectBoxList {
                boxes: c_boxes(&boxes, WHAT)?,
            });
            let proto = proto.map(|p| {
                Box::new(EfProtoData {
                    protos: Some(p.protos),
                    mask_coefficients: Some(p.mask_coefficients),
                    layout: p.layout,
                })
            });
            *out_boxes = Box::into_raw(list);
            Ok(proto.map_or(std::ptr::null_mut(), Box::into_raw))
        })
    }
}

/// Free proto data. NULL is a no-op.
///
/// # Safety
/// `proto` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_proto_data_free(proto: *mut EfProtoData) {
    unsafe {
        shield_void(|| {
            if !proto.is_null() {
                drop(Box::from_raw(proto));
            }
        })
    }
}

/// Proto layout: 0 NHWC, 1 NCHW.
///
/// @return the layout, or -1 with `errno` `EINVAL` for a `NULL` handle.
///
/// # Safety
/// `proto` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_proto_data_layout(proto: *const EfProtoData) -> i32 {
    unsafe {
        shield_value(-1, || {
            let Some(proto) = proto.as_ref() else {
                return Err(invalid("ef_proto_data_layout: null proto data"));
            };
            Ok(match proto.layout {
                ProtoLayout::Nhwc => 0,
                ProtoLayout::Nchw => 1,
            })
        })
    }
}

/// Take ownership of the proto tensor.
///
/// @return the tensor, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         handle; `ENOENT` when it was already taken.
///
/// # Safety
/// `proto` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_proto_data_take_protos(proto: *mut EfProtoData) -> *mut EfTensor {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_proto_data_take_protos";
            let Some(proto) = proto.as_mut() else {
                return Err(invalid(&format!("{WHAT}: null proto data")));
            };
            match proto.protos.take() {
                Some(t) => Ok(t.into_raw()),
                None => Err(fail_with(
                    libc::ENOENT,
                    &format!("{WHAT}: the tensor was already taken"),
                )),
            }
        })
    }
}

/// Take ownership of the mask-coefficient tensor.
///
/// @return the tensor, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         handle; `ENOENT` when it was already taken.
///
/// # Safety
/// `proto` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_proto_data_take_mask_coefficients(
    proto: *mut EfProtoData,
) -> *mut EfTensor {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_proto_data_take_mask_coefficients";
            let Some(proto) = proto.as_mut() else {
                return Err(invalid(&format!("{WHAT}: null proto data")));
            };
            match proto.mask_coefficients.take() {
                Some(t) => Ok(t.into_raw()),
                None => Err(fail_with(
                    libc::ENOENT,
                    &format!("{WHAT}: the tensor was already taken"),
                )),
            }
        })
    }
}

/// Borrow `count` caller-owned output handles; `EINVAL` if any is `NULL`,
/// `ENOMEM` when the borrow list cannot be allocated.
///
/// # Safety
/// `outputs` must point to `count` handles, each `NULL` or live for `'a`.
pub(crate) unsafe fn borrow_outputs<'a>(
    outputs: *const *const EfTensor,
    count: usize,
) -> Result<Vec<BorrowedTensor<'a>>, c_int> {
    // SAFETY: `outputs` points to `count` handles.
    let handles = unsafe { std::slice::from_raw_parts(outputs, count) };
    if handles.iter().any(|h| h.is_null()) {
        return Err(invalid("an output tensor handle is NULL"));
    }
    try_collect(
        handles
            .iter()
            // SAFETY: each handle is non-NULL and live.
            .map(|&h| unsafe { TensorDyn::borrow_raw(h as *mut EfTensor) }),
    )
    .map_err(tf("borrow output tensors"))
}

/// Dequantize an integer tensor into a pre-allocated f32 tensor.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL`
///         argument, a non-f32 `output`, an unsupported `input` dtype or
///         mismatched element counts; `EACCES` when `input` is not declared
///         CPU-readable or `output` not CPU-writable; `ENOMEM` when an
///         allocation fails; otherwise `EIO`.
///
/// # Safety
/// `input` and `output` must be live handles.
#[no_mangle]
pub unsafe extern "C" fn ef_dequantize(
    input: *const EfTensor,
    scale: f32,
    zero_point: c_int,
    output: *mut EfTensor,
) -> c_int {
    unsafe {
        shield_status(|| {
            if input.is_null() || output.is_null() {
                return Err(invalid("ef_dequantize: null tensor"));
            }
            let quant = Quantization::new(scale, zero_point);
            TensorDyn::with_raw(input as *mut EfTensor, |inp| {
                TensorDyn::with_raw(output, |out| dequantize_dyn(inp, quant, out))
            })
        })
    }
}

/// `EACCES` for a tensor whose declared CPU access does not cover the pin,
/// `ENOMEM` for an allocation failure, else `EIO`.
pub(crate) fn pin_errno(e: &edgefirst_tensor::Error) -> c_int {
    if e.cpu_access_denied().is_some() {
        return libc::EACCES;
    }
    if matches!(e, edgefirst_tensor::Error::AllocationFailed { .. }) {
        return libc::ENOMEM;
    }
    libc::EIO
}

/// `EACCES` for a decode a tensor's declared CPU access refused, `ENOMEM`
/// for an allocation failure, else `EBADMSG`.
pub(crate) fn decode_errno(e: &edgefirst_decoder::DecoderError) -> c_int {
    use edgefirst_decoder::DecoderError;
    if e.cpu_access_denied().is_some() {
        return libc::EACCES;
    }
    match e {
        DecoderError::AllocationFailed { .. }
        | DecoderError::Tensor(edgefirst_tensor::Error::AllocationFailed { .. }) => libc::ENOMEM,
        _ => libc::EBADMSG,
    }
}

fn dequantize_dyn(
    input: &TensorDyn,
    quant: Quantization,
    output: &mut TensorDyn,
) -> Result<(), c_int> {
    use edgefirst_tensor::{CpuAccess, DType};
    const WHAT: &str = "ef_dequantize";
    if output.dtype() != DType::F32 {
        return Err(invalid(&format!("{WHAT}: the output is not f32")));
    }
    let in_pin = input
        .pin_host(CpuAccess::Read)
        .map_err(|e| fail_tensor(WHAT, &e))?;
    let out_pin = output
        .pin_host(CpuAccess::Write)
        .map_err(|e| fail_tensor(WHAT, &e))?;
    let in_bytes = unsafe { in_pin.as_slice() };
    let n = output.shape().iter().product::<usize>();
    let out = unsafe { std::slice::from_raw_parts_mut(out_pin.as_mut_ptr() as *mut f32, n) };
    let in_n = match input.dtype() {
        DType::U8 => in_bytes.len(),
        DType::I8 => in_bytes.len(),
        DType::U16 | DType::I16 => in_bytes.len() / 2,
        DType::U32 | DType::I32 => in_bytes.len() / 4,
        _ => return Err(invalid(&format!("{WHAT}: unsupported input dtype"))),
    };
    if in_n != n {
        return Err(invalid(&format!(
            "{WHAT}: the input has {in_n} elements and the output {n}"
        )));
    }
    match input.dtype() {
        DType::U8 => dequantize_cpu_chunked(in_bytes, quant, out),
        DType::I8 => {
            let s = unsafe { std::slice::from_raw_parts(in_bytes.as_ptr() as *const i8, n) };
            dequantize_cpu_chunked(s, quant, out);
        }
        DType::U16 => {
            let s = unsafe { std::slice::from_raw_parts(in_bytes.as_ptr() as *const u16, n) };
            dequantize_cpu_chunked(s, quant, out);
        }
        DType::I16 => {
            let s = unsafe { std::slice::from_raw_parts(in_bytes.as_ptr() as *const i16, n) };
            dequantize_cpu_chunked(s, quant, out);
        }
        DType::U32 => {
            let s = unsafe { std::slice::from_raw_parts(in_bytes.as_ptr() as *const u32, n) };
            dequantize_cpu_chunked(s, quant, out);
        }
        DType::I32 => {
            let s = unsafe { std::slice::from_raw_parts(in_bytes.as_ptr() as *const i32, n) };
            dequantize_cpu_chunked(s, quant, out);
        }
        _ => return Err(invalid(&format!("{WHAT}: unsupported input dtype"))),
    }
    Ok(())
}

/// Convert segmentation `index` to a new `[H, W]` u8 tensor.
///
/// @return the tensor, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         list or an out-of-range `index`; `EBADMSG` for a malformed mask;
///         `EACCES` when the mask is not declared CPU-readable; `ENOMEM` when
///         an allocation fails; otherwise `EIO`.
///
/// # Safety
/// `list` must be a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_segmentation_to_mask(
    list: *const EfSegmentationList,
    index: usize,
) -> *mut EfTensor {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_segmentation_to_mask";
            let Some(list) = list.as_ref() else {
                return Err(invalid(&format!("{WHAT}: null list")));
            };
            let Some(seg) = list.masks.get(index) else {
                return Err(invalid(&format!("{WHAT}: index {index} is out of range")));
            };
            let pin = seg
                .segmentation
                .pin_host(edgefirst_tensor::CpuAccess::Read)
                .map_err(|e| fail_tensor(WHAT, &e))?;
            let shape = seg.segmentation.shape();
            if shape.len() < 2 {
                return Err(fail_with(
                    libc::EBADMSG,
                    &format!("{WHAT}: mask is not 2-D"),
                ));
            }
            let h = shape[0];
            let w = shape[1];
            let c = if shape.len() >= 3 { shape[2] } else { 1 };
            if c == 0 {
                return Err(fail_with(
                    libc::EBADMSG,
                    &format!("{WHAT}: mask has no channels"),
                ));
            }
            let mask = mask_from_bytes(pin.as_slice(), h, w, c)?;
            let out = TensorDyn::new(
                &[h, w],
                edgefirst_tensor::DType::U8,
                Some(edgefirst_tensor::TensorMemory::Mem),
                None,
            )
            .map_err(|e| fail_tensor(WHAT, &e))?;
            let out_pin = out
                .pin_host(edgefirst_tensor::CpuAccess::Write)
                .map_err(|e| fail_tensor(WHAT, &e))?;
            let dst = std::slice::from_raw_parts_mut(out_pin.as_mut_ptr(), mask.len());
            dst.copy_from_slice(&mask);
            drop(out_pin);
            Ok(out.into_raw())
        })
    }
}

fn mask_from_bytes(bytes: &[u8], h: usize, w: usize, c: usize) -> Result<Vec<u8>, c_int> {
    const WHAT: &str = "ef_segmentation_to_mask";
    let need = h
        .checked_mul(w)
        .and_then(|n| n.checked_mul(c))
        .ok_or_else(|| fail_with(libc::EBADMSG, &format!("{WHAT}: mask size overflows")))?;
    if bytes.len() < need {
        return Err(fail_with(
            libc::EBADMSG,
            &format!("{WHAT}: mask data is shorter than its shape"),
        ));
    }
    let mut out = try_vec_filled(h * w, 0u8).map_err(tf(WHAT))?;
    if c == 1 {
        for (slot, &b) in out.iter_mut().zip(bytes.iter()) {
            *slot = u8::from(b >= 128);
        }
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            let base = i * c;
            let mut best = 0usize;
            let mut best_v = bytes[base];
            for k in 1..c {
                let v = bytes[base + k];
                if v >= best_v {
                    best_v = v;
                    best = k;
                }
            }
            *slot = best as u8;
        }
    }
    Ok(out)
}

/// Decoder-local ByteTrack over `DetectBox`.
pub struct EfDecoderTracker {
    inner: edgefirst_tracker::ByteTrack<DetectBox>,
}

/// One track written by [`ef_decoder_decode_tracked`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct EfDecoderTrack {
    pub uuid: [u8; 16],
    pub xmin: f32,
    pub ymin: f32,
    pub xmax: f32,
    pub ymax: f32,
    pub count: i32,
    pub created: u64,
    pub last_updated: u64,
}

pub struct EfDecoderTrackList {
    tracks: Vec<EfDecoderTrack>,
}

/// Create a decoder-local tracker.
///
/// @return the tracker, or `NULL` with `errno` set.
#[no_mangle]
pub extern "C" fn ef_decoder_tracker_new() -> *mut EfDecoderTracker {
    shield_ptr(|| {
        Ok(Box::into_raw(Box::new(EfDecoderTracker {
            inner: edgefirst_tracker::ByteTrack::default(),
        })))
    })
}

/// Free a decoder-local tracker. NULL is a no-op.
///
/// # Safety
/// `t` must be `NULL` or have come from [`ef_decoder_tracker_new`].
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_tracker_free(t: *mut EfDecoderTracker) {
    unsafe {
        shield_void(|| {
            if !t.is_null() {
                drop(Box::from_raw(t));
            }
        })
    }
}

/// Number of tracks.
///
/// @return the count, or 0 with `errno` `EINVAL` for a `NULL` list. Set
///         `errno` to 0 before the call to tell an empty list from a failure.
///
/// # Safety
/// `l` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_track_list_len(l: *const EfDecoderTrackList) -> usize {
    unsafe {
        shield_value(0, || match l.as_ref() {
            Some(l) => Ok(l.tracks.len()),
            None => Err(invalid("ef_decoder_track_list_len: null list")),
        })
    }
}

/// Copy track `index` into `out`.
///
/// @return 0 on success, or -1 with `errno` `EINVAL` for a null argument or
///         out-of-range index.
///
/// # Safety
/// `l` and `out` must be live or NULL as documented.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_track_list_get(
    l: *const EfDecoderTrackList,
    index: usize,
    out: *mut EfDecoderTrack,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_decoder_track_list_get";
            if l.is_null() || out.is_null() {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            let items = &(*l).tracks;
            match items.get(index) {
                Some(t) => {
                    *out = *t;
                    Ok(())
                }
                None => Err(invalid(&format!("{WHAT}: index {index} is out of range"))),
            }
        })
    }
}

/// Free a decoder track list. NULL is a no-op.
///
/// # Safety
/// `l` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_track_list_free(l: *mut EfDecoderTrackList) {
    unsafe {
        shield_void(|| {
            if !l.is_null() {
                drop(Box::from_raw(l));
            }
        })
    }
}

/// Decode and update a decoder-owned tracker.
///
/// `out_masks` and `out_tracks` may be `NULL` when not wanted.
///
/// @return 0 on success, or -1 with `errno` set, as [`ef_decoder_decode`]
///         does: `EINVAL` for a `NULL` argument or zero `count`; `EACCES`
///         when an output is not declared CPU-readable; `ENOMEM` when an
///         allocation fails; otherwise `EBADMSG`. The out-parameters are
///         written only on success.
///
/// The tracker may have consumed the frame when the call fails: an error
/// raised after the tracker update, including `ENOMEM` while the results are
/// copied out, leaves the tracker advanced by this frame. Resubmitting that
/// frame to the same tracker advances it a second time.
///
/// # Safety
/// `outputs` must point to `count` live handles.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_decode_tracked(
    d: *const EfDecoder,
    tracker: *mut EfDecoderTracker,
    timestamp: u64,
    outputs: *const *const EfTensor,
    count: usize,
    out_boxes: *mut *mut EfDetectBoxList,
    out_masks: *mut *mut EfSegmentationList,
    out_tracks: *mut *mut EfDecoderTrackList,
) -> c_int {
    unsafe {
        shield_status(|| {
            const WHAT: &str = "ef_decoder_decode_tracked";
            if d.is_null()
                || tracker.is_null()
                || outputs.is_null()
                || out_boxes.is_null()
                || count == 0
            {
                return Err(invalid(&format!("{WHAT}: null argument or zero count")));
            }
            let borrowed = borrow_outputs(outputs, count)?;
            let refs = refs_of(&borrowed, WHAT)?;
            let mut boxes: Vec<DetectBox> = Vec::new();
            let mut masks: Vec<Segmentation> = Vec::new();
            let mut tracks: Vec<edgefirst_tracker::TrackInfo> = Vec::new();
            (*d).inner
                .decode_tracked(
                    &mut (*tracker).inner,
                    timestamp,
                    &refs,
                    &mut boxes,
                    &mut masks,
                    &mut tracks,
                )
                .map_err(|e| fail(WHAT, &e))?;
            let box_list = Box::new(EfDetectBoxList {
                boxes: c_boxes(&boxes, WHAT)?,
            });
            let track_list = if out_tracks.is_null() {
                None
            } else {
                Some(Box::new(EfDecoderTrackList {
                    tracks: try_collect(tracks.iter().map(to_c_track)).map_err(tf(WHAT))?,
                }))
            };
            if !out_masks.is_null() {
                *out_masks = Box::into_raw(Box::new(EfSegmentationList {
                    masks,
                    views: None,
                    pins: Vec::new(),
                }));
            }
            if let Some(t) = track_list {
                *out_tracks = Box::into_raw(t);
            }
            *out_boxes = Box::into_raw(box_list);
            Ok(())
        })
    }
}

fn to_c_track(t: &edgefirst_tracker::TrackInfo) -> EfDecoderTrack {
    let [xmin, ymin, xmax, ymax] = t.tracked_location;
    EfDecoderTrack {
        uuid: *t.uuid.as_bytes(),
        xmin,
        ymin,
        xmax,
        ymax,
        count: t.count,
        created: t.created,
        last_updated: t.last_updated,
    }
}

/// Free a mask list. Freeing `NULL` is a no-op.
///
/// # Safety
/// `l` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_segmentation_list_free(l: *mut EfSegmentationList) {
    unsafe {
        shield_void(|| {
            if !l.is_null() {
                drop(Box::from_raw(l));
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::last_error::outcome;

    #[test]
    fn params_can_be_created_and_freed() {
        unsafe {
            let p = ef_decoder_params_new();
            assert!(!p.is_null());
            ef_decoder_params_free(p);
            ef_decoder_params_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn every_scalar_setter_rejects_a_null_handle() {
        unsafe {
            let n = std::ptr::null_mut();
            assert_eq!(
                outcome(ef_decoder_params_set_score_threshold(n, 0.5)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_decoder_params_set_iou_threshold(n, 0.5)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_decoder_params_set_pre_nms_top_k(n, 10)),
                libc::EINVAL
            );
            assert_eq!(outcome(ef_decoder_params_set_max_det(n, 10)), libc::EINVAL);
            assert_eq!(
                outcome(ef_decoder_params_set_input_dims(n, 640, 640)),
                libc::EINVAL
            );
            assert_eq!(outcome(ef_decoder_params_set_nms(n, 1)), libc::EINVAL);
            assert_eq!(
                outcome(ef_decoder_params_set_multi_label(n, 1)),
                libc::EINVAL
            );
        }
    }

    #[test]
    fn an_unknown_nms_mode_is_refused() {
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_nms(p, 0), 0);
            assert_eq!(ef_decoder_params_set_nms(p, 3), 0);
            assert_eq!(outcome(ef_decoder_params_set_nms(p, 99)), libc::EINVAL);
            ef_decoder_params_free(p);
        }
    }

    #[test]
    fn multi_label_setter_accepts_zero_and_one_only() {
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_multi_label(p, 1), 0);
            assert_eq!(ef_decoder_params_set_multi_label(p, 0), 0);
            assert_eq!(
                outcome(ef_decoder_params_set_multi_label(p, 2)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_decoder_params_set_multi_label(p, -1)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_decoder_params_set_multi_label(std::ptr::null_mut(), 1)),
                libc::EINVAL
            );
            ef_decoder_params_free(p);
        }
    }

    /// `(pre_nms_top_k, max_det)` of a decoder built from default params plus
    /// the given overrides.
    fn built_caps(
        metadata_multi_label: Option<bool>,
        multi_label: Option<i32>,
        pre_nms_top_k: Option<usize>,
    ) -> (usize, usize) {
        let mut cfg = serde_json::json!({
            "outputs": [{
                "decoder": "ultralytics",
                "type": "detection",
                "shape": [1, 84, 8400],
                "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 8400]]
            }]
        });
        if let Some(v) = metadata_multi_label {
            cfg["nms_multi_label"] = serde_json::json!(v);
        }
        let j = std::ffi::CString::new(cfg.to_string()).unwrap();
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            if let Some(v) = multi_label {
                assert_eq!(ef_decoder_params_set_multi_label(p, v), 0);
            }
            if let Some(v) = pre_nms_top_k {
                assert_eq!(ef_decoder_params_set_pre_nms_top_k(p, v), 0);
            }
            let d = ef_decoder_new(p);
            assert!(!d.is_null());
            let caps = (
                (*d).inner.pre_nms_top_k_for((*d).inner.multi_label()),
                (*d).inner.max_det,
            );
            ef_decoder_free(d);
            ef_decoder_params_free(p);
            caps
        }
    }

    #[test]
    fn default_caps_match_the_rust_builder() {
        assert_eq!(built_caps(None, None, None), (300, 300));
    }

    #[test]
    fn multi_label_raises_the_default_pre_nms_cap() {
        assert_eq!(built_caps(None, Some(1), None).0, 30_000);
        assert_eq!(built_caps(Some(true), None, None).0, 30_000);
        assert_eq!(built_caps(Some(true), Some(0), None).0, 300);
    }

    #[test]
    fn explicit_pre_nms_cap_wins() {
        assert_eq!(built_caps(None, Some(1), Some(500)).0, 500);
        assert_eq!(built_caps(Some(true), None, Some(0)).0, 0);
        assert_eq!(built_caps(None, None, Some(0)).0, 0);
    }

    /// Build from a one-output detection config, with optional metadata key
    /// and optional explicit setter value; report the decoder's setting.
    fn built_multi_label(metadata: Option<bool>, explicit: Option<i32>) -> bool {
        let mut cfg = serde_json::json!({
            "outputs": [{
                "decoder": "ultralytics",
                "type": "detection",
                "shape": [1, 84, 8400],
                "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 8400]]
            }]
        });
        if let Some(v) = metadata {
            cfg["nms_multi_label"] = serde_json::json!(v);
        }
        let j = std::ffi::CString::new(cfg.to_string()).unwrap();
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            if let Some(v) = explicit {
                assert_eq!(ef_decoder_params_set_multi_label(p, v), 0);
            }
            let d = ef_decoder_new(p);
            assert!(!d.is_null());
            let on = (*d).inner.multi_label();
            ef_decoder_free(d);
            ef_decoder_params_free(p);
            on
        }
    }

    #[test]
    fn multi_label_getter_reports_the_setting() {
        unsafe {
            assert_eq!(ef_decoder_multi_label(std::ptr::null()), -1);
        }
        assert!(built_multi_label(Some(true), None));
        let cfg = serde_json::json!({
            "outputs": [{
                "decoder": "ultralytics",
                "type": "detection",
                "shape": [1, 84, 8400],
                "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 8400]]
            }],
            "nms_multi_label": true
        });
        let j = std::ffi::CString::new(cfg.to_string()).unwrap();
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            let d = ef_decoder_new(p);
            assert_eq!(ef_decoder_multi_label(d), 1);
            ef_decoder_free(d);
            assert_eq!(ef_decoder_params_set_multi_label(p, 0), 0);
            let d = ef_decoder_new(p);
            assert_eq!(ef_decoder_multi_label(d), 0);
            ef_decoder_free(d);
            ef_decoder_params_free(p);
        }
    }

    #[test]
    fn multi_label_reaches_the_built_decoder() {
        assert!(!built_multi_label(None, None));
        assert!(built_multi_label(None, Some(1)));
        assert!(built_multi_label(Some(true), None));
        assert!(!built_multi_label(Some(true), Some(0)));
    }

    #[test]
    fn zero_input_dims_are_refused() {
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(
                outcome(ef_decoder_params_set_input_dims(p, 0, 640)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_decoder_params_set_input_dims(p, 640, 0)),
                libc::EINVAL
            );
            assert_eq!(ef_decoder_params_set_input_dims(p, 640, 640), 0);
            ef_decoder_params_free(p);
        }
    }

    #[test]
    fn exactly_one_configuration_source_is_required() {
        unsafe {
            let p = ef_decoder_params_new();
            assert!(ef_decoder_new(p).is_null(), "no config must not build");

            let j = std::ffi::CString::new("{}").unwrap();
            let y = std::ffi::CString::new("a: 1").unwrap();
            ef_decoder_params_set_config_json(p, j.as_ptr(), 0);
            ef_decoder_params_set_config_yaml(p, y.as_ptr(), 0);
            assert!(ef_decoder_new(p).is_null(), "two configs must not build");
            ef_decoder_params_free(p);
        }
    }

    #[test]
    fn a_config_string_can_be_length_delimited_or_nul_terminated() {
        unsafe {
            let p = ef_decoder_params_new();
            let json = b"{\"x\":1}extra";
            assert_eq!(
                ef_decoder_params_set_config_json(p, json.as_ptr() as *const c_char, 7),
                0
            );
            assert_eq!((*p).config_json.as_deref(), Some("{\"x\":1}"));
            ef_decoder_params_free(p);
        }
    }

    #[test]
    fn an_empty_mask_list_borrows_a_non_null_pointer() {
        unsafe {
            let mut l = EfSegmentationList {
                masks: Vec::new(),
                views: None,
                pins: Vec::new(),
            };
            set_errno(libc::EEXIST);
            assert!(!ef_segmentation_list_data(&mut l).is_null());
            assert_eq!(errno::errno().0, libc::EEXIST);
            set_errno(0);
            assert!(ef_segmentation_list_data(std::ptr::null_mut()).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
        }
    }

    #[test]
    fn empty_result_lists_behave() {
        unsafe {
            assert_eq!(ef_detect_box_list_len(std::ptr::null()), 0);
            assert!(ef_detect_box_list_data(std::ptr::null()).is_null());
            assert_eq!(ef_segmentation_list_len(std::ptr::null()), 0);
            let mut f = 0f32;
            assert_eq!(
                outcome(ef_segmentation_list_get_bbox(
                    std::ptr::null(),
                    0,
                    &mut f,
                    &mut f,
                    &mut f,
                    &mut f
                )),
                libc::EINVAL
            );
            ef_detect_box_list_free(std::ptr::null_mut());
            ef_segmentation_list_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn a_list_round_trips_a_detection() {
        unsafe {
            let l = ef_detect_box_list_new();
            assert!(!l.is_null());
            assert_eq!(ef_detect_box_list_len(l), 0);
            let b = EfDetectBox {
                xmin: 0.1,
                ymin: 0.2,
                xmax: 0.3,
                ymax: 0.4,
                score: 0.9,
                label: 7,
            };
            assert_eq!(ef_detect_box_list_push(l, &b), 0);
            assert_eq!(ef_detect_box_list_len(l), 1);
            let mut got = EfDetectBox::default();
            assert_eq!(ef_detect_box_list_get(l, 0, &mut got), 0);
            assert_eq!(got, b, "every field must survive, not just the box");
            ef_detect_box_list_free(l);
        }
    }

    #[test]
    fn an_out_of_range_index_is_an_error_not_a_read() {
        unsafe {
            let l = ef_detect_box_list_new();
            let mut got = EfDetectBox::default();
            assert_eq!(
                outcome(ef_detect_box_list_get(l, 0, &mut got)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_detect_box_list_get(l, usize::MAX, &mut got)),
                libc::EINVAL
            );
            ef_detect_box_list_free(l);
        }
    }

    #[test]
    fn null_arguments_to_the_list_family_are_errors_not_crashes() {
        unsafe {
            let b = EfDetectBox::default();
            let mut out = EfDetectBox::default();
            assert_eq!(
                outcome(ef_detect_box_list_push(std::ptr::null_mut(), &b)),
                libc::EINVAL
            );
            assert_eq!(ef_detect_box_list_len(std::ptr::null()), 0);
            assert_eq!(
                outcome(ef_detect_box_list_get(std::ptr::null(), 0, &mut out)),
                libc::EINVAL
            );
            let l = ef_detect_box_list_new();
            assert_eq!(
                outcome(ef_detect_box_list_push(l, std::ptr::null())),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_detect_box_list_get(l, 0, std::ptr::null_mut())),
                libc::EINVAL
            );
            ef_detect_box_list_free(l);
            ef_detect_box_list_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn data_and_len_describe_the_same_elements() {
        unsafe {
            let l = ef_detect_box_list_new();
            for i in 0..3u32 {
                let b = EfDetectBox {
                    xmin: i as f32,
                    label: i,
                    ..Default::default()
                };
                ef_detect_box_list_push(l, &b);
            }
            let n = ef_detect_box_list_len(l);
            let data = ef_detect_box_list_data(l);
            assert_eq!(n, 3);
            assert!(!data.is_null());
            for i in 0..n {
                let mut copied = EfDetectBox::default();
                ef_detect_box_list_get(l, i, &mut copied);
                assert_eq!(*data.add(i), copied, "element {i} disagrees");
            }
            ef_detect_box_list_free(l);
        }
    }

    #[test]
    fn an_empty_list_borrows_a_non_null_pointer() {
        unsafe {
            let l = ef_detect_box_list_new();
            assert!(!ef_detect_box_list_data(l).is_null());
            assert!(ef_detect_box_list_data(std::ptr::null()).is_null());
            ef_detect_box_list_free(l);
        }
    }

    #[test]
    fn decode_rejects_bad_arguments_rather_than_reading() {
        unsafe {
            let mut boxes: *mut EfDetectBoxList = std::ptr::null_mut();
            assert_eq!(
                outcome(ef_decoder_decode(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    &mut boxes,
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );
        }
    }

    #[test]
    fn repeated_decodes_do_not_grow_the_heap() {
        use edgefirst_tensor::{DType, TensorMemory};
        let cfg = serde_json::json!({
            "outputs": [{
                "decoder": "ultralytics",
                "type": "detection",
                "shape": [1, 84, 64],
                "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 64]]
            }]
        });
        let j = std::ffi::CString::new(cfg.to_string()).unwrap();
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            let d = ef_decoder_new(p);
            ef_decoder_params_free(p);
            assert!(!d.is_null());
            let t = TensorDyn::new(&[1, 84, 64], DType::F32, Some(TensorMemory::Mem), None)
                .unwrap()
                .into_raw();
            let outputs = [t as *const EfTensor];
            let n = 1000;
            let grown = crate::test_alloc::growth_over(n, || {
                let mut boxes: *mut EfDetectBoxList = std::ptr::null_mut();
                assert_eq!(
                    ef_decoder_decode(d, outputs.as_ptr(), 1, &mut boxes, std::ptr::null_mut()),
                    0
                );
                ef_detect_box_list_free(boxes);
            });
            assert!(grown < 1024, "heap grew {grown} bytes over {n} decodes");
            drop(TensorDyn::from_raw(t));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn detection_decode_refusal_is_eacces() {
        use edgefirst_tensor::{CpuAccess, DType, TensorMemory};
        let cfg = serde_json::json!({
            "outputs": [{
                "decoder": "ultralytics",
                "type": "detection",
                "shape": [1, 84, 64],
                "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 64]]
            }]
        });
        let j = std::ffi::CString::new(cfg.to_string()).unwrap();
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            let d = ef_decoder_new(p);
            ef_decoder_params_free(p);
            assert!(!d.is_null());
            let mut t =
                TensorDyn::new(&[1, 84, 64], DType::F32, Some(TensorMemory::Mem), None).unwrap();
            t.restrict_cpu_access(CpuAccess::Write);
            let t = t.into_raw();
            let outputs = [t as *const EfTensor];
            let mut boxes: *mut EfDetectBoxList = std::ptr::null_mut();
            assert_eq!(
                outcome(ef_decoder_decode(
                    d,
                    outputs.as_ptr(),
                    1,
                    &mut boxes,
                    std::ptr::null_mut()
                )),
                libc::EACCES
            );
            assert!(boxes.is_null());
            drop(TensorDyn::from_raw(t));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn a_freed_string_entry_point_exists_for_rust_allocations() {
        unsafe {
            ef_decoder_string_free(std::ptr::null_mut());
            let s = std::ffi::CString::new("model").unwrap().into_raw();
            ef_decoder_string_free(s);
        }
    }

    use crate::last_error::{last_message, set_errno};

    fn detection_decoder() -> *mut EfDecoder {
        let cfg = serde_json::json!({
            "outputs": [{
                "decoder": "ultralytics",
                "type": "detection",
                "shape": [1, 84, 64],
                "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 64]]
            }]
        });
        let j = std::ffi::CString::new(cfg.to_string()).unwrap();
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            let d = ef_decoder_new(p);
            ef_decoder_params_free(p);
            assert!(!d.is_null());
            d
        }
    }

    #[test]
    fn a_failing_call_reports_through_errno_and_the_last_error() {
        unsafe {
            assert_eq!(
                ef_detect_box_list_push(std::ptr::null_mut(), std::ptr::null()),
                -1
            );
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert!(last_message().starts_with("ef_detect_box_list_push"));
            assert_eq!(crate::last_error::ef_decoder_last_error_bytes(), 0);

            assert!(ef_decoder_new(std::ptr::null()).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            let p = ef_decoder_params_new();
            assert!(ef_decoder_new(p).is_null(), "no configuration source");
            assert_eq!(errno::errno().0, libc::EINVAL);
            let missing = std::ffi::CString::new("/nonexistent/model.json").unwrap();
            assert_eq!(ef_decoder_params_set_config_file(p, missing.as_ptr()), 0);
            assert!(ef_decoder_new(p).is_null());
            assert_eq!(errno::errno().0, libc::ENOENT);
            ef_decoder_params_free(p);
        }
    }

    #[test]
    fn a_count_or_length_of_zero_is_told_from_a_failure_by_errno() {
        unsafe {
            let l = ef_detect_box_list_new();
            set_errno(0);
            assert_eq!(ef_detect_box_list_len(l), 0);
            assert!(!ef_detect_box_list_data(l).is_null());
            assert_eq!(errno::errno().0, 0, "an empty list is not a failure");
            assert_eq!(ef_detect_box_list_len(std::ptr::null()), 0);
            assert_eq!(errno::errno().0, libc::EINVAL);
            set_errno(0);
            assert!(ef_detect_box_list_data(std::ptr::null()).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            ef_detect_box_list_free(l);
        }
    }

    #[test]
    fn a_success_leaves_errno_alone() {
        unsafe {
            set_errno(libc::EEXIST);
            let l = ef_detect_box_list_new();
            assert!(!l.is_null());
            assert_eq!(ef_detect_box_list_push(l, &EfDetectBox::default()), 0);
            assert_eq!(ef_detect_box_list_len(l), 1);
            assert_eq!(errno::errno().0, libc::EEXIST);
            ef_detect_box_list_free(l);
        }
    }

    #[test]
    fn a_decode_without_prototypes_returns_null_without_an_error() {
        use edgefirst_tensor::{DType, TensorMemory};
        unsafe {
            let d = detection_decoder();
            let t = TensorDyn::new(&[1, 84, 64], DType::F32, Some(TensorMemory::Mem), None)
                .unwrap()
                .into_raw();
            let outputs = [t as *const EfTensor];
            let mut boxes: *mut EfDetectBoxList = std::ptr::null_mut();
            set_errno(0);
            let proto = ef_decoder_decode_proto(d, outputs.as_ptr(), 1, &mut boxes);
            assert!(proto.is_null());
            assert_eq!(errno::errno().0, 0);
            assert!(!boxes.is_null());
            ef_detect_box_list_free(boxes);

            assert!(ef_decoder_decode_proto(d, outputs.as_ptr(), 0, &mut boxes).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            drop(TensorDyn::from_raw(t));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn the_tracked_decode_reports_bad_arguments_and_updates_the_tracker() {
        use edgefirst_tracker::Tracker;
        unsafe {
            let d = detection_decoder();
            let tracker = ef_decoder_tracker_new();
            assert!(!tracker.is_null());
            // One box at column 0: centre (0.5, 0.5), size 0.2, class 0 at 0.9.
            let mut values = vec![0f32; 84 * 64];
            for (feature, v) in [(0, 0.5), (1, 0.5), (2, 0.2), (3, 0.2), (4, 0.9)] {
                values[feature * 64] = v;
            }
            let t = TensorDyn::from(
                edgefirst_tensor::Tensor::<f32>::from_slice(&values, &[1, 84, 64]).unwrap(),
            )
            .into_raw();
            let outputs = [t as *const EfTensor];
            let mut boxes: *mut EfDetectBoxList = std::ptr::null_mut();
            let mut tracks: *mut EfDecoderTrackList = std::ptr::null_mut();
            assert_eq!(
                outcome(ef_decoder_decode_tracked(
                    d,
                    std::ptr::null_mut(),
                    0,
                    outputs.as_ptr(),
                    1,
                    &mut boxes,
                    std::ptr::null_mut(),
                    &mut tracks,
                )),
                libc::EINVAL
            );
            assert!(boxes.is_null() && tracks.is_null());
            assert_eq!(
                ef_decoder_decode_tracked(
                    d,
                    tracker,
                    1,
                    outputs.as_ptr(),
                    1,
                    &mut boxes,
                    std::ptr::null_mut(),
                    &mut tracks,
                ),
                0
            );
            assert!(!boxes.is_null() && !tracks.is_null());
            assert_eq!(ef_detect_box_list_len(boxes), 1);
            assert_eq!(ef_decoder_track_list_len(tracks), 1);
            let active = (*tracker).inner.get_active_tracks().unwrap();
            assert_eq!(active.len(), 1, "the tracker holds the frame's track");
            assert_eq!(active[0].info.last_updated, 1);
            ef_detect_box_list_free(boxes);
            ef_decoder_track_list_free(tracks);
            ef_decoder_tracker_free(tracker);
            drop(TensorDyn::from_raw(t));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn allocation_failures_map_to_enomem_and_other_errors_keep_their_codes() {
        let e = edgefirst_decoder::DecoderError::AllocationFailed { bytes: 123 };
        assert_eq!(decode_errno(&e), libc::ENOMEM);
        let e =
            edgefirst_decoder::DecoderError::Tensor(edgefirst_tensor::Error::AllocationFailed {
                bytes: 5,
            });
        assert_eq!(decode_errno(&e), libc::ENOMEM);
        assert_eq!(
            pin_errno(&edgefirst_tensor::Error::AllocationFailed { bytes: 5 }),
            libc::ENOMEM
        );
        assert_eq!(
            decode_errno(&edgefirst_decoder::DecoderError::InvalidConfig("x".into())),
            libc::EBADMSG
        );
    }

    #[test]
    fn null_proto_handles_are_refused() {
        unsafe {
            assert!(ef_proto_data_take_protos(std::ptr::null_mut()).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert_eq!(ef_proto_data_layout(std::ptr::null()), -1);
            assert_eq!(errno::errno().0, libc::EINVAL);
        }
    }

    #[test]
    fn a_normalized_boxes_query_that_the_config_does_not_answer_is_enodata() {
        unsafe {
            assert_eq!(ef_decoder_normalized_boxes(std::ptr::null()), -1);
            assert_eq!(errno::errno().0, libc::EINVAL);
            let d = detection_decoder();
            set_errno(0);
            assert_eq!(ef_decoder_normalized_boxes(d), -1);
            assert_eq!(errno::errno().0, libc::ENODATA);
            ef_decoder_free(d);
        }
    }

    #[test]
    fn io_errors_map_to_their_errno_and_out_of_memory_to_enomem() {
        use std::io::{Error, ErrorKind};
        assert_eq!(io_errno(&Error::from(ErrorKind::OutOfMemory)), libc::ENOMEM);
        assert_eq!(io_errno(&Error::from(ErrorKind::NotFound)), libc::ENOENT);
        assert_eq!(io_errno(&Error::from(ErrorKind::InvalidData)), libc::EILSEQ);
        assert_eq!(io_errno(&Error::from(ErrorKind::Other)), libc::EIO);
    }

    #[test]
    fn a_read_that_runs_out_of_memory_records_the_file_size() {
        let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"));
        let len = std::fs::metadata(path).unwrap().len() as usize;
        let e = std::io::Error::from(std::io::ErrorKind::OutOfMemory);
        assert_eq!(fail_read("read", path, &e), libc::ENOMEM);
        assert_eq!(
            unsafe { crate::last_error::ef_decoder_last_error_bytes() },
            len
        );
        let e = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert_eq!(fail_read("read", path, &e), libc::ENOENT);
        assert_eq!(
            unsafe { crate::last_error::ef_decoder_last_error_bytes() },
            0
        );
    }

    /// A `[h, w, c]` u8 mask tensor holding `values`, with the CPU access
    /// `access`.
    fn mask_tensor(
        shape: &[usize],
        values: &[u8],
        access: edgefirst_tensor::CpuAccess,
    ) -> TensorDyn {
        let mut t =
            TensorDyn::from(edgefirst_tensor::Tensor::<u8>::from_slice(values, shape).unwrap());
        t.restrict_cpu_access(access);
        t
    }

    fn segmentation(t: TensorDyn) -> Segmentation {
        Segmentation {
            xmin: 0.0,
            ymin: 0.0,
            xmax: 1.0,
            ymax: 1.0,
            segmentation: t,
        }
    }

    fn mask_list(masks: Vec<Segmentation>) -> EfSegmentationList {
        EfSegmentationList {
            masks,
            views: None,
            pins: Vec::new(),
        }
    }

    #[test]
    fn segmentation_to_mask_follows_its_contract() {
        use edgefirst_tensor::CpuAccess;
        unsafe {
            let values = [0u8, 200, 127, 128];
            let list = mask_list(vec![
                segmentation(mask_tensor(&[2, 2, 1], &values, CpuAccess::ReadWrite)),
                segmentation(mask_tensor(&[4], &values, CpuAccess::ReadWrite)),
                segmentation(mask_tensor(&[2, 2, 0], &[], CpuAccess::ReadWrite)),
                segmentation(mask_tensor(&[2, 2, 1], &values, CpuAccess::Write)),
            ]);
            let t = ef_segmentation_to_mask(&list, 0);
            assert!(!t.is_null());
            let mask = TensorDyn::from_raw(t);
            assert_eq!(mask.shape(), &[2, 2]);
            let pin = mask.pin_host(CpuAccess::Read).unwrap();
            assert_eq!(pin.as_slice(), &[0, 1, 0, 1]);
            drop(pin);
            drop(mask);

            for (l, index, code) in [
                (std::ptr::null(), 0, libc::EINVAL),
                (&raw const list, 4, libc::EINVAL),
                (&raw const list, 1, libc::EBADMSG),
                (&raw const list, 2, libc::EBADMSG),
                (&raw const list, 3, libc::EACCES),
            ] {
                set_errno(0);
                assert!(ef_segmentation_to_mask(l, index).is_null());
                assert_eq!(errno::errno().0, code, "index {index}");
            }

            let big = vec![200u8; 256 * 256];
            let list = mask_list(vec![segmentation(mask_tensor(
                &[256, 256, 1],
                &big,
                CpuAccess::ReadWrite,
            ))]);
            let refused = {
                let _armed = crate::test_alloc::fail_from(64 * 1024);
                set_errno(0);
                ef_segmentation_to_mask(&list, 0)
            };
            assert!(refused.is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            assert_eq!(crate::last_error::ef_decoder_last_error_bytes(), 256 * 256);
        }
    }

    #[test]
    fn segmentation_list_data_refuses_an_unreadable_mask_and_a_refused_view() {
        use edgefirst_tensor::CpuAccess;
        unsafe {
            let mut l = mask_list(vec![segmentation(mask_tensor(
                &[1, 1, 1],
                &[1],
                CpuAccess::Write,
            ))]);
            set_errno(0);
            assert!(ef_segmentation_list_data(&mut l).is_null());
            assert_eq!(errno::errno().0, libc::EACCES);

            let n = 2048;
            let masks = (0..n)
                .map(|_| segmentation(mask_tensor(&[1, 1, 1], &[1], CpuAccess::ReadWrite)))
                .collect();
            let mut l = mask_list(masks);
            let refused = {
                let _armed = crate::test_alloc::fail_from(64 * 1024);
                set_errno(0);
                ef_segmentation_list_data(&mut l)
            };
            assert!(refused.is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            assert_eq!(
                crate::last_error::ef_decoder_last_error_bytes(),
                n * std::mem::size_of::<EfSegmentation>()
            );
            let views = ef_segmentation_list_data(&mut l);
            assert!(!views.is_null(), "a refused call can be made again");
            assert_eq!((*views.add(n - 1)).width, 1);
        }
    }

    #[test]
    fn dequantize_follows_its_contract() {
        use edgefirst_tensor::{CpuAccess, DType, Tensor, TensorMemory};
        unsafe {
            let input = TensorDyn::from(Tensor::<u8>::from_slice(&[0, 10, 20, 30], &[4]).unwrap())
                .into_raw();
            let output = TensorDyn::new(&[4], DType::F32, Some(TensorMemory::Mem), None)
                .unwrap()
                .into_raw();
            assert_eq!(ef_dequantize(input, 0.5, 10, output), 0);
            let out = TensorDyn::from_raw(output);
            let pin = out.pin_host(CpuAccess::Read).unwrap();
            let f = std::slice::from_raw_parts(pin.as_slice().as_ptr() as *const f32, 4);
            assert_eq!(f, &[-5.0, 0.0, 5.0, 10.0]);
            drop(pin);
            let output = out.into_raw();

            let f32_in = TensorDyn::new(&[4], DType::F32, Some(TensorMemory::Mem), None)
                .unwrap()
                .into_raw();
            let u8_out = TensorDyn::new(&[4], DType::U8, Some(TensorMemory::Mem), None)
                .unwrap()
                .into_raw();
            let short_out = TensorDyn::new(&[3], DType::F32, Some(TensorMemory::Mem), None)
                .unwrap()
                .into_raw();
            let mut locked_in =
                TensorDyn::from(Tensor::<u8>::from_slice(&[0, 1, 2, 3], &[4]).unwrap());
            locked_in.restrict_cpu_access(CpuAccess::Write);
            let locked_in = locked_in.into_raw();
            let mut locked_out =
                TensorDyn::new(&[4], DType::F32, Some(TensorMemory::Mem), None).unwrap();
            locked_out.restrict_cpu_access(CpuAccess::Read);
            let locked_out = locked_out.into_raw();
            for (i, o, code) in [
                (std::ptr::null(), output, libc::EINVAL),
                (input as *const EfTensor, std::ptr::null_mut(), libc::EINVAL),
                (input, u8_out, libc::EINVAL),
                (f32_in, output, libc::EINVAL),
                (input, short_out, libc::EINVAL),
                (locked_in, output, libc::EACCES),
                (input, locked_out, libc::EACCES),
            ] {
                assert_eq!(outcome(ef_dequantize(i, 1.0, 0, o)), code);
            }
            for t in [
                input, output, f32_in, u8_out, short_out, locked_in, locked_out,
            ] {
                drop(TensorDyn::from_raw(t));
            }
        }
    }

    #[test]
    fn model_type_and_input_dims_follow_their_contracts() {
        unsafe {
            let d = detection_decoder();
            let name = ef_decoder_model_type(d);
            assert!(!name.is_null());
            assert!(!CStr::from_ptr(name).to_bytes().is_empty());
            ef_decoder_string_free(name);
            set_errno(0);
            assert!(ef_decoder_model_type(std::ptr::null()).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);

            let (mut w, mut h) = (7usize, 9usize);
            assert_eq!(
                outcome(ef_decoder_input_dims(d, &mut w, &mut h)),
                libc::ENODATA
            );
            assert_eq!(
                (w, h),
                (7, 9),
                "the out-parameters are unwritten on failure"
            );
            assert_eq!(
                outcome(ef_decoder_input_dims(std::ptr::null(), &mut w, &mut h)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_decoder_input_dims(d, std::ptr::null_mut(), &mut h)),
                libc::EINVAL
            );
            assert_eq!((w, h), (7, 9));
            ef_decoder_free(d);

            let cfg = serde_json::json!({
                "outputs": [{
                    "decoder": "ultralytics",
                    "type": "detection",
                    "shape": [1, 84, 64],
                    "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 64]]
                }]
            });
            let j = std::ffi::CString::new(cfg.to_string()).unwrap();
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            assert_eq!(ef_decoder_params_set_input_dims(p, 640, 480), 0);
            let d = ef_decoder_new(p);
            ef_decoder_params_free(p);
            assert!(!d.is_null());
            assert_eq!(ef_decoder_input_dims(d, &mut w, &mut h), 0);
            assert_eq!((w, h), (640, 480));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn a_track_list_follows_its_contract() {
        unsafe {
            let track = EfDecoderTrack {
                uuid: [7; 16],
                xmin: 0.1,
                ymin: 0.2,
                xmax: 0.3,
                ymax: 0.4,
                count: 2,
                created: 5,
                last_updated: 6,
            };
            let l = EfDecoderTrackList {
                tracks: vec![track],
            };
            set_errno(libc::EEXIST);
            assert_eq!(ef_decoder_track_list_len(&l), 1);
            assert_eq!(errno::errno().0, libc::EEXIST);
            set_errno(0);
            assert_eq!(ef_decoder_track_list_len(std::ptr::null()), 0);
            assert_eq!(errno::errno().0, libc::EINVAL);

            let mut out: EfDecoderTrack = std::mem::zeroed();
            assert_eq!(ef_decoder_track_list_get(&l, 0, &mut out), 0);
            assert_eq!(out.uuid, [7; 16]);
            assert_eq!((out.count, out.created, out.last_updated), (2, 5, 6));
            let mut untouched: EfDecoderTrack = std::mem::zeroed();
            for (list, index, o) in [
                (std::ptr::null(), 0, &raw mut untouched),
                (&raw const l, 1, &raw mut untouched),
                (&raw const l, 0, std::ptr::null_mut()),
            ] {
                assert_eq!(
                    outcome(ef_decoder_track_list_get(list, index, o)),
                    libc::EINVAL
                );
            }
            assert_eq!(
                untouched.uuid, [0; 16],
                "the out-parameter is unwritten on failure"
            );
        }
    }

    #[test]
    fn the_output_setters_follow_their_contracts() {
        unsafe {
            let p = ef_decoder_params_new();
            let shape = [1usize, 84, 64];
            let dims = [0u32, 4, 5];
            assert_eq!(
                ef_decoder_params_add_output(p, 0, 0, shape.as_ptr(), dims.as_ptr(), 3),
                0
            );
            assert_eq!(
                ef_decoder_params_add_output(p, 3, 0, shape.as_ptr(), std::ptr::null(), 3),
                1
            );
            let bad_dims = [0u32, 4, 99];
            for (pp, ty, dec, sh, dm, n) in [
                (
                    std::ptr::null_mut(),
                    0,
                    0,
                    shape.as_ptr(),
                    std::ptr::null(),
                    3,
                ),
                (p, 0, 0, std::ptr::null(), std::ptr::null(), 3),
                (p, 0, 0, shape.as_ptr(), std::ptr::null(), 0),
                (p, 99, 0, shape.as_ptr(), std::ptr::null(), 3),
                (p, 0, 99, shape.as_ptr(), std::ptr::null(), 3),
                (p, 0, 0, shape.as_ptr(), bad_dims.as_ptr(), 3),
            ] {
                set_errno(0);
                assert_eq!(ef_decoder_params_add_output(pp, ty, dec, sh, dm, n), -1);
                assert_eq!(errno::errno().0, libc::EINVAL);
            }
            assert_eq!((*p).outputs.len(), 2, "a refused output is not added");

            assert_eq!(ef_decoder_params_output_set_quantization(p, 0, 0.5, 3), 0);
            for (pp, i) in [(std::ptr::null_mut(), 0), (p, 2), (p, -1)] {
                assert_eq!(
                    outcome(ef_decoder_params_output_set_quantization(pp, i, 0.5, 3)),
                    libc::EINVAL
                );
            }

            assert_eq!(ef_decoder_params_output_set_normalized(p, 0, 1), 0);
            for (pp, i) in [(std::ptr::null_mut(), 0), (p, 1), (p, 2)] {
                assert_eq!(
                    outcome(ef_decoder_params_output_set_normalized(pp, i, 1)),
                    libc::EINVAL
                );
            }

            let anchors = [[1.0f32, 2.0]; 3];
            assert_eq!(
                ef_decoder_params_output_set_anchors(p, 0, anchors.as_ptr(), 3),
                0
            );
            for (pp, i, a) in [
                (std::ptr::null_mut(), 0, anchors.as_ptr()),
                (p, 0, std::ptr::null()),
                (p, 2, anchors.as_ptr()),
                (p, 1, anchors.as_ptr()),
            ] {
                assert_eq!(
                    outcome(ef_decoder_params_output_set_anchors(pp, i, a, 3)),
                    libc::EINVAL
                );
            }
            let many = vec![[0f32; 2]; 8192];
            let refused = {
                let _armed = crate::test_alloc::fail_from(64 * 1024);
                ef_decoder_params_output_set_anchors(p, 0, many.as_ptr(), many.len())
            };
            assert_eq!(outcome(refused), libc::ENOMEM);
            assert_eq!(crate::last_error::ef_decoder_last_error_bytes(), 8192 * 8);
            match &(&(*p).outputs)[0] {
                ConfigOutput::Detection(c) => {
                    assert_eq!(c.anchors.as_ref().map(Vec::len), Some(3), "kept on failure")
                }
                _ => panic!("output 0 is a detection"),
            }

            assert_eq!(ef_decoder_params_set_decoder_version(p, 1), 0);
            assert_eq!(
                outcome(ef_decoder_params_set_decoder_version(p, 99)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_decoder_params_set_decoder_version(
                    std::ptr::null_mut(),
                    1
                )),
                libc::EINVAL
            );
            ef_decoder_params_free(p);
        }
    }

    #[test]
    fn a_proto_tensor_can_be_taken_once() {
        use edgefirst_tensor::{DType, TensorMemory};
        unsafe {
            let tensor =
                || TensorDyn::new(&[2], DType::F32, Some(TensorMemory::Mem), None).unwrap();
            let mut proto = EfProtoData {
                protos: Some(tensor()),
                mask_coefficients: Some(tensor()),
                layout: ProtoLayout::Nhwc,
            };
            let take: [unsafe extern "C" fn(*mut EfProtoData) -> *mut EfTensor; 2] = [
                ef_proto_data_take_protos,
                ef_proto_data_take_mask_coefficients,
            ];
            for f in take {
                let t = f(&mut proto);
                assert!(!t.is_null());
                drop(TensorDyn::from_raw(t));
                set_errno(0);
                assert!(f(&mut proto).is_null());
                assert_eq!(errno::errno().0, libc::ENOENT);
                set_errno(0);
                assert!(f(std::ptr::null_mut()).is_null());
                assert_eq!(errno::errno().0, libc::EINVAL);
            }
        }
    }
}
