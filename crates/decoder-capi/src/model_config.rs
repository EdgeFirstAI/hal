// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Model configuration discovery: a model's schema, labels and input
//! preprocessing from what it carries, with the source of each value.
//!
//! The preprocessing is exported as an `ef_preprocess_spec` (declared in
//! `edgefirst/detect.h`).

use std::ffi::{c_char, c_int, CStr};
use std::path::PathBuf;

use edgefirst_decoder::model_config::{
    resolve_model_config, ConfigField, ModelConfigError, ModelOverrides, ResolvedModelConfig,
};
use edgefirst_decoder_abi::EfPreprocessSpec;
use edgefirst_tensor::PreprocessSpec;

use crate::decode::{alloc_c_string, io_errno};
use crate::infer::{set_err, to_json_c_string, EfInferSignals};
use crate::last_error::{
    echo, fail_alloc, fail_sized, fail_with, invalid, shield_ptr, shield_status, shield_void,
};

/// Overrides applied after every discovered source. Build with
/// [`ef_model_overrides_new`], free with [`ef_model_overrides_free`].
pub struct EfModelOverrides {
    inner: ModelOverrides,
}

/// A resolved model configuration. Free with [`ef_model_config_free`].
pub struct EfModelConfig {
    inner: ResolvedModelConfig,
}

/// The errno for a failed resolution.
fn config_errno(e: &ModelConfigError) -> c_int {
    use ModelConfigError as E;
    match e {
        E::Io { source, .. } => io_errno(source),
        E::Schema(edgefirst_decoder::DecoderError::AllocationFailed { .. })
        | E::Schema(edgefirst_decoder::DecoderError::Tensor(
            edgefirst_tensor::Error::AllocationFailed { .. },
        )) => libc::ENOMEM,
        E::Container(_) | E::InvalidField { .. } | E::Infer(_) | E::Schema(_) => libc::EBADMSG,
        E::NotSupported { .. } | E::UnsupportedArchitecture(_) => libc::ENOTSUP,
        E::Unresolved { .. } => libc::ENODATA,
        E::LabelCountMismatch { .. } => libc::ERANGE,
        _ => libc::EINVAL,
    }
}

/// The byte count a failed resolution could not allocate, 0 when it was not
/// an allocation failure.
fn config_bytes(e: &ModelConfigError) -> usize {
    use edgefirst_decoder::DecoderError as D;
    match e {
        ModelConfigError::Io { path, source }
            if source.kind() == std::io::ErrorKind::OutOfMemory =>
        {
            crate::decode::file_len(path)
        }
        ModelConfigError::Schema(
            D::AllocationFailed { bytes }
            | D::Tensor(edgefirst_tensor::Error::AllocationFailed { bytes }),
        ) => *bytes,
        _ => 0,
    }
}

/// Record a failed resolution, write its message to `err_out` and return its
/// `errno`.
///
/// # Safety
/// `err_out` must be `NULL` or writable.
unsafe fn config_fail(e: &ModelConfigError, err_out: *mut *mut c_char) -> c_int {
    let msg = match e {
        ModelConfigError::Io { path, source } => {
            format!("cannot read {}: {source}", echo(&path.to_string_lossy()))
        }
        _ => e.to_string(),
    };
    // SAFETY: the caller's contract.
    unsafe { set_err(err_out, &msg) };
    fail_sized(config_errno(e), &msg, config_bytes(e))
}

/// `lines` joined by newlines, as a string the caller frees with
/// `ef_decoder_string_free`.
fn join_lines(lines: &[String], what: &str) -> Result<*mut c_char, c_int> {
    let need = lines
        .iter()
        .try_fold(lines.len().saturating_sub(1), |n, l| n.checked_add(l.len()))
        .ok_or_else(|| fail_alloc(what, usize::MAX))?;
    let mut joined = String::new();
    if joined.try_reserve_exact(need).is_err() {
        return Err(fail_alloc(what, need));
    }
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            joined.push('\n');
        }
        joined.push_str(l);
    }
    alloc_c_string(&joined, what)
}

/// `msg` with each caller string in `echoes` cut to its [`echo`].
fn bound_echoes<'a>(msg: &'a str, echoes: &[&str]) -> std::borrow::Cow<'a, str> {
    let mut out = std::borrow::Cow::Borrowed(msg);
    for s in echoes {
        let cut = echo(s);
        if cut.len() < s.len() && out.contains(s) {
            out = std::borrow::Cow::Owned(out.replace(s, cut));
        }
    }
    out
}

/// Read a NUL-terminated path; bytes as-is on Unix, UTF-8 elsewhere.
///
/// # Safety
/// `p` must be `NULL` or NUL-terminated.
unsafe fn read_path(p: *const c_char) -> Option<PathBuf> {
    if p.is_null() {
        return None;
    }
    // SAFETY: the caller's contract.
    let c = unsafe { CStr::from_ptr(p) };
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(PathBuf::from(std::ffi::OsStr::from_bytes(c.to_bytes())))
    }
    #[cfg(not(unix))]
    {
        c.to_str().ok().map(PathBuf::from)
    }
}

/// New empty overrides.
///
/// @return the overrides, or `NULL` with `errno` set.
#[no_mangle]
pub extern "C" fn ef_model_overrides_new() -> *mut EfModelOverrides {
    shield_ptr(|| {
        Ok(Box::into_raw(Box::new(EfModelOverrides {
            inner: ModelOverrides::new(),
        })))
    })
}

/// Free overrides. `NULL` is a no-op.
///
/// # Safety
/// `o` must be `NULL` or have come from [`ef_model_overrides_new`].
#[no_mangle]
pub unsafe extern "C" fn ef_model_overrides_free(o: *mut EfModelOverrides) {
    shield_void(|| {
        if !o.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(o) });
        }
    })
}

/// Set the override named `key` from its string form:
///
/// | key | values |
/// |---|---|
/// | `task` | `detect`, `segment`, `semantic` |
/// | `normalize` | `unsigned`, `signed`, `raw`, `imagenet`, or `R,G,B/R,G,B` (mean/std on 0-1 values) |
/// | `resize` | `stretch`, `letterbox`, `letterbox-center`, `letterbox-topleft` |
/// | `decode` | `accurate`, `fast` |
/// | `labels` | comma-separated non-empty class names, e.g. `background,person` |
///
/// A bare `letterbox` follows the model family's convention.
/// `ef_model_config_describe` prints these keys in the same grammar.
/// `ef_model_config_resolve` checks the number of `labels` only against a
/// class count the model's outputs state (`ERANGE` when it differs);
/// end-to-end detections and class maps state none, so any number is
/// accepted there and the caller checks it.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument, an
/// unknown key or a value outside the key's grammar, `*err_out` (when
/// `err_out` is not `NULL`) then receiving a message listing the accepted
/// forms, freed with `ef_decoder_string_free`; `ENOMEM` when an allocation
/// fails. The overrides are unchanged on failure. A caught internal error
/// leaves `*err_out` untouched and `ef_decoder_last_error_message()` reads
/// `internal error`.
///
/// # Safety
/// `o` must be `NULL` or live; `key` and `value` `NULL` or NUL-terminated;
/// `err_out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_model_overrides_set(
    o: *mut EfModelOverrides,
    key: *const c_char,
    value: *const c_char,
    err_out: *mut *mut c_char,
) -> c_int {
    shield_status(|| {
        const WHAT: &str = "ef_model_overrides_set";
        // SAFETY: the caller's contract.
        let Some(o) = (unsafe { o.as_mut() }) else {
            unsafe { set_err(err_out, "null overrides handle") };
            return Err(invalid(&format!("{WHAT}: null overrides")));
        };
        // SAFETY: the caller's contract.
        let (key, value) = match (unsafe { crate::decode::read_str(key, 0, WHAT) }, unsafe {
            crate::decode::read_str(value, 0, WHAT)
        }) {
            (Ok(k), Ok(v)) => (k, v),
            (Err(code), _) | (_, Err(code)) => {
                let msg = if code == libc::ENOMEM {
                    "cannot allocate memory for the override"
                } else {
                    "override key and value must be non-null UTF-8 strings"
                };
                unsafe { set_err(err_out, msg) };
                return Err(code);
            }
        };
        // ABORT: clones the overrides, whose labels are sized by the caller's
        // earlier calls; aborts when the clone cannot be allocated.
        let mut next = o.inner.clone();
        match next.set(&key, &value) {
            Ok(()) => {
                o.inner = next;
                Ok(())
            }
            Err(e) => {
                let full = e.to_string();
                let msg = bound_echoes(&full, &[&value, value.trim(), &key, key.trim()]);
                // SAFETY: the caller's contract.
                unsafe { set_err(err_out, &msg) };
                Err(invalid(&format!("{WHAT}: {msg}")))
            }
        }
    })
}

/// Resolve the configuration of the model at `path` from, in order: an
/// `edgefirst.json` embedded in it, `edgefirst.json`/`labels.txt` beside it,
/// Hugging Face configs embedded in it, `config.json` and
/// `preprocessor_config.json` beside it, Ultralytics metadata in `signals`,
/// Hugging Face input/output names in `signals`, and the defaults; then
/// `overrides`. Each source fills only what the ones before it left unset.
///
/// `signals` (`NULL` for none) are the model's tensors as the runtime
/// reports them, built as for `ef_infer_ultralytics_schema`; a Hugging Face
/// config needs them to build a schema. `overrides` may be `NULL`.
///
/// @return the configuration, or `NULL` with `errno` set and, when `err_out`
/// is not `NULL`, a message in `*err_out` freed with `ef_decoder_string_free`
/// (initialise it to `NULL`; it is untouched on success): `ENOMEM` when an
/// allocation fails, `ENOENT` when the
/// file does not exist, `ENODATA` when nothing configures a required piece
/// (the message names it and the override that supplies it), `EBADMSG` for a malformed
/// container or configuration file, `ENOTSUP` for a configuration the
/// library cannot run, `ERANGE` for a `labels` override that names a
/// different number of classes than the model has, `EINVAL` for a `NULL`
/// path or another override that does not apply, otherwise the errno of the
/// failed read. A caught internal error leaves `*err_out` untouched and
/// `ef_decoder_last_error_message()` reads `internal error`.
///
/// # Safety
/// `path` must be `NULL` or NUL-terminated; `signals` and `overrides` `NULL`
/// or live; `err_out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_resolve(
    path: *const c_char,
    signals: *const EfInferSignals,
    overrides: *const EfModelOverrides,
    err_out: *mut *mut c_char,
) -> *mut EfModelConfig {
    shield_ptr(|| {
        let fail = |code: c_int, msg: &str| {
            // SAFETY: the caller's contract.
            unsafe { set_err(err_out, msg) };
            fail_with(code, msg)
        };
        // SAFETY: the caller's contract.
        let Some(path) = (unsafe { read_path(path) }) else {
            return Err(fail(libc::EINVAL, "null or non-UTF-8 model path"));
        };
        // SAFETY: the caller's contract.
        let signals = unsafe { signals.as_ref() }.map(EfInferSignals::to_signals);
        let empty = ModelOverrides::new();
        // SAFETY: the caller's contract.
        let overrides = unsafe { overrides.as_ref() }.map_or(&empty, |o| &o.inner);
        match resolve_model_config(&path, signals, overrides) {
            Ok(inner) => Ok(Box::into_raw(Box::new(EfModelConfig { inner }))),
            // SAFETY: the caller's contract.
            Err(e) => Err(unsafe { config_fail(&e, err_out) }),
        }
    })
}

/// Free a configuration. `NULL` is a no-op.
///
/// # Safety
/// `c` must be `NULL` or have come from [`ef_model_config_resolve`].
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_free(c: *mut EfModelConfig) {
    shield_void(|| {
        if !c.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(c) });
        }
    })
}

/// Render a string view of a live configuration; `NULL` with `errno` `EINVAL`
/// for a `NULL` handle.
///
/// # Safety
/// `c` must be `NULL` or live.
unsafe fn string_view(
    what: &str,
    c: *const EfModelConfig,
    f: impl FnOnce(&ResolvedModelConfig) -> Result<*mut c_char, c_int>,
) -> *mut c_char {
    shield_ptr(|| {
        // SAFETY: the caller's contract.
        let Some(c) = (unsafe { c.as_ref() }) else {
            return Err(invalid(&format!("{what}: null configuration")));
        };
        f(&c.inner)
    })
}

/// The output schema as `edgefirst.json` schema v2 JSON, ready for
/// `ef_decoder_params_set_config_json`. Its `input.preprocessing` carries
/// the resolved values when the schema has an input. Freed with
/// `ef_decoder_string_free`; `NULL` for a `NULL` handle.
///
/// @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
/// handle; `EIO` when it cannot be serialized; `ENOMEM` when it cannot be
/// allocated.
///
/// # Safety
/// `c` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_schema_json(c: *const EfModelConfig) -> *mut c_char {
    unsafe {
        string_view("ef_model_config_schema_json", c, |c| {
            to_json_c_string(&c.schema, "ef_model_config_schema_json")
        })
    }
}

/// The class labels as a JSON array of strings in channel order, `[]` when
/// no source names them. Leading and trailing whitespace is trimmed from
/// every source, and a source with unusable names is ignored with a note.
/// Freed with `ef_decoder_string_free`; `NULL` for a `NULL` handle.
///
/// @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
/// handle; `EIO` when it cannot be serialized; `ENOMEM` when it cannot be
/// allocated.
///
/// # Safety
/// `c` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_labels_json(c: *const EfModelConfig) -> *mut c_char {
    unsafe {
        string_view("ef_model_config_labels_json", c, |c| {
            to_json_c_string(&c.labels, "ef_model_config_labels_json")
        })
    }
}

/// A one-line summary of the model. Freed with `ef_decoder_string_free`;
/// `NULL` for a `NULL` handle.
///
/// @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
/// handle; `ENOMEM` when it cannot be allocated.
///
/// # Safety
/// `c` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_description(c: *const EfModelConfig) -> *mut c_char {
    unsafe {
        string_view("ef_model_config_description", c, |c| {
            alloc_c_string(&c.description, "ef_model_config_description")
        })
    }
}

/// One line per resolved value with its source, newline-separated, for
/// logging, e.g. `resize=stretch [preprocessor_config.json]`. Freed
/// with `ef_decoder_string_free`; `NULL` for a `NULL` handle.
///
/// @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
/// handle; `ENOMEM` when it cannot be allocated.
///
/// # Safety
/// `c` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_describe(c: *const EfModelConfig) -> *mut c_char {
    unsafe {
        string_view("ef_model_config_describe", c, |c| {
            join_lines(&c.describe(), "ef_model_config_describe")
        })
    }
}

/// Deviations and skipped files worth logging, newline-separated; empty when
/// there are none. Freed with `ef_decoder_string_free`; `NULL` for a `NULL`
/// handle.
///
/// @return the string, or `NULL` with `errno` set: `EINVAL` for a `NULL`
/// handle; `ENOMEM` when it cannot be allocated.
///
/// # Safety
/// `c` must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_notes(c: *const EfModelConfig) -> *mut c_char {
    unsafe {
        string_view("ef_model_config_notes", c, |c| {
            join_lines(&c.notes, "ef_model_config_notes")
        })
    }
}

/// Write a value read from a live configuration to `out`.
///
/// # Safety
/// `c` must be `NULL` or live; `out` `NULL` or writable.
unsafe fn code_view<T>(
    what: &str,
    c: *const EfModelConfig,
    out: *mut T,
    f: impl FnOnce(&ResolvedModelConfig) -> Option<T>,
) -> c_int {
    shield_status(|| {
        // SAFETY: the caller's contract.
        let (Some(c), false) = (unsafe { c.as_ref() }, out.is_null()) else {
            return Err(invalid(&format!("{what}: null argument")));
        };
        match f(&c.inner) {
            Some(code) => {
                // SAFETY: checked non-null; the caller's contract.
                unsafe { *out = code };
                Ok(())
            }
            None => Err(fail_with(
                libc::ENOENT,
                &format!("{what}: the configuration has no value"),
            )),
        }
    })
}

/// The model family: an `EF_MODEL_FAMILY_*` code.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` argument.
///
/// # Safety
/// `c` must be `NULL` or live; `out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_family(c: *const EfModelConfig, out: *mut u32) -> c_int {
    unsafe { code_view("ef_model_config_family", c, out, |c| Some(c.family.code())) }
}

/// What the outputs decode to: an `EF_MODEL_TASK_*` code.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` argument.
///
/// # Safety
/// `c` must be `NULL` or live; `out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_task(c: *const EfModelConfig, out: *mut u32) -> c_int {
    unsafe { code_view("ef_model_config_task", c, out, |c| Some(c.task.code())) }
}

/// The semantic decode mode: an `EF_DECODE_MODE_*` code.
///
/// @return 0, or -1 with `errno` set: `ENOENT` for a model with no semantic
/// output; `EINVAL` for a `NULL` argument.
///
/// # Safety
/// `c` must be `NULL` or live; `out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_decode_mode(
    c: *const EfModelConfig,
    out: *mut u32,
) -> c_int {
    unsafe {
        code_view("ef_model_config_decode_mode", c, out, |c| {
            c.decode_mode.map(|m| m.code())
        })
    }
}

/// Where the value of `field` (an `EF_CONFIG_FIELD_*` code) came from:
/// `*source_out` receives an `EF_CONFIG_SOURCE_*` code and, when
/// `detail_out` is not `NULL`, `*detail_out` the file or field it was read
/// from or the reason for a guess (freed with `ef_decoder_string_free`), or
/// `NULL` when there is none. Neither is written on failure.
///
/// @return 0, or -1 with `errno` set: `ENOENT` for a field with no value
/// (such as the decode mode of a detection model); `EINVAL` for a `NULL`
/// argument or unknown field; `ENOMEM` when `*detail_out` cannot be
/// allocated.
///
/// # Safety
/// `c` must be `NULL` or live; `source_out` `NULL` or writable; `detail_out`
/// `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_source(
    c: *const EfModelConfig,
    field: u32,
    source_out: *mut u32,
    detail_out: *mut *mut c_char,
) -> c_int {
    shield_status(|| {
        const WHAT: &str = "ef_model_config_source";
        // SAFETY: the caller's contract.
        let (Some(c), false) = (unsafe { c.as_ref() }, source_out.is_null()) else {
            return Err(invalid(&format!("{WHAT}: null argument")));
        };
        let Some(field) = ConfigField::from_code(field) else {
            return Err(invalid(&format!("{WHAT}: unknown field")));
        };
        let Some(p) = c.inner.source(field) else {
            return Err(fail_with(
                libc::ENOENT,
                &format!("{WHAT}: the field has no value"),
            ));
        };
        let detail = match (detail_out.is_null(), p.detail.as_deref()) {
            (false, Some(text)) => alloc_c_string(text, WHAT)?,
            _ => std::ptr::null_mut(),
        };
        // SAFETY: checked non-null; the caller's contract.
        unsafe { *source_out = p.source.code() };
        if !detail_out.is_null() {
            // SAFETY: checked non-null; the caller's contract.
            unsafe { *detail_out = detail };
        }
        Ok(())
    })
}

/// Hugging Face `do_reduce_labels`: `*out` is 1 when the reference dataset
/// drops its background class and shifts the rest down, else 0. Reported,
/// not applied.
///
/// @return 0, or -1 with `errno` set: `ENOENT` when no source says; `EINVAL`
/// for a `NULL` argument.
///
/// # Safety
/// `c` must be `NULL` or live; `out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_reduce_labels(
    c: *const EfModelConfig,
    out: *mut c_int,
) -> c_int {
    unsafe {
        code_view("ef_model_config_reduce_labels", c, out, |c| {
            c.reduce_labels.map(c_int::from)
        })
    }
}

/// The C layout of `spec`.
fn spec_to_c(spec: &PreprocessSpec) -> EfPreprocessSpec {
    let (width, height) = spec
        .size
        .and_then(|(w, h)| Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?)))
        .unwrap_or((0, 0));
    EfPreprocessSpec {
        width,
        height,
        fit: spec.fit.code(),
        placement: spec.placement.code(),
        pad_space: spec.pad_space.code(),
        pad: spec.pad,
        mean: spec.normalization.mean(),
        std: spec.normalization.std(),
        interpolation: spec.interpolation.code(),
    }
}

/// The model's input preprocessing, for `ef_convert_options_from_spec` in
/// libedgefirst_image. Its interpolation is the reference pipeline's; the
/// image library runs bicubic and area as bilinear, and
/// `ef_model_config_notes` says so.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` argument.
///
/// # Safety
/// `c` must be `NULL` or live; `out` `NULL` or valid for writes.
#[no_mangle]
pub unsafe extern "C" fn ef_model_config_preprocessing(
    c: *const EfModelConfig,
    out: *mut EfPreprocessSpec,
) -> c_int {
    unsafe {
        code_view("ef_model_config_preprocessing", c, out, |c| {
            Some(spec_to_c(&c.preprocessing))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codes::{EfConfigField, EfConfigSource, EfModelFamily, EfModelSource, EfModelTask};
    use crate::decode::{
        ef_decoder_free, ef_decoder_new, ef_decoder_params_free, ef_decoder_params_new,
        ef_decoder_params_set_config_json, ef_decoder_string_free,
    };
    use crate::infer::{
        ef_infer_signals_add_input, ef_infer_signals_add_output, ef_infer_signals_free,
        ef_infer_signals_new,
    };
    use crate::last_error::outcome;
    use crate::semantic::ef_decoder_semantic_classes;
    use edgefirst_decoder_abi::{EfFit, EfInterpolation, EfLetterboxPlacement, EfPadSpace};
    use std::ffi::CString;

    /// A model file with SegFormer-B0 ADE20k Hugging Face configs beside it,
    /// in a directory of its own.
    struct Sidecar {
        dir: PathBuf,
        model: CString,
    }

    impl Sidecar {
        fn new(tag: &str) -> Self {
            let hub =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/hf/segformer-512");
            let dir =
                std::env::temp_dir().join(format!("ef_model_config-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            for name in ["config.json", "preprocessor_config.json"] {
                std::fs::copy(hub.join(name), dir.join(name)).unwrap();
            }
            let model = dir.join("model.bin");
            std::fs::write(&model, b"not a container").unwrap();
            let model = CString::new(model.to_str().unwrap()).unwrap();
            Self { dir, model }
        }
    }

    impl Drop for Sidecar {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// The tensors a runtime reports for SegFormer-B0 at 512x512.
    fn segformer_signals() -> *mut EfInferSignals {
        let f32 = edgefirst_tensor::DType::F32.code();
        let input = CString::new("pixel_values").unwrap();
        let output = CString::new("logits").unwrap();
        unsafe {
            let s = ef_infer_signals_new(EfModelSource::Onnx as u32);
            let ishape = [1usize, 3, 512, 512];
            let oshape = [1usize, 150, 128, 128];
            assert_eq!(
                ef_infer_signals_add_input(s, input.as_ptr(), ishape.as_ptr(), 4, f32),
                0
            );
            assert_eq!(
                ef_infer_signals_add_output(
                    s,
                    output.as_ptr(),
                    oshape.as_ptr(),
                    4,
                    f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    0
                ),
                0
            );
            s
        }
    }

    fn take(s: *mut c_char) -> String {
        assert!(!s.is_null());
        let out = unsafe { CStr::from_ptr(s) }.to_str().unwrap().to_owned();
        unsafe { ef_decoder_string_free(s) };
        out
    }

    fn resolve(
        model: &CStr,
        signals: *const EfInferSignals,
        overrides: *const EfModelOverrides,
    ) -> Result<*mut EfModelConfig, (c_int, String)> {
        let mut err: *mut c_char = std::ptr::null_mut();
        errno::set_errno(errno::Errno(0));
        let c = unsafe { ef_model_config_resolve(model.as_ptr(), signals, overrides, &mut err) };
        if c.is_null() {
            let code = errno::errno().0;
            Err((code, take(err)))
        } else {
            assert!(err.is_null(), "err_out is untouched on success");
            Ok(c)
        }
    }

    fn spec(c: *const EfModelConfig) -> EfPreprocessSpec {
        let mut out = EfPreprocessSpec::default();
        assert_eq!(unsafe { ef_model_config_preprocessing(c, &mut out) }, 0);
        out
    }

    #[test]
    fn a_sidecar_segformer_resolves_to_a_semantic_model() {
        let side = Sidecar::new("segformer");
        let signals = segformer_signals();
        let c = resolve(&side.model, signals, std::ptr::null()).unwrap();
        unsafe {
            ef_infer_signals_free(signals);
            let mut code = u32::MAX;
            assert_eq!(ef_model_config_family(c, &mut code), 0);
            assert_eq!(code, EfModelFamily::HuggingFace as u32);
            assert_eq!(ef_model_config_task(c, &mut code), 0);
            assert_eq!(code, EfModelTask::Semantic as u32);
            assert_eq!(ef_model_config_decode_mode(c, &mut code), 0);
            assert_eq!(code, crate::codes::EfDecodeMode::Accurate as u32);
            let mut reduce = -1;
            assert_eq!(ef_model_config_reduce_labels(c, &mut reduce), 0);
            assert_eq!(reduce, 1);

            let mut detail: *mut c_char = std::ptr::null_mut();
            assert_eq!(
                ef_model_config_source(
                    c,
                    EfConfigField::Normalization as u32,
                    &mut code,
                    &mut detail
                ),
                0
            );
            assert_eq!(code, EfConfigSource::SidecarHf as u32);
            assert_eq!(take(detail), "preprocessor_config.json");
            assert_eq!(
                outcome(ef_model_config_source(
                    c,
                    99,
                    &mut code,
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );

            let labels = take(ef_model_config_labels_json(c));
            let labels: Vec<String> = serde_json::from_str(&labels).unwrap();
            assert_eq!(labels.len(), 150);
            assert!(!take(ef_model_config_description(c)).is_empty());
            let describe = take(ef_model_config_describe(c));
            assert!(
                describe.lines().any(|l| l.starts_with("normalize=")),
                "{describe}"
            );
            let _ = take(ef_model_config_notes(c));

            let s = spec(c);
            assert_eq!((s.width, s.height), (512, 512));
            assert_eq!(s.fit, EfFit::Stretch as u32);
            assert_eq!(s.pad_space, EfPadSpace::Pixel as u32);
            assert_eq!(s.interpolation, EfInterpolation::Bilinear as u32);
            let imagenet = edgefirst_tensor::Normalization::imagenet();
            assert_eq!((s.mean, s.std), (imagenet.mean(), imagenet.std()));

            // The schema builds a decoder with the model's semantic output.
            let schema = ef_model_config_schema_json(c);
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, schema, 0), 0);
            ef_decoder_string_free(schema);
            let d = ef_decoder_new(p);
            ef_decoder_params_free(p);
            assert!(!d.is_null());
            let mut classes = 0usize;
            assert_eq!(ef_decoder_semantic_classes(d, &mut classes), 0);
            assert_eq!(classes, 150);
            ef_decoder_free(d);
            ef_model_config_free(c);
        }
    }

    #[test]
    fn overrides_apply_last_and_are_recorded() {
        let side = Sidecar::new("overrides");
        let signals = segformer_signals();
        let o = ef_model_overrides_new();
        let set = |k: &str, v: &str| {
            let (k, v) = (CString::new(k).unwrap(), CString::new(v).unwrap());
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe { ef_model_overrides_set(o, k.as_ptr(), v.as_ptr(), &mut err) };
            (rc, (!err.is_null()).then(|| take(err)))
        };
        assert_eq!(set("resize", "letterbox-topleft"), (0, None));
        assert_eq!(set("decode", "fast"), (0, None));
        let (rc, msg) = set("resize", "fill");
        assert_eq!(outcome(rc), libc::EINVAL);
        assert!(
            msg.unwrap().contains("letterbox-topleft"),
            "lists the accepted forms"
        );
        let (rc, msg) = set("colour", "red");
        assert_eq!(outcome(rc), libc::EINVAL);
        assert!(msg.unwrap().contains("unknown override"));
        let c = resolve(&side.model, signals, o).unwrap();
        unsafe {
            let s = spec(c);
            assert_eq!(s.fit, EfFit::Letterbox as u32);
            assert_eq!(s.placement, EfLetterboxPlacement::TopLeft as u32);
            let mut code = u32::MAX;
            assert_eq!(
                ef_model_config_source(
                    c,
                    EfConfigField::Resize as u32,
                    &mut code,
                    std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(code, EfConfigSource::Override as u32);
            assert_eq!(ef_model_config_decode_mode(c, &mut code), 0);
            assert_eq!(code, crate::codes::EfDecodeMode::Fast as u32);
            ef_model_config_free(c);
            ef_model_overrides_free(o);
            ef_model_overrides_free(std::ptr::null_mut());
            ef_infer_signals_free(signals);
        }
    }

    #[test]
    fn joined_lines_are_allocated_fallibly() {
        let lines = ["a".repeat(40_000), "b".repeat(40_000)];
        let joined = take(join_lines(&lines, "join").unwrap());
        assert_eq!(joined.len(), 80_001);
        assert_eq!(joined.as_bytes()[40_000], b'\n');
        assert_eq!(take(join_lines(&[], "join").unwrap()), "");

        let refused = {
            let _armed = crate::test_alloc::fail_from(64 * 1024);
            join_lines(&lines, "join")
        };
        assert_eq!(refused, Err(libc::ENOMEM));
        assert_eq!(
            unsafe { crate::last_error::ef_decoder_last_error_bytes() },
            80_001
        );
    }

    #[test]
    fn a_caller_string_is_echoed_in_at_most_64_bytes() {
        let bounded = |msg: &str, echoed: &str| {
            assert!(msg.contains(&echoed[..64]), "{msg}");
            assert!(!msg.contains(&echoed[..65]), "{msg}");
        };
        let o = ef_model_overrides_new();
        let (long_value, long_key) = ("y".repeat(4096), "z".repeat(4096));
        for (k, v, echoed) in [
            ("resize", long_value.as_str(), long_value.as_str()),
            (long_key.as_str(), "stretch", long_key.as_str()),
        ] {
            let (k, v) = (CString::new(k).unwrap(), CString::new(v).unwrap());
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe { ef_model_overrides_set(o, k.as_ptr(), v.as_ptr(), &mut err) };
            assert_eq!(outcome(rc), libc::EINVAL);
            bounded(&take(err), echoed);
            bounded(&crate::last_error::last_message(), echoed);
        }
        unsafe { ef_model_overrides_free(o) };

        let path = format!("/nonexistent/{}", "p".repeat(4096));
        let c_path = CString::new(path.as_str()).unwrap();
        let (_, msg) = resolve(&c_path, std::ptr::null(), std::ptr::null()).unwrap_err();
        bounded(&msg, &path);
        bounded(&crate::last_error::last_message(), &path);
    }

    #[test]
    fn failures_set_errno_and_a_message() {
        let side = Sidecar::new("failures");
        let (code, msg) = resolve(&side.model, std::ptr::null(), std::ptr::null()).unwrap_err();
        assert_eq!(
            code,
            libc::ENODATA,
            "a Hugging Face config needs signals: {msg}"
        );
        assert!(!msg.is_empty());
        let missing = CString::new(side.dir.join("absent.onnx").to_str().unwrap()).unwrap();
        let (code, _) = resolve(&missing, std::ptr::null(), std::ptr::null()).unwrap_err();
        assert_eq!(code, libc::ENOENT);
        unsafe {
            let mut err: *mut c_char = std::ptr::null_mut();
            let c = ef_model_config_resolve(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut err,
            );
            assert!(c.is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            ef_decoder_string_free(err);
            // A NULL err_out is allowed.
            assert!(ef_model_config_resolve(
                missing.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut()
            )
            .is_null());
            ef_model_config_free(std::ptr::null_mut());
            assert!(ef_model_config_schema_json(std::ptr::null()).is_null());
            let mut code = 0;
            assert_eq!(
                outcome(ef_model_config_task(std::ptr::null(), &mut code)),
                libc::EINVAL
            );
        }
    }

    #[test]
    fn preprocessing_refuses_null() {
        let side = Sidecar::new("preprocess");
        let signals = segformer_signals();
        let c = resolve(&side.model, signals, std::ptr::null()).unwrap();
        unsafe {
            ef_infer_signals_free(signals);
            assert_eq!(
                outcome(ef_model_config_preprocessing(c, std::ptr::null_mut())),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_model_config_preprocessing(
                    std::ptr::null(),
                    &mut EfPreprocessSpec::default()
                )),
                libc::EINVAL
            );
            ef_model_config_free(c);
        }
    }

    #[test]
    fn a_nul_in_a_string_is_replaced() {
        let s = alloc_c_string("a\0b", "test").unwrap();
        assert_eq!(take(s), "a\u{FFFD}b");
    }

    #[test]
    fn the_error_codes_follow_the_error_kind() {
        let e = ModelConfigError::Override("x".into());
        assert_eq!(config_errno(&e), libc::EINVAL);
        let e = ModelConfigError::LabelCountMismatch {
            expected: 2,
            found: 1,
        };
        assert_eq!(config_errno(&e), libc::ERANGE);
        let e = ModelConfigError::UnsupportedArchitecture("detr".into());
        assert_eq!(config_errno(&e), libc::ENOTSUP);
        let e = ModelConfigError::Container("x".into());
        assert_eq!(config_errno(&e), libc::EBADMSG);
        let e = ModelConfigError::Unresolved {
            missing: "x".into(),
            overrides: "y".into(),
        };
        assert_eq!(config_errno(&e), libc::ENODATA);
        let e = ModelConfigError::Io {
            path: "x".into(),
            source: std::io::ErrorKind::IsADirectory.into(),
        };
        assert_eq!(config_errno(&e), libc::EISDIR);
    }

    #[test]
    fn a_nested_tensor_allocation_failure_is_enomem() {
        let e = ModelConfigError::Schema(edgefirst_decoder::DecoderError::Tensor(
            edgefirst_tensor::Error::AllocationFailed { bytes: 9 },
        ));
        assert_eq!(config_errno(&e), libc::ENOMEM);
    }

    #[test]
    fn a_resolution_that_ran_out_of_memory_records_its_size() {
        use edgefirst_decoder::DecoderError as D;
        let schema = ModelConfigError::Schema(D::AllocationFailed { bytes: 77 });
        let nested =
            ModelConfigError::Schema(D::Tensor(edgefirst_tensor::Error::AllocationFailed {
                bytes: 9,
            }));
        for (e, bytes) in [(schema, 77), (nested, 9)] {
            assert_eq!(config_bytes(&e), bytes);
            let code = unsafe { config_fail(&e, std::ptr::null_mut()) };
            assert_eq!(code, libc::ENOMEM);
            assert_eq!(
                unsafe { crate::last_error::ef_decoder_last_error_bytes() },
                bytes
            );
        }

        let path = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"));
        let len = std::fs::metadata(&path).unwrap().len() as usize;
        let io = ModelConfigError::Io {
            path,
            source: std::io::Error::from(std::io::ErrorKind::OutOfMemory),
        };
        assert_eq!(
            unsafe { config_fail(&io, std::ptr::null_mut()) },
            libc::ENOMEM
        );
        assert_eq!(
            unsafe { crate::last_error::ef_decoder_last_error_bytes() },
            len
        );

        let other = ModelConfigError::Override("x".into());
        assert_eq!(
            unsafe { config_fail(&other, std::ptr::null_mut()) },
            libc::EINVAL
        );
        assert_eq!(
            unsafe { crate::last_error::ef_decoder_last_error_bytes() },
            0
        );
    }
}
