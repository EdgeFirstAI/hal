// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! C API for Ultralytics schema inference from raw model I/O signals.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int};

use edgefirst_decoder::schema::{DType, Quantization};
use edgefirst_decoder::{
    infer_ultralytics_schema, InferredSchema, ModelSignals, ModelSource, TensorInfo,
};
use edgefirst_tensor::alloc::{try_push, try_to_vec};

use crate::decode::{alloc_c_string, read_str, tf};
use crate::last_error::{fail_with, invalid, shield_ptr, shield_status, shield_void};

/// Raw model I/O signals, accumulated field by field.
pub struct EfInferSignals {
    signals: ModelSignals,
}

impl EfInferSignals {
    /// The accumulated signals as the decoder takes them by value.
    pub(crate) fn to_signals(&self) -> ModelSignals {
        // ABORT: clones the signals' tensors and metadata, sized by the
        // caller's earlier calls; aborts when the clone cannot be allocated.
        self.signals.clone()
    }
}

/// An inferred Ultralytics schema. Its JSON views are rendered on demand by
/// [`ef_inferred_schema_json`]/[`ef_inferred_schema_labels_json`].
pub struct EfInferredSchema {
    inner: InferredSchema,
}

/// Maps an `EF_DTYPE_*` code (`edgefirst/tensor.h`) to the model I/O dtype.
/// `u64` and `f64` are not model I/O dtypes and map to `None`.
pub(crate) fn dtype_from(code: u32) -> Option<DType> {
    DType::from_code(code)
}

/// Create empty signals for a model read from `source`, an
/// `EF_MODEL_SOURCE_*` code.
///
/// @return the signals, or `NULL` with `errno` set: `EINVAL` for an
///         unrecognized source; `ENOMEM` when an allocation fails.
#[no_mangle]
pub extern "C" fn ef_infer_signals_new(source: u32) -> *mut EfInferSignals {
    shield_ptr(|| {
        let Some(source) = ModelSource::from_code(source) else {
            return Err(invalid("ef_infer_signals_new: unknown model source"));
        };
        Ok(Box::into_raw(Box::new(EfInferSignals {
            signals: ModelSignals {
                source,
                inputs: Vec::new(),
                outputs: Vec::new(),
                metadata: BTreeMap::new(),
            },
        })))
    })
}

/// Free signals. Freeing `NULL` is a no-op.
///
/// # Safety
/// `s` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_infer_signals_free(s: *mut EfInferSignals) {
    unsafe {
        shield_void(|| {
            if !s.is_null() {
                drop(Box::from_raw(s));
            }
        })
    }
}

/// Run a setter, rejecting a null handle.
unsafe fn with_signals<F>(what: &'static str, s: *mut EfInferSignals, body: F) -> c_int
where
    F: FnOnce(&mut EfInferSignals) -> Result<(), c_int>,
{
    unsafe {
        shield_status(|| {
            let Some(s) = s.as_mut() else {
                return Err(invalid(&format!("{what}: null signals")));
            };
            body(s)
        })
    }
}

/// Append an input tensor. `dtype` is an `EF_DTYPE_*` code from
/// `edgefirst/tensor.h` (`EF_INFER_DTYPE_*` are aliases of them); `u64`,
/// `f64` and unknown codes are `EINVAL`.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a null or
///         invalid argument; `ENOMEM` when an allocation fails.
///
/// # Safety
/// `name` must be NUL-terminated; `shape` must point to `rank` sizes.
#[no_mangle]
pub unsafe extern "C" fn ef_infer_signals_add_input(
    s: *mut EfInferSignals,
    name: *const c_char,
    shape: *const usize,
    rank: usize,
    dtype: u32,
) -> c_int {
    const WHAT: &str = "ef_infer_signals_add_input";
    unsafe {
        with_signals(WHAT, s, |s| {
            if shape.is_null() || rank == 0 {
                return Err(invalid(&format!("{WHAT}: null shape or zero rank")));
            }
            let name = read_str(name, 0, WHAT)?;
            let Some(dtype) = dtype_from(dtype) else {
                return Err(invalid(&format!("{WHAT}: unsupported dtype {dtype}")));
            };
            let shape = try_to_vec(std::slice::from_raw_parts(shape, rank)).map_err(tf(WHAT))?;
            try_push(
                &mut s.signals.inputs,
                TensorInfo {
                    name,
                    shape,
                    dtype,
                    quantization: None,
                },
            )
            .map_err(tf(WHAT))
        })
    }
}

/// Append an output tensor, with optional quantization.
///
/// `quant_len` is `0` for an unquantized tensor or `1` for per-tensor
/// quantization; `scale` and `zero_point` (when non-NULL) each carry
/// `quant_len` entries. `zero_point` may be `NULL` for symmetric
/// quantization.
///
/// A `quant_len` above `1` describes per-channel quantization, which this
/// setter accepts and [`ef_infer_ultralytics_schema`] then refuses with a
/// message naming the tensor.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a null or
///         invalid argument (including a nonzero `quant_len` with a `NULL`
///         `scale`); `ENOMEM` when an allocation fails.
///
/// # Safety
/// `name` must be NUL-terminated; `shape` must point to `rank` sizes;
/// `scale`/`zero_point` must point to `quant_len` elements when non-NULL.
#[no_mangle]
pub unsafe extern "C" fn ef_infer_signals_add_output(
    s: *mut EfInferSignals,
    name: *const c_char,
    shape: *const usize,
    rank: usize,
    dtype: u32,
    scale: *const f32,
    zero_point: *const i32,
    quant_len: usize,
) -> c_int {
    const WHAT: &str = "ef_infer_signals_add_output";
    unsafe {
        with_signals(WHAT, s, |s| {
            if quant_len > 0 && scale.is_null() {
                return Err(invalid(&format!("{WHAT}: quantization without a scale")));
            }
            if shape.is_null() || rank == 0 {
                return Err(invalid(&format!("{WHAT}: null shape or zero rank")));
            }
            let name = read_str(name, 0, WHAT)?;
            let Some(dtype) = dtype_from(dtype) else {
                return Err(invalid(&format!("{WHAT}: unsupported dtype {dtype}")));
            };
            let quantization = if quant_len == 0 {
                None
            } else {
                let scale =
                    try_to_vec(std::slice::from_raw_parts(scale, quant_len)).map_err(tf(WHAT))?;
                let zero_point = if zero_point.is_null() {
                    None
                } else {
                    Some(
                        try_to_vec(std::slice::from_raw_parts(zero_point, quant_len))
                            .map_err(tf(WHAT))?,
                    )
                };
                Some(Quantization {
                    scale,
                    zero_point,
                    axis: None,
                    dtype: Some(dtype),
                })
            };
            let shape = try_to_vec(std::slice::from_raw_parts(shape, rank)).map_err(tf(WHAT))?;
            try_push(
                &mut s.signals.outputs,
                TensorInfo {
                    name,
                    shape,
                    dtype,
                    quantization,
                },
            )
            .map_err(tf(WHAT))
        })
    }
}

/// Insert a metadata key/value pair, as captured verbatim from the model's
/// container format (ONNX `metadata_props`, TFLite `metadata.json`,
/// CoreML's own metadata alongside Ultralytics' props).
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a null handle
///         or unreadable string; `ENOMEM` when an allocation fails.
///
/// # Safety
/// `key` and `value` must be NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ef_infer_signals_add_metadata(
    s: *mut EfInferSignals,
    key: *const c_char,
    value: *const c_char,
) -> c_int {
    const WHAT: &str = "ef_infer_signals_add_metadata";
    unsafe {
        with_signals(WHAT, s, |s| {
            let key = read_str(key, 0, WHAT)?;
            let value = read_str(value, 0, WHAT)?;
            s.signals.metadata.insert(key, value);
            Ok(())
        })
    }
}

/// Writes `msg` into `*err_out` when `err_out` is non-NULL, freed by the
/// caller with [`crate::decode::ef_decoder_string_free`]. A message that
/// cannot be allocated leaves `*err_out` untouched.
///
/// # Safety
/// `err_out` must be `NULL` or writable.
pub(crate) unsafe fn set_err(err_out: *mut *mut c_char, msg: &str) {
    unsafe {
        if err_out.is_null() {
            return;
        }
        if let Ok(c) = alloc_c_string(msg, "error message") {
            *err_out = c;
        }
    }
}

/// Infer an Ultralytics schema from accumulated signals.
///
/// @return the schema, or `NULL` with `errno` set: `EINVAL` for a `NULL`
///         handle; `EBADMSG` for metadata that cannot be interpreted. When
///         `err_out` is non-NULL, `*err_out` is set to a message the caller
///         frees with `ef_decoder_string_free`. A caught internal error
///         leaves `*err_out` untouched and `ef_decoder_last_error_message()`
///         reads `internal error`.
///
/// Initialize the `char *` to `NULL` before calling: `*err_out` is left
/// untouched on success and when the message cannot be written. Detect
/// failure from the returned handle, and test `*err_out` separately before
/// reading it:
///
/// ```c
/// char *err = NULL;
/// ef_inferred_schema *r = ef_infer_ultralytics_schema(s, &err);
/// if (!r) {
///     fprintf(stderr, "%s\n", err ? err : "(no message)");
///     ef_decoder_string_free(err); // freeing NULL is a no-op
/// }
/// ```
///
/// # Safety
/// `s` must be `NULL` or a live handle from this library; `err_out` must be
/// `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_infer_ultralytics_schema(
    s: *const EfInferSignals,
    err_out: *mut *mut c_char,
) -> *mut EfInferredSchema {
    unsafe {
        shield_ptr(|| {
            let Some(s) = s.as_ref() else {
                let code = invalid("ef_infer_ultralytics_schema: null signals");
                set_err(err_out, "null signals handle");
                return Err(code);
            };
            match infer_ultralytics_schema(&s.signals) {
                Ok(inner) => Ok(Box::into_raw(Box::new(EfInferredSchema { inner }))),
                Err(e) => {
                    let msg = e.to_string();
                    set_err(err_out, &msg);
                    Err(fail_with(libc::EBADMSG, &msg))
                }
            }
        })
    }
}

/// Grows `v` by `extra` bytes, reporting a refusal as
/// `io::ErrorKind::OutOfMemory`.
fn grow(v: &mut Vec<u8>, extra: usize) -> std::io::Result<()> {
    v.try_reserve(extra)
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::OutOfMemory))
}

/// An `io::Write` over a `Vec<u8>` that grows fallibly and remembers the
/// size of a refused growth.
#[derive(Default)]
struct TryVecWriter {
    buf: Vec<u8>,
    refused: usize,
}

impl std::io::Write for TryVecWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if let Err(e) = grow(&mut self.buf, data.len()) {
            self.refused = self.buf.len().saturating_add(data.len());
            return Err(e);
        }
        self.buf.extend(data.iter().copied());
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Record a failed serialization and return its `errno`: `ENOMEM` with
/// `refused` bytes when the writer ran out of memory, `EIO` otherwise.
fn json_failure(what: &str, e: &serde_json::Error, refused: usize) -> c_int {
    if e.is_io() && e.io_error_kind() == Some(std::io::ErrorKind::OutOfMemory) {
        return crate::last_error::fail_alloc(what, refused);
    }
    fail_with(libc::EIO, &format!("{what}: cannot serialize: {e}"))
}

#[cfg(test)]
thread_local! {
    /// Makes [`copy_capacity`] request an impossible capacity.
    static REFUSE_JSON_COPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The capacity to request for a copy of `len` bytes.
fn copy_capacity(len: usize) -> usize {
    #[cfg(test)]
    if REFUSE_JSON_COPY.with(std::cell::Cell::get) {
        return usize::MAX;
    }
    len
}

/// Serializes `v` to a NUL-terminated JSON string the caller frees with
/// `ef_decoder_string_free`.
pub(crate) fn to_json_c_string<T: serde::Serialize>(
    v: &T,
    what: &str,
) -> Result<*mut c_char, c_int> {
    let mut w = TryVecWriter::default();
    serde_json::to_writer(&mut w, v).map_err(|e| json_failure(what, &e, w.refused))?;
    let need = w.buf.len().saturating_add(1);
    let mut exact: Vec<u8> = Vec::new();
    if exact.try_reserve_exact(copy_capacity(need)).is_err() {
        return Err(crate::last_error::fail_alloc(what, need));
    }
    exact.extend(w.buf.iter().copied());
    exact.push(0);
    match std::ffi::CString::from_vec_with_nul(exact) {
        Ok(c) => Ok(c.into_raw()),
        Err(_) => Err(fail_with(libc::EIO, &format!("{what}: invalid string"))),
    }
}

/// The inferred schema as `edgefirst.json` schema v2 JSON.
///
/// @return the string, freed with `ef_decoder_string_free`, or `NULL` with
///         `errno` set: `EINVAL` for a `NULL` handle; `EIO` when it cannot
///         be serialized; `ENOMEM` when it cannot be allocated.
///
/// # Safety
/// `r` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_inferred_schema_json(r: *const EfInferredSchema) -> *mut c_char {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_inferred_schema_json";
            let Some(r) = r.as_ref() else {
                return Err(invalid(&format!("{WHAT}: null schema")));
            };
            to_json_c_string(&r.inner.schema, WHAT)
        })
    }
}

/// The inferred class labels as a JSON array of strings, in index order.
///
/// @return the string, freed with `ef_decoder_string_free`, or `NULL` with
///         `errno` set: `EINVAL` for a `NULL` handle; `EIO` when it cannot
///         be serialized; `ENOMEM` when it cannot be allocated.
///
/// # Safety
/// `r` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_inferred_schema_labels_json(r: *const EfInferredSchema) -> *mut c_char {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_inferred_schema_labels_json";
            let Some(r) = r.as_ref() else {
                return Err(invalid(&format!("{WHAT}: null schema")));
            };
            to_json_c_string(&r.inner.labels, WHAT)
        })
    }
}

/// A human-readable summary, e.g. "Ultralytics YOLO26 segment, 80 classes".
///
/// @return the string, freed with `ef_decoder_string_free`, or `NULL` with
///         `errno` set: `EINVAL` for a `NULL` handle; `ENOMEM` when it
///         cannot be allocated.
///
/// # Safety
/// `r` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_inferred_schema_description(r: *const EfInferredSchema) -> *mut c_char {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_inferred_schema_description";
            let Some(r) = r.as_ref() else {
                return Err(invalid(&format!("{WHAT}: null schema")));
            };
            alloc_c_string(&r.inner.description, WHAT)
        })
    }
}

/// Free an inferred schema. Freeing `NULL` is a no-op.
///
/// # Safety
/// `r` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_inferred_schema_free(r: *mut EfInferredSchema) {
    unsafe {
        shield_void(|| {
            if !r.is_null() {
                drop(Box::from_raw(r));
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};

    use super::*;
    use crate::codes::EfModelSource;
    use crate::last_error::outcome;

    /// Builds a synthetic Ultralytics `names` dict-repr string with `nc`
    /// classes.
    fn names_dict(nc: usize) -> CString {
        let body = (0..nc)
            .map(|i| format!("{i}: 'c{i}'"))
            .collect::<Vec<_>>()
            .join(", ");
        CString::new(format!("{{{body}}}")).unwrap()
    }

    /// Builds signals for the `yolov8n` fixture's shapes (see
    /// `crates/decoder/testdata/infer/yolov8n.signals.json`) through the
    /// extern "C" entry points, with the metadata keys `names`, `task` and
    /// `end2end`.
    unsafe fn yolov8n_signals() -> *mut EfInferSignals {
        unsafe {
            let s = ef_infer_signals_new(0); // onnx
            assert!(!s.is_null());

            let images = CString::new("images").unwrap();
            let input_shape: [usize; 4] = [1, 3, 640, 640];
            assert_eq!(
                ef_infer_signals_add_input(
                    s,
                    images.as_ptr(),
                    input_shape.as_ptr(),
                    input_shape.len(),
                    edgefirst_tensor::DType::F32.code(),
                ),
                0
            );

            let output0 = CString::new("output0").unwrap();
            let output_shape: [usize; 3] = [1, 84, 8400];
            assert_eq!(
                ef_infer_signals_add_output(
                    s,
                    output0.as_ptr(),
                    output_shape.as_ptr(),
                    output_shape.len(),
                    edgefirst_tensor::DType::F32.code(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0, // unquantized
                ),
                0
            );

            let names_key = CString::new("names").unwrap();
            let names_val = names_dict(80);
            assert_eq!(
                ef_infer_signals_add_metadata(s, names_key.as_ptr(), names_val.as_ptr()),
                0
            );
            let task_key = CString::new("task").unwrap();
            let task_val = CString::new("detect").unwrap();
            assert_eq!(
                ef_infer_signals_add_metadata(s, task_key.as_ptr(), task_val.as_ptr()),
                0
            );
            let e2e_key = CString::new("end2end").unwrap();
            let e2e_val = CString::new("False").unwrap();
            assert_eq!(
                ef_infer_signals_add_metadata(s, e2e_key.as_ptr(), e2e_val.as_ptr()),
                0
            );

            s
        }
    }

    #[test]
    fn infers_a_schema_for_yolov8n_shapes() {
        unsafe {
            let s = yolov8n_signals();
            let mut err: *mut c_char = std::ptr::null_mut();
            let r = ef_infer_ultralytics_schema(s, &mut err);
            assert!(!r.is_null(), "inference must succeed on valid signals");
            assert!(err.is_null(), "err_out must stay untouched on success");

            let schema_json = ef_inferred_schema_json(r);
            assert!(!schema_json.is_null());
            let json_str = CStr::from_ptr(schema_json).to_str().unwrap();
            let parsed = edgefirst_decoder::schema::SchemaV2::parse_json(json_str)
                .expect("ef_inferred_schema_json must produce parseable SchemaV2 JSON");
            assert_eq!(parsed.schema_version, 2);

            let labels_json = ef_inferred_schema_labels_json(r);
            assert!(!labels_json.is_null());
            let labels_str = CStr::from_ptr(labels_json).to_str().unwrap();
            let labels: Vec<String> = serde_json::from_str(labels_str).unwrap();
            assert_eq!(labels.len(), 80);

            let description = ef_inferred_schema_description(r);
            assert!(!description.is_null());
            let description_str = CStr::from_ptr(description).to_str().unwrap();
            assert!(!description_str.is_empty());

            crate::decode::ef_decoder_string_free(schema_json);
            crate::decode::ef_decoder_string_free(labels_json);
            crate::decode::ef_decoder_string_free(description);
            ef_inferred_schema_free(r);
            ef_infer_signals_free(s);
        }
    }

    #[test]
    fn empty_metadata_is_rejected_with_an_error_message() {
        unsafe {
            let s = ef_infer_signals_new(0);
            assert!(!s.is_null());
            let mut err: *mut c_char = std::ptr::null_mut();
            let r = ef_infer_ultralytics_schema(s, &mut err);
            assert!(
                r.is_null(),
                "empty metadata carries no Ultralytics signature"
            );
            assert!(!err.is_null(), "a failure must set err_out");
            let msg = CStr::from_ptr(err).to_str().unwrap();
            assert!(!msg.is_empty());
            crate::decode::ef_decoder_string_free(err);
            ef_infer_signals_free(s);
        }
    }

    #[test]
    fn a_null_signals_handle_is_rejected_not_read() {
        unsafe {
            let mut err: *mut c_char = std::ptr::null_mut();
            let r = ef_infer_ultralytics_schema(std::ptr::null(), &mut err);
            assert!(r.is_null());
            assert!(!err.is_null());
            crate::decode::ef_decoder_string_free(err);
        }
    }

    #[test]
    fn an_unrecognized_source_yields_null() {
        assert!(ef_infer_signals_new(99).is_null());
    }

    #[test]
    fn the_source_code_maps_coreml_and_rejects_out_of_range() {
        assert_eq!(
            ModelSource::from_code(EfModelSource::CoreMl as u32),
            Some(ModelSource::CoreMl)
        );
        assert!(ef_infer_signals_new(4).is_null());
    }

    #[test]
    fn every_setter_rejects_a_null_handle() {
        unsafe {
            let n = std::ptr::null_mut();
            let name = CString::new("x").unwrap();
            let shape: [usize; 1] = [1];
            assert_eq!(
                outcome(ef_infer_signals_add_input(
                    n,
                    name.as_ptr(),
                    shape.as_ptr(),
                    1,
                    0
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_infer_signals_add_output(
                    n,
                    name.as_ptr(),
                    shape.as_ptr(),
                    1,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_infer_signals_add_metadata(
                    n,
                    name.as_ptr(),
                    name.as_ptr()
                )),
                libc::EINVAL
            );
        }
    }

    #[test]
    fn an_unknown_dtype_code_is_refused() {
        unsafe {
            let s = ef_infer_signals_new(0);
            let name = CString::new("x").unwrap();
            let shape: [usize; 1] = [1];
            assert_eq!(
                outcome(ef_infer_signals_add_input(
                    s,
                    name.as_ptr(),
                    shape.as_ptr(),
                    1,
                    99
                )),
                libc::EINVAL
            );
            ef_infer_signals_free(s);
        }
    }

    #[test]
    fn the_dtype_code_is_the_tensor_dtype_code() {
        unsafe {
            let s = ef_infer_signals_new(EfModelSource::Onnx as u32);
            let name = CString::new("x").unwrap();
            let shape: [usize; 1] = [1];
            for &t in edgefirst_tensor::DType::all() {
                let want = DType::from_tensor_dtype(t);
                assert_eq!(dtype_from(t.code()), want, "{t:?}");
                let rc = ef_infer_signals_add_input(s, name.as_ptr(), shape.as_ptr(), 1, t.code());
                let expected = if want.is_some() { 0 } else { libc::EINVAL };
                assert_eq!(outcome(rc), expected, "EF_DTYPE code {} ({t:?})", t.code());
            }
            ef_infer_signals_free(s);
        }
    }

    #[test]
    fn the_header_infer_dtype_names_alias_the_tensor_dtype_codes() {
        let header = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/include/edgefirst/decoder.h"
        ))
        .expect("cbindgen wrote include/edgefirst/decoder.h");

        let expected = [
            ("EF_INFER_DTYPE_INT8", DType::Int8),
            ("EF_INFER_DTYPE_UINT8", DType::Uint8),
            ("EF_INFER_DTYPE_INT16", DType::Int16),
            ("EF_INFER_DTYPE_UINT16", DType::Uint16),
            ("EF_INFER_DTYPE_INT32", DType::Int32),
            ("EF_INFER_DTYPE_UINT32", DType::Uint32),
            ("EF_INFER_DTYPE_FLOAT16", DType::Float16),
            ("EF_INFER_DTYPE_FLOAT32", DType::Float32),
            ("EF_INFER_DTYPE_INT64", DType::Int64),
        ];
        assert_eq!(expected.len(), DType::all().len(), "name every model dtype");
        for (name, want) in expected {
            let line = header
                .lines()
                .find(|l| l.starts_with(&format!("#define {name} ")))
                .unwrap_or_else(|| panic!("decoder.h does not define {name}"));
            let target = line.rsplit(' ').next().expect("a value after the name");
            let tensor_name = target.strip_prefix("EF_DTYPE_").unwrap_or_else(|| {
                panic!("{name} must alias an EF_DTYPE_* enumerator, not `{target}`")
            });
            let tensor = edgefirst_tensor::DType::from_str_code(&tensor_name.to_lowercase())
                .unwrap_or_else(|| panic!("{target} is not a tensor dtype"));
            assert_eq!(
                DType::from_tensor_dtype(tensor),
                Some(want),
                "{name} aliases {target}, which is not {want:?}"
            );
        }
    }

    #[test]
    fn quantized_output_needs_a_scale_pointer() {
        unsafe {
            let s = ef_infer_signals_new(0);
            let name = CString::new("x").unwrap();
            let shape: [usize; 1] = [1];
            assert_eq!(
                outcome(ef_infer_signals_add_output(
                    s,
                    name.as_ptr(),
                    shape.as_ptr(),
                    1,
                    0,
                    std::ptr::null(), // scale is NULL
                    std::ptr::null(),
                    1, // but quant_len says per-tensor
                )),
                libc::EINVAL
            );
            ef_infer_signals_free(s);
        }
    }

    #[test]
    fn freeing_null_handles_is_a_no_op() {
        unsafe {
            ef_infer_signals_free(std::ptr::null_mut());
            ef_inferred_schema_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn the_json_writer_grows_fallibly_and_reports_a_refusal() {
        let mut v = Vec::new();
        assert!(grow(&mut v, 8).is_ok());
        let e = grow(&mut v, usize::MAX).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);

        use std::io::Write;
        let mut w = TryVecWriter::default();
        assert_eq!(w.write(b"abc").unwrap(), 3);
        assert_eq!(w.buf, b"abc");
    }

    #[test]
    fn a_serialization_that_runs_out_of_memory_is_enomem_with_its_size() {
        struct Refuse;
        impl std::io::Write for Refuse {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::OutOfMemory.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let e = serde_json::to_writer(Refuse, &["a"]).unwrap_err();
        assert_eq!(json_failure("json", &e, 4096), libc::ENOMEM);
        assert_eq!(
            unsafe { crate::last_error::ef_decoder_last_error_bytes() },
            4096
        );

        struct Bad;
        impl serde::Serialize for Bad {
            fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
                Err(serde::ser::Error::custom("bad"))
            }
        }
        let e = serde_json::to_writer(Vec::new(), &Bad).unwrap_err();
        assert_eq!(json_failure("json", &e, 0), libc::EIO);
    }

    #[test]
    fn a_json_view_is_a_nul_terminated_c_string() {
        let p = to_json_c_string(&vec!["a\u{0}b", "c"], "json").unwrap();
        let s = unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string();
        assert_eq!(s, r#"["a\u0000b","c"]"#);
        unsafe { crate::decode::ef_decoder_string_free(p) };
    }

    #[test]
    fn a_json_view_that_cannot_be_copied_is_enomem_with_its_size() {
        let v = vec!["a", "b"];
        let need = serde_json::to_string(&v).unwrap().len() + 1;
        REFUSE_JSON_COPY.with(|r| r.set(true));
        let refused = to_json_c_string(&v, "json");
        REFUSE_JSON_COPY.with(|r| r.set(false));
        assert_eq!(refused.unwrap_err(), libc::ENOMEM);
        assert_eq!(
            unsafe { crate::last_error::ef_decoder_last_error_bytes() },
            need
        );
        let p = to_json_c_string(&v, "json").unwrap();
        unsafe { crate::decode::ef_decoder_string_free(p) };
    }
}
