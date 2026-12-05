// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Semantic segmentation decode: a class map written into a caller tensor.

use std::ffi::c_int;

use edgefirst_decoder::schema::DecodeMode;
use edgefirst_decoder::semantic::SemanticOptions;
use edgefirst_tensor::TensorDyn;
use edgefirst_tensor_ffi::EfTensor;

use crate::decode::{borrow_outputs, refs_of, EfDecoder};
use crate::last_error::{fail, fail_with, invalid, shield_ptr, shield_status, shield_void};

/// Runtime options of a semantic decode. Build with
/// [`ef_semantic_options_new`], free with [`ef_semantic_options_free`].
pub struct EfSemanticOptions {
    inner: SemanticOptions,
}

/// New default options: the model's decode mode, content filling the model
/// input.
///
/// @return the options, or `NULL` with `errno` set.
#[no_mangle]
pub extern "C" fn ef_semantic_options_new() -> *mut EfSemanticOptions {
    shield_ptr(|| {
        Ok(Box::into_raw(Box::new(EfSemanticOptions {
            inner: SemanticOptions::new(),
        })))
    })
}

/// Free options from [`ef_semantic_options_new`]. `NULL` is a no-op.
///
/// # Safety
/// `o` must be `NULL` or a live handle, not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ef_semantic_options_free(o: *mut EfSemanticOptions) {
    shield_void(|| {
        if !o.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(o) });
        }
    })
}

/// Override the model's decode mode: an `EF_DECODE_MODE_*` code.
///
/// @return 0, or -1 with `errno` `EINVAL` for an unknown code or `NULL`.
///
/// # Safety
/// `o` must be `NULL` or a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_semantic_options_set_mode(
    o: *mut EfSemanticOptions,
    mode: u32,
) -> c_int {
    shield_status(|| {
        // SAFETY: the caller's contract.
        let Some(o) = (unsafe { o.as_mut() }) else {
            return Err(invalid("ef_semantic_options_set_mode: null options"));
        };
        let Some(mode) = DecodeMode::from_code(mode) else {
            return Err(invalid("ef_semantic_options_set_mode: unknown decode mode"));
        };
        o.inner = o.inner.with_mode(mode);
        Ok(())
    })
}

/// Where the image content sits in the model input, as normalized
/// `[xmin, ymin, xmax, ymax]`: the content region of the convert that made
/// the input (`ef_convert_options_content_region` in libedgefirst_image).
/// `NULL` clears it: the image fills the input.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` handle.
///
/// # Safety
/// `o` must be `NULL` or a live handle; `content_region` `NULL` or four
/// floats.
#[no_mangle]
pub unsafe extern "C" fn ef_semantic_options_set_content_region(
    o: *mut EfSemanticOptions,
    content_region: *const f32,
) -> c_int {
    shield_status(|| {
        // SAFETY: the caller's contract.
        let Some(o) = (unsafe { o.as_mut() }) else {
            return Err(invalid(
                "ef_semantic_options_set_content_region: null options",
            ));
        };
        // SAFETY: the caller's contract.
        o.inner.content_region = unsafe { content_region.cast::<[f32; 4]>().as_ref() }.copied();
        Ok(())
    })
}

/// Number of classes of the model's semantic output: the channel count, 2
/// for a single thresholded channel, 0 for a class map.
///
/// @return 0, or -1 with `errno` set: `ENOENT` when the model has no
///         semantic output; `EINVAL` for a `NULL` argument.
///
/// # Safety
/// `d` must be `NULL` or live; `out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_semantic_classes(
    d: *const EfDecoder,
    out: *mut usize,
) -> c_int {
    shield_status(|| {
        const WHAT: &str = "ef_decoder_semantic_classes";
        // SAFETY: the caller's contract.
        let (Some(d), false) = (unsafe { d.as_ref() }, out.is_null()) else {
            return Err(invalid(&format!("{WHAT}: null argument")));
        };
        match d.inner.semantic() {
            Some(s) => {
                // SAFETY: checked non-null; the caller's contract.
                unsafe { *out = s.classes() };
                Ok(())
            }
            None => Err(fail_with(
                libc::ENOENT,
                &format!("{WHAT}: the model has no semantic output"),
            )),
        }
    })
}

/// Decode the model's semantic segmentation output into `dst`, an `[H, W]`
/// class map of `EF_DTYPE_U8` (up to 256 classes) or `EF_DTYPE_U16`, at any
/// resolution. Each output pixel is mapped through the content region, so
/// letterbox padding is cropped and `dst` covers the original image.
///
/// `confidence`, when not `NULL`, receives the winning class's probability
/// as an `[H, W]` map of `EF_DTYPE_F32` or `EF_DTYPE_U8` (scaled to 255),
/// computed at the model's resolution and upsampled: approximate, for
/// overlays. `options` may be `NULL` for the defaults.
///
/// @return 0, or -1 with `errno` set: `ENOENT` when the model has no
///         semantic output; `EBADMSG` when the tensors do not match it or
///         cannot hold the result; `EACCES` when an output is not declared
///         CPU-readable or `dst`/`confidence` not CPU-writable; `ENOMEM`
///         when an allocation fails; `EINVAL` for a `NULL` argument.
///
/// # Safety
/// `outputs` must point to `count` live tensor handles; `dst` and
/// `confidence` (when not `NULL`) must be live handles distinct from them
/// and from each other; `options` `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_decoder_decode_semantic(
    d: *const EfDecoder,
    outputs: *const *const EfTensor,
    count: usize,
    dst: *mut EfTensor,
    confidence: *mut EfTensor,
    options: *const EfSemanticOptions,
) -> c_int {
    shield_status(|| {
        const WHAT: &str = "ef_decoder_decode_semantic";
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { d.as_ref() }) else {
            return Err(invalid(&format!("{WHAT}: null decoder")));
        };
        if outputs.is_null() || count == 0 || dst.is_null() {
            return Err(invalid(&format!("{WHAT}: null argument or zero count")));
        }
        if d.inner.semantic().is_none() {
            return Err(fail_with(
                libc::ENOENT,
                &format!("{WHAT}: the model has no semantic output"),
            ));
        }
        // SAFETY: the caller's contract.
        let borrowed = unsafe { borrow_outputs(outputs, count) }?;
        let refs = refs_of(&borrowed, WHAT)?;
        // SAFETY: live, distinct handles; the caller's contract.
        let mut dst = unsafe { TensorDyn::borrow_raw(dst) };
        let mut confidence = (!confidence.is_null())
            // SAFETY: as for `dst`.
            .then(|| unsafe { TensorDyn::borrow_raw(confidence) });
        // SAFETY: the caller's contract.
        let options = unsafe { options.as_ref() }
            .map(|o| o.inner)
            .unwrap_or_default();
        d.inner
            .decode_semantic(&refs, &mut dst, confidence.as_deref_mut(), &options)
            .map_err(|e| fail(WHAT, &e))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{
        ef_decoder_free, ef_decoder_new, ef_decoder_params_free, ef_decoder_params_new,
        ef_decoder_params_set_config_json,
    };
    use crate::last_error::outcome;
    use edgefirst_tensor::{CpuAccess, DType, TensorMemory};

    const SCHEMA: &str = r#"{
      "schema_version": 2,
      "outputs": [{
        "name": "logits", "type": "segmentation", "decoder": "semantic",
        "shape": [1, 3, 2, 3],
        "dshape": [{"batch": 1}, {"num_classes": 3}, {"height": 2}, {"width": 3}],
        "dtype": "float32", "decode_mode": "fast"
      }]
    }"#;

    fn decoder(json: &str) -> *mut EfDecoder {
        let j = std::ffi::CString::new(json).unwrap();
        unsafe {
            let p = ef_decoder_params_new();
            assert_eq!(ef_decoder_params_set_config_json(p, j.as_ptr(), 0), 0);
            let d = ef_decoder_new(p);
            ef_decoder_params_free(p);
            assert!(!d.is_null());
            d
        }
    }

    fn tensor(shape: &[usize], dtype: DType) -> TensorDyn {
        TensorDyn::new(shape, dtype, Some(TensorMemory::Mem), None).unwrap()
    }

    /// Class `x` wins column `x` of the 2x3 score map.
    fn diagonal_scores() -> TensorDyn {
        let t = tensor(&[1, 3, 2, 3], DType::F32);
        let pin = t.pin_host(CpuAccess::Write).unwrap();
        // SAFETY: the pin covers the tensor's 18 f32 elements.
        let v = unsafe { std::slice::from_raw_parts_mut(pin.as_mut_ptr().cast::<f32>(), 18) };
        v.fill(0.0);
        for k in 0..3 {
            for y in 0..2 {
                v[k * 6 + y * 3 + k] = 1.0;
            }
        }
        drop(pin);
        t
    }

    fn bytes(t: &TensorDyn, n: usize) -> Vec<u8> {
        let pin = t.pin_host(CpuAccess::Read).unwrap();
        // SAFETY: the pin covers at least `n` bytes.
        unsafe { std::slice::from_raw_parts(pin.as_mut_ptr(), n) }.to_vec()
    }

    #[test]
    fn options_reject_null_and_unknown_codes() {
        unsafe {
            let o = ef_semantic_options_new();
            assert!(!o.is_null());
            assert_eq!(ef_semantic_options_set_mode(o, 1), 0);
            assert_eq!(outcome(ef_semantic_options_set_mode(o, 2)), libc::EINVAL);
            assert_eq!(
                outcome(ef_semantic_options_set_mode(std::ptr::null_mut(), 0)),
                libc::EINVAL
            );
            let lb = [0.0f32, 0.0, 1.0, 0.5];
            assert_eq!(ef_semantic_options_set_content_region(o, lb.as_ptr()), 0);
            assert_eq!(
                ef_semantic_options_set_content_region(o, std::ptr::null()),
                0
            );
            assert_eq!(
                outcome(ef_semantic_options_set_content_region(
                    std::ptr::null_mut(),
                    lb.as_ptr()
                )),
                libc::EINVAL
            );
            ef_semantic_options_free(o);
            ef_semantic_options_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn decodes_into_caller_tensors() {
        unsafe {
            let d = decoder(SCHEMA);
            let mut classes = 0usize;
            assert_eq!(ef_decoder_semantic_classes(d, &mut classes), 0);
            assert_eq!(classes, 3);

            let scores = diagonal_scores().into_raw();
            let outputs = [scores as *const EfTensor];
            let dst = tensor(&[2, 6], DType::U8).into_raw();
            let conf = tensor(&[2, 6], DType::U8).into_raw();
            let o = ef_semantic_options_new();
            assert_eq!(
                ef_decoder_decode_semantic(d, outputs.as_ptr(), 1, dst, conf, o),
                0
            );
            let dst = TensorDyn::from_raw(dst);
            assert_eq!(bytes(&dst, 12), [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]);
            let conf = TensorDyn::from_raw(conf);
            // softmax max of logits (1, 0, 0): e / (e + 2) = 0.576 -> 147.
            assert!(bytes(&conf, 12).iter().all(|&p| p == 147));

            // Keep the left third of the model input.
            let lb = [0.0f32, 0.0, 1.0 / 3.0, 1.0];
            assert_eq!(ef_semantic_options_set_content_region(o, lb.as_ptr()), 0);
            let narrow = tensor(&[2, 2], DType::U8).into_raw();
            assert_eq!(
                ef_decoder_decode_semantic(d, outputs.as_ptr(), 1, narrow, std::ptr::null_mut(), o),
                0
            );
            assert_eq!(bytes(&TensorDyn::from_raw(narrow), 4), [0, 0, 0, 0]);

            let wrong = tensor(&[2, 6], DType::F32).into_raw();
            assert_eq!(
                outcome(ef_decoder_decode_semantic(
                    d,
                    outputs.as_ptr(),
                    1,
                    wrong,
                    std::ptr::null_mut(),
                    o
                )),
                libc::EBADMSG
            );
            drop(TensorDyn::from_raw(wrong));
            let mut read_only = tensor(&[2, 6], DType::U8);
            read_only.restrict_cpu_access(CpuAccess::Read);
            let read_only = read_only.into_raw();
            assert_eq!(
                outcome(ef_decoder_decode_semantic(
                    d,
                    outputs.as_ptr(),
                    1,
                    read_only,
                    std::ptr::null_mut(),
                    o
                )),
                libc::EACCES
            );
            drop(TensorDyn::from_raw(read_only));
            let spare = tensor(&[2, 6], DType::U8).into_raw();
            assert_eq!(
                outcome(ef_decoder_decode_semantic(
                    d,
                    std::ptr::null(),
                    1,
                    spare,
                    std::ptr::null_mut(),
                    o
                )),
                libc::EINVAL
            );
            drop(TensorDyn::from_raw(spare));
            ef_semantic_options_free(o);
            drop(TensorDyn::from_raw(scores));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn detection_models_have_no_semantic_output() {
        let d = decoder(
            r#"{"outputs": [{"decoder": "ultralytics", "type": "detection",
                "shape": [1, 84, 8400],
                "dshape": [["batch", 1], ["num_features", 84], ["num_boxes", 8400]]}]}"#,
        );
        unsafe {
            let mut classes = 0usize;
            assert_eq!(
                outcome(ef_decoder_semantic_classes(d, &mut classes)),
                libc::ENOENT
            );
            let t = tensor(&[1, 84, 8400], DType::F32).into_raw();
            let dst = tensor(&[4, 4], DType::U8).into_raw();
            let outputs = [t as *const EfTensor];
            assert_eq!(
                outcome(ef_decoder_decode_semantic(
                    d,
                    outputs.as_ptr(),
                    1,
                    dst,
                    std::ptr::null_mut(),
                    std::ptr::null()
                )),
                libc::ENOENT
            );
            drop(TensorDyn::from_raw(t));
            drop(TensorDyn::from_raw(dst));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn repeated_semantic_decodes_do_not_grow_the_heap() {
        unsafe {
            let d = decoder(SCHEMA);
            let scores = diagonal_scores().into_raw();
            let outputs = [scores as *const EfTensor];
            let dst = tensor(&[2, 6], DType::U8).into_raw();
            let conf = tensor(&[2, 6], DType::U8).into_raw();
            let n = 1000;
            let grown = crate::test_alloc::growth_over(n, || {
                assert_eq!(
                    ef_decoder_decode_semantic(d, outputs.as_ptr(), 1, dst, conf, std::ptr::null()),
                    0
                );
            });
            assert!(grown < 1024, "heap grew {grown} bytes over {n} decodes");
            let dst = TensorDyn::from_raw(dst);
            assert!(
                dst.pin_host(CpuAccess::Write).is_ok(),
                "the caller's destination must stay writable"
            );
            drop(TensorDyn::from_raw(conf));
            drop(TensorDyn::from_raw(scores));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn programmatic_semantic_output_decodes_like_json() {
        use crate::codes::{EfDecoderType, EfDimName, EfOutputType};
        use crate::decode::ef_decoder_params_add_output;
        unsafe {
            let p = ef_decoder_params_new();
            let shape = [1usize, 3, 2, 3];
            let dims = [
                EfDimName::Batch as u32,
                EfDimName::NumClasses as u32,
                EfDimName::Height as u32,
                EfDimName::Width as u32,
            ];
            assert_eq!(
                ef_decoder_params_add_output(
                    p,
                    EfOutputType::Segmentation as u32,
                    EfDecoderType::Semantic as u32,
                    shape.as_ptr(),
                    dims.as_ptr(),
                    4,
                ),
                0
            );
            let d = ef_decoder_new(p);
            ef_decoder_params_free(p);
            assert!(!d.is_null());
            let mut classes = 0usize;
            assert_eq!(ef_decoder_semantic_classes(d, &mut classes), 0);
            assert_eq!(classes, 3);

            let scores = diagonal_scores().into_raw();
            let outputs = [scores as *const EfTensor];
            let o = ef_semantic_options_new();
            assert_eq!(ef_semantic_options_set_mode(o, 1), 0);
            let dst = tensor(&[2, 6], DType::U8).into_raw();
            assert_eq!(
                ef_decoder_decode_semantic(d, outputs.as_ptr(), 1, dst, std::ptr::null_mut(), o),
                0
            );
            assert_eq!(
                bytes(&TensorDyn::from_raw(dst), 12),
                [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
            );
            ef_semantic_options_free(o);
            drop(TensorDyn::from_raw(scores));
            ef_decoder_free(d);
        }
    }

    #[test]
    fn read_only_and_shared_inputs_decode() {
        const CLASS_MAP: &str = r#"{
          "schema_version": 2,
          "outputs": [{
            "name": "ids", "type": "masks", "decoder": "semantic",
            "shape": [2, 3, 1], "dtype": "uint8"
          }]
        }"#;
        unsafe {
            let d = decoder(CLASS_MAP);
            let dst = tensor(&[2, 3], DType::U8).into_raw();
            for access in [CpuAccess::Read, CpuAccess::ReadWrite] {
                let input = TensorDyn::image(
                    3,
                    2,
                    edgefirst_tensor::PixelFormat::Grey,
                    DType::U8,
                    Some(TensorMemory::Mem),
                    access,
                )
                .unwrap()
                .into_raw();
                let outputs = [input as *const EfTensor];
                let decode = || {
                    ef_decoder_decode_semantic(
                        d,
                        outputs.as_ptr(),
                        1,
                        dst,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                    )
                };
                assert_eq!(decode(), 0, "{access:?}");
                // A second reference makes the handle shared.
                assert_eq!(edgefirst_tensor_ffi::ef_tensor_retain(input), 0);
                assert_eq!(decode(), 0, "shared {access:?}");
                drop(TensorDyn::from_raw(input));
                drop(TensorDyn::from_raw(input));
            }
            drop(TensorDyn::from_raw(dst));
            ef_decoder_free(d);
        }
    }
}
