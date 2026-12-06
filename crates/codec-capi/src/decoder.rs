// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Decoding into an existing tensor.
//!
//! The decoder is a reusable object that holds backend state: the V4L2 or
//! nvJPEG handle and the chosen DCT method.

use std::ffi::{c_char, c_int, CStr};

use edgefirst_codec::{ImageDecoder, ImageLoad};
use edgefirst_tensor::TensorDyn;
use edgefirst_tensor_ffi::EfTensor;

use crate::error::{echo, fail, guard, guard_new, guard_value, guard_void, invalid};

/// An opaque image decoder.
pub struct EfImageDecoder {
    pub(crate) inner: ImageDecoder,
}

/// Create a decoder.
///
/// @return the decoder, freed with [`ef_image_decoder_free`]; `NULL` with
///         `errno` `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_image_decoder_new() -> *mut EfImageDecoder {
    guard_new(|| {
        Ok(EfImageDecoder {
            inner: ImageDecoder::default(),
        })
    })
}

/// Free a decoder. Freeing `NULL` is a no-op.
///
/// # Safety
/// `d` must be `NULL` or have come from [`ef_image_decoder_new`].
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_free(d: *mut EfImageDecoder) {
    guard_void(|| {
        if !d.is_null() {
            drop(unsafe { Box::from_raw(d) });
        }
    })
}

/// Decode JPEG or PNG bytes into `dst`, sizing and formatting it to the image.
///
/// The container is detected from magic bytes. `dst` must be large enough;
/// a smaller allocation is an error.
///
/// @return 0, or -1 with `errno` set: `ENOSPC` when `dst` is too small,
///         `EACCES` when the CPU decoder must write a `dst` not declared
///         CPU-writable, `EBADMSG` for data that is not a decodable image,
///         `ENOTSUP` for a feature or destination format the decoder does not
///         support, `EINVAL` for a `NULL` argument or empty data, `ENOMEM`
///         when an allocation fails, `ENODEV` when the engine selected by
///         name is not present, otherwise `EIO` or the device's `errno`. The
///         reason is in `ef_codec_last_error_message`.
///
/// # Safety
/// `data` must be readable for `len` bytes; `dst` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_decode_into(
    d: *mut EfImageDecoder,
    data: *const u8,
    len: usize,
    dst: *mut EfTensor,
) -> c_int {
    guard(|| {
        if d.is_null() || dst.is_null() {
            return invalid("the decoder or the destination tensor is NULL");
        }
        if data.is_null() || len == 0 {
            return invalid("the image data is empty");
        }
        // SAFETY: the caller's contract.
        unsafe {
            let bytes = std::slice::from_raw_parts(data, len);
            match TensorDyn::with_raw(dst, |t| t.load_image(&mut (*d).inner, bytes)) {
                Ok(_) => 0,
                Err(e) => fail(&e),
            }
        }
    })
}

/// Decode an image file into `dst`.
///
/// @return as [`ef_image_decoder_decode_into`], plus `ENOENT` for a missing
///         file and `EINVAL` for a path that is not UTF-8.
///
/// # Safety
/// `path` must be a NUL-terminated string; `dst` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_decode_file_into(
    d: *mut EfImageDecoder,
    path: *const c_char,
    dst: *mut EfTensor,
) -> c_int {
    guard(|| {
        if d.is_null() || path.is_null() {
            return invalid("the decoder or the path is NULL");
        }
        // SAFETY: the caller's contract.
        let Ok(p) = (unsafe { CStr::from_ptr(path) }).to_str() else {
            return invalid("the path is not UTF-8");
        };
        if dst.is_null() {
            return invalid("the destination tensor is NULL");
        }
        // SAFETY: the caller's contract.
        match unsafe { TensorDyn::with_raw(dst, |t| t.load_image_file(&mut (*d).inner, p)) } {
            Ok(_) => 0,
            Err(e) => fail(&e),
        }
    })
}

/// Whether a hardware V4L2 JPEG decoder is present.
///
/// @return 1 when present; 0 when absent, or with `errno` `EIO` on an
///         internal error. Set `errno` to 0 before the call to tell the two
///         apart.
#[no_mangle]
pub extern "C" fn ef_codec_v4l2_available() -> c_int {
    guard_value(0, || Ok(i32::from(edgefirst_codec::v4l2_available())))
}

/// Whether nvJPEG is present.
///
/// @return 1 when present; 0 when absent, or with `errno` `EIO` on an
///         internal error. Set `errno` to 0 before the call to tell the two
///         apart.
#[no_mangle]
pub extern "C" fn ef_codec_nvjpeg_available() -> c_int {
    guard_value(0, || Ok(i32::from(edgefirst_codec::nvjpeg_available())))
}

/// Selects the engine that decodes JPEG, an `ef_codec_engine`:
/// `EF_CODEC_ENGINE_AUTO` (nvJPEG, V4L2, then the CPU, where present), or
/// one engine used alone (`EF_CODEC_ENGINE_CPU`, `EF_CODEC_ENGINE_V4L2`,
/// `EF_CODEC_ENGINE_NVJPEG`). PNG is decoded on the CPU under `AUTO` and
/// `CPU` only.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` decoder or a value
///         outside `ef_codec_engine`.
///
/// # Safety
/// `d` must be `NULL` or a live decoder.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_set_engine(d: *mut EfImageDecoder, engine: u32) -> c_int {
    guard(|| {
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("the decoder is NULL");
        };
        match crate::engine::engine_arg(engine) {
            Ok(engine) => {
                d.inner.set_engine(engine);
                0
            }
            Err(rc) => rc,
        }
    })
}

/// Select the software JPEG IDCT kernel. `0` = accurate, `1` = fast.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` decoder or a method
///         other than 0 or 1.
///
/// # Safety
/// `d` must be `NULL` or a live decoder.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_set_dct_method(
    d: *mut EfImageDecoder,
    method: u32,
) -> c_int {
    guard(|| {
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("the decoder is NULL");
        };
        let m = match method {
            0 => edgefirst_codec::DctMethod::Accurate,
            1 => edgefirst_codec::DctMethod::Fast,
            _ => return invalid(&format!("DCT method {method} is not 0 or 1")),
        };
        d.inner.set_dct_method(m);
        0
    })
}

/// Request a fused JPEG output format (`"rgb8"`, `"NV12"`, …). `NULL` resets.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` decoder or a string
///         that names no pixel format.
///
/// # Safety
/// `d` must be `NULL` or a live decoder; `format` must be `NULL` or a
/// NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_set_output_format(
    d: *mut EfImageDecoder,
    format: *const c_char,
) -> c_int {
    guard(|| {
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("the decoder is NULL");
        };
        if format.is_null() {
            d.inner.set_output_format(None);
            return 0;
        }
        // SAFETY: the caller's contract.
        let Ok(s) = (unsafe { CStr::from_ptr(format) }).to_str() else {
            return invalid("the pixel format is not UTF-8");
        };
        let Some(fmt) = edgefirst_tensor::PixelFormat::from_str_code(s) else {
            return invalid(&format!("{:?} is not a pixel format", echo(s)));
        };
        d.inner.set_output_format(Some(fmt));
        0
    })
}

/// Reset fused JPEG output to the source's native format.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` decoder.
///
/// # Safety
/// `d` must be `NULL` or a live decoder.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_reset_output_format(d: *mut EfImageDecoder) -> c_int {
    guard(|| {
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("the decoder is NULL");
        };
        d.inner.set_output_format(None);
        0
    })
}

/// Map raw V4L2 colorimetry integers to the packed `ef_tensor_colorimetry` form.
///
/// `is_rgb_or_hsv` is non-zero when the negotiated format's pixel encoding
/// is RGB or HSV. Per `V4L2_MAP_QUANTIZATION_DEFAULT`, a `DEFAULT` (0)
/// `quant` is full range for an RGB/HSV format, whatever the colorspace, and
/// for `V4L2_COLORSPACE_JPEG`; limited for a YUV format in any other
/// recognised colorspace; and unset (range byte 0) for a YUV format in a
/// `DEFAULT` or unrecognised colorspace.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` `out`.
///
/// # Safety
/// `out` must be `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_codec_colorimetry_from_v4l2(
    colorspace: u32,
    xfer: u32,
    ycbcr_enc: u32,
    quant: u32,
    is_rgb_or_hsv: c_int,
    out: *mut u32,
) -> c_int {
    guard(|| {
        let Some(out) = (unsafe { out.as_mut() }) else {
            return invalid("out is NULL");
        };
        *out = edgefirst_tensor::Colorimetry::from_v4l2(
            colorspace,
            xfer,
            ycbcr_enc,
            quant,
            is_rgb_or_hsv != 0,
        )
        .pack();
        0
    })
}

/// Encode a packed RGB/RGBA u8 tensor as JPEG.
///
/// `quality` in 1–100; `0` or out-of-range uses 80.
///
/// @return 0, or -1 with `errno` set: `EACCES` when `t` is not declared
///         CPU-readable, `EINVAL` for a `NULL` argument, a path that is not
///         UTF-8, or a tensor that is not a `u8` image, `ENOTSUP` for an image
///         that is not RGB or RGBA or is larger than 65535x65535, `ENOMEM`
///         when an allocation fails, with the size in
///         `ef_codec_last_error_bytes()`, otherwise `EIO`. A failed encode
///         writes no file.
///
/// # Safety
/// `path` must be a NUL-terminated string; `t` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ef_codec_save_jpeg(
    t: *const EfTensor,
    path: *const c_char,
    quality: c_int,
) -> c_int {
    guard(|| {
        if t.is_null() || path.is_null() {
            return invalid("the tensor or the path is NULL");
        }
        // SAFETY: the caller's contract.
        let Ok(p) = (unsafe { CStr::from_ptr(path) }).to_str() else {
            return invalid("the path is not UTF-8");
        };
        let quality = if quality <= 0 || quality > 100 {
            80
        } else {
            quality as u8
        };
        // SAFETY: the caller's contract.
        match unsafe { TensorDyn::with_raw(t as *mut EfTensor, |td| save_jpeg(td, p, quality)) } {
            Ok(()) => 0,
            Err(e) => e,
        }
    })
}

/// Writes `tensor` as a JPEG file; a failure records its reason.
fn save_jpeg(tensor: &TensorDyn, path: &str, quality: u8) -> Result<(), c_int> {
    use crate::error::refuse;
    use edgefirst_codec::{Codec, CodecError, Engine, ImageEncoder};
    use edgefirst_tensor::PixelFormat;

    if tensor.dtype() != edgefirst_tensor::DType::U8 {
        return Err(refuse(
            libc::EINVAL,
            &format!("JPEG is written from u8 tensors, not {:?}", tensor.dtype()),
        ));
    }
    let Some(fmt) = tensor.format() else {
        return Err(refuse(libc::EINVAL, "the tensor is not an image"));
    };
    if !matches!(fmt, PixelFormat::Rgb | PixelFormat::Rgba) {
        return Err(refuse(
            libc::ENOTSUP,
            &format!("JPEG is written from RGB or RGBA images, not {fmt:?}"),
        ));
    }
    let (Some(w), Some(h)) = (tensor.width(), tensor.height()) else {
        return Err(refuse(libc::EINVAL, "the image has no width or height"));
    };
    if u16::try_from(w).is_err() || u16::try_from(h).is_err() {
        return Err(refuse(
            libc::ENOTSUP,
            &format!("a {w}x{h} image is larger than JPEG allows (65535x65535)"),
        ));
    }
    let mut encoder = ImageEncoder::new(Codec::Jpeg).map_err(|e| fail(&e))?;
    encoder.set_engine(Engine::Cpu);
    encoder.set_quality(quality).map_err(|e| fail(&e))?;
    let mut file = Vec::new();
    encoder
        .encode_into(tensor, &mut file)
        .map_err(|e| match e {
            CodecError::AllocationFailed { .. } | CodecError::Tensor(_) => fail(&e),
            _ => refuse(libc::EIO, &format!("{}: {e}", echo(path))),
        })?;
    std::fs::write(path, &file).map_err(|e| refuse(libc::EIO, &format!("{}: {e}", echo(path))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{last_message, outcome};

    #[test]
    fn a_decoder_can_be_created_and_freed() {
        let d = ef_image_decoder_new();
        assert!(!d.is_null());
        unsafe { ef_image_decoder_free(d) };
        unsafe { ef_image_decoder_free(std::ptr::null_mut()) };
    }

    #[test]
    fn null_arguments_are_errors_not_crashes() {
        unsafe {
            let d = ef_image_decoder_new();
            assert_eq!(
                outcome(ef_image_decoder_decode_into(
                    d,
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_decoder_decode_file_into(
                    d,
                    std::ptr::null(),
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_decoder_decode_into(
                    std::ptr::null_mut(),
                    [0u8; 4].as_ptr(),
                    4,
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );
            for rc in [
                ef_image_decoder_set_engine(std::ptr::null_mut(), 0),
                ef_image_decoder_set_dct_method(std::ptr::null_mut(), 0),
                ef_image_decoder_set_output_format(std::ptr::null_mut(), std::ptr::null()),
                ef_image_decoder_reset_output_format(std::ptr::null_mut()),
                ef_codec_colorimetry_from_v4l2(0, 0, 0, 0, 0, std::ptr::null_mut()),
                ef_codec_save_jpeg(std::ptr::null(), std::ptr::null(), 80),
            ] {
                assert_eq!(outcome(rc), libc::EINVAL);
            }
            ef_image_decoder_free(d);
        }
    }

    #[test]
    fn every_refusal_says_why() {
        use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorMemory};
        unsafe {
            let d = ef_image_decoder_new();
            let dst = TensorDyn::image(
                8,
                8,
                PixelFormat::Grey,
                DType::U8,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            )
            .unwrap()
            .into_raw();
            assert_eq!(
                outcome(ef_image_decoder_decode_into(d, [0u8].as_ptr(), 0, dst)),
                libc::EINVAL
            );
            assert!(last_message().contains("empty"));
            assert_eq!(outcome(ef_image_decoder_set_dct_method(d, 9)), libc::EINVAL);
            assert!(last_message().contains("DCT method 9"));
            let bogus = c"not-a-format";
            assert_eq!(
                outcome(ef_image_decoder_set_output_format(d, bogus.as_ptr())),
                libc::EINVAL
            );
            assert!(last_message().contains("not-a-format"));
            let long = std::ffi::CString::new("x".repeat(100_000)).unwrap();
            assert_eq!(
                outcome(ef_image_decoder_set_output_format(d, long.as_ptr())),
                libc::EINVAL
            );
            assert!(
                last_message().len() < 200,
                "the message repeats a bounded part"
            );
            let path = c"never-written.jpg";
            assert_eq!(
                outcome(ef_codec_save_jpeg(dst, path.as_ptr(), 80)),
                libc::ENOTSUP
            );
            assert!(last_message().contains("RGB or RGBA"));
            let mut out = 0;
            assert_eq!(ef_codec_colorimetry_from_v4l2(0, 0, 0, 0, 0, &mut out), 0);
            assert!(
                last_message().contains("RGB or RGBA"),
                "a success leaves the last error"
            );
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            ef_image_decoder_free(d);
        }
    }

    /// Decoding into a destination not declared CPU-writable, and saving one
    /// not declared CPU-readable, are `EACCES`.
    #[test]
    fn a_cpu_access_refusal_is_eacces() {
        use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorMemory};
        let jpeg = include_bytes!("../../../testdata/coco_grey_odd.jpg");
        let image = |access| {
            TensorDyn::image(
                640,
                480,
                PixelFormat::Grey,
                DType::U8,
                Some(TensorMemory::Mem),
                access,
            )
            .unwrap()
            .into_raw()
        };
        // Both saves are refused before the file is created.
        let path = std::ffi::CString::new("never-written.jpg").unwrap();
        unsafe {
            let d = ef_image_decoder_new();
            let read_only = image(CpuAccess::Read);
            assert_eq!(
                outcome(ef_image_decoder_decode_into(
                    d,
                    jpeg.as_ptr(),
                    jpeg.len(),
                    read_only
                )),
                libc::EACCES
            );
            let write_only = image(CpuAccess::Write);
            assert_eq!(
                ef_image_decoder_decode_into(d, jpeg.as_ptr(), jpeg.len(), write_only),
                0
            );
            assert_eq!(
                outcome(ef_codec_save_jpeg(write_only, path.as_ptr(), 80)),
                libc::ENOTSUP,
                "a GREY image is refused before any access is checked"
            );
            edgefirst_tensor_ffi::ef_tensor_free(read_only);
            edgefirst_tensor_ffi::ef_tensor_free(write_only);
            ef_image_decoder_free(d);
        }
        let rgb = TensorDyn::image(
            8,
            8,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::Write,
        )
        .unwrap()
        .into_raw();
        unsafe {
            assert_eq!(
                outcome(ef_codec_save_jpeg(rgb, path.as_ptr(), 80)),
                libc::EACCES
            );
            edgefirst_tensor_ffi::ef_tensor_free(rgb);
        }
    }

    #[test]
    fn the_availability_probes_do_not_crash_on_any_host() {
        assert!(matches!(ef_codec_v4l2_available(), 0 | 1));
        assert!(matches!(ef_codec_nvjpeg_available(), 0 | 1));
    }

    /// An RGB image of `w` x `h` pseudo-random bytes.
    fn noise(w: usize, h: usize) -> *mut EfTensor {
        use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorMemory};
        let t = TensorDyn::image(
            w,
            h,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .unwrap();
        let mut seed = 0x2545_f491_u32;
        for b in t.map_bytes(CpuAccess::Write).unwrap().iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *b = seed as u8;
        }
        t.into_raw()
    }

    #[test]
    fn a_refused_jpeg_writes_no_file_and_a_retry_round_trips() {
        use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorMemory};
        let dir = std::env::temp_dir().join(format!("ef-save-jpeg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("noise.jpg");
        let _ = std::fs::remove_file(&file);
        let path = std::ffi::CString::new(file.to_str().unwrap()).unwrap();
        let (w, h) = (256, 1024);
        let src = noise(w, h);
        unsafe {
            let refused = {
                let _armed = crate::test_alloc::fail_from(64 * 1024);
                ef_codec_save_jpeg(src, path.as_ptr(), 100)
            };
            assert_eq!(outcome(refused), libc::ENOMEM);
            let bytes = crate::error::ef_codec_last_error_bytes();
            assert!(
                bytes > 32 * 1024 && bytes <= 64 * 1024,
                "the output length reached when the growth past 64 KiB was refused: {bytes}"
            );
            assert!(!file.exists(), "a refused encode writes no file");

            assert_eq!(ef_codec_save_jpeg(src, path.as_ptr(), 100), 0);
            let jpeg = std::fs::read(&file).unwrap();
            assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
            let d = ef_image_decoder_new();
            let dst = TensorDyn::image(
                w,
                h,
                PixelFormat::Rgb,
                DType::U8,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            )
            .unwrap()
            .into_raw();
            assert_eq!(
                ef_image_decoder_decode_into(d, jpeg.as_ptr(), jpeg.len(), dst),
                0
            );
            ef_image_decoder_free(d);
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            edgefirst_tensor_ffi::ef_tensor_free(src);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unwritable_path_is_eio_and_names_the_path() {
        let src = noise(16, 16);
        let path = c"/nonexistent-directory/out.jpg";
        unsafe {
            assert_eq!(
                outcome(ef_codec_save_jpeg(src, path.as_ptr(), 0)),
                libc::EIO
            );
            assert!(last_message().contains("/nonexistent-directory/out.jpg"));
            edgefirst_tensor_ffi::ef_tensor_free(src);
        }
    }
}
