#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(feature = "png")]
//! PNG decode tests. Gated: the decoder is absent without the `png` feature.

// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Integration tests: PNG decode into Mem tensors.
//!
//! PNG decodes to its native format (`Rgb`/`Rgba`/`Grey`); the decoder
//! configures the destination tensor's format and dims itself.

use edgefirst_codec::{ImageDecoder, ImageLoad};
use edgefirst_tensor::{PixelFormat, Tensor, TensorMemory, TensorTrait};
// Colorimetry types.
use edgefirst_tensor::{ColorRange, ColorSpace};

fn testdata(name: &str) -> Vec<u8> {
    let root = std::env::var("EDGEFIRST_TESTDATA_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("testdata")
        });
    let path = root.join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

#[test]
fn decode_zidane_png_rgb() {
    let png = testdata("zidane.png");
    let mut tensor = Tensor::<u8>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    let info = tensor.load_image(&mut decoder, &png).unwrap();
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);
    assert_eq!(info.format, PixelFormat::Rgb);

    let map = tensor.map().unwrap();
    let pixels: &[u8] = &map;
    let nonzero = pixels[..info.width * info.height * 3]
        .iter()
        .filter(|&&v| v != 0)
        .count();
    assert!(
        nonzero > 1000,
        "expected many non-zero pixels, got {nonzero}"
    );
}

#[test]
fn decode_png_f32() {
    let png = testdata("zidane.png");
    let mut tensor = Tensor::<f32>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    let info = tensor.load_image(&mut decoder, &png).unwrap();
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);

    let map = tensor.map().unwrap();
    let pixels: &[f32] = &map;
    for &v in &pixels[..info.width * 3] {
        assert!((0.0..=1.0).contains(&v), "pixel value {v} out of range");
    }
}

#[test]
fn decode_png_into_larger_tensor() {
    let png = testdata("zidane.png"); // 1280×720
    let mut tensor = Tensor::<u8>::image(
        1920,
        1080,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    let info = tensor.load_image(&mut decoder, &png).unwrap();
    // The decoder reconfigures the oversized tensor to the image's dims: the
    // stride is 1280 * 3.
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);
    assert_eq!(info.format, PixelFormat::Rgb);
    assert_eq!(info.row_stride, 1280 * 3);
}

#[test]
fn decode_png_capacity_error() {
    let png = testdata("zidane.png"); // 1280×720
    let mut tensor = Tensor::<u8>::image(
        640,
        480,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    let result = tensor.load_image(&mut decoder, &png);
    assert!(result.is_err());
}

#[test]
fn decode_png_u16() {
    let png = testdata("zidane.png");
    let mut tensor = Tensor::<u16>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    let info = tensor.load_image(&mut decoder, &png).unwrap();
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);

    // zidane.png is 8-bit RGB, so u16 values should be multiples of 257.
    let map = tensor.map().unwrap();
    let pixels: &[u16] = &map;
    let sample_count = info.width * 3;
    let nonzero = pixels[..sample_count].iter().filter(|&&v| v != 0).count();
    assert!(
        nonzero > 100,
        "expected many non-zero u16 pixels, got {nonzero}"
    );
}

#[test]
fn decode_png_i8() {
    let png = testdata("zidane.png");
    let mut tensor = Tensor::<i8>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    let info = tensor.load_image(&mut decoder, &png).unwrap();
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);

    // i8 via XOR: should span negative and positive values.
    let map = tensor.map().unwrap();
    let pixels: &[i8] = &map;
    let sample_count = info.width * 3;
    let min = pixels[..sample_count].iter().copied().min().unwrap();
    let max = pixels[..sample_count].iter().copied().max().unwrap();
    assert!(min < 0, "expected negative i8 pixels, min={min}");
    assert!(max > 0, "expected positive i8 pixels, max={max}");
}

#[test]
fn decode_png_i16() {
    let png = testdata("zidane.png");
    let mut tensor = Tensor::<i16>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    let info = tensor.load_image(&mut decoder, &png).unwrap();
    assert_eq!(info.width, 1280);
    assert_eq!(info.height, 720);

    let map = tensor.map().unwrap();
    let pixels: &[i16] = &map;
    let sample_count = info.width * 3;
    let min = pixels[..sample_count].iter().copied().min().unwrap();
    let max = pixels[..sample_count].iter().copied().max().unwrap();
    assert!(min < 0, "expected negative i16 pixels, min={min}");
    assert!(max > 0, "expected positive i16 pixels, max={max}");
}

#[test]
fn decode_png_i8_xor_consistency() {
    let png = testdata("zidane.png");

    let mut u8_tensor = Tensor::<u8>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut i8_tensor = Tensor::<i8>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();

    u8_tensor.load_image(&mut decoder, &png).unwrap();
    i8_tensor.load_image(&mut decoder, &png).unwrap();

    let u8_map = u8_tensor.map().unwrap();
    let i8_map = i8_tensor.map().unwrap();
    let u8_pixels: &[u8] = &u8_map;
    let i8_pixels: &[i8] = &i8_map;

    for i in 0..1000 {
        let expected = (u8_pixels[i] ^ 0x80) as i8;
        assert_eq!(
            i8_pixels[i], expected,
            "pixel {i}: u8={}, i8={}, expected={}",
            u8_pixels[i], i8_pixels[i], expected
        );
    }
}

#[test]
fn png_decode_tags_native_colorimetry() {
    // RGB/RGBA PNG → sRGB primaries+transfer, Full range, encoding None.
    let mut t = Tensor::<u8>::image(
        1280,
        720,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut d = ImageDecoder::new();
    t.load_image(&mut d, &testdata("zidane.png")).unwrap();
    let c = t.colorimetry().expect("colorimetry set");
    assert_eq!(c.space, Some(ColorSpace::Srgb));
    assert_eq!(c.range, Some(ColorRange::Full));
    assert_eq!(c.encoding, None); // RGB carries no YCbCr matrix
}

/// A PNG of `w`×`h` pixels of `colour`, from `samples` in native byte order.
fn encoded_png(w: u32, h: u32, colour: image::ExtendedColorType, samples: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    image::ImageEncoder::write_image(
        image::codecs::png::PngEncoder::new(&mut out),
        samples,
        w,
        h,
        colour,
    )
    .unwrap();
    out
}

/// The samples of `png` decoded into a `w`×`h` tensor of `format`, row by row.
fn decoded<T: Copy + edgefirst_codec::ImagePixel>(
    png: &[u8],
    w: usize,
    h: usize,
    format: PixelFormat,
) -> Vec<T>
where
    Tensor<T>: ImageLoad,
{
    let mut tensor = Tensor::<T>::image(
        w,
        h,
        format,
        Some(TensorMemory::Mem),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .unwrap();
    let info = tensor.load_image(&mut ImageDecoder::new(), png).unwrap();
    assert_eq!((info.width, info.height, info.format), (w, h, format));
    let stride = info.row_stride / std::mem::size_of::<T>();
    let row = w * format.channels();
    let map = tensor.map().unwrap();
    let elems: &[T] = &map;
    (0..h)
        .flat_map(|y| elems[y * stride..y * stride + row].iter().copied())
        .collect()
}

#[test]
fn sixteen_bit_rgb_decodes_to_u16_exactly() {
    let (w, h) = (5, 3);
    let samples: Vec<u16> = (0..w * h * 3)
        .map(|i| (i as u16).wrapping_mul(4099))
        .collect();
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
    let png = encoded_png(w as u32, h as u32, image::ExtendedColorType::Rgb16, &bytes);
    assert_eq!(decoded::<u16>(&png, w, h, PixelFormat::Rgb), samples);
}

#[test]
fn sixteen_bit_luma_alpha_decodes_to_u16_luma() {
    let (w, h) = (4, 3);
    let luma: Vec<u16> = (0..w * h).map(|i| (i as u16).wrapping_mul(5003)).collect();
    let bytes: Vec<u8> = luma
        .iter()
        .flat_map(|&l| [l, !l])
        .flat_map(|s| s.to_ne_bytes())
        .collect();
    let png = encoded_png(w as u32, h as u32, image::ExtendedColorType::La16, &bytes);
    assert_eq!(decoded::<u16>(&png, w, h, PixelFormat::Grey), luma);
}

#[test]
fn eight_bit_luma_alpha_decodes_to_luma() {
    let (w, h) = (6, 2);
    let luma: Vec<u8> = (0..w * h).map(|i| (i * 21) as u8).collect();
    let bytes: Vec<u8> = luma.iter().flat_map(|&l| [l, !l]).collect();
    let png = encoded_png(w as u32, h as u32, image::ExtendedColorType::La8, &bytes);
    assert_eq!(decoded::<u8>(&png, w, h, PixelFormat::Grey), luma);
    let wide: Vec<u16> = luma.iter().map(|&l| u16::from(l) * 257).collect();
    assert_eq!(decoded::<u16>(&png, w, h, PixelFormat::Grey), wide);
}
