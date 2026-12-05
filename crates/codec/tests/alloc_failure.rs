// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Codec operations under a refusing allocator return
//! [`CodecError::AllocationFailed`] and the process continues, and the
//! decoder's internal buffers grow to the largest image and are reused.
//!
//! Every test holds [`SERIAL`] for its whole body, so no test allocates while
//! another has the allocator armed. A refused call runs armed at
//! [`THRESHOLD`]; the repeat that must succeed runs disarmed.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use std::io::Cursor;
use std::sync::{Mutex, MutexGuard};

use edgefirst_alloc_fault::{
    fail_allocations_from, failed_allocations, FailingAllocator, THRESHOLD,
};
use edgefirst_codec::{Codec, CodecError, Engine, ImageDecoder, ImageEncoder};
use edgefirst_tensor::{
    BufferStats, CpuAccess, DType, PixelFormat, Tensor, TensorDyn, TensorMapTrait, TensorMemory,
    TensorTrait,
};

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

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

/// A `w` x `h` RGB image tiled from the 1920x1080 camera frame.
fn camera(w: usize, h: usize) -> TensorDyn {
    let frame = testdata("camera1080p.rgb");
    assert_eq!(frame.len(), 1920 * 1080 * 3);
    let image = TensorDyn::image(
        w,
        h,
        PixelFormat::Rgb,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("image");
    let stride = image.effective_row_stride().expect("row stride");
    {
        let mut map = image.as_u8().unwrap().map_mut().unwrap();
        let dst = map.as_mut_slice();
        for y in 0..h {
            let src = &frame[(y % 1080) * 1920 * 3..][..1920 * 3];
            let row = &mut dst[y * stride..][..w * 3];
            for (x, px) in row.chunks_exact_mut(3).enumerate() {
                px.copy_from_slice(&src[(x % 1920) * 3..][..3]);
            }
        }
    }
    image
}

fn cpu_encoder() -> ImageEncoder {
    let mut encoder = ImageEncoder::new(Codec::Jpeg).expect("encoder");
    encoder.set_engine(Engine::Cpu);
    encoder
}

/// A 4:2:0 JPEG of the camera frame.
fn jpeg(w: usize, h: usize) -> Vec<u8> {
    cpu_encoder().encode(&camera(w, h)).expect("encode")
}

/// A 4:4:4 JPEG of the camera frame.
fn jpeg_444(w: usize, h: usize) -> Vec<u8> {
    let mut encoder = cpu_encoder();
    encoder.set_quality(95).expect("quality");
    encoder.encode(&camera(w, h)).expect("encode")
}

/// A 4:2:2 JPEG of the camera frame, encoded from YUYV whose luma is the
/// green channel and whose chroma is the blue and red of each pair's first
/// pixel.
fn jpeg_422(w: usize, h: usize) -> Vec<u8> {
    let rgb = camera(w, h);
    let yuyv = TensorDyn::image(
        w,
        h,
        PixelFormat::Yuyv,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("image");
    let src_stride = rgb.effective_row_stride().expect("row stride");
    let dst_stride = yuyv.effective_row_stride().expect("row stride");
    {
        let src = rgb.as_u8().unwrap().map().unwrap();
        let mut dst = yuyv.as_u8().unwrap().map_mut().unwrap();
        let (src, dst) = (src.as_slice(), dst.as_mut_slice());
        for y in 0..h {
            let from = &src[y * src_stride..][..w * 3];
            let to = &mut dst[y * dst_stride..][..w * 2];
            for (pair, px) in to.chunks_exact_mut(4).zip(from.chunks_exact(6)) {
                pair.copy_from_slice(&[px[1], px[2], px[4], px[0]]);
            }
        }
    }
    cpu_encoder().encode(&yuyv).expect("encode")
}

/// A `w` x `h` RGB gradient as PNG.
#[cfg(feature = "png")]
fn gradient_png(w: u32, h: u32) -> Vec<u8> {
    let image = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([(x / 8) as u8, (y / 8) as u8, ((x + y) / 16) as u8])
    });
    let mut png = Vec::new();
    image
        .write_with_encoder(image::codecs::png::PngEncoder::new_with_quality(
            &mut png,
            image::codecs::png::CompressionType::Best,
            image::codecs::png::FilterType::Adaptive,
        ))
        .expect("encode png");
    png
}

fn cpu_decoder() -> ImageDecoder {
    let mut decoder = ImageDecoder::new();
    decoder.set_engine(Engine::Cpu);
    decoder
}

fn destination(w: usize, h: usize) -> Tensor<u8> {
    Tensor::<u8>::image(
        w,
        h,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("destination")
}

fn pixels(t: &Tensor<u8>) -> Vec<u8> {
    t.map().unwrap().as_slice().to_vec()
}

/// The pixels of `data` decoded by a new decoder into a new `w` x `h`
/// destination.
fn reference(data: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = destination(w, h);
    cpu_decoder()
        .decode_into(data, &mut dst)
        .expect("reference decode");
    pixels(&dst)
}

fn assert_allocation_failed<T: std::fmt::Debug>(result: Result<T, CodecError>, what: &str) {
    assert!(
        matches!(result, Err(CodecError::AllocationFailed { .. })),
        "{what}: expected AllocationFailed, got {result:?}"
    );
}

fn stats(decoder: &ImageDecoder, name: &str) -> BufferStats {
    decoder
        .buffer_stats()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("no buffer named {name}"))
}

#[test]
fn jpeg_decode_at_1920x1080_allocates_below_the_threshold() {
    let _serial = serial();
    let data = jpeg(1920, 1080);
    let want = reference(&data, 1920, 1080);
    let mut decoder = cpu_decoder();
    let mut dst = destination(1920, 1080);
    let before = failed_allocations();
    let result = {
        let _armed = fail_allocations_from(THRESHOLD);
        decoder.decode_into(&data, &mut dst)
    };
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(failed_allocations(), before);
    assert!(pixels(&dst) == want, "armed decode differs");
}

/// `jpeg` with an EXIF APP1 segment of `len` payload bytes whose IFD0 holds
/// orientation 6.
fn with_exif(jpeg: &[u8], len: usize) -> Vec<u8> {
    let mut payload =
        b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0".to_vec();
    payload.resize(len, 0);
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&[0xff, 0xe1]);
    out.extend_from_slice(&u16::try_from(len + 2).unwrap().to_be_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&jpeg[2..]);
    out
}

#[test]
fn exif_jpeg_decode_on_a_warm_decoder_allocates_below_the_threshold() {
    let _serial = serial();
    let data = with_exif(&jpeg(1920, 1080), usize::from(u16::MAX) - 2);
    let want = reference(&data, 1920, 1080);
    let mut decoder = cpu_decoder();
    let mut dst = destination(1920, 1080);
    decoder
        .decode_into(&data, &mut dst)
        .expect("warm-up decode");
    let before = failed_allocations();
    let result = {
        let _armed = fail_allocations_from(THRESHOLD);
        decoder.decode_into(&data, &mut dst)
    };
    let info = result.expect("armed decode");
    assert_eq!(failed_allocations(), before);
    assert_eq!((info.rotation_degrees, info.flip_horizontal), (90, false));
    assert!(pixels(&dst) == want, "armed decode differs");
}

#[test]
fn jpeg_decode_from_reader_reports_allocation_failure() {
    let _serial = serial();
    let data = jpeg(1920, 1080);
    assert!(data.len() > THRESHOLD, "{} byte JPEG", data.len());
    let want = reference(&data, 1920, 1080);
    let mut decoder = cpu_decoder();
    let mut dst = destination(1920, 1080);
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        decoder.decode_from_reader(Cursor::new(&data), &mut dst)
    };
    assert_allocation_failed(refused, "JPEG decode from a reader");
    decoder
        .decode_from_reader(Cursor::new(&data), &mut dst)
        .expect("disarmed decode");
    assert!(pixels(&dst) == want, "disarmed decode differs");
}

#[test]
fn jpeg_decode_growing_the_mcu_scratch_reports_allocation_failure() {
    let _serial = serial();
    let data = jpeg(4608, 64);
    let want = reference(&data, 4608, 64);
    let mut decoder = cpu_decoder();
    let mut dst = destination(4608, 64);
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        decoder.decode_into(&data, &mut dst)
    };
    assert_allocation_failed(refused, "4608 pixel wide JPEG decode");
    decoder
        .decode_into(&data, &mut dst)
        .expect("disarmed decode");
    assert!(pixels(&dst) == want, "disarmed decode differs");
}

#[cfg(feature = "png")]
#[test]
fn png_decode_reports_allocation_failure() {
    let _serial = serial();
    let data = gradient_png(1920, 1080);
    assert!(data.len() < THRESHOLD / 2, "{} byte PNG", data.len());
    let want = reference(&data, 1920, 1080);
    let mut decoder = cpu_decoder();
    let mut dst = destination(1920, 1080);
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        decoder.decode_into(&data, &mut dst)
    };
    assert_allocation_failed(refused, "1920x1080 PNG decode");
    decoder
        .decode_into(&data, &mut dst)
        .expect("disarmed decode");
    assert!(pixels(&dst) == want, "disarmed decode differs");
}

#[test]
fn jpeg_encode_reports_allocation_failure() {
    let _serial = serial();
    let image = camera(1920, 1080);
    let want = cpu_encoder().encode(&image).expect("reference encode");
    let mut encoder = cpu_encoder();
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        encoder.encode(&image)
    };
    assert_allocation_failed(refused, "1920x1080 RGB JPEG encode");
    let got = encoder.encode(&image).expect("disarmed encode");
    assert!(got == want, "disarmed encode differs");
}

#[test]
fn jpeg_encode_into_a_grown_output_allocates_below_the_threshold() {
    let _serial = serial();
    let image = camera(1920, 1080);
    let mut encoder = cpu_encoder();
    let mut out = Vec::new();
    encoder.encode_into(&image, &mut out).expect("warm-up");
    let want = out.clone();
    let before = failed_allocations();
    let result = {
        let _armed = fail_allocations_from(THRESHOLD);
        encoder.encode_into(&image, &mut out)
    };
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(failed_allocations(), before);
    assert!(out == want, "armed encode differs");
}

#[test]
fn decoding_smaller_images_after_the_largest_allocates_nothing() {
    let _serial = serial();
    let large = [jpeg(1920, 1080), jpeg_422(1920, 1080), jpeg_444(1920, 1080)];
    let small = [jpeg(640, 480), jpeg_422(640, 480), jpeg_444(640, 480)];
    let formats = [PixelFormat::Nv12, PixelFormat::Nv16, PixelFormat::Nv24];
    for (data, format) in large.iter().chain(&small).zip(formats.iter().cycle()) {
        assert_eq!(edgefirst_codec::peek_info(data).unwrap().format, *format);
    }
    let mut decoder = cpu_decoder();
    let mut dst = destination(1920, 1080);
    for data in &large {
        decoder
            .decode_from_reader(Cursor::new(data), &mut dst)
            .expect("1920x1080 decode");
    }
    #[cfg(feature = "png")]
    decoder
        .decode_into(&gradient_png(1920, 1080), &mut dst)
        .expect("1920x1080 PNG decode");
    let warm = decoder.buffer_stats();
    for name in ["input_buffer", "mcu_scratch", "huffman_cache"] {
        assert!(stats(&decoder, name).bytes > 0, "{name} holds nothing");
    }
    let largest = large.iter().map(Vec::len).max().unwrap();
    assert!(stats(&decoder, "input_buffer").bytes >= largest);
    #[cfg(feature = "png")]
    assert!(stats(&decoder, "png_scratch").bytes >= 1920 * 1080 * 3);

    for data in &small {
        decoder
            .decode_from_reader(Cursor::new(data), &mut dst)
            .expect("640x480 decode");
    }
    #[cfg(feature = "png")]
    decoder
        .decode_into(&gradient_png(640, 480), &mut dst)
        .expect("640x480 PNG decode");
    for (before, after) in warm.iter().zip(decoder.buffer_stats()) {
        assert_eq!(before.name, after.name);
        assert_eq!(
            before.allocations, after.allocations,
            "{} allocated for a smaller image",
            before.name
        );
        assert_eq!(before.bytes, after.bytes, "{} changed size", before.name);
    }
    for name in ["input_buffer", "mcu_scratch", "huffman_cache"] {
        let before = warm.iter().find(|s| s.name == name).unwrap();
        assert!(stats(&decoder, name).uses > before.uses, "{name} unused");
    }

    for data in &small {
        let mut small_dst = destination(640, 480);
        decoder
            .decode_into(data, &mut small_dst)
            .expect("640x480 decode into its own size");
        assert!(
            pixels(&small_dst) == reference(data, 640, 480),
            "warm decode differs"
        );
    }
}

#[test]
fn release_buffers_frees_every_buffer_and_the_next_decode_matches() {
    let _serial = serial();
    let data = jpeg(1920, 1080);
    let mut decoder = cpu_decoder();
    let mut dst = destination(1920, 1080);
    decoder
        .decode_from_reader(Cursor::new(&data), &mut dst)
        .expect("decode");
    #[cfg(feature = "png")]
    decoder
        .decode_into(&gradient_png(640, 480), &mut destination(640, 480))
        .expect("PNG decode");
    let want = pixels(&dst);
    let held = decoder.buffer_stats();
    assert!(held.iter().any(|s| s.bytes > 0));

    decoder.release_buffers();
    for s in decoder.buffer_stats() {
        assert_eq!(s.bytes, 0, "{} holds bytes after release", s.name);
        assert_eq!(s.backend, "codec");
        let before = held.iter().find(|h| h.name == s.name).unwrap();
        assert_eq!(s.allocations, before.allocations, "{}", s.name);
    }

    let mut again = destination(1920, 1080);
    decoder
        .decode_from_reader(Cursor::new(&data), &mut again)
        .expect("decode after release");
    assert!(pixels(&again) == want, "decode after release differs");
}
