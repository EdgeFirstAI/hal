// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Packed `Rgb` DMA-BUF images: the row stride is a multiple of 64 bytes and
//! a whole number of pixels, and converts into and out of them match the same
//! converts on host memory.
//!
//! Every comparison reads the tight bytes through `copy_to_flat`, and every
//! fill writes each row at the tensor's own stride.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(target_os = "linux")]

use edgefirst_image::{CPUProcessor, ImageProcessor, ImageProcessorTrait};
use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorMemory};

#[path = "../../tensor/tests/support/dma_require.rs"]
#[allow(dead_code)]
mod dma_require;
#[path = "../../tensor/tests/support/outcome.rs"]
#[allow(dead_code)]
mod outcome;
#[path = "support/zero_copy.rs"]
#[allow(dead_code)]
mod zero_copy;

/// `(width, height)` of every image under test.
const SIZES: [(usize, usize); 4] = [(224, 240), (416, 320), (600, 400), (601, 300)];

/// Largest per-channel difference allowed between the automatic backend and
/// the CPU on a same-size conversion.
const TOLERANCE: u8 = 2;

fn mem_image(w: usize, h: usize, fmt: PixelFormat) -> TensorDyn {
    TensorDyn::image(
        w,
        h,
        fmt,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("allocate a host-memory image")
}

fn dma_image(w: usize, h: usize, fmt: PixelFormat) -> Option<TensorDyn> {
    zero_copy::image(w, h, fmt, DType::U8)
}

/// Pixel `(x, y)` of the test pattern: opaque, and different along both axes.
fn pattern(x: usize, y: usize) -> [u8; 4] {
    [
        (x * 7 + y * 3) as u8,
        (x * 5 + y * 11 + 40) as u8,
        ((x ^ y) * 13 + 90) as u8,
        255,
    ]
}

/// The tight bytes of a `w`x`h` pattern image in `fmt` (`Rgb` or `Rgba`).
fn pattern_bytes(w: usize, h: usize, fmt: PixelFormat) -> Vec<u8> {
    let channels = fmt.channels();
    let mut out = Vec::with_capacity(w * h * channels);
    for y in 0..h {
        for x in 0..w {
            out.extend_from_slice(&pattern(x, y)[..channels]);
        }
    }
    out
}

/// Writes tight rows into `t`, each at the tensor's row stride.
fn write_rows(t: &TensorDyn, tight: &[u8]) {
    let row = t.width().unwrap() * t.format().unwrap().channels();
    let stride = t.effective_row_stride().unwrap();
    let mut map = t.map_bytes(CpuAccess::ReadWrite).expect("map for write");
    let buf = map.as_mut_slice();
    for (y, src) in tight.chunks_exact(row).enumerate() {
        buf[y * stride..y * stride + row].copy_from_slice(src);
    }
}

/// The tensor's bytes without row padding.
fn flat(t: &TensorDyn) -> Vec<u8> {
    let mut out = vec![0u8; t.shape().iter().product::<usize>()];
    t.copy_to_flat(&mut out).expect("copy_to_flat");
    out
}

/// The largest per-byte difference between two equally long buffers.
fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| p.abs_diff(*q))
        .max()
        .unwrap_or(0)
}

fn assert_rgb_stride(t: &TensorDyn, w: usize, what: &str) {
    let stride = t.effective_row_stride().expect("an image has a stride");
    assert!(stride >= w * 3, "{what}: stride {stride} < row {}", w * 3);
    assert_eq!(stride % 64, 0, "{what}: stride {stride} is not 64-aligned");
    assert_eq!(stride % 3, 0, "{what}: stride {stride} splits a pixel");
    assert_eq!(
        stride,
        PixelFormat::Rgb.dma_row_stride(w, 1).unwrap(),
        "{what}: stride differs from PixelFormat::dma_row_stride"
    );
}

#[test]
fn rgb_dma_stride_is_a_multiple_of_64_and_of_3() {
    if !zero_copy::served_or_skip() {
        return;
    }
    let processor = ImageProcessor::new().expect("create ImageProcessor");
    for (w, h) in SIZES {
        let Some(t) = dma_image(w, h, PixelFormat::Rgb) else {
            return;
        };
        assert_rgb_stride(&t, w, &format!("TensorDyn::image {w}x{h}"));

        let created = processor
            .create_image(
                w,
                h,
                PixelFormat::Rgb,
                DType::U8,
                Some(TensorMemory::DmaBuf),
                CpuAccess::ReadWrite,
            )
            .unwrap_or_else(|e| panic!("create_image {w}x{h} Rgb DmaBuf: {e}"));
        assert_eq!(created.memory(), TensorMemory::DmaBuf);
        assert_rgb_stride(&created, w, &format!("create_image {w}x{h}"));
    }
    for (w, stride) in [(224, 768), (416, 1344), (600, 1920), (601, 1920)] {
        let Some(t) = dma_image(w, 240, PixelFormat::Rgb) else {
            return;
        };
        assert_eq!(t.effective_row_stride(), Some(stride), "Rgb {w}");
    }
}

#[test]
fn cpu_convert_into_an_rgb_dma_destination_matches_host_memory() {
    if !zero_copy::served_or_skip() {
        return;
    }
    let mut cpu = CPUProcessor::new();
    for (w, h) in SIZES {
        let src = mem_image(w, h, PixelFormat::Rgba);
        write_rows(&src, &pattern_bytes(w, h, PixelFormat::Rgba));

        let Some(mut dma_dst) = dma_image(w, h, PixelFormat::Rgb) else {
            return;
        };
        let mut mem_dst = mem_image(w, h, PixelFormat::Rgb);
        cpu.convert(&src, &mut dma_dst, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: convert into the DMA destination: {e}"));
        cpu.convert(&src, &mut mem_dst, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: convert into the host destination: {e}"));

        let (got, want) = (flat(&dma_dst), flat(&mem_dst));
        assert_eq!(want, pattern_bytes(w, h, PixelFormat::Rgb), "{w}x{h}");
        assert!(
            got == want,
            "{w}x{h}: the DMA destination differs from the host destination by up to {}",
            max_diff(&got, &want)
        );
    }
}

#[test]
fn cpu_convert_from_an_rgb_dma_source_matches_host_memory() {
    if !zero_copy::served_or_skip() {
        return;
    }
    let mut cpu = CPUProcessor::new();
    for (w, h) in SIZES {
        let Some(dma_src) = dma_image(w, h, PixelFormat::Rgb) else {
            return;
        };
        write_rows(&dma_src, &pattern_bytes(w, h, PixelFormat::Rgb));
        let mem_src = mem_image(w, h, PixelFormat::Rgb);
        write_rows(&mem_src, &flat(&dma_src));

        let mut from_dma = mem_image(w, h, PixelFormat::Rgba);
        let mut from_mem = mem_image(w, h, PixelFormat::Rgba);
        cpu.convert(&dma_src, &mut from_dma, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: convert from the DMA source: {e}"));
        cpu.convert(&mem_src, &mut from_mem, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: convert from the host source: {e}"));

        let (got, want) = (flat(&from_dma), flat(&from_mem));
        assert_eq!(want, pattern_bytes(w, h, PixelFormat::Rgba), "{w}x{h}");
        assert!(
            got == want,
            "{w}x{h}: the convert from the DMA source differs from the host source by up to {}",
            max_diff(&got, &want)
        );
    }
}

#[test]
fn automatic_convert_into_an_rgb_dma_destination_matches_the_cpu() {
    if !zero_copy::served_or_skip() {
        return;
    }
    let mut processor = ImageProcessor::new().expect("create ImageProcessor");
    let mut cpu = CPUProcessor::new();
    for (w, h) in SIZES {
        let Some(src) = dma_image(w, h, PixelFormat::Rgba) else {
            return;
        };
        write_rows(&src, &pattern_bytes(w, h, PixelFormat::Rgba));
        let Some(mut dst) = dma_image(w, h, PixelFormat::Rgb) else {
            return;
        };
        processor
            .convert(&src, &mut dst, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: automatic convert Rgba to Rgb: {e}"));

        let mut reference = mem_image(w, h, PixelFormat::Rgb);
        cpu.convert(&src, &mut reference, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: CPU convert Rgba to Rgb: {e}"));

        let diff = max_diff(&flat(&dst), &flat(&reference));
        assert!(
            diff <= TOLERANCE,
            "{w}x{h}: Rgba to an Rgb DMA destination differs from the CPU by up to {diff} \
             (allowed {TOLERANCE})"
        );
    }
}

#[test]
fn automatic_convert_from_an_rgb_dma_source_matches_the_cpu() {
    if !zero_copy::served_or_skip() {
        return;
    }
    let mut processor = ImageProcessor::new().expect("create ImageProcessor");
    let mut cpu = CPUProcessor::new();
    for (w, h) in SIZES {
        let Some(src) = dma_image(w, h, PixelFormat::Rgb) else {
            return;
        };
        write_rows(&src, &pattern_bytes(w, h, PixelFormat::Rgb));
        let Some(mut dst) = dma_image(w, h, PixelFormat::Rgba) else {
            return;
        };
        processor
            .convert(&src, &mut dst, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: automatic convert Rgb to Rgba: {e}"));

        let mut reference = mem_image(w, h, PixelFormat::Rgba);
        cpu.convert(&src, &mut reference, None)
            .unwrap_or_else(|e| panic!("{w}x{h}: CPU convert Rgb to Rgba: {e}"));

        let diff = max_diff(&flat(&dst), &flat(&reference));
        assert!(
            diff <= TOLERANCE,
            "{w}x{h}: an Rgb DMA source to Rgba differs from the CPU by up to {diff} \
             (allowed {TOLERANCE})"
        );
    }
}
