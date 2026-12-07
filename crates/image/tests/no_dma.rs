// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `ImageProcessor` on a Linux host without a usable DMA heap.
//!
//! Each test runs only when `is_dma_available()` is false, and skips
//! otherwise; `HAL_TEST_REQUIRE_NO_DMA=1` turns that skip into a failure.
//! `make test-no-dma` runs it under each `/dev/dma_heap` layout without a
//! usable heap.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(target_os = "linux")]

use edgefirst_image::{CPUProcessor, ImageProcessor, ImageProcessorTrait};
use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorMemory};

#[path = "../../tensor/tests/support/no_dma_require.rs"]
mod no_dma_require;

const W: usize = 640;
const H: usize = 480;
const TOLERANCE: u8 = 3;

fn no_dma_or_skip(what: &str) -> bool {
    no_dma_require::unavailable_or_skip(edgefirst_tensor::is_dma_available(), what)
}

fn default_image(fmt: PixelFormat) -> TensorDyn {
    TensorDyn::image(W, H, fmt, DType::U8, None, CpuAccess::ReadWrite)
        .unwrap_or_else(|e| panic!("default {fmt:?} image: {e}"))
}

fn flat(t: &TensorDyn) -> Vec<u8> {
    let mut out = vec![0u8; t.shape().iter().product::<usize>()];
    t.copy_to_flat(&mut out).expect("copy_to_flat");
    out
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| p.abs_diff(*q))
        .max()
        .unwrap_or(0)
}

/// Converts `src` into a fresh `dst_fmt` image with `ImageProcessor` and with
/// `CPUProcessor`, and returns both results.
fn convert_both(src: &TensorDyn, dst_fmt: PixelFormat) -> (Vec<u8>, Vec<u8>) {
    let mut processor = ImageProcessor::new().expect("ImageProcessor::new");
    let mut dst = default_image(dst_fmt);
    processor
        .convert(src, &mut dst, None)
        .unwrap_or_else(|e| panic!("ImageProcessor convert to {dst_fmt:?}: {e}"));
    let mut reference = default_image(dst_fmt);
    CPUProcessor::new()
        .convert(src, &mut reference, None)
        .unwrap_or_else(|e| panic!("CPUProcessor convert to {dst_fmt:?}: {e}"));
    (flat(&dst), flat(&reference))
}

#[test]
fn the_processor_allocates_host_images() {
    if !no_dma_or_skip("the_processor_allocates_host_images") {
        return;
    }
    let processor = ImageProcessor::new().expect("ImageProcessor::new");
    for fmt in [PixelFormat::Rgba, PixelFormat::Rgb, PixelFormat::Nv12] {
        let t = processor
            .create_image(W, H, fmt, DType::U8, None, CpuAccess::ReadWrite)
            .unwrap_or_else(|e| panic!("create_image {fmt:?}: {e}"));
        assert_ne!(t.memory(), TensorMemory::DmaBuf, "{fmt:?}");
        assert_eq!(t.format(), Some(fmt));
    }
}

#[test]
fn the_processor_converts_host_rgba_like_the_cpu() {
    if !no_dma_or_skip("the_processor_converts_host_rgba_like_the_cpu") {
        return;
    }
    let src = default_image(PixelFormat::Rgba);
    assert_eq!(src.memory(), TensorMemory::Mem);
    {
        let mut map = src.map_bytes(CpuAccess::ReadWrite).expect("map source");
        for (i, px) in map.as_mut_slice().chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % W, i / W);
            px.copy_from_slice(&[(x / 3) as u8, (y / 2) as u8, ((x + y) / 5) as u8, 255]);
        }
    }
    let (got, want) = convert_both(&src, PixelFormat::Rgb);
    assert!(
        max_diff(&got, &want) <= TOLERANCE,
        "ImageProcessor differs from the CPU by {}",
        max_diff(&got, &want)
    );
}

#[test]
fn the_processor_converts_host_nv12_like_the_cpu() {
    if !no_dma_or_skip("the_processor_converts_host_nv12_like_the_cpu") {
        return;
    }
    let src = default_image(PixelFormat::Nv12);
    assert_eq!(src.memory(), TensorMemory::Mem);
    {
        let mut map = src.map_bytes(CpuAccess::ReadWrite).expect("map source");
        let (luma, chroma) = map.as_mut_slice().split_at_mut(W * H);
        luma.fill(100);
        for uv in chroma[..W * H / 2].chunks_exact_mut(2) {
            uv.copy_from_slice(&[90, 160]);
        }
    }
    let (got, want) = convert_both(&src, PixelFormat::Rgba);
    assert!(
        max_diff(&got, &want) <= TOLERANCE,
        "ImageProcessor differs from the CPU by {}",
        max_diff(&got, &want)
    );
}
