// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! nvJPEG decodes a JPEG into a CUDA-backed destination.
//!
//! Skips on a host without nvJPEG, CUDA or a CUDA-backed destination. Each
//! skip is a failure when nvJPEG tests must run here
//! (`edgefirst_test_env::Feature::requirement`): the host offers nvJPEG or the
//! lane sets `HAL_TEST_REQUIRE_NVJPEG=1`.
#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(all(target_os = "linux", feature = "codec", feature = "opengl"))]

use edgefirst_codec::{nvjpeg_available, peek_info, Engine, ImageDecoder, ImageLoad};
use edgefirst_image::{CPUProcessor, ImageProcessor, ImageProcessorTrait};
use edgefirst_tensor::{
    CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};

edgefirst_test_env::launch_check!(Nvjpeg);

/// Largest mean absolute difference per byte from the CPU decode.
const MAX_MEAN_ABS_DIFF: f64 = 2.0;

/// Reports a skipped test.
///
/// # Panics
///
/// When nvJPEG tests must run here.
fn skip(why: &str) {
    const TEST: &str = "nvjpeg_decodes_rgb_into_a_cuda_destination";
    if let Some(r) = edgefirst_test_env::Feature::Nvjpeg.requirement() {
        panic!("{TEST} would have skipped: {why}; nvJPEG tests must run here because {r}");
    }
    edgefirst_test_env::skipped(TEST, why);
}

/// The CPU decode of `data` converted to tightly packed RGB.
fn cpu_rgb(data: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut decoder = ImageDecoder::new();
    decoder.set_engine(Engine::Cpu);
    let mut native = TensorDyn::image(
        width,
        height,
        PixelFormat::Nv12,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .unwrap();
    native.load_image(&mut decoder, data).unwrap();
    let mut rgb = TensorDyn::image(
        width,
        height,
        PixelFormat::Rgb,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .unwrap();
    CPUProcessor::new()
        .convert(&native, &mut rgb, None)
        .unwrap();
    let map = rgb.as_u8().unwrap().map().unwrap();
    let stride = rgb.row_stride().unwrap_or(width * 3);
    let mut out = Vec::with_capacity(width * height * 3);
    for row in map.as_slice().chunks(stride).take(height) {
        out.extend_from_slice(&row[..width * 3]);
    }
    out
}

#[test]
fn nvjpeg_decodes_rgb_into_a_cuda_destination() {
    std::env::set_var("EDGEFIRST_ENABLE_NVJPEG", "1");
    if !nvjpeg_available() {
        return skip("libnvjpeg or the CUDA runtime did not load");
    }
    let data = edgefirst_bench::testdata::read("giraffe.jpg");
    let probe = peek_info(&data).unwrap();
    let (width, height) = (probe.width, probe.height);

    let processor = ImageProcessor::new().unwrap();
    let mut dst = processor
        .create_image(
            width,
            height,
            PixelFormat::Rgb,
            DType::U8,
            None,
            CpuAccess::Write,
        )
        .unwrap();
    if dst.cuda_map().is_none() {
        return skip("the processor's destination has no CUDA mapping");
    }

    let mut decoder = ImageDecoder::new();
    decoder.set_engine(Engine::NvJpeg);
    let info = dst.load_image(&mut decoder, &data).unwrap();
    assert_eq!(info.format, PixelFormat::Rgb);
    assert_eq!((info.width, info.height), (width, height));

    let map = dst.cuda_map().unwrap();
    let mut device = vec![0u8; map.len()];
    // SAFETY: `device` holds `map.len()` bytes, the size of the mapping.
    let copied = unsafe {
        edgefirst_tensor::memcpy_device_to_host(
            device.as_mut_ptr().cast(),
            map.device_ptr(),
            device.len(),
        )
    };
    assert!(copied, "copying the decoded image off the device failed");

    let reference = cpu_rgb(&data, width, height);
    let mut total = 0u64;
    for (y, want) in reference.chunks(width * 3).enumerate() {
        let got = &device[y * info.row_stride..][..width * 3];
        total += got
            .iter()
            .zip(want)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum::<u64>();
    }
    let mean = total as f64 / reference.len() as f64;
    assert!(
        mean <= MAX_MEAN_ABS_DIFF,
        "nvJPEG differs from the CPU decode by {mean:.2} per byte on average"
    );
}
