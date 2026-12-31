// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Image operations under a refusing allocator return
//! [`Error::AllocationFailed`] and the process continues.
//!
//! Every test holds [`SERIAL`] for its whole body, so no test allocates while
//! another has the allocator armed. A refused call runs armed at
//! [`THRESHOLD`]; the repeat that must succeed runs disarmed.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use edgefirst_alloc_fault::{
    fail_allocations_from, failed_allocations, FailingAllocator, THRESHOLD,
};
use edgefirst_image::{
    ComputeBackend, ConvertOptions, Error, ImageProcessor, ImageProcessorConfig,
    ImageProcessorTrait, MaskOverlay, MaskResolution, Region,
};
use edgefirst_tensor::{
    CpuAccess, DType, DetectBox, PixelFormat, ProtoData, ProtoLayout, Segmentation, Tensor,
    TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};
use std::sync::{Mutex, MutexGuard};

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn cpu_processor() -> ImageProcessor {
    ImageProcessor::with_config(ImageProcessorConfig {
        backend: ComputeBackend::Cpu,
        ..Default::default()
    })
    .expect("cpu processor")
}

fn image(w: usize, h: usize, format: PixelFormat) -> TensorDyn {
    let t = TensorDyn::image(
        w,
        h,
        format,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("image");
    for (i, b) in t
        .as_u8()
        .unwrap()
        .map_mut()
        .unwrap()
        .as_mut_slice()
        .iter_mut()
        .enumerate()
    {
        *b = (i * 7 % 251) as u8;
    }
    t
}

fn assert_allocation_failed<T: std::fmt::Debug>(result: Result<T, Error>, what: &str) {
    assert!(
        matches!(result, Err(Error::AllocationFailed { .. })),
        "{what}: expected AllocationFailed, got {result:?}"
    );
}

/// Converts `src` into a `dst_w`x`dst_h` `dst_fmt` image refused under the
/// allocator, then again disarmed on the same processor.
fn convert_fails_then_succeeds(
    src_fmt: PixelFormat,
    dst_fmt: PixelFormat,
    (dst_w, dst_h): (usize, usize),
    crop: Option<Region>,
) {
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(1920, 1080, src_fmt);
    let mut dst = image(dst_w, dst_h, dst_fmt);
    let options = ConvertOptions::new().source(crop);
    let what = format!("{src_fmt:?} -> {dst_fmt:?} {dst_w}x{dst_h} crop {crop:?}");
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.convert(&src, &mut dst, Some(options))
    };
    assert_allocation_failed(refused, &what);
    processor
        .convert(&src, &mut dst, Some(options))
        .unwrap_or_else(|e| panic!("{what}: disarmed convert failed: {e:?}"));
}

macro_rules! convert_cases {
    ($($name:ident: $src:expr => $dst:expr, $size:expr, $crop:expr;)*) => {
        $(
            #[test]
            fn $name() {
                convert_fails_then_succeeds($src, $dst, $size, $crop);
            }
        )*
    };
}

const SCALED: (usize, usize) = (640, 640);

fn square() -> Option<Region> {
    Some(Region::new(100, 100, 640, 640))
}

convert_cases! {
    nv12_to_rgb_scaled: PixelFormat::Nv12 => PixelFormat::Rgb, SCALED, None;
    nv12_to_rgba_scaled: PixelFormat::Nv12 => PixelFormat::Rgba, SCALED, None;
    nv12_to_planar_scaled: PixelFormat::Nv12 => PixelFormat::PlanarRgb, SCALED, None;
    yuyv_to_rgb_scaled: PixelFormat::Yuyv => PixelFormat::Rgb, SCALED, None;
    yuyv_to_rgba_scaled: PixelFormat::Yuyv => PixelFormat::Rgba, SCALED, None;
    yuyv_to_planar_scaled: PixelFormat::Yuyv => PixelFormat::PlanarRgb, SCALED, None;
    rgba_to_rgb_scaled: PixelFormat::Rgba => PixelFormat::Rgb, SCALED, None;
    rgba_to_rgba_scaled: PixelFormat::Rgba => PixelFormat::Rgba, SCALED, None;
    rgba_to_planar_scaled: PixelFormat::Rgba => PixelFormat::PlanarRgb, SCALED, None;
    nv12_to_rgb_unscaled: PixelFormat::Nv12 => PixelFormat::Rgb, SCALED, square();
    nv12_to_rgba_unscaled: PixelFormat::Nv12 => PixelFormat::Rgba, SCALED, square();
    yuyv_to_rgb_unscaled: PixelFormat::Yuyv => PixelFormat::Rgb, SCALED, square();
    yuyv_to_rgba_unscaled: PixelFormat::Yuyv => PixelFormat::Rgba, SCALED, square();
    yuyv_to_planar_unscaled: PixelFormat::Yuyv => PixelFormat::PlanarRgb, SCALED, square();
    rgba_to_rgb_unscaled: PixelFormat::Rgba => PixelFormat::Rgb, SCALED, square();
    rgba_to_planar_unscaled: PixelFormat::Rgba => PixelFormat::PlanarRgb, SCALED, square();
}

fn ten_detections() -> Vec<DetectBox> {
    (0..10)
        .map(|i| {
            let x = 0.05 + 0.09 * i as f32;
            DetectBox {
                bbox: [x, 0.1, x + 0.08, 0.9].into(),
                score: 0.9,
                label: i,
            }
        })
        .collect()
}

#[test]
fn materialize_ten_scaled_masks_reports_allocation_failure() {
    let _serial = serial();
    let mut processor = cpu_processor();
    let detect = ten_detections();
    let proto_data = ProtoData {
        mask_coefficients: Tensor::<f32>::new(&[10, 32], Some(TensorMemory::Mem), None)
            .expect("coefficients")
            .into(),
        protos: Tensor::<f32>::new(&[160, 160, 32], Some(TensorMemory::Mem), None)
            .expect("protos")
            .into(),
        layout: ProtoLayout::Nhwc,
    };
    let resolution = MaskResolution::Scaled {
        width: 1920,
        height: 1080,
    };
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.materialize_masks(&detect, &proto_data, None, resolution)
    };
    assert_allocation_failed(refused, "materialize 10 scaled masks");
    let masks = processor
        .materialize_masks(&detect, &proto_data, None, resolution)
        .expect("disarmed materialize");
    assert_eq!(masks.len(), 10);
}

#[test]
fn draw_decoded_masks_reports_allocation_failure() {
    let _serial = serial();
    let mut processor = cpu_processor();
    let mut dst = image(1920, 1080, PixelFormat::Rgba);
    let segmentation = [Segmentation {
        segmentation: Tensor::<u8>::new(&[640, 640, 2], Some(TensorMemory::Mem), None)
            .expect("mask")
            .into(),
        xmin: 0.0,
        ymin: 0.0,
        xmax: 1.0,
        ymax: 1.0,
    }];
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.draw_decoded_masks(&mut dst, &[], &segmentation, MaskOverlay::default())
    };
    assert_allocation_failed(refused, "draw a semantic mask");
    processor
        .draw_decoded_masks(&mut dst, &[], &segmentation, MaskOverlay::default())
        .expect("disarmed draw");
}

#[test]
fn create_image_reports_allocation_failure() {
    let _serial = serial();
    let processor = cpu_processor();
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.create_image(
            1920,
            1080,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
    };
    assert_allocation_failed(refused, "create_image");
    let t = processor
        .create_image(
            1920,
            1080,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .expect("disarmed create_image");
    assert_eq!(t.width(), Some(1920));
}

#[test]
fn rgba_to_rgba_unscaled() {
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(1920, 1080, PixelFormat::Rgba);
    let mut dst = image(640, 640, PixelFormat::Rgba);
    let options = ConvertOptions::new().source(square());
    let before = failed_allocations();
    let result = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.convert(&src, &mut dst, Some(options))
    };
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(failed_allocations(), before);
}

#[test]
fn resize_within_the_reserved_size_probes_nothing() {
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(1920, 1080, PixelFormat::Rgba);
    let mut warm = image(640, 640, PixelFormat::Rgba);
    let mut smaller = image(320, 240, PixelFormat::Rgba);
    processor.convert(&src, &mut warm, None).expect("warm-up");
    let options = ConvertOptions::new().source(Some(Region::new(0, 0, 800, 600)));
    let before = failed_allocations();
    let result = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.convert(&src, &mut smaller, Some(options))
    };
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(failed_allocations(), before);
}

#[test]
fn resizer_regrowth_after_a_warm_up_reports_allocation_failure() {
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(1920, 1080, PixelFormat::Rgba);
    let mut dst = image(640, 640, PixelFormat::Rgba);
    let full = ConvertOptions::new().source(Some(Region::new(0, 0, 1920, 1080)));
    processor
        .convert(&src, &mut dst, Some(full))
        .expect("warm-up");
    let offset = ConvertOptions::new().source(Some(Region::new(1, 1, 1919, 1079)));
    let before = allocations(&processor);
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.convert(&src, &mut dst, Some(offset))
    };
    // A convert that grows no buffer succeeds.
    if refused.is_ok() {
        assert_eq!(allocations(&processor), before);
    } else {
        assert_allocation_failed(refused, "offset crop after the full frame");
    }
    processor
        .convert(&src, &mut dst, Some(offset))
        .expect("disarmed offset crop");
}

/// A convert refused while it grows a buffer frees no buffer the warm-up allocated, and the warmed convert then allocates nothing.
#[test]
fn a_refused_regrowth_keeps_the_warmed_buffers() {
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(1920, 1080, PixelFormat::Rgba);
    let mut warm = image(640, 640, PixelFormat::Rgba);
    let mut larger = image(1280, 1280, PixelFormat::Rgba);
    processor.convert(&src, &mut warm, None).expect("warm-up");
    let held = |p: &ImageProcessor| -> Vec<(&'static str, usize)> {
        let stats = p.buffer_stats().expect("stats");
        stats.iter().map(|s| (s.name, s.bytes)).collect()
    };
    let before = held(&processor);
    let refused = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.convert(&src, &mut larger, None)
    };
    assert_allocation_failed(refused, "larger destination after the warm-up");
    for ((name, was), (_, now)) in before.iter().zip(held(&processor)) {
        assert!(now >= *was, "{name} held {was} bytes and holds {now}");
    }
    let counts = (allocations(&processor), failed_allocations());
    let again = {
        let _armed = fail_allocations_from(THRESHOLD);
        processor.convert(&src, &mut warm, None)
    };
    assert!(again.is_ok(), "{again:?}");
    assert_eq!((allocations(&processor), failed_allocations()), counts);
}

/// Summed allocation counts of every retained buffer.
fn allocations(processor: &ImageProcessor) -> u64 {
    processor
        .buffer_stats()
        .expect("stats")
        .iter()
        .map(|s| s.allocations)
        .sum()
}

#[test]
fn tiles_and_a_moving_roi_after_the_warm_up_grow_no_buffer() {
    const W: usize = 3840;
    const H: usize = 2160;
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(W, H, PixelFormat::Rgba);
    let mut tile_dst = image(640, 640, PixelFormat::Rgba);
    let mut roi_dst = image(640, 360, PixelFormat::Rgba);
    let source = |l, t, w, h| ConvertOptions::new().source(Some(Region::new(l, t, w, h)));
    for warm in [
        source(0, 0, W, H),
        source(1, 1, W - 1, H - 1),
        source(8, 8, W - 16, H - 16),
        source(0, 8, W, H - 16),
        source(8, 0, W - 16, H),
    ] {
        processor
            .convert(&src, &mut tile_dst, Some(warm))
            .expect("warm-up");
    }
    let before = (allocations(&processor), failed_allocations());
    let tiles = (0..9).flat_map(|c| (0..3).map(move |r| (c * 320, r * 720)));
    for (left, top) in tiles {
        let result = {
            let _armed = fail_allocations_from(THRESHOLD);
            processor.convert(&src, &mut tile_dst, Some(source(left, top, 1280, 720)))
        };
        assert!(result.is_ok(), "tile at ({left}, {top}): {result:?}");
    }
    for frame in 0..20 {
        let (left, top) = (101 + 3 * frame, 53 + 2 * frame);
        let result = {
            let _armed = fail_allocations_from(THRESHOLD);
            processor.convert(&src, &mut roi_dst, Some(source(left, top, 1280, 720)))
        };
        assert!(result.is_ok(), "ROI at ({left}, {top}): {result:?}");
    }
    assert_eq!((allocations(&processor), failed_allocations()), before);
}

#[test]
fn crops_of_one_size_after_one_interior_crop_grow_no_buffer() {
    const W: usize = 3840;
    const H: usize = 2160;
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(W, H, PixelFormat::Rgba);
    let mut tile_dst = image(640, 640, PixelFormat::Rgba);
    let mut roi_dst = image(640, 360, PixelFormat::Rgba);
    let source = |l, t, w, h| ConvertOptions::new().source(Some(Region::new(l, t, w, h)));
    processor
        .convert(&src, &mut tile_dst, Some(source(960, 720, 1280, 720)))
        .expect("tile warm-up");
    processor
        .convert(&src, &mut roi_dst, Some(source(700, 400, 1280, 720)))
        .expect("ROI warm-up");
    let before = (allocations(&processor), failed_allocations());
    let tiles = (0..9).flat_map(|c| (0..3).map(move |r| (c * 320, r * 720)));
    for (left, top) in tiles {
        let result = {
            let _armed = fail_allocations_from(THRESHOLD);
            processor.convert(&src, &mut tile_dst, Some(source(left, top, 1280, 720)))
        };
        assert!(result.is_ok(), "tile at ({left}, {top}): {result:?}");
    }
    for frame in 0..20 {
        let (left, top) = (101 + 3 * frame, 53 + 2 * frame);
        let result = {
            let _armed = fail_allocations_from(THRESHOLD);
            processor.convert(&src, &mut roi_dst, Some(source(left, top, 1280, 720)))
        };
        assert!(result.is_ok(), "ROI at ({left}, {top}): {result:?}");
    }
    assert_eq!((allocations(&processor), failed_allocations()), before);
}

#[test]
fn a_repeated_sub_crop_after_its_warm_up_probes_nothing() {
    let _serial = serial();
    let mut processor = cpu_processor();
    let src = image(1920, 1080, PixelFormat::Rgba);
    let mut dst = image(640, 640, PixelFormat::Rgba);
    let crop = ConvertOptions::new().source(Some(Region::new(101, 53, 1280, 720)));
    processor
        .convert(&src, &mut dst, Some(crop))
        .expect("warm-up");
    let before = failed_allocations();
    for _ in 0..3 {
        let result = {
            let _armed = fail_allocations_from(THRESHOLD);
            processor.convert(&src, &mut dst, Some(crop))
        };
        assert!(result.is_ok(), "{result:?}");
    }
    assert_eq!(failed_allocations(), before);
}
