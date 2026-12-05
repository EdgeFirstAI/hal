// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Known-issue probe for the CPU resize at the edges of a source crop.
//!
//! The probe resizes one crop from two sources that differ only outside the
//! crop rectangle. A difference between the two outputs is the contribution
//! of pixels outside the crop.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_image::{
    CPUProcessor, ConvertOptions, Crop, ImageProcessorTrait, Interpolation, Region,
};
use edgefirst_tensor::known_issue::probe;
use edgefirst_tensor::{
    CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

const SRC_W: usize = 640;
const SRC_H: usize = 480;
const CROP_X: usize = 160;
const CROP_Y: usize = 120;
const CROP_W: usize = 320;
const CROP_H: usize = 240;
const INSIDE: u8 = 128;
const LOW: u8 = 0;
const HIGH: u8 = 255;

/// Destination sizes the crop is resized to, with the name of each scale.
const SIZES: [(&str, usize, usize); 5] = [
    ("1x", 320, 240),
    ("down2x", 160, 120),
    ("down1.5x", 213, 160),
    ("up1.25x", 400, 300),
    ("up2x", 640, 480),
];

fn inside_crop(x: usize, y: usize) -> bool {
    (CROP_X..CROP_X + CROP_W).contains(&x) && (CROP_Y..CROP_Y + CROP_H).contains(&y)
}

/// How far pixels outside the crop reach into an output.
#[derive(Default, Clone, Copy)]
struct Influence {
    /// The largest difference between the two outputs, in levels.
    max: u8,
    /// The deepest differing pixel, in pixels from the nearest output edge.
    depth: usize,
}

impl Influence {
    fn between(low: &[u8], high: &[u8], w: usize, h: usize) -> Self {
        assert_eq!(low.len(), high.len(), "compared outputs differ in size");
        let channels = low.len() / (w * h);
        let mut influence = Self::default();
        for y in 0..h {
            for x in 0..w {
                let at = (y * w + x) * channels;
                let d = (0..channels)
                    .map(|c| low[at + c].abs_diff(high[at + c]))
                    .max()
                    .unwrap_or(0);
                if d > 0 {
                    influence.max = influence.max.max(d);
                    let edge = x.min(y).min(w - 1 - x).min(h - 1 - y) + 1;
                    influence.depth = influence.depth.max(edge);
                }
            }
        }
        influence
    }

    fn merge(&mut self, other: Self) {
        self.max = self.max.max(other.max);
        self.depth = self.depth.max(other.depth);
    }
}

/// A source image that is [`INSIDE`] in the crop rectangle and `outside`
/// elsewhere. An NV12 source carries that in luma, with neutral chroma.
fn source(format: PixelFormat, outside: u8) -> TensorDyn {
    let src = TensorDyn::image(
        SRC_W,
        SRC_H,
        format,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("source image");
    let stride = src.effective_row_stride().expect("row stride");
    let bpp = match format {
        PixelFormat::Nv12 => 1,
        other => other.channels(),
    };
    {
        let typed = src.as_typed::<u8>().expect("u8 image");
        let mut map = typed.map().expect("map");
        let buf = map.as_mut_slice();
        buf.fill(128);
        for y in 0..SRC_H {
            for x in 0..SRC_W {
                let value = if inside_crop(x, y) { INSIDE } else { outside };
                buf[y * stride + x * bpp..y * stride + (x + 1) * bpp].fill(value);
            }
        }
    }
    src
}

/// Resizes the crop of a `format` source to `w`x`h` RGB on the CPU backend.
fn convert(format: PixelFormat, outside: u8, w: usize, h: usize, mode: Interpolation) -> Vec<u8> {
    let src = source(format, outside);
    let mut dst = TensorDyn::image(
        w,
        h,
        PixelFormat::Rgb,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("destination image");
    let crop = Crop::new().with_source(Some(Region::new(CROP_X, CROP_Y, CROP_W, CROP_H)));
    CPUProcessor::new()
        .convert(
            &src,
            &mut dst,
            Some(ConvertOptions::new().crop(crop).interpolation(mode)),
        )
        .expect("cropped CPU convert");
    let typed = dst.as_typed::<u8>().expect("u8 image");
    let mut out = vec![0u8; typed.shape().iter().product()];
    typed.copy_to_flat(&mut out).expect("tight copy");
    out
}

/// Resizes the crop of a grey source to `w`x`h` with `fast_image_resize`.
fn resize(outside: u8, w: usize, h: usize, algorithm: ResizeAlg) -> Vec<u8> {
    let pixels: Vec<u8> = (0..SRC_W * SRC_H)
        .map(|i| {
            if inside_crop(i % SRC_W, i / SRC_W) {
                INSIDE
            } else {
                outside
            }
        })
        .collect();
    let src =
        ImageRef::new(SRC_W as u32, SRC_H as u32, &pixels, PixelType::U8).expect("source image");
    let mut dst = Image::new(w as u32, h as u32, PixelType::U8);
    let options = ResizeOptions::new().resize_alg(algorithm).crop(
        CROP_X as f64,
        CROP_Y as f64,
        CROP_W as f64,
        CROP_H as f64,
    );
    Resizer::new()
        .resize(&src, &mut dst, &options)
        .expect("cropped resize");
    dst.into_vec()
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/338
#[test]
#[ignore = "known-issue probe"]
fn known_issue_cpu_resize_crop_edge_taps() {
    let formats = [("rgb", PixelFormat::Rgb), ("nv12", PixelFormat::Nv12)];

    let mut backend = Influence::default();
    for (format_name, format) in formats {
        for (scale, w, h) in SIZES {
            let measure = |mode| {
                Influence::between(
                    &convert(format, LOW, w, h, mode),
                    &convert(format, HIGH, w, h, mode),
                    w,
                    h,
                )
            };
            let nearest = measure(Interpolation::Nearest);
            assert_eq!(
                nearest.max, 0,
                "{format_name} {scale}: a nearest resize of the crop changed with the pixels outside it"
            );
            let bilinear = measure(Interpolation::Bilinear);
            probe::metric(
                &format!("influence_{format_name}_bilinear_{scale}"),
                f64::from(bilinear.max),
            );
            probe::metric(
                &format!("depth_{format_name}_bilinear_{scale}"),
                bilinear.depth as f64,
            );
            backend.merge(bilinear);
        }
    }
    for (name, mode) in [
        ("bicubic", Interpolation::Bicubic),
        ("area", Interpolation::Area),
    ] {
        let same = SIZES.iter().all(|&(_, w, h)| {
            convert(PixelFormat::Rgb, HIGH, w, h, mode)
                == convert(PixelFormat::Rgb, HIGH, w, h, Interpolation::Bilinear)
        });
        probe::note(&format!(
            "the CPU backend's {name} output equals its bilinear output at every scale: {same}"
        ));
    }

    let mut library = Influence::default();
    for (name, algorithm) in [
        (
            "interpolation_bilinear",
            ResizeAlg::Interpolation(FilterType::Bilinear),
        ),
        (
            "convolution_bilinear",
            ResizeAlg::Convolution(FilterType::Bilinear),
        ),
        (
            "interpolation_bicubic",
            ResizeAlg::Interpolation(FilterType::CatmullRom),
        ),
        (
            "convolution_bicubic",
            ResizeAlg::Convolution(FilterType::CatmullRom),
        ),
    ] {
        for (scale, w, h) in SIZES {
            let influence = Influence::between(
                &resize(LOW, w, h, algorithm),
                &resize(HIGH, w, h, algorithm),
                w,
                h,
            );
            probe::metric(
                &format!("library_influence_{name}_{scale}"),
                f64::from(influence.max),
            );
            probe::metric(
                &format!("library_depth_{name}_{scale}"),
                influence.depth as f64,
            );
            library.merge(influence);
        }
    }

    probe::metric("outside_influence_max", f64::from(backend.max));
    probe::metric("outside_influence_depth_px", backend.depth as f64);
    probe::metric("library_outside_influence_max", f64::from(library.max));
    probe::metric("library_outside_influence_depth_px", library.depth as f64);
    if backend.max > 0 {
        probe::note(&format!(
            "crop-taps-read-outside: pixels outside the crop change the CPU backend's bilinear \
             output by up to {} of {} levels, up to {} pixels in from the crop edge",
            backend.max,
            HIGH - LOW,
            backend.depth
        ));
    }
}
