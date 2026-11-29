// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Known-issue probes for the G2D backend.
//!
//! Each probe drives a `G2DProcessor` directly and compares its output with
//! the CPU backend's. A host without a DMA heap or without G2D reports a
//! skip; `HAL_TEST_REQUIRE_DMA=1` and `HAL_TEST_REQUIRE_G2D=1` turn that skip
//! into a failure.

#![cfg(target_os = "linux")]

use edgefirst_codec::{Engine, ImageDecoder, ImageLoad};
use edgefirst_image::{
    CPUProcessor, ConvertOptions, Crop, Error, G2DProcessor, ImageProcessorTrait, Region, Rotation,
};
use edgefirst_tensor::known_issue::{self, probe};
use edgefirst_tensor::{
    CpuAccess, DType, PixelFormat, Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};

fn required(var: &str) -> bool {
    std::env::var(var).is_ok_and(|v| v == "1")
}

/// Whether the host has a usable DMA heap; reports a skip when it has not.
///
/// # Panics
///
/// When `HAL_TEST_REQUIRE_DMA=1` and no DMA heap is usable.
fn dma_or_skip() -> bool {
    if edgefirst_tensor::is_dma_available() {
        return true;
    }
    assert!(
        !required("HAL_TEST_REQUIRE_DMA"),
        "HAL_TEST_REQUIRE_DMA=1 but no DMA heap is usable"
    );
    probe::skip("no usable DMA heap");
    false
}

/// A G2D processor, or `None` after a reported skip where G2D does not
/// initialize.
///
/// # Panics
///
/// When `HAL_TEST_REQUIRE_G2D=1` and G2D does not initialize.
fn g2d_or_skip() -> Option<G2DProcessor> {
    match G2DProcessor::new() {
        Ok(g2d) => {
            probe::note(&format!(
                "libg2d {:?} mapped from {:?}",
                g2d.version(),
                mapped_g2d_libraries()
            ));
            Some(g2d)
        }
        Err(e) => {
            assert!(
                !required("HAL_TEST_REQUIRE_G2D"),
                "HAL_TEST_REQUIRE_G2D=1 but G2D failed to initialize: {e}"
            );
            probe::skip(&format!("G2D is not available: {e}"));
            None
        }
    }
}

/// The `libg2d*` files mapped into this process.
fn mapped_g2d_libraries() -> Vec<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut paths: Vec<String> = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|path| {
            path.rsplit('/')
                .next()
                .is_some_and(|file| file.starts_with("libg2d"))
        })
        .map(str::to_owned)
        .collect();
    paths.sort();
    paths.dedup();
    paths
}

fn image(w: usize, h: usize, format: PixelFormat, memory: TensorMemory) -> TensorDyn {
    TensorDyn::image(w, h, format, DType::U8, Some(memory), CpuAccess::ReadWrite)
        .unwrap_or_else(|e| panic!("{w}x{h} {format:?} image in {memory:?}: {e}"))
}

fn fill(t: &TensorDyn, value: u8) {
    t.as_typed::<u8>()
        .expect("u8 image")
        .map()
        .expect("map")
        .as_mut_slice()
        .fill(value);
}

/// The image's bytes without row padding.
fn flat(t: &TensorDyn) -> Vec<u8> {
    let t = t.as_typed::<u8>().expect("u8 image");
    let mut out = vec![0u8; t.shape().iter().product()];
    t.copy_to_flat(&mut out).expect("tight copy");
    out
}

/// Fills an NV12 image with a pattern that varies along both axes.
///
/// The wide pattern is `Y = (3r + 5c) % 256`, `Cb = (7cc + 11cr + 40) % 256`
/// and `Cr = (13cc + 3cr + 80) % 256`. The in-gamut pattern keeps `Y` in
/// 64..=192 and both chroma samples in 104..=152.
fn fill_patterned_nv12(t: &TensorDyn, in_gamut: bool) {
    let w = t.width().expect("width");
    let h = t.height().expect("height");
    let stride = t.effective_row_stride().expect("row stride");
    let typed = t.as_typed::<u8>().expect("u8 image");
    let mut map = typed.map().expect("map");
    let buf = map.as_mut_slice();
    for r in 0..h {
        for c in 0..w {
            let v = r * 3 + c * 5;
            buf[r * stride + c] = if in_gamut { 64 + v % 129 } else { v % 256 } as u8;
        }
    }
    let uv = stride * h;
    for cr in 0..h.div_ceil(2) {
        for cc in 0..w.div_ceil(2) {
            let (u, v) = (cc * 7 + cr * 11 + 40, cc * 13 + cr * 3 + 80);
            let at = uv + cr * stride + cc * 2;
            buf[at] = if in_gamut { 104 + u % 49 } else { u % 256 } as u8;
            buf[at + 1] = if in_gamut { 104 + v % 49 } else { v % 256 } as u8;
        }
    }
}

/// Differences between two tight RGBA buffers over the colour channels.
#[derive(Default, Clone, Copy)]
struct Diff {
    max: u32,
    sum: u64,
    samples: u64,
}

impl Diff {
    fn of(a: &[u8], b: &[u8]) -> Self {
        assert_eq!(a.len(), b.len(), "compared images differ in size");
        let mut diff = Self::default();
        for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            for ch in 0..3 {
                let d = u32::from(pa[ch].abs_diff(pb[ch]));
                diff.max = diff.max.max(d);
                diff.sum += u64::from(d);
                diff.samples += 1;
            }
        }
        diff
    }

    fn merge(&mut self, other: Self) {
        self.max = self.max.max(other.max);
        self.sum += other.sum;
        self.samples += other.samples;
    }

    fn mean(&self) -> f64 {
        if self.samples == 0 {
            0.0
        } else {
            self.sum as f64 / self.samples as f64
        }
    }
}

/// Converts a patterned `w`x`h` NV12 image to RGBA with G2D and with the CPU
/// and returns their difference.
fn nv12_to_rgba_diff(
    g2d: &mut G2DProcessor,
    w: usize,
    h: usize,
    in_gamut: bool,
) -> Result<Diff, Error> {
    let src = image(w, h, PixelFormat::Nv12, TensorMemory::DmaBuf);
    let src_mem = image(w, h, PixelFormat::Nv12, TensorMemory::Mem);
    fill_patterned_nv12(&src, in_gamut);
    fill_patterned_nv12(&src_mem, in_gamut);
    let mut want = image(w, h, PixelFormat::Rgba, TensorMemory::Mem);
    CPUProcessor::new()
        .convert(&src_mem, &mut want, None)
        .expect("CPU reference");
    let mut got = image(w, h, PixelFormat::Rgba, TensorMemory::DmaBuf);
    g2d.convert(&src, &mut got, None)?;
    Ok(Diff::of(&flat(&got), &flat(&want)))
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/325
#[test]
#[ignore = "known-issue probe"]
fn known_issue_g2d_library_unload() {
    const THREADS: usize = 4;
    const ROUNDS: usize = 3;
    const CYCLES: usize = 25;

    let Some(first) = g2d_or_skip() else {
        return;
    };
    let mapped_while_open = mapped_g2d_libraries();
    drop(first);

    for _ in 0..ROUNDS {
        let done = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                let done = done.clone();
                std::thread::spawn(move || {
                    for _ in 0..CYCLES {
                        let g2d = G2DProcessor::new().expect("G2D processor");
                        std::hint::black_box(g2d.version());
                    }
                    done.wait();
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("G2D worker thread");
        }
    }

    let mapped = mapped_g2d_libraries();
    probe::metric(
        "libg2d_mapped_after_last_drop",
        if mapped.is_empty() { 0.0 } else { 1.0 },
    );
    probe::note(&format!(
        "{} processors created and dropped on {THREADS} threads; libg2d still mapped: {mapped:?}",
        THREADS * ROUNDS * CYCLES
    ));
    if !known_issue::workaround_part_off(325, "pin") && !mapped_while_open.is_empty() {
        assert!(
            !mapped.is_empty(),
            "libg2d is not mapped after the last processor dropped"
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/326
#[test]
#[ignore = "known-issue probe"]
fn known_issue_g2d_odd_chroma_blit() {
    const GARBLED_ABOVE: u32 = 35;

    if !dma_or_skip() {
        return;
    }
    let Some(mut g2d) = g2d_or_skip() else {
        return;
    };
    let padded = !known_issue::workaround_off(326);
    let mut garbled = Vec::new();

    for (w, h) in [(65, 64), (65, 63), (641, 480), (640, 479), (641, 479)] {
        let diff = match nv12_to_rgba_diff(&mut g2d, w, h, false) {
            Ok(diff) => diff,
            Err(Error::NotSupported(why)) if padded => {
                probe::metric(&format!("declined_{w}x{h}"), 1.0);
                probe::note(&format!("{w}x{h}: G2D declined: {why}"));
                continue;
            }
            Err(e) => panic!("G2D failed the {w}x{h} NV12 to RGBA blit: {e}"),
        };
        probe::metric(&format!("max_diff_{w}x{h}"), f64::from(diff.max));
        probe::metric(&format!("mean_diff_{w}x{h}"), diff.mean());
        if diff.max > GARBLED_ABOVE {
            garbled.push(format!(
                "{w}x{h}: max_diff={} mean_diff={:.2}",
                diff.max,
                diff.mean()
            ));
        }
    }

    const POISON: u8 = 0x55;
    let (pw, ph) = (640usize, 480usize);
    let view = Region::new(160, 120, 320, 101);
    let src = image(
        view.width,
        view.height,
        PixelFormat::Nv12,
        TensorMemory::DmaBuf,
    );
    fill_patterned_nv12(&src, false);
    let mut want = image(
        view.width,
        view.height,
        PixelFormat::Rgba,
        TensorMemory::Mem,
    );
    CPUProcessor::new()
        .convert(&src, &mut want, None)
        .expect("CPU reference");
    let parent = image(pw, ph, PixelFormat::Rgba, TensorMemory::DmaBuf);
    fill(&parent, POISON);
    let blit = g2d.convert(
        &src,
        &mut parent.view(view).expect("destination view"),
        None,
    );
    match blit {
        Ok(()) => {
            let pixels = flat(&parent);
            let row = |y: usize| {
                let at = (y * pw + view.x) * 4;
                &pixels[at..at + view.width * 4]
            };
            let got: Vec<u8> = (view.y..view.y + view.height)
                .flat_map(|y| row(y).iter().copied())
                .collect();
            let diff = Diff::of(&got, &flat(&want));
            let below = row(view.y + view.height)
                .iter()
                .filter(|&&b| b != POISON)
                .count();
            probe::metric("max_diff_view_320x101", f64::from(diff.max));
            probe::metric("mean_diff_view_320x101", diff.mean());
            probe::metric("bytes_written_below_view", below as f64);
            if diff.max > GARBLED_ABOVE {
                garbled.push(format!(
                    "320x101 view: max_diff={} mean_diff={:.2}",
                    diff.max,
                    diff.mean()
                ));
            }
        }
        Err(Error::NotSupported(why)) if padded => {
            probe::metric("declined_view_320x101", 1.0);
            probe::note(&format!("320x101 view: G2D declined: {why}"));
        }
        Err(e) => panic!("G2D failed the NV12 blit into a 320x101 view: {e}"),
    }

    if !garbled.is_empty() {
        probe::bug("odd-chroma-garbled", &garbled.join("; "));
    }
}

/// The RGB bytes of an `Rgb` or `Rgba` image.
fn rgb_bytes(t: &TensorDyn) -> Vec<u8> {
    let bytes = flat(t);
    match t.format() {
        Some(PixelFormat::Rgb) => bytes,
        Some(PixelFormat::Rgba) => bytes
            .chunks_exact(4)
            .flat_map(|px| [px[0], px[1], px[2]])
            .collect(),
        other => panic!("similarity needs an Rgb or Rgba image, got {other:?}"),
    }
}

/// The structural root-mean-squared similarity of two images of one size.
fn similarity(a: &TensorDyn, b: &TensorDyn) -> f64 {
    let rgb = |t: &TensorDyn| {
        let (w, h) = (t.width().expect("width"), t.height().expect("height"));
        image::RgbImage::from_vec(w as u32, h as u32, rgb_bytes(t)).expect("RGB image")
    };
    image_compare::rgb_similarity_structure(
        &image_compare::Algorithm::RootMeanSquared,
        &rgb(a),
        &rgb(b),
    )
    .expect("image comparison")
    .score
}

/// A file from the test data directory, or `None` when it is not there.
fn fixture(name: &str) -> Option<Vec<u8>> {
    let root = std::env::var_os("EDGEFIRST_TESTDATA_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata"));
    std::fs::read(root.join(name)).ok()
}

/// Decodes a JPEG on the CPU into an RGB image in host memory.
fn decode_rgb(jpeg: &[u8]) -> TensorDyn {
    let info = edgefirst_codec::peek_info(jpeg).expect("JPEG header");
    let mut native = Tensor::<u8>::image(
        info.width,
        info.height,
        info.format,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("decode target");
    let mut decoder = ImageDecoder::new();
    decoder.set_engine(Engine::Cpu);
    native.load_image(&mut decoder, jpeg).expect("JPEG decode");
    let mut rgb = image(info.width, info.height, PixelFormat::Rgb, TensorMemory::Mem);
    CPUProcessor::new()
        .convert(&TensorDyn::from(native), &mut rgb, None)
        .expect("RGB conversion");
    rgb
}

/// Converts `src` to `size` RGBA under `options` with G2D and with the CPU
/// and returns their similarity.
fn rgba_similarity(
    g2d: &mut G2DProcessor,
    cpu: &mut CPUProcessor,
    src: &TensorDyn,
    size: (usize, usize),
    options: ConvertOptions,
) -> f64 {
    let mut want = image(size.0, size.1, PixelFormat::Rgba, TensorMemory::Mem);
    cpu.convert(src, &mut want, Some(options))
        .expect("CPU reference");
    let mut got = image(size.0, size.1, PixelFormat::Rgba, TensorMemory::DmaBuf);
    g2d.convert(src, &mut got, Some(options))
        .expect("G2D convert");
    similarity(&got, &want)
}

/// Resizes `rgb`, held in `src_format`, to a 600x400 `dst_format` image with
/// G2D, or into `region` of one, and returns the similarity of the result to
/// the CPU's resize of `rgb`.
fn format_similarity(
    g2d: &mut G2DProcessor,
    cpu: &mut CPUProcessor,
    rgb: &TensorDyn,
    src_format: PixelFormat,
    dst_format: PixelFormat,
    region: Option<Region>,
) -> Result<f64, Error> {
    const BACKGROUND: u8 = 128;
    let (w, h) = (rgb.width().expect("width"), rgb.height().expect("height"));
    let mut src = image(w, h, src_format, TensorMemory::DmaBuf);
    cpu.convert(rgb, &mut src, None)
        .expect("source in the G2D input format");

    let mut want = image(600, 400, PixelFormat::Rgb, TensorMemory::Mem);
    let mut got = image(600, 400, dst_format, TensorMemory::DmaBuf);
    match region {
        Some(region) => {
            fill(&want, BACKGROUND);
            fill(&got, BACKGROUND);
            cpu.convert(rgb, &mut want.view(region).expect("reference view"), None)
                .expect("CPU reference");
            g2d.convert(&src, &mut got.view(region).expect("destination view"), None)?;
        }
        None => {
            cpu.convert(rgb, &mut want, None).expect("CPU reference");
            g2d.convert(&src, &mut got, None)?;
        }
    }
    if dst_format != PixelFormat::Rgb {
        let mut as_rgb = image(600, 400, PixelFormat::Rgb, TensorMemory::Mem);
        cpu.convert(&got, &mut as_rgb, None)
            .expect("G2D output to RGB");
        got = as_rgb;
    }
    Ok(similarity(&got, &want))
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/327
#[test]
#[ignore = "known-issue probe"]
fn known_issue_g2d_resize_crop_similarity() {
    const BOUND: f64 = 0.98;

    if required("HAL_TEST_SKIP_G2D") {
        probe::note("HAL_TEST_SKIP_G2D=1: the G2D comparisons are skipped");
        return;
    }
    if !dma_or_skip() {
        return;
    }
    let Some(mut g2d) = g2d_or_skip() else {
        return;
    };
    let Some(jpeg) = fixture("zidane.jpg") else {
        probe::skip("zidane.jpg is not in the test data directory (EDGEFIRST_TESTDATA_DIR)");
        return;
    };
    let mut cpu = CPUProcessor::new();
    let rgb = decode_rgb(&jpeg);
    let (w, h) = (rgb.width().expect("width"), rgb.height().expect("height"));
    let mut rgba = image(w, h, PixelFormat::Rgba, TensorMemory::DmaBuf);
    cpu.convert(&rgb, &mut rgba, None).expect("RGBA source");

    let source = |x, y, w, h| {
        ConvertOptions::new().crop(Crop::new().with_source(Some(Region::new(x, y, w, h))))
    };
    let rotated = |rotation| ConvertOptions::new().rotation(rotation);
    let mut asserted: Vec<(&str, f64)> = Vec::new();
    for (name, size, options) in [
        ("rgba_resize_640x360", (640, 360), ConvertOptions::new()),
        ("rgba_resize_640x640", (640, 640), ConvertOptions::new()),
        ("rgba_src_crop_640x640", (640, 640), source(0, 0, 640, 360)),
        (
            "rgba_src_crop_offset_640x640",
            (640, 640),
            source(50, 120, 1024, 576),
        ),
        ("rgba_rotate_90", (h, w), rotated(Rotation::Clockwise90)),
        ("rgba_rotate_180", (w, h), rotated(Rotation::Rotate180)),
        (
            "rgba_rotate_270",
            (h, w),
            rotated(Rotation::CounterClockwise90),
        ),
    ] {
        let score = rgba_similarity(&mut g2d, &mut cpu, &rgba, size, options);
        probe::metric(&format!("similarity_{name}"), score);
        asserted.push((name, score));
    }

    let mut reported_below = Vec::new();
    let mut errors = 0usize;
    let view = Region::new(100, 100, 200, 100);
    for src_format in [PixelFormat::Rgba, PixelFormat::Yuyv, PixelFormat::Nv12] {
        for dst_format in [PixelFormat::Rgba, PixelFormat::Yuyv, PixelFormat::Rgb] {
            for (suffix, region) in [("resize", None), ("resize_view", Some(view))] {
                let name = format!("{src_format:?}_to_{dst_format:?}_{suffix}").to_lowercase();
                match format_similarity(&mut g2d, &mut cpu, &rgb, src_format, dst_format, region) {
                    Ok(score) => {
                        probe::metric(&format!("similarity_{name}"), score);
                        if score < BOUND {
                            reported_below.push(format!("{name}={score:.4}"));
                        }
                    }
                    Err(e) => {
                        errors += 1;
                        probe::note(&format!("{name}: G2D returned an error: {e}"));
                    }
                }
            }
        }
    }
    probe::metric("format_cases_below_bound", reported_below.len() as f64);
    probe::metric("format_cases_g2d_error", errors as f64);
    if !reported_below.is_empty() {
        probe::note(&format!(
            "format cases under {BOUND}: {}",
            reported_below.join(", ")
        ));
    }

    let below: Vec<String> = asserted
        .iter()
        .filter(|(_, score)| *score < BOUND)
        .map(|(name, score)| format!("{name}={score:.4}"))
        .collect();
    probe::metric("cases_below_bound", below.len() as f64);
    if !below.is_empty() {
        probe::bug(
            "similarity-below-bound",
            &format!(
                "{} of {} cases under {BOUND}: {}",
                below.len(),
                asserted.len(),
                below.join(", ")
            ),
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/349
#[test]
#[ignore = "known-issue probe"]
fn known_issue_g2d_yuv_rgb_exactness() {
    if !dma_or_skip() {
        return;
    }
    let Some(mut g2d) = g2d_or_skip() else {
        return;
    };
    let fail_above: u32 = if known_issue::workaround_off(349) {
        4
    } else {
        35
    };

    let mut sizes: Vec<(usize, usize)> = (63..=81).map(|w| (w, 64)).collect();
    sizes.push((640, 480));
    let mut wide = Diff::default();
    let mut in_gamut = Diff::default();
    for &(w, h) in &sizes {
        let diff = nv12_to_rgba_diff(&mut g2d, w, h, false)
            .unwrap_or_else(|e| panic!("G2D failed the {w}x{h} NV12 to RGBA blit: {e}"));
        probe::metric(&format!("max_diff_{w}x{h}"), f64::from(diff.max));
        wide.merge(diff);
        let diff = nv12_to_rgba_diff(&mut g2d, w, h, true)
            .unwrap_or_else(|e| panic!("G2D failed the {w}x{h} NV12 to RGBA blit: {e}"));
        probe::metric(&format!("max_diff_in_gamut_{w}x{h}"), f64::from(diff.max));
        in_gamut.merge(diff);
    }
    probe::metric("max_diff", f64::from(wide.max));
    probe::metric("mean_diff", wide.mean());
    probe::metric("max_diff_in_gamut", f64::from(in_gamut.max));
    probe::metric("mean_diff_in_gamut", in_gamut.mean());

    if wide.max > fail_above {
        let detail = format!(
            "max_diff={} mean_diff={:.3} (in-gamut pattern: max_diff={} mean_diff={:.3}), \
             bound {fail_above}",
            wide.max,
            wide.mean(),
            in_gamut.max,
            in_gamut.mean()
        );
        if known_issue::workaround_off(349) {
            probe::bug("yuv-rgb-inexact", &detail);
        }
        panic!("G2D NV12 to RGBA differs grossly from the CPU: {detail}");
    }
}
