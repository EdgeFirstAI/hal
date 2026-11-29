// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Known-issue probes for the G2D backend.
//!
//! Each probe drives a `G2DProcessor` directly and compares its output with
//! the CPU backend's. A host without a DMA heap or without G2D reports a
//! skip; `HAL_TEST_REQUIRE_DMA=1` and `HAL_TEST_REQUIRE_G2D=1` turn that skip
//! into a failure.

#![cfg(target_os = "linux")]

use edgefirst_image::{
    CPUProcessor, ConvertOptions, Crop, Error, G2DProcessor, ImageProcessorTrait, Region,
};
use edgefirst_tensor::known_issue::{self, probe};
use edgefirst_tensor::{
    CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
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

/// Blits an NV12 image into `view` of a 640x480 RGBA image and checks that no
/// byte outside the view changed. Returns a description when the output is
/// garbled.
///
/// # Panics
///
/// When the blit writes below or to the right of the view, and when it fails
/// other than by declining with the padding on.
fn view_blit(
    g2d: &mut G2DProcessor,
    view: Region,
    padded: bool,
    garbled_above: u32,
) -> Option<String> {
    const POISON: u8 = 0x55;
    let (pw, ph) = (640usize, 480usize);
    let name = format!("{}x{}", view.width, view.height);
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
            let inside = |x: usize, y: usize| {
                (view.x..view.x + view.width).contains(&x)
                    && (view.y..view.y + view.height).contains(&y)
            };
            let mut got = Vec::with_capacity(view.width * view.height * 4);
            let mut outside = 0usize;
            for y in 0..ph {
                for x in 0..pw {
                    let px = &pixels[(y * pw + x) * 4..][..4];
                    if inside(x, y) {
                        got.extend_from_slice(px);
                    } else {
                        outside += px.iter().filter(|&&b| b != POISON).count();
                    }
                }
            }
            let diff = Diff::of(&got, &flat(&want));
            probe::metric(&format!("max_diff_view_{name}"), f64::from(diff.max));
            probe::metric(&format!("mean_diff_view_{name}"), diff.mean());
            probe::metric(
                &format!("bytes_written_outside_view_{name}"),
                outside as f64,
            );
            assert_eq!(
                outside, 0,
                "the blit wrote {outside} bytes outside the {name} destination view"
            );
            (diff.max > garbled_above).then(|| {
                format!(
                    "{name} view: max_diff={} mean_diff={:.2}",
                    diff.max,
                    diff.mean()
                )
            })
        }
        Err(Error::NotSupported(why)) if padded => {
            probe::metric(&format!("declined_view_{name}"), 1.0);
            probe::note(&format!("{name} view: G2D declined: {why}"));
            None
        }
        Err(e) => panic!("G2D failed the NV12 blit into a {name} view: {e}"),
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

    for view in [
        Region::new(160, 120, 320, 101),
        Region::new(160, 120, 321, 100),
    ] {
        if let Some(why) = view_blit(&mut g2d, view, padded, GARBLED_ABOVE) {
            garbled.push(why);
        }
    }

    let pad = [200u8, 30, 90, 255];
    let (lw, lh) = (321usize, 480usize);
    let src = image(lw, lh, PixelFormat::Nv12, TensorMemory::DmaBuf);
    fill_patterned_nv12(&src, false);
    let mut dst = image(640, lh, PixelFormat::Rgba, TensorMemory::DmaBuf);
    let letterbox = ConvertOptions::new().crop(Crop::letterbox(pad));
    match g2d.convert(&src, &mut dst, Some(letterbox)) {
        Ok(()) => {
            let pixels = flat(&dst);
            let columns = (0..640)
                .filter(|x| (0..lh).any(|y| pixels[(y * 640 + x) * 4..][..4] != pad))
                .count();
            probe::metric("letterbox_columns_written_321", columns as f64);
            assert!(
                columns <= lw,
                "the letterbox blit wrote {columns} columns for a {lw}-wide placed image"
            );
        }
        Err(Error::NotSupported(why)) if padded => {
            probe::metric("declined_letterbox_321", 1.0);
            probe::note(&format!("321-wide letterbox: G2D declined: {why}"));
        }
        Err(e) => panic!("G2D failed the 321-wide letterbox blit: {e}"),
    }

    if !garbled.is_empty() {
        probe::bug("odd-chroma-garbled", &garbled.join("; "));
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
