// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Timed probes of the OpenGL paths a platform routes around.
//!
//! Each probe runs one workload in the mode the process environment selects
//! and prints its timing as `known-issue-metric` lines.

#![cfg(all(
    any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "android",
        target_os = "windows"
    ),
    feature = "opengl"
))]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};

use edgefirst_image::{
    CPUProcessor, ConvertOptions, Crop, Error, GLProcessorThreaded, ImageProcessor,
    ImageProcessorTrait, MaskOverlay,
};
use edgefirst_tensor::known_issue::probe::{self, Mode};
use edgefirst_tensor::{
    CpuAccess, DType, DetectBox, PixelFormat, Segmentation, Tensor, TensorDyn, TensorMapTrait,
    TensorMemory,
};

const TINY: (usize, usize) = (64, 64);
const MODEL: (usize, usize) = (640, 640);
const HD: (usize, usize) = (1280, 720);
const FULL_HD: (usize, usize) = (1920, 1080);
const UHD: (usize, usize) = (3840, 2160);

/// Largest byte difference at which two 8-bit images count as equal.
const TOLERANCE: u8 = 2;

/// Routes `log` records to stderr at `info`, or at the level `RUST_LOG` names.
fn init_log() {
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .try_init();
}

/// The processor the process environment selects. `Err` carries the reason
/// the forced backend did not come up.
fn processor() -> Result<ImageProcessor, String> {
    init_log();
    match ImageProcessor::new() {
        Ok(proc) => Ok(proc),
        Err(Error::ForcedBackendUnavailable(why)) => Err(format!("no forced backend: {why}")),
        Err(e) => panic!("ImageProcessor::new failed: {e}"),
    }
}

/// A processor that holds only the OpenGL backend.
fn gl_only() -> Result<ImageProcessor, String> {
    let proc = processor()?;
    assert!(
        proc.opengl.is_some() && proc.cpu.is_none(),
        "this probe runs with EDGEFIRST_FORCE_BACKEND=opengl"
    );
    Ok(proc)
}

/// A processor that holds only the CPU backend.
fn cpu_only() -> Result<ImageProcessor, String> {
    let proc = processor()?;
    assert!(
        proc.opengl.is_none() && proc.cpu.is_some(),
        "this mode of the probe runs with EDGEFIRST_FORCE_BACKEND=cpu"
    );
    Ok(proc)
}

/// A processor that holds the OpenGL and CPU backends and no G2D.
fn gl_then_cpu() -> Result<ImageProcessor, String> {
    let proc = processor()?;
    if proc.opengl.is_none() {
        return Err("no OpenGL backend".into());
    }
    assert!(
        proc.cpu.is_some(),
        "this probe runs without EDGEFIRST_FORCE_BACKEND"
    );
    #[cfg(target_os = "linux")]
    assert!(
        proc.g2d.is_none(),
        "this probe runs with EDGEFIRST_DISABLE_G2D=1"
    );
    Ok(proc)
}

fn gl(proc: &ImageProcessor) -> &GLProcessorThreaded {
    proc.opengl.as_ref().expect("OpenGL backend")
}

/// An image from `proc`, in `memory` or in the memory the processor prefers.
fn image(
    proc: &ImageProcessor,
    (w, h): (usize, usize),
    format: PixelFormat,
    dtype: DType,
    memory: Option<TensorMemory>,
) -> TensorDyn {
    proc.create_image(w, h, format, dtype, memory, CpuAccess::ReadWrite)
        .unwrap_or_else(|e| panic!("{w}x{h} {format:?}/{dtype:?} image: {e}"))
}

/// Writes `tight`, rows packed without padding, into `t` at its row pitch.
fn fill(t: &TensorDyn, tight: &[u8]) {
    let rows = t.shape()[0];
    let row = tight.len() / rows;
    let stride = t.effective_row_stride().unwrap_or(row);
    let mut map = t.map_bytes(CpuAccess::Write).expect("map the source");
    let out = map.as_mut_slice();
    for (y, line) in tight.chunks_exact(row).enumerate() {
        out[y * stride..y * stride + row].copy_from_slice(line);
    }
}

/// The bytes of `t` with the row padding removed.
fn flat(t: &TensorDyn) -> Vec<u8> {
    let mut out = vec![0u8; t.shape().iter().product::<usize>() * t.dtype().size()];
    t.copy_to_flat(&mut out).expect("read the image back");
    out
}

/// The elements of a float image.
fn floats(t: &TensorDyn) -> Vec<f32> {
    let bytes = flat(t);
    match t.dtype() {
        DType::F16 => bytes
            .chunks_exact(2)
            .map(|b| half::f16::from_ne_bytes([b[0], b[1]]).to_f32())
            .collect(),
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => panic!("{other:?} is not a float image"),
    }
}

/// Red rising left to right, green rising top to bottom, blue the inverse of
/// red.
fn rgba_pattern((w, h): (usize, usize)) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let r = (x * 255 / (w - 1)) as u8;
            out.extend_from_slice(&[r, (y * 255 / (h - 1)) as u8, 255 - r, 255]);
        }
    }
    out
}

/// A diagonal luma ramp with U rising left to right and V rising top to
/// bottom.
fn yuyv_pattern((w, h): (usize, usize)) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 2);
    for y in 0..h {
        let luma = |x: usize| (16 + (x + y) * 219 / (w + h)) as u8;
        for x in (0..w).step_by(2) {
            let u = (16 + x * 224 / w) as u8;
            let v = (16 + y * 224 / h) as u8;
            out.extend_from_slice(&[luma(x), u, luma(x + 1), v]);
        }
    }
    out
}

/// A diagonal luma ramp over a checkerboard of two saturated chroma pairs in
/// 32-pixel squares.
fn nv12_pattern((w, h): (usize, usize)) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3 / 2);
    for y in 0..h {
        for x in 0..w {
            out.push((16 + (x + y) * 219 / (w + h)) as u8);
        }
    }
    for y in 0..h / 2 {
        for x in 0..w / 2 {
            let uv = if (x / 16 + y / 16) % 2 == 0 {
                [90, 240]
            } else {
                [240, 110]
            };
            out.extend_from_slice(&uv);
        }
    }
    out
}

fn pattern(format: PixelFormat, size: (usize, usize)) -> Vec<u8> {
    match format {
        PixelFormat::Rgba => rgba_pattern(size),
        PixelFormat::Yuyv => yuyv_pattern(size),
        PixelFormat::Nv12 => nv12_pattern(size),
        other => panic!("no pattern for {other:?}"),
    }
}

/// The largest and the mean absolute byte difference between two images.
fn byte_diff(got: &[u8], want: &[u8]) -> (u8, f64) {
    assert_eq!(got.len(), want.len(), "the compared images differ in size");
    let mut max = 0u8;
    let mut sum = 0u64;
    for (g, w) in got.iter().zip(want) {
        let d = g.abs_diff(*w);
        max = max.max(d);
        sum += u64::from(d);
    }
    (max, sum as f64 / got.len() as f64)
}

/// `src` converted by the CPU backend into a host image with the size,
/// format and element type of `like`.
fn cpu_reference(src: &TensorDyn, like: &TensorDyn, options: Option<ConvertOptions>) -> TensorDyn {
    let mut out = TensorDyn::image(
        like.width().expect("image width"),
        like.height().expect("image height"),
        like.format().expect("image format"),
        like.dtype(),
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("CPU reference image");
    CPUProcessor::new()
        .convert(src, &mut out, options)
        .expect("CPU reference convert");
    out
}

/// Whether the OpenGL backend of an auto-chain processor ran all `total`
/// converts, from the count it `declined`.
fn ran_on_gl(declined: u64, total: u64) -> bool {
    assert!(
        declined == 0 || declined == total,
        "the OpenGL backend declined {declined} of {total} converts"
    );
    probe::note(if declined == 0 {
        "backend: opengl"
    } else {
        "backend: cpu"
    });
    declined == 0
}

/// Times an Rgba 1280x720 to PlanarRgb 640x640 convert into a `dtype`
/// destination. With the workaround off the destination must be in `memory`,
/// and the OpenGL backend must render a `Pbo` one.
fn float_convert(dtype: DType, memory: TensorMemory) {
    let mut proc = match gl_then_cpu() {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };
    let off = probe::mode() == Mode::Off;
    let support = proc.supported_render_dtypes();
    let renders = match dtype {
        DType::F16 => support.f16,
        _ => support.f32,
    };
    probe::note(&format!("float render support: {support:?}"));
    assert!(
        !off || renders,
        "the OpenGL backend reports no {dtype:?} render support with the workaround off"
    );

    let src = image(&proc, HD, PixelFormat::Rgba, DType::U8, None);
    fill(&src, &rgba_pattern(HD));
    let mut dst = image(&proc, MODEL, PixelFormat::PlanarRgb, dtype, None);
    probe::note(&format!(
        "source {:?}, destination {:?}",
        src.memory(),
        dst.memory()
    ));
    if renders && dst.memory() != memory {
        assert!(
            !(off && memory == TensorMemory::Pbo),
            "the off mode of this probe runs with EDGEFIRST_FORCE_TRANSFER=pbo; \
             create_image returned a {:?} destination",
            dst.memory()
        );
        return probe::skip(&format!(
            "create_image returned a {:?} destination, not {memory:?}",
            dst.memory()
        ));
    }

    let (warmup, iters) = (3, 20);
    let before = proc.convert_fallback_count();
    let median = probe::median_ms(warmup, iters, || {
        proc.convert(&src, &mut dst, None).expect("float convert");
    });
    let declined = proc.convert_fallback_count() - before;
    probe::metric("median_ms", median);
    let on_gl = ran_on_gl(declined, (warmup + iters) as u64);
    if off && !on_gl {
        assert!(
            memory == TensorMemory::DmaBuf,
            "the OpenGL backend declined the float convert with the workaround off"
        );
        probe::note(
            "the OpenGL backend declined the float DMA-BUF destination with the workaround off",
        );
    }
    if on_gl {
        let want = floats(&cpu_reference(&src, &dst, None));
        let max = floats(&dst)
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        probe::metric("max_abs_diff_vs_cpu", f64::from(max));
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/339
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vivante_float_f16_dma() {
    float_convert(DType::F16, TensorMemory::DmaBuf);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/339
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vivante_float_f16_pbo() {
    float_convert(DType::F16, TensorMemory::Pbo);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/339
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vivante_float_f32_pbo() {
    float_convert(DType::F32, TensorMemory::Pbo);
}

/// Columns and rows of the grid the mask instances are laid out on.
const GRID: (usize, usize) = (10, 8);
/// Side of one instance mask, in texels.
const MASK: usize = 40;
const MASK_COLOR: [u8; 4] = [255, 96, 0, 255];

/// The pixel rectangle `[x0, y0, x1, y1]` of instance `i` in a 640x640
/// frame.
fn instance_rect(i: usize) -> [usize; 4] {
    let (cw, ch) = (MODEL.0 / GRID.0, MODEL.1 / GRID.1);
    let (x, y) = ((i % GRID.0) * cw, (i / GRID.0) * ch);
    [x + 8, y + 8, x + cw - 8, y + ch - 8]
}

/// `count` detections with a fully set mask each, one per grid cell.
fn mask_instances(count: usize) -> (Vec<DetectBox>, Vec<Segmentation>) {
    (0..count)
        .map(|i| {
            let [x0, y0, x1, y1] = instance_rect(i);
            let [xmin, xmax] = [x0, x1].map(|x| x as f32 / MODEL.0 as f32);
            let [ymin, ymax] = [y0, y1].map(|y| y as f32 / MODEL.1 as f32);
            let detect = DetectBox {
                bbox: [xmin, ymin, xmax, ymax].into(),
                score: 0.9,
                label: 0,
            };
            let mask = Tensor::<u8>::from_slice(&[255u8; MASK * MASK], &[MASK, MASK, 1])
                .expect("instance mask");
            let segmentation = Segmentation {
                xmin,
                ymin,
                xmax,
                ymax,
                segmentation: mask.into(),
            };
            (detect, segmentation)
        })
        .unzip()
}

/// Checks that the centre of each of the first `count` grid cells of `dst`
/// carries the mask colour and the centre of every other cell is clear.
fn assert_instances_drawn(dst: &TensorDyn, count: usize) {
    let px = flat(dst);
    for i in 0..GRID.0 * GRID.1 {
        let [x0, y0, x1, y1] = instance_rect(i);
        let at = ((y0 + y1) / 2 * MODEL.0 + (x0 + x1) / 2) * 4;
        let rgb = &px[at..at + 3];
        if i < count {
            assert!(
                rgb[0] >= 128 && rgb[2] < 64,
                "instance {i} of {count} is not drawn: centre pixel {rgb:?}"
            );
        } else {
            assert_eq!(rgb, [0, 0, 0], "cell {i} is drawn with {count} instances");
        }
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/340
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vivante_mask_draw_drain() {
    let mut proc = match gl_only() {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };
    proc.set_class_colors(&[MASK_COLOR]).expect("class colours");
    let mut dst = image(&proc, MODEL, PixelFormat::Rgba, DType::U8, None);
    let mut checked = image(&proc, MODEL, PixelFormat::Rgba, DType::U8, None);
    probe::note(&format!("destination {:?}", dst.memory()));

    for (count, name) in [
        (5, "median_ms_5_instances"),
        (20, "median_ms"),
        (80, "median_ms_80_instances"),
    ] {
        let (detect, masks) = mask_instances(count);
        let median = probe::median_ms(5, 40, || {
            proc.draw_decoded_masks(&mut dst, &detect, &masks, MaskOverlay::default())
                .expect("mask draw");
        });
        probe::metric(name, median);
        proc.draw_decoded_masks(&mut checked, &detect, &masks, MaskOverlay::default())
            .expect("mask draw");
        assert_instances_drawn(&checked, count);
    }
}

/// Checks that `EDGEFIRST_GL_CPU_LATENCY` is the value this mode runs with.
/// `Err` carries the reason the request cannot be held on this host.
fn cpu_latency_request() -> Result<(), String> {
    let want = match probe::mode() {
        Mode::On => "on",
        Mode::Off => "off",
    };
    assert_eq!(
        std::env::var("EDGEFIRST_GL_CPU_LATENCY").ok().as_deref(),
        Some(want),
        "this mode of the probe runs with EDGEFIRST_GL_CPU_LATENCY={want}"
    );
    #[cfg(target_os = "linux")]
    {
        std::fs::OpenOptions::new()
            .write(true)
            .open("/dev/cpu_dma_latency")
            .map(drop)
            .map_err(|e| format!("no write access to /dev/cpu_dma_latency: {e}"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("no /dev/cpu_dma_latency on this platform".into())
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/341
#[test]
#[ignore = "known-issue probe"]
fn known_issue_adreno_cpu_latency_convert() {
    if let Err(why) = cpu_latency_request() {
        return probe::skip(&why);
    }
    let mut proc = match gl_only() {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };

    let src = image(&proc, FULL_HD, PixelFormat::Yuyv, DType::U8, None);
    fill(&src, &yuyv_pattern(FULL_HD));
    let mut dst = image(&proc, HD, PixelFormat::Rgba, DType::U8, None);
    probe::note(&format!(
        "source {:?}, destination {:?}",
        src.memory(),
        dst.memory()
    ));
    let median = probe::median_ms(10, 200, || {
        proc.convert(&src, &mut dst, None)
            .expect("Yuyv 1080p to Rgba 720p convert");
    });
    probe::metric("median_ms", median);

    let src = image(&proc, TINY, PixelFormat::Rgba, DType::U8, None);
    fill(&src, &rgba_pattern(TINY));
    let mut dst = image(&proc, TINY, PixelFormat::Rgba, DType::U8, None);
    let median = probe::median_ms(10, 500, || {
        proc.convert(&src, &mut dst, None).expect("Rgba 64x64 copy");
    });
    probe::metric("tiny_copy_median_ms", median);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/341
#[test]
#[ignore = "known-issue probe"]
fn known_issue_adreno_cpu_latency_parallel() {
    if let Err(why) = cpu_latency_request() {
        return probe::skip(&why);
    }
    parallel_scaling(GPU_BOUND, 20, 15);
}

/// How a probe's source reaches the OpenGL backend without an import.
#[derive(Clone, Copy, Debug)]
enum Upload {
    Host,
    Pbo,
}

/// Times `src` converted to Rgba 640x640 and to Rgba 1920x1080 through the
/// auto chain, and through the CPU backend alone. With the workaround off the
/// OpenGL backend must have fed every source through `upload`.
fn yuv_upload(proc: &mut ImageProcessor, src: &TensorDyn, upload: Upload) {
    let off = probe::mode() == Mode::Off;
    for (size, suffix) in [(MODEL, ""), (FULL_HD, "_same_size")] {
        let mut dst = image(proc, size, PixelFormat::Rgba, DType::U8, None);
        probe::note(&format!(
            "source {:?}, {}x{} destination {:?}",
            src.memory(),
            size.0,
            size.1,
            dst.memory()
        ));

        let (warmup, iters) = (5, 30);
        let feeds = |proc: &ImageProcessor| {
            let stats = gl(proc).convert_stats().expect("convert stats");
            match upload {
                Upload::Host => stats.src_uploads,
                Upload::Pbo => stats.src_pbo_uploads,
            }
        };
        let (declined_before, fed_before) = (proc.convert_fallback_count(), feeds(proc));
        let median = probe::median_ms(warmup, iters, || {
            proc.convert(src, &mut dst, None).expect("convert");
        });
        let declined = proc.convert_fallback_count() - declined_before;
        let fed = feeds(proc) - fed_before;
        probe::metric(&format!("median_ms{suffix}"), median);
        let total = (warmup + iters) as u64;
        let on_gl = ran_on_gl(declined, total);
        assert!(
            !off || on_gl,
            "the OpenGL backend declined the {upload:?} source with the workaround off"
        );
        assert!(
            !on_gl || fed >= total,
            "the OpenGL backend fed {fed} of {total} sources through the {upload:?} upload"
        );

        let mut cpu = CPUProcessor::new();
        let median = probe::median_ms(warmup, iters, || {
            cpu.convert(src, &mut dst, None).expect("CPU convert");
        });
        probe::metric(&format!("cpu_median_ms{suffix}"), median);
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/342
#[test]
#[ignore = "known-issue probe"]
fn known_issue_yuv_upload_yuyv_host() {
    let mut proc = match gl_then_cpu() {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };
    let src = image(
        &proc,
        FULL_HD,
        PixelFormat::Yuyv,
        DType::U8,
        Some(TensorMemory::Mem),
    );
    fill(&src, &yuyv_pattern(FULL_HD));
    yuv_upload(&mut proc, &src, Upload::Host);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/342
#[test]
#[ignore = "known-issue probe"]
fn known_issue_yuv_upload_nv12_pbo() {
    let mut proc = match gl_then_cpu() {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };
    let src: TensorDyn = gl(&proc)
        .create_pbo_image(FULL_HD.0, FULL_HD.1, PixelFormat::Nv12)
        .expect("Nv12 PBO image")
        .into();
    fill(&src, &nv12_pattern(FULL_HD));
    yuv_upload(&mut proc, &src, Upload::Pbo);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/343
#[test]
#[ignore = "known-issue probe"]
fn known_issue_planar_rgb_from_yuyv_4k() {
    let selected = match probe::mode() {
        Mode::Off => gl_only(),
        Mode::On => cpu_only(),
    };
    let mut proc = match selected {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };
    let src = image(&proc, UHD, PixelFormat::Yuyv, DType::U8, None);
    fill(&src, &yuyv_pattern(UHD));
    let mut dst = image(&proc, UHD, PixelFormat::PlanarRgb, DType::U8, None);
    probe::note(&format!(
        "source {:?}, destination {:?}",
        src.memory(),
        dst.memory()
    ));
    let median = probe::median_ms(2, 12, || {
        proc.convert(&src, &mut dst, None)
            .expect("Yuyv to PlanarRgb convert at 3840x2160");
    });
    probe::metric("median_ms", median);
    if let Some(gl) = &proc.opengl {
        let stats = gl.convert_stats().expect("convert stats");
        probe::note(&format!("backend: opengl, {stats:?}"));
    } else {
        probe::note("backend: cpu");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/344
#[test]
#[ignore = "known-issue probe"]
fn known_issue_bgra_render_target() {
    let mut proc = match gl_only() {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };
    let src = image(&proc, FULL_HD, PixelFormat::Rgba, DType::U8, None);
    fill(&src, &rgba_pattern(FULL_HD));
    let mut dst = image(
        &proc,
        FULL_HD,
        PixelFormat::Bgra,
        DType::U8,
        Some(TensorMemory::Mem),
    );
    probe::note(&format!("source {:?}", src.memory()));
    match proc.convert(&src, &mut dst, None) {
        Ok(()) => {}
        Err(Error::NotSupported(why)) if why.contains("destination texture") => {
            return probe::skip(&format!("no BGRA render target: {why}"));
        }
        Err(e) => panic!("Rgba to Bgra convert: {e}"),
    }
    let median = probe::median_ms(5, 30, || {
        proc.convert(&src, &mut dst, None)
            .expect("Rgba to Bgra convert");
    });
    probe::metric("median_ms", median);

    let got = flat(&dst);
    let want = flat(&cpu_reference(&src, &dst, None));
    let exchanged: Vec<u8> = want
        .chunks_exact(4)
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect();
    let (max, mean) = byte_diff(&got, &want);
    let (exchanged_max, _) = byte_diff(&got, &exchanged);
    probe::metric("max_diff_vs_cpu", f64::from(max));
    probe::metric("mean_diff_vs_cpu", mean);
    if max > TOLERANCE {
        let detail = format!(
            "max diff {max} and mean diff {mean:.3} against the CPU, \
             max diff {exchanged_max} against the CPU with red and blue exchanged"
        );
        if exchanged_max <= TOLERANCE {
            probe::bug("bgra-swizzle", &detail);
        }
        panic!("the Bgra output matches the CPU in neither channel order: {detail}");
    }
}

/// One convert shape of the multi-processor probes.
#[derive(Clone, Copy)]
struct Cell {
    src: (PixelFormat, (usize, usize)),
    dst: (PixelFormat, (usize, usize)),
    letterbox: bool,
    zero_copy: bool,
}

const OVERHEAD: Cell = Cell {
    src: (PixelFormat::Rgba, TINY),
    dst: (PixelFormat::Rgb, TINY),
    letterbox: false,
    zero_copy: false,
};

const GPU_BOUND: Cell = Cell {
    src: (PixelFormat::Nv12, HD),
    dst: (PixelFormat::Rgb, MODEL),
    letterbox: true,
    zero_copy: true,
};

impl Cell {
    /// A filled source and a destination: a zero-copy source and the
    /// processor's preferred destination where the cell asks for them and the
    /// host serves zero-copy buffers, host memory otherwise.
    fn buffers(&self, proc: &ImageProcessor) -> (TensorDyn, TensorDyn) {
        let zero_copy = self.zero_copy && edgefirst_tensor::is_gpu_buffer_available();
        let (src_memory, dst_memory) = if zero_copy {
            (Some(TensorMemory::DmaBuf), None)
        } else {
            (Some(TensorMemory::Mem), Some(TensorMemory::Mem))
        };
        let src = image(proc, self.src.1, self.src.0, DType::U8, src_memory);
        fill(&src, &pattern(self.src.0, self.src.1));
        let dst = image(proc, self.dst.1, self.dst.0, DType::U8, dst_memory);
        (src, dst)
    }

    fn options(&self) -> Option<ConvertOptions> {
        self.letterbox
            .then(|| ConvertOptions::new().crop(Crop::letterbox([114, 114, 114, 255])))
    }
}

/// The median wall time, in milliseconds, of a round in which each of
/// `procs` OpenGL processors makes `per_round` converts of `cell` on its own
/// thread, over `rounds` rounds. `Err` carries the reason a processor did
/// not come up.
fn parallel_round_ms(
    cell: Cell,
    procs: usize,
    per_round: usize,
    rounds: usize,
) -> Result<f64, String> {
    let start = Arc::new(Barrier::new(procs + 1));
    let done = Arc::new(Barrier::new(procs + 1));
    let stop = Arc::new(AtomicBool::new(false));
    let failure = Arc::new(Mutex::new(None::<String>));
    let (ready, readiness) = mpsc::channel::<Result<(), String>>();

    let workers: Vec<_> = (0..procs)
        .map(|i| {
            let (start, done) = (Arc::clone(&start), Arc::clone(&done));
            let (stop, failure) = (Arc::clone(&stop), Arc::clone(&failure));
            let ready = ready.clone();
            let (go, proceed) = mpsc::channel::<bool>();
            let handle = std::thread::spawn(move || {
                let mut proc = match gl_only() {
                    Ok(proc) => proc,
                    Err(why) => {
                        let _ = ready.send(Err(why));
                        return;
                    }
                };
                let (src, mut dst) = cell.buffers(&proc);
                if i == 0 {
                    probe::note(&format!(
                        "source {:?}, destination {:?}",
                        src.memory(),
                        dst.memory()
                    ));
                }
                let _ = ready.send(Ok(()));
                drop(ready);
                if !proceed.recv().unwrap_or(false) {
                    return;
                }
                loop {
                    start.wait();
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let failed = failure.lock().expect("failure slot").is_some();
                    for _ in 0..if failed { 0 } else { per_round } {
                        if let Err(e) = proc.convert(&src, &mut dst, cell.options()) {
                            *failure.lock().expect("failure slot") =
                                Some(format!("processor {i}: {e}"));
                            break;
                        }
                    }
                    done.wait();
                }
            });
            (handle, go)
        })
        .collect();
    drop(ready);

    let setup: Vec<_> = (0..procs).map(|_| readiness.recv()).collect();
    let all_ready = setup.iter().all(|r| matches!(r, Ok(Ok(()))));
    for (_, go) in &workers {
        let _ = go.send(all_ready);
    }
    let median = all_ready.then(|| {
        let median = probe::median_ms(2, rounds, || {
            start.wait();
            done.wait();
        });
        stop.store(true, Ordering::Release);
        start.wait();
        median
    });
    for (handle, _) in workers {
        if let Err(panic) = handle.join() {
            std::panic::resume_unwind(panic);
        }
    }
    if let Some(Ok(Err(why))) = setup.into_iter().find(|r| matches!(r, Ok(Err(_)))) {
        return Err(why);
    }
    if let Some(e) = failure.lock().expect("failure slot").take() {
        panic!("convert failed: {e}");
    }
    Ok(median.expect("every processor came up"))
}

/// Reports the round time of `cell` with two processors as `median_ms`, the
/// round time with one, and the two-processor throughput relative to one.
fn parallel_scaling(cell: Cell, per_round: usize, rounds: usize) {
    let timed = parallel_round_ms(cell, 1, per_round, rounds)
        .and_then(|single| Ok((single, parallel_round_ms(cell, 2, per_round, rounds)?)));
    let (single, pair) = match timed {
        Ok(timed) => timed,
        Err(why) => return probe::skip(&why),
    };
    probe::metric("median_ms", pair);
    probe::metric("single_processor_median_ms", single);
    probe::metric("converts_per_processor", per_round as f64);
    probe::metric("scaling_2_processors", 2.0 * single / pair);
}

/// Checks that `EDGEFIRST_GL_SERIALIZE` is `full` in the `on` mode and
/// reports its value.
fn serialize_policy() {
    let policy = std::env::var("EDGEFIRST_GL_SERIALIZE").ok();
    if probe::mode() == Mode::On {
        assert_eq!(
            policy.as_deref(),
            Some("full"),
            "the on mode of this probe runs with EDGEFIRST_GL_SERIALIZE=full"
        );
    }
    probe::note(&format!("EDGEFIRST_GL_SERIALIZE: {policy:?}"));
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/346
#[test]
#[ignore = "known-issue probe"]
fn known_issue_parallel_tiny_converts() {
    serialize_policy();
    parallel_scaling(OVERHEAD, 200, 15);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/346
#[test]
#[ignore = "known-issue probe"]
fn known_issue_parallel_720p_converts() {
    serialize_policy();
    parallel_scaling(GPU_BOUND, 20, 15);
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/348
#[test]
#[ignore = "known-issue probe"]
fn known_issue_external_sampler_nv12() {
    let mut proc = match gl_only() {
        Ok(proc) => proc,
        Err(why) => return probe::skip(&why),
    };
    let src = image(&proc, HD, PixelFormat::Nv12, DType::U8, None);
    if src.memory() != TensorMemory::DmaBuf {
        return probe::skip(&format!(
            "create_image returned a {:?} Nv12 source; the external sampler reads a zero-copy import",
            src.memory()
        ));
    }
    fill(&src, &nv12_pattern(HD));
    let mut dst = image(&proc, HD, PixelFormat::Rgba, DType::U8, None);

    let (warmup, iters) = (10, 100);
    let feeds = |proc: &ImageProcessor| {
        let stats = gl(proc).convert_stats().expect("convert stats");
        let caches = gl(proc).egl_cache_stats().expect("import cache stats");
        [
            stats.src_imports,
            stats.src_uploads,
            caches.src.misses,
            caches.nv_r8.misses,
        ]
    };
    let before = feeds(&proc);
    let median = probe::median_ms(warmup, iters, || {
        proc.convert(&src, &mut dst, None)
            .expect("Nv12 to Rgba convert");
    });
    let after = feeds(&proc);
    probe::metric("median_ms", median);

    let [imports, uploads, external, r8] = [0, 1, 2, 3].map(|i| after[i] - before[i]);
    probe::note(&format!(
        "{imports} zero-copy source feeds and {uploads} uploads; \
         {external} external and {r8} R8 source imports"
    ));
    assert!(
        imports == (warmup + iters) as u64 && uploads == 0,
        "the Nv12 source was not imported zero-copy on every convert"
    );
    match probe::mode() {
        Mode::Off => assert!(
            external > 0 && r8 == 0,
            "the convert did not take the external sampler; \
             this mode runs with EDGEFIRST_NV_CONVERT_PATH=sampler"
        ),
        Mode::On => assert!(
            r8 > 0 && external == 0,
            "the convert did not take the R8 shader; \
             this mode runs with EDGEFIRST_NV_CONVERT_PATH=shader"
        ),
    }

    let want = flat(&cpu_reference(&src, &dst, None));
    let (max, mean) = byte_diff(&flat(&dst), &want);
    probe::metric("max_diff_vs_cpu", f64::from(max));
    probe::metric("mean_diff_vs_cpu", mean);
}
