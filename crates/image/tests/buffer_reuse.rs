// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The processor's internal buffers grow to the largest request and are
//! reused: after a warm-up, converts at smaller crops allocate nothing, and
//! `release_buffers` frees every buffer without changing what the next
//! convert writes.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use edgefirst_image::{
    ComputeBackend, ConvertOptions, ImageProcessor, ImageProcessorConfig, ImageProcessorTrait,
    Region,
};
use edgefirst_tensor::{
    BufferStats, CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorMemory,
    TensorTrait,
};

#[path = "../../tensor/tests/support/outcome.rs"]
#[allow(dead_code)]
mod outcome;

/// The DMA require gate: a skip here fails under `HAL_TEST_REQUIRE_DMA=1`.
#[path = "../../tensor/tests/support/dma_require.rs"]
#[allow(dead_code)]
mod dma_require;

edgefirst_test_env::launch_check!(Gl);

/// Whether `p` has an OpenGL backend. Writes a skip and returns `false` when
/// it has none.
///
/// # Panics
///
/// When it has none and GL tests must run here
/// (`edgefirst_test_env::Feature::requirement`).
fn gl_or_skip(p: &ImageProcessor, what: &str) -> bool {
    let why = "OpenGL not available";
    let require = edgefirst_test_env::Feature::Gl.requirement();
    let run = edgefirst_test_env::decide(p.opengl.is_some(), require.as_deref(), what, why);
    if !run {
        edgefirst_test_env::skipped(what, why);
    }
    run
}

type Crop = (usize, usize, usize, usize);

const CROPS: [Crop; 14] = [
    (0, 0, 1920, 1080),
    (10, 7, 1600, 900),
    (101, 53, 1280, 720),
    (0, 0, 1000, 1000),
    (33, 17, 960, 540),
    (5, 5, 800, 600),
    (0, 1, 640, 480),
    (7, 9, 512, 512),
    (1, 1, 320, 240),
    (1, 1, 1919, 1079),
    (64, 64, 1024, 768),
    (13, 29, 1366, 768),
    (0, 40, 1920, 1000),
    (100, 0, 800, 1080),
];

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Held for a test's whole body so descriptor counts are not disturbed by the
/// other tests' processors.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn processor(backend: ComputeBackend) -> ImageProcessor {
    ImageProcessor::with_config(ImageProcessorConfig {
        backend,
        ..Default::default()
    })
    .expect("processor")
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
        *b = (i.wrapping_mul(2654435761) >> 7) as u8;
    }
    t
}

fn bytes_of(t: &TensorDyn) -> Vec<u8> {
    t.as_u8().unwrap().map().unwrap().as_slice().to_vec()
}

fn allocations(p: &ImageProcessor) -> Vec<(&'static str, &'static str, u64)> {
    p.buffer_stats()
        .expect("stats")
        .iter()
        .map(|s| (s.backend, s.name, s.allocations))
        .collect()
}

fn total_bytes(stats: &[BufferStats]) -> usize {
    stats.iter().map(|s| s.bytes).sum()
}

fn crop_options((x, y, w, h): Crop) -> ConvertOptions {
    ConvertOptions::new().source(Some(Region::new(x, y, w, h)))
}

/// The buffers `p` allocates once per convert of a `src_fmt` source held in
/// memory.
fn recreated_per_convert(
    p: &ImageProcessor,
    src_fmt: PixelFormat,
) -> Vec<(&'static str, &'static str)> {
    let nv = matches!(
        src_fmt,
        PixelFormat::Nv12 | PixelFormat::Nv16 | PixelFormat::Nv24
    );
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/313
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/379
    if nv
        && p.opengl
            .as_ref()
            .is_some_and(|gl| gl.recreates_uploaded_nv_textures())
    {
        return vec![
            ("opengl", "nv_luma_texture"),
            ("opengl", "nv_chroma_texture"),
        ];
    }
    Vec::new()
}

/// Warms the processor with the full-frame crop, a source-sized convert, two
/// near-full crops, a full-width band and a full-height column, checks the
/// other crops allocate nothing but the buffers [`recreated_per_convert`]
/// lists, once each per convert, then that a release empties every buffer,
/// the next convert allocates again and writes the same bytes. Returns the
/// stats after the warm-up.
fn assert_reuse(
    p: &mut ImageProcessor,
    src_fmt: PixelFormat,
    dst_fmt: PixelFormat,
) -> Vec<BufferStats> {
    let src = image(1920, 1080, src_fmt);
    let mut dst = image(640, 640, dst_fmt);
    let mut whole = image(1920, 1080, dst_fmt);
    let path = format!("{src_fmt:?} -> {dst_fmt:?}");

    let near_full = (8, 8, 1904, 1064);
    let band = (0, 8, 1920, 1064);
    let column = (8, 0, 1904, 1080);
    let warm_crops = [CROPS[0], CROPS[9], near_full, band, column];
    for crop in warm_crops {
        p.convert(&src, &mut dst, Some(crop_options(crop)))
            .unwrap_or_else(|e| panic!("{path} warm-up crop {crop:?}: {e}"));
    }
    p.convert(&src, &mut whole, None).expect("source size");
    let mut want = allocations(p);
    let stats = p.buffer_stats().expect("stats");
    let recreated = recreated_per_convert(p, src_fmt);

    for crop in CROPS.iter().filter(|c| !warm_crops.contains(c)) {
        p.convert(&src, &mut dst, Some(crop_options(*crop)))
            .unwrap_or_else(|e| panic!("{path} crop {crop:?}: {e}"));
        for (backend, name, n) in &mut want {
            if recreated.contains(&(*backend, *name)) {
                *n += 1;
            }
        }
        assert_eq!(
            allocations(p),
            want,
            "{path}: crop {crop:?} allocated; recreated per convert: {recreated:?}"
        );
    }
    let last = bytes_of(&dst);

    p.release_buffers().expect("release");
    let released = p.buffer_stats().expect("stats");
    assert_eq!(total_bytes(&released), 0, "bytes held after a release");
    for s in &released {
        assert_eq!(s.bytes, 0, "{}/{} holds bytes", s.backend, s.name);
    }

    p.convert(&src, &mut dst, Some(crop_options(CROPS[CROPS.len() - 1])))
        .expect("after release");
    assert!(
        bytes_of(&dst) == last,
        "{path}: output changed after release"
    );
    let again = p.buffer_stats().expect("stats");
    assert!(
        total_bytes(&again) > 0,
        "{path}: nothing held after the convert"
    );
    let count = |v: &[(&str, &str, u64)]| v.iter().map(|e| e.2).sum::<u64>();
    assert!(
        count(&allocations(p)) > count(&want),
        "{path}: the convert after a release did not allocate"
    );
    stats
}

#[test]
fn cpu_yuyv_upscale_reuses_buffers() {
    let _serial = serial();
    let mut p = processor(ComputeBackend::Cpu);
    let stats = assert_reuse(&mut p, PixelFormat::Yuyv, PixelFormat::Rgba);
    assert!(total_bytes(&stats) > 0);
}

#[test]
fn cpu_packed_rgb_destination_reuses_buffers() {
    let _serial = serial();
    let mut p = processor(ComputeBackend::Cpu);
    let stats = assert_reuse(&mut p, PixelFormat::Rgba, PixelFormat::Rgb);
    assert!(total_bytes(&stats) > 0);
}

#[test]
fn cpu_format_convert_then_resize_reuses_buffers() {
    let _serial = serial();
    let mut p = processor(ComputeBackend::Cpu);
    let stats = assert_reuse(&mut p, PixelFormat::Nv12, PixelFormat::Rgb);
    let held = |name: &str| stats.iter().find(|s| s.name == name).map_or(0, |s| s.bytes);
    assert!(held("convert_tmp") > 0);
    assert!(held("convert_src_sub") > 0);
}

#[test]
fn auto_backend_reuses_buffers_on_every_path() {
    let _serial = serial();
    for (src, dst) in [
        (PixelFormat::Yuyv, PixelFormat::Rgba),
        (PixelFormat::Rgba, PixelFormat::Rgb),
        (PixelFormat::Nv12, PixelFormat::Rgb),
    ] {
        let mut p = processor(ComputeBackend::Auto);
        assert_reuse(&mut p, src, dst);
    }
}

#[test]
fn gl_buffers_are_listed_and_released_when_gl_is_available() {
    let _serial = serial();
    let mut p = processor(ComputeBackend::OpenGl);
    if !gl_or_skip(&p, "gl_buffers_are_listed_and_released") {
        return;
    }
    let stats = assert_reuse(&mut p, PixelFormat::Yuyv, PixelFormat::Rgba);
    let gl: Vec<_> = stats.iter().filter(|s| s.backend == "opengl").collect();
    if !gl.iter().any(|s| s.bytes > 0) {
        outcome::report_skip("gl_buffers_are_listed_and_released: OpenGL did not convert");
        return;
    }
    let held = |name: &str| gl.iter().find(|s| s.name == name).map(|s| s.bytes);
    assert_eq!(held("source_texture"), Some(1920 * 1080 * 2));
    assert_eq!(held("render_texture"), Some(1920 * 1080 * 4));
}

#[test]
fn buffer_stats_lists_cpu_then_gl_with_unique_names() {
    let _serial = serial();
    let mut p = processor(ComputeBackend::Auto);
    let src = image(1920, 1080, PixelFormat::Nv12);
    let mut dst = image(640, 640, PixelFormat::Rgb);
    p.convert(&src, &mut dst, None).expect("convert");
    let stats = p.buffer_stats().expect("stats");
    assert!(!stats.is_empty());
    let first_gl = stats
        .iter()
        .position(|s| s.backend == "opengl")
        .unwrap_or(stats.len());
    assert!(stats[..first_gl].iter().all(|s| s.backend == "cpu"));
    assert!(stats[first_gl..].iter().all(|s| s.backend == "opengl"));
    assert!(stats.iter().all(|s| s.backend != "g2d"));
    for backend in ["cpu", "opengl"] {
        let mut names: Vec<_> = stats
            .iter()
            .filter(|s| s.backend == backend)
            .map(|s| s.name)
            .collect();
        let n = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), n, "{backend} lists a buffer twice");
    }
    for s in &stats {
        assert!(
            s.bytes == 0 || s.allocations > 0,
            "{} holds unallocated bytes",
            s.name
        );
    }
}

#[test]
fn cpu_buffer_bytes_match_the_held_images() {
    let _serial = serial();
    let mut p = processor(ComputeBackend::Cpu);
    let src = image(1920, 1080, PixelFormat::Yuyv);
    let mut dst = image(640, 640, PixelFormat::PlanarRgb);
    p.convert(&src, &mut dst, None).expect("convert");
    let stats = p.buffer_stats().expect("stats");
    let held = |name: &str| stats.iter().find(|s| s.name == name).unwrap().bytes;
    for (name, image) in [
        ("convert_tmp", 1920 * 1080 * 3),
        ("convert_tmp2", 640 * 640 * 3),
    ] {
        let bytes = held(name);
        assert!(
            (image..image + 64).contains(&bytes),
            "{name}: {bytes} bytes for a {image}-byte image"
        );
    }
    // The resampler, or the resize rows on unequal cores, holds at least the
    // 640-row intermediate of the columns read at three bytes per pixel.
    assert!(held("resizer") + held("resize_rows") >= 1900 * 640 * 3);
    for s in &stats {
        if !["convert_tmp", "convert_tmp2", "resizer", "resize_rows"].contains(&s.name) {
            assert_eq!(s.bytes, 0, "{} holds bytes", s.name);
        }
    }
}

/// The number of descriptors the process holds.
#[cfg(target_os = "linux")]
fn open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd").expect("fd dir").count()
}

/// Panics when a descriptor count in `counts`, taken one per cycle, differs
/// from `start`. Where the GL driver closes fence descriptors in batches, panics
/// instead when the most held in the second half of the cycles exceeds the most
/// held in the first half.
#[cfg(target_os = "linux")]
fn assert_descriptors_kept(p: &ImageProcessor, start: usize, counts: &[usize]) {
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/386
    let batched = p
        .opengl
        .as_ref()
        .is_some_and(|gl| gl.defers_fence_fd_close());
    if !batched {
        for (n, &count) in (2..).zip(counts) {
            assert_eq!(count, start, "descriptors after cycle {n}");
        }
        return;
    }
    let (early, late) = counts.split_at(counts.len() / 2);
    let (early, late) = (early.iter().max(), late.iter().max());
    assert!(
        late <= early,
        "descriptors grow: at most {early:?} in the first {} cycles, {late:?} after",
        counts.len() / 2
    );
}

#[test]
#[cfg(target_os = "linux")]
fn repeated_release_and_convert_neither_grows_nor_leaks_descriptors() {
    let _serial = serial();
    let mut p = processor(ComputeBackend::Auto);
    let src = image(1920, 1080, PixelFormat::Nv12);
    let mut dst = image(640, 640, PixelFormat::Rgb);

    let cycle = |p: &mut ImageProcessor, dst: &mut TensorDyn| {
        p.release_buffers().expect("release");
        for (x, y, w, h) in [CROPS[0], CROPS[5], CROPS[8]] {
            let options = ConvertOptions::new().source(Some(Region::new(x, y, w, h)));
            p.convert(&src, dst, Some(options)).expect("convert");
        }
    };
    cycle(&mut p, &mut dst);
    let start = open_fds();
    let bytes = total_bytes(&p.buffer_stats().expect("stats"));
    let mut fds = Vec::new();
    for n in 2..=50 {
        cycle(&mut p, &mut dst);
        fds.push(open_fds());
        assert_eq!(
            total_bytes(&p.buffer_stats().expect("stats")),
            bytes,
            "held bytes after cycle {n}"
        );
    }
    assert_descriptors_kept(&p, start, &fds);
}

#[test]
#[cfg(target_os = "linux")]
fn repeated_release_of_a_staged_dma_upscale_neither_grows_nor_leaks_descriptors() {
    const NAME: &str = "repeated_release_of_a_staged_dma_upscale";
    let _serial = serial();
    if !dma_require::available_or_skip(edgefirst_tensor::is_dma_available(), NAME) {
        return;
    }
    let mut p = processor(ComputeBackend::OpenGl);
    if !gl_or_skip(&p, NAME) {
        return;
    }
    let dma_image = |w: usize, h: usize, format: PixelFormat| {
        TensorDyn::image(
            w,
            h,
            format,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            CpuAccess::ReadWrite,
        )
        .expect("DMA image")
    };
    let src = dma_image(640, 480, PixelFormat::Yuyv);
    src.as_u8()
        .unwrap()
        .map_mut()
        .unwrap()
        .as_mut_slice()
        .iter_mut()
        .enumerate()
        .for_each(|(i, b)| *b = (i.wrapping_mul(2654435761) >> 7) as u8);
    let mut dst = dma_image(1280, 960, PixelFormat::Rgba);
    let options = ConvertOptions::new().source(Some(Region::new(64, 48, 320, 240)));

    let mut cycle = |p: &mut ImageProcessor| {
        p.release_buffers().expect("release");
        p.convert(&src, &mut dst, Some(options)).expect("convert");
        p.buffer_stats().expect("stats")
    };
    let stats = cycle(&mut p);
    let staged = stats
        .iter()
        .find(|s| s.name == "yuyv_stage")
        .is_some_and(|s| s.bytes > 0);
    if !staged {
        outcome::report_skip(&format!("{NAME}: the upscale was not staged"));
        return;
    }
    let start = open_fds();
    let bytes = total_bytes(&stats);
    let mut fds = Vec::new();
    for n in 2..=50 {
        let stats = cycle(&mut p);
        fds.push(open_fds());
        assert_eq!(total_bytes(&stats), bytes, "held bytes after cycle {n}");
    }
    assert_descriptors_kept(&p, start, &fds);
}
