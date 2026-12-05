// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Vision pipeline benchmarks using the edgefirst-bench harness.
//!
//! All benchmarks run through `ImageProcessor`, which selects the best
//! available backend (OpenGL > G2D > CPU) automatically. Set
//! `EDGEFIRST_FORCE_BACKEND=cpu|g2d|opengl` to pin a specific backend.
//!
//! The harness runs all benchmarks sequentially in a single process with
//! no forking.
//!
//! ## Run benchmarks (host)
//! ```bash
//! cargo bench -p edgefirst-image --bench pipeline_benchmark
//! ```
//!
//! ## Run benchmarks (on-target, cross-compiled)
//! ```bash
//! ./pipeline_benchmark --bench
//! ```

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
mod common;

use common::{get_test_data, run_bench, BenchConfig, BenchSuite};

use edgefirst_image::{Crop, Flip, ImageProcessor, ImageProcessorTrait, Rotation};
use edgefirst_tensor::{DType, PixelFormat, TensorMapTrait, TensorTrait};

const WARMUP: usize = 10;
const ITERATIONS: usize = 100;

// =============================================================================
// Primary Benchmarks: Camera -> Model (letterbox)
// =============================================================================

fn bench_letterbox(configs: &[BenchConfig], proc: &mut ImageProcessor, suite: &mut BenchSuite) {
    println!("\n== Letterbox: Camera -> Model ==\n");

    for config in configs {
        let crop = Crop::letterbox([114, 114, 114, 255]);
        let throughput = config.throughput();
        let name = format!("letterbox/{}", config.id());

        let Ok(src) = proc.create_image(
            config.in_w,
            config.in_h,
            config.in_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        ) else {
            println!("  {:50} [skipped: allocation failed]", name);
            continue;
        };
        let data = get_test_data(config.in_w, config.in_h, config.in_fmt);
        src.as_u8().unwrap().map().unwrap().as_mut_slice()[..data.len()].copy_from_slice(data);
        let Ok(mut dst) = proc.create_image(
            config.out_w,
            config.out_h,
            config.out_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        ) else {
            println!("  {:50} [skipped: allocation failed]", name);
            continue;
        };

        // Pre-flight: skip unsupported format combos for this backend
        if let Err(e) = proc.convert(
            &src,
            &mut dst,
            Some(edgefirst_image::ConvertOptions::new().crop(crop)),
        ) {
            println!("  {:50} [unsupported: {}]", name, e);
            continue;
        }

        let result = run_bench(&name, WARMUP, ITERATIONS, || {
            proc.convert(
                &src,
                &mut dst,
                Some(edgefirst_image::ConvertOptions::new().crop(crop)),
            )
            .unwrap();
        });
        result.print_summary_with_throughput(throughput);
        suite.record(&result);
    }
}

// =============================================================================
// Secondary Benchmarks: Format Conversion (no resize)
// =============================================================================

fn bench_convert(configs: &[BenchConfig], proc: &mut ImageProcessor, suite: &mut BenchSuite) {
    println!("\n== Convert: Format Conversion ==\n");

    for config in configs {
        let throughput = config.throughput();
        let name = format!("convert/{}", config.id());

        let Ok(src) = proc.create_image(
            config.in_w,
            config.in_h,
            config.in_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        ) else {
            println!("  {:50} [skipped: allocation failed]", name);
            continue;
        };
        let data = get_test_data(config.in_w, config.in_h, config.in_fmt);
        src.as_u8().unwrap().map().unwrap().as_mut_slice()[..data.len()].copy_from_slice(data);
        let Ok(mut dst) = proc.create_image(
            config.out_w,
            config.out_h,
            config.out_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        ) else {
            println!("  {:50} [skipped: allocation failed]", name);
            continue;
        };

        // Pre-flight: skip unsupported format combos for this backend
        if let Err(e) = proc.convert(&src, &mut dst, None) {
            println!("  {:50} [unsupported: {}]", name, e);
            continue;
        }

        let result = run_bench(&name, WARMUP, ITERATIONS, || {
            proc.convert(&src, &mut dst, None).unwrap();
        });
        result.print_summary_with_throughput(throughput);
        suite.record(&result);
    }
}

// =============================================================================
// Resize Benchmarks: Resolution Change
// =============================================================================

fn bench_resize(configs: &[BenchConfig], proc: &mut ImageProcessor, suite: &mut BenchSuite) {
    println!("\n== Resize: Resolution Change ==\n");

    for config in configs {
        let throughput = config.throughput();
        let name = format!("resize/{}", config.id());

        let Ok(src) = proc.create_image(
            config.in_w,
            config.in_h,
            config.in_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        ) else {
            println!("  {:50} [skipped: allocation failed]", name);
            continue;
        };
        let data = get_test_data(config.in_w, config.in_h, config.in_fmt);
        src.as_u8().unwrap().map().unwrap().as_mut_slice()[..data.len()].copy_from_slice(data);
        let Ok(mut dst) = proc.create_image(
            config.out_w,
            config.out_h,
            config.out_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        ) else {
            println!("  {:50} [skipped: allocation failed]", name);
            continue;
        };

        // Pre-flight: skip unsupported format combos for this backend
        if let Err(e) = proc.convert(&src, &mut dst, None) {
            println!("  {:50} [unsupported: {}]", name, e);
            continue;
        }

        let result = run_bench(&name, WARMUP, ITERATIONS, || {
            proc.convert(&src, &mut dst, None).unwrap();
        });
        result.print_summary_with_throughput(throughput);
        suite.record(&result);
    }
}

// =============================================================================
// Rotation Benchmarks
// =============================================================================

fn bench_rotate(proc: &mut ImageProcessor, suite: &mut BenchSuite, max_width: usize) {
    println!("\n== Rotate ==\n");

    let rotations = [
        (Rotation::Clockwise90, "CW90"),
        (Rotation::Rotate180, "180"),
        (Rotation::CounterClockwise90, "CCW90"),
    ];
    let resolutions = [(1920, 1080, "1080p"), (3840, 2160, "4K")];

    for (w, h, res) in resolutions {
        if w > max_width {
            continue;
        }
        for (rotation, rot_name) in &rotations {
            let name = format!("rotate/{res}/{rot_name}/PixelFormat::Yuyv->PixelFormat::Rgba");

            let Ok(src) = proc.create_image(
                w,
                h,
                PixelFormat::Yuyv,
                DType::U8,
                None,
                edgefirst_tensor::CpuAccess::ReadWrite,
            ) else {
                println!("  {:50} [skipped: allocation failed]", name);
                continue;
            };
            let data = get_test_data(w, h, PixelFormat::Yuyv);
            src.as_u8().unwrap().map().unwrap().as_mut_slice()[..data.len()].copy_from_slice(data);

            // For CW90/CCW90 rotations, dst dimensions are swapped
            let (dw, dh) = match rotation {
                Rotation::Clockwise90 | Rotation::CounterClockwise90 => (h, w),
                _ => (w, h),
            };
            let Ok(mut dst) = proc.create_image(
                dw,
                dh,
                PixelFormat::Rgba,
                DType::U8,
                None,
                edgefirst_tensor::CpuAccess::ReadWrite,
            ) else {
                println!("  {:50} [skipped: allocation failed]", name);
                continue;
            };

            if let Err(e) = proc.convert(
                &src,
                &mut dst,
                Some(edgefirst_image::ConvertOptions::new().rotation(*rotation)),
            ) {
                println!("  {:50} [unsupported: {}]", name, e);
                continue;
            }

            let throughput = (w * h * 2) as u64; // PixelFormat::Yuyv = 2 bytes/pixel
            let result = run_bench(&name, WARMUP, ITERATIONS, || {
                proc.convert(
                    &src,
                    &mut dst,
                    Some(edgefirst_image::ConvertOptions::new().rotation(*rotation)),
                )
                .unwrap();
            });
            result.print_summary_with_throughput(throughput);
            suite.record(&result);
        }
    }
}

// =============================================================================
// Flip Benchmarks
// =============================================================================

fn bench_flip(proc: &mut ImageProcessor, suite: &mut BenchSuite, max_width: usize) {
    println!("\n== Flip ==\n");

    let flips = [
        (Flip::Horizontal, "horizontal"),
        (Flip::Vertical, "vertical"),
    ];
    let resolutions = [(1920, 1080, "1080p"), (3840, 2160, "4K")];

    for (w, h, res) in resolutions {
        if w > max_width {
            continue;
        }
        for (flip, flip_name) in &flips {
            let name = format!("flip/{res}/{flip_name}/PixelFormat::Yuyv->PixelFormat::Rgba");

            let Ok(src) = proc.create_image(
                w,
                h,
                PixelFormat::Yuyv,
                DType::U8,
                None,
                edgefirst_tensor::CpuAccess::ReadWrite,
            ) else {
                println!("  {:50} [skipped: allocation failed]", name);
                continue;
            };
            let data = get_test_data(w, h, PixelFormat::Yuyv);
            src.as_u8().unwrap().map().unwrap().as_mut_slice()[..data.len()].copy_from_slice(data);
            let Ok(mut dst) = proc.create_image(
                w,
                h,
                PixelFormat::Rgba,
                DType::U8,
                None,
                edgefirst_tensor::CpuAccess::ReadWrite,
            ) else {
                println!("  {:50} [skipped: allocation failed]", name);
                continue;
            };

            if let Err(e) = proc.convert(
                &src,
                &mut dst,
                Some(edgefirst_image::ConvertOptions::new().flip(*flip)),
            ) {
                println!("  {:50} [unsupported: {}]", name, e);
                continue;
            }

            let throughput = (w * h * 2) as u64; // PixelFormat::Yuyv = 2 bytes/pixel
            let result = run_bench(&name, WARMUP, ITERATIONS, || {
                proc.convert(
                    &src,
                    &mut dst,
                    Some(edgefirst_image::ConvertOptions::new().flip(*flip)),
                )
                .unwrap();
            });
            result.print_summary_with_throughput(throughput);
            suite.record(&result);
        }
    }
}

// =============================================================================
// Letterbox Pipeline Benchmarks: camera -> model with clear+resize
// =============================================================================

fn bench_letterbox_pipeline(
    proc: &mut ImageProcessor,
    suite: &mut BenchSuite,
    max_width: usize,
    skip_nv12_planar: bool,
) {
    println!("\n== Letterbox Pipeline: Realistic Camera -> Model ==\n");

    let pipelines: Vec<_> = [
        (1280, 720, "720p"),
        (1920, 1080, "1080p"),
        (3840, 2160, "4K"),
    ]
    .into_iter()
    .filter(|(w, _, _)| *w <= max_width)
    .collect();
    // (input_format, output_format, output_dtype) — u8 and i8 output variants
    let all_combos: Vec<(PixelFormat, PixelFormat, DType)> = vec![
        // u8 output
        (PixelFormat::Yuyv, PixelFormat::Rgba, DType::U8),
        (PixelFormat::Yuyv, PixelFormat::Rgb, DType::U8),
        (PixelFormat::Yuyv, PixelFormat::PlanarRgb, DType::U8),
        (PixelFormat::Nv12, PixelFormat::Rgba, DType::U8),
        (PixelFormat::Nv12, PixelFormat::Rgb, DType::U8),
        (PixelFormat::Nv12, PixelFormat::PlanarRgb, DType::U8),
        // packed RGB source
        (PixelFormat::Rgb, PixelFormat::Rgba, DType::U8),
        (PixelFormat::Rgb, PixelFormat::Rgb, DType::U8),
        (PixelFormat::Rgb, PixelFormat::PlanarRgb, DType::U8),
        // i8 output (int8 model input)
        (PixelFormat::Yuyv, PixelFormat::Rgb, DType::I8),
        (PixelFormat::Yuyv, PixelFormat::PlanarRgb, DType::I8),
        (PixelFormat::Nv12, PixelFormat::Rgb, DType::I8),
        (PixelFormat::Nv12, PixelFormat::PlanarRgb, DType::I8),
        (PixelFormat::Rgb, PixelFormat::Rgb, DType::I8),
        (PixelFormat::Rgb, PixelFormat::PlanarRgb, DType::I8),
    ];
    let combos: Vec<_> = all_combos
        .into_iter()
        .filter(|(inf, outf, _)| {
            !(skip_nv12_planar && *inf == PixelFormat::Nv12 && *outf == PixelFormat::PlanarRgb)
        })
        .collect();

    for (w, h, res) in pipelines {
        for (in_fmt, out_fmt, out_dtype) in &combos {
            let dtype_suffix = match out_dtype {
                DType::I8 => "_i8",
                _ => "",
            };
            let name = format!(
                "pipeline/{res}/{}->{}{dtype_suffix}/640x640",
                common::format_name(*in_fmt),
                common::format_name(*out_fmt),
            );

            let crop = Crop::letterbox([114, 114, 114, 255]);

            let Ok(src) = proc.create_image(
                w,
                h,
                *in_fmt,
                DType::U8,
                None,
                edgefirst_tensor::CpuAccess::ReadWrite,
            ) else {
                println!("  {:50} [skipped: allocation failed]", name);
                continue;
            };
            let data = get_test_data(w, h, *in_fmt);
            src.as_u8().unwrap().map().unwrap().as_mut_slice()[..data.len()].copy_from_slice(data);
            let Ok(mut dst) = proc.create_image(
                640,
                640,
                *out_fmt,
                *out_dtype,
                None,
                edgefirst_tensor::CpuAccess::ReadWrite,
            ) else {
                println!("  {:50} [skipped: allocation failed]", name);
                continue;
            };

            if let Err(e) = proc.convert(
                &src,
                &mut dst,
                Some(edgefirst_image::ConvertOptions::new().crop(crop)),
            ) {
                println!("  {:50} [unsupported: {}]", name, e);
                continue;
            }

            // Throughput from the input format's bytes.
            let throughput = BenchConfig::new(w, h, 640, 640, *in_fmt, *out_fmt).throughput();
            let result = run_bench(&name, WARMUP, ITERATIONS, || {
                proc.convert(
                    &src,
                    &mut dst,
                    Some(edgefirst_image::ConvertOptions::new().crop(crop)),
                )
                .unwrap();
            });
            result.print_summary_with_throughput(throughput);
            suite.record(&result);
        }
    }
}

// =============================================================================
// Main
// =============================================================================

fn main() {
    env_logger::init();
    let mut suite = BenchSuite::from_args();
    let mut proc = ImageProcessor::new().expect("Failed to create ImageProcessor");

    // Optional env var to limit maximum source resolution (e.g. BENCH_MAX_WIDTH=1920 skips 4K)
    let max_width: usize = std::env::var("BENCH_MAX_WIDTH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    // Optional: skip NV12 planar combos.
    let skip_nv12_planar = std::env::var("BENCH_SKIP_NV12_PLANAR").is_ok();

    println!("Pipeline Benchmark — edgefirst-bench harness");
    println!("  warmup={WARMUP}  iterations={ITERATIONS}");
    if max_width < usize::MAX {
        println!("  max_width={max_width} (filtering enabled)");
    }
    if skip_nv12_planar {
        println!("  skip_nv12_planar=true");
    }

    // --- Letterbox configs (720p, 1080p, 4K) ---
    let letterbox_configs = vec![
        // 720p camera -> YOLO standard (640x640)
        BenchConfig::new(1280, 720, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgba),
        BenchConfig::new(1280, 720, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(1280, 720, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(
            1280,
            720,
            640,
            640,
            PixelFormat::Yuyv,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(
            1280,
            720,
            640,
            640,
            PixelFormat::Yuyv,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(1280, 720, 640, 640, PixelFormat::Nv12, PixelFormat::Rgba),
        BenchConfig::new(1280, 720, 640, 640, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(1280, 720, 640, 640, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(
            1280,
            720,
            640,
            640,
            PixelFormat::Nv12,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(
            1280,
            720,
            640,
            640,
            PixelFormat::Nv12,
            PixelFormat::PlanarRgb,
        ),
        // 1080p camera -> YOLO standard (640x640)
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgba),
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(
            1920,
            1080,
            640,
            640,
            PixelFormat::Yuyv,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(
            1920,
            1080,
            640,
            640,
            PixelFormat::Yuyv,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Vyuy, PixelFormat::Rgba),
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Vyuy, PixelFormat::Rgb),
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Nv12, PixelFormat::Rgba),
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(
            1920,
            1080,
            640,
            640,
            PixelFormat::Nv12,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(
            1920,
            1080,
            640,
            640,
            PixelFormat::Nv12,
            PixelFormat::PlanarRgb,
        ),
        // 4K camera -> YOLO standard (640x640)
        BenchConfig::new(3840, 2160, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgba),
        BenchConfig::new(3840, 2160, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(3840, 2160, 640, 640, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(
            3840,
            2160,
            640,
            640,
            PixelFormat::Yuyv,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(
            3840,
            2160,
            640,
            640,
            PixelFormat::Yuyv,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(3840, 2160, 640, 640, PixelFormat::Nv12, PixelFormat::Rgba),
        BenchConfig::new(3840, 2160, 640, 640, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(3840, 2160, 640, 640, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(
            3840,
            2160,
            640,
            640,
            PixelFormat::Nv12,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(
            3840,
            2160,
            640,
            640,
            PixelFormat::Nv12,
            PixelFormat::PlanarRgb,
        ),
        // 4K camera -> YOLO hi-res (1280x1280)
        BenchConfig::new(3840, 2160, 1280, 1280, PixelFormat::Yuyv, PixelFormat::Rgba),
        BenchConfig::new(3840, 2160, 1280, 1280, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(3840, 2160, 1280, 1280, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(
            3840,
            2160,
            1280,
            1280,
            PixelFormat::Yuyv,
            PixelFormat::PlanarRgb,
        ),
        BenchConfig::new(3840, 2160, 1280, 1280, PixelFormat::Nv12, PixelFormat::Rgba),
        BenchConfig::new(3840, 2160, 1280, 1280, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(3840, 2160, 1280, 1280, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(
            3840,
            2160,
            1280,
            1280,
            PixelFormat::Nv12,
            PixelFormat::PlanarRgb,
        ),
        // PixelFormat::Bgra destinations
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Yuyv, PixelFormat::Bgra),
        BenchConfig::new(3840, 2160, 640, 640, PixelFormat::Yuyv, PixelFormat::Bgra),
        // PixelFormat::Nv16 input
        BenchConfig::new(1920, 1080, 640, 640, PixelFormat::Nv16, PixelFormat::Rgba),
    ];
    let is_nv12_planar =
        |c: &BenchConfig| c.in_fmt == PixelFormat::Nv12 && c.out_fmt == PixelFormat::PlanarRgb;
    let letterbox_configs: Vec<_> = letterbox_configs
        .into_iter()
        .filter(|c| c.in_w <= max_width)
        .filter(|c| !(skip_nv12_planar && is_nv12_planar(c)))
        .collect();
    bench_letterbox(&letterbox_configs, &mut proc, &mut suite);

    // --- Convert configs ---
    let convert_configs = vec![
        // 1080p conversions
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Yuyv, PixelFormat::Rgba),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Vyuy, PixelFormat::Rgba),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Vyuy, PixelFormat::Rgb),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Nv12, PixelFormat::Rgba),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Rgb, PixelFormat::Rgba),
        // 4K conversions
        BenchConfig::new(3840, 2160, 3840, 2160, PixelFormat::Yuyv, PixelFormat::Rgba),
        BenchConfig::new(3840, 2160, 3840, 2160, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(3840, 2160, 3840, 2160, PixelFormat::Yuyv, PixelFormat::Rgb),
        BenchConfig::new(3840, 2160, 3840, 2160, PixelFormat::Nv12, PixelFormat::Rgba),
        BenchConfig::new(3840, 2160, 3840, 2160, PixelFormat::Nv12, PixelFormat::Rgb),
        BenchConfig::new(3840, 2160, 3840, 2160, PixelFormat::Rgb, PixelFormat::Rgba),
        // PixelFormat::Bgra conversions
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Rgba, PixelFormat::Bgra),
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Rgb, PixelFormat::Bgra),
        // PixelFormat::Nv16 conversions
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Nv16, PixelFormat::Rgba),
        // PixelFormat::Grey destination
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Rgba, PixelFormat::Grey),
        // PixelFormat::Nv12 destination
        BenchConfig::new(1920, 1080, 1920, 1080, PixelFormat::Yuyv, PixelFormat::Nv12),
        BenchConfig::new(640, 480, 640, 480, PixelFormat::Yuyv, PixelFormat::Nv12),
    ];
    let convert_configs: Vec<_> = convert_configs
        .into_iter()
        .filter(|c| c.in_w <= max_width)
        .collect();
    bench_convert(&convert_configs, &mut proc, &mut suite);

    // --- Resize configs ---
    let resize_configs = vec![
        // 4K -> 1080p
        BenchConfig::new(3840, 2160, 1920, 1080, PixelFormat::Yuyv, PixelFormat::Rgba),
        BenchConfig::new(3840, 2160, 1920, 1080, PixelFormat::Yuyv, PixelFormat::Rgb),
        // 4K -> 720p
        BenchConfig::new(3840, 2160, 1280, 720, PixelFormat::Yuyv, PixelFormat::Rgba),
        // 1080p -> 720p
        BenchConfig::new(1920, 1080, 1280, 720, PixelFormat::Yuyv, PixelFormat::Rgba),
    ];
    let resize_configs: Vec<_> = resize_configs
        .into_iter()
        .filter(|c| c.in_w <= max_width)
        .collect();
    bench_resize(&resize_configs, &mut proc, &mut suite);

    // --- Rotation benchmarks ---
    bench_rotate(&mut proc, &mut suite, max_width);

    // --- Flip benchmarks ---
    bench_flip(&mut proc, &mut suite, max_width);

    // --- Letterbox pipeline ---
    bench_letterbox_pipeline(&mut proc, &mut suite, max_width, skip_nv12_planar);

    suite.finish();
    println!("\nDone.");
}
