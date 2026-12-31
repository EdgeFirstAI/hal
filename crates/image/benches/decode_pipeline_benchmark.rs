// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Decode → Letterbox pipeline benchmark measuring JPEG decode into a strided
//! input tensor followed by GPU/CPU letterbox convert to 640×640 output.
//!
//! 1. JPEG decode into an oversized (strided) input tensor
//! 2. Letterbox convert into model-sized output (640×640)
//!
//! ## Run
//! ```bash
//! cargo bench -p edgefirst-image --bench decode_pipeline_benchmark
//! ```

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
mod common;

use common::{run_bench, BenchSuite};

use edgefirst_codec::{Engine, ImageDecoder, ImageLoad};
use edgefirst_image::{Crop, ImageProcessor, ImageProcessorTrait};
use edgefirst_tensor::{DType, PixelFormat, TensorDyn};

const WARMUP: usize = 10;
const ITERATIONS: usize = 100;
const MODEL_W: usize = 640;
const MODEL_H: usize = 640;

struct TestImage {
    name: &'static str,
    filename: &'static str,
    width: usize,
    height: usize,
}

const TEST_IMAGES: &[TestImage] = &[
    TestImage {
        name: "zidane_1280x720",
        filename: "zidane.jpg",
        width: 1280,
        height: 720,
    },
    TestImage {
        name: "giraffe_640x640",
        filename: "giraffe.jpg",
        width: 640,
        height: 640,
    },
];

fn load_image_data(filename: &str) -> Vec<u8> {
    edgefirst_bench::testdata::read(filename)
}

/// Selects the engine the NV12 cells decode with and returns it: V4L2 when this platform has
/// the decoder and it decodes every test image into `input`, the CPU otherwise.
fn nv12_engine(decoder: &mut ImageDecoder, input: &mut TensorDyn) -> Engine {
    let listed = edgefirst_codec::capabilities().is_ok_and(|found| {
        found.iter().any(|c| {
            c.engine == Engine::V4l2
                && c.codec == edgefirst_codec::Codec::Jpeg
                && c.direction == edgefirst_codec::Direction::Decode
                && c.formats.contains(&PixelFormat::Nv12)
        })
    });
    decoder.set_engine(Engine::V4l2);
    let decodes = listed
        && TEST_IMAGES.iter().all(|img| {
            input
                .load_image(decoder, &load_image_data(img.filename))
                .is_ok()
        });
    if !decodes {
        decoder.set_engine(Engine::Cpu);
    }
    decoder.engine()
}

/// Benchmark: JPEG decode into strided tensor (decode only).
///
/// Colour JPEGs decode to their native NV12 layout; the decoder configures
/// the destination tensor's dims+format during the decode.
fn bench_decode_strided(suite: &mut BenchSuite) {
    println!("\n== Decode: JPEG → strided NV12 tensor ==\n");

    let mut decoder = ImageDecoder::new();

    // An oversized tensor, for a strided decode.
    let max_w = TEST_IMAGES.iter().map(|i| i.width).max().unwrap();
    let max_h = TEST_IMAGES.iter().map(|i| i.height).max().unwrap();
    let image = |memory| {
        TensorDyn::image(
            max_w,
            max_h,
            PixelFormat::Nv12,
            DType::U8,
            memory,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
    };
    // A DMA-BUF destination written by the V4L2 decoder where it decodes every test image,
    // host memory written by the CPU decoder otherwise.
    let dma = edgefirst_tensor::TensorMemory::DmaBuf;
    let mut candidate = dma.is_available().then(|| image(Some(dma)).ok()).flatten();
    let hardware = candidate
        .as_mut()
        .is_some_and(|input| nv12_engine(&mut decoder, input) == Engine::V4l2);
    let mut input = match candidate {
        Some(input) if hardware => input,
        _ => {
            decoder.set_engine(Engine::Cpu);
            image(None).unwrap()
        }
    };
    println!(
        "  engine: {}, destination memory: {:?}",
        decoder.engine(),
        input.memory()
    );
    let stride = input.effective_row_stride().unwrap_or(0);

    for img in TEST_IMAGES {
        let data = load_image_data(img.filename);
        let name = format!("decode_strided/{} (stride={})", img.name, stride);
        let throughput = (img.width * img.height * 3) as u64;

        // Warmup
        input.load_image(&mut decoder, &data).unwrap();

        let result = run_bench(&name, WARMUP, ITERATIONS, || {
            input.load_image(&mut decoder, &data).unwrap();
        });
        result.print_summary_with_throughput(throughput);
        suite.record(&result);
    }
}

/// Benchmark: full pipeline (decode + letterbox convert) with strided input.
///
/// `decode_fmt` is what the JPEG decodes to: `Nv12`, the native layout,
/// leaves the colour conversion to the convert; `Rgb` fuses it into the
/// decode (`ImageDecoder::set_output_format`). The NV12 cells are unprefixed;
/// the fused ones are prefixed `rgb_`.
fn bench_decode_convert(
    proc: &mut ImageProcessor,
    decode_fmt: PixelFormat,
    output_fmt: PixelFormat,
    layout_name: &str,
    suite: &mut BenchSuite,
) {
    let prefix = if decode_fmt == PixelFormat::Rgb {
        "rgb_"
    } else {
        ""
    };
    println!(
        "\n== Pipeline: decode to {} → letterbox {} (strided input) ==\n",
        common::format_name(decode_fmt),
        layout_name
    );

    let mut decoder = ImageDecoder::new();
    if decode_fmt == PixelFormat::Rgb {
        decoder.set_output_format(Some(PixelFormat::Rgb));
    }

    let max_w = TEST_IMAGES.iter().map(|i| i.width).max().unwrap();
    let max_h = TEST_IMAGES.iter().map(|i| i.height).max().unwrap();

    // Auto-select memory type: DMA if available, else Mem.
    let mut input = proc
        .create_image(
            max_w,
            max_h,
            decode_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .expect("Failed to create input tensor");
    let mut output = proc
        .create_image(
            MODEL_W,
            MODEL_H,
            output_fmt,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .expect("Failed to create output tensor");

    // The fused cells decode on the CPU; the NV12 cells on one engine for every image.
    if decode_fmt == PixelFormat::Rgb {
        decoder.set_engine(Engine::Cpu);
    } else {
        nv12_engine(&mut decoder, &mut input);
    }
    println!(
        "  engine: {}, input memory: {:?}",
        decoder.engine(),
        input.memory()
    );

    for img in TEST_IMAGES {
        let data = load_image_data(img.filename);
        // Full-source letterbox.
        let crop = Crop::letterbox([114, 114, 114, 255]);

        // Warmup all paths
        for _ in 0..WARMUP {
            input.load_image(&mut decoder, &data).unwrap();
            proc.convert(
                &input,
                &mut output,
                Some(edgefirst_image::ConvertOptions::new().crop(crop)),
            )
            .unwrap();
        }

        // Decode only
        let decode_name = format!("{prefix}pipeline_decode/{}/{}", layout_name, img.name);
        let decode_result = run_bench(&decode_name, 0, ITERATIONS, || {
            input.load_image(&mut decoder, &data).unwrap();
        });

        // Convert only (from last decoded image)
        input.load_image(&mut decoder, &data).unwrap();
        let convert_name = format!("{prefix}pipeline_convert/{}/{}", layout_name, img.name);
        let convert_result = run_bench(&convert_name, 0, ITERATIONS, || {
            proc.convert(
                &input,
                &mut output,
                Some(edgefirst_image::ConvertOptions::new().crop(crop)),
            )
            .unwrap();
        });

        // Full pipeline
        let pipeline_name = format!("{prefix}pipeline_full/{}/{}", layout_name, img.name);
        let throughput = (img.width * img.height * 3) as u64;
        let pipeline_result = run_bench(&pipeline_name, 0, ITERATIONS, || {
            input.load_image(&mut decoder, &data).unwrap();
            proc.convert(
                &input,
                &mut output,
                Some(edgefirst_image::ConvertOptions::new().crop(crop)),
            )
            .unwrap();
        });

        decode_result.print_summary();
        convert_result.print_summary();
        pipeline_result.print_summary_with_throughput(throughput);
        suite.record(&decode_result);
        suite.record(&convert_result);
        suite.record(&pipeline_result);
    }
}

fn main() {
    if std::env::var("RUST_LOG").is_err() {
        std::env::set_var("RUST_LOG", "warn");
    }
    env_logger::init();

    let args: Vec<String> = std::env::args().collect();
    let is_bench = args.iter().any(|a| a == "--bench");
    if !is_bench {
        println!("Usage: decode_pipeline_benchmark --bench");
        return;
    }

    println!("=== Decode → Letterbox Pipeline Benchmark ===");

    let mut suite = BenchSuite::from_args();

    // Decode-only benchmarks
    bench_decode_strided(&mut suite);

    // Full pipeline benchmarks
    let mut proc = ImageProcessor::new().expect("Failed to create ImageProcessor");

    for decode_fmt in [PixelFormat::Nv12, PixelFormat::Rgb] {
        bench_decode_convert(&mut proc, decode_fmt, PixelFormat::Rgb, "HWC", &mut suite);
        bench_decode_convert(
            &mut proc,
            decode_fmt,
            PixelFormat::PlanarRgb,
            "CHW",
            &mut suite,
        );
    }

    suite.finish();
}
