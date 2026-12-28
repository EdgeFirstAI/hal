// SPDX-FileCopyrightText: Copyright 2025-2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Mask rendering benchmarks using a custom in-process harness.
//!
//! Benchmarks `draw_proto_masks` (fused proto→overlay) and `draw_decoded_masks`
//! (pre-decoded mask overlay) for both CPU and OpenGL backends.
//!
//! ## Run benchmarks (host)
//! ```bash
//! cargo bench -p edgefirst-image --bench mask_benchmark
//! ```
//!
//! ## Run benchmarks (on-target, cross-compiled)
//! ```bash
//! ./mask_benchmark --bench
//! ```

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
mod common;

use common::{run_bench, BenchSuite};

use edgefirst_decoder::{configs, ConfigOutput, Decoder, DecoderBuilder, Nms};
use edgefirst_image::{CPUProcessor, ImageProcessor, ImageProcessorTrait, MaskResolution};
use edgefirst_tensor::{DType, PixelFormat, Tensor, TensorDyn, TensorMapTrait, TensorTrait};
use edgefirst_tensor::{DetectBox, ProtoData, ProtoLayout, Segmentation};
use half::f16;
use ndarray::s;
use std::sync::LazyLock;

const WARMUP: usize = 10;
const ITERATIONS: usize = 100;

// Quantization parameters from the YOLOv8 segmentation test model.
const BOXES_SCALE: f32 = 0.019_484_945;
const BOXES_ZP: i32 = 20;
const PROTOS_SCALE: f32 = 0.020_889_873;
const PROTOS_ZP: i32 = -115;

const SCORE_THRESHOLD: f32 = 0.45;
const IOU_THRESHOLD: f32 = 0.45;

// Output image dimensions.
const OUTPUT_W: usize = 640;
const OUTPUT_H: usize = 640;

/// YOLOv8 segmentation model outputs, loaded from testdata/ at first access.
static BOXES_RAW: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("yolov8_boxes_116x8400.bin"));
static PROTOS_RAW: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("yolov8_protos_160x160x32.bin"));

/// Wrap the embedded int8 boxes fixture as a `[1, 116, 8400]` `TensorDyn::I8`.
fn load_boxes_tensor() -> TensorDyn {
    let bytes =
        unsafe { std::slice::from_raw_parts(BOXES_RAW.as_ptr() as *const i8, BOXES_RAW.len()) };
    let t = Tensor::<i8>::from_slice(bytes, &[1, 116, 8400]).unwrap();
    TensorDyn::I8(t)
}

/// Wrap the embedded int8 protos fixture as a `[1, 160, 160, 32]` (NHWC)
/// `TensorDyn::I8`.
fn load_protos_tensor() -> TensorDyn {
    let bytes =
        unsafe { std::slice::from_raw_parts(PROTOS_RAW.as_ptr() as *const i8, PROTOS_RAW.len()) };
    let t = Tensor::<i8>::from_slice(bytes, &[1, 160, 160, 32]).unwrap();
    TensorDyn::I8(t)
}

/// Build a YOLOv8-seg decoder with the fixture's quant params, score/IoU
/// thresholds, and class-agnostic NMS.
fn build_decoder() -> Decoder {
    let detection = configs::Detection {
        decoder: configs::DecoderType::Ultralytics,
        quantization: Some(configs::QuantTuple(BOXES_SCALE, BOXES_ZP)),
        shape: vec![1, 116, 8400],
        dshape: vec![],
        anchors: None,
        normalized: Some(true),
    };
    let protos = configs::Protos {
        decoder: configs::DecoderType::Ultralytics,
        quantization: Some(configs::QuantTuple(PROTOS_SCALE, PROTOS_ZP)),
        shape: vec![1, 160, 160, 32],
        dshape: vec![],
    };
    DecoderBuilder::default()
        .with_score_threshold(SCORE_THRESHOLD)
        .with_iou_threshold(IOU_THRESHOLD)
        .with_nms(Some(Nms::ClassAgnostic))
        .add_output(ConfigOutput::Detection(detection))
        .add_output(ConfigOutput::Protos(protos))
        .build()
        .expect("yolov8-seg bench decoder must build")
}

/// Decode into ProtoData (for `draw_proto_masks` benchmarks).
fn decode_proto_data() -> (Vec<DetectBox>, ProtoData) {
    let decoder = build_decoder();
    let boxes = load_boxes_tensor();
    let protos = load_protos_tensor();
    let inputs: Vec<&TensorDyn> = vec![&boxes, &protos];
    let mut output_boxes = Vec::with_capacity(50);
    let proto_data = decoder
        .decode_proto(&inputs, &mut output_boxes)
        .expect("decode_proto must succeed on bench fixture")
        .expect("yolov8-seg config produces ProtoData");
    (output_boxes, proto_data)
}

/// Materialize `Segmentation` masks from `ProtoData` with bounding boxes
/// clamped to `[0, 1]`.
fn materialize_segmentations(detect: &[DetectBox], proto_data: &ProtoData) -> Vec<Segmentation> {
    use edgefirst_tensor::{TensorDyn, TensorMapTrait, TensorTrait};
    // Dequantize protos to f32.
    let proto_shape = proto_data.protos.shape().to_vec();
    let (proto_h, proto_w, num_protos) = (proto_shape[0], proto_shape[1], proto_shape[2]);
    let proto_map = match &proto_data.protos {
        TensorDyn::I8(t) => {
            let m = t.map().unwrap();
            let (scale, zp) = match t.quantization().unwrap() {
                Some(q) => (q.scale()[0], q.zero_point().map_or(0, |z| z[0])),
                None => (1.0, 0),
            };
            let data: Vec<f32> = m
                .as_slice()
                .iter()
                .map(|v| (*v as f32 - zp as f32) * scale)
                .collect();
            ndarray::Array3::from_shape_vec((proto_h, proto_w, num_protos), data).unwrap()
        }
        TensorDyn::F32(t) => {
            let m = t.map().unwrap();
            ndarray::Array3::from_shape_vec((proto_h, proto_w, num_protos), m.as_slice().to_vec())
                .unwrap()
        }
        other => panic!("unsupported proto dtype for benchmark: {:?}", other.dtype()),
    };

    // Flatten mask_coefficients: [N, num_protos] → one row per detection.
    let coeff_rows: Vec<Vec<f32>> = match &proto_data.mask_coefficients {
        TensorDyn::F32(t) => {
            let m = t.map().unwrap();
            let slice = m.as_slice();
            (0..detect.len())
                .map(|i| slice[i * num_protos..(i + 1) * num_protos].to_vec())
                .collect()
        }
        TensorDyn::I8(t) => {
            let q = t
                .quantization()
                .unwrap()
                .expect("i8 mask coefficients must carry quant");
            let scale = q.scale()[0];
            let zp = q.zero_point().map(|z| z[0]).unwrap_or(0) as f32;
            let m = t.map().unwrap();
            let slice = m.as_slice();
            (0..detect.len())
                .map(|i| {
                    slice[i * num_protos..(i + 1) * num_protos]
                        .iter()
                        .map(|v| (*v as f32 - zp) * scale)
                        .collect()
                })
                .collect()
        }
        other => panic!(
            "unsupported mask_coeff dtype for benchmark: {:?}",
            other.dtype()
        ),
    };

    detect
        .iter()
        .zip(coeff_rows.iter())
        .map(|(det, coeff)| {
            let xmin = det.bbox.xmin.clamp(0.0, 1.0);
            let ymin = det.bbox.ymin.clamp(0.0, 1.0);
            let xmax = det.bbox.xmax.clamp(0.0, 1.0);
            let ymax = det.bbox.ymax.clamp(0.0, 1.0);

            // Map to proto-space pixel coordinates
            let x0 = (xmin * proto_w as f32) as usize;
            let y0 = (ymin * proto_h as f32) as usize;
            let x1 = ((xmax * proto_w as f32).ceil() as usize).min(proto_w);
            let y1 = ((ymax * proto_h as f32).ceil() as usize).min(proto_h);

            let roi_w = x1.saturating_sub(x0).max(1);
            let roi_h = y1.saturating_sub(y0).max(1);

            // Extract proto ROI and compute mask_coeff @ protos
            let roi = proto_map.slice(s![y0..y0 + roi_h, x0..x0 + roi_w, ..]);
            let coeff_arr: ndarray::Array2<f32> =
                ndarray::Array2::from_shape_vec((1, num_protos), coeff.clone()).unwrap();
            let protos_2d = roi
                .to_shape((roi_h * roi_w, num_protos))
                .unwrap()
                .reversed_axes();
            let mask = coeff_arr.dot(&protos_2d);
            let mask = mask
                .into_shape_with_order((roi_h, roi_w, 1))
                .unwrap()
                .mapv(|x: f32| {
                    let sigmoid = 1.0 / (1.0 + (-x).exp());
                    (sigmoid * 255.0).round() as u8
                });

            Segmentation {
                xmin: x0 as f32 / proto_w as f32,
                ymin: y0 as f32 / proto_h as f32,
                xmax: x1 as f32 / proto_w as f32,
                ymax: y1 as f32 / proto_h as f32,
                segmentation: edgefirst_tensor::Tensor::from_arrayview3(mask.view())
                    .unwrap()
                    .into(),
            }
        })
        .collect()
}

// =============================================================================
// dtype_dispatch: compare f32 vs f16 mask materialization paths
// =============================================================================

fn build_proto_dtypes(detect: &[DetectBox], proto_data_i8: &ProtoData) -> (ProtoData, ProtoData) {
    // Widen the i8 protos and mask coefficients to f32.
    let proto_h: usize;
    let proto_w: usize;
    let num_protos: usize;
    let protos_f32_vec: Vec<f32> = match &proto_data_i8.protos {
        TensorDyn::I8(t) => {
            let shape = TensorTrait::shape(t);
            proto_h = shape[0];
            proto_w = shape[1];
            num_protos = shape[2];
            let q = t
                .quantization()
                .unwrap()
                .expect("i8 protos must carry quant");
            let scale = q.scale()[0];
            let zp = q.zero_point().map(|z| z[0]).unwrap_or(0) as f32;
            let m = t.map().unwrap();
            m.as_slice()
                .iter()
                .map(|v| (*v as f32 - zp) * scale)
                .collect()
        }
        _ => panic!("expected i8 protos in fixture"),
    };

    let n_det = detect.len();
    let coeffs_f32_vec: Vec<f32> = match &proto_data_i8.mask_coefficients {
        TensorDyn::F32(t) => {
            let m = t.map().unwrap();
            m.as_slice().to_vec()
        }
        TensorDyn::F16(t) => {
            let m = t.map().unwrap();
            m.as_slice().iter().map(|v: &f16| v.to_f32()).collect()
        }
        TensorDyn::I8(t) => {
            let q = t
                .quantization()
                .unwrap()
                .expect("i8 mask coefficients must carry quant");
            let scale = q.scale()[0];
            let zp = q.zero_point().map(|z| z[0]).unwrap_or(0) as f32;
            let m = t.map().unwrap();
            m.as_slice()
                .iter()
                .map(|v| (*v as f32 - zp) * scale)
                .collect()
        }
        _ => panic!("unexpected coefficient dtype"),
    };

    let proto_shape = [proto_h, proto_w, num_protos];
    let coeff_shape = [n_det, num_protos];

    let f32_protos = Tensor::<f32>::from_slice(&protos_f32_vec, &proto_shape).unwrap();
    let f32_coeffs = Tensor::<f32>::from_slice(&coeffs_f32_vec, &coeff_shape).unwrap();
    let proto_f32 = ProtoData {
        mask_coefficients: TensorDyn::F32(f32_coeffs),
        protos: TensorDyn::F32(f32_protos),
        layout: ProtoLayout::Nhwc,
    };

    let protos_f16_vec: Vec<f16> = protos_f32_vec.iter().map(|v| f16::from_f32(*v)).collect();
    let coeffs_f16_vec: Vec<f16> = coeffs_f32_vec.iter().map(|v| f16::from_f32(*v)).collect();
    let f16_protos = Tensor::<f16>::from_slice(&protos_f16_vec, &proto_shape).unwrap();
    let f16_coeffs = Tensor::<f16>::from_slice(&coeffs_f16_vec, &coeff_shape).unwrap();
    let proto_f16 = ProtoData {
        mask_coefficients: TensorDyn::F16(f16_coeffs),
        protos: TensorDyn::F16(f16_protos),
        layout: ProtoLayout::Nhwc,
    };

    (proto_f32, proto_f16)
}

/// `proto_data_i8` with its i8 mask coefficients widened to i16 times 100, at zero point `zp`.
fn i16_coefficients(proto_data_i8: &ProtoData, zp: i32) -> ProtoData {
    let TensorDyn::I8(t) = &proto_data_i8.mask_coefficients else {
        panic!("expected i8 mask coefficients in fixture");
    };
    let shape = TensorTrait::shape(t).to_vec();
    let m = t.map().unwrap();
    let coeffs: Vec<i16> = m.as_slice().iter().map(|&v| i16::from(v) * 100).collect();
    let coeffs = Tensor::<i16>::from_slice(&coeffs, &shape)
        .unwrap()
        .with_quantization(edgefirst_tensor::Quantization::per_tensor(0.0002, zp))
        .unwrap();
    let TensorDyn::I8(p) = &proto_data_i8.protos else {
        panic!("expected i8 protos in fixture");
    };
    let protos = Tensor::<i8>::from_slice(p.map().unwrap().as_slice(), TensorTrait::shape(p))
        .unwrap()
        .with_quantization(edgefirst_tensor::Quantization::per_tensor(
            PROTOS_SCALE,
            PROTOS_ZP,
        ))
        .unwrap();
    ProtoData {
        mask_coefficients: TensorDyn::I16(coeffs),
        protos: TensorDyn::I8(protos),
        layout: proto_data_i8.layout,
    }
}

fn bench_materialize_dtype(suite: &mut BenchSuite) {
    println!("\n== materialize_masks: dtype dispatch (f32 vs f16) ==\n");
    println!("  Same workload through fused_*_f32_slice and fused_*_f16_slice.");
    println!("  f16 codegen depends on RUSTFLAGS — `-C target-cpu=cortex-a78ae`");
    println!("  enables ARMv8.2-FP16 native instructions; baseline aarch64 emits");
    println!("  soft-float helpers per element.\n");

    let (detect, proto_data_i8) = decode_proto_data();
    if detect.is_empty() {
        println!("  [skipped: no detections from fixture]\n");
        return;
    }
    println!("  N = {} detections (post-NMS)\n", detect.len());

    let (proto_f32, proto_f16) = build_proto_dtypes(&detect, &proto_data_i8);
    let cpu = CPUProcessor::new();

    // Proto-resolution materialize (160×160 per detection).
    {
        let name = "materialize_masks/proto_res/i8";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let _ = cpu
                .materialize_segmentations(&detect, &proto_data_i8, None)
                .unwrap();
        });
        result.print_summary();
        suite.record(&result);
    }
    {
        let name = "materialize_masks/proto_res/f32";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let _ = cpu
                .materialize_segmentations(&detect, &proto_f32, None)
                .unwrap();
        });
        result.print_summary();
        suite.record(&result);
    }
    {
        let name = "materialize_masks/proto_res/f16";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let _ = cpu
                .materialize_segmentations(&detect, &proto_f16, None)
                .unwrap();
        });
        result.print_summary();
        suite.record(&result);
    }

    // Scaled-resolution materialize (640×640 per detection).
    {
        let name = "materialize_masks/scaled_640x640/i8";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let _ = cpu
                .materialize_scaled_segmentations(&detect, &proto_data_i8, None, 640, 640)
                .unwrap();
        });
        result.print_summary();
        suite.record(&result);
    }
    {
        let name = "materialize_masks/scaled_640x640/f32";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let _ = cpu
                .materialize_scaled_segmentations(&detect, &proto_f32, None, 640, 640)
                .unwrap();
        });
        result.print_summary();
        suite.record(&result);
    }
    {
        let name = "materialize_masks/scaled_640x640/f16";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let _ = cpu
                .materialize_scaled_segmentations(&detect, &proto_f16, None, 640, 640)
                .unwrap();
        });
        result.print_summary();
        suite.record(&result);
    }

    // i16 coefficients (i8 × 100) over i8 protos, with and without a coefficient zero point.
    for zp in [0, 20] {
        let data = i16_coefficients(&proto_data_i8, zp);
        for (res, scaled) in [("proto_res", false), ("scaled_640x640", true)] {
            let name = format!("materialize_masks/{res}/i16xi8_zp{zp}");
            let result = run_bench(&name, WARMUP, ITERATIONS, || {
                let _ = if scaled {
                    cpu.materialize_scaled_segmentations(&detect, &data, None, 640, 640)
                } else {
                    cpu.materialize_segmentations(&detect, &data, None)
                }
                .unwrap();
            });
            result.print_summary();
            suite.record(&result);
        }
    }

    let _ = MaskResolution::Proto;
}

// =============================================================================
// decode_masks: CPU decode cost (not rendering)
// =============================================================================

fn bench_decode_masks(suite: &mut BenchSuite) {
    println!("\n== decode_masks: CPU Decode Cost ==\n");

    let decoder = build_decoder();
    let boxes_t = load_boxes_tensor();
    let protos_t = load_protos_tensor();
    let inputs: Vec<&TensorDyn> = vec![&boxes_t, &protos_t];

    // Proto-only decode: NMS + extract mask coefficients (no mask materialization).
    {
        let name = "decode_masks/proto";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let mut output_boxes = Vec::with_capacity(50);
            let _proto_data = decoder.decode_proto(&inputs, &mut output_boxes).unwrap();
        });
        result.print_summary();
        suite.record(&result);
    }

    // Full decode: NMS + extract proto data + materialize pixel masks on CPU.
    {
        let name = "decode_masks/materialize";
        let result = run_bench(name, WARMUP, ITERATIONS, || {
            let mut output_boxes = Vec::with_capacity(50);
            let proto_data = decoder
                .decode_proto(&inputs, &mut output_boxes)
                .unwrap()
                .expect("yolov8-seg config produces ProtoData");
            let _seg = materialize_segmentations(&output_boxes, &proto_data);
        });
        result.print_summary();
        suite.record(&result);
    }
}

// =============================================================================
// proto_extraction: isolate extract_proto_data_quant cost
// =============================================================================

fn bench_proto_extraction(suite: &mut BenchSuite) {
    println!("\n== proto_extraction: Extract ProtoData Cost ==\n");

    let decoder = build_decoder();
    let boxes_t = load_boxes_tensor();
    let protos_t = load_protos_tensor();
    let inputs: Vec<&TensorDyn> = vec![&boxes_t, &protos_t];

    // Run NMS once to get detection indices, then measure only the proto extraction.
    let mut warmup_boxes = Vec::with_capacity(50);
    let _ = decoder.decode_proto(&inputs, &mut warmup_boxes).unwrap();
    let n_detect = warmup_boxes.len();
    println!("  {n_detect} detections; measuring proto extraction (i8 copy + coeff dequant)\n");

    let name = "proto_extraction";
    let result = run_bench(name, WARMUP, ITERATIONS, || {
        let mut output_boxes = Vec::with_capacity(50);
        let _proto_data = decoder.decode_proto(&inputs, &mut output_boxes).unwrap();
    });
    result.print_summary();
    suite.record(&result);
}

// =============================================================================
// draw_proto_masks/forced_opengl: pure GL path (no hybrid)
// =============================================================================

fn bench_draw_proto_masks_forced_opengl(suite: &mut BenchSuite) {
    println!("\n== draw_proto_masks/forced_opengl: Pure GL Proto Path ==\n");

    // Create a processor forced to OpenGL only.
    // SAFETY: benchmarks are single-threaded.
    unsafe { std::env::set_var("EDGEFIRST_FORCE_BACKEND", "opengl") };
    let proc = ImageProcessor::new();
    unsafe { std::env::remove_var("EDGEFIRST_FORCE_BACKEND") };

    let Ok(mut proc) = proc else {
        println!("  [skipped: OpenGL ImageProcessor creation failed]");
        return;
    };

    let (detect, proto_data) = decode_proto_data();
    let n_detect = detect.len();
    println!("  Decoded {n_detect} detections for benchmarking\n");

    let name = "draw_proto_masks/forced_opengl";
    let Ok(mut dst) = proc.create_image(
        OUTPUT_W,
        OUTPUT_H,
        PixelFormat::Rgba,
        DType::U8,
        None,
        edgefirst_tensor::CpuAccess::ReadWrite,
    ) else {
        println!("  {:50} [skipped: allocation failed]", name);
        return;
    };

    if let Err(e) = proc.draw_proto_masks(&mut dst, &detect, &proto_data, Default::default()) {
        println!("  {:50} [unsupported: {}]", name, e);
        return;
    }

    let result = run_bench(name, WARMUP, ITERATIONS, || {
        proc.draw_proto_masks(&mut dst, &detect, &proto_data, Default::default())
            .unwrap();
    });
    result.print_summary();
    suite.record(&result);
}

// =============================================================================
// draw_proto_masks/gl/<dtype>: per-dtype GL proto-render cells
// =============================================================================

/// Tile the decoded detections and coefficient rows out to `count`.
/// Coefficient rows cycle the decoded rows (dtype and quantization preserved);
/// protos are rebuilt verbatim.
fn tile_proto_data(
    detect: &[DetectBox],
    proto: &ProtoData,
    count: usize,
) -> (Vec<DetectBox>, ProtoData) {
    let det: Vec<DetectBox> = detect.iter().copied().cycle().take(count).collect();

    // Cycle the leading (row) axis of a flat tensor buffer out to `count`
    // rows, returning the new data and shape.
    fn cycle_rows<T: Copy>(s: &[T], shape: &[usize], count: usize) -> (Vec<T>, Vec<usize>) {
        let row = shape[1..].iter().product::<usize>();
        let rows = shape[0];
        let mut out = Vec::with_capacity(count * row);
        for i in 0..count {
            let r = i % rows;
            out.extend_from_slice(&s[r * row..(r + 1) * row]);
        }
        let mut new_shape = shape.to_vec();
        new_shape[0] = count;
        (out, new_shape)
    }

    let coeffs = match &proto.mask_coefficients {
        TensorDyn::F32(t) => {
            let m = t.map().unwrap();
            let (d, s) = cycle_rows(m.as_slice(), TensorTrait::shape(t), count);
            TensorDyn::F32(Tensor::from_slice(&d, &s).unwrap())
        }
        TensorDyn::F16(t) => {
            let m = t.map().unwrap();
            let (d, s) = cycle_rows(m.as_slice(), TensorTrait::shape(t), count);
            TensorDyn::F16(Tensor::from_slice(&d, &s).unwrap())
        }
        TensorDyn::I8(t) => {
            let m = t.map().unwrap();
            let (d, s) = cycle_rows(m.as_slice(), TensorTrait::shape(t), count);
            drop(m);
            let mut nt = Tensor::<i8>::from_slice(&d, &s).unwrap();
            if let Some(q) = t.quantization().unwrap() {
                nt.set_quantization(q.clone()).unwrap();
            }
            TensorDyn::I8(nt)
        }
        other => panic!("unsupported coeff dtype for tiling: {:?}", other.dtype()),
    };

    let protos = match &proto.protos {
        TensorDyn::F32(t) => {
            let m = t.map().unwrap();
            TensorDyn::F32(Tensor::from_slice(m.as_slice(), TensorTrait::shape(t)).unwrap())
        }
        TensorDyn::F16(t) => {
            let m = t.map().unwrap();
            TensorDyn::F16(Tensor::from_slice(m.as_slice(), TensorTrait::shape(t)).unwrap())
        }
        TensorDyn::I8(t) => {
            let mut nt = {
                let m = t.map().unwrap();
                Tensor::<i8>::from_slice(m.as_slice(), TensorTrait::shape(t)).unwrap()
            };
            if let Some(q) = t.quantization().unwrap() {
                nt.set_quantization(q.clone()).unwrap();
            }
            TensorDyn::I8(nt)
        }
        other => panic!("unsupported proto dtype for tiling: {:?}", other.dtype()),
    };

    (
        det,
        ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: proto.layout,
        },
    )
}

/// `proto` with its int8 mask coefficients dequantized to float32.
fn float32_coefficients(proto: ProtoData) -> ProtoData {
    let TensorDyn::I8(t) = &proto.mask_coefficients else {
        panic!(
            "expected int8 coefficients, got {:?}",
            proto.mask_coefficients.dtype()
        );
    };
    let (scale, zp) = match t.quantization().unwrap() {
        Some(q) => (q.scale()[0], q.zero_point().map_or(0, |z| z[0])),
        None => (1.0, 0),
    };
    let values: Vec<f32> = {
        let m = t.map().unwrap();
        m.as_slice()
            .iter()
            .map(|&v| (v as i32 - zp) as f32 * scale)
            .collect()
    };
    let coeffs = Tensor::<f32>::from_slice(&values, TensorTrait::shape(t)).unwrap();
    ProtoData {
        mask_coefficients: TensorDyn::F32(coeffs),
        protos: proto.protos,
        layout: proto.layout,
    }
}

/// `proto`, whose int8 protos are channel-last, with them channel-first.
fn int8_protos_channel_first(proto: ProtoData) -> ProtoData {
    let TensorDyn::I8(t) = &proto.protos else {
        panic!("expected int8 protos, got {:?}", proto.protos.dtype());
    };
    let shape = TensorTrait::shape(t);
    let (h, w, k) = (shape[0], shape[1], shape[2]);
    let mut nt = {
        let m = t.map().unwrap();
        let hwc = ndarray::ArrayView3::from_shape((h, w, k), m.as_slice()).unwrap();
        let chw: Vec<i8> = hwc.permuted_axes([2, 0, 1]).iter().copied().collect();
        Tensor::<i8>::from_slice(&chw, &[k, h, w]).unwrap()
    };
    if let Some(q) = t.quantization().unwrap() {
        nt.set_quantization(q.clone()).unwrap();
    }
    ProtoData {
        mask_coefficients: proto.mask_coefficients,
        protos: TensorDyn::I8(nt),
        layout: ProtoLayout::Nchw,
    }
}

fn bench_draw_proto_masks_gl_dtypes(suite: &mut BenchSuite) {
    println!("\n== draw_proto_masks/gl: per-dtype proto-render cells ==\n");

    // SAFETY: benchmarks are single-threaded.
    unsafe { std::env::set_var("EDGEFIRST_FORCE_BACKEND", "opengl") };
    let proc = ImageProcessor::new();
    unsafe { std::env::remove_var("EDGEFIRST_FORCE_BACKEND") };
    let Ok(mut proc) = proc else {
        println!("  [skipped: OpenGL ImageProcessor creation failed]");
        return;
    };

    let (detect, proto_i8) = decode_proto_data();
    if detect.is_empty() {
        println!("  [skipped: no detections from fixture]");
        return;
    }
    let (proto_f32, proto_f16) = build_proto_dtypes(&detect, &proto_i8);
    println!("  {} detections decoded from fixture\n", detect.len());

    let Ok(mut dst) = proc.create_image(
        OUTPUT_W,
        OUTPUT_H,
        PixelFormat::Rgba,
        DType::U8,
        None,
        edgefirst_tensor::CpuAccess::ReadWrite,
    ) else {
        println!("  [skipped: destination allocation failed]");
        return;
    };

    let mut run_cell = |proc: &mut ImageProcessor,
                        dst: &mut TensorDyn,
                        name: &str,
                        det: &[DetectBox],
                        proto: &ProtoData| {
        if let Err(e) = proc.draw_proto_masks(dst, det, proto, Default::default()) {
            println!("  {name:50} [unsupported: {e}]");
            return;
        }
        let r = run_bench(name, WARMUP, ITERATIONS, || {
            proc.draw_proto_masks(dst, det, proto, Default::default())
                .unwrap();
        });
        r.print_summary();
        suite.record(&r);
    };

    for count in [8usize, 32] {
        let (det, proto_i8_n) = tile_proto_data(&detect, &proto_i8, count);
        let (_, proto_f32_n) = tile_proto_data(&detect, &proto_f32, count);
        let (_, proto_f16_n) = tile_proto_data(&detect, &proto_f16, count);
        let proto_i8_nchw_n =
            int8_protos_channel_first(tile_proto_data(&detect, &proto_i8, count).1);
        let det = &det[..];
        run_cell(
            &mut proc,
            &mut dst,
            &format!("draw_proto_masks/gl/f32/n{count}"),
            det,
            &proto_f32_n,
        );
        run_cell(
            &mut proc,
            &mut dst,
            &format!("draw_proto_masks/gl/f16/n{count}"),
            det,
            &proto_f16_n,
        );

        // Int8 interpolation-mode sweep (Linux GL only).
        #[cfg(all(target_os = "linux", feature = "opengl"))]
        {
            use edgefirst_image::Int8InterpolationMode;
            for (mode, tag) in [
                (Int8InterpolationMode::Nearest, "nearest"),
                (Int8InterpolationMode::Bilinear, "bilinear"),
                (Int8InterpolationMode::TwoPass, "two_pass"),
            ] {
                if proc.set_int8_interpolation_mode(mode).is_err() {
                    continue;
                }
                run_cell(
                    &mut proc,
                    &mut dst,
                    &format!("draw_proto_masks/gl/i8_{tag}/n{count}"),
                    det,
                    &proto_i8_n,
                );
                run_cell(
                    &mut proc,
                    &mut dst,
                    &format!("draw_proto_masks/gl/i8_nchw_{tag}/n{count}"),
                    det,
                    &proto_i8_nchw_n,
                );
            }
            // Restore the default mode.
            let _ = proc.set_int8_interpolation_mode(Int8InterpolationMode::Bilinear);
        }
        #[cfg(not(all(target_os = "linux", feature = "opengl")))]
        run_cell(
            &mut proc,
            &mut dst,
            &format!("draw_proto_masks/gl/i8/n{count}"),
            det,
            &proto_i8_n,
        );
        #[cfg(not(all(target_os = "linux", feature = "opengl")))]
        run_cell(
            &mut proc,
            &mut dst,
            &format!("draw_proto_masks/gl/i8_nchw/n{count}"),
            det,
            &proto_i8_nchw_n,
        );
    }
}

// =============================================================================
// draw_proto_masks/<backend>/<protos>: every backend on every proto format
// =============================================================================

/// The CPU materialize, and `draw_proto_masks` on the default processor and
/// on one forced to the CPU and to OpenGL, for int8 protos channel-last and
/// channel-first, each with int8 and with float32 mask coefficients, and for
/// float32 and float16 protos.
fn bench_draw_proto_masks_backends(suite: &mut BenchSuite) {
    println!("\n== draw_proto_masks/<backend>/<protos>: backend by proto format ==\n");
    println!("  auto: CPU materialize then OpenGL overlay when both backends exist, else CPU.");
    println!("  cpu: fused CPU draw. opengl: fused OpenGL draw.\n");

    let (detect, proto_i8) = decode_proto_data();
    if detect.is_empty() {
        println!("  [skipped: no detections from fixture]");
        return;
    }
    let (proto_f32, proto_f16) = build_proto_dtypes(&detect, &proto_i8);

    let formats = |count: usize| {
        let tiled = || tile_proto_data(&detect, &proto_i8, count).1;
        let (det, i8_n) = tile_proto_data(&detect, &proto_i8, count);
        let cells = [
            ("i8", tiled()),
            ("i8_nchw", int8_protos_channel_first(i8_n)),
            ("i8_f32coef", float32_coefficients(tiled())),
            (
                "i8_nchw_f32coef",
                float32_coefficients(int8_protos_channel_first(tiled())),
            ),
            ("f32", tile_proto_data(&detect, &proto_f32, count).1),
            ("f16", tile_proto_data(&detect, &proto_f16, count).1),
        ];
        (det, cells)
    };

    // The CPU half of the `auto` draw.
    let cpu = CPUProcessor::new();
    for count in [8usize, 32] {
        let (det, cells) = formats(count);
        for (protos, proto) in &cells {
            let name = format!("materialize_masks/{protos}/n{count}");
            if let Err(e) = cpu.materialize_segmentations(&det, proto, None) {
                println!("  {name:50} [unsupported: {e}]");
                continue;
            }
            let r = run_bench(&name, WARMUP, ITERATIONS, || {
                let _ = cpu.materialize_segmentations(&det, proto, None).unwrap();
            });
            r.print_summary();
            suite.record(&r);
        }
    }

    for (backend, forced) in [
        ("auto", None),
        ("cpu", Some("cpu")),
        ("opengl", Some("opengl")),
    ] {
        // SAFETY: benchmarks are single-threaded.
        match forced {
            Some(name) => unsafe { std::env::set_var("EDGEFIRST_FORCE_BACKEND", name) },
            None => unsafe { std::env::remove_var("EDGEFIRST_FORCE_BACKEND") },
        }
        let proc = ImageProcessor::new();
        unsafe { std::env::remove_var("EDGEFIRST_FORCE_BACKEND") };
        let Ok(mut proc) = proc else {
            println!("  [skipped {backend}: ImageProcessor creation failed]");
            continue;
        };
        let Ok(mut dst) = proc.create_image(
            OUTPUT_W,
            OUTPUT_H,
            PixelFormat::Rgba,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        ) else {
            println!("  [skipped {backend}: destination allocation failed]");
            continue;
        };
        for count in [8usize, 32] {
            let (det, cells) = formats(count);
            for (protos, proto) in &cells {
                let name = format!("draw_proto_masks/{backend}/{protos}/n{count}");
                if let Err(e) = proc.draw_proto_masks(&mut dst, &det, proto, Default::default()) {
                    println!("  {name:50} [unsupported: {e}]");
                    continue;
                }
                let r = run_bench(&name, WARMUP, ITERATIONS, || {
                    proc.draw_proto_masks(&mut dst, &det, proto, Default::default())
                        .unwrap();
                });
                r.print_summary();
                suite.record(&r);
            }
        }
    }
}

// =============================================================================
// draw_decoded_masks: pre-decoded mask overlay
// =============================================================================

fn bench_draw_decoded_masks(proc: &mut ImageProcessor, suite: &mut BenchSuite) {
    println!("\n== draw_decoded_masks: Pre-decoded Mask Overlay ==\n");

    let (detect, proto_data) = decode_proto_data();
    let segmentation = materialize_segmentations(&detect, &proto_data);
    let n_detect = detect.len();
    println!("  Materialized {n_detect} detection masks for benchmarking\n");

    let name = "draw_decoded_masks";
    let Ok(mut dst) = proc.create_image(
        OUTPUT_W,
        OUTPUT_H,
        PixelFormat::Rgba,
        DType::U8,
        None,
        edgefirst_tensor::CpuAccess::ReadWrite,
    ) else {
        println!("  {:50} [skipped: allocation failed]", name);
        return;
    };

    if let Err(e) = proc.draw_decoded_masks(&mut dst, &detect, &segmentation, Default::default()) {
        println!("  {:50} [unsupported: {}]", name, e);
        return;
    }

    let result = run_bench(name, WARMUP, ITERATIONS, || {
        proc.draw_decoded_masks(&mut dst, &detect, &segmentation, Default::default())
            .unwrap();
    });
    result.print_summary();
    suite.record(&result);
}

// =============================================================================
// draw_proto_masks: fused proto → overlay
// =============================================================================

fn bench_draw_proto_masks(proc: &mut ImageProcessor, suite: &mut BenchSuite) {
    println!("\n== draw_proto_masks: Fused Proto → Overlay ==\n");

    let (detect, proto_data) = decode_proto_data();
    let n_detect = detect.len();
    println!("  Decoded {n_detect} detections for benchmarking\n");

    let name = "draw_proto_masks";
    let Ok(mut dst) = proc.create_image(
        OUTPUT_W,
        OUTPUT_H,
        PixelFormat::Rgba,
        DType::U8,
        None,
        edgefirst_tensor::CpuAccess::ReadWrite,
    ) else {
        println!("  {:50} [skipped: allocation failed]", name);
        return;
    };

    if let Err(e) = proc.draw_proto_masks(&mut dst, &detect, &proto_data, Default::default()) {
        println!("  {:50} [unsupported: {}]", name, e);
        return;
    }

    let result = run_bench(name, WARMUP, ITERATIONS, || {
        proc.draw_proto_masks(&mut dst, &detect, &proto_data, Default::default())
            .unwrap();
    });
    result.print_summary();
    suite.record(&result);
}

// =============================================================================
// hybrid_materialize_and_draw: CPU decode + GPU/CPU overlay
// =============================================================================

fn bench_hybrid_materialize_and_draw(proc: &mut ImageProcessor, suite: &mut BenchSuite) {
    println!("\n== hybrid_materialize_and_draw: CPU Decode + Overlay ==\n");

    let (detect, proto_data) = decode_proto_data();
    let n_detect = detect.len();
    println!("  Decoded {n_detect} detections for benchmarking\n");

    let name = "hybrid_materialize_and_draw";
    let Ok(mut dst) = proc.create_image(
        OUTPUT_W,
        OUTPUT_H,
        PixelFormat::Rgba,
        DType::U8,
        None,
        edgefirst_tensor::CpuAccess::ReadWrite,
    ) else {
        println!("  {:50} [skipped: allocation failed]", name);
        return;
    };

    // Verify the hybrid path works before benchmarking.
    let segmentation = materialize_segmentations(&detect, &proto_data);
    if let Err(e) = proc.draw_decoded_masks(&mut dst, &detect, &segmentation, Default::default()) {
        println!("  {:50} [unsupported: {}]", name, e);
        return;
    }

    let result = run_bench(name, WARMUP, ITERATIONS, || {
        let segmentation = materialize_segmentations(&detect, &proto_data);
        proc.draw_decoded_masks(&mut dst, &detect, &segmentation, Default::default())
            .unwrap();
    });
    result.print_summary();
    suite.record(&result);
}

// =============================================================================
// Main
// =============================================================================

/// Diagnostic mode (enabled when `MASK_BENCH_DIAG=1`, `true`, or `yes`):
/// bypass the timing loop, allocate a destination via
/// `processor.create_image`, log its `dst.memory()`, then call
/// `draw_decoded_masks` and `draw_proto_masks` once each and dump the rendered
/// output to `/tmp/mask_decoded.rgba` and `/tmp/mask_proto.rgba`.
fn run_diagnostic(proc: &mut ImageProcessor) {
    use edgefirst_tensor::{TensorMapTrait, TensorTrait};

    // Destination dimensions, from `MASK_BENCH_DST_W` and `MASK_BENCH_DST_H`.
    let dst_w: usize = std::env::var("MASK_BENCH_DST_W")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(OUTPUT_W);
    let dst_h: usize = std::env::var("MASK_BENCH_DST_H")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(OUTPUT_H);

    println!("\n== DIAGNOSTIC: draw_decoded_masks vs draw_proto_masks ==");
    println!("  dst dims: {}x{}", dst_w, dst_h);
    let (detect, proto_data) = decode_proto_data();
    let segmentation = materialize_segmentations(&detect, &proto_data);
    println!("  Detections: {}", detect.len());

    // ---- draw_decoded_masks ----
    println!("\n--- draw_decoded_masks ---");
    let mut dst = match proc.create_image(
        dst_w,
        dst_h,
        PixelFormat::Rgba,
        DType::U8,
        None,
        edgefirst_tensor::CpuAccess::ReadWrite,
    ) {
        Ok(t) => t,
        Err(e) => {
            println!("  create_image failed: {e:?}");
            return;
        }
    };
    // Log the actual tensor dimensions and stride.
    let actual_w = dst.width().unwrap_or(0);
    let actual_h = dst.height().unwrap_or(0);
    let actual_stride = dst.effective_row_stride().unwrap_or(0);
    let natural_stride = actual_w * 4; // RGBA8
    println!("  dst.memory() = {:?}", dst.memory());
    println!(
        "  dst requested = {dst_w}x{dst_h}, actual = {actual_w}x{actual_h}, \
         stride = {actual_stride} bytes (natural {natural_stride}, padded = {})",
        if actual_stride > natural_stride {
            "yes"
        } else {
            "no"
        }
    );

    // Pre-fill dst with a sentinel.
    {
        let t = dst.as_u8_mut().expect("u8 dst");
        let mut m = t.map().expect("map dst");
        for px in m.as_mut_slice().as_chunks_mut::<4>().0 {
            px[0] = 0x42;
            px[1] = 0x42;
            px[2] = 0x42;
            px[3] = 0x42;
        }
    }
    let pre_sum: u64 = {
        let t = dst.as_u8().expect("u8 dst");
        let m = t.map().expect("map dst");
        m.as_slice().iter().map(|b| *b as u64).sum()
    };

    let t0 = std::time::Instant::now();
    let result = proc.draw_decoded_masks(&mut dst, &detect, &segmentation, Default::default());
    let elapsed = t0.elapsed();
    println!(
        "  call took {:.2} ms (DMA fast path < 10ms; non-DMA fallback ~95ms on Mali)",
        elapsed.as_secs_f64() * 1000.0
    );
    if let Err(e) = result {
        println!("  draw_decoded_masks ERROR: {e:?}");
    } else {
        let t = dst.as_u8().expect("u8 dst");
        let m = t.map().expect("map dst");
        let bytes = m.as_slice();
        let post_sum: u64 = bytes.iter().map(|b| *b as u64).sum();
        let unchanged = bytes.iter().all(|b| *b == 0x42);
        let nonzero_alpha = bytes
            .iter()
            .skip(3)
            .step_by(4)
            .filter(|b| **b > 0 && **b != 0x42)
            .count();
        println!("  pre_sum  = {pre_sum}");
        println!("  post_sum = {post_sum}");
        println!("  changed  = {}", !unchanged);
        println!("  non-sentinel alpha pixels = {nonzero_alpha}");
        if let Err(e) = std::fs::write("/tmp/mask_decoded.rgba", bytes) {
            println!("  failed to dump /tmp/mask_decoded.rgba: {e:?}");
        } else {
            println!("  wrote /tmp/mask_decoded.rgba ({} bytes)", bytes.len());
        }
    }

    // ---- draw_proto_masks (fused) ----
    println!("\n--- draw_proto_masks (fused) ---");
    let mut dst2 = match proc.create_image(
        dst_w,
        dst_h,
        PixelFormat::Rgba,
        DType::U8,
        None,
        edgefirst_tensor::CpuAccess::ReadWrite,
    ) {
        Ok(t) => t,
        Err(e) => {
            println!("  create_image failed: {e:?}");
            return;
        }
    };
    let actual_w2 = dst2.width().unwrap_or(0);
    let actual_h2 = dst2.height().unwrap_or(0);
    let actual_stride2 = dst2.effective_row_stride().unwrap_or(0);
    let natural_stride2 = actual_w2 * 4; // RGBA8
    println!("  dst.memory() = {:?}", dst2.memory());
    println!(
        "  dst requested = {dst_w}x{dst_h}, actual = {actual_w2}x{actual_h2}, \
         stride = {actual_stride2} bytes (natural {natural_stride2}, padded = {})",
        if actual_stride2 > natural_stride2 {
            "yes"
        } else {
            "no"
        }
    );

    {
        let t = dst2.as_u8_mut().expect("u8 dst2");
        let mut m = t.map().expect("map dst2");
        for px in m.as_mut_slice().as_chunks_mut::<4>().0 {
            px[0] = 0x42;
            px[1] = 0x42;
            px[2] = 0x42;
            px[3] = 0x42;
        }
    }
    let t0 = std::time::Instant::now();
    let result = proc.draw_proto_masks(&mut dst2, &detect, &proto_data, Default::default());
    let elapsed = t0.elapsed();
    println!("  call took {:.2} ms", elapsed.as_secs_f64() * 1000.0);
    if let Err(e) = result {
        println!("  draw_proto_masks ERROR: {e:?}");
    } else {
        let t = dst2.as_u8().expect("u8 dst2");
        let m = t.map().expect("map dst2");
        let bytes = m.as_slice();
        let post_sum: u64 = bytes.iter().map(|b| *b as u64).sum();
        let unchanged = bytes.iter().all(|b| *b == 0x42);
        let nonzero_alpha = bytes
            .iter()
            .skip(3)
            .step_by(4)
            .filter(|b| **b > 0 && **b != 0x42)
            .count();
        println!("  post_sum = {post_sum}");
        println!("  changed  = {}", !unchanged);
        println!("  non-sentinel alpha pixels = {nonzero_alpha}");
        if let Err(e) = std::fs::write("/tmp/mask_proto.rgba", bytes) {
            println!("  failed to dump /tmp/mask_proto.rgba: {e:?}");
        } else {
            println!("  wrote /tmp/mask_proto.rgba ({} bytes)", bytes.len());
        }
    }
    println!();
}

fn main() {
    env_logger::init();
    let mut suite = BenchSuite::from_args();
    let mut proc = ImageProcessor::new().expect("Failed to create ImageProcessor");

    let diag_enabled = std::env::var("MASK_BENCH_DIAG")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes"))
        .unwrap_or(false);
    if diag_enabled {
        run_diagnostic(&mut proc);
        return;
    }

    println!("Mask Rendering Benchmark — edgefirst-bench harness");
    println!("  warmup={WARMUP}  iterations={ITERATIONS}");

    bench_materialize_dtype(&mut suite);
    bench_decode_masks(&mut suite);
    bench_proto_extraction(&mut suite);
    bench_draw_decoded_masks(&mut proc, &mut suite);
    bench_draw_proto_masks(&mut proc, &mut suite);
    bench_draw_proto_masks_forced_opengl(&mut suite);
    bench_draw_proto_masks_gl_dtypes(&mut suite);
    bench_draw_proto_masks_backends(&mut suite);
    bench_hybrid_materialize_and_draw(&mut proc, &mut suite);

    suite.finish();
    println!("\nDone.");
}
