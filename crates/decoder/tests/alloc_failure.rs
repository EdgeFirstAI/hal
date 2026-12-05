// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Decodes under a refusing allocator return
//! [`DecoderError::AllocationFailed`] and the process continues, and decodes
//! that need no allocation of [`THRESHOLD`] or more complete armed.
//!
//! Every test holds [`SERIAL`] for its whole body, so no test allocates while
//! another has the allocator armed. A refused decode runs armed at
//! [`THRESHOLD`]; the repeat that must succeed runs disarmed.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use edgefirst_alloc_fault::{
    fail_allocations_from, failed_allocations, FailingAllocator, THRESHOLD,
};
use edgefirst_decoder::{
    configs::{self, DecoderType, DimName},
    model_config::{
        read_embedded_bytes, resolve_sources, ConfigFile, ModelConfigError, ModelFiles,
        ModelOverrides, ModelSources, EDGEFIRST_JSON, ONNX_LABELS,
    },
    schema::{DecodeMode, SchemaV2},
    segmentation_to_mask,
    semantic::{decode_semantic, SemanticConfig, SemanticOptions},
    tiling::{merge_tiled_detections, MergeConfig, TilePlacement, TiledFrameAccumulator},
    BoundingBox, Decoder, DecoderBuilder, DecoderError, DecoderVersion, DetectBox, Segmentation,
};
use edgefirst_tensor::{
    DType, Quantization, Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};
use ndarray::Array3;
use std::sync::{Mutex, MutexGuard};

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn i8_tensor(fixture: &str, shape: &[usize]) -> TensorDyn {
    let raw = edgefirst_bench::testdata::read(fixture);
    let t = Tensor::<i8>::new(shape, None, None).unwrap();
    for (dst, &src) in t.map().unwrap().as_mut_slice().iter_mut().zip(&raw) {
        *dst = src as i8;
    }
    TensorDyn::I8(t)
}

/// Decodes `inputs` with `decoder`, returning the boxes, masks and result.
fn decode(
    decoder: &Decoder,
    inputs: &[&TensorDyn],
) -> (Vec<DetectBox>, Vec<Segmentation>, Result<(), DecoderError>) {
    let mut boxes = Vec::with_capacity(50);
    let mut masks = Vec::with_capacity(50);
    let result = decoder.decode(inputs, &mut boxes, &mut masks);
    (boxes, masks, result)
}

/// Decodes `inputs` armed at [`THRESHOLD`], asserts the refusal, and returns
/// the disarmed repeat's boxes and masks.
fn refused_then_decoded(
    decoder: &Decoder,
    inputs: &[&TensorDyn],
) -> (Vec<DetectBox>, Vec<Segmentation>) {
    let before = failed_allocations();
    let (_, _, armed) = {
        let _armed = fail_allocations_from(THRESHOLD);
        decode(decoder, inputs)
    };
    assert!(
        matches!(armed, Err(DecoderError::AllocationFailed { .. })),
        "expected AllocationFailed, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");
    let (boxes, masks, result) = decode(decoder, inputs);
    result.unwrap();
    (boxes, masks)
}

fn near(a: &DetectBox, b: &DetectBox, eps: f32) -> bool {
    a.label == b.label
        && (a.score - b.score).abs() <= eps
        && (a.bbox.xmin - b.bbox.xmin).abs() <= eps
        && (a.bbox.ymin - b.bbox.ymin).abs() <= eps
        && (a.bbox.xmax - b.bbox.xmax).abs() <= eps
        && (a.bbox.ymax - b.bbox.ymax).abs() <= eps
}

fn assert_masks_equal(got: &[Segmentation], want: &[Segmentation]) {
    assert_eq!(got.len(), want.len());
    let bytes = |m: &Segmentation| {
        m.segmentation
            .as_u8()
            .unwrap()
            .map()
            .unwrap()
            .as_slice()
            .to_vec()
    };
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.segmentation.shape(), w.segmentation.shape());
        assert_eq!(bytes(g), bytes(w));
        assert_eq!(
            (g.xmin, g.ymin, g.xmax, g.ymax),
            (w.xmin, w.ymin, w.xmax, w.ymax)
        );
    }
}

fn detection_decoder() -> Decoder {
    DecoderBuilder::default()
        .with_config_yolo_det(
            configs::Detection {
                decoder: DecoderType::Ultralytics,
                shape: vec![1, 84, 8400],
                anchors: None,
                quantization: Some((0.0040811873, -123).into()),
                dshape: vec![
                    (DimName::Batch, 1),
                    (DimName::NumFeatures, 84),
                    (DimName::NumBoxes, 8400),
                ],
                normalized: Some(true),
            },
            Some(DecoderVersion::Yolo11),
        )
        .with_score_threshold(0.25)
        .with_iou_threshold(0.7)
        .build()
        .unwrap()
}

/// The detection decode stays under [`THRESHOLD`]: armed, it completes,
/// refuses nothing and returns the golden boxes.
#[test]
fn detection_decode_completes_armed_with_golden_boxes() {
    let _serial = serial();
    let decoder = detection_decoder();
    let input = i8_tensor("yolov8s_80_classes.bin", &[1, 84, 8400]);
    let (want, _, result) = decode(&decoder, &[&input]);
    result.unwrap();

    let before = failed_allocations();
    let (boxes, masks, armed) = {
        let _armed = fail_allocations_from(THRESHOLD);
        decode(&decoder, &[&input])
    };
    armed.unwrap();
    assert_eq!(failed_allocations(), before);

    assert!(masks.is_empty());
    assert_eq!(boxes, want);
    let golden = [
        DetectBox {
            bbox: BoundingBox {
                xmin: 0.5285137,
                ymin: 0.05305544,
                xmax: 0.87541467,
                ymax: 0.9998909,
            },
            score: 0.5591227,
            label: 0,
        },
        DetectBox {
            bbox: BoundingBox {
                xmin: 0.130598,
                ymin: 0.43260583,
                xmax: 0.35098213,
                ymax: 0.9958097,
            },
            score: 0.33057618,
            label: 75,
        },
    ];
    assert!(boxes.len() >= golden.len(), "{} boxes", boxes.len());
    for (got, want) in boxes.iter().zip(&golden) {
        assert!(near(got, want, 1e-6), "{got:?} != {want:?}");
    }
}

#[test]
fn segmentation_decode_with_masks_refused_then_golden() {
    let _serial = serial();
    let decoder = DecoderBuilder::default()
        .with_config_yaml_str(edgefirst_bench::testdata::read_to_string("yolov8_seg.yaml"))
        .with_score_threshold(0.45)
        .with_iou_threshold(0.45)
        .build()
        .unwrap();
    let boxes_in = i8_tensor("yolov8_boxes_116x8400.bin", &[1, 116, 8400]);
    let protos_in = i8_tensor("yolov8_protos_160x160x32.bin", &[1, 160, 160, 32]);
    let inputs = [&boxes_in, &protos_in];
    let (want_boxes, want_masks, result) = decode(&decoder, &inputs);
    result.unwrap();

    let (boxes, masks) = refused_then_decoded(&decoder, &inputs);

    let golden = [
        DetectBox {
            bbox: BoundingBox {
                xmin: 0.08515105,
                ymin: 0.7131401,
                xmax: 0.29802868,
                ymax: 0.8195788,
            },
            score: 0.91537374,
            label: 23,
        },
        DetectBox {
            bbox: BoundingBox {
                xmin: 0.59605736,
                ymin: 0.25545314,
                xmax: 0.93666154,
                ymax: 0.72378385,
            },
            score: 0.91537374,
            label: 23,
        },
    ];
    assert_eq!(boxes.len(), golden.len());
    for (got, want) in boxes.iter().zip(&golden) {
        assert!(near(got, want, 1.0 / 160.0), "{got:?} != {want:?}");
    }
    assert_eq!(boxes, want_boxes);
    assert_eq!(masks.len(), boxes.len());
    assert_masks_equal(&masks, &want_masks);
}

/// Fills a fresh `i8` tensor of `shape` from a xorshift sequence seeded with
/// `seed` and attaches a per-tensor quantization.
fn quantized_i8(shape: &[usize], seed: u32, scale: f32, zero_point: i32) -> TensorDyn {
    let t = Tensor::<i8>::new(shape, None, None).unwrap();
    {
        let mut m = t.map().unwrap();
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        for v in m.as_mut_slice() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = (s >> 24) as i8;
        }
    }
    TensorDyn::I8(
        t.with_quantization(Quantization::per_tensor(scale, zero_point))
            .unwrap(),
    )
}

/// Fills a fresh heap `f32` tensor of `shape` with values in `[lo, hi)`.
fn f32_tensor(shape: &[usize], seed: u32, lo: f32, hi: f32) -> TensorDyn {
    let t = Tensor::<f32>::new(shape, Some(TensorMemory::Mem), None).unwrap();
    {
        let mut m = t.map().unwrap();
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        for v in m.as_mut_slice() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = lo + (hi - lo) * ((s >> 8) as f32 / (1u32 << 24) as f32);
        }
    }
    TensorDyn::F32(t)
}

/// The dtype, shape and element bytes of `t`.
fn tensor_contents(t: &TensorDyn) -> (DType, Vec<usize>, Vec<u8>) {
    let bytes = match t {
        TensorDyn::I8(t) => t
            .map()
            .unwrap()
            .as_slice()
            .iter()
            .map(|&v| v as u8)
            .collect(),
        TensorDyn::U8(t) => t.map().unwrap().as_slice().to_vec(),
        TensorDyn::F32(t) => t
            .map()
            .unwrap()
            .as_slice()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        TensorDyn::F16(t) => t
            .map()
            .unwrap()
            .as_slice()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        other => panic!("unexpected dtype {:?}", other.dtype()),
    };
    (t.dtype(), t.shape().to_vec(), bytes)
}

fn per_scale_inputs() -> Vec<TensorDyn> {
    let mut inputs = Vec::new();
    for (i, (h, w)) in [(80usize, 80usize), (40, 40), (20, 20)]
        .into_iter()
        .enumerate()
    {
        let s = i as u32 * 10;
        inputs.push(quantized_i8(&[1, h, w, 64], s + 1, 0.15, -40));
        inputs.push(quantized_i8(&[1, h, w, 80], s + 2, 0.00392, -128));
        inputs.push(quantized_i8(&[1, h, w, 32], s + 3, 0.03, 4));
    }
    inputs.push(quantized_i8(&[1, 160, 160, 32], 99, 0.01, 0));
    inputs
}

fn per_scale_decoder() -> Decoder {
    let schema: SchemaV2 = serde_json::from_str(&edgefirst_bench::testdata::read_to_string(
        "per_scale/synthetic_yolov8n_schema.json",
    ))
    .unwrap();
    DecoderBuilder::default()
        .with_schema(schema)
        .with_score_threshold(0.25)
        .build()
        .unwrap()
}

/// A per-scale decoder refused on its first decode returns the reference
/// boxes and masks on the repeat.
#[test]
fn per_scale_decode_refused_cold_then_reference() {
    let _serial = serial();
    let owned = per_scale_inputs();
    let inputs: Vec<&TensorDyn> = owned.iter().collect();
    let (want_boxes, want_masks, result) = decode(&per_scale_decoder(), &inputs);
    result.unwrap();
    assert!(!want_boxes.is_empty());

    let cold = per_scale_decoder();
    let (boxes, masks) = refused_then_decoded(&cold, &inputs);

    assert_eq!(boxes, want_boxes);
    assert_masks_equal(&masks, &want_masks);
}

/// A refused `decode_proto` returns `AllocationFailed`, and the repeat
/// returns the reference boxes, coefficients and prototypes.
#[test]
fn decode_proto_refused_then_reference() {
    let _serial = serial();
    let owned = per_scale_inputs();
    let inputs: Vec<&TensorDyn> = owned.iter().collect();
    let reference = per_scale_decoder();
    let mut want_boxes = Vec::with_capacity(50);
    let want = reference
        .decode_proto(&inputs, &mut want_boxes)
        .unwrap()
        .unwrap();

    let decoder = per_scale_decoder();
    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        let mut boxes = Vec::with_capacity(50);
        decoder
            .decode_proto(&inputs, &mut boxes)
            .map(|p| p.is_some())
    };
    assert!(
        matches!(armed, Err(DecoderError::AllocationFailed { .. })),
        "expected AllocationFailed, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");

    let mut boxes = Vec::with_capacity(50);
    let got = decoder.decode_proto(&inputs, &mut boxes).unwrap().unwrap();
    assert_eq!(boxes, want_boxes);
    assert_eq!(got.layout, want.layout);
    assert_eq!(
        tensor_contents(&got.mask_coefficients),
        tensor_contents(&want.mask_coefficients)
    );
    assert_eq!(tensor_contents(&got.protos), tensor_contents(&want.protos));
}

/// A semantic decode refused in a rayon worker's init returns the size of
/// that worker's band scratch, and writes the reference class map on the
/// repeat. The low-resolution winners map, `h * w` `u16`s on the calling
/// thread, stays under [`THRESHOLD`]; the band scratch's first allocation of
/// [`THRESHOLD`] or more is one `usize` per source column.
#[test]
fn semantic_decode_refused_in_worker_init_then_reference() {
    let _serial = serial();
    let (c, h, w) = (3usize, 3usize, 9000usize);
    assert!(h * w * std::mem::size_of::<u16>() < THRESHOLD);
    let band_scratch = w * std::mem::size_of::<usize>();
    assert!(band_scratch >= THRESHOLD);
    let input = f32_tensor(&[1, c, h, w], 7, 0.0, 9.7);
    let config = SemanticConfig::scores(&[1, c, h, w], 1, 2, 3).unwrap();
    let options = SemanticOptions::new().with_mode(DecodeMode::Accurate);
    let (out_h, out_w) = (8usize, 2048usize);
    let class_map = || TensorDyn::new(&[out_h, out_w], DType::U8, Some(TensorMemory::Mem), None);
    let mut want = class_map().unwrap();
    decode_semantic(&input, &config, &mut want, None, &options).unwrap();

    let mut dst = class_map().unwrap();
    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        decode_semantic(&input, &config, &mut dst, None, &options)
    };
    assert!(
        matches!(armed, Err(DecoderError::AllocationFailed { bytes }) if bytes == band_scratch),
        "expected AllocationFailed of {band_scratch} bytes, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");

    decode_semantic(&input, &config, &mut dst, None, &options).unwrap();
    assert_eq!(tensor_contents(&dst), tensor_contents(&want));
}

/// A fast semantic decode refused at its score-resolution class map, `h * w`
/// `u16`s taken zeroed from the allocator, returns that map's size and
/// writes the reference class map on the repeat.
#[test]
fn semantic_fast_decode_refused_at_the_class_map_then_reference() {
    let _serial = serial();
    let (c, h, w) = (3usize, 64usize, 512usize);
    let class_map_bytes = h * w * std::mem::size_of::<u16>();
    assert!(class_map_bytes >= THRESHOLD);
    let input = f32_tensor(&[1, c, h, w], 11, 0.0, 9.7);
    let config = SemanticConfig::scores(&[1, c, h, w], 1, 2, 3).unwrap();
    let options = SemanticOptions::new().with_mode(DecodeMode::Fast);
    let class_map = || TensorDyn::new(&[16, 128], DType::U8, Some(TensorMemory::Mem), None);
    let mut want = class_map().unwrap();
    decode_semantic(&input, &config, &mut want, None, &options).unwrap();

    let mut dst = class_map().unwrap();
    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        decode_semantic(&input, &config, &mut dst, None, &options)
    };
    assert!(
        matches!(armed, Err(DecoderError::AllocationFailed { bytes }) if bytes == class_map_bytes),
        "expected AllocationFailed of {class_map_bytes} bytes, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");

    decode_semantic(&input, &config, &mut dst, None, &options).unwrap();
    assert_eq!(tensor_contents(&dst), tensor_contents(&want));
}

fn modelpack_split_float_decoder() -> Decoder {
    let anchors = [
        [0.366_666_7, 0.314_814_8],
        [0.3875, 0.474_074_1],
        [0.533_333_3, 0.644_444_5],
    ];
    let detections = [(40usize, 40usize), (20, 20)]
        .into_iter()
        .map(|(h, w)| configs::Detection {
            decoder: DecoderType::ModelPack,
            shape: vec![1, h, w, 21],
            anchors: Some(anchors.to_vec()),
            quantization: None,
            dshape: vec![
                (DimName::Batch, 1),
                (DimName::Height, h),
                (DimName::Width, w),
                (DimName::NumAnchorsXFeatures, 21),
            ],
            normalized: Some(true),
        })
        .collect();
    let segmentation = configs::Segmentation {
        decoder: DecoderType::ModelPack,
        quantization: None,
        shape: vec![1, 160, 160, 3],
        dshape: vec![
            (DimName::Batch, 1),
            (DimName::Height, 160),
            (DimName::Width, 160),
            (DimName::NumClasses, 3),
        ],
    };
    DecoderBuilder::default()
        .with_config_modelpack_segdet_split(detections, segmentation)
        .with_score_threshold(0.25)
        .with_iou_threshold(0.45)
        .build()
        .unwrap()
}

/// A refused float ModelPack split decode with a segmentation output returns
/// the reference boxes and mask on the repeat.
#[test]
fn modelpack_split_float_decode_refused_then_reference() {
    let _serial = serial();
    let owned = [
        f32_tensor(&[1, 40, 40, 21], 3, -4.0, 4.0),
        f32_tensor(&[1, 20, 20, 21], 5, -4.0, 4.0),
        f32_tensor(&[1, 160, 160, 3], 11, -2.0, 2.0),
    ];
    let inputs: Vec<&TensorDyn> = owned.iter().collect();
    let (want_boxes, want_masks, result) = decode(&modelpack_split_float_decoder(), &inputs);
    result.unwrap();
    assert!(!want_boxes.is_empty());
    assert_eq!(want_masks.len(), 1);

    let (boxes, masks) = refused_then_decoded(&modelpack_split_float_decoder(), &inputs);

    assert_eq!(boxes, want_boxes);
    assert_masks_equal(&masks, &want_masks);
}

/// A refused `segmentation_to_mask` returns `AllocationFailed` for both the
/// one-channel threshold and the multi-channel argmax, and the repeat returns
/// the reference mask.
#[test]
fn segmentation_to_mask_refused_then_reference() {
    let _serial = serial();
    for channels in [1usize, 3] {
        let mut s = 0x9e37_79b9u32;
        let seg = Array3::<u8>::from_shape_fn((320, 320, channels), |_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 24) as u8
        });
        let want = segmentation_to_mask(seg.view()).unwrap();

        let before = failed_allocations();
        let armed = {
            let _armed = fail_allocations_from(THRESHOLD);
            segmentation_to_mask(seg.view()).map(|m| m.len())
        };
        assert!(
            matches!(armed, Err(DecoderError::AllocationFailed { .. })),
            "{channels} channels: expected AllocationFailed, got {armed:?}"
        );
        assert!(failed_allocations() > before, "no allocation was refused");

        assert_eq!(segmentation_to_mask(seg.view()).unwrap(), want);
    }
}

fn tile_boxes(n: usize) -> Vec<DetectBox> {
    (0..n)
        .map(|i| DetectBox {
            bbox: BoundingBox::new(
                (i % 100) as f32 / 100.0,
                (i / 100) as f32 / 100.0,
                (i % 100) as f32 / 100.0 + 0.05,
                (i / 100) as f32 / 100.0 + 0.05,
            ),
            score: (i % 97) as f32 / 97.0,
            label: i % 3,
        })
        .collect()
}

fn placement(index: usize) -> TilePlacement {
    TilePlacement {
        index,
        count: 2,
        origin: (index as f32 * 640.0, 0.0),
        crop_size: (640.0, 640.0),
        content_region: None,
        frame_dims: (1280.0, 640.0),
    }
}

/// Every tiling entry point that allocates returns `AllocationFailed` when
/// refused and leaves its inputs usable: the merge, the accumulator's
/// constructor, a tile push (the tile is not accepted) and the finalize (the
/// pushed tiles are kept).
#[test]
fn tiling_refused_then_reference() {
    let _serial = serial();
    let cfg = MergeConfig::default();
    let dets: Vec<DetectBox> = (0..5000)
        .map(|i| DetectBox {
            bbox: BoundingBox::new(i as f32, 0.0, i as f32 + 5.0, 5.0),
            score: (i % 97) as f32 / 97.0,
            label: i % 3,
        })
        .collect();
    let want = merge_tiled_detections(dets.clone(), &cfg).unwrap();
    let input = dets.clone();
    let merged = {
        let _armed = fail_allocations_from(THRESHOLD);
        merge_tiled_detections(input, &cfg).map(|v| v.len())
    };
    assert!(
        matches!(merged, Err(DecoderError::AllocationFailed { .. })),
        "merge: expected AllocationFailed, got {merged:?}"
    );
    assert_eq!(merge_tiled_detections(dets, &cfg).unwrap(), want);

    let created = {
        let _armed = fail_allocations_from(THRESHOLD);
        TiledFrameAccumulator::new((1280.0, 640.0), 2, cfg, 5000).map(|a| a.remaining())
    };
    assert!(
        matches!(created, Err(DecoderError::AllocationFailed { .. })),
        "new: expected AllocationFailed, got {created:?}"
    );
    assert_eq!(
        TiledFrameAccumulator::new((1280.0, 640.0), 2, cfg, 5000)
            .unwrap()
            .remaining(),
        2
    );

    let mut reference = TiledFrameAccumulator::new((1280.0, 640.0), 2, cfg, 0).unwrap();
    assert!(reference
        .push_tile(tile_boxes(5000), &placement(0))
        .unwrap());
    assert!(reference
        .push_tile(tile_boxes(5000), &placement(1))
        .unwrap());
    let want = reference.merge().unwrap();

    let mut acc = TiledFrameAccumulator::new((1280.0, 640.0), 2, cfg, 0).unwrap();
    let first = tile_boxes(5000);
    let pushed = {
        let _armed = fail_allocations_from(THRESHOLD);
        acc.push_tile(first, &placement(0))
    };
    assert!(
        matches!(pushed, Err(DecoderError::AllocationFailed { .. })),
        "push_tile: expected AllocationFailed, got {pushed:?}"
    );
    assert_eq!(acc.remaining(), 2, "a refused tile was accepted");
    assert!(acc.push_tile(tile_boxes(5000), &placement(0)).unwrap());
    assert!(acc.push_tile(tile_boxes(5000), &placement(1)).unwrap());
    assert!(acc.is_complete());

    let kept = acc.clone();
    let finalized = {
        let _armed = fail_allocations_from(THRESHOLD);
        (
            acc.merge().map(|v| v.len()),
            kept.finalize().map(|v| v.len()),
        )
    };
    for (name, result) in [("merge", finalized.0), ("finalize", finalized.1)] {
        assert!(
            matches!(result, Err(DecoderError::AllocationFailed { .. })),
            "{name}: expected AllocationFailed, got {result:?}"
        );
    }
    assert_eq!(acc.finalize().unwrap(), want);
}

fn varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn length_delimited(field: u64, bytes: &[u8], out: &mut Vec<u8>) {
    varint(field << 3 | 2, out);
    varint(bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

/// A refused read of an ONNX model's embedded files returns
/// `ModelConfigError::Schema(DecoderError::AllocationFailed)` with the size
/// of the first buffer refused, whether or not the bytes are declared ONNX,
/// and the repeat reads the entry. Armed at [`THRESHOLD`] with `model-files`
/// that buffer is the ZIP trailer search window, the end-of-directory record
/// plus the largest comment; without it, and armed above that window with
/// it, the buffer is the metadata entry.
#[test]
fn onnx_metadata_read_refused_then_read() {
    let _serial = serial();
    let labels = "x\n".repeat(40_000);
    let mut entry = Vec::new();
    length_delimited(1, ONNX_LABELS.as_bytes(), &mut entry);
    length_delimited(2, labels.as_bytes(), &mut entry);
    let mut model = vec![0x08, 0x08];
    length_delimited(14, &entry, &mut model);

    let trailer_window = 22 + 65_535;
    assert!(entry.len() > trailer_window);
    let first_refused = if cfg!(feature = "model-files") {
        trailer_window
    } else {
        entry.len()
    };
    for (from, refused, onnx) in [
        (THRESHOLD, first_refused, true),
        (THRESHOLD, first_refused, false),
        (trailer_window + 1, entry.len(), true),
        (trailer_window + 1, entry.len(), false),
    ] {
        let before = failed_allocations();
        let armed = {
            let _armed = fail_allocations_from(from);
            read_embedded_bytes(&model, onnx).map(|f| f.is_empty())
        };
        assert!(
            matches!(
                armed,
                Err(ModelConfigError::Schema(DecoderError::AllocationFailed { bytes }))
                    if bytes == refused
            ),
            "onnx {onnx}, armed from {from}: expected AllocationFailed of {refused} bytes, \
             got {armed:?}"
        );
        assert!(failed_allocations() > before, "no allocation was refused");

        let files = read_embedded_bytes(&model, onnx).unwrap();
        assert_eq!(files.labels_txt.unwrap().text, labels);
    }
}

/// A `labels` override whose copy is refused returns
/// `ModelConfigError::Schema(DecoderError::AllocationFailed)` with the size
/// of the copied list, and the repeat resolves with every name trimmed.
#[test]
fn labels_override_copy_refused_then_resolved() {
    let _serial = serial();
    let schema = r#"{"schema_version": 2, "outputs": [{"name": "output0",
        "type": "detections", "decoder": "ultralytics", "shape": [1, 300, 6],
        "dshape": [{"batch": 1}, {"num_boxes": 300}, {"num_features": 6}]}]}"#;
    let sources = || {
        let mut embedded = ModelFiles::default();
        embedded.edgefirst_json = Some(ConfigFile::new(EDGEFIRST_JSON, schema));
        ModelSources::new().with_embedded(embedded)
    };
    let names = 6000usize;
    let mut overrides = ModelOverrides::new();
    overrides.labels = Some((0..names).map(|i| format!(" c{i} ")).collect());
    let list = names * std::mem::size_of::<String>();
    assert!(list >= THRESHOLD);

    let before = failed_allocations();
    let armed = {
        let _armed = fail_allocations_from(THRESHOLD);
        resolve_sources(sources(), &overrides).map(|c| c.labels.len())
    };
    assert!(
        matches!(
            armed,
            Err(ModelConfigError::Schema(DecoderError::AllocationFailed { bytes }))
                if bytes == list
        ),
        "expected AllocationFailed of {list} bytes, got {armed:?}"
    );
    assert!(failed_allocations() > before, "no allocation was refused");

    let resolved = resolve_sources(sources(), &overrides).unwrap();
    assert_eq!(resolved.labels.len(), names);
    assert_eq!(resolved.labels[0], "c0");
    assert_eq!(resolved.labels[names - 1], format!("c{}", names - 1));
}
