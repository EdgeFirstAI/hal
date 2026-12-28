// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `boxes`, `scores` and `mask_coefs` logical outputs each joined along
//! `join_axis` from one child per part.
//!
//! Flat Ultralytics `boxes` `[1, 4, N]`, `scores` `[1, NC, N]` and
//! `mask_coefs` `[1, NP, N]` outputs are each split along the anchor axis
//! into children of `N_i` anchors, each quantized on its own range, beside
//! an unsplit `protos` output. Decoding the children must give what the
//! flat outputs holding the children's dequantized values give.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_decoder::{
    schema::SchemaV2, Decoder, DecoderBuilder, DetectBox, ProtoData, Segmentation,
};
use edgefirst_tensor::{DType, Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait};
use half::f16;

const NC: usize = 3;
const NP: usize = 5;
const SPLITS: [usize; 3] = [64, 16, 4];
const N: usize = 84;
const PH: usize = 16;
const PW: usize = 16;
const IMG: usize = 640;

/// A role's name, its feature axis name and its feature count.
type Role = (&'static str, &'static str, usize);
const BOXES: Role = ("boxes", "box_coords", 4);
const SCORES: Role = ("scores", "num_classes", NC);
const MASKS: Role = ("mask_coefs", "num_protos", NP);

/// Per-part int8 quantization of each role: `(scale, zero_point)`.
type Quants = [(f32, i32); 3];
const BOXES_QUANT: Quants = [
    (1.0 / 250.0, -128),
    (1.0 / 240.0, -128),
    (1.0 / 230.0, -120),
];
const SCORES_QUANT: Quants = [
    (1.0 / 255.0, -128),
    (1.0 / 260.0, -128),
    (1.0 / 270.0, -128),
];
const MASKS_QUANT: Quants = [(1.0 / 150.0, -20), (1.0 / 140.0, -15), (1.0 / 160.0, -25)];
const PROTOS_QUANT: (f32, i32) = (1.0 / 250.0, 0);

fn data_json(dtype: &str, quant: Option<(f32, i32)>) -> String {
    match quant {
        Some((scale, zp)) => format!(
            r#""dtype": "{dtype}", "quantization": {{"scale": {scale}, "zero_point": {zp}, "dtype": "{dtype}"}}"#
        ),
        None => format!(r#""dtype": "{dtype}""#),
    }
}

/// One logical output of `role`: joined from children of `parts` anchors,
/// each with its entry of `quant`, or flat when `parts` is `None`.
fn output_json(
    role: Role,
    extra: &str,
    dtype: &str,
    parts: Option<&[usize]>,
    quant: Option<Quants>,
) -> String {
    let (name, dim, rows) = role;
    let dshape =
        |n: usize| format!(r#"[{{"batch": 1}}, {{"{dim}": {rows}}}, {{"num_boxes": {n}}}]"#);
    let data = match parts {
        Some(parts) => {
            let children: Vec<String> = parts
                .iter()
                .enumerate()
                .map(|(i, &n)| {
                    format!(
                        r#"{{"name": "{name}_part_{i}", "type": "{name}",
                            "shape": [1, {rows}, {n}], "dshape": {}, {}}}"#,
                        dshape(n),
                        data_json(dtype, quant.map(|q| q[i]))
                    )
                })
                .collect();
            format!(r#""join_axis": 2, "outputs": [{}]"#, children.join(","))
        }
        None => data_json(dtype, quant.map(|q| q[0])),
    };
    format!(
        r#"{{"name": "{name}", "type": "{name}", "shape": [1, {rows}, {N}], "dshape": {},
            "decoder": "ultralytics", {extra} {data}}}"#,
        dshape(N)
    )
}

fn protos_json(dtype: &str, quant: Option<(f32, i32)>) -> String {
    format!(
        r#"{{"name": "protos", "type": "protos", "shape": [1, {NP}, {PH}, {PW}],
            "dshape": [{{"batch": 1}}, {{"num_protos": {NP}}}, {{"height": {PH}}}, {{"width": {PW}}}],
            {}}}"#,
        data_json(dtype, quant)
    )
}

fn schema_json(outputs: &[String]) -> String {
    format!(
        r#"{{
            "schema_version": 2,
            "decoder_version": "yolo11",
            "nms": "class_aware",
            "input": {{
                "shape": [1, {IMG}, {IMG}, 3],
                "dshape": [{{"batch": 1}}, {{"height": {IMG}}}, {{"width": {IMG}}}, {{"num_features": 3}}],
                "cameraadaptor": "rgb"
            }},
            "outputs": [{}]
        }}"#,
        outputs.join(",")
    )
}

const BOXES_EXTRA: &str = r#""encoding": "direct", "normalized": true,"#;
const SCORES_EXTRA: &str = r#""score_format": "per_class","#;

/// The schema of a segmentation model whose roles are each joined from
/// `SPLITS` when `joined`, else flat; int8 with each role's quantization
/// when `quantized`, else of float `dtype`.
fn seg_schema(joined: bool, dtype: &str, quantized: bool) -> String {
    let parts = joined.then_some(&SPLITS[..]);
    let q = |quants: Quants| quantized.then_some(quants);
    schema_json(&[
        output_json(BOXES, BOXES_EXTRA, dtype, parts, q(BOXES_QUANT)),
        output_json(SCORES, SCORES_EXTRA, dtype, parts, q(SCORES_QUANT)),
        output_json(MASKS, "", dtype, parts, q(MASKS_QUANT)),
        protos_json(dtype, quantized.then_some(PROTOS_QUANT)),
    ])
}

/// [`seg_schema`] without the mask coefficients and the protos.
fn det_schema(joined: bool, dtype: &str, quantized: bool) -> String {
    let parts = joined.then_some(&SPLITS[..]);
    let q = |quants: Quants| quantized.then_some(quants);
    schema_json(&[
        output_json(BOXES, BOXES_EXTRA, dtype, parts, q(BOXES_QUANT)),
        output_json(SCORES, SCORES_EXTRA, dtype, parts, q(SCORES_QUANT)),
    ])
}

/// The flat `[rows, N]` values of each role: one strong detection near the
/// start of each part, of a different class and position, a weaker
/// overlapping box, and mask coefficients on every anchor.
fn flat_values() -> [Vec<f32>; 3] {
    let mut boxes = vec![0.0f32; 4 * N];
    let mut scores = vec![0.0f32; NC * N];
    let mut masks = vec![0.0f32; NP * N];
    let mut start = 0;
    for (i, &n) in SPLITS.iter().enumerate() {
        for k in 0..2 {
            let a = start + 1 + k;
            let fi = i as f32;
            boxes[a] = 0.2 + 0.25 * fi + 0.01 * k as f32;
            boxes[N + a] = 0.3 + 0.2 * fi;
            boxes[2 * N + a] = 0.1;
            boxes[3 * N + a] = 0.15;
            scores[i * N + a] = if k == 0 { 0.9 - 0.05 * fi } else { 0.6 };
        }
        start += n;
    }
    for a in 0..N {
        for j in 0..NP {
            masks[j * N + a] = ((a * 3 + j * 5) % 9) as f32 * 0.1 - 0.4;
        }
    }
    [boxes, scores, masks]
}

fn proto_values() -> Vec<f32> {
    let mut v = Vec::with_capacity(NP * PH * PW);
    for c in 0..NP {
        for y in 0..PH {
            for x in 0..PW {
                v.push(((c * 7 + y * 3 + x) % 11) as f32 * 0.1 - 0.5);
            }
        }
    }
    v
}

/// Splits flat `[rows, N]` values along the anchor axis into per-part
/// row-major blocks of `[rows, n]` for `parts`.
fn split_values<T: Copy>(flat: &[T], rows: usize, parts: &[usize]) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    let mut start = 0;
    for &n in parts {
        let mut part = Vec::with_capacity(rows * n);
        for row in 0..rows {
            part.extend_from_slice(&flat[row * N + start..row * N + start + n]);
        }
        out.push(part);
        start += n;
    }
    out
}

/// Joins per-part row-major blocks back into the flat `[rows, N]` layout.
fn join_values<T: Copy + Default>(parts: &[Vec<T>], rows: usize) -> Vec<T> {
    let mut flat = vec![T::default(); rows * N];
    let mut start = 0;
    for (part, &n) in parts.iter().zip(&SPLITS) {
        for row in 0..rows {
            flat[row * N + start..row * N + start + n]
                .copy_from_slice(&part[row * n..(row + 1) * n]);
        }
        start += n;
    }
    flat
}

fn quantize(values: &[f32], (scale, zp): (f32, i32)) -> Vec<i8> {
    values
        .iter()
        .map(|&x| ((x / scale).round() as i32 + zp).clamp(-128, 127) as i8)
        .collect()
}

fn dequantize(values: &[i8], (scale, zp): (f32, i32)) -> Vec<f32> {
    values
        .iter()
        .map(|&q| (q as i32 - zp) as f32 * scale)
        .collect()
}

macro_rules! tensor_fn {
    ($name:ident, $ty:ty, $variant:ident) => {
        fn $name(shape: &[usize], values: &[$ty]) -> TensorDyn {
            let t = Tensor::<$ty>::new(shape, Some(TensorMemory::Mem), None).unwrap();
            t.map().unwrap().as_mut_slice().copy_from_slice(values);
            TensorDyn::$variant(t)
        }
    };
}
tensor_fn!(f32_tensor, f32, F32);
tensor_fn!(f16_tensor, f16, F16);
tensor_fn!(i8_tensor, i8, I8);

/// One tensor per part of `role` from per-part blocks.
fn children<T>(
    parts: &[Vec<T>],
    role: Role,
    make: fn(&[usize], &[T]) -> TensorDyn,
) -> Vec<TensorDyn> {
    parts
        .iter()
        .map(|p| make(&[1, role.2, p.len() / role.2], p))
        .collect()
}

/// The per-part blocks of the boxes, the scores and the mask coefficients.
type Parts<T> = [Vec<Vec<T>>; 3];

/// Each role's flat values quantized per part with its own quantization,
/// as per-part blocks, and the same values dequantized.
fn quantized_parts() -> (Parts<i8>, Parts<f32>) {
    let values = flat_values();
    let roles = [
        (BOXES, BOXES_QUANT),
        (SCORES, SCORES_QUANT),
        (MASKS, MASKS_QUANT),
    ];
    let mut quantized: Parts<i8> = Default::default();
    let mut dequantized: Parts<f32> = Default::default();
    for (r, (role, quants)) in roles.into_iter().enumerate() {
        for (part, q) in split_values(&values[r], role.2, &SPLITS).iter().zip(quants) {
            let qv = quantize(part, q);
            dequantized[r].push(dequantize(&qv, q));
            quantized[r].push(qv);
        }
    }
    (quantized, dequantized)
}

fn decoder(schema_json: &str) -> Decoder {
    let schema: SchemaV2 = serde_json::from_str(schema_json).unwrap();
    DecoderBuilder::default()
        .with_score_threshold(0.25)
        .with_iou_threshold(0.7)
        .with_schema(schema)
        .build()
        .expect("decoder builds")
}

fn decode(schema_json: &str, inputs: &[TensorDyn]) -> (Vec<DetectBox>, Vec<Segmentation>) {
    let refs: Vec<&TensorDyn> = inputs.iter().collect();
    let (mut boxes, mut masks) = (Vec::new(), Vec::new());
    decoder(schema_json)
        .decode(&refs, &mut boxes, &mut masks)
        .expect("decode");
    (boxes, masks)
}

fn decode_proto(schema_json: &str, inputs: &[TensorDyn]) -> (Vec<DetectBox>, ProtoData) {
    let refs: Vec<&TensorDyn> = inputs.iter().collect();
    let mut boxes = Vec::new();
    let proto = decoder(schema_json)
        .decode_proto(&refs, &mut boxes)
        .expect("decode_proto")
        .expect("proto data");
    (boxes, proto)
}

/// Asserts one detection per part, equal labels, and scores and box corners
/// within `1e-6`.
fn assert_same_boxes(joined: &[DetectBox], flat: &[DetectBox]) {
    assert_eq!(joined.len(), SPLITS.len(), "{joined:?}");
    assert_eq!(joined.len(), flat.len(), "{joined:?}\n{flat:?}");
    for (a, b) in joined.iter().zip(flat) {
        assert_eq!(a.label, b.label);
        let close = |x: f32, y: f32| (x - y).abs() <= 1e-6;
        assert!(close(a.score, b.score), "{a:?} {b:?}");
        let (p, q) = (a.bbox, b.bbox);
        assert!(
            close(p.xmin, q.xmin)
                && close(p.ymin, q.ymin)
                && close(p.xmax, q.xmax)
                && close(p.ymax, q.ymax),
            "{a:?} {b:?}"
        );
    }
}

fn mask_bytes(m: &Segmentation) -> Vec<u8> {
    let t = m.segmentation.as_typed::<u8>().expect("u8 mask");
    t.map().unwrap().as_slice().to_vec()
}

/// Asserts equal mask regions and mask values within `tolerance`.
fn assert_same_masks(joined: &[Segmentation], flat: &[Segmentation], tolerance: u8) {
    assert_eq!(joined.len(), flat.len());
    for (a, b) in joined.iter().zip(flat) {
        assert_eq!(
            (a.xmin, a.ymin, a.xmax, a.ymax),
            (b.xmin, b.ymin, b.xmax, b.ymax)
        );
        let (p, q) = (mask_bytes(a), mask_bytes(b));
        assert_eq!(p.len(), q.len());
        assert!(!p.is_empty());
        for (x, y) in p.iter().zip(&q) {
            assert!(x.abs_diff(*y) <= tolerance, "{x} {y}");
        }
    }
}

/// The mask coefficients of `proto` as f32.
fn coefficients(proto: &ProtoData) -> Vec<f32> {
    let c = &proto.mask_coefficients;
    match c.dtype() {
        DType::F32 => c
            .as_typed::<f32>()
            .unwrap()
            .map()
            .unwrap()
            .as_slice()
            .to_vec(),
        DType::F16 => c
            .as_typed::<f16>()
            .unwrap()
            .map()
            .unwrap()
            .as_slice()
            .iter()
            .map(|v| v.to_f32())
            .collect(),
        other => panic!("coefficients of {other:?}"),
    }
}

fn assert_same_coefficients(joined: &ProtoData, flat: &ProtoData) {
    let (a, b) = (coefficients(joined), coefficients(flat));
    assert_eq!(a.len(), SPLITS.len() * NP);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() <= 1e-6, "{x} {y}");
    }
}

/// The joined float inputs (each role's parts, then the protos) and the
/// flat ones of `values` as tensors made by `make`.
fn float_inputs<T: Copy + Default>(
    values: &[Vec<T>; 3],
    protos: &[T],
    make: fn(&[usize], &[T]) -> TensorDyn,
) -> (Vec<TensorDyn>, Vec<TensorDyn>) {
    let mut joined = Vec::new();
    let mut flat = Vec::new();
    for (r, role) in [BOXES, SCORES, MASKS].into_iter().enumerate() {
        joined.extend(children(
            &split_values(&values[r], role.2, &SPLITS),
            role,
            make,
        ));
        flat.push(make(&[1, role.2, N], &values[r]));
    }
    joined.push(make(&[1, NP, PH, PW], protos));
    flat.push(make(&[1, NP, PH, PW], protos));
    (joined, flat)
}

#[test]
fn f32_parts_decode_like_the_flat_outputs() {
    let (joined_inputs, flat_inputs) = float_inputs(&flat_values(), &proto_values(), f32_tensor);
    let (joined_schema, flat_schema) = (
        seg_schema(true, "float32", false),
        seg_schema(false, "float32", false),
    );

    let (jb, jm) = decode(&joined_schema, &joined_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 0);

    let (jb, jp) = decode_proto(&joined_schema, &joined_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_eq!(jp.mask_coefficients.dtype(), DType::F32);
    assert_same_coefficients(&jp, &fp);
    assert_eq!(jp.protos.shape(), fp.protos.shape());
}

#[test]
fn f16_parts_decode_like_the_flat_outputs() {
    let to_f16 = |v: &Vec<f32>| v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>();
    let values = flat_values();
    let values = [to_f16(&values[0]), to_f16(&values[1]), to_f16(&values[2])];
    let (joined_inputs, flat_inputs) = float_inputs(&values, &to_f16(&proto_values()), f16_tensor);
    let (joined_schema, flat_schema) = (
        seg_schema(true, "float16", false),
        seg_schema(false, "float16", false),
    );

    let (jb, jm) = decode(&joined_schema, &joined_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 0);

    let (jb, jp) = decode_proto(&joined_schema, &joined_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_eq!(jp.mask_coefficients.dtype(), DType::F16);
    assert_same_coefficients(&jp, &fp);
}

/// The int8 joined inputs of a segmentation model and the flat float32
/// inputs holding their dequantized values.
fn int8_seg_inputs() -> (Vec<TensorDyn>, Vec<TensorDyn>) {
    let (quantized, dequantized) = quantized_parts();
    let protos_q = quantize(&proto_values(), PROTOS_QUANT);
    let mut joined = Vec::new();
    let mut flat = Vec::new();
    for (r, role) in [BOXES, SCORES, MASKS].into_iter().enumerate() {
        joined.extend(children(&quantized[r], role, i8_tensor));
        flat.push(f32_tensor(
            &[1, role.2, N],
            &join_values(&dequantized[r], role.2),
        ));
    }
    joined.push(i8_tensor(&[1, NP, PH, PW], &protos_q));
    flat.push(f32_tensor(
        &[1, NP, PH, PW],
        &dequantize(&protos_q, PROTOS_QUANT),
    ));
    (joined, flat)
}

#[test]
fn int8_parts_of_their_own_quantization_decode_like_their_dequantized_values() {
    let (joined_inputs, flat_inputs) = int8_seg_inputs();
    let joined_schema = seg_schema(true, "int8", true);
    let flat_schema = seg_schema(false, "float32", false);

    let (jb, jm) = decode(&joined_schema, &joined_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 1);

    let (jb, jp) = decode_proto(&joined_schema, &joined_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_eq!(jp.mask_coefficients.dtype(), DType::F32);
    assert_same_coefficients(&jp, &fp);
    assert_eq!(jp.protos.dtype(), DType::I8);
}

#[test]
fn int8_detection_parts_decode_like_their_dequantized_values() {
    let (quantized, dequantized) = quantized_parts();
    let mut joined_inputs = Vec::new();
    let mut flat_inputs = Vec::new();
    for (r, role) in [BOXES, SCORES].into_iter().enumerate() {
        joined_inputs.extend(children(&quantized[r], role, i8_tensor));
        flat_inputs.push(f32_tensor(
            &[1, role.2, N],
            &join_values(&dequantized[r], role.2),
        ));
    }
    let (jb, jm) = decode(&det_schema(true, "int8", true), &joined_inputs);
    let (fb, _) = decode(&det_schema(false, "float32", false), &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert!(jm.is_empty());

    let refs: Vec<&TensorDyn> = joined_inputs.iter().collect();
    let mut boxes = Vec::new();
    let proto = decoder(&det_schema(true, "int8", true))
        .decode_proto(&refs, &mut boxes)
        .expect("decode_proto");
    assert!(proto.is_none());
    assert_same_boxes(&boxes, &fb);
}

#[test]
fn parts_bind_by_shape_in_any_input_order() {
    let (mut joined_inputs, flat_inputs) = int8_seg_inputs();
    joined_inputs.reverse();
    let (jb, jm) = decode(&seg_schema(true, "int8", true), &joined_inputs);
    let (fb, fm) = decode(&seg_schema(false, "float32", false), &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 1);
}

#[test]
fn a_part_that_cannot_reach_the_threshold_yields_nothing() {
    let (quantized, _) = quantized_parts();
    let mut scores_quant = SCORES_QUANT;
    scores_quant[1] = (1.0 / 2000.0, -128);
    let schema = schema_json(&[
        output_json(BOXES, BOXES_EXTRA, "int8", Some(&SPLITS), Some(BOXES_QUANT)),
        output_json(
            SCORES,
            SCORES_EXTRA,
            "int8",
            Some(&SPLITS),
            Some(scores_quant),
        ),
    ]);
    let mut inputs = children(&quantized[0], BOXES, i8_tensor);
    inputs.extend(children(&quantized[1], SCORES, i8_tensor));
    let (boxes, _) = decode(&schema, &inputs);
    let labels: Vec<usize> = boxes.iter().map(|b| b.label).collect();
    assert_eq!(labels, [0, 2]);
}

#[test]
fn integer_boxes_with_float_scores_decode_through_the_merge() {
    let (quantized, dequantized) = quantized_parts();
    let schema = schema_json(&[
        output_json(BOXES, BOXES_EXTRA, "int8", Some(&SPLITS), Some(BOXES_QUANT)),
        output_json(SCORES, SCORES_EXTRA, "float32", Some(&SPLITS), None),
    ]);
    let mut inputs = children(&quantized[0], BOXES, i8_tensor);
    inputs.extend(children(&dequantized[1], SCORES, f32_tensor));
    let flat_inputs = [
        f32_tensor(&[1, 4, N], &join_values(&dequantized[0], 4)),
        f32_tensor(&[1, NC, N], &join_values(&dequantized[1], NC)),
    ];
    let (jb, _) = decode(&schema, &inputs);
    let (fb, _) = decode(&det_schema(false, "float32", false), &flat_inputs);
    assert_same_boxes(&jb, &fb);
}

#[test]
fn roles_split_into_different_parts_decode_through_the_merge() {
    const SCORE_PARTS: [usize; 3] = [60, 20, 4];
    let values = flat_values();
    let schema = schema_json(&[
        output_json(BOXES, BOXES_EXTRA, "float32", Some(&SPLITS), None),
        output_json(SCORES, SCORES_EXTRA, "float32", Some(&SCORE_PARTS), None),
    ]);
    let mut inputs = children(&split_values(&values[0], 4, &SPLITS), BOXES, f32_tensor);
    inputs.extend(children(
        &split_values(&values[1], NC, &SCORE_PARTS),
        SCORES,
        f32_tensor,
    ));
    let flat_inputs = [
        f32_tensor(&[1, 4, N], &values[0]),
        f32_tensor(&[1, NC, N], &values[1]),
    ];
    let (jb, _) = decode(&schema, &inputs);
    let (fb, _) = decode(&det_schema(false, "float32", false), &flat_inputs);
    assert_same_boxes(&jb, &fb);
}

#[cfg(feature = "tracker")]
#[test]
fn tracked_decode_reads_joined_parts() {
    use edgefirst_tracker::ByteTrackBuilder;

    let (joined_inputs, _) = int8_seg_inputs();
    let refs: Vec<&TensorDyn> = joined_inputs.iter().collect();
    let schema = seg_schema(true, "int8", true);
    let (expected, _) = decode(&schema, &joined_inputs);
    let labels = |boxes: &[DetectBox]| {
        let mut l: Vec<usize> = boxes.iter().map(|b| b.label).collect();
        l.sort_unstable();
        l
    };

    let mut tracker = ByteTrackBuilder::new().build();
    let (mut boxes, mut masks, mut tracks) = (Vec::new(), Vec::new(), Vec::new());
    decoder(&schema)
        .decode_tracked(&mut tracker, 0, &refs, &mut boxes, &mut masks, &mut tracks)
        .expect("decode_tracked");
    assert_eq!(labels(&boxes), labels(&expected));
    assert_eq!(masks.len(), boxes.len());
    assert_eq!(tracks.len(), boxes.len());
}
