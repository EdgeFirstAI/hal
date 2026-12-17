// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Logical outputs whose physical children are joined along `join_axis`.
//!
//! A flat Ultralytics `detection` output `[1, 4 + NC, N]` is split along its
//! anchor axis into children of `N_i` anchors, each quantized on its own
//! range. Decoding the children with `join_axis` must give the detections
//! of the flat output holding the children's dequantized values.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_decoder::{schema::SchemaV2, DecoderBuilder, DecoderError, DetectBox, Segmentation};
use edgefirst_tensor::{Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait};

const NC: usize = 3;
const FEAT: usize = 4 + NC;
const SPLITS: [usize; 3] = [64, 16, 4];
const N: usize = 84;
const IMG: usize = 640;

/// Per-tensor int8 quantization of each child: `(scale, zero_point)`.
const QUANT: [(f32, i32); 3] = [
    (1.0 / 255.0, -128),
    (1.0 / 250.0, -125),
    (1.05 / 255.0, -122),
];

fn child_json(i: usize, n: usize, int8: bool) -> String {
    let (scale, zp) = QUANT[i];
    let data = if int8 {
        format!(
            r#""dtype": "int8", "quantization": {{"scale": {scale}, "zero_point": {zp}, "dtype": "int8"}}"#
        )
    } else {
        r#""dtype": "float32""#.to_string()
    };
    format!(
        r#"{{
            "name": "output_part_{i}", "type": "detection",
            "shape": [1, {FEAT}, {n}],
            "dshape": [{{"batch": 1}}, {{"num_features": {FEAT}}}, {{"num_boxes": {n}}}],
            {data}
        }}"#
    )
}

fn schema(output: &str) -> String {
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
            "outputs": [{output}]
        }}"#
    )
}

fn logical_json(extra: &str) -> String {
    format!(
        r#"{{
            "name": "output0", "type": "detection",
            "shape": [1, {FEAT}, {N}],
            "dshape": [{{"batch": 1}}, {{"num_features": {FEAT}}}, {{"num_boxes": {N}}}],
            "decoder": "ultralytics", "normalized": true, "score_format": "per_class"
            {extra}
        }}"#
    )
}

fn joined_schema(int8: bool) -> String {
    let children: Vec<String> = SPLITS
        .iter()
        .enumerate()
        .map(|(i, &n)| child_json(i, n, int8))
        .collect();
    schema(&logical_json(&format!(
        r#", "join_axis": 2, "outputs": [{}]"#,
        children.join(",")
    )))
}

fn flat_schema() -> String {
    schema(&logical_json(r#", "dtype": "float32""#))
}

/// The flat output: one strong detection near the start of each child, of a
/// different class and position, plus a weaker overlapping box.
fn flat_values() -> Vec<f32> {
    let mut v = vec![0.0f32; FEAT * N];
    let mut set = |row: usize, anchor: usize, x: f32| v[row * N + anchor] = x;
    let mut start = 0;
    for (i, &n) in SPLITS.iter().enumerate() {
        for k in 0..2 {
            let a = start + 1 + k;
            let fi = i as f32;
            set(0, a, 0.2 + 0.25 * fi + 0.01 * k as f32);
            set(1, a, 0.3 + 0.2 * fi);
            set(2, a, 0.1 + 0.05 * fi);
            set(3, a, 0.15);
            set(4 + i, a, if k == 0 { 0.9 } else { 0.6 });
        }
        start += n;
    }
    v
}

/// Splits the flat output along the anchor axis into per-child row-major
/// blocks of `[FEAT, n]`.
fn split_values(flat: &[f32]) -> Vec<Vec<f32>> {
    let mut parts = Vec::new();
    let mut start = 0;
    for &n in &SPLITS {
        let mut part = Vec::with_capacity(FEAT * n);
        for row in 0..FEAT {
            part.extend_from_slice(&flat[row * N + start..row * N + start + n]);
        }
        parts.push(part);
        start += n;
    }
    parts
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

fn f32_tensor(shape: &[usize], values: &[f32]) -> TensorDyn {
    let t = Tensor::<f32>::new(shape, Some(TensorMemory::Mem), None).unwrap();
    t.map().unwrap().as_mut_slice().copy_from_slice(values);
    TensorDyn::F32(t)
}

fn i8_tensor(shape: &[usize], values: &[i8]) -> TensorDyn {
    let t = Tensor::<i8>::new(shape, Some(TensorMemory::Mem), None).unwrap();
    t.map().unwrap().as_mut_slice().copy_from_slice(values);
    TensorDyn::I8(t)
}

fn decode(schema_json: &str, inputs: &[TensorDyn]) -> Vec<DetectBox> {
    let schema: SchemaV2 = serde_json::from_str(schema_json).unwrap();
    let decoder = DecoderBuilder::default()
        .with_score_threshold(0.25)
        .with_iou_threshold(0.7)
        .with_schema(schema)
        .build()
        .expect("decoder builds");
    let refs: Vec<&TensorDyn> = inputs.iter().collect();
    let mut boxes = Vec::new();
    let mut masks: Vec<Segmentation> = Vec::new();
    decoder
        .decode(&refs, &mut boxes, &mut masks)
        .expect("decode");
    boxes
}

/// Asserts equal labels, and scores and box corners within `1e-6`.
fn assert_same_boxes(joined: &[DetectBox], flat: &[DetectBox]) {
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

/// The int8 children of the flat output, and the flat output holding their
/// dequantized values.
fn int8_children() -> (Vec<TensorDyn>, TensorDyn) {
    let parts = split_values(&flat_values());
    let quantized: Vec<Vec<i8>> = parts
        .iter()
        .zip(QUANT)
        .map(|(p, q)| quantize(p, q))
        .collect();
    let children: Vec<TensorDyn> = quantized
        .iter()
        .zip(SPLITS)
        .map(|(q, n)| i8_tensor(&[1, FEAT, n], q))
        .collect();

    let mut joined_rows = vec![0.0f32; FEAT * N];
    let mut start = 0;
    for ((q, quant), n) in quantized.iter().zip(QUANT).zip(SPLITS) {
        let deq = dequantize(q, quant);
        for row in 0..FEAT {
            joined_rows[row * N + start..row * N + start + n]
                .copy_from_slice(&deq[row * n..(row + 1) * n]);
        }
        start += n;
    }
    (children, f32_tensor(&[1, FEAT, N], &joined_rows))
}

#[test]
fn int8_children_join_to_the_flat_output() {
    let (children, flat) = int8_children();
    let joined = decode(&joined_schema(true), &children);
    assert_eq!(joined.len(), SPLITS.len(), "{joined:?}");
    assert_same_boxes(&joined, &decode(&flat_schema(), &[flat]));
}

/// `boxes` and `scores` logical outputs of the flat output's rows, each
/// joined from float children along `join_axis` when `joined`.
fn boxes_scores_schema(joined: bool) -> String {
    let output = |name: &str, dim: &str, rows: usize, extra: &str| {
        let data = if joined {
            let parts: Vec<String> = SPLITS
                .iter()
                .enumerate()
                .map(|(i, &n)| {
                    format!(
                        r#"{{
                            "name": "{name}_part_{i}", "type": "{name}",
                            "shape": [1, {rows}, {n}],
                            "dshape": [{{"batch": 1}}, {{"{dim}": {rows}}}, {{"num_boxes": {n}}}],
                            "dtype": "float32"
                        }}"#
                    )
                })
                .collect();
            format!(r#""join_axis": 2, "outputs": [{}]"#, parts.join(","))
        } else {
            r#""dtype": "float32""#.to_string()
        };
        format!(
            r#"{{
                "name": "{name}", "type": "{name}",
                "shape": [1, {rows}, {N}],
                "dshape": [{{"batch": 1}}, {{"{dim}": {rows}}}, {{"num_boxes": {N}}}],
                "decoder": "ultralytics", {extra}, {data}
            }}"#
        )
    };
    schema(&format!(
        "{},{}",
        output(
            "boxes",
            "box_coords",
            4,
            r#""encoding": "direct", "normalized": true"#
        ),
        output(
            "scores",
            "num_classes",
            NC,
            r#""score_format": "per_class""#
        )
    ))
}

#[test]
fn boxes_and_scores_children_join_to_the_flat_outputs() {
    let values = flat_values();
    let mut children = Vec::new();
    for (part, n) in split_values(&values).iter().zip(SPLITS) {
        children.push(f32_tensor(&[1, 4, n], &part[..4 * n]));
        children.push(f32_tensor(&[1, NC, n], &part[4 * n..]));
    }
    let flat = [
        f32_tensor(&[1, 4, N], &values[..4 * N]),
        f32_tensor(&[1, NC, N], &values[4 * N..]),
    ];
    let joined = decode(&boxes_scores_schema(true), &children);
    assert_eq!(joined.len(), SPLITS.len(), "{joined:?}");
    assert_same_boxes(&joined, &decode(&boxes_scores_schema(false), &flat));
}

#[cfg(feature = "tracker")]
#[test]
fn tracked_decode_reads_joined_children() {
    use edgefirst_tracker::ByteTrackBuilder;

    let (children, _) = int8_children();
    let refs: Vec<&TensorDyn> = children.iter().collect();
    let schema: SchemaV2 = serde_json::from_str(&joined_schema(true)).unwrap();
    let decoder = DecoderBuilder::default()
        .with_score_threshold(0.25)
        .with_iou_threshold(0.7)
        .with_schema(schema)
        .build()
        .expect("decoder builds");
    let labels = |boxes: &[DetectBox]| {
        let mut l: Vec<usize> = boxes.iter().map(|b| b.label).collect();
        l.sort_unstable();
        l
    };
    let expected = labels(&decode(&joined_schema(true), &children));

    let mut tracker = ByteTrackBuilder::new().build();
    let (mut boxes, mut masks, mut tracks) = (Vec::new(), Vec::new(), Vec::new());
    decoder
        .decode_tracked(&mut tracker, 0, &refs, &mut boxes, &mut masks, &mut tracks)
        .expect("decode_tracked");
    assert_eq!(labels(&boxes), expected);
    assert_eq!(tracks.len(), boxes.len());

    let mut tracker = ByteTrackBuilder::new().build();
    let (mut boxes, mut tracks) = (Vec::new(), Vec::new());
    let proto = decoder
        .decode_proto_tracked(&mut tracker, 0, &refs, &mut boxes, &mut tracks)
        .expect("decode_proto_tracked");
    assert!(proto.is_none());
    assert_eq!(labels(&boxes), expected);
}

#[test]
fn float_children_join_to_the_flat_output() {
    let values = flat_values();
    let children: Vec<TensorDyn> = split_values(&values)
        .iter()
        .zip(SPLITS)
        .map(|(p, n)| f32_tensor(&[1, FEAT, n], p))
        .collect();
    let joined = decode(&joined_schema(false), &children);
    let flat = decode(&flat_schema(), &[f32_tensor(&[1, FEAT, N], &values)]);
    assert_eq!(joined.len(), SPLITS.len());
    assert_same_boxes(&joined, &flat);
}

#[test]
fn children_bind_by_shape_in_any_input_order() {
    let values = flat_values();
    let mut children: Vec<TensorDyn> = split_values(&values)
        .iter()
        .zip(SPLITS)
        .map(|(p, n)| f32_tensor(&[1, FEAT, n], p))
        .collect();
    children.reverse();
    let joined = decode(&joined_schema(false), &children);
    let flat = decode(&flat_schema(), &[f32_tensor(&[1, FEAT, N], &values)]);
    assert_same_boxes(&joined, &flat);
}

fn invalid(output: &str) -> String {
    let schema: SchemaV2 = serde_json::from_str(&schema(output)).unwrap();
    match schema.validate() {
        Err(DecoderError::InvalidConfig(msg)) => msg,
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}

#[test]
fn join_axis_round_trips_through_serde() {
    let schema: SchemaV2 = serde_json::from_str(&joined_schema(true)).unwrap();
    assert_eq!(schema.outputs[0].join_axis, Some(2));
    let text = serde_json::to_string(&schema).unwrap();
    assert!(text.contains(r#""join_axis":2"#), "{text}");
    let flat: SchemaV2 = serde_json::from_str(&flat_schema()).unwrap();
    assert_eq!(flat.outputs[0].join_axis, None);
    assert!(!serde_json::to_string(&flat).unwrap().contains("join_axis"));
}

#[test]
fn join_axis_without_children_is_rejected() {
    let msg = invalid(&logical_json(r#", "join_axis": 2, "dtype": "float32""#));
    assert!(msg.contains("no physical children"), "{msg}");
}

#[test]
fn join_axis_outside_the_shape_is_rejected() {
    let children = [child_json(0, N, false)].join(",");
    let msg = invalid(&logical_json(&format!(
        r#", "join_axis": 3, "outputs": [{children}]"#
    )));
    assert!(msg.contains("outside its 3-axis shape"), "{msg}");
}

#[test]
fn children_that_do_not_add_up_are_rejected() {
    let children = [child_json(0, 64, false), child_json(1, 16, false)].join(",");
    let msg = invalid(&logical_json(&format!(
        r#", "join_axis": 2, "outputs": [{children}]"#
    )));
    assert!(msg.contains("add up to 80"), "{msg}");
}

#[test]
fn children_that_differ_off_the_join_axis_are_rejected() {
    let odd = r#"{
        "name": "output_part_1", "type": "detection",
        "shape": [1, 6, 20], "dtype": "float32"
    }"#;
    let children = [child_json(0, 64, false), odd.to_string()].join(",");
    let msg = invalid(&logical_json(&format!(
        r#", "join_axis": 2, "outputs": [{children}]"#
    )));
    assert!(msg.contains("on every other axis"), "{msg}");
}

#[test]
fn strided_children_are_rejected() {
    let strided = r#"{
        "name": "output_part_0", "type": "detection", "stride": 8,
        "shape": [1, 7, 84], "dtype": "float32"
    }"#;
    let msg = invalid(&logical_json(&format!(
        r#", "join_axis": 2, "outputs": [{strided}]"#
    )));
    assert!(msg.contains("carries `stride`"), "{msg}");
}

/// ModelPack `boxes` `[1, rows, 1, 4]`, joined along `num_boxes` from
/// children of `parts` rows when `parts` has more than one, beside unsplit
/// `scores` `[1, rows, NC]`.
fn modelpack_schema(parts: &[usize]) -> String {
    let rows: usize = parts.iter().sum();
    let dshape = |n: usize| {
        format!(r#"[{{"batch": 1}}, {{"num_boxes": {n}}}, {{"padding": 1}}, {{"box_coords": 4}}]"#)
    };
    let children = if parts.len() > 1 {
        let c: Vec<String> = parts
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                format!(
                    r#"{{"name": "boxes_{i}", "type": "boxes", "shape": [1, {n}, 1, 4],
                        "dshape": {}, "dtype": "float32"}}"#,
                    dshape(n)
                )
            })
            .collect();
        format!(r#""join_axis": 1, "outputs": [{}]"#, c.join(","))
    } else {
        r#""dtype": "float32""#.to_string()
    };
    format!(
        r#"{{
            "schema_version": 2,
            "nms": "class_agnostic",
            "outputs": [
                {{"name": "boxes", "type": "boxes", "decoder": "modelpack", "normalized": true,
                  "shape": [1, {rows}, 1, 4], "dshape": {}, {children}}},
                {{"name": "scores", "type": "scores", "decoder": "modelpack", "dtype": "float32",
                  "shape": [1, {rows}, {NC}],
                  "dshape": [{{"batch": 1}}, {{"num_boxes": {rows}}}, {{"num_classes": {NC}}}]}}
            ]
        }}"#,
        dshape(rows)
    )
}

#[test]
fn modelpack_boxes_with_a_padding_axis_join_to_the_flat_output() {
    const PARTS: [usize; 2] = [12, 4];
    const ROWS: usize = 16;
    let mut boxes = vec![0.0f32; ROWS * 4];
    let mut scores = vec![0.0f32; ROWS * NC];
    for r in [2, 13] {
        let x = r as f32 / ROWS as f32;
        boxes[r * 4..r * 4 + 4].copy_from_slice(&[x, 0.1, x + 0.05, 0.3]);
        scores[r * NC + r % NC] = 0.9;
    }
    let children: Vec<TensorDyn> = [0..PARTS[0] * 4, PARTS[0] * 4..ROWS * 4]
        .into_iter()
        .zip(PARTS)
        .map(|(range, n)| f32_tensor(&[1, n, 1, 4], &boxes[range]))
        .chain([f32_tensor(&[1, ROWS, NC], &scores)])
        .collect();
    let flat = [
        f32_tensor(&[1, ROWS, 1, 4], &boxes),
        f32_tensor(&[1, ROWS, NC], &scores),
    ];
    let joined = decode(&modelpack_schema(&PARTS), &children);
    let expected = decode(&modelpack_schema(&[ROWS]), &flat);
    assert_eq!(expected.len(), 2);
    assert_eq!(joined, expected);
}
