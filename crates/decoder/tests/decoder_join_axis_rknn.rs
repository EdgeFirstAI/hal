// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Real RKNN outputs joined along `join_axis` decode as the unsplit output.
//!
//! The fixture holds one image's outputs of a yolo11n int8 model whose
//! logical detection output is split along its anchor axis into one output
//! per stride, captured on an RK3588, and the source ONNX model's unsplit
//! output for the same input. See `testdata/decoder/README.md`.
//!
//! The same capture, with each child cut into its box rows and its score
//! rows, also stands for a model whose `boxes` and `scores` outputs are
//! each joined along the anchor axis.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

mod common;

use common::{read_fixture, testdata_root};
use edgefirst_decoder::{
    configs::Nms,
    schema::{DType, SchemaV2},
    DecoderBuilder, DetectBox,
};
use edgefirst_tensor::{Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait};
use safetensors::SafeTensors;

const FIXTURE: &str = "yolo11n-det-rknn-int8_logical_join.safetensors";

struct Capture {
    schema: SchemaV2,
    children: Vec<TensorDyn>,
    reference: Vec<f32>,
}

fn load() -> Option<Capture> {
    let bytes = read_fixture(&testdata_root().join("decoder").join(FIXTURE))?;
    let (_, meta) = SafeTensors::read_metadata(&bytes).expect("fixture header");
    let meta = meta.metadata().as_ref().expect("fixture metadata");
    let schema = SchemaV2::parse_json(&meta["schema"]).expect("schema");
    let st = SafeTensors::deserialize(&bytes).expect("fixture");
    let mut children = Vec::new();
    for child in &schema.outputs[0].outputs {
        let view = st.tensor(&format!("output.{}", child.name)).expect("child");
        assert_eq!(view.shape(), child.shape, "{}", child.name);
        let t = Tensor::<i8>::new(&child.shape, Some(TensorMemory::Mem), None).unwrap();
        let data: Vec<i8> = view.data().iter().map(|&b| b as i8).collect();
        t.map().unwrap().as_mut_slice().copy_from_slice(&data);
        children.push(TensorDyn::I8(t));
    }
    let view = st.tensor("reference.output0").expect("reference");
    let reference = view
        .data()
        .chunks_exact(2)
        .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    Some(Capture {
        schema,
        children,
        reference,
    })
}

/// `schema` with its joined output replaced by the unsplit float output.
fn unsplit(schema: &SchemaV2) -> SchemaV2 {
    let mut flat = schema.clone();
    let out = &mut flat.outputs[0];
    out.join_axis = None;
    out.outputs.clear();
    out.dtype = Some(DType::Float32);
    flat
}

fn f32_tensor(shape: &[usize], values: &[f32]) -> TensorDyn {
    let t = Tensor::<f32>::new(shape, Some(TensorMemory::Mem), None).unwrap();
    t.map().unwrap().as_mut_slice().copy_from_slice(values);
    TensorDyn::F32(t)
}

fn detect(schema: SchemaV2, tensors: &[TensorDyn]) -> Vec<DetectBox> {
    let decoder = DecoderBuilder::default()
        .with_schema(schema)
        .with_iou_threshold(0.7)
        .with_score_threshold(0.25)
        .with_nms(Some(Nms::ClassAware))
        .build()
        .expect("decoder build");
    let refs: Vec<&TensorDyn> = tensors.iter().collect();
    let mut boxes = Vec::new();
    decoder
        .decode(&refs, &mut boxes, &mut Vec::new())
        .expect("decode");
    boxes
}

fn iou(a: &DetectBox, b: &DetectBox) -> f32 {
    let (a, b) = (a.bbox, b.bbox);
    let w = (a.xmax.min(b.xmax) - a.xmin.max(b.xmin)).max(0.0);
    let h = (a.ymax.min(b.ymax) - a.ymin.max(b.ymin)).max(0.0);
    let inter = w * h;
    let area = |r: edgefirst_decoder::BoundingBox| (r.xmax - r.xmin) * (r.ymax - r.ymin);
    inter / (area(a) + area(b) - inter)
}

/// The children dequantized and joined on the host, as one float tensor.
fn joined_on_host(capture: &Capture) -> Vec<f32> {
    let logical = &capture.schema.outputs[0];
    let (rows, total) = (logical.shape[1], logical.shape[2]);
    let mut joined = vec![0.0f32; rows * total];
    let mut start = 0;
    for (child, tensor) in logical.outputs.iter().zip(&capture.children) {
        let q = child.quantization.as_ref().expect("int8 child");
        let (scale, zp) = (q.scale[0], q.zero_point.as_ref().map_or(0, |z| z[0]));
        let TensorDyn::I8(t) = tensor else {
            panic!("int8 child")
        };
        let map = t.map().unwrap();
        let n = child.shape[2];
        for row in 0..rows {
            for (k, &v) in map.as_slice()[row * n..(row + 1) * n].iter().enumerate() {
                joined[row * total + start + k] = (v as i32 - zp) as f32 * scale;
            }
        }
        start += n;
    }
    joined
}

#[test]
fn rknn_joined_outputs_decode_as_their_host_join() {
    let Some(capture) = load() else {
        return;
    };
    let joined = detect(capture.schema.clone(), &capture.children);
    let shape = capture.schema.outputs[0].shape.clone();
    let host = detect(
        unsplit(&capture.schema),
        &[f32_tensor(&shape, &joined_on_host(&capture))],
    );
    assert!(!joined.is_empty());
    assert_eq!(joined.len(), host.len());
    let close = |x: f32, y: f32| (x - y).abs() <= 1e-6;
    for (a, b) in joined.iter().zip(&host) {
        assert_eq!(a.label, b.label);
        assert!(close(a.score, b.score), "{a:?} {b:?}");
        assert!(iou(a, b) > 0.9999, "{a:?} {b:?}");
    }
}

#[test]
fn rknn_joined_outputs_find_every_confident_onnx_detection() {
    let Some(capture) = load() else {
        return;
    };
    let npu = detect(capture.schema.clone(), &capture.children);
    let shape = capture.schema.outputs[0].shape.clone();
    let onnx = detect(
        unsplit(&capture.schema),
        &[f32_tensor(&shape, &capture.reference)],
    );
    let confident: Vec<&DetectBox> = onnx.iter().filter(|d| d.score >= 0.5).collect();
    assert_eq!(confident.len(), 11);
    for r in confident {
        let best = npu
            .iter()
            .filter(|d| d.label == r.label)
            .map(|d| iou(d, r))
            .fold(0.0f32, f32::max);
        assert!(best >= 0.6, "{r:?}: best NPU IoU {best}");
    }
}

/// The capture as `boxes` and `scores` logical outputs, each joined from
/// the box rows or the score rows of every child, with that child's
/// quantization.
fn as_boxes_and_scores(capture: &Capture) -> (SchemaV2, Vec<TensorDyn>) {
    let logical = &capture.schema.outputs[0];
    let (rows, total) = (logical.shape[1], logical.shape[2]);
    let mut tensors = Vec::new();
    let mut outputs = Vec::new();
    for (name, dim, first, count, extra) in [
        (
            "boxes",
            "box_coords",
            0,
            4,
            r#""encoding": "direct", "normalized": true"#,
        ),
        (
            "scores",
            "num_classes",
            4,
            rows - 4,
            r#""score_format": "per_class""#,
        ),
    ] {
        let dshape =
            |n: usize| format!(r#"[{{"batch": 1}}, {{"{dim}": {count}}}, {{"num_boxes": {n}}}]"#);
        let mut children = Vec::new();
        for (child, tensor) in logical.outputs.iter().zip(&capture.children) {
            let n = child.shape[2];
            let q = child.quantization.as_ref().expect("int8 child");
            let (scale, zp) = (q.scale[0], q.zero_point.as_ref().map_or(0, |z| z[0]));
            children.push(format!(
                r#"{{"name": "{name}_{}", "type": "{name}", "shape": [1, {count}, {n}],
                    "dshape": {}, "dtype": "int8",
                    "quantization": {{"scale": {scale}, "zero_point": {zp}, "dtype": "int8"}}}}"#,
                child.name,
                dshape(n)
            ));
            let TensorDyn::I8(source) = tensor else {
                panic!("int8 child")
            };
            let t = Tensor::<i8>::new(&[1, count, n], Some(TensorMemory::Mem), None).unwrap();
            t.map()
                .unwrap()
                .as_mut_slice()
                .copy_from_slice(&source.map().unwrap().as_slice()[first * n..(first + count) * n]);
            tensors.push(TensorDyn::I8(t));
        }
        outputs.push(format!(
            r#"{{"name": "{name}", "type": "{name}", "shape": [1, {count}, {total}],
                "dshape": {}, "decoder": "ultralytics", {extra}, "join_axis": 2,
                "outputs": [{}]}}"#,
            dshape(total),
            children.join(",")
        ));
    }
    let mut schema = capture.schema.clone();
    schema.outputs = outputs
        .iter()
        .map(|o| serde_json::from_str(o).expect("logical output"))
        .collect();
    (schema, tensors)
}

#[test]
fn rknn_outputs_as_joined_boxes_and_scores_decode_as_the_joined_output() {
    let Some(capture) = load() else {
        return;
    };
    let joined = detect(capture.schema.clone(), &capture.children);
    let (schema, tensors) = as_boxes_and_scores(&capture);
    let split = detect(schema, &tensors);
    assert!(!joined.is_empty());
    assert_eq!(split, joined);
}
