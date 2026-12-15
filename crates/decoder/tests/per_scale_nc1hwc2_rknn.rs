// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Real RKNN outputs decode the same in NC1HWC2 as in NCHW.
//!
//! The fixture holds one image's outputs of a yolov8n int8 per-scale split
//! model captured on an RK3588: the native output buffers in NC1HWC2, and the
//! runtime's NCHW outputs of the same inference. See
//! `testdata/decoder/README.md`.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

mod common;

use common::{read_fixture, testdata_root};
use edgefirst_decoder::{
    configs::Nms, per_scale::DecodeDtype, schema::SchemaV2, Decoder, DecoderBuilder, DetectBox,
};
use edgefirst_tensor::{
    Quantization as TQ, Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};
use safetensors::SafeTensors;

const FIXTURE: &str = "yolov8n-det-rknn-int8_nc1hwc2.safetensors";

struct Capture {
    nchw: (SchemaV2, Vec<TensorDyn>),
    native: (SchemaV2, Vec<TensorDyn>),
}

/// The children of `schema`'s outputs in schema order, each read from
/// `<prefix>.<name>` with the child's quantization.
fn inputs(st: &SafeTensors<'_>, schema: &SchemaV2, prefix: &str) -> Vec<TensorDyn> {
    let mut tensors = Vec::new();
    for child in schema.outputs.iter().flat_map(|o| &o.outputs) {
        let view = st
            .tensor(&format!("{prefix}.{}", child.name))
            .unwrap_or_else(|e| panic!("{prefix}.{}: {e}", child.name));
        assert_eq!(view.shape(), child.shape, "{prefix}.{}", child.name);
        let q = child.quantization.as_ref().expect("int8 child");
        let mut t = Tensor::<i8>::new(&child.shape, Some(TensorMemory::Mem), None).unwrap();
        let data: Vec<i8> = view.data().iter().map(|&b| b as i8).collect();
        t.map().unwrap().as_mut_slice().copy_from_slice(&data);
        t.set_quantization(TQ::per_tensor(
            q.scale[0],
            q.zero_point.as_ref().map_or(0, |z| z[0]),
        ))
        .unwrap();
        tensors.push(TensorDyn::I8(t));
    }
    tensors
}

fn load() -> Option<Capture> {
    let bytes = read_fixture(&testdata_root().join("decoder").join(FIXTURE))?;
    let (_, meta) = SafeTensors::read_metadata(&bytes).expect("fixture header");
    let meta = meta.metadata().as_ref().expect("fixture metadata");
    let st = SafeTensors::deserialize(&bytes).expect("fixture");
    let schema = |key: &str| SchemaV2::parse_json(&meta[key]).expect(key);
    let (nchw, native) = (schema("schema_nchw"), schema("schema_nc1hwc2"));
    Some(Capture {
        nchw: (nchw.clone(), inputs(&st, &nchw, "nchw")),
        native: (native.clone(), inputs(&st, &native, "native")),
    })
}

fn decoder(schema: SchemaV2, dtype: DecodeDtype) -> Decoder {
    DecoderBuilder::default()
        .with_schema(schema)
        .with_decode_dtype(dtype)
        .with_iou_threshold(0.7)
        .with_score_threshold(0.25)
        .with_nms(Some(Nms::ClassAware))
        .build()
        .expect("decoder build")
}

fn refs(tensors: &[TensorDyn]) -> Vec<&TensorDyn> {
    tensors.iter().collect()
}

fn detect(schema: &SchemaV2, tensors: &[TensorDyn], dtype: DecodeDtype) -> Vec<DetectBox> {
    let mut boxes = Vec::new();
    decoder(schema.clone(), dtype)
        .decode(&refs(tensors), &mut boxes, &mut Vec::new())
        .expect("decode");
    boxes
}

#[test]
fn rknn_nc1hwc2_outputs_decode_as_their_nchw_outputs() {
    let Some(capture) = load() else {
        return;
    };
    for dtype in [DecodeDtype::F32, DecodeDtype::F16] {
        let nchw = detect(&capture.nchw.0, &capture.nchw.1, dtype);
        let native = detect(&capture.native.0, &capture.native.1, dtype);
        let mut confident: Vec<usize> = nchw
            .iter()
            .filter(|d| d.score >= 0.5)
            .map(|d| d.label)
            .collect();
        confident.sort_unstable();
        assert_eq!(
            confident,
            [0, 0, 0, 35],
            "{dtype:?}: three people and a baseball glove"
        );
        assert_eq!(native, nchw, "{dtype:?}: detections");
    }
}

#[test]
fn rknn_nc1hwc2_pre_nms_outputs_match_their_nchw_outputs() {
    let Some(capture) = load() else {
        return;
    };
    let a = decoder(capture.nchw.0, DecodeDtype::F32)
        ._testing_run_per_scale_pre_nms(&refs(&capture.nchw.1))
        .unwrap();
    let b = decoder(capture.native.0, DecodeDtype::F32)
        ._testing_run_per_scale_pre_nms(&refs(&capture.native.1))
        .unwrap();
    assert_eq!(a.boxes_xywh, b.boxes_xywh, "dense boxes");
    assert_eq!(a.scores, b.scores, "dense scores");
}
