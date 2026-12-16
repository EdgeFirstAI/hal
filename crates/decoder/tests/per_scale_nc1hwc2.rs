// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! A per-scale split head decodes the same from NC1HWC2 inputs, the native
//! output layout of Rockchip RKNN NPUs, as from the same values in NHWC.
//!
//! Each case builds an int8 YOLOv8-style split head in NHWC, repacks every
//! child into `[1, C1, H, W, 16]` with `C1 = ceil(C / 32) * 2` and the
//! padding channels filled with the largest int8 value, and compares the
//! pre-NMS outputs, the detections and the masks of the two decoders.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use edgefirst_decoder::{
    configs::Nms, per_scale::DecodeDtype, schema::SchemaV2, Decoder, DecoderBuilder,
};
use edgefirst_tensor::{
    Quantization as TQ, Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};
use serde_json::{json, Value};

const C2: usize = 16;
const JUNK: i8 = i8::MAX;

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// The RKNN channel-block count: channels padded to a multiple of 32, in blocks of 16.
fn c1_of(channels: usize) -> usize {
    channels.div_ceil(32) * 2
}

/// Repack NHWC `[1, h, w, c]` into NC1HWC2 `[1, c1, h, w, 16]`, padding with [`JUNK`].
fn to_nc1hwc2(nhwc: &[i8], h: usize, w: usize, c: usize) -> Vec<i8> {
    let c1 = c1_of(c);
    let mut out = vec![JUNK; c1 * h * w * C2];
    for a in 0..h * w {
        for ch in 0..c {
            out[((ch / C2) * h * w + a) * C2 + ch % C2] = nhwc[a * c + ch];
        }
    }
    out
}

struct Role {
    name: &'static str,
    axis: &'static str,
    channels: usize,
    quant: (f32, i32),
}

const BOXES: Role = Role {
    name: "boxes",
    axis: "num_features",
    channels: 64,
    quant: (0.147, 8),
};
const MASK_COEFS: Role = Role {
    name: "mask_coefs",
    axis: "num_features",
    channels: 32,
    quant: (0.0312, 4),
};

/// A per-stride child: NHWC, or NC1HWC2 with the logical axes in its dshape.
fn child(
    role: &Role,
    channels: usize,
    i: usize,
    stride: usize,
    h: usize,
    w: usize,
    blocked: bool,
) -> Value {
    let (scale, zp) = role.quant;
    let mut v = json!({
        "name": format!("{}_stride_{stride}", role.name),
        "type": role.name, "stride": stride, "scale_index": i,
        "dtype": "int8",
        "quantization": {"scale": scale, "zero_point": zp, "dtype": "int8"}
    });
    let mut axis = serde_json::Map::new();
    axis.insert(role.axis.into(), channels.into());
    let axis = Value::Object(axis);
    if blocked {
        v["shape"] = json!([1, c1_of(channels), h, w, C2]);
        v["dshape"] = json!([{"batch": 1}, axis, {"height": h}, {"width": w}]);
        v["layout"] = json!("nc1hwc2");
    } else {
        v["shape"] = json!([1, h, w, channels]);
        v["dshape"] = json!([{"batch": 1}, {"height": h}, {"width": w}, axis]);
    }
    v
}

/// The schema of a `width x height` split head with `nc` sigmoid-applied
/// classes, plus 32 mask coefficients and protos when `seg`.
fn schema(width: usize, height: usize, nc: usize, seg: bool, blocked: bool) -> SchemaV2 {
    let strides = [8usize, 16, 32];
    let total: usize = strides.iter().map(|s| (width / s) * (height / s)).sum();
    let scores = Role {
        name: "scores",
        axis: "num_classes",
        channels: nc,
        quant: (1.0 / 255.0, -128),
    };
    let children = |role: &Role| -> Vec<Value> {
        strides
            .iter()
            .enumerate()
            .map(|(i, &s)| child(role, role.channels, i, s, height / s, width / s, blocked))
            .collect()
    };
    let mut outputs = vec![
        json!({
            "name": "boxes", "type": "boxes", "shape": [1, 64, total],
            "dshape": [{"batch": 1}, {"num_features": 64}, {"num_boxes": total}],
            "encoding": "dfl", "decoder": "ultralytics", "normalized": false,
            "outputs": children(&BOXES)
        }),
        json!({
            "name": "scores", "type": "scores", "shape": [1, nc, total],
            "dshape": [{"batch": 1}, {"num_classes": nc}, {"num_boxes": total}],
            "decoder": "ultralytics", "score_format": "per_class",
            "activation_applied": "sigmoid",
            "outputs": children(&scores)
        }),
    ];
    if seg {
        outputs.push(json!({
            "name": "mask_coefs", "type": "mask_coefs", "shape": [1, 32, total],
            "dshape": [{"batch": 1}, {"num_features": 32}, {"num_boxes": total}],
            "decoder": "ultralytics",
            "outputs": children(&MASK_COEFS)
        }));
        let (ph, pw) = (height / 4, width / 4);
        let mut protos = json!({
            "name": "protos", "type": "protos", "stride": 4, "dtype": "int8",
            "quantization": {"scale": 0.0203, "zero_point": -83, "dtype": "int8"}
        });
        if blocked {
            protos["shape"] = json!([1, c1_of(32), ph, pw, C2]);
            protos["dshape"] =
                json!([{"batch": 1}, {"num_protos": 32}, {"height": ph}, {"width": pw}]);
            protos["layout"] = json!("nc1hwc2");
        } else {
            protos["shape"] = json!([1, ph, pw, 32]);
            protos["dshape"] =
                json!([{"batch": 1}, {"height": ph}, {"width": pw}, {"num_protos": 32}]);
        }
        outputs.push(protos);
    }
    serde_json::from_value(json!({
        "schema_version": 2,
        "decoder_version": "yolov8",
        "nms": "class_agnostic",
        "input": {
            "shape": [1, height, width, 3],
            "dshape": [{"batch": 1}, {"height": height}, {"width": width}, {"num_features": 3}],
            "cameraadaptor": "rgb"
        },
        "outputs": outputs
    }))
    .expect("schema parse")
}

/// NHWC int8 values for one child: peaked DFL sides for boxes, a few
/// confident anchors among low scores, uniform mask coefficients and protos.
fn values(rng: &mut XorShift, role: &str, anchors: usize, c: usize) -> Vec<i8> {
    let mut v = vec![0i8; anchors * c];
    for row in v.chunks_exact_mut(c) {
        match role {
            "boxes" => {
                for side in row.chunks_exact_mut(16) {
                    let peak = rng.below(8) as i32;
                    let top = 20 + rng.below(50) as i32;
                    let fall = 3 + rng.below(6) as i32;
                    for (i, b) in side.iter_mut().enumerate() {
                        let noise = rng.below(9) as i32 - 4;
                        *b = (top - fall * (i as i32 - peak).abs() + noise).clamp(-128, 127) as i8;
                    }
                }
            }
            "scores" => {
                for b in row.iter_mut() {
                    *b = (-128 + rng.below(20) as i32) as i8;
                }
                let r = rng.below(100);
                let class = rng.below(c as u32) as usize;
                if r < 2 {
                    row[class] = (40 + rng.below(80) as i32) as i8;
                } else if r < 6 {
                    row[class] = (-90 + rng.below(40) as i32) as i8;
                }
            }
            _ => {
                for b in row.iter_mut() {
                    *b = rng.next() as i8;
                }
            }
        }
    }
    v
}

fn tensor(shape: &[usize], data: &[i8], quant: (f32, i32)) -> TensorDyn {
    let mut t = Tensor::<i8>::new(shape, Some(TensorMemory::Mem), None).unwrap();
    t.map().unwrap().as_mut_slice().copy_from_slice(data);
    t.set_quantization(TQ::per_tensor(quant.0, quant.1))
        .unwrap();
    TensorDyn::I8(t)
}

/// The NHWC and NC1HWC2 inputs of the same model outputs, in schema order.
fn inputs(width: usize, height: usize, nc: usize, seg: bool) -> (Vec<TensorDyn>, Vec<TensorDyn>) {
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    let (mut nhwc, mut blocked) = (Vec::new(), Vec::new());
    let scores = Role {
        name: "scores",
        axis: "num_classes",
        channels: nc,
        quant: (1.0 / 255.0, -128),
    };
    let mut roles = vec![&BOXES, &scores];
    if seg {
        roles.push(&MASK_COEFS);
    }
    for role in roles {
        for s in [8, 16, 32] {
            let (h, w, c) = (height / s, width / s, role.channels);
            let v = values(&mut rng, role.name, h * w, c);
            nhwc.push(tensor(&[1, h, w, c], &v, role.quant));
            let b = to_nc1hwc2(&v, h, w, c);
            blocked.push(tensor(&[1, c1_of(c), h, w, C2], &b, role.quant));
        }
    }
    if seg {
        let (h, w) = (height / 4, width / 4);
        let v = values(&mut rng, "protos", h * w, 32);
        let q = (0.0203, -83);
        nhwc.push(tensor(&[1, h, w, 32], &v, q));
        blocked.push(tensor(&[1, 2, h, w, C2], &to_nc1hwc2(&v, h, w, 32), q));
    }
    (nhwc, blocked)
}

fn decoder(schema: SchemaV2, dtype: DecodeDtype) -> Decoder {
    DecoderBuilder::default()
        .with_schema(schema)
        .with_decode_dtype(dtype)
        .with_iou_threshold(0.7)
        .with_score_threshold(0.25)
        .with_nms(Some(Nms::ClassAgnostic))
        .build()
        .expect("decoder build")
}

fn mask_bytes(t: &TensorDyn) -> (Vec<usize>, Vec<u8>) {
    let TensorDyn::U8(t) = t else {
        panic!("mask is not u8: {:?}", t.dtype());
    };
    (t.shape().to_vec(), t.map().unwrap().as_slice().to_vec())
}

fn check(width: usize, height: usize, nc: usize, seg: bool, dtype: DecodeDtype) {
    let case = format!("{width}x{height} nc={nc} seg={seg} {dtype:?}");
    let nhwc_decoder = decoder(schema(width, height, nc, seg, false), dtype);
    let blocked_decoder = decoder(schema(width, height, nc, seg, true), dtype);
    let (nhwc, blocked) = inputs(width, height, nc, seg);
    let nhwc: Vec<&TensorDyn> = nhwc.iter().collect();
    let blocked: Vec<&TensorDyn> = blocked.iter().collect();

    let a = nhwc_decoder._testing_run_per_scale_pre_nms(&nhwc).unwrap();
    let b = blocked_decoder
        ._testing_run_per_scale_pre_nms(&blocked)
        .unwrap();
    assert_eq!(a.boxes_xywh, b.boxes_xywh, "{case}: dense boxes");
    assert_eq!(a.scores, b.scores, "{case}: dense scores");
    assert_eq!(
        a.mask_coefs, b.mask_coefs,
        "{case}: dense mask coefficients"
    );
    assert_eq!(a.protos, b.protos, "{case}: protos");

    let (mut boxes_a, mut masks_a) = (Vec::new(), Vec::new());
    let (mut boxes_b, mut masks_b) = (Vec::new(), Vec::new());
    nhwc_decoder
        .decode(&nhwc, &mut boxes_a, &mut masks_a)
        .unwrap();
    blocked_decoder
        .decode(&blocked, &mut boxes_b, &mut masks_b)
        .unwrap();
    assert!(!boxes_a.is_empty(), "{case}: the fixture has detections");
    assert_eq!(boxes_a, boxes_b, "{case}: detections");
    assert_eq!(masks_a.len(), masks_b.len(), "{case}: masks");
    for (i, (ma, mb)) in masks_a.iter().zip(&masks_b).enumerate() {
        assert_eq!(
            (ma.xmin, ma.ymin, ma.xmax, ma.ymax),
            (mb.xmin, mb.ymin, mb.xmax, mb.ymax),
            "{case}: mask {i} region"
        );
        assert_eq!(
            mask_bytes(&ma.segmentation),
            mask_bytes(&mb.segmentation),
            "{case}: mask {i}"
        );
    }
}

#[test]
fn nc1hwc2_detection_matches_nhwc() {
    check(640, 640, 80, false, DecodeDtype::F32);
    check(640, 640, 80, false, DecodeDtype::F16);
}

#[test]
fn nc1hwc2_segmentation_matches_nhwc() {
    check(640, 640, 80, true, DecodeDtype::F32);
}

/// Levels whose anchor counts are not multiples of 16 and class counts that
/// leave a partial block: 4 classes in 32 slots, 1 class in 32 slots, 33
/// classes in 64 slots.
#[test]
fn nc1hwc2_padded_channels_and_partial_levels_match_nhwc() {
    check(416, 288, 4, true, DecodeDtype::F32);
    check(200, 136, 1, false, DecodeDtype::F32);
    check(328, 264, 33, false, DecodeDtype::F16);
}

/// A child whose logical channels exceed its blocks is a configuration error.
#[test]
fn nc1hwc2_channels_beyond_the_blocks_are_rejected() {
    let mut v = serde_json::to_value(schema(640, 640, 80, false, true)).unwrap();
    v["outputs"][1]["outputs"][0]["shape"] = json!([1, 4, 80, 80, 16]);
    let schema: SchemaV2 = serde_json::from_value(v).unwrap();
    let err = DecoderBuilder::default()
        .with_schema(schema)
        .build()
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("scores_stride_8") && msg.contains("80"),
        "{msg}"
    );
}

/// Outside a per-scale split head an NC1HWC2 output is not decoded.
#[test]
fn nc1hwc2_outside_a_split_head_is_not_supported() {
    let schema: SchemaV2 = serde_json::from_value(json!({
        "schema_version": 2,
        "decoder_version": "yolov8",
        "outputs": [{
            "name": "output0", "type": "detection", "decoder": "ultralytics",
            "shape": [1, 6, 1, 8400, 16],
            "dshape": [{"batch": 1}, {"num_features": 84}, {"height": 1}, {"width": 8400}],
            "layout": "nc1hwc2", "dtype": "int8",
            "quantization": {"scale": 0.1, "zero_point": 0, "dtype": "int8"}
        }]
    }))
    .unwrap();
    let err = DecoderBuilder::default()
        .with_schema(schema)
        .build()
        .unwrap_err();
    assert!(
        matches!(err, edgefirst_decoder::DecoderError::NotSupported(_)),
        "{err:?}"
    );
}

/// A float16 split head with 8-channel blocks: 64 box channels in 8 blocks
/// and 80 classes in `score_c1` blocks, the padding holding `junk`.
fn f16_head(
    width: usize,
    height: usize,
    score_c1: usize,
    junk: f32,
) -> ((SchemaV2, Vec<TensorDyn>), (SchemaV2, Vec<TensorDyn>)) {
    use half::f16;
    const B: usize = 8;
    let nc = 80;
    let strides = [8usize, 16, 32];
    let total: usize = strides.iter().map(|s| (width / s) * (height / s)).sum();
    let roles = [
        ("boxes", "num_features", 64usize, 8usize),
        ("scores", "num_classes", nc, score_c1),
    ];
    let mut out = Vec::new();
    for blocked in [false, true] {
        let mut logicals = Vec::new();
        let mut tensors = Vec::new();
        let mut rng = XorShift(0x0F1E_2D3C_4B5A_6978);
        for &(role, axis, c, c1) in &roles {
            let mut children = Vec::new();
            for (i, &s) in strides.iter().enumerate() {
                let (h, w) = (height / s, width / s);
                let mut values = vec![0f32; h * w * c];
                for row in values.chunks_exact_mut(c) {
                    if role == "boxes" {
                        for side in row.chunks_exact_mut(16) {
                            let peak = rng.below(8) as f32;
                            for (j, b) in side.iter_mut().enumerate() {
                                *b = 6.0 - (j as f32 - peak).abs() * 0.9;
                            }
                        }
                    } else {
                        for b in row.iter_mut() {
                            *b = 0.00183 + rng.below(100) as f32 * 1e-4;
                        }
                        if rng.below(100) < 2 {
                            row[rng.below(c as u32) as usize] = 0.3 + rng.below(60) as f32 * 0.01;
                        }
                    }
                }
                let mut axis_map = serde_json::Map::new();
                axis_map.insert(axis.into(), c.into());
                let axis_map = Value::Object(axis_map);
                let mut child = json!({
                    "name": format!("{role}_stride_{s}"), "type": role, "stride": s,
                    "scale_index": i, "dtype": "float16"
                });
                let (shape, data): (Vec<usize>, Vec<f32>) = if blocked {
                    child["dshape"] = json!([{"batch": 1}, axis_map, {"height": h}, {"width": w}]);
                    child["layout"] = json!("nc1hwc2");
                    let mut d = vec![junk; c1 * h * w * B];
                    for a in 0..h * w {
                        for ch in 0..c {
                            d[((ch / B) * h * w + a) * B + ch % B] = values[a * c + ch];
                        }
                    }
                    (vec![1, c1, h, w, B], d)
                } else {
                    child["dshape"] = json!([{"batch": 1}, {"height": h}, {"width": w}, axis_map]);
                    (vec![1, h, w, c], values)
                };
                child["shape"] = json!(shape);
                children.push(child);
                let t = Tensor::<f16>::new(&shape, Some(TensorMemory::Mem), None).unwrap();
                for (d, &v) in t.map().unwrap().as_mut_slice().iter_mut().zip(&data) {
                    *d = f16::from_f32(v);
                }
                tensors.push(TensorDyn::F16(t));
            }
            let mut logical = json!({
                "name": role, "type": role, "shape": [1, c, total],
                "decoder": "ultralytics", "outputs": children
            });
            if role == "boxes" {
                logical["encoding"] = json!("dfl");
                logical["normalized"] = json!(false);
            } else {
                logical["score_format"] = json!("per_class");
                logical["activation_applied"] = json!("sigmoid");
            }
            logicals.push(logical);
        }
        let schema: SchemaV2 = serde_json::from_value(json!({
            "schema_version": 2,
            "decoder_version": "yolov8",
            "nms": "class_agnostic",
            "input": {
                "shape": [1, height, width, 3],
                "dshape": [{"batch": 1}, {"height": height}, {"width": width}, {"num_features": 3}]
            },
            "outputs": logicals
        }))
        .expect("schema parse");
        out.push((schema, tensors));
    }
    let blocked = out.pop().unwrap();
    let nhwc = out.pop().unwrap();
    (nhwc, blocked)
}

/// Float16 heads with 8-channel blocks, including 80 classes spread over 20
/// blocks (160 slots), decode as their NHWC values do; the padding holds
/// values above every score.
#[test]
fn nc1hwc2_float16_with_8_channel_blocks_matches_nhwc() {
    for (score_c1, junk) in [(10, 0.99), (20, 0.99), (20, 1.0e4)] {
        for dtype in [DecodeDtype::F32, DecodeDtype::F16] {
            let case = format!("score_c1={score_c1} junk={junk} {dtype:?}");
            let ((nhwc_schema, nhwc), (blocked_schema, blocked)) =
                f16_head(640, 640, score_c1, junk);
            let a_dec = decoder(nhwc_schema, dtype);
            let b_dec = decoder(blocked_schema, dtype);
            let nhwc: Vec<&TensorDyn> = nhwc.iter().collect();
            let blocked: Vec<&TensorDyn> = blocked.iter().collect();
            let a = a_dec._testing_run_per_scale_pre_nms(&nhwc).unwrap();
            let b = b_dec._testing_run_per_scale_pre_nms(&blocked).unwrap();
            assert_eq!(a.boxes_xywh, b.boxes_xywh, "{case}: boxes");
            assert_eq!(a.scores, b.scores, "{case}: scores");
            let (mut boxes_a, mut boxes_b) = (Vec::new(), Vec::new());
            a_dec.decode(&nhwc, &mut boxes_a, &mut Vec::new()).unwrap();
            b_dec
                .decode(&blocked, &mut boxes_b, &mut Vec::new())
                .unwrap();
            assert!(!boxes_a.is_empty(), "{case}: the fixture has detections");
            assert_eq!(boxes_a, boxes_b, "{case}: detections");
        }
    }
}

/// The child names of a detection head, in schema order.
fn child_names() -> Vec<String> {
    ["boxes", "scores"]
        .iter()
        .flat_map(|role| [8, 16, 32].map(|s| format!("{role}_stride_{s}")))
        .collect()
}

/// A copy of `t` named `name`.
fn named(t: &TensorDyn, name: &str) -> TensorDyn {
    let TensorDyn::I8(t) = t else {
        panic!("not int8: {:?}", t.dtype());
    };
    let mut copy = Tensor::<i8>::new(t.shape(), Some(TensorMemory::Mem), Some(name)).unwrap();
    copy.map()
        .unwrap()
        .as_mut_slice()
        .copy_from_slice(t.map().unwrap().as_slice());
    if let Some(q) = t.quantization().unwrap() {
        copy.set_quantization(q.clone()).unwrap();
    }
    TensorDyn::I8(copy)
}

/// With 33 classes the score and box children of a stride have the same
/// NC1HWC2 shape; named tensors bind to their children in any order.
#[test]
fn nc1hwc2_shared_box_and_score_shapes_bind_by_name() {
    let (_, blocked) = inputs(640, 640, 33, false);
    let decoder = decoder(schema(640, 640, 33, false, true), DecodeDtype::F32);
    let in_order: Vec<&TensorDyn> = blocked.iter().collect();
    let expected = decoder._testing_run_per_scale_pre_nms(&in_order).unwrap();

    let renamed: Vec<TensorDyn> = blocked
        .iter()
        .zip(child_names())
        .map(|(t, name)| named(t, &name))
        .collect();
    let reversed: Vec<&TensorDyn> = renamed.iter().rev().collect();
    let got = decoder._testing_run_per_scale_pre_nms(&reversed).unwrap();
    assert_eq!(expected.boxes_xywh, got.boxes_xywh, "boxes");
    assert_eq!(expected.scores, got.scores, "scores");
}

/// Unnamed tensors that share a shape, not passed as the full set of model
/// outputs, are an error rather than a guess.
#[test]
fn nc1hwc2_shared_shapes_without_names_or_order_are_rejected() {
    let (_, blocked) = inputs(640, 640, 33, false);
    let decoder = decoder(schema(640, 640, 33, false, true), DecodeDtype::F32);
    let extra = tensor(&[1, 1], &[0], (1.0, 0));
    let mut shuffled: Vec<&TensorDyn> = blocked.iter().rev().collect();
    shuffled.push(&extra);
    let Err(err) = decoder._testing_run_per_scale_pre_nms(&shuffled) else {
        panic!("shared shapes bound without names or order");
    };
    assert!(err.to_string().contains("name the tensors"), "{err}");
}

/// `apply_schema_quant` gives each of two children of one shape its own
/// quantization when the tensors are named, and refuses to guess otherwise.
#[test]
fn nc1hwc2_schema_quant_binds_shared_shapes_by_name() {
    let schema = schema(640, 640, 33, false, true);
    let shapes: Vec<Vec<usize>> = [64usize, 33]
        .iter()
        .flat_map(|&c| [8, 16, 32].map(|s| vec![1, c1_of(c), 640 / s, 640 / s, C2]))
        .collect();
    let fresh = |name: Option<&str>, shape: &[usize]| -> TensorDyn {
        Tensor::<i8>::new(shape, Some(TensorMemory::Mem), name)
            .unwrap()
            .into()
    };

    let mut unnamed: Vec<TensorDyn> = shapes.iter().map(|s| fresh(None, s)).collect();
    let mut refs: Vec<&mut TensorDyn> = unnamed.iter_mut().collect();
    let err = edgefirst_decoder::per_scale::apply_schema_quant(&schema, &mut refs).unwrap_err();
    assert!(err.to_string().contains("name the tensors"), "{err}");

    let names = child_names();
    let mut tensors: Vec<TensorDyn> = shapes
        .iter()
        .zip(&names)
        .rev()
        .map(|(s, n)| fresh(Some(n), s))
        .collect();
    let mut refs: Vec<&mut TensorDyn> = tensors.iter_mut().collect();
    edgefirst_decoder::per_scale::apply_schema_quant(&schema, &mut refs).unwrap();
    for t in &tensors {
        let TensorDyn::I8(t) = t else { unreachable!() };
        let q = t.quantization().unwrap().expect("quantization attached");
        let expected = if t.name().starts_with("boxes") {
            BOXES.quant
        } else {
            (1.0 / 255.0, -128)
        };
        assert_eq!(*q, TQ::per_tensor(expected.0, expected.1), "{}", t.name());
    }
}

/// Builds `v` as a schema and returns the decoder build error.
fn build_error(v: Value) -> edgefirst_decoder::DecoderError {
    let schema: SchemaV2 = serde_json::from_value(v).unwrap();
    DecoderBuilder::default()
        .with_schema(schema)
        .build()
        .unwrap_err()
}

/// An NC1HWC2 output on a role the per-scale decoder does not read is not
/// supported, even beside a per-scale head.
#[test]
fn nc1hwc2_beside_a_split_head_on_another_role_is_not_supported() {
    let mut v = serde_json::to_value(schema(640, 640, 80, false, true)).unwrap();
    v["outputs"].as_array_mut().unwrap().push(json!({
        "name": "segmentation", "type": "segmentation", "decoder": "modelpack",
        "shape": [1, 2, 160, 160, 16],
        "dshape": [{"batch": 1}, {"num_classes": 21}, {"height": 160}, {"width": 160}],
        "layout": "nc1hwc2", "dtype": "int8",
        "quantization": {"scale": 0.1, "zero_point": 0, "dtype": "int8"}
    }));
    let err = build_error(v);
    assert!(
        matches!(err, edgefirst_decoder::DecoderError::NotSupported(_)),
        "{err:?}"
    );
}

/// Score children of one head declare one class count.
#[test]
fn nc1hwc2_score_children_with_different_class_counts_are_rejected() {
    let mut v = serde_json::to_value(schema(640, 640, 80, false, true)).unwrap();
    v["outputs"][1]["outputs"][2]["dshape"][1] = json!({"num_classes": 79});
    let msg = build_error(v).to_string();
    assert!(
        msg.contains("scores_stride_32") && msg.contains("79"),
        "{msg}"
    );
}

/// Per-channel quantization cannot describe an NC1HWC2 tensor.
#[test]
fn nc1hwc2_per_channel_quantization_is_not_supported() {
    let mut v = serde_json::to_value(schema(640, 640, 80, false, true)).unwrap();
    v["outputs"][0]["outputs"][0]["quantization"] = json!({
        "scale": vec![0.1; 64], "zero_point": vec![0; 64], "axis": 1, "dtype": "int8"
    });
    let err = build_error(v);
    assert!(
        matches!(err, edgefirst_decoder::DecoderError::NotSupported(_)),
        "{err:?}"
    );
}

/// NC1HWC2 outputs are decoded one frame at a time.
#[test]
fn nc1hwc2_batch_above_one_is_not_supported() {
    let mut v = serde_json::to_value(schema(640, 640, 80, false, true)).unwrap();
    v["outputs"][0]["outputs"][0]["shape"][0] = json!(2);
    v["outputs"][0]["outputs"][0]["dshape"][0] = json!({"batch": 2});
    let err = build_error(v);
    assert!(
        matches!(err, edgefirst_decoder::DecoderError::NotSupported(_)),
        "{err:?}"
    );
}
