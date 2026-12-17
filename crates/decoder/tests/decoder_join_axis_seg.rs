// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Segmentation outputs whose physical children are joined along
//! `join_axis`.
//!
//! A flat Ultralytics segmentation output `[1, 4 + NC + NP, N]` is split along
//! its anchor axis into children of `N_i` anchors, beside an unsplit `protos`
//! output. Decoding the children, into masks or into proto data, must give
//! what the flat output holding the same values gives.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_decoder::{
    schema::SchemaV2, Decoder, DecoderBuilder, DetectBox, ProtoData, Segmentation,
};
use edgefirst_tensor::{DType, Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait};
use half::f16;

const NC: usize = 3;
const NP: usize = 4;
const FEAT: usize = 4 + NC + NP;
const SPLITS: [usize; 3] = [64, 16, 4];
const N: usize = 84;
const PH: usize = 16;
const PW: usize = 16;
const IMG: usize = 640;

/// Per-tensor int8 quantization of each child: `(scale, zero_point)`.
const QUANT: [(f32, i32); 3] = [(1.0 / 150.0, -20), (1.0 / 140.0, -15), (1.0 / 160.0, -25)];
const PROTOS_QUANT: (f32, i32) = (1.0 / 250.0, 0);

fn data_json(dtype: &str, quant: Option<(f32, i32)>) -> String {
    match quant {
        Some((scale, zp)) => format!(
            r#""dtype": "{dtype}", "quantization": {{"scale": {scale}, "zero_point": {zp}, "dtype": "{dtype}"}}"#
        ),
        None => format!(r#""dtype": "{dtype}""#),
    }
}

fn dshape(n: usize) -> String {
    format!(r#"[{{"batch": 1}}, {{"num_features": {FEAT}}}, {{"num_boxes": {n}}}]"#)
}

/// The schema of `output0`, joined from children with `child_quant` each
/// when `joined`, else flat with `child_quant[0]`, beside a `protos` output.
fn schema(joined: bool, dtype: &str, child_quant: [Option<(f32, i32)>; 3]) -> String {
    let output0 = if joined {
        let children: Vec<String> = SPLITS
            .iter()
            .zip(child_quant)
            .enumerate()
            .map(|(i, (&n, q))| {
                format!(
                    r#"{{"name": "output_part_{i}", "type": "detection",
                        "shape": [1, {FEAT}, {n}], "dshape": {}, {}}}"#,
                    dshape(n),
                    data_json(dtype, q)
                )
            })
            .collect();
        format!(r#""join_axis": 2, "outputs": [{}]"#, children.join(","))
    } else {
        data_json(dtype, child_quant[0])
    };
    let protos_quant = child_quant[0].map(|_| PROTOS_QUANT);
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
            "outputs": [
                {{
                    "name": "output0", "type": "detection",
                    "shape": [1, {FEAT}, {N}], "dshape": {},
                    "decoder": "ultralytics", "encoding": "direct", "normalized": true,
                    "score_format": "per_class", {output0}
                }},
                {{
                    "name": "protos", "type": "protos",
                    "shape": [1, {NP}, {PH}, {PW}],
                    "dshape": [{{"batch": 1}}, {{"num_protos": {NP}}}, {{"height": {PH}}}, {{"width": {PW}}}],
                    {}
                }}
            ]
        }}"#,
        dshape(N),
        data_json(dtype, protos_quant)
    )
}

/// The flat output: one strong detection near the start of each child, of a
/// different class and position, a weaker overlapping box, and mask
/// coefficients on every anchor.
fn flat_values() -> Vec<f32> {
    let mut v = vec![0.0f32; FEAT * N];
    let mut start = 0;
    for (i, &n) in SPLITS.iter().enumerate() {
        for k in 0..2 {
            let a = start + 1 + k;
            let fi = i as f32;
            v[a] = 0.2 + 0.25 * fi + 0.01 * k as f32;
            v[N + a] = 0.3 + 0.2 * fi;
            v[2 * N + a] = 0.1;
            v[3 * N + a] = 0.15;
            v[(4 + i) * N + a] = if k == 0 { 0.9 - 0.05 * fi } else { 0.6 };
        }
        start += n;
    }
    for a in 0..N {
        for j in 0..NP {
            v[(4 + NC + j) * N + a] = ((a * 3 + j * 5) % 9) as f32 * 0.1 - 0.4;
        }
    }
    v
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

/// Joins per-child row-major blocks back into the flat `[FEAT, N]` layout.
fn join_values<T: Copy + Default>(parts: &[Vec<T>]) -> Vec<T> {
    let mut flat = vec![T::default(); FEAT * N];
    let mut start = 0;
    for (part, &n) in parts.iter().zip(&SPLITS) {
        for row in 0..FEAT {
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

fn children<T>(parts: &[Vec<T>], make: fn(&[usize], &[T]) -> TensorDyn) -> Vec<TensorDyn> {
    parts
        .iter()
        .zip(SPLITS)
        .map(|(p, n)| make(&[1, FEAT, n], p))
        .collect()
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

/// Asserts equal labels, and scores and box corners within `1e-6`.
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

/// The mask coefficients of `proto` as f32, dequantized with `quant` when
/// they are i8.
fn coefficients(proto: &ProtoData, quant: (f32, i32)) -> Vec<f32> {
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
        DType::I8 => dequantize(c.as_typed::<i8>().unwrap().map().unwrap().as_slice(), quant),
        other => panic!("coefficients of {other:?}"),
    }
}

fn assert_same_protos(joined: &ProtoData, flat: &ProtoData) {
    assert_eq!(joined.layout, flat.layout);
    assert_eq!(joined.protos.dtype(), flat.protos.dtype());
    assert_eq!(joined.protos.shape(), flat.protos.shape());
}

#[test]
fn f32_children_decode_like_the_flat_output() {
    let values = flat_values();
    let protos = || f32_tensor(&[1, NP, PH, PW], &proto_values());
    let mut joined_inputs = children(&split_values(&values), f32_tensor);
    joined_inputs.push(protos());
    let flat_inputs = [f32_tensor(&[1, FEAT, N], &values), protos()];
    let (joined_schema, flat_schema) = (
        schema(true, "float32", [None; 3]),
        schema(false, "float32", [None; 3]),
    );

    let (jb, jm) = decode(&joined_schema, &joined_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 0);

    let (jb, jp) = decode_proto(&joined_schema, &joined_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_eq!(jp.mask_coefficients.dtype(), DType::F32);
    assert_eq!(coefficients(&jp, (1.0, 0)), coefficients(&fp, (1.0, 0)));
    assert_same_protos(&jp, &fp);
}

#[test]
fn f16_children_decode_like_the_flat_output() {
    let to_f16 = |v: &[f32]| v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>();
    let values = flat_values();
    let protos = || f16_tensor(&[1, NP, PH, PW], &to_f16(&proto_values()));
    let parts: Vec<Vec<f16>> = split_values(&values).iter().map(|p| to_f16(p)).collect();
    let mut joined_inputs = children(&parts, f16_tensor);
    joined_inputs.push(protos());
    let flat_inputs = [f16_tensor(&[1, FEAT, N], &join_values(&parts)), protos()];
    let (joined_schema, flat_schema) = (
        schema(true, "float16", [None; 3]),
        schema(false, "float16", [None; 3]),
    );

    let (jb, jm) = decode(&joined_schema, &joined_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 0);

    let (jb, jp) = decode_proto(&joined_schema, &joined_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_eq!(jp.mask_coefficients.dtype(), DType::F16);
    assert_eq!(coefficients(&jp, (1.0, 0)), coefficients(&fp, (1.0, 0)));
    assert_same_protos(&jp, &fp);
}

#[test]
fn int8_children_of_one_quantization_decode_like_the_flat_output() {
    let q = QUANT[0];
    let parts: Vec<Vec<i8>> = split_values(&flat_values())
        .iter()
        .map(|p| quantize(p, q))
        .collect();
    let protos = || i8_tensor(&[1, NP, PH, PW], &quantize(&proto_values(), PROTOS_QUANT));
    let mut joined_inputs = children(&parts, i8_tensor);
    joined_inputs.push(protos());
    let flat_inputs = [i8_tensor(&[1, FEAT, N], &join_values(&parts)), protos()];
    let (joined_schema, flat_schema) = (
        schema(true, "int8", [Some(q); 3]),
        schema(false, "int8", [Some(q); 3]),
    );

    let (jb, jm) = decode(&joined_schema, &joined_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 0);

    let (jb, jp) = decode_proto(&joined_schema, &joined_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_eq!(jp.mask_coefficients.dtype(), DType::F32);
    for (a, b) in coefficients(&jp, q).iter().zip(coefficients(&fp, q)) {
        assert!((a - b).abs() <= 1e-6, "{a} {b}");
    }
    assert_same_protos(&jp, &fp);
}

#[test]
fn int8_children_of_their_own_quantization_decode_like_their_dequantized_values() {
    let quantized: Vec<Vec<i8>> = split_values(&flat_values())
        .iter()
        .zip(QUANT)
        .map(|(p, q)| quantize(p, q))
        .collect();
    let dequantized: Vec<Vec<f32>> = quantized
        .iter()
        .zip(QUANT)
        .map(|(p, q)| dequantize(p, q))
        .collect();
    let protos_q = quantize(&proto_values(), PROTOS_QUANT);
    let mut joined_inputs = children(&quantized, i8_tensor);
    joined_inputs.push(i8_tensor(&[1, NP, PH, PW], &protos_q));
    let flat_inputs = [
        f32_tensor(&[1, FEAT, N], &join_values(&dequantized)),
        f32_tensor(&[1, NP, PH, PW], &dequantize(&protos_q, PROTOS_QUANT)),
    ];
    let joined_schema = schema(true, "int8", QUANT.map(Some));
    let flat_schema = schema(false, "float32", [None; 3]);

    let (jb, jm) = decode(&joined_schema, &joined_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    assert_same_masks(&jm, &fm, 1);

    let (jb, jp) = decode_proto(&joined_schema, &joined_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&jb, &fb);
    for (a, b) in coefficients(&jp, (1.0, 0))
        .iter()
        .zip(coefficients(&fp, (1.0, 0)))
    {
        assert!((a - b).abs() <= 1e-6, "{a} {b}");
    }
    assert_eq!(jp.protos.dtype(), DType::I8);
}

#[cfg(feature = "tracker")]
#[test]
fn tracked_decode_keeps_each_mask_with_its_box() {
    use edgefirst_tracker::ByteTrackBuilder;

    let schema_json = schema(true, "float32", [None; 3]);
    let decoder = decoder(&schema_json);
    let frame = |values: &[f32]| {
        let mut inputs = children(&split_values(values), f32_tensor);
        inputs.push(f32_tensor(&[1, NP, PH, PW], &proto_values()));
        inputs
    };
    let first = frame(&flat_values());
    let mut second_values = flat_values();
    for k in 0..2 {
        second_values[4 * N + 1 + k] = 0.0;
    }
    let second = frame(&second_values);

    let (expected_boxes, expected_masks) = decode(&schema_json, &second);
    assert_eq!(expected_boxes.len(), 2);
    let expected_mask = |label: usize| {
        let i = expected_boxes
            .iter()
            .position(|b| b.label == label)
            .unwrap();
        &expected_masks[i]
    };

    let mut tracker = ByteTrackBuilder::new().build();
    let (mut boxes, mut masks, mut tracks) = (Vec::new(), Vec::new(), Vec::new());
    for (t, inputs) in [&first, &second].into_iter().enumerate() {
        let refs: Vec<&TensorDyn> = inputs.iter().collect();
        decoder
            .decode_tracked(
                &mut tracker,
                t as u64,
                &refs,
                &mut boxes,
                &mut masks,
                &mut tracks,
            )
            .expect("decode_tracked");
    }
    assert_eq!(boxes.len(), 3, "{boxes:?}");
    assert_eq!(masks.len(), 2);
    assert_eq!(boxes[2].label, 0);
    for (b, m) in boxes.iter().zip(&masks) {
        assert_same_masks(
            std::slice::from_ref(m),
            std::slice::from_ref(expected_mask(b.label)),
            0,
        );
    }

    let (expected_boxes, expected_proto) = decode_proto(&schema_json, &second);
    let expected_rows = coefficients(&expected_proto, (1.0, 0));
    let expected_row = |label: usize| {
        let i = expected_boxes
            .iter()
            .position(|b| b.label == label)
            .unwrap();
        expected_rows[i * NP..(i + 1) * NP].to_vec()
    };
    let mut tracker = ByteTrackBuilder::new().build();
    let (mut boxes, mut tracks) = (Vec::new(), Vec::new());
    let mut proto = None;
    for (t, inputs) in [&first, &second].into_iter().enumerate() {
        let refs: Vec<&TensorDyn> = inputs.iter().collect();
        proto = decoder
            .decode_proto_tracked(&mut tracker, t as u64, &refs, &mut boxes, &mut tracks)
            .expect("decode_proto_tracked");
    }
    let proto = proto.expect("proto data");
    assert_eq!(boxes.len(), 3, "{boxes:?}");
    assert_eq!(proto.mask_coefficients.shape(), &[2, NP]);
    assert_eq!(boxes[2].label, 0);
    let rows = coefficients(&proto, (1.0, 0));
    for (i, b) in boxes.iter().take(2).enumerate() {
        assert_eq!(rows[i * NP..(i + 1) * NP], expected_row(b.label));
    }
}

#[test]
fn padded_protos_decode_like_the_unpadded_protos() {
    let values = flat_values();
    let flat_schema = schema(false, "float32", [None; 3]);
    let padded_schema = schema(true, "float32", [None; 3])
        .replace(
            &format!(r#""shape": [1, {NP}, {PH}, {PW}]"#),
            &format!(r#""shape": [1, {NP}, {PH}, {PW}, 1]"#),
        )
        .replace(
            &format!(r#"{{"width": {PW}}}]"#),
            &format!(r#"{{"width": {PW}}}, {{"padding": 1}}]"#),
        );
    assert!(padded_schema.contains(r#"{"padding": 1}"#));
    let mut padded_inputs = children(&split_values(&values), f32_tensor);
    padded_inputs.push(f32_tensor(&[1, NP, PH, PW, 1], &proto_values()));
    let flat_inputs = [
        f32_tensor(&[1, FEAT, N], &values),
        f32_tensor(&[1, NP, PH, PW], &proto_values()),
    ];

    let (pb, pm) = decode(&padded_schema, &padded_inputs);
    let (fb, fm) = decode(&flat_schema, &flat_inputs);
    assert_same_boxes(&pb, &fb);
    assert_same_masks(&pm, &fm, 0);

    let (pb, pp) = decode_proto(&padded_schema, &padded_inputs);
    let (fb, fp) = decode_proto(&flat_schema, &flat_inputs);
    assert_same_boxes(&pb, &fb);
    assert_eq!(coefficients(&pp, (1.0, 0)), coefficients(&fp, (1.0, 0)));
}
