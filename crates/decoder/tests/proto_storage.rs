// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `Decoder::decode_proto` returns prototype tensors that own their contents, reuses the
//! buffer of a dropped one, and frees the buffers it holds on `release_buffers`.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use edgefirst_decoder::{
    configs::{self, DecoderType, DimName, QuantTuple},
    ConfigOutput, Decoder, DecoderBuilder, DetectBox, ProtoData,
};
use edgefirst_tensor::{CpuAccess, Tensor, TensorDyn, TensorRecycler};
use half::f16;

const NC: usize = 2;
const NM: usize = 4;
const N: usize = 32;
const FEAT: usize = 4 + NC + NM;
const SIDE: usize = 8;
const QUANT: (f32, i32) = (0.005, -128);

/// The element types the model outputs are built in.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    I8,
    U8,
    F32,
    F16,
}

/// Whether this build's recycler keeps the buffers of dropped tensors.
fn recycles() -> bool {
    let recycler = TensorRecycler::new();
    drop(recycler.tensor_from_slice(&[1u8; 64], &[64]));
    recycler.kept_buffers() == 1
}

fn decoder(kind: Kind, planar: bool) -> Decoder {
    let quantization = match kind {
        Kind::I8 => Some(QuantTuple(QUANT.0, QUANT.1)),
        Kind::U8 => Some(QuantTuple(QUANT.0, 0)),
        Kind::F32 | Kind::F16 => None,
    };
    let (shape, dshape) = if planar {
        (
            vec![1, NM, SIDE, SIDE],
            vec![
                (DimName::Batch, 1),
                (DimName::NumProtos, NM),
                (DimName::Height, SIDE),
                (DimName::Width, SIDE),
            ],
        )
    } else {
        (vec![1, SIDE, SIDE, NM], vec![])
    };
    DecoderBuilder::default()
        .with_score_threshold(0.5)
        .with_iou_threshold(0.5)
        .with_nms(Some(configs::Nms::ClassAgnostic))
        .add_output(ConfigOutput::Detection(configs::Detection {
            decoder: DecoderType::Ultralytics,
            quantization,
            shape: vec![1, FEAT, N],
            dshape: vec![],
            anchors: None,
            normalized: Some(true),
        }))
        .add_output(ConfigOutput::Protos(configs::Protos {
            decoder: DecoderType::Ultralytics,
            quantization,
            shape,
            dshape,
        }))
        .build()
        .expect("decoder must build")
}

/// `values` as a tensor of `kind`, quantized for the integer kinds.
fn tensor(kind: Kind, values: &[f32], shape: &[usize]) -> TensorDyn {
    match kind {
        Kind::I8 => {
            let raw: Vec<i8> = values
                .iter()
                .map(|v| ((v / QUANT.0).round() as i32 + QUANT.1).clamp(-128, 127) as i8)
                .collect();
            TensorDyn::I8(Tensor::<i8>::from_slice(&raw, shape).unwrap())
        }
        Kind::U8 => {
            let raw: Vec<u8> = values
                .iter()
                .map(|v| (v / QUANT.0).round().clamp(0.0, 255.0) as u8)
                .collect();
            TensorDyn::U8(Tensor::<u8>::from_slice(&raw, shape).unwrap())
        }
        Kind::F32 => TensorDyn::F32(Tensor::<f32>::from_slice(values, shape).unwrap()),
        Kind::F16 => {
            let half: Vec<f16> = values.iter().map(|&v| f16::from_f32(v)).collect();
            TensorDyn::F16(Tensor::<f16>::from_slice(&half, shape).unwrap())
        }
    }
}

/// A `[1, FEAT, N]` head with one box above the threshold when `detection` is set.
fn head(kind: Kind, detection: bool) -> TensorDyn {
    let mut values = vec![0f32; FEAT * N];
    if detection {
        for (row, value) in [(0, 0.5), (1, 0.5), (2, 0.2), (3, 0.2), (4, 0.9), (6, 0.25)] {
            values[row * N + 3] = value;
        }
    }
    tensor(kind, &values, &[1, FEAT, N])
}

/// Prototypes whose values depend on `seed`.
fn protos(kind: Kind, planar: bool, seed: usize) -> TensorDyn {
    let values: Vec<f32> = (0..SIDE * SIDE * NM)
        .map(|k| ((k * 7 + seed * 13) % 97) as f32 * 0.01 + 0.01)
        .collect();
    let shape = if planar {
        [1, NM, SIDE, SIDE]
    } else {
        [1, SIDE, SIDE, NM]
    };
    tensor(kind, &values, &shape)
}

fn bytes(tensor: &TensorDyn) -> Vec<u8> {
    tensor.map_bytes(CpuAccess::Read).unwrap().to_vec()
}

fn address(tensor: &TensorDyn) -> usize {
    tensor.map_bytes(CpuAccess::Read).unwrap().as_ptr() as usize
}

fn decode(decoder: &Decoder, head: &TensorDyn, protos: &TensorDyn) -> (Vec<DetectBox>, ProtoData) {
    let mut boxes = Vec::new();
    let proto = decoder
        .decode_proto(&[head, protos], &mut boxes)
        .expect("decode_proto")
        .expect("proto data");
    (boxes, proto)
}

fn check(kind: Kind, planar: bool) {
    let what = format!("{kind:?} planar {planar}");
    let mut decoder = decoder(kind, planar);
    let head = head(kind, true);
    let inputs = [0, 1, 2, 3].map(|seed| protos(kind, planar, seed));

    let (boxes, first) = decode(&decoder, &head, &inputs[0]);
    assert_eq!(boxes.len(), 1, "{what}");
    assert_eq!(bytes(&first.protos), bytes(&inputs[0]), "{what}");

    let (_, second) = decode(&decoder, &head, &inputs[1]);
    assert_eq!(bytes(&second.protos), bytes(&inputs[1]), "{what}");
    assert_eq!(bytes(&first.protos), bytes(&inputs[0]), "{what}");
    assert_ne!(address(&first.protos), address(&second.protos), "{what}");

    let held = address(&first.protos);
    drop(first);
    let (_, third) = decode(&decoder, &head, &inputs[2]);
    assert_eq!(bytes(&third.protos), bytes(&inputs[2]), "{what}");
    assert_eq!(bytes(&second.protos), bytes(&inputs[1]), "{what}");
    if recycles() {
        assert_eq!(address(&third.protos), held, "{what}");
    }

    drop(third);
    decoder.release_buffers();
    assert_eq!(bytes(&second.protos), bytes(&inputs[1]), "{what}");
    let (_, fourth) = decode(&decoder, &head, &inputs[3]);
    assert_eq!(bytes(&fourth.protos), bytes(&inputs[3]), "{what}");

    drop(decoder);
    assert_eq!(bytes(&second.protos), bytes(&inputs[1]), "{what}");
    assert_eq!(bytes(&fourth.protos), bytes(&inputs[3]), "{what}");
}

#[test]
fn int8_channel_last_prototypes_are_owned_and_their_buffers_reused() {
    check(Kind::I8, false);
}

#[test]
fn int8_channel_first_prototypes_are_owned_and_their_buffers_reused() {
    check(Kind::I8, true);
}

#[test]
fn f32_prototypes_are_owned_and_their_buffers_reused() {
    check(Kind::F32, false);
}

#[test]
fn f16_prototypes_are_owned_and_their_buffers_reused() {
    check(Kind::F16, false);
}

#[test]
fn a_frame_without_detections_gets_zeroed_prototypes_in_a_reused_buffer() {
    let decoder = decoder(Kind::I8, false);
    let filled = protos(Kind::I8, false, 5);
    let (_, first) = decode(&decoder, &head(Kind::I8, true), &filled);
    let held = address(&first.protos);
    drop(first);
    let (boxes, empty) = decode(&decoder, &head(Kind::I8, false), &filled);
    assert!(boxes.is_empty());
    assert_eq!(empty.protos.shape(), &[SIDE, SIDE, NM]);
    assert!(bytes(&empty.protos).iter().all(|&b| b == 0));
    if recycles() {
        assert_eq!(address(&empty.protos), held);
    }
}

#[test]
fn a_frame_without_detections_gets_zeroed_f32_prototypes_for_dequantized_types() {
    let decoder = decoder(Kind::U8, false);
    let filled = protos(Kind::U8, false, 9);
    let (boxes, with_boxes) = decode(&decoder, &head(Kind::U8, true), &filled);
    assert_eq!(boxes.len(), 1);
    assert!(matches!(with_boxes.protos, TensorDyn::F32(_)));
    assert!(bytes(&with_boxes.protos).iter().any(|&b| b != 0));

    let (boxes, first) = decode(&decoder, &head(Kind::U8, false), &filled);
    assert!(boxes.is_empty());
    assert!(matches!(first.protos, TensorDyn::F32(_)));
    assert_eq!(first.protos.shape(), &[SIDE, SIDE, NM]);
    assert!(bytes(&first.protos).iter().all(|&b| b == 0));
    let held = address(&first.protos);
    first
        .protos
        .map_bytes(CpuAccess::ReadWrite)
        .unwrap()
        .fill(0xa5);
    drop(first);

    let (_, second) = decode(&decoder, &head(Kind::U8, false), &filled);
    assert_eq!(second.protos.shape(), &[SIDE, SIDE, NM]);
    assert!(bytes(&second.protos).iter().all(|&b| b == 0));
    if recycles() {
        assert_eq!(address(&second.protos), held);
    }
}

/// A float frame without detections gets a copy of its prototypes, in a reused buffer.
fn check_float_frame_without_detections(kind: Kind) {
    let decoder = decoder(kind, false);
    let inputs = [5, 6].map(|seed| protos(kind, false, seed));
    let (boxes, first) = decode(&decoder, &head(kind, true), &inputs[0]);
    assert_eq!(boxes.len(), 1, "{kind:?}");
    let held = address(&first.protos);
    drop(first);

    let (boxes, empty) = decode(&decoder, &head(kind, false), &inputs[1]);
    assert!(boxes.is_empty(), "{kind:?}");
    assert_eq!(empty.protos.shape(), &[SIDE, SIDE, NM], "{kind:?}");
    assert_eq!(empty.mask_coefficients.shape(), &[0, NM], "{kind:?}");
    assert_eq!(bytes(&empty.protos), bytes(&inputs[1]), "{kind:?}");
    if recycles() {
        assert_eq!(address(&empty.protos), held, "{kind:?}");
    }
}

#[test]
fn an_f32_frame_without_detections_gets_its_prototypes_in_a_reused_buffer() {
    check_float_frame_without_detections(Kind::F32);
}

#[test]
fn an_f16_frame_without_detections_gets_its_prototypes_in_a_reused_buffer() {
    check_float_frame_without_detections(Kind::F16);
}
