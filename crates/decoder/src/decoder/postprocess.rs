// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use ndarray::{s, Array3, ArrayView2, ArrayView3, ArrayViewD};
use ndarray_stats::QuantileExt;
use num_traits::{AsPrimitive, Float};

use super::configs::{self};
use super::merge::{JoinedInputs, SplitJoinedInputs};
use super::{tensor_bridge, ArrayViewDQuantized, Decoder};
use crate::alloc::TryCollectOrdered;
use crate::{
    alloc, dequantize_ndarray_on,
    instance_mask::{dequant_array, Isa},
    modelpack::{
        decode_modelpack_det, decode_modelpack_float, decode_modelpack_split_float,
        impl_modelpack_split_boxes, ModelPackDetectionConfig,
    },
    neon_dispatch::{seg_normalize_array, seg_to_u8_array, SplitDecode},
    yolo::FloatProtoElem,
    yolo::{
        decode_segdet_f32_on, decode_segdet_quant_on, decode_yolo_det, decode_yolo_det_float,
        decode_yolo_split_det_float, decode_yolo_split_det_quant, impl_yolo_segdet_float,
        impl_yolo_segdet_quant, impl_yolo_split_segdet_quant_get_boxes,
        impl_yolo_split_segdet_quant_process_masks, map_by_part, maybe_normalize_boxes_in_place,
        nms_and_cap, postprocess_yolo_seg, push_masks, quant_protos_tensor,
        yolo_part_candidates_float, yolo_part_candidates_quant, yolo_split_part_candidates_float,
        yolo_split_part_candidates_quant,
    },
    DecoderError, DetectBox, ProtoData, ProtoLayout, Quantization, Segmentation, XYWH,
};
use rayon::prelude::*;

/// The model-level settings of a joined decode.
#[derive(Clone, Copy)]
struct Joined<'c> {
    isa: Isa,
    boxes: &'c configs::Detection,
    protos: Option<&'c configs::Protos>,
    multi_label: bool,
}

/// The model-level settings of a decode of `boxes`, `scores` and
/// `mask_coefs` outputs each joined along its anchor axis.
#[derive(Clone, Copy)]
pub(super) struct SplitJoined<'c> {
    pub(super) boxes: &'c configs::Boxes,
    pub(super) scores: &'c configs::Scores,
    pub(super) masks: Option<(&'c configs::MaskCoefficients, &'c configs::Protos)>,
    pub(super) multi_label: bool,
}

/// The quantization of each part of each role of a [`SplitJoined`] decode;
/// `masks` is empty without mask coefficients.
struct SplitQuants {
    boxes: Vec<Quantization>,
    scores: Vec<Quantization>,
    masks: Vec<Quantization>,
}

/// Each part's first anchor in the joined output, for parts of `sizes`
/// anchors.
fn part_offsets(sizes: impl Iterator<Item = usize>) -> Result<Vec<usize>, DecoderError> {
    let mut offset = 0;
    alloc::try_collect(sizes.map(|n| {
        let first = offset;
        offset += n;
        first
    }))
}

macro_rules! dequant_3d {
    ($tensor:expr, $config:expr, $quant:expr) => {{
        with_quantized!($tensor, t, {
            let t = Self::swap_axes_if_needed(t, $config.into())?;
            let t = t.slice(s![0, .., ..]);
            dequant_array(t, $quant, Isa::current()?)?
        })
    }};
}
macro_rules! dequant_4d {
    ($tensor:expr, $config:expr, $quant:expr) => {{
        with_quantized!($tensor, t, {
            let t = Self::swap_axes_if_needed(t, $config.into())?;
            let t = t.slice(s![0, .., .., ..]);
            dequant_array(t, $quant, Isa::current()?)?
        })
    }};
}

impl Decoder {
    /// Returns the indices in `outputs` of the boxes and scores tensors.
    pub(super) fn decode_modelpack_det_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<[usize; 2], DecoderError> {
        let (boxes_tensor, boxes_index) =
            Self::find_outputs_with_shape_quantized(&boxes.shape, outputs, &[])?;
        let (scores_tensor, scores_index) =
            Self::find_outputs_with_shape_quantized(&scores.shape, outputs, &[boxes_index])?;
        let quant_boxes = boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        with_quantized!(boxes_tensor, b, {
            with_quantized!(scores_tensor, s, {
                let boxes_tensor = Self::swap_axes_if_needed(b, boxes.into())?;
                let boxes_tensor = boxes_tensor.slice(s![0, .., 0, ..]);

                let scores_tensor = Self::swap_axes_if_needed(s, scores.into())?;
                let scores_tensor = scores_tensor.slice(s![0, .., ..]);
                decode_modelpack_det(
                    (boxes_tensor, quant_boxes),
                    (scores_tensor, quant_scores),
                    self.score_threshold,
                    self.iou_threshold,
                    self.nms,
                    self.pre_nms_top_k_for(multi_label),
                    self.max_det,
                    multi_label,
                    output_boxes,
                )?;
            });
        });

        Ok([boxes_index, scores_index])
    }

    /// `skip` holds the indices in `outputs` of the tensors the model's
    /// detection outputs were decoded from.
    pub(super) fn decode_modelpack_seg_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        segmentation: &configs::Segmentation,
        skip: &[usize],
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError> {
        let (seg, _) = Self::find_outputs_with_shape_quantized(&segmentation.shape, outputs, skip)?;
        let isa = Isa::current()?;

        macro_rules! modelpack_seg {
            ($seg:expr, $body:expr) => {{
                let seg = Self::swap_axes_if_needed($seg, segmentation.into())?;
                let seg = seg.slice(s![0, .., .., ..]);
                match seg_to_u8_array(isa, &seg)? {
                    Some(seg) => seg,
                    None => alloc::mapv(&seg, $body)?,
                }
            }};
        }
        use ArrayViewDQuantized::*;
        let seg = match seg {
            UInt8(s) => {
                modelpack_seg!(s, |x| x)
            }
            Int8(s) => {
                modelpack_seg!(s, |x| (x as i16 + 128) as u8)
            }
            UInt16(s) => {
                modelpack_seg!(s, |x| (x >> 8) as u8)
            }
            Int16(s) => {
                modelpack_seg!(s, |x| ((x as i32 + 32768) >> 8) as u8)
            }
            UInt32(s) => {
                modelpack_seg!(s, |x| (x >> 24) as u8)
            }
            Int32(s) => {
                modelpack_seg!(s, |x| ((x as i64 + 2147483648) >> 24) as u8)
            }
        };

        let segmentation = crate::mask_to_tensor(seg.view())?;
        alloc::try_push(
            output_masks,
            Segmentation {
                xmin: 0.0,
                ymin: 0.0,
                xmax: 1.0,
                ymax: 1.0,
                segmentation,
            },
        )?;
        Ok(())
    }

    /// Returns the indices in `outputs` of the detection heads' tensors.
    pub(super) fn decode_modelpack_det_split_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        detection: &[configs::Detection],
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<Vec<usize>, DecoderError> {
        let new_detection =
            alloc::try_collect_results(detection.iter().map(|x| match &x.anchors {
                None => Err(DecoderError::InvalidConfig(
                    "ModelPack Split Detection missing anchors".to_string(),
                )),
                Some(a) => Ok(ModelPackDetectionConfig {
                    anchors: alloc::try_to_vec(a)?,
                    quantization: None,
                }),
            }))?;
        let (new_outputs, indices) = Self::match_outputs_to_detect_quantized(detection, outputs)?;
        let isa = Isa::current()?;

        let layers: Vec<_> =
            alloc::try_collect_results(new_outputs.iter().zip(detection).map(|(t, d)| {
                let anchors = d.anchors.as_ref().map_or(0, Vec::len);
                with_quantized!(t, t, {
                    let t = Self::swap_axes_if_needed(t, d.into())?;
                    Ok((t.slice(s![0, .., .., ..]).dim(), anchors))
                })
            }))?;
        if let Some(mut split) = SplitDecode::new(isa, &layers)? {
            let mut decoded = true;
            for (t, d) in new_outputs.iter().zip(detection) {
                let anchors = d.anchors.as_deref().unwrap_or_default();
                // The scale and bias `dequantize_ndarray` applies.
                let dequant = d.quantization.map(|q| {
                    let q = Quantization::from(q);
                    let (zero_point, scale) = (q.zero_point as f32, q.scale);
                    (scale, (zero_point != 0.0).then(|| -zero_point * scale))
                });
                decoded = with_quantized!(t, t, {
                    let t = Self::swap_axes_if_needed(t, d.into())?;
                    split.push(t.slice(s![0, .., .., ..]), anchors, dequant)?
                });
                if !decoded {
                    break;
                }
            }
            if let Some(decoded) = decoded.then(|| split.finish()).flatten() {
                impl_modelpack_split_boxes::<XYWH>(
                    isa,
                    decoded,
                    self.score_threshold,
                    self.iou_threshold,
                    self.nms,
                    self.pre_nms_top_k_for(multi_label),
                    self.max_det,
                    multi_label,
                    output_boxes,
                )?;
                return Ok(indices);
            }
        }

        macro_rules! dequant_output {
            ($det_tensor:expr, $detection:expr) => {{
                let det_tensor = Self::swap_axes_if_needed($det_tensor, $detection.into())?;
                let det_tensor = det_tensor.slice(s![0, .., .., ..]);
                if let Some(q) = $detection.quantization {
                    dequantize_ndarray_on(isa, det_tensor, q.into())
                } else {
                    alloc::mapv(&det_tensor, |x| x as f32)
                }
            }};
        }

        let new_outputs = alloc::try_collect_results(new_outputs.iter().zip(detection).map(
            |(det_tensor, detection)| with_quantized!(det_tensor, d, dequant_output!(d, detection)),
        ))?;

        let new_outputs_view =
            alloc::try_collect(new_outputs.iter().map(|d: &Array3<f32>| d.view()))?;
        decode_modelpack_split_float(
            isa,
            &new_outputs_view,
            &new_detection,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            multi_label,
            output_boxes,
        )?;
        Ok(indices)
    }

    pub(super) fn decode_yolo_det_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Detection,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError> {
        let (boxes_tensor, _) =
            Self::find_outputs_with_shape_quantized(&boxes.shape, outputs, &[])?;
        let quant_boxes = boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        with_quantized!(boxes_tensor, b, {
            let boxes_tensor = Self::swap_axes_if_needed(b, boxes.into())?;
            let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
            decode_yolo_det(
                (boxes_tensor, quant_boxes),
                self.score_threshold,
                self.iou_threshold,
                self.nms,
                self.pre_nms_top_k_for(multi_label),
                self.max_det,
                multi_label,
                output_boxes,
            )?;
        });

        Ok(())
    }

    /// Decodes a YOLO detection or segmentation output joined along its
    /// anchor axis, reading each part in place, integer parts with their own
    /// quantization; NMS runs once over the candidates of every part.
    ///
    /// With `protos`, the survivors' masks go to `output_masks` when it is
    /// given and to the returned [`ProtoData`] otherwise. Without `protos`,
    /// `output_masks` is cleared and nothing is returned.
    ///
    /// # Errors
    /// Returns [`DecoderError::Internal`] when `protos` and `inputs.protos`
    /// disagree, and the errors of candidate decoding, NMS and mask decoding.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_joined(
        &self,
        inputs: &JoinedInputs<'_>,
        boxes: &configs::Detection,
        protos: Option<&configs::Protos>,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError> {
        let _span = tracing::trace_span!("decoder.decode.yolo_joined", parts = inputs.parts.len())
            .entered();
        if protos.is_some() != inputs.protos.is_some() {
            return Err(DecoderError::Internal(
                "joined protos binding disagrees with the model".into(),
            ));
        }
        let mut tensors = alloc::try_vec_with_capacity(inputs.parts.len() + 1)?;
        alloc::try_extend(&mut tensors, inputs.parts.iter().map(|(t, _)| *t))?;
        alloc::try_extend(&mut tensors, inputs.protos)?;
        let joined = Joined {
            isa: Isa::current()?,
            boxes,
            protos,
            multi_label,
        };
        match &tensor_bridge::map_tensors(&tensors)? {
            tensor_bridge::MappedOutputs::Quantized(maps) => {
                let views = tensor_bridge::quantized_views(maps)?;
                let quants = alloc::try_collect_results(inputs.parts.iter().map(|(_, q)| {
                    q.ok_or_else(|| {
                        DecoderError::Internal("integer joined part without quantization".into())
                    })
                }))?;
                self.decode_yolo_joined_quant(&joined, &views, &quants, output_boxes, output_masks)
            }
            tensor_bridge::MappedOutputs::Float16(maps) => self.decode_yolo_joined_float(
                &joined,
                &tensor_bridge::f16_views(maps)?,
                output_boxes,
                output_masks,
            ),
            tensor_bridge::MappedOutputs::Float32(maps) => self.decode_yolo_joined_float(
                &joined,
                &tensor_bridge::f32_views(maps)?,
                output_boxes,
                output_masks,
            ),
            tensor_bridge::MappedOutputs::Float64(maps) => self.decode_yolo_joined_float(
                &joined,
                &tensor_bridge::f64_views(maps)?,
                output_boxes,
                output_masks,
            ),
        }
    }

    /// [`Self::decode_yolo_joined`] on mapped integer `views`: the parts,
    /// then the protos, if any.
    fn decode_yolo_joined_quant(
        &self,
        joined: &Joined<'_>,
        views: &[ArrayViewDQuantized],
        quants: &[Quantization],
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError> {
        let Joined {
            isa,
            boxes,
            protos,
            multi_label,
        } = *joined;
        let (parts, protos_view) = views.split_at(quants.len());
        let num_protos = match (protos, protos_view.first()) {
            (Some(cfg), Some(view)) => with_quantized!(view, p, {
                Self::swap_axes_if_needed(p, cfg.into())?.dim()[3]
            }),
            _ => 0,
        };

        let mut offsets = alloc::try_vec_with_capacity(parts.len())?;
        let mut offset = 0;
        for view in parts {
            alloc::try_push(&mut offsets, offset)?;
            offset += with_quantized!(view, v, {
                Self::swap_axes_if_needed(v, boxes.into())?.dim()[2]
            });
        }
        let score_threshold = self.score_threshold;
        let found = (0..parts.len())
            .into_par_iter()
            .map(|i| {
                let mut found = Vec::new();
                with_quantized!(&parts[i], v, {
                    let v = Self::swap_axes_if_needed(v, boxes.into())?;
                    yolo_part_candidates_quant(
                        isa,
                        (v.slice(s![0, .., ..]), quants[i]),
                        num_protos,
                        offsets[i],
                        score_threshold,
                        multi_label,
                        &mut found,
                    )?;
                });
                Ok(found)
            })
            .try_collect_ordered()?;
        let candidates = alloc::concat(found)?;
        let mut kept = nms_and_cap(
            isa,
            candidates,
            self.nms,
            self.iou_threshold,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
        )?;
        let (Some(protos), Some(protos_view)) = (protos, protos_view.first()) else {
            return self.finish_joined_detection(kept, output_boxes, output_masks);
        };
        maybe_normalize_boxes_in_place(&mut kept, self.normalized, self.input_dims);
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        if let Some(output_masks) = output_masks {
            let done = map_by_part(kept, &offsets, |part, group| {
                let quant = quants[part];
                with_quantized!(&parts[part], v, {
                    let v = Self::swap_axes_if_needed(v, boxes.into())?;
                    let v = v.slice(s![0, .., ..]);
                    let (_, _, masks) = postprocess_yolo_seg(&v, num_protos);
                    with_quantized!(protos_view, p, {
                        let p = Self::swap_axes_if_needed(p, protos.into())?;
                        let p = p.slice(s![0, .., .., ..]);
                        decode_segdet_quant_on(isa, group, masks, p, quant, quant_protos)
                    })
                })
            })?;
            output_boxes.clear();
            output_masks.clear();
            push_masks(done, output_boxes, output_masks)?;
            return Ok(None);
        }

        let n = kept.len();
        let mut coefficients = alloc::try_vec_with_capacity(alloc::mul(n, num_protos)?)?;
        output_boxes.clear();
        alloc::reserve_output(output_boxes, n)?;
        for (b, anchor) in kept {
            let part = offsets.partition_point(|&o| o <= anchor).saturating_sub(1);
            let quant = quants[part];
            with_quantized!(&parts[part], v, {
                let v = Self::swap_axes_if_needed(v, boxes.into())?;
                let v = v.slice(s![0, .., ..]);
                let (_, _, masks) = postprocess_yolo_seg(&v, num_protos);
                alloc::try_extend(
                    &mut coefficients,
                    masks.row(anchor - offsets[part]).iter().map(|&c| {
                        let c: f32 = c.as_();
                        (c - quant.zero_point as f32) * quant.scale
                    }),
                )?;
            });
            alloc::try_push(output_boxes, b)?;
        }
        let mask_coefficients = f32::slice_into_tensor_dyn(&coefficients, &[n, num_protos])?;
        let (protos_tensor, layout) = with_quantized!(protos_view, p, {
            let p = Self::swap_axes_if_needed(p, protos.into())?;
            quant_protos_tensor(isa, p.slice(s![0, .., .., ..]), quant_protos, n > 0)?
        });
        Ok(Some(ProtoData {
            mask_coefficients,
            protos: protos_tensor,
            layout,
        }))
    }

    /// [`Self::decode_yolo_joined`] on mapped float `views`: the parts, then
    /// the protos, if any.
    fn decode_yolo_joined_float<T>(
        &self,
        joined: &Joined<'_>,
        views: &[ArrayViewD<T>],
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem + 'static,
        f32: AsPrimitive<T>,
    {
        let Joined {
            isa,
            boxes,
            protos,
            multi_label,
        } = *joined;
        let (parts, protos_view) = match protos {
            Some(_) => views.split_at(views.len().saturating_sub(1)),
            None => (views, &[][..]),
        };
        let swapped = alloc::try_collect_results(
            parts
                .iter()
                .map(|v| Self::swap_axes_if_needed(v, boxes.into())),
        )?;
        let parts = alloc::try_collect(swapped.iter().map(|v| v.slice(s![0, .., ..])))?;
        let protos_swapped = match (protos, protos_view.first()) {
            (Some(cfg), Some(view)) => Some(Self::swap_axes_if_needed(view, cfg.into())?),
            _ => None,
        };
        let protos_view: Option<ndarray::ArrayView3<T>> =
            protos_swapped.as_ref().map(|p| p.slice(s![0, .., .., ..]));
        let num_protos = protos_view.as_ref().map_or(0, |p| p.dim().2);

        let mut offsets = alloc::try_vec_with_capacity(parts.len())?;
        let mut offset = 0;
        for part in &parts {
            alloc::try_push(&mut offsets, offset)?;
            offset += part.ncols();
        }
        let score_threshold = self.score_threshold;
        let found = (0..parts.len())
            .into_par_iter()
            .map(|i| {
                let mut found = Vec::new();
                yolo_part_candidates_float(
                    isa,
                    parts[i].view(),
                    num_protos,
                    offsets[i],
                    score_threshold,
                    multi_label,
                    &mut found,
                )?;
                Ok(found)
            })
            .try_collect_ordered()?;
        let candidates = alloc::concat(found)?;
        let kept = nms_and_cap(
            isa,
            candidates,
            self.nms,
            self.iou_threshold,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
        )?;
        let Some(protos_view) = protos_view else {
            return self.finish_joined_detection(kept, output_boxes, output_masks);
        };
        let masks = alloc::try_collect(
            parts
                .iter()
                .map(|part| postprocess_yolo_seg(part, num_protos).2),
        )?;
        self.finish_joined_masks_float(
            isa,
            kept,
            &offsets,
            &masks,
            protos_view,
            output_boxes,
            output_masks,
        )
    }

    /// Writes the survivors of a joined float segmentation decode: each
    /// survivor's coefficients are the row of its part of `masks`,
    /// (num_part_boxes, num_protos) each, at its part-local anchor.
    ///
    /// The masks go to `output_masks` when it is given and to the returned
    /// [`ProtoData`] otherwise.
    #[allow(clippy::too_many_arguments)]
    fn finish_joined_masks_float<T>(
        &self,
        isa: Isa,
        mut kept: Vec<(DetectBox, usize)>,
        offsets: &[usize],
        masks: &[ArrayView2<T>],
        protos_view: ArrayView3<T>,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem + 'static,
        f32: AsPrimitive<T>,
    {
        let num_protos = protos_view.dim().2;
        if masks.iter().any(|m| m.ncols() != num_protos) {
            return Err(DecoderError::InvalidShape(format!(
                "mask coefficients don't match the {num_protos} protos channels"
            )));
        }
        maybe_normalize_boxes_in_place(&mut kept, self.normalized, self.input_dims);

        let n = kept.len();
        let mut coefficients = alloc::try_vec_with_capacity(alloc::mul(n, num_protos)?)?;
        let mut survivors = alloc::try_vec_with_capacity(n)?;
        for (position, (b, anchor)) in kept.into_iter().enumerate() {
            let part = offsets.partition_point(|&o| o <= anchor).saturating_sub(1);
            alloc::try_extend(
                &mut coefficients,
                masks[part].row(anchor - offsets[part]).iter().copied(),
            )?;
            alloc::try_push(&mut survivors, (b, position))?;
        }

        if let Some(output_masks) = output_masks {
            let coefficients = ndarray::ArrayView2::from_shape((n, num_protos), &coefficients)
                .map_err(|e| DecoderError::Internal(format!("coefficient rows: {e}")))?;
            let done = decode_segdet_f32_on(isa, survivors, coefficients, protos_view)?;
            output_boxes.clear();
            output_masks.clear();
            push_masks(done, output_boxes, output_masks)?;
            return Ok(None);
        }

        output_boxes.clear();
        alloc::try_extend(output_boxes, survivors.into_iter().map(|(b, _)| b))?;
        Ok(Some(ProtoData {
            mask_coefficients: T::slice_into_tensor_dyn(&coefficients, &[n, num_protos])?,
            protos: T::arrayview3_into_tensor_dyn(protos_view)?,
            layout: ProtoLayout::Nhwc,
        }))
    }

    /// Decodes YOLO `boxes` and `scores` outputs, and a `mask_coefs` output
    /// if any, each joined along its anchor axis into the same parts,
    /// reading each part in place, integer parts with their own
    /// quantization; NMS runs once over the candidates of every part.
    ///
    /// With mask coefficients, the survivors' masks go to `output_masks`
    /// when it is given and to the returned [`ProtoData`] otherwise.
    /// Without them, `output_masks` is cleared and nothing is returned.
    ///
    /// # Errors
    /// Returns [`DecoderError::Internal`] when `inputs` and `joined`
    /// disagree, [`DecoderError::InvalidShape`] when the mask coefficients
    /// don't match the protos, and the errors of candidate decoding, NMS and
    /// mask decoding.
    pub(super) fn decode_yolo_split_joined(
        &self,
        inputs: &SplitJoinedInputs<'_>,
        joined: &SplitJoined<'_>,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError> {
        let parts = inputs.boxes.len();
        let _span =
            tracing::trace_span!("decoder.decode.yolo_split_joined", parts = parts).entered();
        let mask_parts = if joined.masks.is_some() { parts } else { 0 };
        if inputs.scores.len() != parts
            || inputs.mask_coefs.len() != mask_parts
            || inputs.protos.is_some() != joined.masks.is_some()
        {
            return Err(DecoderError::Internal(
                "joined boxes, scores and mask coefficients binding disagrees with the model"
                    .into(),
            ));
        }
        let roles = [&inputs.boxes, &inputs.scores, &inputs.mask_coefs];
        let mut tensors = alloc::try_vec_with_capacity(2 * parts + mask_parts + 1)?;
        for role in roles {
            alloc::try_extend(&mut tensors, role.iter().map(|(t, _)| *t))?;
        }
        alloc::try_extend(&mut tensors, inputs.protos)?;
        let isa = Isa::current()?;
        match &tensor_bridge::map_tensors(&tensors)? {
            tensor_bridge::MappedOutputs::Quantized(maps) => {
                let views = tensor_bridge::quantized_views(maps)?;
                let quants = |role: &[(_, Option<Quantization>)]| {
                    alloc::try_collect_results(role.iter().map(|(_, q)| {
                        q.ok_or_else(|| {
                            DecoderError::Internal(
                                "integer joined part without quantization".into(),
                            )
                        })
                    }))
                };
                let quants = SplitQuants {
                    boxes: quants(&inputs.boxes)?,
                    scores: quants(&inputs.scores)?,
                    masks: quants(&inputs.mask_coefs)?,
                };
                self.decode_yolo_split_joined_quant(
                    isa,
                    joined,
                    &views,
                    &quants,
                    output_boxes,
                    output_masks,
                )
            }
            tensor_bridge::MappedOutputs::Float16(maps) => self.decode_yolo_split_joined_float(
                isa,
                joined,
                &tensor_bridge::f16_views(maps)?,
                parts,
                output_boxes,
                output_masks,
            ),
            tensor_bridge::MappedOutputs::Float32(maps) => self.decode_yolo_split_joined_float(
                isa,
                joined,
                &tensor_bridge::f32_views(maps)?,
                parts,
                output_boxes,
                output_masks,
            ),
            tensor_bridge::MappedOutputs::Float64(maps) => self.decode_yolo_split_joined_float(
                isa,
                joined,
                &tensor_bridge::f64_views(maps)?,
                parts,
                output_boxes,
                output_masks,
            ),
        }
    }

    /// [`Self::decode_yolo_split_joined`] on mapped integer `views`: the
    /// boxes parts, the scores parts, the mask-coefficient parts, then the
    /// protos, if any.
    fn decode_yolo_split_joined_quant(
        &self,
        isa: Isa,
        joined: &SplitJoined<'_>,
        views: &[ArrayViewDQuantized],
        quants: &SplitQuants,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError> {
        let SplitJoined {
            boxes,
            scores,
            masks,
            multi_label,
        } = *joined;
        let parts = quants.boxes.len();
        let (box_views, rest) = views.split_at(parts);
        let (score_views, rest) = rest.split_at(parts);
        let (mask_views, protos_view) = rest.split_at(quants.masks.len());

        let mut sizes = alloc::try_vec_with_capacity(parts)?;
        for view in box_views {
            alloc::try_push(
                &mut sizes,
                with_quantized!(view, v, {
                    Self::swap_axes_if_needed(v, boxes.into())?.dim()[2]
                }),
            )?;
        }
        let offsets = part_offsets(sizes.into_iter())?;
        let score_threshold = self.score_threshold;
        let found = (0..parts)
            .into_par_iter()
            .map(|i| {
                let mut found = Vec::new();
                with_quantized!(&box_views[i], b, {
                    with_quantized!(&score_views[i], sc, {
                        let b = Self::swap_axes_if_needed(b, boxes.into())?;
                        let sc = Self::swap_axes_if_needed(sc, scores.into())?;
                        yolo_split_part_candidates_quant(
                            isa,
                            (b.slice(s![0, .., ..]).reversed_axes(), quants.boxes[i]),
                            (sc.slice(s![0, .., ..]).reversed_axes(), quants.scores[i]),
                            offsets[i],
                            score_threshold,
                            multi_label,
                            &mut found,
                        )?;
                    })
                });
                Ok(found)
            })
            .try_collect_ordered()?;
        let candidates = alloc::concat(found)?;
        let mut kept = nms_and_cap(
            isa,
            candidates,
            self.nms,
            self.iou_threshold,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
        )?;
        let (Some((mask_coeff, protos)), Some(protos_view)) = (masks, protos_view.first()) else {
            return self.finish_joined_detection(kept, output_boxes, output_masks);
        };
        let num_protos = with_quantized!(protos_view, p, {
            Self::swap_axes_if_needed(p, protos.into())?.dim()[3]
        });
        for view in mask_views {
            let coefficients = with_quantized!(view, m, {
                Self::swap_axes_if_needed(m, mask_coeff.into())?.dim()[1]
            });
            if coefficients != num_protos {
                return Err(DecoderError::InvalidShape(format!(
                    "Mask coefficients count ({coefficients}) doesn't match protos channel count ({num_protos})"
                )));
            }
        }
        maybe_normalize_boxes_in_place(&mut kept, self.normalized, self.input_dims);
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        if let Some(output_masks) = output_masks {
            let done = map_by_part(kept, &offsets, |part, group| {
                with_quantized!(&mask_views[part], m, {
                    with_quantized!(protos_view, p, {
                        let m = Self::swap_axes_if_needed(m, mask_coeff.into())?;
                        let p = Self::swap_axes_if_needed(p, protos.into())?;
                        decode_segdet_quant_on(
                            isa,
                            group,
                            m.slice(s![0, .., ..]).reversed_axes(),
                            p.slice(s![0, .., .., ..]),
                            quants.masks[part],
                            quant_protos,
                        )
                    })
                })
            })?;
            output_boxes.clear();
            output_masks.clear();
            push_masks(done, output_boxes, output_masks)?;
            return Ok(None);
        }

        let n = kept.len();
        let mut coefficients = alloc::try_vec_with_capacity(alloc::mul(n, num_protos)?)?;
        output_boxes.clear();
        alloc::reserve_output(output_boxes, n)?;
        for (b, anchor) in kept {
            let part = offsets.partition_point(|&o| o <= anchor).saturating_sub(1);
            let quant = quants.masks[part];
            with_quantized!(&mask_views[part], m, {
                let m = Self::swap_axes_if_needed(m, mask_coeff.into())?;
                let m = m.slice(s![0, .., ..]).reversed_axes();
                alloc::try_extend(
                    &mut coefficients,
                    m.row(anchor - offsets[part]).iter().map(|&c| {
                        let c: f32 = c.as_();
                        (c - quant.zero_point as f32) * quant.scale
                    }),
                )?;
            });
            alloc::try_push(output_boxes, b)?;
        }
        let mask_coefficients = f32::slice_into_tensor_dyn(&coefficients, &[n, num_protos])?;
        let (protos_tensor, layout) = with_quantized!(protos_view, p, {
            let p = Self::swap_axes_if_needed(p, protos.into())?;
            quant_protos_tensor(isa, p.slice(s![0, .., .., ..]), quant_protos, n > 0)?
        });
        Ok(Some(ProtoData {
            mask_coefficients,
            protos: protos_tensor,
            layout,
        }))
    }

    /// Each of `views`, a `[1, features, num_boxes]` output in the axis
    /// order of `config`, as (num_boxes, features).
    fn anchor_rows<'a, T>(
        views: &[ArrayViewD<'a, T>],
        config: crate::ConfigOutputRef,
    ) -> Result<Vec<ArrayView2<'a, T>>, DecoderError> {
        alloc::try_collect_results(views.iter().map(|v| {
            Ok(Self::swap_axes_if_needed(v, config.clone())?
                .slice_move(s![0, .., ..])
                .reversed_axes())
        }))
    }

    /// [`Self::decode_yolo_split_joined`] on mapped float `views`: `parts`
    /// boxes parts, as many scores parts, the mask-coefficient parts, then
    /// the protos, if any.
    fn decode_yolo_split_joined_float<T>(
        &self,
        isa: Isa,
        joined: &SplitJoined<'_>,
        views: &[ArrayViewD<T>],
        parts: usize,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem + 'static,
        f32: AsPrimitive<T>,
    {
        let SplitJoined {
            boxes,
            scores,
            masks,
            multi_label,
        } = *joined;
        let (box_views, rest) = views.split_at(parts);
        let (score_views, rest) = rest.split_at(parts);
        let (mask_views, protos_view) = rest.split_at(if masks.is_some() { parts } else { 0 });
        let box_parts = Self::anchor_rows(box_views, boxes.into())?;
        let score_parts = Self::anchor_rows(score_views, scores.into())?;

        let offsets = part_offsets(box_parts.iter().map(|b| b.nrows()))?;
        let score_threshold = self.score_threshold;
        let found = (0..parts)
            .into_par_iter()
            .map(|i| {
                let mut found = Vec::new();
                yolo_split_part_candidates_float(
                    isa,
                    box_parts[i].view(),
                    score_parts[i].view(),
                    offsets[i],
                    score_threshold,
                    multi_label,
                    &mut found,
                )?;
                Ok(found)
            })
            .try_collect_ordered()?;
        let candidates = alloc::concat(found)?;
        let kept = nms_and_cap(
            isa,
            candidates,
            self.nms,
            self.iou_threshold,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
        )?;
        let (Some((mask_coeff, protos)), Some(protos_view)) = (masks, protos_view.first()) else {
            return self.finish_joined_detection(kept, output_boxes, output_masks);
        };
        let mask_parts = Self::anchor_rows(mask_views, mask_coeff.into())?;
        let protos_view =
            Self::swap_axes_if_needed(protos_view, protos.into())?.slice_move(s![0, .., .., ..]);
        self.finish_joined_masks_float(
            isa,
            kept,
            &offsets,
            &mask_parts,
            protos_view,
            output_boxes,
            output_masks,
        )
    }

    /// Writes the detection survivors of a joined decode to `output_boxes`
    /// and clears `output_masks`.
    fn finish_joined_detection(
        &self,
        kept: Vec<(DetectBox, usize)>,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: Option<&mut Vec<Segmentation>>,
    ) -> Result<Option<ProtoData>, DecoderError> {
        output_boxes.clear();
        alloc::try_extend(output_boxes, kept.into_iter().map(|(b, _)| b))?;
        if let Some(output_masks) = output_masks {
            output_masks.clear();
        }
        Ok(None)
    }

    pub(super) fn decode_yolo_segdet_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError> {
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes.shape, outputs, &[])?;
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos.shape, outputs, &[ind])?;

        let quant_boxes = boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        alloc::reserve_output(output_boxes, self.max_det)?;
        alloc::reserve_output(output_masks, self.max_det)?;
        with_quantized!(boxes_tensor, b, {
            with_quantized!(protos_tensor, p, {
                let box_tensor = Self::swap_axes_if_needed(b, boxes.into())?;
                let box_tensor = box_tensor.slice(s![0, .., ..]);

                let protos_tensor = Self::swap_axes_if_needed(p, protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);
                impl_yolo_segdet_quant::<XYWH, _, _>(
                    (box_tensor, quant_boxes),
                    (protos_tensor, quant_protos),
                    self.score_threshold,
                    self.iou_threshold,
                    self.nms,
                    self.pre_nms_top_k_for(multi_label),
                    self.max_det,
                    self.normalized,
                    self.input_dims,
                    multi_label,
                    output_boxes,
                    output_masks,
                )
            })
        })
    }

    pub(super) fn decode_yolo_split_det_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError> {
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes.shape, outputs, &[])?;
        let (scores_tensor, _) =
            Self::find_outputs_with_shape_quantized(&scores.shape, outputs, &[ind])?;
        let quant_boxes = boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        with_quantized!(boxes_tensor, b, {
            with_quantized!(scores_tensor, s, {
                let boxes_tensor = Self::swap_axes_if_needed(b, boxes.into())?;
                let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);

                let scores_tensor = Self::swap_axes_if_needed(s, scores.into())?;
                let scores_tensor = scores_tensor.slice(s![0, .., ..]);
                decode_yolo_split_det_quant(
                    (boxes_tensor, quant_boxes),
                    (scores_tensor, quant_scores),
                    self.score_threshold,
                    self.iou_threshold,
                    self.nms,
                    self.pre_nms_top_k_for(multi_label),
                    self.max_det,
                    multi_label,
                    output_boxes,
                )?;
            });
        });

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_segdet_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError> {
        let quant_boxes = boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = mask_coeff
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let mut skip = Vec::new();

        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes.shape, outputs, &skip)?;
        skip.push(ind);

        let (scores_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&scores.shape, outputs, &skip)?;
        skip.push(ind);

        let (mask_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&mask_coeff.shape, outputs, &skip)?;
        skip.push(ind);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos.shape, outputs, &skip)?;

        let mut boxes = with_quantized!(boxes_tensor, b, {
            with_quantized!(scores_tensor, s, {
                let boxes_tensor = Self::swap_axes_if_needed(b, boxes.into())?;
                let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
                let boxes_tensor = boxes_tensor.reversed_axes();

                let scores_tensor = Self::swap_axes_if_needed(s, scores.into())?;
                let scores_tensor = scores_tensor.slice(s![0, .., ..]);
                let scores_tensor = scores_tensor.reversed_axes();

                impl_yolo_split_segdet_quant_get_boxes::<XYWH, _, _>(
                    (boxes_tensor, quant_boxes),
                    (scores_tensor, quant_scores),
                    self.score_threshold,
                    self.iou_threshold,
                    self.nms,
                    self.pre_nms_top_k_for(multi_label),
                    self.max_det,
                    multi_label,
                )?
            })
        });
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, self.normalized, self.input_dims);

        with_quantized!(mask_tensor, m, {
            with_quantized!(protos_tensor, p, {
                let mask_tensor = Self::swap_axes_if_needed(m, mask_coeff.into())?;
                let mask_tensor = mask_tensor.slice(s![0, .., ..]);
                let mask_tensor = mask_tensor.reversed_axes();

                let protos_tensor = Self::swap_axes_if_needed(p, protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

                impl_yolo_split_segdet_quant_process_masks::<_, _>(
                    boxes,
                    (mask_tensor, quant_masks),
                    (protos_tensor, quant_protos),
                    output_boxes,
                    output_masks,
                )
            })
        })
    }

    /// Decode 2-way split: combined detection [1,nc+4,N] + separate
    /// mask_coeff [1,32,N] + protos [1,H,W,32].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_segdet_2way_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError> {
        let quant_det = detection
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = mask_coeff
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let mut skip = Vec::new();

        let (det_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&detection.shape, outputs, &skip)?;
        skip.push(ind);

        let (mask_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&mask_coeff.shape, outputs, &skip)?;
        skip.push(ind);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos.shape, outputs, &skip)?;

        // Step 1: Slice combined detection into boxes[0:4] and scores[4:],
        // run NMS. Both slices share the detection tensor's quantization.
        let mut boxes = with_quantized!(det_tensor, d, {
            let det = Self::swap_axes_if_needed(d, detection.into())?;
            let det = det.slice(s![0, .., ..]);
            let boxes_view = det.slice(s![..4, ..]).reversed_axes();
            let scores_view = det.slice(s![4.., ..]).reversed_axes();
            impl_yolo_split_segdet_quant_get_boxes::<XYWH, _, _>(
                (boxes_view, quant_det),
                (scores_view, quant_det),
                self.score_threshold,
                self.iou_threshold,
                self.nms,
                self.pre_nms_top_k_for(multi_label),
                self.max_det,
                multi_label,
            )?
        });
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, self.normalized, self.input_dims);

        // Step 2: Process masks with separate mask_coeff tensor.
        with_quantized!(mask_tensor, m, {
            with_quantized!(protos_tensor, p, {
                let mask_tensor = Self::swap_axes_if_needed(m, mask_coeff.into())?;
                let mask_tensor = mask_tensor.slice(s![0, .., ..]).reversed_axes();

                let protos_tensor = Self::swap_axes_if_needed(p, protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);
                impl_yolo_split_segdet_quant_process_masks::<_, _>(
                    boxes,
                    (mask_tensor, quant_masks),
                    (protos_tensor, quant_protos),
                    output_boxes,
                    output_masks,
                )
            })
        })
    }

    /// Decode 2-way split (float): combined detection + separate mask_coeff +
    /// protos.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_segdet_2way_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let mut skip = Vec::new();
        let (det_tensor, ind) = Self::find_outputs_with_shape(&detection.shape, outputs, &skip)?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, detection.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) = Self::find_outputs_with_shape(&mask_coeff.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        // Slice combined detection into boxes and scores
        let boxes_view = det_tensor.slice(s![..4, ..]);
        let scores_view = det_tensor.slice(s![4.., ..]);

        crate::yolo::impl_yolo_split_segdet_float::<XYWH, _, _, _, _>(
            boxes_view,
            scores_view,
            mask_tensor,
            protos_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            self.normalized,
            self.input_dims,
            multi_label,
            output_boxes,
            output_masks,
        )
    }

    /// Returns the indices in `outputs` of the detection heads' tensors.
    pub(super) fn decode_modelpack_det_split_float<D>(
        &self,
        outputs: &[ArrayViewD<D>],
        detection: &[configs::Detection],
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<Vec<usize>, DecoderError>
    where
        D: AsPrimitive<f32> + Send + Sync + 'static,
    {
        let new_detection =
            alloc::try_collect_results(detection.iter().map(|x| match &x.anchors {
                None => Err(DecoderError::InvalidConfig(
                    "ModelPack Split Detection missing anchors".to_string(),
                )),
                Some(a) => Ok(ModelPackDetectionConfig {
                    anchors: alloc::try_to_vec(a)?,
                    quantization: None,
                }),
            }))?;

        let (new_outputs, indices) = Self::match_outputs_to_detect(detection, outputs)?;
        let new_outputs =
            alloc::try_collect(new_outputs.into_iter().map(|x| x.slice(s![0, .., .., ..])))?;

        decode_modelpack_split_float(
            Isa::current()?,
            &new_outputs,
            &new_detection,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            multi_label,
            output_boxes,
        )?;
        Ok(indices)
    }

    /// `skip` holds the indices in `outputs` of the tensors the model's
    /// detection outputs were decoded from.
    pub(super) fn decode_modelpack_seg_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        segmentation: &configs::Segmentation,
        skip: &[usize],
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + AsPrimitive<u8> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let (seg, _) = Self::find_outputs_with_shape(&segmentation.shape, outputs, skip)?;

        let seg = Self::swap_axes_if_needed(seg, segmentation.into())?;
        let seg = seg.slice(s![0, .., .., ..]);
        let seg = match seg_normalize_array(Isa::current()?, &seg)? {
            Some((seg, _)) => seg,
            None => {
                let u8_max = 255.0_f32.as_();
                let max = *seg.max().unwrap_or(&u8_max);
                let min = *seg.min().unwrap_or(&0.0_f32.as_());
                alloc::mapv(&seg, |x| ((x - min) / (max - min) * u8_max).as_())?
            }
        };
        let segmentation = crate::mask_to_tensor(seg.view())?;
        alloc::try_push(
            output_masks,
            Segmentation {
                xmin: 0.0,
                ymin: 0.0,
                xmax: 1.0,
                ymax: 1.0,
                segmentation,
            },
        )?;
        Ok(())
    }

    /// Returns the indices in `outputs` of the boxes and scores tensors.
    pub(super) fn decode_modelpack_det_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<[usize; 2], DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let (boxes_tensor, boxes_index) =
            Self::find_outputs_with_shape(&boxes.shape, outputs, &[])?;

        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., 0, ..]);

        let (scores_tensor, scores_index) =
            Self::find_outputs_with_shape(&scores.shape, outputs, &[boxes_index])?;
        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);

        decode_modelpack_float(
            boxes_tensor,
            scores_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            multi_label,
            output_boxes,
        )?;
        Ok([boxes_index, scores_index])
    }

    pub(super) fn decode_yolo_det_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Detection,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let (boxes_tensor, _) = Self::find_outputs_with_shape(&boxes.shape, outputs, &[])?;

        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        decode_yolo_det_float(
            boxes_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            multi_label,
            output_boxes,
        )?;
        Ok(())
    }

    pub(super) fn decode_yolo_segdet_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let (boxes_tensor, ind) = Self::find_outputs_with_shape(&boxes.shape, outputs, &[])?;

        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &[ind])?;

        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);
        alloc::reserve_output(output_boxes, self.max_det)?;
        alloc::reserve_output(output_masks, self.max_det)?;
        impl_yolo_segdet_float::<XYWH, _, _>(
            boxes_tensor,
            protos_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            self.normalized,
            self.input_dims,
            multi_label,
            output_boxes,
            output_masks,
        )
    }

    pub(super) fn decode_yolo_split_det_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let (boxes_tensor, ind) = Self::find_outputs_with_shape(&boxes.shape, outputs, &[])?;
        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);

        let (scores_tensor, _) = Self::find_outputs_with_shape(&scores.shape, outputs, &[ind])?;

        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);

        decode_yolo_split_det_float(
            boxes_tensor,
            scores_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            multi_label,
            output_boxes,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_segdet_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) = Self::find_outputs_with_shape(&boxes.shape, outputs, &skip)?;

        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (scores_tensor, ind) = Self::find_outputs_with_shape(&scores.shape, outputs, &skip)?;

        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) = Self::find_outputs_with_shape(&mask_coeff.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);
        crate::yolo::impl_yolo_split_segdet_float::<XYWH, _, _, _, _>(
            boxes_tensor,
            scores_tensor,
            mask_tensor,
            protos_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            self.normalized,
            self.input_dims,
            multi_label,
            output_boxes,
            output_masks,
        )
    }

    /// Decodes end-to-end YOLO detection outputs (post-NMS from model).
    ///
    /// Input shape: (1, N, 6+) where columns are [x1, y1, x2, y2, conf, class,
    /// ...] Boxes are output directly from model (may be normalized or
    /// pixel coords depending on config).
    pub(super) fn decode_yolo_end_to_end_det_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Detection,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let (det_tensor, _) = Self::find_outputs_with_shape(&boxes_config.shape, outputs, &[])?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, boxes_config.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);

        crate::yolo::decode_yolo_end_to_end_det_float(
            det_tensor,
            self.score_threshold,
            self.max_det,
            output_boxes,
        )?;
        Ok(())
    }

    /// Decodes end-to-end YOLO detection + segmentation outputs (post-NMS from
    /// model).
    ///
    /// Input shapes:
    /// - detection: (1, N, 6 + num_protos) where columns are [x1, y1, x2, y2,
    ///   conf, class, mask_coeff_0, ..., mask_coeff_31]
    /// - protos: (1, proto_height, proto_width, num_protos)
    pub(super) fn decode_yolo_end_to_end_segdet_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        if outputs.len() < 2 {
            return Err(DecoderError::InvalidShape(
                "End-to-end segdet requires detection and protos outputs".to_string(),
            ));
        }

        let (det_tensor, det_ind) =
            Self::find_outputs_with_shape(&boxes_config.shape, outputs, &[])?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, boxes_config.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape(&protos_config.shape, outputs, &[det_ind])?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos_config.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        crate::yolo::decode_yolo_end_to_end_segdet_float(
            det_tensor,
            protos_tensor,
            self.score_threshold,
            self.max_det,
            output_boxes,
            output_masks,
        )?;
        Ok(())
    }

    /// Decodes monolithic end-to-end YOLO detection from quantized tensors.
    /// Dequantizes then delegates to the float decode path.
    pub(super) fn decode_yolo_end_to_end_det_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Detection,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError> {
        let (det_tensor, _) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &[])?;
        let quant = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        with_quantized!(det_tensor, d, {
            let d = Self::swap_axes_if_needed(d, boxes_config.into())?;
            let d = d.slice(s![0, .., ..]);
            let dequant = alloc::mapv(&d, |v| {
                let val: f32 = v.as_();
                (val - quant.zero_point as f32) * quant.scale
            })?;
            crate::yolo::decode_yolo_end_to_end_det_float(
                dequant.view(),
                self.score_threshold,
                self.max_det,
                output_boxes,
            )?;
        });
        Ok(())
    }

    /// Decodes monolithic end-to-end YOLO seg detection from quantized tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_end_to_end_segdet_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError> {
        let (det_tensor, det_ind) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &[])?;
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos_config.shape, outputs, &[det_ind])?;

        let quant_det = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let dequant_d = dequant_3d!(det_tensor, boxes_config, quant_det);
        let dequant_p = dequant_4d!(protos_tensor, protos_config, quant_protos);

        crate::yolo::decode_yolo_end_to_end_segdet_float(
            dequant_d.view(),
            dequant_p.view(),
            self.score_threshold,
            self.max_det,
            output_boxes,
            output_masks,
        )?;
        Ok(())
    }

    /// Decodes split end-to-end YOLO detection from float tensors.
    pub(super) fn decode_yolo_split_end_to_end_det_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape(&boxes_config.shape, outputs, &skip)?;
        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes_config.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (scores_tensor, ind) =
            Self::find_outputs_with_shape(&scores_config.shape, outputs, &skip)?;
        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores_config.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (classes_tensor, _) =
            Self::find_outputs_with_shape(&classes_config.shape, outputs, &skip)?;
        let classes_tensor = Self::swap_axes_if_needed(classes_tensor, classes_config.into())?;
        let classes_tensor = classes_tensor.slice(s![0, .., ..]);

        crate::yolo::decode_yolo_split_end_to_end_det_float(
            boxes_tensor,
            scores_tensor,
            classes_tensor,
            self.score_threshold,
            self.max_det,
            output_boxes,
        )?;
        Ok(())
    }

    /// Decodes split end-to-end YOLO seg detection from float tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_end_to_end_segdet_float<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape(&boxes_config.shape, outputs, &skip)?;
        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes_config.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (scores_tensor, ind) =
            Self::find_outputs_with_shape(&scores_config.shape, outputs, &skip)?;
        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores_config.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (classes_tensor, ind) =
            Self::find_outputs_with_shape(&classes_config.shape, outputs, &skip)?;
        let classes_tensor = Self::swap_axes_if_needed(classes_tensor, classes_config.into())?;
        let classes_tensor = classes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) =
            Self::find_outputs_with_shape(&mask_coeff_config.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff_config.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape(&protos_config.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos_config.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        crate::yolo::decode_yolo_split_end_to_end_segdet_float(
            boxes_tensor,
            scores_tensor,
            classes_tensor,
            mask_tensor,
            protos_tensor,
            self.score_threshold,
            self.max_det,
            output_boxes,
            output_masks,
        )?;
        Ok(())
    }

    /// Decodes split end-to-end YOLO detection from quantized tensors.
    /// Dequantizes each tensor then delegates to the float decode path.
    pub(super) fn decode_yolo_split_end_to_end_det_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<(), DecoderError> {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (scores_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&scores_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (classes_tensor, _) =
            Self::find_outputs_with_shape_quantized(&classes_config.shape, outputs, &skip)?;

        let quant_boxes = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_classes = classes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let dequant_b = dequant_3d!(boxes_tensor, boxes_config, quant_boxes);
        let dequant_s = dequant_3d!(scores_tensor, scores_config, quant_scores);
        let dequant_c = dequant_3d!(classes_tensor, classes_config, quant_classes);

        crate::yolo::decode_yolo_split_end_to_end_det_float(
            dequant_b.view(),
            dequant_s.view(),
            dequant_c.view(),
            self.score_threshold,
            self.max_det,
            output_boxes,
        )?;
        Ok(())
    }

    /// Decodes split end-to-end YOLO seg detection from quantized tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_end_to_end_segdet_quantized(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
    ) -> Result<(), DecoderError> {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (scores_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&scores_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (classes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&classes_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (mask_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&mask_coeff_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos_config.shape, outputs, &skip)?;

        let quant_boxes = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_classes = classes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = mask_coeff_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let dequant_b = dequant_3d!(boxes_tensor, boxes_config, quant_boxes);
        let dequant_s = dequant_3d!(scores_tensor, scores_config, quant_scores);
        let dequant_c = dequant_3d!(classes_tensor, classes_config, quant_classes);
        let dequant_m = dequant_3d!(mask_tensor, mask_coeff_config, quant_masks);
        let dequant_p = dequant_4d!(protos_tensor, protos_config, quant_protos);

        crate::yolo::decode_yolo_split_end_to_end_segdet_float(
            dequant_b.view(),
            dequant_s.view(),
            dequant_c.view(),
            dequant_m.view(),
            dequant_p.view(),
            self.score_threshold,
            self.max_det,
            output_boxes,
            output_masks,
        )?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Proto-extraction private helpers (mirror the non-proto variants)
    // ------------------------------------------------------------------

    pub(super) fn decode_yolo_segdet_quantized_proto(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError> {
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes.shape, outputs, &[])?;
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos.shape, outputs, &[ind])?;

        let quant_boxes = boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let proto = with_quantized!(boxes_tensor, b, {
            with_quantized!(protos_tensor, p, {
                let box_tensor = Self::swap_axes_if_needed(b, boxes.into())?;
                let box_tensor = box_tensor.slice(s![0, .., ..]);

                let protos_tensor = Self::swap_axes_if_needed(p, protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);
                crate::yolo::impl_yolo_segdet_quant_proto::<XYWH, _, _>(
                    (box_tensor, quant_boxes),
                    (protos_tensor, quant_protos),
                    self.score_threshold,
                    self.iou_threshold,
                    self.nms,
                    self.pre_nms_top_k_for(multi_label),
                    self.max_det,
                    self.normalized,
                    self.input_dims,
                    multi_label,
                    output_boxes,
                )?
            })
        });
        Ok(proto)
    }

    pub(super) fn decode_yolo_segdet_float_proto<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        let (boxes_tensor, ind) = Self::find_outputs_with_shape(&boxes.shape, outputs, &[])?;
        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &[ind])?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        crate::yolo::impl_yolo_segdet_float_proto::<XYWH, _, _>(
            boxes_tensor,
            protos_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            self.normalized,
            self.input_dims,
            multi_label,
            output_boxes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_segdet_quantized_proto(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError> {
        let quant_boxes = boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = mask_coeff
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let mut skip = Vec::new();

        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes.shape, outputs, &skip)?;
        skip.push(ind);

        let (scores_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&scores.shape, outputs, &skip)?;
        skip.push(ind);

        let (mask_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&mask_coeff.shape, outputs, &skip)?;
        skip.push(ind);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos.shape, outputs, &skip)?;

        // Step 1: boxes + scores.
        let mut det_indices = with_quantized!(boxes_tensor, b, {
            with_quantized!(scores_tensor, s, {
                let boxes_tensor = Self::swap_axes_if_needed(b, boxes.into())?;
                let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
                let boxes_tensor = boxes_tensor.reversed_axes();

                let scores_tensor = Self::swap_axes_if_needed(s, scores.into())?;
                let scores_tensor = scores_tensor.slice(s![0, .., ..]);
                let scores_tensor = scores_tensor.reversed_axes();

                impl_yolo_split_segdet_quant_get_boxes::<XYWH, _, _>(
                    (boxes_tensor, quant_boxes),
                    (scores_tensor, quant_scores),
                    self.score_threshold,
                    self.iou_threshold,
                    self.nms,
                    self.pre_nms_top_k_for(multi_label),
                    self.max_det,
                    multi_label,
                )?
            })
        });
        crate::yolo::maybe_normalize_boxes_in_place(
            &mut det_indices,
            self.normalized,
            self.input_dims,
        );

        // Step 2: masks + protos.
        let proto = with_quantized!(mask_tensor, m, {
            with_quantized!(protos_tensor, p, {
                let mask_tensor = Self::swap_axes_if_needed(m, mask_coeff.into())?;
                let mask_tensor = mask_tensor.slice(s![0, .., ..]);
                let mask_tensor = mask_tensor.reversed_axes();

                let protos_tensor = Self::swap_axes_if_needed(p, protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

                crate::yolo::extract_proto_data_quant(
                    Isa::current()?,
                    det_indices,
                    mask_tensor,
                    quant_masks,
                    protos_tensor,
                    quant_protos,
                    output_boxes,
                )
            })
        });
        proto
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_segdet_float_proto<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) = Self::find_outputs_with_shape(&boxes.shape, outputs, &skip)?;
        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (scores_tensor, ind) = Self::find_outputs_with_shape(&scores.shape, outputs, &skip)?;
        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) = Self::find_outputs_with_shape(&mask_coeff.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        crate::yolo::impl_yolo_split_segdet_float_proto::<XYWH, _, _, _, _>(
            boxes_tensor,
            scores_tensor,
            mask_tensor,
            protos_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            self.normalized,
            self.input_dims,
            multi_label,
            output_boxes,
        )
    }

    /// Decode 2-way split proto (quantized): combined detection + separate
    /// mask_coeff + protos → ProtoData.
    pub(super) fn decode_yolo_segdet_2way_quantized_proto(
        &self,
        outputs: &[ArrayViewDQuantized],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError> {
        let quant_det = detection
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = mask_coeff
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let mut skip = Vec::new();

        let (det_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&detection.shape, outputs, &skip)?;
        skip.push(ind);

        let (mask_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&mask_coeff.shape, outputs, &skip)?;
        skip.push(ind);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos.shape, outputs, &skip)?;

        // Step 1: Slice detection into boxes + scores, run NMS.
        let mut det_indices = with_quantized!(det_tensor, d, {
            let det = Self::swap_axes_if_needed(d, detection.into())?;
            let det = det.slice(s![0, .., ..]);
            let boxes_view = det.slice(s![..4, ..]).reversed_axes();
            let scores_view = det.slice(s![4.., ..]).reversed_axes();
            impl_yolo_split_segdet_quant_get_boxes::<XYWH, _, _>(
                (boxes_view, quant_det),
                (scores_view, quant_det),
                self.score_threshold,
                self.iou_threshold,
                self.nms,
                self.pre_nms_top_k_for(multi_label),
                self.max_det,
                multi_label,
            )?
        });
        crate::yolo::maybe_normalize_boxes_in_place(
            &mut det_indices,
            self.normalized,
            self.input_dims,
        );

        // Step 2: Extract proto data from separate mask_coeff + protos.
        let proto = with_quantized!(mask_tensor, m, {
            with_quantized!(protos_tensor, p, {
                let mask_tensor = Self::swap_axes_if_needed(m, mask_coeff.into())?;
                let mask_tensor = mask_tensor.slice(s![0, .., ..]);
                let mask_tensor = mask_tensor.reversed_axes();

                let protos_tensor = Self::swap_axes_if_needed(p, protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

                crate::yolo::extract_proto_data_quant(
                    Isa::current()?,
                    det_indices,
                    mask_tensor,
                    quant_masks,
                    protos_tensor,
                    quant_protos,
                    output_boxes,
                )
            })
        });
        proto
    }

    /// Decode 2-way split proto (float): combined detection + separate
    /// mask_coeff + protos → ProtoData.
    pub(super) fn decode_yolo_segdet_2way_float_proto<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        multi_label: bool,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        let mut skip = Vec::new();
        let (det_tensor, ind) = Self::find_outputs_with_shape(&detection.shape, outputs, &skip)?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, detection.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) = Self::find_outputs_with_shape(&mask_coeff.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        // Slice combined detection into boxes and scores
        let boxes_view = det_tensor.slice(s![..4, ..]);
        let scores_view = det_tensor.slice(s![4.., ..]);

        crate::yolo::impl_yolo_split_segdet_float_proto::<XYWH, _, _, _, _>(
            boxes_view,
            scores_view,
            mask_tensor,
            protos_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(multi_label),
            self.max_det,
            self.normalized,
            self.input_dims,
            multi_label,
            output_boxes,
        )
    }

    pub(super) fn decode_yolo_end_to_end_segdet_float_proto<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        if outputs.len() < 2 {
            return Err(DecoderError::InvalidShape(
                "End-to-end segdet requires detection and protos outputs".to_string(),
            ));
        }

        let (det_tensor, det_ind) =
            Self::find_outputs_with_shape(&boxes_config.shape, outputs, &[])?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, boxes_config.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape(&protos_config.shape, outputs, &[det_ind])?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos_config.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        crate::yolo::decode_yolo_end_to_end_segdet_float_proto(
            det_tensor,
            protos_tensor,
            self.score_threshold,
            self.max_det,
            output_boxes,
        )
    }

    pub(super) fn decode_yolo_end_to_end_segdet_quantized_proto(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError> {
        let (det_tensor, det_ind) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &[])?;
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos_config.shape, outputs, &[det_ind])?;

        let quant_det = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let dequant_d = dequant_3d!(det_tensor, boxes_config, quant_det);
        let dequant_p = dequant_4d!(protos_tensor, protos_config, quant_protos);

        let proto = crate::yolo::decode_yolo_end_to_end_segdet_float_proto(
            dequant_d.view(),
            dequant_p.view(),
            self.score_threshold,
            self.max_det,
            output_boxes,
        )?;
        Ok(proto)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_end_to_end_segdet_float_proto<T>(
        &self,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape(&boxes_config.shape, outputs, &skip)?;
        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes_config.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (scores_tensor, ind) =
            Self::find_outputs_with_shape(&scores_config.shape, outputs, &skip)?;
        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores_config.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (classes_tensor, ind) =
            Self::find_outputs_with_shape(&classes_config.shape, outputs, &skip)?;
        let classes_tensor = Self::swap_axes_if_needed(classes_tensor, classes_config.into())?;
        let classes_tensor = classes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) =
            Self::find_outputs_with_shape(&mask_coeff_config.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff_config.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape(&protos_config.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos_config.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        crate::yolo::decode_yolo_split_end_to_end_segdet_float_proto(
            boxes_tensor,
            scores_tensor,
            classes_tensor,
            mask_tensor,
            protos_tensor,
            self.score_threshold,
            self.max_det,
            output_boxes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_yolo_split_end_to_end_segdet_quantized_proto(
        &self,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
    ) -> Result<ProtoData, DecoderError> {
        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (scores_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&scores_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (classes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&classes_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (mask_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&mask_coeff_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos_config.shape, outputs, &skip)?;

        let quant_boxes = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_classes = classes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = mask_coeff_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let dequant_b = dequant_3d!(boxes_tensor, boxes_config, quant_boxes);
        let dequant_s = dequant_3d!(scores_tensor, scores_config, quant_scores);
        let dequant_c = dequant_3d!(classes_tensor, classes_config, quant_classes);
        let dequant_m = dequant_3d!(mask_tensor, mask_coeff_config, quant_masks);
        let dequant_p = dequant_4d!(protos_tensor, protos_config, quant_protos);

        crate::yolo::decode_yolo_split_end_to_end_segdet_float_proto(
            dequant_b.view(),
            dequant_s.view(),
            dequant_c.view(),
            dequant_m.view(),
            dequant_p.view(),
            self.score_threshold,
            self.max_det,
            output_boxes,
        )
    }
}

#[cfg(feature = "tracker")]
macro_rules! process_tracked_yolo_segmentation {
    ($self:expr, $tracker:expr, $timestamp:expr, $outputs:expr, $boxes:expr, $protos:expr, $output_boxes:expr, $output_masks:expr, $output_tracks:expr, $mask_body:expr) => {{
        // 1. Find and extract quantized tensors
        let (boxes_tensor, ind) =
            Decoder::find_outputs_with_shape_quantized(&$boxes.shape, $outputs, &[])?;
        let (protos_tensor, _) =
            Decoder::find_outputs_with_shape_quantized(&$protos.shape, $outputs, &[ind])?;

        // 2. Prepare quantization parameters
        let quant_boxes = $boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = $protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        // 3. Nested quantized processing
        let proto = with_quantized!(boxes_tensor, b, {
            with_quantized!(protos_tensor, p, {
                // Slice and reshape boxes
                let box_tensor = Decoder::swap_axes_if_needed(b, $boxes.into())?;
                let box_tensor = box_tensor.slice(s![0, .., ..]);

                // Slice and reshape protos
                let protos_tensor = Decoder::swap_axes_if_needed(p, $protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

                let num_protos = protos_tensor.shape()[2];

                // Split boxes/scores/masks
                let (boxes_tensor, scores_tensor, mask_tensor) =
                    postprocess_yolo_seg(&box_tensor, num_protos);

                // Run NMS and box extraction
                let mut detect_boxes = impl_yolo_split_segdet_quant_get_boxes::<XYWH, _, _>(
                    (boxes_tensor, quant_boxes),
                    (scores_tensor, quant_boxes),
                    $self.score_threshold,
                    $self.iou_threshold,
                    $self.nms,
                    $self.pre_nms_top_k_for(false),
                    $self.max_det,
                    false,
                )?;

                // Normalizes pixel-space boxes to `[0, 1]` before tracking.
                crate::yolo::maybe_normalize_boxes_in_place(
                    &mut detect_boxes,
                    $self.normalized,
                    $self.input_dims,
                );

                // Update tracker logic
                let (new_boxes, old_boxes) = Decoder::update_tracker_yolo_segdet(
                    $tracker,
                    $timestamp,
                    detect_boxes,
                    $output_tracks,
                )?;

                // Extract mask data
                let mask_data = $mask_body(
                    new_boxes,
                    mask_tensor,
                    quant_boxes,
                    protos_tensor,
                    quant_protos,
                    $output_boxes,
                    $output_masks,
                );

                alloc::try_extend($output_boxes, old_boxes)?;

                mask_data
            })
        });

        proto
    }};
}

#[cfg(feature = "tracker")]
macro_rules! process_tracked_yolo_segmentation_split {
    (
        $self:expr,
        $tracker:expr,
        $timestamp:expr,
        $outputs:expr,
        $boxes:expr,
        $scores:expr,
        $mask_coeff:expr,
        $protos:expr,
        $output_boxes:expr,
        $output_masks:expr,
        $output_tracks:expr,
        $mask_body:expr
    ) => {{
        let quant_boxes = $boxes
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = $scores
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = $mask_coeff
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = $protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let mut skip = Vec::new();

        let (boxes_tensor, ind) =
            Decoder::find_outputs_with_shape_quantized(&$boxes.shape, $outputs, &skip)?;
        skip.push(ind);

        let (scores_tensor, ind) =
            Decoder::find_outputs_with_shape_quantized(&$scores.shape, $outputs, &skip)?;
        skip.push(ind);

        let (mask_tensor, ind) =
            Decoder::find_outputs_with_shape_quantized(&$mask_coeff.shape, $outputs, &skip)?;
        skip.push(ind);

        let (protos_tensor, _) =
            Decoder::find_outputs_with_shape_quantized(&$protos.shape, $outputs, &skip)?;

        let mut boxes = with_quantized!(boxes_tensor, b, {
            with_quantized!(scores_tensor, s, {
                let boxes_tensor = Decoder::swap_axes_if_needed(b, $boxes.into())?;
                let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
                let boxes_tensor = boxes_tensor.reversed_axes();

                let scores_tensor = Decoder::swap_axes_if_needed(s, $scores.into())?;
                let scores_tensor = scores_tensor.slice(s![0, .., ..]);
                let scores_tensor = scores_tensor.reversed_axes();

                impl_yolo_split_segdet_quant_get_boxes::<XYWH, _, _>(
                    (boxes_tensor, quant_boxes),
                    (scores_tensor, quant_scores),
                    $self.score_threshold,
                    $self.iou_threshold,
                    $self.nms,
                    $self.pre_nms_top_k_for(false),
                    $self.max_det,
                    false,
                )?
            })
        });

        // Normalizes pixel-space boxes to `[0, 1]` before tracking.
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, $self.normalized, $self.input_dims);

        let (new_boxes, old_boxes) =
            Decoder::update_tracker_yolo_segdet($tracker, $timestamp, boxes, $output_tracks)?;

        let mask_data = with_quantized!(mask_tensor, m, {
            with_quantized!(protos_tensor, p, {
                let mask_tensor = Decoder::swap_axes_if_needed(m, $mask_coeff.into())?;
                let mask_tensor = mask_tensor.slice(s![0, .., ..]);
                let mask_tensor = mask_tensor.reversed_axes();

                let protos_tensor = Decoder::swap_axes_if_needed(p, $protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

                // Extract mask data
                $mask_body(
                    new_boxes,
                    mask_tensor,
                    quant_masks,
                    protos_tensor,
                    quant_protos,
                    $output_boxes,
                    $output_masks,
                )
            })
        });
        alloc::try_extend($output_boxes, old_boxes)?;
        mask_data
    }};
}

/// Tracked decode macro for 2-way split segmentation:
/// combined detection `[1, nc+4, N]` + separate mask_coeff + protos.
///
/// Step 1: Slices detection into boxes[..4] and scores[4..], runs NMS.
/// Tracker: Runs between NMS and mask extraction.
/// Step 2: Processes separate mask_coeff and protos tensors.
#[cfg(feature = "tracker")]
macro_rules! process_tracked_yolo_segmentation_2way {
    (
        $self:expr,
        $tracker:expr,
        $timestamp:expr,
        $outputs:expr,
        $detection:expr,
        $mask_coeff:expr,
        $protos:expr,
        $output_boxes:expr,
        $output_masks:expr,
        $output_tracks:expr,
        $mask_body:expr
    ) => {{
        let quant_det = $detection
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = $mask_coeff
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = $protos
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let mut skip = Vec::new();

        let (det_tensor, ind) =
            Decoder::find_outputs_with_shape_quantized(&$detection.shape, $outputs, &skip)?;
        skip.push(ind);

        let (mask_tensor, ind) =
            Decoder::find_outputs_with_shape_quantized(&$mask_coeff.shape, $outputs, &skip)?;
        skip.push(ind);

        let (protos_tensor, _) =
            Decoder::find_outputs_with_shape_quantized(&$protos.shape, $outputs, &skip)?;

        // Step 1: Slice combined detection into boxes + scores, run NMS
        let mut boxes = with_quantized!(det_tensor, d, {
            let det = Decoder::swap_axes_if_needed(d, $detection.into())?;
            let det = det.slice(s![0, .., ..]);
            let boxes_view = det.slice(s![..4, ..]).reversed_axes();
            let scores_view = det.slice(s![4.., ..]).reversed_axes();
            impl_yolo_split_segdet_quant_get_boxes::<XYWH, _, _>(
                (boxes_view, quant_det),
                (scores_view, quant_det),
                $self.score_threshold,
                $self.iou_threshold,
                $self.nms,
                $self.pre_nms_top_k_for(false),
                $self.max_det,
                false,
            )?
        });

        // Normalizes pixel-space boxes to `[0, 1]` before tracking.
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, $self.normalized, $self.input_dims);

        // Tracker: integrate before mask extraction
        let (new_boxes, old_boxes) =
            Decoder::update_tracker_yolo_segdet($tracker, $timestamp, boxes, $output_tracks)?;

        // Step 2: Process separate mask_coeff + protos
        let mask_data = with_quantized!(mask_tensor, m, {
            with_quantized!(protos_tensor, p, {
                let mask_tensor = Decoder::swap_axes_if_needed(m, $mask_coeff.into())?;
                let mask_tensor = mask_tensor.slice(s![0, .., ..]);
                let mask_tensor = mask_tensor.reversed_axes();

                let protos_tensor = Decoder::swap_axes_if_needed(p, $protos.into())?;
                let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

                $mask_body(
                    new_boxes,
                    mask_tensor,
                    quant_masks,
                    protos_tensor,
                    quant_protos,
                    $output_boxes,
                    $output_masks,
                )
            })
        });
        alloc::try_extend($output_boxes, old_boxes)?;
        mask_data
    }};
}

#[cfg(feature = "tracker")]
use edgefirst_tracker::TrackInfo;

/// The live boxes with their indices, and the boxes of tracks not seen this frame.
#[cfg(feature = "tracker")]
type TrackedBoxes = (Vec<(DetectBox, usize)>, Vec<DetectBox>);

#[cfg(feature = "tracker")]
impl Decoder {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_quantized<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError> {
        process_tracked_yolo_segmentation!(
            self,
            tracker,
            timestamp,
            outputs,
            boxes,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            |new_boxes, mask_t, quant_masks, protos_t, quant_protos, output_boxes, output_masks| {
                impl_yolo_split_segdet_quant_process_masks::<_, _>(
                    new_boxes,
                    (mask_t, quant_masks),
                    (protos_t, quant_protos),
                    output_boxes,
                    output_masks,
                )
            }
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_segdet_quantized<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError> {
        process_tracked_yolo_segmentation_split!(
            self,
            tracker,
            timestamp,
            outputs,
            boxes,
            scores,
            mask_coeff,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            |new_boxes, mask_t, quant_masks, protos_t, quant_protos, output_boxes, output_masks| {
                impl_yolo_split_segdet_quant_process_masks::<_, _>(
                    new_boxes,
                    (mask_t, quant_masks),
                    (protos_t, quant_protos),
                    output_boxes,
                    output_masks,
                )
            }
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_tracked_yolo_segdet_float<T, TR: edgefirst_tracker::Tracker<DetectBox>, M>(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
        mask_fn: impl FnOnce(
            Vec<(DetectBox, usize)>,
            ArrayView2<T>,
            ArrayView3<T>,
            &mut Vec<DetectBox>,
            &mut Vec<Segmentation>,
        ) -> M,
    ) -> Result<M, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::impl_yolo_segdet_get_boxes;

        let (boxes_tensor, ind) = Self::find_outputs_with_shape(&boxes.shape, outputs, &[])?;

        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &[ind])?;

        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        let num_protos = protos_tensor.shape()[2];
        let (boxes_tensor, scores_tensor, mask_tensor) =
            postprocess_yolo_seg(&boxes_tensor, num_protos);
        let mut boxes = impl_yolo_segdet_get_boxes::<XYWH, _, _>(
            boxes_tensor,
            scores_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(false),
            self.max_det,
            false, // multi_label
        )?;

        // Normalizes pixel-space boxes to `[0, 1]` before tracking.
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, self.normalized, self.input_dims);

        Self::finish_tracked_yolo_segdet_with_masks(
            tracker,
            timestamp,
            boxes,
            mask_tensor,
            protos_tensor,
            output_boxes,
            output_masks,
            output_tracks,
            mask_fn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_float<TR: edgefirst_tracker::Tracker<DetectBox>, T>(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::impl_yolo_split_segdet_process_masks;

        self.process_tracked_yolo_segdet_float(
            tracker,
            timestamp,
            outputs,
            boxes,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            impl_yolo_split_segdet_process_masks,
        )
        .flatten()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn process_tracked_yolo_segdet_split_float<T, TR: edgefirst_tracker::Tracker<DetectBox>, M>(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
        mask_fn: impl FnOnce(
            Vec<(DetectBox, usize)>,
            ArrayView2<T>,
            ArrayView3<T>,
            &mut Vec<DetectBox>,
            &mut Vec<Segmentation>,
        ) -> M,
    ) -> Result<M, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::{impl_yolo_segdet_get_boxes, postprocess_yolo_split_segdet};

        let mut skip = Vec::new();
        let (boxes_tensor, ind) = Self::find_outputs_with_shape(&boxes.shape, outputs, &skip)?;

        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (scores_tensor, ind) = Self::find_outputs_with_shape(&scores.shape, outputs, &skip)?;

        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) = Self::find_outputs_with_shape(&mask_coeff.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        let (boxes_tensor, scores_tensor, mask_tensor) =
            postprocess_yolo_split_segdet(boxes_tensor, scores_tensor, mask_tensor);
        let mut boxes = impl_yolo_segdet_get_boxes::<XYWH, _, _>(
            boxes_tensor,
            scores_tensor,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(false),
            self.max_det,
            false, // multi_label
        )?;

        // Normalizes pixel-space boxes to `[0, 1]` before tracking.
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, self.normalized, self.input_dims);

        Self::finish_tracked_yolo_segdet_with_masks(
            tracker,
            timestamp,
            boxes,
            mask_tensor,
            protos_tensor,
            output_boxes,
            output_masks,
            output_tracks,
            mask_fn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_segdet_float<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::impl_yolo_split_segdet_process_masks;

        self.process_tracked_yolo_segdet_split_float(
            tracker,
            timestamp,
            outputs,
            boxes,
            scores,
            mask_coeff,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            impl_yolo_split_segdet_process_masks,
        )
        .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    fn process_tracked_yolo_end_to_end_segdet_float<
        T,
        TR: edgefirst_tracker::Tracker<DetectBox>,
        M,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
        mask_fn: impl FnOnce(
            Vec<(DetectBox, usize)>,
            ArrayView2<T>,
            ArrayView3<T>,
            &mut Vec<DetectBox>,
            &mut Vec<Segmentation>,
        ) -> M,
    ) -> Result<M, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::{
            yolo::impl_yolo_end_to_end_segdet_get_boxes, yolo::postprocess_yolo_end_to_end_segdet,
            XYXY,
        };

        if outputs.len() < 2 {
            return Err(DecoderError::InvalidShape(
                "End-to-end segdet requires detection and protos outputs".to_string(),
            ));
        }

        let (det_tensor, det_ind) =
            Self::find_outputs_with_shape(&boxes_config.shape, outputs, &[])?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, boxes_config.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape(&protos_config.shape, outputs, &[det_ind])?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos_config.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        let (boxes, scores, classes, mask_coeff) =
            postprocess_yolo_end_to_end_segdet(&det_tensor, protos_tensor.shape()[2])?;
        let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
            boxes,
            scores,
            classes,
            self.score_threshold,
            self.max_det,
        )?;

        // No NMS — model output is already post-NMS
        Self::finish_tracked_yolo_segdet_with_masks(
            tracker,
            timestamp,
            boxes,
            mask_coeff,
            protos_tensor,
            output_boxes,
            output_masks,
            output_tracks,
            mask_fn,
        )
    }

    /// Decodes end-to-end YOLO detection + segmentation outputs (post-NMS from
    /// model).
    ///
    /// Input shapes:
    /// - detection: (1, N, 6 + num_protos) where columns are [x1, y1, x2, y2,
    ///   conf, class, mask_coeff_0, ..., mask_coeff_31]
    /// - protos: (1, proto_height, proto_width, num_protos)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_end_to_end_segdet_float<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::impl_yolo_split_segdet_process_masks;

        self.process_tracked_yolo_end_to_end_segdet_float(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            protos_config,
            output_boxes,
            output_masks,
            output_tracks,
            impl_yolo_split_segdet_process_masks,
        )
        .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    fn process_tracked_yolo_end_to_end_segdet_quantized<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        M,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
        mask_fn: impl FnOnce(
            Vec<(DetectBox, usize)>,
            ArrayView2<f32>,
            ArrayView3<f32>,
            &mut Vec<DetectBox>,
            &mut Vec<Segmentation>,
        ) -> M,
    ) -> Result<M, DecoderError> {
        use crate::{
            yolo::impl_yolo_end_to_end_segdet_get_boxes, yolo::postprocess_yolo_end_to_end_segdet,
            XYXY,
        };

        let (det_tensor, det_ind) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &[])?;
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos_config.shape, outputs, &[det_ind])?;

        let quant_det = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let dequant_d = dequant_3d!(det_tensor, boxes_config, quant_det);
        let dequant_p = dequant_4d!(protos_tensor, protos_config, quant_protos);

        let det_tensor = dequant_d.view();
        let protos_tensor = dequant_p.view();
        let (boxes, scores, classes, mask_coeff) =
            postprocess_yolo_end_to_end_segdet(&det_tensor, protos_tensor.shape()[2])?;
        let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
            boxes,
            scores,
            classes,
            self.score_threshold,
            self.max_det,
        )?;

        // No NMS — model output is already post-NMS
        Self::finish_tracked_yolo_segdet_with_masks(
            tracker,
            timestamp,
            boxes,
            mask_coeff,
            protos_tensor,
            output_boxes,
            output_masks,
            output_tracks,
            mask_fn,
        )
    }

    /// Decodes monolithic end-to-end YOLO seg detection from quantized tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_end_to_end_segdet_quantized<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError> {
        use crate::yolo::impl_yolo_split_segdet_process_masks;

        self.process_tracked_yolo_end_to_end_segdet_quantized(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            protos_config,
            output_boxes,
            output_masks,
            output_tracks,
            |new_boxes, mask_coeff, protos_tensor, output_boxes, output_masks| {
                impl_yolo_split_segdet_process_masks::<_, _>(
                    new_boxes,
                    mask_coeff,
                    protos_tensor,
                    output_boxes,
                    output_masks,
                )
            },
        )
        .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    fn process_tracked_yolo_split_end_to_end_segdet_float<
        T,
        TR: edgefirst_tracker::Tracker<DetectBox>,
        M,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
        mask_fn: impl FnOnce(
            Vec<(DetectBox, usize)>,
            ArrayView2<T>,
            ArrayView3<T>,
            &mut Vec<DetectBox>,
            &mut Vec<Segmentation>,
        ) -> M,
    ) -> Result<M, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::{
            impl_yolo_end_to_end_segdet_get_boxes, postprocess_yolo_split_end_to_end_segdet,
        };
        use crate::XYXY;

        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape(&boxes_config.shape, outputs, &skip)?;
        let boxes_tensor = Self::swap_axes_if_needed(boxes_tensor, boxes_config.into())?;
        let boxes_tensor = boxes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (scores_tensor, ind) =
            Self::find_outputs_with_shape(&scores_config.shape, outputs, &skip)?;
        let scores_tensor = Self::swap_axes_if_needed(scores_tensor, scores_config.into())?;
        let scores_tensor = scores_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (classes_tensor, ind) =
            Self::find_outputs_with_shape(&classes_config.shape, outputs, &skip)?;
        let classes_tensor = Self::swap_axes_if_needed(classes_tensor, classes_config.into())?;
        let classes_tensor = classes_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) =
            Self::find_outputs_with_shape(&mask_coeff_config.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff_config.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) =
            Self::find_outputs_with_shape(&protos_config.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos_config.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        let (boxes, scores, classes, mask_coeff) = postprocess_yolo_split_end_to_end_segdet(
            boxes_tensor,
            scores_tensor,
            &classes_tensor,
            mask_tensor,
        )?;
        let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
            boxes,
            scores,
            classes,
            self.score_threshold,
            self.max_det,
        )?;

        Self::finish_tracked_yolo_segdet_with_masks(
            tracker,
            timestamp,
            boxes,
            mask_coeff,
            protos_tensor,
            output_boxes,
            output_masks,
            output_tracks,
            mask_fn,
        )
    }

    /// Decodes split end-to-end YOLO seg detection from float tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_end_to_end_segdet_float<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::impl_yolo_split_segdet_process_masks;

        self.process_tracked_yolo_split_end_to_end_segdet_float(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            scores_config,
            classes_config,
            mask_coeff_config,
            protos_config,
            output_boxes,
            output_masks,
            output_tracks,
            impl_yolo_split_segdet_process_masks,
        )
        .flatten()
    }

    #[allow(clippy::too_many_arguments)]
    fn process_tracked_yolo_split_end_to_end_segdet_quantized<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        M,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
        mask_fn: impl FnOnce(
            Vec<(DetectBox, usize)>,
            ArrayView2<f32>,
            ArrayView3<f32>,
            &mut Vec<DetectBox>,
            &mut Vec<Segmentation>,
        ) -> M,
    ) -> Result<M, DecoderError> {
        use crate::yolo::{
            impl_yolo_end_to_end_segdet_get_boxes, postprocess_yolo_split_end_to_end_segdet,
        };
        use crate::XYXY;

        let mut skip = Vec::new();
        let (boxes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&boxes_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (scores_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&scores_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (classes_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&classes_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (mask_tensor, ind) =
            Self::find_outputs_with_shape_quantized(&mask_coeff_config.shape, outputs, &skip)?;
        skip.push(ind);
        let (protos_tensor, _) =
            Self::find_outputs_with_shape_quantized(&protos_config.shape, outputs, &skip)?;

        let quant_boxes = boxes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_scores = scores_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_classes = classes_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_masks = mask_coeff_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();
        let quant_protos = protos_config
            .quantization
            .map(Quantization::from)
            .unwrap_or_default();

        let dequant_b = dequant_3d!(boxes_tensor, boxes_config, quant_boxes);
        let dequant_s = dequant_3d!(scores_tensor, scores_config, quant_scores);
        let dequant_c = dequant_3d!(classes_tensor, classes_config, quant_classes);
        let dequant_m = dequant_3d!(mask_tensor, mask_coeff_config, quant_masks);
        let dequant_p = dequant_4d!(protos_tensor, protos_config, quant_protos);

        let dequant_b_view = dequant_b.view();
        let dequant_s_view = dequant_s.view();
        let dequant_c_view = dequant_c.view();
        let dequant_m_view = dequant_m.view();
        let (boxes, scores, classes, mask_coeff) = postprocess_yolo_split_end_to_end_segdet(
            dequant_b_view,
            dequant_s_view,
            &dequant_c_view,
            dequant_m_view,
        )?;
        let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
            boxes,
            scores,
            classes,
            self.score_threshold,
            self.max_det,
        )?;

        Self::finish_tracked_yolo_segdet_with_masks(
            tracker,
            timestamp,
            boxes,
            mask_coeff,
            dequant_p.view(),
            output_boxes,
            output_masks,
            output_tracks,
            mask_fn,
        )
    }

    /// Decodes split end-to-end YOLO seg detection from quantized tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_end_to_end_segdet_quantized<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError> {
        use crate::yolo::impl_yolo_split_segdet_process_masks;

        self.process_tracked_yolo_split_end_to_end_segdet_quantized(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            scores_config,
            classes_config,
            mask_coeff_config,
            protos_config,
            output_boxes,
            output_masks,
            output_tracks,
            impl_yolo_split_segdet_process_masks,
        )
        .flatten()
    }

    // ------------------------------------------------------------------
    // Proto-extraction private helpers (mirror the non-proto variants)
    // ------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_quantized_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError> {
        use crate::yolo::extract_proto_data_quant;
        let mut output_masks: Vec<Segmentation> = Vec::new();
        let output_masks = &mut output_masks;

        let isa = Isa::current()?;
        let protos = process_tracked_yolo_segmentation!(
            self,
            tracker,
            timestamp,
            outputs,
            boxes,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            |new_boxes, mask_tensor, quant_masks, protos_tensor, quant_protos, output_boxes, _| {
                extract_proto_data_quant(
                    isa,
                    new_boxes,
                    mask_tensor,
                    quant_masks,
                    protos_tensor,
                    quant_protos,
                    output_boxes,
                )
            }
        );
        protos
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_segdet_quantized_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError> {
        let mut output_masks: Vec<Segmentation> = Vec::new();
        let output_masks = &mut output_masks;

        let isa = Isa::current()?;
        let proto = process_tracked_yolo_segmentation_split!(
            self,
            tracker,
            timestamp,
            outputs,
            boxes,
            scores,
            mask_coeff,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            |new_boxes, mask_t, quant_masks, protos_t, quant_protos, output_boxes, _| {
                crate::yolo::extract_proto_data_quant(
                    isa,
                    new_boxes,
                    mask_t,
                    quant_masks,
                    protos_t,
                    quant_protos,
                    output_boxes,
                )
            }
        );
        proto
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_float_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Detection,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::extract_proto_data_float;

        self.process_tracked_yolo_segdet_float(
            tracker,
            timestamp,
            outputs,
            boxes,
            protos,
            output_boxes,
            &mut Vec::new(),
            output_tracks,
            |boxes, masks, protos, out, _| extract_proto_data_float(boxes, masks, protos, out),
        )?
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_segdet_float_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes: &configs::Boxes,
        scores: &configs::Scores,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::extract_proto_data_float;

        self.process_tracked_yolo_segdet_split_float(
            tracker,
            timestamp,
            outputs,
            boxes,
            scores,
            mask_coeff,
            protos,
            output_boxes,
            &mut Vec::new(),
            output_tracks,
            |boxes, masks, protos, out, _| extract_proto_data_float(boxes, masks, protos, out),
        )?
    }
    /// Tracked 2-way split quantized decode (non-proto, full mask materialization).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_2way_quantized<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError> {
        process_tracked_yolo_segmentation_2way!(
            self,
            tracker,
            timestamp,
            outputs,
            detection,
            mask_coeff,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            |new_boxes, mask_t, quant_masks, protos_t, quant_protos, output_boxes, output_masks| {
                impl_yolo_split_segdet_quant_process_masks::<_, _>(
                    new_boxes,
                    (mask_t, quant_masks),
                    (protos_t, quant_protos),
                    output_boxes,
                    output_masks,
                )
            }
        )
    }

    /// Tracked 2-way split float decode (non-proto, full mask materialization).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_2way_float<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + 'static,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::{
            impl_yolo_segdet_get_boxes, impl_yolo_split_segdet_process_masks,
            postprocess_yolo_split_segdet,
        };

        let mut skip = Vec::new();
        let (det_tensor, ind) = Self::find_outputs_with_shape(&detection.shape, outputs, &skip)?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, detection.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) = Self::find_outputs_with_shape(&mask_coeff.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        // Slice combined detection into boxes and scores
        let boxes_view = det_tensor.slice(s![..4, ..]);
        let scores_view = det_tensor.slice(s![4.., ..]);

        let (boxes_view, scores_view, mask_tensor) =
            postprocess_yolo_split_segdet(boxes_view, scores_view, mask_tensor);
        let mut boxes = impl_yolo_segdet_get_boxes::<XYWH, _, _>(
            boxes_view,
            scores_view,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(false),
            self.max_det,
            false, // multi_label
        )?;

        // Normalizes pixel-space boxes to `[0, 1]` before tracking.
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, self.normalized, self.input_dims);

        // Tracker integrates after NMS, before mask materialization
        let (new_boxes, old_boxes) =
            Self::update_tracker_yolo_segdet(tracker, timestamp, boxes, output_tracks)?;

        impl_yolo_split_segdet_process_masks(
            new_boxes,
            mask_tensor,
            protos_tensor,
            output_boxes,
            output_masks,
        )?;

        alloc::try_extend(output_boxes, old_boxes)?;
        Ok(())
    }

    /// Tracked 2-way split quantized proto decode.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_2way_quantized_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError> {
        use crate::yolo::extract_proto_data_quant;
        let mut output_masks: Vec<Segmentation> = Vec::new();
        let output_masks = &mut output_masks;

        let isa = Isa::current()?;
        let proto = process_tracked_yolo_segmentation_2way!(
            self,
            tracker,
            timestamp,
            outputs,
            detection,
            mask_coeff,
            protos,
            output_boxes,
            output_masks,
            output_tracks,
            |new_boxes, mask_t, quant_masks, protos_t, quant_protos, output_boxes, _| {
                extract_proto_data_quant(
                    isa,
                    new_boxes,
                    mask_t,
                    quant_masks,
                    protos_t,
                    quant_protos,
                    output_boxes,
                )
            }
        );
        proto
    }

    /// Tracked 2-way split float proto decode.
    ///
    /// Slices the combined detection tensor into boxes+scores, runs NMS,
    /// integrates tracker, then extracts mask data from separate mask_coeff
    /// and protos tensors.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_segdet_2way_float_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        detection: &configs::Detection,
        mask_coeff: &configs::MaskCoefficients,
        protos: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::{
            extract_proto_data_float, impl_yolo_segdet_get_boxes, postprocess_yolo_split_segdet,
        };

        let mut skip = Vec::new();
        let (det_tensor, ind) = Self::find_outputs_with_shape(&detection.shape, outputs, &skip)?;
        let det_tensor = Self::swap_axes_if_needed(det_tensor, detection.into())?;
        let det_tensor = det_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (mask_tensor, ind) = Self::find_outputs_with_shape(&mask_coeff.shape, outputs, &skip)?;
        let mask_tensor = Self::swap_axes_if_needed(mask_tensor, mask_coeff.into())?;
        let mask_tensor = mask_tensor.slice(s![0, .., ..]);
        skip.push(ind);

        let (protos_tensor, _) = Self::find_outputs_with_shape(&protos.shape, outputs, &skip)?;
        let protos_tensor = Self::swap_axes_if_needed(protos_tensor, protos.into())?;
        let protos_tensor = protos_tensor.slice(s![0, .., .., ..]);

        // Slice combined detection into boxes and scores
        let boxes_view = det_tensor.slice(s![..4, ..]);
        let scores_view = det_tensor.slice(s![4.., ..]);

        let (boxes_view, scores_view, mask_tensor) =
            postprocess_yolo_split_segdet(boxes_view, scores_view, mask_tensor);
        let mut boxes = impl_yolo_segdet_get_boxes::<XYWH, _, _>(
            boxes_view,
            scores_view,
            self.score_threshold,
            self.iou_threshold,
            self.nms,
            self.pre_nms_top_k_for(false),
            self.max_det,
            false, // multi_label
        )?;

        // Normalizes pixel-space boxes to `[0, 1]` before tracking.
        crate::yolo::maybe_normalize_boxes_in_place(&mut boxes, self.normalized, self.input_dims);

        // Tracker integrates before mask extraction
        let (new_boxes, old_boxes) =
            Self::update_tracker_yolo_segdet(tracker, timestamp, boxes, output_tracks)?;

        let proto = extract_proto_data_float(new_boxes, mask_tensor, protos_tensor, output_boxes)?;

        alloc::try_extend(output_boxes, old_boxes)?;
        Ok(proto)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_end_to_end_segdet_float_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::extract_proto_data_float;

        self.process_tracked_yolo_end_to_end_segdet_float(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            protos_config,
            output_boxes,
            &mut Vec::new(),
            output_tracks,
            |new_boxes, mask_coeff, protos_tensor, output_boxes, _| {
                extract_proto_data_float(new_boxes, mask_coeff, protos_tensor, output_boxes)
            },
        )?
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_end_to_end_segdet_quantized_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Detection,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError> {
        use crate::yolo::extract_proto_data_float;

        self.process_tracked_yolo_end_to_end_segdet_quantized(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            protos_config,
            output_boxes,
            &mut Vec::new(),
            output_tracks,
            |new_boxes, mask_coeff, protos_tensor, output_boxes, _| {
                extract_proto_data_float(new_boxes, mask_coeff, protos_tensor, output_boxes)
            },
        )?
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_end_to_end_segdet_float_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        T,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewD<T>],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError>
    where
        T: Float + AsPrimitive<f32> + Send + Sync + FloatProtoElem,
        f32: AsPrimitive<T>,
    {
        use crate::yolo::extract_proto_data_float;
        self.process_tracked_yolo_split_end_to_end_segdet_float(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            scores_config,
            classes_config,
            mask_coeff_config,
            protos_config,
            output_boxes,
            &mut Vec::new(),
            output_tracks,
            |new_boxes, mask_coeff, protos_tensor, output_boxes, _| {
                extract_proto_data_float(new_boxes, mask_coeff, protos_tensor, output_boxes)
            },
        )?
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tracked_yolo_split_end_to_end_segdet_quantized_proto<
        TR: edgefirst_tracker::Tracker<DetectBox>,
    >(
        &self,
        tracker: &mut TR,
        timestamp: u64,
        outputs: &[ArrayViewDQuantized],
        boxes_config: &configs::Boxes,
        scores_config: &configs::Scores,
        classes_config: &configs::Classes,
        mask_coeff_config: &configs::MaskCoefficients,
        protos_config: &configs::Protos,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<ProtoData, DecoderError> {
        use crate::yolo::extract_proto_data_float;

        self.process_tracked_yolo_split_end_to_end_segdet_quantized(
            tracker,
            timestamp,
            outputs,
            boxes_config,
            scores_config,
            classes_config,
            mask_coeff_config,
            protos_config,
            output_boxes,
            &mut Vec::new(),
            output_tracks,
            |new_boxes, mask_coeff, protos_tensor, output_boxes, _| {
                extract_proto_data_float(new_boxes, mask_coeff, protos_tensor, output_boxes)
            },
        )?
    }

    /// Tracked-segdet finish stage: update the tracker, run `mask_fn` on live
    /// boxes, then append aged-out boxes without masks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_tracked_yolo_segdet_with_masks<
        TR: edgefirst_tracker::Tracker<DetectBox>,
        MaskT,
        ProtoT,
        M,
    >(
        tracker: &mut TR,
        timestamp: u64,
        boxes: Vec<(DetectBox, usize)>,
        mask_tensor: ArrayView2<MaskT>,
        protos_tensor: ArrayView3<ProtoT>,
        output_boxes: &mut Vec<DetectBox>,
        output_masks: &mut Vec<Segmentation>,
        output_tracks: &mut Vec<TrackInfo>,
        mask_fn: impl FnOnce(
            Vec<(DetectBox, usize)>,
            ArrayView2<MaskT>,
            ArrayView3<ProtoT>,
            &mut Vec<DetectBox>,
            &mut Vec<Segmentation>,
        ) -> M,
    ) -> Result<M, DecoderError> {
        let (new_boxes, old_boxes) =
            Self::update_tracker_yolo_segdet(tracker, timestamp, boxes, output_tracks)?;
        let mask_data = mask_fn(
            new_boxes,
            mask_tensor,
            protos_tensor,
            output_boxes,
            output_masks,
        );
        alloc::try_extend(output_boxes, old_boxes)?;
        Ok(mask_data)
    }

    pub(super) fn update_tracker_yolo_segdet<TR: edgefirst_tracker::Tracker<DetectBox>>(
        tracker: &mut TR,
        timestamp: u64,
        boxes: Vec<(DetectBox, usize)>,
        tracks: &mut Vec<TrackInfo>,
    ) -> Result<TrackedBoxes, DecoderError> {
        // Returns the live boxes, which get masks, apart from the old boxes,
        // which do not.
        let mut new_boxes = alloc::try_vec_with_capacity(boxes.len())?;
        let mut boxes_indices = alloc::try_vec_with_capacity(boxes.len())?;
        for (b, i) in boxes {
            new_boxes.push(b);
            boxes_indices.push(i);
        }
        let live_tracks = tracker.update(&new_boxes, timestamp)?;
        let mut old_tracks = tracker.get_active_tracks()?;
        old_tracks.retain(|x| x.info.last_updated != timestamp);

        let live_boxes = alloc::try_collect(
            live_tracks
                .iter()
                .zip(new_boxes)
                .zip(boxes_indices)
                .filter_map(|((t, mut b), ind)| {
                    if let Some(t) = t {
                        b.bbox = t.tracked_location.into();
                        Some((b, ind))
                    } else {
                        None
                    }
                }),
        )?;

        let old_boxes = alloc::try_collect(old_tracks.iter().map(|t| {
            let mut b = t.last_box;
            b.bbox = t.info.tracked_location.into();
            b
        }))?;

        tracks.clear();
        let live = live_tracks.iter().flatten().count();
        tracks
            .try_reserve(live.saturating_add(old_tracks.len()))
            .map_err(|_| alloc::vec_error::<TrackInfo>(live.saturating_add(old_tracks.len())))?;
        tracks.extend(live_tracks.into_iter().flatten());
        tracks.extend(old_tracks.into_iter().map(|x| x.info));
        Ok((live_boxes, old_boxes))
    }

    pub(super) fn update_tracker<TR: edgefirst_tracker::Tracker<DetectBox>>(
        tracker: &mut TR,
        timestamp: u64,
        output_boxes: &mut Vec<DetectBox>,
        output_tracks: &mut Vec<TrackInfo>,
    ) -> Result<(), DecoderError> {
        tracker.update(output_boxes, timestamp)?;
        let tracks = tracker.get_active_tracks()?;

        output_boxes.clear();
        alloc::reserve_output(output_boxes, tracks.len())?;
        output_tracks.clear();
        alloc::reserve_output(output_tracks, tracks.len())?;
        for t in tracks {
            let mut box_ = t.last_box;
            box_.bbox = t.info.tracked_location.into();
            output_boxes.push(box_);
            output_tracks.push(t.info);
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "tracker"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tracked_finish_tests {
    use super::*;
    use crate::{BoundingBox, DetectBox};
    use edgefirst_tracker::{
        ActiveTrackInfo, DetectionBox, TrackInfo, Tracker, TrackerError, Uuid,
    };
    use ndarray::{Array2, Array3};

    /// Passthrough tracker: every detection becomes a live track at `timestamp`.
    struct PassthroughTracker;

    impl Tracker<DetectBox> for PassthroughTracker {
        fn update(
            &mut self,
            boxes: &[DetectBox],
            timestamp: u64,
        ) -> Result<Vec<Option<TrackInfo>>, TrackerError> {
            Ok(boxes
                .iter()
                .map(|b| {
                    Some(TrackInfo {
                        uuid: Uuid::nil(),
                        tracked_location: b.bbox(),
                        count: 1,
                        created: timestamp,
                        last_updated: timestamp,
                    })
                })
                .collect())
        }

        fn get_active_tracks(&self) -> Result<Vec<ActiveTrackInfo<DetectBox>>, TrackerError> {
            Ok(Vec::new())
        }
    }

    /// Refuses `update` when `update` is set, else `get_active_tracks`.
    struct RefusingTracker {
        update: bool,
    }

    impl Tracker<DetectBox> for RefusingTracker {
        fn update(
            &mut self,
            boxes: &[DetectBox],
            _: u64,
        ) -> Result<Vec<Option<TrackInfo>>, TrackerError> {
            if self.update {
                Err(TrackerError::AllocationFailed { bytes: 11 })
            } else {
                Ok(vec![None; boxes.len()])
            }
        }

        fn get_active_tracks(&self) -> Result<Vec<ActiveTrackInfo<DetectBox>>, TrackerError> {
            Err(TrackerError::AllocationFailed { bytes: 13 })
        }
    }

    #[test]
    fn tracker_allocation_failures_return_allocation_failed() {
        let boxes = || {
            vec![(
                DetectBox {
                    bbox: BoundingBox::new(0.1, 0.2, 0.3, 0.4),
                    score: 0.9,
                    label: 1,
                },
                0usize,
            )]
        };
        for (update, bytes) in [(true, 11), (false, 13)] {
            let mut tracker = RefusingTracker { update };
            let mut tracks = Vec::new();
            let r = Decoder::update_tracker_yolo_segdet(&mut tracker, 1, boxes(), &mut tracks);
            assert!(
                matches!(r, Err(DecoderError::AllocationFailed { bytes: b }) if b == bytes),
                "got {:?}",
                r.err()
            );
            let mut out = vec![boxes()[0].0];
            let r = Decoder::update_tracker(&mut tracker, 1, &mut out, &mut tracks);
            assert!(
                matches!(r, Err(DecoderError::AllocationFailed { bytes: b }) if b == bytes),
                "got {r:?}"
            );
        }
    }

    #[test]
    fn finish_tracked_yolo_segdet_with_masks_runs_mask_fn_and_keeps_boxes() {
        let mut tracker = PassthroughTracker;
        let mut output_boxes = Vec::new();
        let mut output_masks = Vec::new();
        let mut output_tracks = Vec::new();

        let boxes = vec![(
            DetectBox {
                bbox: BoundingBox::new(0.1, 0.2, 0.3, 0.4),
                score: 0.9,
                label: 1,
            },
            0usize,
        )];
        let mask: Array2<f32> = Array2::zeros((1, 4));
        let protos: Array3<f32> = Array3::zeros((4, 4, 4));

        let marker = Decoder::finish_tracked_yolo_segdet_with_masks(
            &mut tracker,
            42,
            boxes,
            mask.view(),
            protos.view(),
            &mut output_boxes,
            &mut output_masks,
            &mut output_tracks,
            |new_boxes, _mask, _protos, out_boxes, _out_masks| {
                assert_eq!(new_boxes.len(), 1);
                out_boxes.push(new_boxes[0].0);
                7u8
            },
        )
        .unwrap();

        assert_eq!(marker, 7);
        assert_eq!(output_boxes.len(), 1);
        assert_eq!(output_tracks.len(), 1);
        assert_eq!(output_tracks[0].last_updated, 42);
    }
}
