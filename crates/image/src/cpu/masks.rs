// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use super::CPUProcessor;
use crate::Result;
use edgefirst_tensor::DetectBox;
use edgefirst_tensor::{Segmentation, TensorMapTrait, TensorTrait};
use rayon::prelude::*;

/// Collects the results of an indexed parallel iterator in order.
trait TryCollectOrdered<T>: IndexedParallelIterator<Item = Result<T>> {
    /// The items in iteration order, or the error of the first failed item.
    ///
    /// # Errors
    ///
    /// The first item error by index, or
    /// [`Error::AllocationFailed`](crate::Error::AllocationFailed) when the
    /// output cannot be allocated.
    fn try_collect_ordered(self) -> Result<Vec<T>> {
        let mut results = edgefirst_tensor::alloc::try_vec_with_capacity(self.len())?;
        self.collect_into_vec(&mut results);
        let mut items = edgefirst_tensor::alloc::try_vec_with_capacity(results.len())?;
        for result in results {
            edgefirst_tensor::alloc::try_push(&mut items, result?)?;
        }
        Ok(items)
    }
}

impl<T: Send, I: IndexedParallelIterator<Item = Result<T>>> TryCollectOrdered<T> for I {}

impl CPUProcessor {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_modelpack_segmentation(
        &mut self,
        dst_w: usize,
        dst_h: usize,
        dst_rs: usize,
        dst_c: usize,
        dst_slice: &mut [u8],
        segmentation: &Segmentation,
        opacity: f32,
    ) -> Result<()> {
        let seg = &segmentation.segmentation;
        let [seg_height, seg_width, seg_classes] = *seg.shape() else {
            return Err(crate::Error::InvalidShape(format!(
                "segmentation must be [H, W, C], got {:?}",
                seg.shape()
            )));
        };
        let start_y = (dst_h as f32 * segmentation.ymin).round();
        let end_y = (dst_h as f32 * segmentation.ymax).round();
        let start_x = (dst_w as f32 * segmentation.xmin).round();
        let end_x = (dst_w as f32 * segmentation.xmax).round();

        let scale_x = (seg_width as f32 - 1.0) / ((end_x - start_x) - 1.0);
        let scale_y = (seg_height as f32 - 1.0) / ((end_y - start_y) - 1.0);

        let start_x_u = (start_x as usize).min(dst_w);
        let start_y_u = (start_y as usize).min(dst_h);
        let end_x_u = (end_x as usize).min(dst_w);
        let end_y_u = (end_y as usize).min(dst_h);

        // Per-pixel argmax over the class axis by a scan of the contiguous
        // `[H, W, C]` bytes; ties resolve to the lowest class index.
        if seg_classes > u16::MAX as usize {
            return Err(crate::Error::InvalidShape(format!(
                "semantic segmentation with {seg_classes} classes exceeds the \
                 u16 argmax index"
            )));
        }
        let seg_u8 = seg.as_typed::<u8>().ok_or_else(|| {
            crate::Error::InvalidShape(format!("segmentation must be U8, got {:?}", seg.dtype()))
        })?;
        let seg_map = seg_u8.map_read()?;
        let seg_flat = seg_map.as_slice();
        let mut argmax = super::filled(&[seg_height, seg_width], 0u16)?;
        for (px, out) in argmax.iter_mut().enumerate() {
            let row = &seg_flat[px * seg_classes..(px + 1) * seg_classes];
            let mut best = 0usize;
            let mut best_v = row[0];
            for (c, &v) in row.iter().enumerate().skip(1) {
                if v > best_v {
                    best_v = v;
                    best = c;
                }
            }
            *out = best as u16;
        }
        let get_value_at_nearest = |x: f32, y: f32| -> usize {
            let x = (x.round() as usize).min(seg_width - 1);
            let y = (y.round() as usize).min(seg_height - 1);
            argmax[y * seg_width + x] as usize
        };

        for y in start_y_u..end_y_u {
            for x in start_x_u..end_x_u {
                let seg_x = (x as f32 - start_x) * scale_x;
                let seg_y = (y as f32 - start_y) * scale_y;
                let label = get_value_at_nearest(seg_x, seg_y);

                if label == seg_classes - 1 {
                    continue;
                }

                let color = self.colors[label % self.colors.len()];

                let alpha = if opacity == 1.0 {
                    color[3] as u16
                } else {
                    (color[3] as f32 * opacity).round() as u16
                };

                let dst_index = (y * dst_rs) + (x * dst_c);
                for c in 0..3 {
                    dst_slice[dst_index + c] = ((color[c] as u16 * alpha
                        + dst_slice[dst_index + c] as u16 * (255 - alpha))
                        / 255) as u8;
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_yolo_segmentation(
        &mut self,
        dst_w: usize,
        dst_h: usize,
        dst_rs: usize,
        dst_c: usize,
        dst_slice: &mut [u8],
        segmentation: &Segmentation,
        class: usize,
        opacity: f32,
    ) -> Result<()> {
        let seg = &segmentation.segmentation;
        let [seg_height, seg_width, classes] = *seg.shape() else {
            return Err(crate::Error::InvalidShape(format!(
                "segmentation must be [H, W, C], got {:?}",
                seg.shape()
            )));
        };
        if classes != 1 {
            return Err(crate::Error::InvalidShape(format!(
                "instance mask must be [H, W, 1], got [{seg_height}, {seg_width}, {classes}]; \
                 a semantic mask cannot share a list with instance masks"
            )));
        }
        let seg_u8 = seg.as_typed::<u8>().ok_or_else(|| {
            crate::Error::InvalidShape(format!("segmentation must be U8, got {:?}", seg.dtype()))
        })?;
        let seg_map = seg_u8.map_read()?;
        let seg_flat = seg_map.as_slice();

        let start_y = (dst_h as f32 * segmentation.ymin).round();
        let end_y = (dst_h as f32 * segmentation.ymax).round();
        let start_x = (dst_w as f32 * segmentation.xmin).round();
        let end_x = (dst_w as f32 * segmentation.xmax).round();

        let scale_x = (seg_width as f32 - 1.0) / ((end_x - start_x) - 1.0);
        let scale_y = (seg_height as f32 - 1.0) / ((end_y - start_y) - 1.0);

        let start_x_u = (start_x as usize).min(dst_w);
        let start_y_u = (start_y as usize).min(dst_h);
        let end_x_u = (end_x as usize).min(dst_w);
        let end_y_u = (end_y as usize).min(dst_h);

        for y in start_y_u..end_y_u {
            for x in start_x_u..end_x_u {
                let seg_x = ((x as f32 - start_x) * scale_x) as usize;
                let seg_y = ((y as f32 - start_y) * scale_y) as usize;
                // Channel 0 of an `[H, W, C]` contiguous buffer is at
                // `(y * W + x) * C`. Out-of-range reads yield 0.
                let val = if seg_y < seg_height && seg_x < seg_width {
                    seg_flat[(seg_y * seg_width + seg_x) * classes]
                } else {
                    0
                };

                if val < 127 {
                    continue;
                }

                let color = self.colors[class % self.colors.len()];

                let alpha = if opacity == 1.0 {
                    color[3] as u16
                } else {
                    (color[3] as f32 * opacity).round() as u16
                };

                let dst_index = (y * dst_rs) + (x * dst_c);
                for c in 0..3 {
                    dst_slice[dst_index + c] = ((color[c] as u16 * alpha
                        + dst_slice[dst_index + c] as u16 * (255 - alpha))
                        / 255) as u8;
                }
            }
        }

        Ok(())
    }

    /// Draws each box's outline, `box_line_width` pixels thick, outside the
    /// box edges. The outline is blended over `dst_slice` with the colour's
    /// alpha scaled by `opacity`, as the mask fills are; each outline pixel
    /// is written once so a translucent outline has uniform coverage. The
    /// destination alpha channel is not touched.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_box(
        &mut self,
        dst_w: usize,
        dst_h: usize,
        dst_rs: usize,
        dst_c: usize,
        dst_slice: &mut [u8],
        detect: &[DetectBox],
        opacity: f32,
        color_mode: crate::ColorMode,
    ) -> Result<()> {
        let thickness = self.box_line_width;

        for (idx, d) in detect.iter().enumerate() {
            use edgefirst_tensor::BoundingBox;

            let color_index = color_mode.index(idx, d.label);
            let color = self.colors[color_index % self.colors.len()];
            let alpha = if opacity == 1.0 {
                color[3] as u16
            } else {
                (color[3] as f32 * opacity).round() as u16
            };
            if alpha == 0 {
                continue;
            }
            let mut fill = |y: usize, x_range: std::ops::Range<usize>| {
                let row = y * dst_rs;
                for x in x_range {
                    let index = row + x * dst_c;
                    let px = &mut dst_slice[index..index + 3];
                    if alpha == 255 {
                        px.copy_from_slice(&color[..3]);
                    } else {
                        for c in 0..3 {
                            px[c] = ((color[c] as u16 * alpha + px[c] as u16 * (255 - alpha)) / 255)
                                as u8;
                        }
                    }
                }
            };

            let bbox = d.bbox.to_canonical();
            let bbox = BoundingBox {
                xmin: bbox.xmin.clamp(0.0, 1.0),
                ymin: bbox.ymin.clamp(0.0, 1.0),
                xmax: bbox.xmax.clamp(0.0, 1.0),
                ymax: bbox.ymax.clamp(0.0, 1.0),
            };
            // The last column of the left line, the last row of the top line,
            // and the first column and row of the right and bottom lines. The
            // lines lie outside the box and may fall outside the image.
            let left = ((dst_w - 1) as f32 * bbox.xmin - 0.5).round() as i64;
            let top = ((dst_h - 1) as f32 * bbox.ymin - 0.5).round() as i64;
            let right = ((dst_w - 1) as f32 * bbox.xmax + 0.5).round() as i64;
            let bottom = ((dst_h - 1) as f32 * bbox.ymax + 0.5).round() as i64;
            let t = thickness as i64;
            let clip = |lo: i64, hi: i64, len: usize| {
                let len = len as i64;
                lo.clamp(0, len) as usize..hi.clamp(0, len) as usize
            };
            let full = clip(left + 1 - t, right + t, dst_w);

            for y in clip(top + 1 - t, top + 1, dst_h) {
                fill(y, full.clone());
            }
            // Left and right lines, between the top and bottom lines.
            for y in clip(top + 1, bottom, dst_h) {
                fill(y, clip(left + 1 - t, left + 1, dst_w));
                fill(y, clip(right, right + t, dst_w));
            }
            for y in clip(bottom, bottom + t, dst_h) {
                fill(y, full.clone());
            }
        }
        Ok(())
    }

    /// Materialize segmentation masks from proto data into `Vec<Segmentation>`.
    ///
    /// This is the CPU-side decode step of the hybrid mask rendering path: the
    /// returned masks go to
    /// [`draw_decoded_masks`](crate::ImageProcessorTrait::draw_decoded_masks) for GPU overlay.
    pub fn materialize_segmentations(
        &self,
        detect: &[crate::DetectBox],
        proto_data: &crate::ProtoData,
        content_region: Option<[f32; 4]>,
    ) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
        use edgefirst_tensor::{DType, TensorMapTrait, TensorTrait};

        let _span = tracing::trace_span!(
            "image.materialize_masks",
            mode = "proto",
            n_detections = detect.len(),
        )
        .entered();

        if detect.is_empty() {
            return Ok(Vec::new());
        }
        let proto_shape = proto_data.protos.shape();
        if proto_shape.len() != 3 {
            return Err(crate::Error::InvalidShape(format!(
                "protos tensor must be rank-3, got {proto_shape:?}"
            )));
        }
        // Interpret shape based on physical layout.
        let (proto_h, proto_w, num_protos) = match proto_data.layout {
            edgefirst_tensor::ProtoLayout::Nhwc => (proto_shape[0], proto_shape[1], proto_shape[2]),
            edgefirst_tensor::ProtoLayout::Nchw => (proto_shape[1], proto_shape[2], proto_shape[0]),
        };
        let coeff_shape = proto_data.mask_coefficients.shape();
        if coeff_shape.len() != 2 || coeff_shape[1] != num_protos {
            return Err(crate::Error::InvalidShape(format!(
                "mask_coefficients shape {coeff_shape:?} incompatible with protos \
                 {proto_shape:?} (expected [N, {num_protos}])"
            )));
        }
        if coeff_shape[0] == 0 {
            return Ok(Vec::new());
        }
        if coeff_shape[0] != detect.len() {
            return Err(crate::Error::Internal(format!(
                "mask_coefficients rows {} != detection count {}",
                coeff_shape[0],
                detect.len()
            )));
        }

        // Precompute inverse letterbox scale for output-coord conversion.
        let (lx0, inv_lw, ly0, inv_lh) = match content_region {
            Some([lx0, ly0, lx1, ly1]) => {
                let lw = lx1 - lx0;
                let lh = ly1 - ly0;
                (
                    lx0,
                    if lw > 0.0 { 1.0 / lw } else { 1.0 },
                    ly0,
                    if lh > 0.0 { 1.0 / lh } else { 1.0 },
                )
            }
            None => (0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32),
        };

        // Integer path: I8 coefficients and I8 protos with per-tensor
        // quantization use the all-integer kernel at proto resolution. Output
        // is binary {0, 255}. Other quantization modes continue to the f32
        // dequant path.
        if proto_data.mask_coefficients.dtype() == DType::I8
            && proto_data.protos.dtype() == DType::I8
        {
            let coeff_t = proto_data
                .mask_coefficients
                .as_typed::<i8>()
                .expect("I8 coefficients");
            let coeff_m = coeff_t.map_read()?;
            let coeff_quant = coeff_t.quantization()?.ok_or_else(|| {
                crate::Error::InvalidShape(
                    "I8 mask_coefficients require quantization metadata".into(),
                )
            })?;
            let proto_t = proto_data.protos.as_typed::<i8>().expect("I8 protos");
            let proto_m = proto_t.map_read()?;
            let proto_quant = proto_t.quantization()?.ok_or_else(|| {
                crate::Error::InvalidShape("I8 protos require quantization metadata".into())
            })?;
            match proto_segmentations_i8_i8(
                detect,
                coeff_m.as_slice(),
                coeff_quant,
                proto_m.as_slice(),
                proto_quant,
                proto_h,
                proto_w,
                num_protos,
                lx0,
                inv_lw,
                ly0,
                inv_lh,
                proto_data.layout,
            ) {
                Ok(result) => return Ok(result),
                Err(crate::Error::NotSupported(_)) => {
                    // Continues to the f32 dequant path below.
                }
                Err(e) => return Err(e),
            }
        }

        // i16×i8 integer path: i16 coefficients × i8 protos → i32 dot.
        if proto_data.mask_coefficients.dtype() == DType::I16
            && proto_data.protos.dtype() == DType::I8
        {
            let coeff_t = proto_data
                .mask_coefficients
                .as_typed::<i16>()
                .expect("I16 coefficients");
            let coeff_m = coeff_t.map_read()?;
            // The integer path needs coefficient quantization; without it the
            // f32 path below widens raw i16.
            if let Some(coeff_quant) = coeff_t.quantization()? {
                let proto_t = proto_data.protos.as_typed::<i8>().expect("I8 protos");
                let proto_m = proto_t.map_read()?;
                let proto_quant = proto_t.quantization()?.ok_or_else(|| {
                    crate::Error::InvalidShape("I8 protos require quantization metadata".into())
                })?;
                match proto_segmentations_i16_i8(
                    detect,
                    coeff_m.as_slice(),
                    coeff_quant,
                    proto_m.as_slice(),
                    proto_quant,
                    proto_h,
                    proto_w,
                    num_protos,
                    lx0,
                    inv_lw,
                    ly0,
                    inv_lh,
                    proto_data.layout,
                ) {
                    Ok(result) => return Ok(result),
                    Err(crate::Error::NotSupported(_)) => {
                        // Continues to the f32 dequant path below.
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        // Coefficients are F32, F16, I8 (raw, with quantization) or I16; they
        // are mapped and widened to f32 once, outside the loop.
        if proto_data.layout == edgefirst_tensor::ProtoLayout::Nchw
            && proto_data.protos.dtype() != DType::I8
        {
            return Err(crate::Error::NotSupported(
                "NCHW proto layout with non-I8 protos is not supported in the f32 fallback path"
                    .into(),
            ));
        }
        let coeff_f32_storage: Vec<f32>;
        let coeff_f32_slice: &[f32] = match proto_data.mask_coefficients.dtype() {
            DType::F32 => {
                let t = proto_data
                    .mask_coefficients
                    .as_typed::<f32>()
                    .expect("dtype matched F32");
                let m = t.map_read()?;
                coeff_f32_storage = edgefirst_tensor::alloc::try_to_vec(m.as_slice())?;
                &coeff_f32_storage[..]
            }
            DType::F16 => {
                let t = proto_data
                    .mask_coefficients
                    .as_typed::<half::f16>()
                    .expect("dtype matched F16");
                let m = t.map_read()?;
                coeff_f32_storage =
                    edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|v| v.to_f32()))?;
                &coeff_f32_storage[..]
            }
            DType::I8 => {
                let t = proto_data
                    .mask_coefficients
                    .as_typed::<i8>()
                    .expect("dtype matched I8");
                let m = t.map_read()?;
                coeff_f32_storage = if let Some(q) = t.quantization()? {
                    use edgefirst_tensor::QuantMode;
                    let (scale, zp) = match q.mode() {
                        QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
                        QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
                        other => {
                            return Err(crate::Error::NotSupported(format!(
                                "I8 mask_coefficients quantization mode {other:?} not supported"
                            )));
                        }
                    };
                    edgefirst_tensor::alloc::try_collect(
                        m.as_slice().iter().map(|&v| (v as f32 - zp) * scale),
                    )?
                } else {
                    edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|&v| v as f32))?
                };
                &coeff_f32_storage[..]
            }
            DType::I16 => {
                let t = proto_data
                    .mask_coefficients
                    .as_typed::<i16>()
                    .expect("dtype matched I16");
                let m = t.map_read()?;
                coeff_f32_storage = if let Some(q) = t.quantization()? {
                    use edgefirst_tensor::QuantMode;
                    let (scale, zp) = match q.mode() {
                        QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
                        QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
                        other => {
                            return Err(crate::Error::NotSupported(format!(
                                "I16 mask_coefficients quantization mode {other:?} not supported"
                            )));
                        }
                    };
                    edgefirst_tensor::alloc::try_collect(
                        m.as_slice().iter().map(|&v| (v as f32 - zp) * scale),
                    )?
                } else {
                    edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|&v| v as f32))?
                };
                &coeff_f32_storage[..]
            }
            other => {
                return Err(crate::Error::InvalidShape(format!(
                    "mask_coefficients dtype {other:?} not supported; expected F32, F16, I8, or I16"
                )));
            }
        };

        // Maps the proto tensor once, then dispatches per dtype to a helper that
        // runs the per-detection kernels in parallel.
        match proto_data.protos.dtype() {
            DType::I8 => {
                let t = proto_data
                    .protos
                    .as_typed::<i8>()
                    .expect("dtype matched I8");
                let quant = t.quantization()?.ok_or_else(|| {
                    crate::Error::InvalidShape("I8 protos require quantization metadata".into())
                })?;
                let m = t.map_read()?;
                let src_slice = m.as_slice();
                let nchw = proto_data.layout == edgefirst_tensor::ProtoLayout::Nchw;
                // The planes are read in place.
                let in_place = nchw
                    && matches!(
                        quant.mode(),
                        edgefirst_tensor::QuantMode::PerTensor { .. }
                            | edgefirst_tensor::QuantMode::PerTensorSymmetric { .. }
                    );
                let transposed_storage = if nchw && !in_place {
                    // Checks the proto geometry before the per-plane slice.
                    let hw = proto_h.checked_mul(proto_w).ok_or_else(|| {
                        crate::Error::InvalidShape(format!(
                            "proto plane size overflow (proto_h={proto_h}, proto_w={proto_w})"
                        ))
                    })?;
                    let need = hw.checked_mul(num_protos).ok_or_else(|| {
                        crate::Error::InvalidShape(format!(
                            "proto NCHW size overflow (hw={hw}, n={num_protos})"
                        ))
                    })?;
                    if src_slice.len() < need {
                        return Err(crate::Error::InvalidShape(format!(
                            "proto buffer {} bytes < {need} (proto_h={proto_h}, \
                                 proto_w={proto_w}, num_protos={num_protos})",
                            src_slice.len()
                        )));
                    }
                    let mut nhwc = super::filled(&[need], 0i8)?;
                    for c in 0..num_protos {
                        let plane = &src_slice[c * hw..(c + 1) * hw];
                        for px in 0..hw {
                            nhwc[px * num_protos + c] = plane[px];
                        }
                    }
                    Some(nhwc)
                } else {
                    None
                };
                let protos_slice = transposed_storage.as_deref().unwrap_or(src_slice);
                detect
                    .par_iter()
                    .enumerate()
                    .map(|(i, det)| {
                        let coeff = &coeff_f32_slice[i * num_protos..(i + 1) * num_protos];
                        let (x0, y0, x1, y1, roi_w, roi_h) =
                            bbox_to_proto_roi(det, proto_w, proto_h);
                        let mask = fused_dequant_dot_sign_i8_slice(
                            protos_slice,
                            coeff,
                            quant,
                            proto_h,
                            proto_w,
                            y0,
                            x0,
                            roi_h,
                            roi_w,
                            num_protos,
                            in_place,
                        )?;
                        seg_from_roi(
                            mask, x0, y0, x1, y1, proto_w, proto_h, lx0, inv_lw, ly0, inv_lh,
                        )
                    })
                    .try_collect_ordered()
            }
            DType::F32 => {
                let t = proto_data
                    .protos
                    .as_typed::<f32>()
                    .expect("dtype matched F32");
                let m = t.map_read()?;
                let protos_slice = m.as_slice();
                detect
                    .par_iter()
                    .enumerate()
                    .map(|(i, det)| {
                        let coeff = &coeff_f32_slice[i * num_protos..(i + 1) * num_protos];
                        let (x0, y0, x1, y1, roi_w, roi_h) =
                            bbox_to_proto_roi(det, proto_w, proto_h);
                        let mask = fused_dot_sign_f32_slice(
                            protos_slice,
                            coeff,
                            proto_h,
                            proto_w,
                            y0,
                            x0,
                            roi_h,
                            roi_w,
                            num_protos,
                        )?;
                        seg_from_roi(
                            mask, x0, y0, x1, y1, proto_w, proto_h, lx0, inv_lw, ly0, inv_lh,
                        )
                    })
                    .try_collect_ordered()
            }
            DType::F16 => {
                let t = proto_data
                    .protos
                    .as_typed::<half::f16>()
                    .expect("dtype matched F16");
                let m = t.map_read()?;
                let protos_slice = m.as_slice();
                detect
                    .par_iter()
                    .enumerate()
                    .map(|(i, det)| {
                        let coeff = &coeff_f32_slice[i * num_protos..(i + 1) * num_protos];
                        let (x0, y0, x1, y1, roi_w, roi_h) =
                            bbox_to_proto_roi(det, proto_w, proto_h);
                        let mask = fused_dot_sign_f16_slice(
                            protos_slice,
                            coeff,
                            proto_h,
                            proto_w,
                            y0,
                            x0,
                            roi_h,
                            roi_w,
                            num_protos,
                        )?;
                        seg_from_roi(
                            mask, x0, y0, x1, y1, proto_w, proto_h, lx0, inv_lw, ly0, inv_lh,
                        )
                    })
                    .try_collect_ordered()
            }
            other => Err(crate::Error::InvalidShape(format!(
                "proto tensor dtype {other:?} not supported"
            ))),
        }
    }

    /// Produce per-detection masks at `(width, height)` pixel resolution by
    /// upsampling the full proto plane once then cropping per bbox. Each
    /// `det.bbox` is assumed to be in model-input normalized coordinates
    /// (the convention used by the decoder output); when `letterbox` is
    /// `Some`, `(width, height)` are original-content pixel dims and the
    /// inverse letterbox transform is applied to both the bbox (for the
    /// crop region and returned `Segmentation` metadata) and each output
    /// pixel (for proto-plane sampling). Mask values are binary
    /// `uint8 {0, 255}` after thresholding sigmoid > 0.5.
    ///
    /// Used by [`ImageProcessor::materialize_masks`](crate::ImageProcessor::materialize_masks) when the caller selects
    /// [`MaskResolution::Scaled`](crate::MaskResolution::Scaled).
    pub fn materialize_scaled_segmentations(
        &self,
        detect: &[crate::DetectBox],
        proto_data: &crate::ProtoData,
        content_region: Option<[f32; 4]>,
        width: u32,
        height: u32,
    ) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
        use edgefirst_tensor::{DType, TensorMapTrait, TensorTrait};

        let _span = tracing::trace_span!(
            "image.materialize_masks",
            mode = "scaled",
            n_detections = detect.len(),
            width,
            height,
        )
        .entered();

        if detect.is_empty() {
            return Ok(Vec::new());
        }
        if width == 0 || height == 0 {
            return Err(crate::Error::InvalidShape(
                "Scaled mask width/height must be positive".into(),
            ));
        }
        let proto_shape = proto_data.protos.shape();
        if proto_shape.len() != 3 {
            return Err(crate::Error::InvalidShape(format!(
                "protos tensor must be rank-3, got {proto_shape:?}"
            )));
        }
        // Interpret shape based on physical layout.
        let (proto_h, proto_w, num_protos) = match proto_data.layout {
            edgefirst_tensor::ProtoLayout::Nhwc => (proto_shape[0], proto_shape[1], proto_shape[2]),
            edgefirst_tensor::ProtoLayout::Nchw => (proto_shape[1], proto_shape[2], proto_shape[0]),
        };
        let coeff_shape = proto_data.mask_coefficients.shape();
        if coeff_shape.len() != 2 || coeff_shape[1] != num_protos {
            return Err(crate::Error::InvalidShape(format!(
                "mask_coefficients shape {coeff_shape:?} incompatible with protos \
                 {proto_shape:?}"
            )));
        }
        if coeff_shape[0] == 0 {
            return Ok(Vec::new());
        }
        if coeff_shape[0] != detect.len() {
            return Err(crate::Error::Internal(format!(
                "mask_coefficients rows {} != detection count {}",
                coeff_shape[0],
                detect.len()
            )));
        }

        // Integer path: I8 coefficients and I8 protos use the all-integer kernel
        // (i8×i8→i32 dot product, sign-shortcut bilinear). Other quantization
        // modes continue to the f32 dequant path.
        if proto_data.mask_coefficients.dtype() == DType::I8
            && proto_data.protos.dtype() == DType::I8
        {
            let coeff_t = proto_data
                .mask_coefficients
                .as_typed::<i8>()
                .expect("I8 coefficients");
            let coeff_m = coeff_t.map_read()?;
            let coeff_quant = coeff_t.quantization()?.ok_or_else(|| {
                crate::Error::InvalidShape(
                    "I8 mask_coefficients require quantization metadata".into(),
                )
            })?;
            let proto_t = proto_data.protos.as_typed::<i8>().expect("I8 protos");
            let proto_m = proto_t.map_read()?;
            let proto_quant = proto_t.quantization()?.ok_or_else(|| {
                crate::Error::InvalidShape("I8 protos require quantization metadata".into())
            })?;
            match scaled_segmentations_i8_i8(
                detect,
                coeff_m.as_slice(),
                coeff_quant,
                proto_m.as_slice(),
                proto_quant,
                proto_h,
                proto_w,
                num_protos,
                content_region,
                width,
                height,
                proto_data.layout,
            ) {
                Ok(result) => return Ok(result),
                Err(crate::Error::NotSupported(_)) => {
                    // Continues to the f32 dequant path below.
                }
                Err(e) => return Err(e),
            }
        }

        // i16×i8 integer path: i16 coefficients × i8 protos.
        if proto_data.mask_coefficients.dtype() == DType::I16
            && proto_data.protos.dtype() == DType::I8
        {
            let coeff_t = proto_data
                .mask_coefficients
                .as_typed::<i16>()
                .expect("I16 coefficients");
            let coeff_m = coeff_t.map_read()?;
            // The integer path needs coefficient quantization; without it the
            // f32 path below widens raw i16.
            if let Some(coeff_quant) = coeff_t.quantization()? {
                let proto_t = proto_data.protos.as_typed::<i8>().expect("I8 protos");
                let proto_m = proto_t.map_read()?;
                let proto_quant = proto_t.quantization()?.ok_or_else(|| {
                    crate::Error::InvalidShape("I8 protos require quantization metadata".into())
                })?;
                match scaled_segmentations_i16_i8(
                    detect,
                    coeff_m.as_slice(),
                    coeff_quant,
                    proto_m.as_slice(),
                    proto_quant,
                    proto_h,
                    proto_w,
                    num_protos,
                    content_region,
                    width,
                    height,
                    proto_data.layout,
                ) {
                    Ok(result) => return Ok(result),
                    Err(crate::Error::NotSupported(_)) => {}
                    Err(e) => return Err(e),
                }
            }
        }

        // Widens coefficients to f32 for the float-path kernels.
        if proto_data.layout == edgefirst_tensor::ProtoLayout::Nchw
            && proto_data.protos.dtype() != DType::I8
        {
            return Err(crate::Error::NotSupported(
                "NCHW proto layout with non-I8 protos is not supported in the f32 fallback path"
                    .into(),
            ));
        }
        let coeff_f32: Vec<f32> = match proto_data.mask_coefficients.dtype() {
            DType::F32 => {
                let t = proto_data.mask_coefficients.as_typed::<f32>().expect("F32");
                let m = t.map_read()?;
                edgefirst_tensor::alloc::try_to_vec(m.as_slice())?
            }
            DType::F16 => {
                let t = proto_data
                    .mask_coefficients
                    .as_typed::<half::f16>()
                    .expect("F16");
                let m = t.map_read()?;
                edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|v| v.to_f32()))?
            }
            DType::I8 => {
                // Dequantize I8 coefficients to f32 for the float proto path.
                let t = proto_data.mask_coefficients.as_typed::<i8>().expect("I8");
                let m = t.map_read()?;
                let q = t.quantization()?.ok_or_else(|| {
                    crate::Error::InvalidShape(
                        "I8 mask_coefficients require quantization metadata".into(),
                    )
                })?;
                use edgefirst_tensor::QuantMode;
                let (scale, zp) = match q.mode() {
                    QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
                    QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
                    _ => {
                        return Err(crate::Error::NotSupported(
                            "per-channel mask_coefficients not supported".into(),
                        ))
                    }
                };
                edgefirst_tensor::alloc::try_collect(
                    m.as_slice().iter().map(|&v| (v as f32 - zp) * scale),
                )?
            }
            DType::I16 => {
                let t = proto_data.mask_coefficients.as_typed::<i16>().expect("I16");
                let m = t.map_read()?;
                if let Some(q) = t.quantization()? {
                    use edgefirst_tensor::QuantMode;
                    let (scale, zp) = match q.mode() {
                        QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
                        QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
                        other => {
                            return Err(crate::Error::NotSupported(format!(
                                "I16 mask_coefficients quantization mode {other:?} not supported"
                            )))
                        }
                    };
                    edgefirst_tensor::alloc::try_collect(
                        m.as_slice().iter().map(|&v| (v as f32 - zp) * scale),
                    )?
                } else {
                    edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|&v| v as f32))?
                }
            }
            other => {
                return Err(crate::Error::InvalidShape(format!(
                    "mask_coefficients dtype {other:?} not supported"
                )));
            }
        };

        match proto_data.protos.dtype() {
            DType::F32 => {
                let t = proto_data.protos.as_typed::<f32>().expect("F32");
                let m = t.map_read()?;
                scaled_segmentations_f32_slice(
                    detect,
                    &coeff_f32,
                    m.as_slice(),
                    proto_h,
                    proto_w,
                    num_protos,
                    content_region,
                    width,
                    height,
                )
            }
            DType::F16 => {
                let t = proto_data.protos.as_typed::<half::f16>().expect("F16");
                let m = t.map_read()?;
                scaled_segmentations_f16_slice(
                    detect,
                    &coeff_f32,
                    m.as_slice(),
                    proto_h,
                    proto_w,
                    num_protos,
                    content_region,
                    width,
                    height,
                )
            }
            DType::I8 => {
                let t = proto_data.protos.as_typed::<i8>().expect("I8");
                let m = t.map_read()?;
                let quant = t.quantization()?.ok_or_else(|| {
                    crate::Error::InvalidShape("I8 protos require quantization metadata".into())
                })?;
                let src_slice = m.as_slice();
                let transposed_storage = if proto_data.layout == edgefirst_tensor::ProtoLayout::Nchw
                {
                    // Checks the proto geometry before the per-plane slice.
                    let hw = proto_h.checked_mul(proto_w).ok_or_else(|| {
                        crate::Error::InvalidShape(format!(
                            "proto plane size overflow (proto_h={proto_h}, proto_w={proto_w})"
                        ))
                    })?;
                    let need = hw.checked_mul(num_protos).ok_or_else(|| {
                        crate::Error::InvalidShape(format!(
                            "proto NCHW size overflow (hw={hw}, n={num_protos})"
                        ))
                    })?;
                    if src_slice.len() < need {
                        return Err(crate::Error::InvalidShape(format!(
                            "proto buffer {} bytes < {need} (proto_h={proto_h}, \
                                 proto_w={proto_w}, num_protos={num_protos})",
                            src_slice.len()
                        )));
                    }
                    let mut nhwc = super::filled(&[need], 0i8)?;
                    for c in 0..num_protos {
                        let plane = &src_slice[c * hw..(c + 1) * hw];
                        for px in 0..hw {
                            nhwc[px * num_protos + c] = plane[px];
                        }
                    }
                    Some(nhwc)
                } else {
                    None
                };
                let protos_slice = transposed_storage.as_deref().unwrap_or(src_slice);
                scaled_segmentations_i8_slice(
                    detect,
                    &coeff_f32,
                    protos_slice,
                    proto_h,
                    proto_w,
                    num_protos,
                    quant,
                    content_region,
                    width,
                    height,
                )
            }
            other => Err(crate::Error::InvalidShape(format!(
                "proto tensor dtype {other:?} not supported"
            ))),
        }
    }
}

// =============================================================================
// Slice-native fused kernels.
//
// All kernels take row-major `[H, W, num_protos]` proto slices + `&[f32]`
// coefficients (widened once from the source dtype at the materialize entry
// point). Per-dtype variants exist for i8 (with on-the-fly dequant using a
// tensor-level `Quantization`), f32, and f16; f16 widens to f32 per-element
// at the FMA site via `half::f16::to_f32()`.
// =============================================================================

/// Materialise an ndarray mask into the [`TensorDyn`] that
/// [`Segmentation`] carries.
fn mask_to_tensor(mask: ndarray::ArrayView3<'_, u8>) -> Result<edgefirst_tensor::TensorDyn> {
    edgefirst_tensor::Tensor::from_arrayview3(mask)
        .map(edgefirst_tensor::TensorDyn::from)
        .map_err(|e| crate::Error::InvalidShape(format!("mask -> TensorDyn: {e}")))
}

/// Map a detection bbox in normalised letterboxed coords to its ROI in
/// the proto plane (floor xmin/ymin, ceil xmax/ymax, clamp to plane bounds).
/// Returns `(x0, y0, x1, y1, roi_w, roi_h)` where roi_w/h are at least 1.
fn bbox_to_proto_roi(
    det: &DetectBox,
    proto_w: usize,
    proto_h: usize,
) -> (usize, usize, usize, usize, usize, usize) {
    let bbox = det.bbox.to_canonical();
    let xmin = bbox.xmin.clamp(0.0, 1.0);
    let ymin = bbox.ymin.clamp(0.0, 1.0);
    let xmax = bbox.xmax.clamp(0.0, 1.0);
    let ymax = bbox.ymax.clamp(0.0, 1.0);
    let x0 = ((xmin * proto_w as f32) as usize).min(proto_w.saturating_sub(1));
    let y0 = ((ymin * proto_h as f32) as usize).min(proto_h.saturating_sub(1));
    let x1 = ((xmax * proto_w as f32).ceil() as usize).min(proto_w);
    let y1 = ((ymax * proto_h as f32).ceil() as usize).min(proto_h);
    let roi_w = x1.saturating_sub(x0).max(1);
    let roi_h = y1.saturating_sub(y0).max(1);
    (x0, y0, x1, y1, roi_w, roi_h)
}

/// The mask dot products shared with the decoder (`edgefirst_kernels::prim::neon_mask`).
#[cfg(target_arch = "aarch64")]
mod shared {
    use edgefirst_kernels::prim::neon_mask as nm;

    /// Logits per kernel call: one stack buffer.
    const CHUNK: usize = 64;

    /// Whether the exact i8 x i8 kernel takes these zero points and channel count.
    pub(super) fn i8_ok(zp_c: i32, zp_p: i32, k: usize) -> bool {
        (-128..=127).contains(&zp_c) && (-128..=127).contains(&zp_p) && k <= nm::MAX_K
    }

    /// The exact `Σ (c − zp_c)(p − zp_p)` of every NHWC pixel of `px` into `dst`.
    ///
    /// # Safety
    /// `dotprod` must be true only when FEAT_DotProd was detected at run time.
    pub(super) unsafe fn dot_i8(
        dotprod: bool,
        coeff: &[i8],
        zp_c: i32,
        px: &[i8],
        zp_p: i32,
        dst: &mut [i32],
    ) -> bool {
        // SAFETY: NEON is part of the aarch64 baseline; the caller vouches for `dotprod`.
        unsafe {
            if dotprod {
                nm::mask_dot8_nhwc_dotprod(coeff, zp_c, px, zp_p, dst)
            } else {
                nm::mask_dot8_nhwc_neon(coeff, zp_c, px, zp_p, dst)
            }
        }
    }

    /// The exact `Σ (c − zp_c)(p − zp_p)` of every pixel of a row of NCHW `planes`, `stride`
    /// apart, into `dst`.
    pub(super) fn dot_i8_nchw(
        coeff: &[i8],
        zp_c: i32,
        planes: &[i8],
        stride: usize,
        zp_p: i32,
        dst: &mut [i32],
    ) -> bool {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { nm::mask_dot8_nchw_neon(coeff, zp_c, planes, stride, zp_p, dst) }
    }

    /// Whether the exact wide kernel takes these i16 x i8 zero points and channel count.
    pub(super) fn i16_ok(zp_c: i32, zp_p: i32, k: usize) -> bool {
        i16::try_from(zp_c).is_ok() && i8::try_from(zp_p).is_ok() && k <= nm::MAX_K
    }

    /// The exact `Σ (c − zp_c)(p − zp_p)` of every NHWC pixel of `px`, rounded to f32, into `dst`.
    pub(super) fn dot_i16(coeff: &[i16], zp_c: i32, px: &[i8], zp_p: i32, dst: &mut [f32]) -> bool {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { nm::mask_dot_wide_nhwc_neon(coeff, zp_c, px, zp_p, dst) }
    }

    /// `Σ c·p` in f32 of every NHWC pixel of `px` into `dst`.
    pub(super) fn dot_f32<P: nm::MaskFloatIn>(coeff: &[f32], px: &[P], dst: &mut [f32]) -> bool {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { nm::mask_dot_f32_nhwc_neon(coeff, px, dst) }
    }

    /// Sets `out` (rows of `roi_w`) to 255 where a crop pixel's logit exceeds `bias`;
    /// `dot(y, x, logits)` writes the logits of row `y` from column `x` on.
    pub(super) fn sign_rows<L: Copy + Default + PartialOrd>(
        out: &mut [u8],
        roi_w: usize,
        bias: L,
        mut dot: impl FnMut(usize, usize, &mut [L]) -> bool,
    ) -> bool {
        let mut buf = [L::default(); CHUNK];
        for (y, row) in out.chunks_exact_mut(roi_w.max(1)).enumerate() {
            let mut x = 0;
            for chunk in row.chunks_mut(CHUNK) {
                let logits = &mut buf[..chunk.len()];
                if !dot(y, x, logits) {
                    return false;
                }
                for (o, &v) in chunk.iter_mut().zip(logits.iter()) {
                    if v > bias {
                        *o = 255;
                    }
                }
                x += chunk.len();
            }
        }
        true
    }

    /// [`sign_rows`] of `Σ c·p > bias` over a crop of NCHW `protos`, planes `stride` apart;
    /// `Ok(None)` when the crop leaves `protos`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sign_f32_nchw<P: nm::MaskFloatIn>(
        protos: &[P],
        coeff: &[f32],
        bias: f32,
        proto_w: usize,
        stride: usize,
        y0: usize,
        x0: usize,
        roi_h: usize,
        roi_w: usize,
    ) -> crate::Result<Option<ndarray::Array3<u8>>> {
        let mut out = super::super::filled(&[roi_h, roi_w], 0u8)?;
        let ok = sign_rows(&mut out, roi_w, bias, |y, x, d: &mut [f32]| {
            protos.get((y0 + y) * proto_w + x0 + x..).is_some_and(|p| {
                // SAFETY: NEON is part of the aarch64 baseline.
                unsafe { nm::mask_dot_f32_nchw_neon(coeff, p, stride, d) }
            })
        });
        Ok(ok
            .then(|| ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), out).ok())
            .flatten())
    }

    /// [`sign_rows`] of `Σ c·p > bias` over an NHWC crop of `protos`; `Ok(None)` when the crop
    /// leaves `protos`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sign_f32<P: nm::MaskFloatIn>(
        protos: &[P],
        coeff: &[f32],
        bias: f32,
        proto_w: usize,
        y0: usize,
        x0: usize,
        roi_h: usize,
        roi_w: usize,
        k: usize,
    ) -> crate::Result<Option<ndarray::Array3<u8>>> {
        let mut out = super::super::filled(&[roi_h, roi_w], 0u8)?;
        let ok = sign_rows(&mut out, roi_w, bias, |y, x, d: &mut [f32]| {
            let base = ((y0 + y) * proto_w + x0 + x) * k;
            protos
                .get(base..base + d.len() * k)
                .is_some_and(|p| dot_f32(coeff, p, d))
        });
        Ok(ok
            .then(|| ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), out).ok())
            .flatten())
    }
}

/// Whether the shared exact i8 x i8 kernel serves this call.
#[cfg(target_arch = "aarch64")]
fn shared_i8(zp_c: i32, zp_p: i32, k: usize, layout: edgefirst_tensor::ProtoLayout) -> bool {
    layout == edgefirst_tensor::ProtoLayout::Nhwc && shared::i8_ok(zp_c, zp_p, k)
}

/// Whether the shared exact i8 x i8 kernel serves this call.
#[cfg(not(target_arch = "aarch64"))]
fn shared_i8(_: i32, _: i32, _: usize, _: edgefirst_tensor::ProtoLayout) -> bool {
    false
}

/// Whether the shared exact i8 x i8 kernels serve this call in either proto layout.
#[cfg(target_arch = "aarch64")]
fn shared_i8_any_layout(zp_c: i32, zp_p: i32, k: usize) -> bool {
    shared::i8_ok(zp_c, zp_p, k)
}

/// Whether the shared exact i8 x i8 kernels serve this call in either proto layout.
#[cfg(not(target_arch = "aarch64"))]
fn shared_i8_any_layout(_: i32, _: i32, _: usize) -> bool {
    false
}

/// Whether the shared exact wide kernel serves this i16 x i8 sign-only call: NHWC protos with a
/// coefficient zero point.
#[cfg(target_arch = "aarch64")]
fn shared_i16(zp_c: i32, zp_p: i32, k: usize, layout: edgefirst_tensor::ProtoLayout) -> bool {
    zp_c != 0 && layout == edgefirst_tensor::ProtoLayout::Nhwc && shared::i16_ok(zp_c, zp_p, k)
}

/// Whether the shared exact wide kernel serves this i16 x i8 sign-only call.
#[cfg(not(target_arch = "aarch64"))]
fn shared_i16(_: i32, _: i32, _: usize, _: edgefirst_tensor::ProtoLayout) -> bool {
    false
}

/// Build a `Segmentation` from a per-detection mask + the ROI bounds in
/// proto coords. Applies the inverse letterbox transform to express the
/// segmentation bbox in original-image-content normalised space.
#[allow(clippy::too_many_arguments)]
fn seg_from_roi(
    mask: ndarray::Array3<u8>,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    proto_w: usize,
    proto_h: usize,
    lx0: f32,
    inv_lw: f32,
    ly0: f32,
    inv_lh: f32,
) -> Result<Segmentation> {
    let seg_xmin = ((x0 as f32 / proto_w as f32) - lx0) * inv_lw;
    let seg_ymin = ((y0 as f32 / proto_h as f32) - ly0) * inv_lh;
    let seg_xmax = ((x1 as f32 / proto_w as f32) - lx0) * inv_lw;
    let seg_ymax = ((y1 as f32 / proto_h as f32) - ly0) * inv_lh;
    Ok(Segmentation {
        xmin: seg_xmin.clamp(0.0, 1.0),
        ymin: seg_ymin.clamp(0.0, 1.0),
        xmax: seg_xmax.clamp(0.0, 1.0),
        ymax: seg_ymax.clamp(0.0, 1.0),
        segmentation: mask_to_tensor(mask.view())?,
    })
}

// =============================================================================
// Integer-domain proto-resolution kernel: i8 coefficients × i8 protos → i32
// → sign threshold → binary {0, 255}.
// =============================================================================

/// Proto-resolution mask materialization using integer-domain math.
///
/// For each detection, computes the i8×i8 dot product at every proto-ROI pixel,
/// applies the zero-point correction, and thresholds at sign(logit) → {0, 255}.
/// Supports both NHWC and NCHW proto layouts.
#[allow(clippy::too_many_arguments)]
fn proto_segmentations_i8_i8(
    detect: &[crate::DetectBox],
    coeff_all: &[i8],
    coeff_quant: &edgefirst_tensor::Quantization,
    protos: &[i8],
    proto_quant: &edgefirst_tensor::Quantization,
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    lx0: f32,
    inv_lw: f32,
    ly0: f32,
    inv_lh: f32,
    layout: edgefirst_tensor::ProtoLayout,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    use edgefirst_tensor::QuantMode;

    let _span = tracing::trace_span!(
        "image.materialize_masks.kernel_i8",
        n = detect.len(),
        proto_h,
        proto_w,
        num_protos,
        ?layout,
    )
    .entered();

    let zp_c: i32 = match coeff_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel coeff quantization not supported on proto-res i8 path".into(),
            ))
        }
    };
    let zp_p: i32 = match proto_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel proto quantization not supported on proto-res i8 path".into(),
            ))
        }
    };

    let hw = proto_h * proto_w;
    let use_shared = shared_i8_any_layout(zp_c, zp_p, num_protos);

    // Precompute per-pixel proto sums for zero-point correction.
    let proto_sums: Vec<i32> = if zp_c != 0 && !use_shared {
        match layout {
            edgefirst_tensor::ProtoLayout::Nhwc => {
                edgefirst_tensor::alloc::try_collect((0..hw).map(|px_idx| {
                    let base = px_idx * num_protos;
                    protos[base..base + num_protos]
                        .iter()
                        .map(|&v| v as i32)
                        .sum()
                }))?
            }
            edgefirst_tensor::ProtoLayout::Nchw => {
                let mut sums = super::filled(&[hw], 0i32)?;
                for c in 0..num_protos {
                    let plane = &protos[c * hw..];
                    for (px, s) in sums.iter_mut().enumerate() {
                        *s += plane[px] as i32;
                    }
                }
                sums
            }
        }
    } else {
        Vec::new()
    };

    #[cfg(target_arch = "aarch64")]
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    // `logits` is the scalar loop's buffer, one per worker.
    let segment = |logits: &mut Vec<i32>, (i, det): (usize, &crate::DetectBox)| {
        let coeff = &coeff_all[i * num_protos..(i + 1) * num_protos];
        let (x0, y0, x1, y1, roi_w, roi_h) = bbox_to_proto_roi(det, proto_w, proto_h);

        // Per-detection bias: zp_p·Σc_raw - N·zp_c·zp_p
        let coeff_sum: i32 = coeff.iter().map(|&c| c as i32).sum();
        let bias = zp_p * coeff_sum - (num_protos as i32) * zp_c * zp_p;

        let mut mask_buf = super::filled(&[roi_h, roi_w], 0u8)?;

        match layout {
            edgefirst_tensor::ProtoLayout::Nhwc => {
                if use_shared {
                    #[cfg(target_arch = "aarch64")]
                    {
                        let ok = shared::sign_rows(&mut mask_buf, roi_w, 0, |y, x, d| {
                            let base = ((y0 + y) * proto_w + x0 + x) * num_protos;
                            protos
                                .get(base..base + d.len() * num_protos)
                                .is_some_and(|p| {
                                    // SAFETY: `dotprod` comes from runtime detection.
                                    unsafe { shared::dot_i8(dotprod, coeff, zp_c, p, zp_p, d) }
                                })
                        });
                        if !ok {
                            return Err(crate::Error::InvalidShape(
                                "proto crop outside the proto buffer".into(),
                            ));
                        }
                    }
                } else {
                    logits.clear();
                    edgefirst_tensor::alloc::try_resize(
                        logits,
                        super::alloc_len(&[roi_h, roi_w])?,
                        0,
                    )?;
                    let crop = NhwcCrop {
                        proto_w,
                        num_protos,
                        x0,
                        y0,
                        roi_w,
                    };
                    nhwc_i8_logits_scalar(coeff, zp_c, protos, zp_p, &proto_sums, crop, logits);
                    for (m, &l) in mask_buf.iter_mut().zip(logits.iter()) {
                        if l > 0 {
                            *m = 255;
                        }
                    }
                }
            }
            edgefirst_tensor::ProtoLayout::Nchw if use_shared => {
                #[cfg(target_arch = "aarch64")]
                {
                    let ok = shared::sign_rows(&mut mask_buf, roi_w, 0, |y, x, d| {
                        protos
                            .get((y0 + y) * proto_w + x0 + x..)
                            .is_some_and(|p| shared::dot_i8_nchw(coeff, zp_c, p, hw, zp_p, d))
                    });
                    if !ok {
                        return Err(crate::Error::InvalidShape(
                            "proto crop outside the proto buffer".into(),
                        ));
                    }
                }
            }
            edgefirst_tensor::ProtoLayout::Nchw => {
                // Channel-major accumulation: for each channel, accumulate
                // coeff[c] * proto[c, py, px] across the ROI.
                let mut accum = super::filled(&[roi_h, roi_w], 0i32)?;
                for c in 0..num_protos {
                    let plane = &protos[c * hw..];
                    let coeff_c = coeff[c] as i32;
                    for ly in 0..roi_h {
                        let py = y0 + ly;
                        let row_start = py * proto_w + x0;
                        let out_row_start = ly * roi_w;
                        for lx in 0..roi_w {
                            accum[out_row_start + lx] += coeff_c * plane[row_start + lx] as i32;
                        }
                    }
                }
                // Apply zero-point correction and threshold.
                for ly in 0..roi_h {
                    let py = y0 + ly;
                    for lx in 0..roi_w {
                        let idx = ly * roi_w + lx;
                        let correction = if zp_c != 0 {
                            zp_c * proto_sums[py * proto_w + x0 + lx]
                        } else {
                            0
                        };
                        let logit = accum[idx] - correction - bias;
                        if logit > 0 {
                            mask_buf[idx] = 255;
                        }
                    }
                }
            }
        }

        let mask = ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), mask_buf)
            .expect("mask_buf length matches roi_h * roi_w");
        seg_from_roi(
            mask, x0, y0, x1, y1, proto_w, proto_h, lx0, inv_lw, ly0, inv_lh,
        )
    };
    let detections = detect.par_iter().enumerate();
    if use_shared {
        detections
            .map(|d| segment(&mut Vec::new(), d))
            .try_collect_ordered()
    } else {
        detections.map_init(Vec::new, segment).try_collect_ordered()
    }
}

#[allow(clippy::too_many_arguments)]
fn proto_segmentations_i16_i8(
    detect: &[crate::DetectBox],
    coeff_all: &[i16],
    coeff_quant: &edgefirst_tensor::Quantization,
    protos: &[i8],
    proto_quant: &edgefirst_tensor::Quantization,
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    lx0: f32,
    inv_lw: f32,
    ly0: f32,
    inv_lh: f32,
    layout: edgefirst_tensor::ProtoLayout,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    use edgefirst_tensor::QuantMode;

    let _span = tracing::trace_span!(
        "image.materialize_masks.kernel_i16xi8",
        n = detect.len(),
        proto_h,
        proto_w,
        num_protos,
        ?layout,
    )
    .entered();

    let zp_c: i32 = match coeff_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel coeff quantization not supported on proto-res i16 path".into(),
            ))
        }
    };
    let zp_p: i32 = match proto_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel proto quantization not supported on proto-res i8 path".into(),
            ))
        }
    };

    let hw = proto_h * proto_w;
    let use_shared = shared_i16(zp_c, zp_p, num_protos, layout);

    // Precompute per-pixel proto sums for zero-point correction.
    let proto_sums: Vec<i32> = if zp_c != 0 && !use_shared {
        match layout {
            edgefirst_tensor::ProtoLayout::Nhwc => {
                edgefirst_tensor::alloc::try_collect((0..hw).map(|px_idx| {
                    let base = px_idx * num_protos;
                    protos[base..base + num_protos]
                        .iter()
                        .map(|&v| v as i32)
                        .sum()
                }))?
            }
            edgefirst_tensor::ProtoLayout::Nchw => {
                let mut sums = super::filled(&[hw], 0i32)?;
                for c in 0..num_protos {
                    let plane = &protos[c * hw..];
                    for (px, s) in sums.iter_mut().enumerate() {
                        *s += plane[px] as i32;
                    }
                }
                sums
            }
        }
    } else {
        Vec::new()
    };

    detect
        .par_iter()
        .enumerate()
        .map(|(i, det)| {
            let coeff = &coeff_all[i * num_protos..(i + 1) * num_protos];
            let (x0, y0, x1, y1, roi_w, roi_h) = bbox_to_proto_roi(det, proto_w, proto_h);

            // Per-detection bias: zp_p·Σc_raw - N·zp_c·zp_p
            let coeff_sum: i32 = coeff.iter().map(|&c| c as i32).sum();
            let bias = zp_p * coeff_sum - (num_protos as i32) * zp_c * zp_p;

            let mut mask_buf = super::filled(&[roi_h, roi_w], 0u8)?;

            match layout {
                edgefirst_tensor::ProtoLayout::Nhwc if use_shared => {
                    #[cfg(target_arch = "aarch64")]
                    {
                        let ok = shared::sign_rows(&mut mask_buf, roi_w, 0.0, |y, x, d| {
                            let base = ((y0 + y) * proto_w + x0 + x) * num_protos;
                            protos
                                .get(base..base + d.len() * num_protos)
                                .is_some_and(|p| shared::dot_i16(coeff, zp_c, p, zp_p, d))
                        });
                        if !ok {
                            return Err(crate::Error::InvalidShape(
                                "proto crop outside the proto buffer".into(),
                            ));
                        }
                    }
                }
                edgefirst_tensor::ProtoLayout::Nhwc => {
                    let stride_y = proto_w * num_protos;
                    #[cfg(target_arch = "aarch64")]
                    {
                        for ly in 0..roi_h {
                            let py = y0 + ly;
                            let row_base = py * stride_y + x0 * num_protos;
                            for lx in 0..roi_w {
                                let pix_base = row_base + lx * num_protos;
                                let proto_px = &protos[pix_base..pix_base + num_protos];
                                let raw_dot = unsafe {
                                    dot_i16_i8_neon(coeff.as_ptr(), proto_px.as_ptr(), num_protos)
                                };
                                let correction = if zp_c != 0 {
                                    zp_c * proto_sums[py * proto_w + x0 + lx]
                                } else {
                                    0
                                };
                                let logit = raw_dot - correction - bias;
                                if logit > 0 {
                                    mask_buf[ly * roi_w + lx] = 255;
                                }
                            }
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        for ly in 0..roi_h {
                            let py = y0 + ly;
                            let row_base = py * stride_y + x0 * num_protos;
                            for lx in 0..roi_w {
                                let pix_base = row_base + lx * num_protos;
                                let proto_px = &protos[pix_base..pix_base + num_protos];
                                let raw_dot = dot_i16_i8_scalar(coeff, proto_px, num_protos);
                                let correction = if zp_c != 0 {
                                    zp_c * proto_sums[py * proto_w + x0 + lx]
                                } else {
                                    0
                                };
                                let logit = raw_dot - correction - bias;
                                if logit > 0 {
                                    mask_buf[ly * roi_w + lx] = 255;
                                }
                            }
                        }
                    }
                }
                edgefirst_tensor::ProtoLayout::Nchw => {
                    // Channel-major accumulation: for each channel, accumulate
                    // coeff[c] * proto[c, py, px] across the ROI.
                    let mut accum = super::filled(&[roi_h, roi_w], 0i32)?;
                    for c in 0..num_protos {
                        let plane = &protos[c * hw..];
                        let coeff_c = coeff[c] as i32;
                        for ly in 0..roi_h {
                            let py = y0 + ly;
                            let row_start = py * proto_w + x0;
                            let out_row_start = ly * roi_w;
                            for lx in 0..roi_w {
                                accum[out_row_start + lx] += coeff_c * plane[row_start + lx] as i32;
                            }
                        }
                    }
                    // Apply zero-point correction and threshold.
                    for ly in 0..roi_h {
                        let py = y0 + ly;
                        for lx in 0..roi_w {
                            let idx = ly * roi_w + lx;
                            let correction = if zp_c != 0 {
                                zp_c * proto_sums[py * proto_w + x0 + lx]
                            } else {
                                0
                            };
                            let logit = accum[idx] - correction - bias;
                            if logit > 0 {
                                mask_buf[idx] = 255;
                            }
                        }
                    }
                }
            }

            let mask = ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), mask_buf)
                .expect("mask_buf length matches roi_h * roi_w");
            seg_from_roi(
                mask, x0, y0, x1, y1, proto_w, proto_h, lx0, inv_lw, ly0, inv_lh,
            )
        })
        .try_collect_ordered()
}

// =============================================================================
// Sign-threshold proto-resolution kernels (f32/f16/i8 protos with f32 coeffs).
//
// sign(dot) > 0 ⟺ sigmoid(dot) > 0.5.
// =============================================================================

/// f32 protos × f32 coefficients → sign threshold → binary {0, 255}.
#[allow(clippy::too_many_arguments)]
fn fused_dot_sign_f32_slice(
    protos: &[f32],
    coeff: &[f32],
    _proto_h: usize,
    proto_w: usize,
    y0: usize,
    x0: usize,
    roi_h: usize,
    roi_w: usize,
    num_protos: usize,
) -> crate::Result<ndarray::Array3<u8>> {
    #[cfg(target_arch = "aarch64")]
    if let Some(mask) = shared::sign_f32(
        protos, coeff, 0.0, proto_w, y0, x0, roi_h, roi_w, num_protos,
    )? {
        return Ok(mask);
    }
    let stride_y = proto_w * num_protos;
    let mut mask_buf = super::filled(&[roi_h, roi_w], 0u8)?;
    for y in 0..roi_h {
        let row_base = (y0 + y) * stride_y + x0 * num_protos;
        let out_row = &mut mask_buf[y * roi_w..(y + 1) * roi_w];
        for (x, out_px) in out_row.iter_mut().enumerate() {
            let base = row_base + x * num_protos;
            let mut acc = 0.0_f32;
            let mut k = 0;
            let chunks = num_protos / 4;
            for _ in 0..chunks {
                acc += coeff[k] * protos[base + k]
                    + coeff[k + 1] * protos[base + k + 1]
                    + coeff[k + 2] * protos[base + k + 2]
                    + coeff[k + 3] * protos[base + k + 3];
                k += 4;
            }
            while k < num_protos {
                acc += coeff[k] * protos[base + k];
                k += 1;
            }
            if acc > 0.0 {
                *out_px = 255;
            }
        }
    }
    Ok(ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), mask_buf)
        .expect("mask_buf length matches roi_h * roi_w"))
}

/// f16 protos × f32 coefficients → sign threshold → binary {0, 255}.
///
/// Two code paths:
///
/// 1. **x86_64 + F16C + FMA** — explicit intrinsic kernel using
///    `_mm256_cvtph_ps` (8-lane f16→f32 widening) + `_mm256_fmadd_ps`.
///
/// 2. **Scalar fallback** — loop-unrolled by 4 with `half::f16::to_f32()`.
#[allow(clippy::too_many_arguments)]
fn fused_dot_sign_f16_slice(
    protos: &[half::f16],
    coeff: &[f32],
    _proto_h: usize,
    proto_w: usize,
    y0: usize,
    x0: usize,
    roi_h: usize,
    roi_w: usize,
    num_protos: usize,
) -> crate::Result<ndarray::Array3<u8>> {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    {
        // SAFETY: target-feature gates guarantee F16C + FMA support.
        unsafe {
            fused_dot_sign_f16_slice_f16c(protos, coeff, proto_w, y0, x0, roi_h, roi_w, num_protos)
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "f16c",
        target_feature = "fma"
    )))]
    {
        #[cfg(target_arch = "aarch64")]
        if let Some(mask) = shared::sign_f32(
            protos, coeff, 0.0, proto_w, y0, x0, roi_h, roi_w, num_protos,
        )? {
            return Ok(mask);
        }
        fused_dot_sign_f16_slice_scalar(protos, coeff, proto_w, y0, x0, roi_h, roi_w, num_protos)
    }
}

/// Scalar f16 sign-threshold kernel — loop-unrolled by 4.
#[allow(clippy::too_many_arguments)]
fn fused_dot_sign_f16_slice_scalar(
    protos: &[half::f16],
    coeff: &[f32],
    proto_w: usize,
    y0: usize,
    x0: usize,
    roi_h: usize,
    roi_w: usize,
    num_protos: usize,
) -> crate::Result<ndarray::Array3<u8>> {
    let stride_y = proto_w * num_protos;
    let mut mask_buf = super::filled(&[roi_h, roi_w], 0u8)?;
    for y in 0..roi_h {
        let row_base = (y0 + y) * stride_y + x0 * num_protos;
        let out_row = &mut mask_buf[y * roi_w..(y + 1) * roi_w];
        for (x, out_px) in out_row.iter_mut().enumerate() {
            let base = row_base + x * num_protos;
            let mut acc = 0.0_f32;
            let mut k = 0;
            let chunks = num_protos / 4;
            for _ in 0..chunks {
                acc += coeff[k] * protos[base + k].to_f32()
                    + coeff[k + 1] * protos[base + k + 1].to_f32()
                    + coeff[k + 2] * protos[base + k + 2].to_f32()
                    + coeff[k + 3] * protos[base + k + 3].to_f32();
                k += 4;
            }
            while k < num_protos {
                acc += coeff[k] * protos[base + k].to_f32();
                k += 1;
            }
            if acc > 0.0 {
                *out_px = 255;
            }
        }
    }
    Ok(ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), mask_buf)
        .expect("mask_buf length matches roi_h * roi_w"))
}

/// x86_64 F16C + FMA intrinsic kernel for f16 sign-threshold.
///
/// Uses `_mm256_cvtph_ps` for hardware 8-lane f16→f32 widening and
/// `_mm256_fmadd_ps` for fused multiply-add. Only the sign of the
/// accumulated dot product is checked.
///
/// # Safety
///
/// Caller must ensure the target CPU supports F16C + FMA.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "f16c",
    target_feature = "fma"
))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "f16c,fma,avx")]
unsafe fn fused_dot_sign_f16_slice_f16c(
    protos: &[half::f16],
    coeff: &[f32],
    proto_w: usize,
    y0: usize,
    x0: usize,
    roi_h: usize,
    roi_w: usize,
    num_protos: usize,
) -> crate::Result<ndarray::Array3<u8>> {
    unsafe {
        use core::arch::x86_64::{
            _mm256_castps256_ps128, _mm256_cvtph_ps, _mm256_extractf128_ps, _mm256_fmadd_ps,
            _mm256_loadu_ps, _mm256_setzero_ps, _mm_add_ps, _mm_cvtss_f32, _mm_hadd_ps,
            _mm_loadu_si128,
        };

        let stride_y = proto_w * num_protos;
        let chunks8 = num_protos / 8;
        let mut mask_buf = super::filled(&[roi_h, roi_w], 0u8)?;

        for y in 0..roi_h {
            let row_base = (y0 + y) * stride_y + x0 * num_protos;
            let out_row = &mut mask_buf[y * roi_w..(y + 1) * roi_w];
            for (x, out_px) in out_row.iter_mut().enumerate() {
                let base = row_base + x * num_protos;
                let mut acc_v = _mm256_setzero_ps();
                let mut k = 0;
                for _ in 0..chunks8 {
                    let p_ptr = protos
                        .as_ptr()
                        .add(base + k)
                        .cast::<core::arch::x86_64::__m128i>();
                    let raw = _mm_loadu_si128(p_ptr);
                    let widened = _mm256_cvtph_ps(raw);
                    let coeffs_v = _mm256_loadu_ps(coeff.as_ptr().add(k));
                    acc_v = _mm256_fmadd_ps(coeffs_v, widened, acc_v);
                    k += 8;
                }
                // Horizontal reduce 8 → 1.
                let lo = _mm256_castps256_ps128(acc_v);
                let hi = _mm256_extractf128_ps::<1>(acc_v);
                let sum4 = _mm_add_ps(lo, hi);
                let sum2 = _mm_hadd_ps(sum4, sum4);
                let sum1 = _mm_hadd_ps(sum2, sum2);
                let mut acc = _mm_cvtss_f32(sum1);

                // Scalar tail for num_protos % 8.
                while k < num_protos {
                    acc += coeff[k] * protos[base + k].to_f32();
                    k += 1;
                }

                if acc > 0.0 {
                    *out_px = 255;
                }
            }
        }
        Ok(ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), mask_buf)
            .expect("mask_buf length matches roi_h * roi_w"))
    }
}

/// i8 protos (with quant) × f32 coefficients → sign threshold → binary {0, 255}.
/// Used for per-channel quant and mixed-dtype cases.
#[allow(clippy::too_many_arguments)]
fn fused_dequant_dot_sign_i8_slice(
    protos: &[i8],
    coeff: &[f32],
    quant: &edgefirst_tensor::Quantization,
    proto_h: usize,
    proto_w: usize,
    y0: usize,
    x0: usize,
    roi_h: usize,
    roi_w: usize,
    num_protos: usize,
    nchw: bool,
) -> crate::Result<ndarray::Array3<u8>> {
    use edgefirst_tensor::QuantMode;
    let stride_y = proto_w * num_protos;

    // Precompute scaled coefficients + zp_offset.
    let mut stack_scratch = [0.0_f32; 64];
    let mut heap_scratch: Vec<f32>;
    let scaled_coeff: &mut [f32] = if num_protos <= stack_scratch.len() {
        &mut stack_scratch[..num_protos]
    } else {
        heap_scratch = super::filled(&[num_protos], 0.0_f32)?;
        heap_scratch.as_mut_slice()
    };
    let zp_offset: f32 = match quant.mode() {
        QuantMode::PerTensorSymmetric { scale } => {
            for k in 0..num_protos {
                scaled_coeff[k] = coeff[k] * scale;
            }
            0.0
        }
        QuantMode::PerTensor { scale, zero_point } => {
            for k in 0..num_protos {
                scaled_coeff[k] = coeff[k] * scale;
            }
            zero_point as f32 * scaled_coeff.iter().take(num_protos).sum::<f32>()
        }
        QuantMode::PerChannelSymmetric { scales, axis } => {
            if axis != 2 {
                return Err(crate::Error::NotSupported(format!(
                    "per-channel quantization on axis {axis} not supported \
                     (only channel axis 2 is implemented on this kernel)"
                )));
            }
            for k in 0..num_protos {
                scaled_coeff[k] = coeff[k] * scales[k];
            }
            0.0
        }
        QuantMode::PerChannel {
            scales,
            zero_points,
            axis,
        } => {
            if axis != 2 {
                return Err(crate::Error::NotSupported(format!(
                    "per-channel quantization on axis {axis} not supported \
                     (only channel axis 2 is implemented on this kernel)"
                )));
            }
            for k in 0..num_protos {
                scaled_coeff[k] = coeff[k] * scales[k];
            }
            (0..num_protos)
                .map(|k| scaled_coeff[k] * zero_points[k] as f32)
                .sum()
        }
    };

    #[cfg(target_arch = "aarch64")]
    if nchw {
        return shared::sign_f32_nchw(
            protos,
            &scaled_coeff[..num_protos],
            zp_offset,
            proto_w,
            proto_h * proto_w,
            y0,
            x0,
            roi_h,
            roi_w,
        )?
        .ok_or_else(|| crate::Error::InvalidShape("proto crop outside the proto buffer".into()));
    }
    #[cfg(not(target_arch = "aarch64"))]
    if nchw {
        let hw = proto_h * proto_w;
        if x0 + roi_w > proto_w || y0 + roi_h > proto_h {
            return Err(crate::Error::InvalidShape(
                "proto crop outside the proto buffer".into(),
            ));
        }
        let mut mask_buf = super::filled(&[roi_h, roi_w], 0u8)?;
        for (y, out_row) in mask_buf.chunks_exact_mut(roi_w.max(1)).enumerate() {
            let row = (y0 + y) * proto_w + x0;
            for (x, out_px) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (k, &c) in scaled_coeff.iter().enumerate() {
                    let p = protos.get(k * hw + row + x).ok_or_else(|| {
                        crate::Error::InvalidShape("proto crop outside the proto buffer".into())
                    })?;
                    acc += c * f32::from(*p);
                }
                if acc > zp_offset {
                    *out_px = 255;
                }
            }
        }
        return Ok(ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), mask_buf)
            .expect("mask_buf length matches roi_h * roi_w"));
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(mask) = shared::sign_f32(
        protos,
        &scaled_coeff[..num_protos],
        zp_offset,
        proto_w,
        y0,
        x0,
        roi_h,
        roi_w,
        num_protos,
    )? {
        return Ok(mask);
    }
    let mut mask_buf = super::filled(&[roi_h, roi_w], 0u8)?;
    for y in 0..roi_h {
        let row_base = (y0 + y) * stride_y + (x0) * num_protos;
        let out_row = &mut mask_buf[y * roi_w..(y + 1) * roi_w];
        for (x, out_px) in out_row.iter_mut().enumerate() {
            let base = row_base + x * num_protos;
            let mut acc = 0.0_f32;
            let mut k = 0;
            let chunks = num_protos / 4;
            for _ in 0..chunks {
                let p0 = protos[base + k] as f32;
                let p1 = protos[base + k + 1] as f32;
                let p2 = protos[base + k + 2] as f32;
                let p3 = protos[base + k + 3] as f32;
                acc += scaled_coeff[k] * p0
                    + scaled_coeff[k + 1] * p1
                    + scaled_coeff[k + 2] * p2
                    + scaled_coeff[k + 3] * p3;
                k += 4;
            }
            while k < num_protos {
                acc += scaled_coeff[k] * protos[base + k] as f32;
                k += 1;
            }
            if acc > zp_offset {
                *out_px = 255;
            }
        }
    }
    Ok(ndarray::Array3::from_shape_vec((roi_h, roi_w, 1), mask_buf)
        .expect("mask_buf length matches roi_h * roi_w"))
}

#[allow(clippy::too_many_arguments)]
fn scaled_segmentations_f32_slice(
    detect: &[crate::DetectBox],
    coeff_all: &[f32],
    protos: &[f32],
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    content_region: Option<[f32; 4]>,
    width: u32,
    height: u32,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    scaled_run(
        detect,
        coeff_all,
        protos,
        proto_h,
        proto_w,
        num_protos,
        content_region,
        width,
        height,
        1.0,
        |p, _| *p,
        row_dot_f32,
    )
}

#[allow(clippy::too_many_arguments)]
fn scaled_segmentations_f16_slice(
    detect: &[crate::DetectBox],
    coeff_all: &[f32],
    protos: &[half::f16],
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    content_region: Option<[f32; 4]>,
    width: u32,
    height: u32,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    scaled_run(
        detect,
        coeff_all,
        protos,
        proto_h,
        proto_w,
        num_protos,
        content_region,
        width,
        height,
        1.0,
        |p: &half::f16, _| p.to_f32(),
        row_dot_f32,
    )
}

#[allow(clippy::too_many_arguments)]
fn scaled_segmentations_i8_slice(
    detect: &[crate::DetectBox],
    coeff_all: &[f32],
    protos: &[i8],
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    quant: &edgefirst_tensor::Quantization,
    content_region: Option<[f32; 4]>,
    width: u32,
    height: u32,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    use edgefirst_tensor::QuantMode;
    // The scaled-path CPU kernel supports per-tensor quantization only.
    let (scale, zp) = match quant.mode() {
        QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
        QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
        QuantMode::PerChannel { axis, .. } | QuantMode::PerChannelSymmetric { axis, .. } => {
            return Err(crate::Error::NotSupported(format!(
                "per-channel quantization (axis={axis}) on scaled seg path \
                 not yet supported"
            )));
        }
    };
    scaled_run(
        detect,
        coeff_all,
        protos,
        proto_h,
        proto_w,
        num_protos,
        content_region,
        width,
        height,
        scale,
        move |p: &i8, _| *p as f32 - zp,
        move |c: &[f32], p: &[i8], out: &mut [f32]| row_dot_i8_shifted(zp, c, p, out),
    )
}

/// `Σ c·(p − zp)` of every NHWC pixel of `px` into `out`, as `Σ c·p − zp·Σ c` with the shared
/// NEON kernel; `false` off aarch64, where the caller's loop runs.
fn row_dot_i8_shifted(zp: f32, coeff: &[f32], px: &[i8], out: &mut [f32]) -> bool {
    let shift = zp * coeff.iter().sum::<f32>();
    row_dot_f32(coeff, px, out) && {
        out.iter_mut().for_each(|v| *v -= shift);
        true
    }
}

/// `Σ c·p` of every NHWC pixel of `px` into `out` with the shared NEON kernel; `false` off
/// aarch64, where the caller's loop runs.
#[cfg(target_arch = "aarch64")]
fn row_dot_f32<P: edgefirst_kernels::prim::neon_mask::MaskFloatIn>(
    coeff: &[f32],
    px: &[P],
    out: &mut [f32],
) -> bool {
    shared::dot_f32(coeff, px, out)
}

/// `Σ c·p` of every NHWC pixel of `px` into `out` with the shared NEON kernel; `false` off
/// aarch64, where the caller's loop runs.
#[cfg(not(target_arch = "aarch64"))]
fn row_dot_f32<P>(_: &[f32], _: &[P], _: &mut [f32]) -> bool {
    false
}

// =============================================================================
// Integer-domain kernel: i8 coefficients × i8 protos → i32 → sign threshold.
//
// The math:
//   sign(dot(dequant(coeff), dequant(proto)))
//   = sign(Σ (c_raw - zp_c) · (p_raw - zp_p))
//   = sign(Σ c_raw·p_raw - zp_c·Σp_raw - zp_p·Σc_raw + N·zp_c·zp_p)
//   = sign(sdot(c_raw, p_raw) - zp_c·proto_sum[pixel] - bias_per_det)
//
// where bias_per_det = zp_p·Σc_raw - N·zp_c·zp_p  (precomputed once per det).
// =============================================================================

/// Compute i8×i8 dot product (32 elements) → i32.
/// Platform-agnostic scalar fallback.
#[inline(always)]
fn dot_i8_scalar(coeff: &[i8], proto: &[i8], n: usize) -> i32 {
    let mut acc: i32 = 0;
    let chunks = n / 4;
    let mut k = 0;
    for _ in 0..chunks {
        acc += coeff[k] as i32 * proto[k] as i32
            + coeff[k + 1] as i32 * proto[k + 1] as i32
            + coeff[k + 2] as i32 * proto[k + 2] as i32
            + coeff[k + 3] as i32 * proto[k + 3] as i32;
        k += 4;
    }
    while k < n {
        acc += coeff[k] as i32 * proto[k] as i32;
        k += 1;
    }
    acc
}

/// Compute i16×i8 dot product → i32. Platform-agnostic scalar fallback.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn dot_i16_i8_scalar(coeff: &[i16], proto: &[i8], n: usize) -> i32 {
    let mut acc: i32 = 0;
    let chunks = n / 4;
    let mut k = 0;
    for _ in 0..chunks {
        acc += coeff[k] as i32 * proto[k] as i32
            + coeff[k + 1] as i32 * proto[k + 1] as i32
            + coeff[k + 2] as i32 * proto[k + 2] as i32
            + coeff[k + 3] as i32 * proto[k + 3] as i32;
        k += 4;
    }
    while k < n {
        acc += coeff[k] as i32 * proto[k] as i32;
        k += 1;
    }
    acc
}

/// NEON i16×i8→i32 dot product using widening multiply-accumulate, 8 elements per iteration.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_i16_i8_neon(coeff: *const i16, proto: *const i8, n: usize) -> i32 {
    unsafe {
        use std::arch::aarch64::*; // NOSONAR
        let mut acc = vdupq_n_s32(0);
        let full_chunks = n / 8;
        let mut offset = 0usize;
        for _ in 0..full_chunks {
            let c = vld1q_s16(coeff.add(offset));
            let p_raw = vld1_s8(proto.add(offset));
            let p = vmovl_s8(p_raw);
            acc = vmlal_s16(acc, vget_low_s16(c), vget_low_s16(p));
            acc = vmlal_high_s16(acc, c, p);
            offset += 8;
        }
        let mut scalar_acc = vaddvq_s32(acc);
        while offset < n {
            scalar_acc += *coeff.add(offset) as i32 * *proto.add(offset) as i32;
            offset += 1;
        }
        scalar_acc
    }
}

/// [`dot_i16_i8_neon`] and the sum of the `n` protos, from the same loads.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_sum_i16_i8_neon(coeff: *const i16, proto: *const i8, n: usize) -> (i32, i32) {
    unsafe {
        use std::arch::aarch64::*; // NOSONAR
        let (mut acc, mut sum) = (vdupq_n_s32(0), vdupq_n_s32(0));
        let mut offset = 0usize;
        for _ in 0..n / 8 {
            let c = vld1q_s16(coeff.add(offset));
            let p = vmovl_s8(vld1_s8(proto.add(offset)));
            acc = vmlal_s16(acc, vget_low_s16(c), vget_low_s16(p));
            acc = vmlal_high_s16(acc, c, p);
            sum = vpadalq_s16(sum, p);
            offset += 8;
        }
        let (mut dot, mut psum) = (vaddvq_s32(acc), vaddvq_s32(sum));
        while offset < n {
            let p = *proto.add(offset) as i32;
            dot += *coeff.add(offset) as i32 * p;
            psum += p;
            offset += 1;
        }
        (dot, psum)
    }
}

/// Where an NHWC crop lies in the proto buffer: rows of `roi_w` pixels from `(x0, y0)`.
#[derive(Clone, Copy)]
struct NhwcCrop {
    proto_w: usize,
    num_protos: usize,
    x0: usize,
    y0: usize,
    roi_w: usize,
}

/// `logits` (rows of `roi_w`) = `Σ (c − zp_c)(p − zp_p)` over an NHWC i8 crop, in i32 through
/// the per-pixel proto sums; the path for zero points or channel counts the shared kernel rejects.
fn nhwc_i8_logits_scalar(
    coeff: &[i8],
    zp_c: i32,
    protos: &[i8],
    zp_p: i32,
    proto_sums: &[i32],
    crop: NhwcCrop,
    logits: &mut [i32],
) {
    let k = crop.num_protos;
    let coeff_sum: i32 = coeff.iter().map(|&c| c as i32).sum();
    let bias = zp_p * coeff_sum - (k as i32) * zp_c * zp_p;
    for (ly, row) in logits.chunks_exact_mut(crop.roi_w.max(1)).enumerate() {
        let py = crop.y0 + ly;
        for (lx, out) in row.iter_mut().enumerate() {
            let px = py * crop.proto_w + crop.x0 + lx;
            let raw_dot = dot_i8_scalar(coeff, &protos[px * k..(px + 1) * k], k);
            let correction = if zp_c != 0 { zp_c * proto_sums[px] } else { 0 };
            *out = raw_dot - correction - bias;
        }
    }
}

/// `logits` (rows of `roi_w`) = `Σ (c − zp_c)(p − zp_p)` over an NHWC i8 crop with the shared
/// NEON kernel, exactly as [`nhwc_i8_logits_scalar`] computes it.
///
/// # Safety
/// `dotprod` must be true only when FEAT_DotProd was detected at run time.
#[cfg(target_arch = "aarch64")]
unsafe fn nhwc_i8_logits_shared(
    dotprod: bool,
    coeff: &[i8],
    zp_c: i32,
    protos: &[i8],
    zp_p: i32,
    crop: NhwcCrop,
    logits: &mut [i32],
) -> crate::Result<()> {
    let k = crop.num_protos;
    for (ly, row) in logits.chunks_exact_mut(crop.roi_w.max(1)).enumerate() {
        let base = ((crop.y0 + ly) * crop.proto_w + crop.x0) * k;
        let ok = protos
            .get(base..base + row.len() * k)
            // SAFETY: the caller vouches for `dotprod`.
            .is_some_and(|p| unsafe { shared::dot_i8(dotprod, coeff, zp_c, p, zp_p, row) });
        if !ok {
            return Err(crate::Error::InvalidShape(
                "proto crop outside the proto buffer".into(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scaled_segmentations_i8_i8(
    detect: &[crate::DetectBox],
    coeff_all: &[i8],
    coeff_quant: &edgefirst_tensor::Quantization,
    protos: &[i8],
    proto_quant: &edgefirst_tensor::Quantization,
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    content_region: Option<[f32; 4]>,
    width: u32,
    height: u32,
    layout: edgefirst_tensor::ProtoLayout,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    use edgefirst_tensor::QuantMode;

    let _span = tracing::trace_span!(
        "image.materialize_masks.kernel_i8_scaled",
        n = detect.len(),
        proto_h,
        proto_w,
        num_protos,
        width,
        height,
        ?layout,
    )
    .entered();

    let zp_c: i32 = match coeff_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel coeff quantization not supported".into(),
            ))
        }
    };
    let zp_p: i32 = match proto_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel proto quantization not supported".into(),
            ))
        }
    };

    let (lx0, lw, ly0, lh) = match content_region {
        Some([lx0, ly0, lx1, ly1]) => {
            // Unit scale on a degenerate axis.
            let lw = if lx1 > lx0 { lx1 - lx0 } else { 1.0 };
            let lh = if ly1 > ly0 { ly1 - ly0 } else { 1.0 };
            (lx0, lw, ly0, lh)
        }
        None => (0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32),
    };
    let out_w = width as usize;
    let out_h = height as usize;
    let hw = proto_h * proto_w;
    let use_shared = shared_i8(zp_c, zp_p, num_protos, layout);

    // Precompute proto_sum for the entire proto tensor (zero-point correction).
    let proto_sums: Vec<i32> = if zp_c != 0 && !use_shared {
        match layout {
            edgefirst_tensor::ProtoLayout::Nhwc => {
                edgefirst_tensor::alloc::try_collect((0..hw).map(|px_idx| {
                    let base = px_idx * num_protos;
                    let mut s: i32 = 0;
                    for k in 0..num_protos {
                        s += protos[base + k] as i32;
                    }
                    s
                }))?
            }
            edgefirst_tensor::ProtoLayout::Nchw => {
                let mut sums = super::filled(&[hw], 0i32)?;
                for c in 0..num_protos {
                    let plane = &protos[c * hw..];
                    for (px, s) in sums.iter_mut().enumerate() {
                        *s += plane[px] as i32;
                    }
                }
                sums
            }
        }
    } else {
        Vec::new()
    };

    // Detects dotprod support once.
    #[cfg(target_arch = "aarch64")]
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

    detect
        .par_iter()
        .enumerate()
        .map(|(i, det)| {
            let coeff = &coeff_all[i * num_protos..(i + 1) * num_protos];
            let bbox = det.bbox.to_canonical();
            let xmin = ((bbox.xmin - lx0) / lw).clamp(0.0, 1.0);
            let ymin = ((bbox.ymin - ly0) / lh).clamp(0.0, 1.0);
            let xmax = ((bbox.xmax - lx0) / lw).clamp(0.0, 1.0);
            let ymax = ((bbox.ymax - ly0) / lh).clamp(0.0, 1.0);
            let px0 = (xmin * out_w as f32).round() as usize;
            let py0 = (ymin * out_h as f32).round() as usize;
            let px1 = ((xmax * out_w as f32).round() as usize).min(out_w);
            let py1 = ((ymax * out_h as f32).round() as usize).min(out_h);
            let bbox_w = px1.saturating_sub(px0).max(1);
            let bbox_h = py1.saturating_sub(py0).max(1);

            // Map output bbox → proto ROI.
            let sample_x_at = |px: f32| -> f32 {
                let model_x_norm = lx0 + (px + 0.5) / out_w as f32 * lw;
                model_x_norm * proto_w as f32 - 0.5
            };
            let sample_y_at = |py: f32| -> f32 {
                let model_y_norm = ly0 + (py + 0.5) / out_h as f32 * lh;
                model_y_norm * proto_h as f32 - 0.5
            };
            let s_x_min = sample_x_at(px0 as f32);
            let s_x_max = sample_x_at((px1 as f32) - 1.0);
            let s_y_min = sample_y_at(py0 as f32);
            let s_y_max = sample_y_at((py1 as f32) - 1.0);
            let proto_x0 = (s_x_min.floor() as isize)
                .max(0)
                .min(proto_w.saturating_sub(1) as isize) as usize;
            let proto_x1 = ((s_x_max.ceil() as isize) + 1).max(0).min(proto_w as isize) as usize;
            let proto_y0 = (s_y_min.floor() as isize)
                .max(0)
                .min(proto_h.saturating_sub(1) as isize) as usize;
            let proto_y1 = ((s_y_max.ceil() as isize) + 1).max(0).min(proto_h as isize) as usize;
            let roi_w = proto_x1.saturating_sub(proto_x0).max(1);
            let roi_h = proto_y1.saturating_sub(proto_y0).max(1);

            // Per-detection bias.
            let coeff_sum: i32 = coeff.iter().map(|&c| c as i32).sum();
            let bias = zp_p * coeff_sum - (num_protos as i32) * zp_c * zp_p;

            // Step 2: Compute i32 logits at each proto-ROI pixel.
            let mut logits = super::filled(&[roi_h, roi_w], 0_i32)?;
            match layout {
                edgefirst_tensor::ProtoLayout::Nhwc => {
                    let crop = NhwcCrop {
                        proto_w,
                        num_protos,
                        x0: proto_x0,
                        y0: proto_y0,
                        roi_w,
                    };
                    if use_shared {
                        // SAFETY: `dotprod` comes from runtime detection.
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            nhwc_i8_logits_shared(
                                dotprod,
                                coeff,
                                zp_c,
                                protos,
                                zp_p,
                                crop,
                                &mut logits,
                            )?
                        };
                    } else {
                        nhwc_i8_logits_scalar(
                            coeff,
                            zp_c,
                            protos,
                            zp_p,
                            &proto_sums,
                            crop,
                            &mut logits,
                        );
                    }
                }
                edgefirst_tensor::ProtoLayout::Nchw => {
                    // Channel-major accumulation: contiguous reads per channel plane.
                    for c in 0..num_protos {
                        let plane = &protos[c * hw..];
                        let coeff_c = coeff[c] as i32;
                        for ly_idx in 0..roi_h {
                            let py = proto_y0 + ly_idx;
                            let row_start = py * proto_w + proto_x0;
                            let out_row_start = ly_idx * roi_w;
                            for lx_idx in 0..roi_w {
                                logits[out_row_start + lx_idx] +=
                                    coeff_c * plane[row_start + lx_idx] as i32;
                            }
                        }
                    }
                    // Apply zero-point correction and per-detection bias.
                    for ly_idx in 0..roi_h {
                        let py = proto_y0 + ly_idx;
                        for lx_idx in 0..roi_w {
                            let idx = ly_idx * roi_w + lx_idx;
                            let correction = if zp_c != 0 {
                                zp_c * proto_sums[py * proto_w + proto_x0 + lx_idx]
                            } else {
                                0
                            };
                            logits[idx] -= correction + bias;
                        }
                    }
                }
            }

            // Step 3: Bilinear upsample i32 logits → binary mask with
            // sign-shortcut (skip interpolation when all 4 neighbors agree).
            let roi_last_x = roi_w.saturating_sub(1);
            let roi_last_y = roi_h.saturating_sub(1);

            // X-coordinate LUT with fixed-point fraction (scale 1024).
            const FRAC_BITS: i32 = 10;
            const FRAC_SCALE: i32 = 1 << FRAC_BITS; // 1024
            let x_coords: Vec<(usize, usize, i32)> =
                edgefirst_tensor::alloc::try_collect((0..bbox_w).map(|xi| {
                    let sample_x = sample_x_at((px0 + xi) as f32) - proto_x0 as f32;
                    let x_floor = sample_x.floor();
                    let x_lo = (x_floor as isize).max(0).min(roi_last_x as isize) as usize;
                    let x_hi = (x_lo + 1).min(roi_w - 1);
                    let x_frac = ((sample_x - x_floor).clamp(0.0, 1.0) * FRAC_SCALE as f32) as i32;
                    (x_lo, x_hi, x_frac)
                }))?;

            let mut tile_buf = super::filled(&[bbox_h, bbox_w], 0u8)?;
            for yi in 0..bbox_h {
                let sample_y = sample_y_at((py0 + yi) as f32) - proto_y0 as f32;
                let y_floor = sample_y.floor();
                let y_lo = (y_floor as isize).max(0).min(roi_last_y as isize) as usize;
                let y_hi = (y_lo + 1).min(roi_h - 1);
                let y_frac = ((sample_y - y_floor).clamp(0.0, 1.0) * FRAC_SCALE as f32) as i32;
                let y_frac_inv = FRAC_SCALE - y_frac;
                let row_lo = &logits[y_lo * roi_w..y_lo * roi_w + roi_w];
                let row_hi = &logits[y_hi * roi_w..y_hi * roi_w + roi_w];
                let out_row = &mut tile_buf[yi * bbox_w..(yi + 1) * bbox_w];

                for (xi, &(x_lo, x_hi, x_frac)) in x_coords.iter().enumerate() {
                    let tl = row_lo[x_lo];
                    let tr = row_lo[x_hi];
                    let bl = row_hi[x_lo];
                    let br = row_hi[x_hi];

                    // Sign-shortcut: when all 4 corners have the same sign the
                    // interpolation keeps that sign.
                    if (tl & tr & bl & br) < 0 {
                        // All negative → output 0.
                        continue;
                    }
                    if tl > 0 && tr > 0 && bl > 0 && br > 0 {
                        // All strictly positive → output 255.
                        out_row[xi] = 255;
                        continue;
                    }

                    // Boundary pixel: fixed-point bilinear in i64.
                    let x_frac_inv = FRAC_SCALE - x_frac;
                    let l0 = tl as i64 * x_frac_inv as i64 + tr as i64 * x_frac as i64;
                    let l1 = bl as i64 * x_frac_inv as i64 + br as i64 * x_frac as i64;
                    let logit = l0 * y_frac_inv as i64 + l1 * y_frac as i64;
                    out_row[xi] = if logit > 0 { 255 } else { 0 };
                }
            }

            let tile = ndarray::Array3::from_shape_vec((bbox_h, bbox_w, 1), tile_buf)
                .expect("tile_buf length matches bbox_h * bbox_w");
            Ok(edgefirst_tensor::Segmentation {
                xmin,
                ymin,
                xmax,
                ymax,
                segmentation: crate::cpu::masks::mask_to_tensor(tile.view())?,
            })
        })
        .try_collect_ordered()
}

#[allow(clippy::too_many_arguments)]
fn scaled_segmentations_i16_i8(
    detect: &[crate::DetectBox],
    coeff_all: &[i16],
    coeff_quant: &edgefirst_tensor::Quantization,
    protos: &[i8],
    proto_quant: &edgefirst_tensor::Quantization,
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    content_region: Option<[f32; 4]>,
    width: u32,
    height: u32,
    layout: edgefirst_tensor::ProtoLayout,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    use edgefirst_tensor::QuantMode;

    let _span = tracing::trace_span!(
        "image.materialize_masks.kernel_i16xi8_scaled",
        n = detect.len(),
        proto_h,
        proto_w,
        num_protos,
        width,
        height,
        ?layout,
    )
    .entered();

    let zp_c: i32 = match coeff_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel coeff quantization not supported".into(),
            ))
        }
    };
    let zp_p: i32 = match proto_quant.mode() {
        QuantMode::PerTensor { zero_point, .. } => zero_point,
        QuantMode::PerTensorSymmetric { .. } => 0,
        _ => {
            return Err(crate::Error::NotSupported(
                "per-channel proto quantization not supported".into(),
            ))
        }
    };

    let (lx0, lw, ly0, lh) = match content_region {
        Some([lx0, ly0, lx1, ly1]) => {
            // Unit scale on a degenerate axis.
            let lw = if lx1 > lx0 { lx1 - lx0 } else { 1.0 };
            let lh = if ly1 > ly0 { ly1 - ly0 } else { 1.0 };
            (lx0, lw, ly0, lh)
        }
        None => (0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32),
    };
    let out_w = width as usize;
    let out_h = height as usize;
    let hw = proto_h * proto_w;

    // NHWC on aarch64 sums each pixel's protos inside its dot product instead.
    let fused_sums = cfg!(target_arch = "aarch64") && layout == edgefirst_tensor::ProtoLayout::Nhwc;

    // Precompute proto_sum for the entire proto tensor (zero-point correction).
    let proto_sums: Vec<i32> = if zp_c != 0 && !fused_sums {
        match layout {
            edgefirst_tensor::ProtoLayout::Nhwc => {
                edgefirst_tensor::alloc::try_collect((0..hw).map(|px_idx| {
                    let base = px_idx * num_protos;
                    let mut s: i32 = 0;
                    for k in 0..num_protos {
                        s += protos[base + k] as i32;
                    }
                    s
                }))?
            }
            edgefirst_tensor::ProtoLayout::Nchw => {
                let mut sums = super::filled(&[hw], 0i32)?;
                for c in 0..num_protos {
                    let plane = &protos[c * hw..];
                    for (px, s) in sums.iter_mut().enumerate() {
                        *s += plane[px] as i32;
                    }
                }
                sums
            }
        }
    } else {
        Vec::new()
    };

    // For NHWC layout, stride for row navigation.
    let stride_y = proto_w * num_protos;

    detect
        .par_iter()
        .enumerate()
        .map(|(i, det)| {
            let coeff = &coeff_all[i * num_protos..(i + 1) * num_protos];
            let bbox = det.bbox.to_canonical();
            let xmin = ((bbox.xmin - lx0) / lw).clamp(0.0, 1.0);
            let ymin = ((bbox.ymin - ly0) / lh).clamp(0.0, 1.0);
            let xmax = ((bbox.xmax - lx0) / lw).clamp(0.0, 1.0);
            let ymax = ((bbox.ymax - ly0) / lh).clamp(0.0, 1.0);
            let px0 = (xmin * out_w as f32).round() as usize;
            let py0 = (ymin * out_h as f32).round() as usize;
            let px1 = ((xmax * out_w as f32).round() as usize).min(out_w);
            let py1 = ((ymax * out_h as f32).round() as usize).min(out_h);
            let bbox_w = px1.saturating_sub(px0).max(1);
            let bbox_h = py1.saturating_sub(py0).max(1);

            // Map output bbox → proto ROI.
            let sample_x_at = |px: f32| -> f32 {
                let model_x_norm = lx0 + (px + 0.5) / out_w as f32 * lw;
                model_x_norm * proto_w as f32 - 0.5
            };
            let sample_y_at = |py: f32| -> f32 {
                let model_y_norm = ly0 + (py + 0.5) / out_h as f32 * lh;
                model_y_norm * proto_h as f32 - 0.5
            };
            let s_x_min = sample_x_at(px0 as f32);
            let s_x_max = sample_x_at((px1 as f32) - 1.0);
            let s_y_min = sample_y_at(py0 as f32);
            let s_y_max = sample_y_at((py1 as f32) - 1.0);
            let proto_x0 = (s_x_min.floor() as isize)
                .max(0)
                .min(proto_w.saturating_sub(1) as isize) as usize;
            let proto_x1 = ((s_x_max.ceil() as isize) + 1).max(0).min(proto_w as isize) as usize;
            let proto_y0 = (s_y_min.floor() as isize)
                .max(0)
                .min(proto_h.saturating_sub(1) as isize) as usize;
            let proto_y1 = ((s_y_max.ceil() as isize) + 1).max(0).min(proto_h as isize) as usize;
            let roi_w = proto_x1.saturating_sub(proto_x0).max(1);
            let roi_h = proto_y1.saturating_sub(proto_y0).max(1);

            // Per-detection bias.
            let coeff_sum: i32 = coeff.iter().map(|&c| c as i32).sum();
            let bias = zp_p * coeff_sum - (num_protos as i32) * zp_c * zp_p;

            // Step 2: Compute i32 logits at each proto-ROI pixel.
            let mut logits = super::filled(&[roi_h, roi_w], 0_i32)?;
            match layout {
                edgefirst_tensor::ProtoLayout::Nhwc => {
                    #[cfg(target_arch = "aarch64")]
                    {
                        for ly_idx in 0..roi_h {
                            let py = proto_y0 + ly_idx;
                            let row_base = py * stride_y + proto_x0 * num_protos;
                            for lx_idx in 0..roi_w {
                                let pix_base = row_base + lx_idx * num_protos;
                                let proto_px = &protos[pix_base..pix_base + num_protos];
                                // SAFETY: `proto_px` and `coeff` hold `num_protos` elements.
                                let (raw_dot, correction) = unsafe {
                                    let (c, p) = (coeff.as_ptr(), proto_px.as_ptr());
                                    if zp_c != 0 {
                                        let (d, sum) = dot_sum_i16_i8_neon(c, p, num_protos);
                                        (d, zp_c * sum)
                                    } else {
                                        (dot_i16_i8_neon(c, p, num_protos), 0)
                                    }
                                };
                                logits[ly_idx * roi_w + lx_idx] = raw_dot - correction - bias;
                            }
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        for ly_idx in 0..roi_h {
                            let py = proto_y0 + ly_idx;
                            let row_base = py * stride_y + proto_x0 * num_protos;
                            for lx_idx in 0..roi_w {
                                let pix_base = row_base + lx_idx * num_protos;
                                let proto_px = &protos[pix_base..pix_base + num_protos];
                                let raw_dot = dot_i16_i8_scalar(coeff, proto_px, num_protos);
                                let correction = if zp_c != 0 {
                                    zp_c * proto_sums[py * proto_w + proto_x0 + lx_idx]
                                } else {
                                    0
                                };
                                logits[ly_idx * roi_w + lx_idx] = raw_dot - correction - bias;
                            }
                        }
                    }
                }
                edgefirst_tensor::ProtoLayout::Nchw => {
                    // Channel-major accumulation: contiguous reads per channel plane.
                    for c in 0..num_protos {
                        let plane = &protos[c * hw..];
                        let coeff_c = coeff[c] as i32;
                        for ly_idx in 0..roi_h {
                            let py = proto_y0 + ly_idx;
                            let row_start = py * proto_w + proto_x0;
                            let out_row_start = ly_idx * roi_w;
                            for lx_idx in 0..roi_w {
                                logits[out_row_start + lx_idx] +=
                                    coeff_c * plane[row_start + lx_idx] as i32;
                            }
                        }
                    }
                    // Apply zero-point correction and per-detection bias.
                    for ly_idx in 0..roi_h {
                        let py = proto_y0 + ly_idx;
                        for lx_idx in 0..roi_w {
                            let idx = ly_idx * roi_w + lx_idx;
                            let correction = if zp_c != 0 {
                                zp_c * proto_sums[py * proto_w + proto_x0 + lx_idx]
                            } else {
                                0
                            };
                            logits[idx] -= correction + bias;
                        }
                    }
                }
            }

            // Step 3: Bilinear upsample i32 logits → binary mask with
            // sign-shortcut (skip interpolation when all 4 neighbors agree).
            let roi_last_x = roi_w.saturating_sub(1);
            let roi_last_y = roi_h.saturating_sub(1);

            // X-coordinate LUT with fixed-point fraction (scale 1024).
            const FRAC_BITS: i32 = 10;
            const FRAC_SCALE: i32 = 1 << FRAC_BITS; // 1024
            let x_coords: Vec<(usize, usize, i32)> =
                edgefirst_tensor::alloc::try_collect((0..bbox_w).map(|xi| {
                    let sample_x = sample_x_at((px0 + xi) as f32) - proto_x0 as f32;
                    let x_floor = sample_x.floor();
                    let x_lo = (x_floor as isize).max(0).min(roi_last_x as isize) as usize;
                    let x_hi = (x_lo + 1).min(roi_w - 1);
                    let x_frac = ((sample_x - x_floor).clamp(0.0, 1.0) * FRAC_SCALE as f32) as i32;
                    (x_lo, x_hi, x_frac)
                }))?;

            let mut tile_buf = super::filled(&[bbox_h, bbox_w], 0u8)?;
            for yi in 0..bbox_h {
                let sample_y = sample_y_at((py0 + yi) as f32) - proto_y0 as f32;
                let y_floor = sample_y.floor();
                let y_lo = (y_floor as isize).max(0).min(roi_last_y as isize) as usize;
                let y_hi = (y_lo + 1).min(roi_h - 1);
                let y_frac = ((sample_y - y_floor).clamp(0.0, 1.0) * FRAC_SCALE as f32) as i32;
                let y_frac_inv = FRAC_SCALE - y_frac;
                let row_lo = &logits[y_lo * roi_w..y_lo * roi_w + roi_w];
                let row_hi = &logits[y_hi * roi_w..y_hi * roi_w + roi_w];
                let out_row = &mut tile_buf[yi * bbox_w..(yi + 1) * bbox_w];

                for (xi, &(x_lo, x_hi, x_frac)) in x_coords.iter().enumerate() {
                    let tl = row_lo[x_lo];
                    let tr = row_lo[x_hi];
                    let bl = row_hi[x_lo];
                    let br = row_hi[x_hi];

                    // Sign-shortcut: when all 4 corners have the same sign the
                    // interpolation keeps that sign.
                    if (tl & tr & bl & br) < 0 {
                        // All negative → output 0.
                        continue;
                    }
                    if tl > 0 && tr > 0 && bl > 0 && br > 0 {
                        // All strictly positive → output 255.
                        out_row[xi] = 255;
                        continue;
                    }

                    // Boundary pixel: fixed-point bilinear in i64.
                    let x_frac_inv = FRAC_SCALE - x_frac;
                    let l0 = tl as i64 * x_frac_inv as i64 + tr as i64 * x_frac as i64;
                    let l1 = bl as i64 * x_frac_inv as i64 + br as i64 * x_frac as i64;
                    let logit = l0 * y_frac_inv as i64 + l1 * y_frac as i64;
                    out_row[xi] = if logit > 0 { 255 } else { 0 };
                }
            }

            let tile = ndarray::Array3::from_shape_vec((bbox_h, bbox_w, 1), tile_buf)
                .expect("tile_buf length matches bbox_h * bbox_w");
            Ok(edgefirst_tensor::Segmentation {
                xmin,
                ymin,
                xmax,
                ymax,
                segmentation: crate::cpu::masks::mask_to_tensor(tile.view())?,
            })
        })
        .try_collect_ordered()
}

#[allow(clippy::too_many_arguments)]
fn scaled_run<P: Copy + Sync>(
    detect: &[crate::DetectBox],
    coeff_all: &[f32],
    protos: &[P],
    proto_h: usize,
    proto_w: usize,
    num_protos: usize,
    content_region: Option<[f32; 4]>,
    width: u32,
    height: u32,
    acc_scale: f32,
    load_f32: impl Fn(&P, f32) -> f32 + Copy + Sync,
    row_dot: impl Fn(&[f32], &[P], &mut [f32]) -> bool + Copy + Sync,
) -> crate::Result<Vec<edgefirst_tensor::Segmentation>> {
    let (lx0, lw, ly0, lh) = match content_region {
        Some([lx0, ly0, lx1, ly1]) => {
            // Unit scale on a degenerate axis.
            let lw = if lx1 > lx0 { lx1 - lx0 } else { 1.0 };
            let lh = if ly1 > ly0 { ly1 - ly0 } else { 1.0 };
            (lx0, lw, ly0, lh)
        }
        None => (0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32),
    };
    let out_w = width as usize;
    let out_h = height as usize;
    let stride_y = proto_w * num_protos;

    // Runs detections in parallel; each produces an independent tile.
    //
    // Algorithm:
    //
    //   1. Map the output bbox back to a proto-plane ROI (with 1-px margin
    //      so the bilinear sampling at the output edges has neighbours).
    //   2. Precompute f32 logits at every proto pixel inside that ROI with
    //      one K-wide dot product per proto pixel.
    //   3. For each output pixel, bilinear-interpolate the scalar f32 logit
    //      from the 4 surrounding proto-roi pixels and threshold its sign
    //      to {0, 255}.
    detect
        .par_iter()
        .enumerate()
        .map(|(i, det)| {
            let coeff = &coeff_all[i * num_protos..(i + 1) * num_protos];
            let bbox = det.bbox.to_canonical();
            let xmin = ((bbox.xmin - lx0) / lw).clamp(0.0, 1.0);
            let ymin = ((bbox.ymin - ly0) / lh).clamp(0.0, 1.0);
            let xmax = ((bbox.xmax - lx0) / lw).clamp(0.0, 1.0);
            let ymax = ((bbox.ymax - ly0) / lh).clamp(0.0, 1.0);
            let px0 = (xmin * out_w as f32).round() as usize;
            let py0 = (ymin * out_h as f32).round() as usize;
            let px1 = ((xmax * out_w as f32).round() as usize).min(out_w);
            let py1 = ((ymax * out_h as f32).round() as usize).min(out_h);
            let bbox_w = px1.saturating_sub(px0).max(1);
            let bbox_h = py1.saturating_sub(py0).max(1);

            // Step 1 — proto-plane ROI for this detection's output bbox: the
            // four output bbox corners mapped back to proto coords, expanded
            // by 1 pixel in each direction.
            let sample_x_at = |px: f32| -> f32 {
                let model_x_norm = lx0 + (px + 0.5) / out_w as f32 * lw;
                model_x_norm * proto_w as f32 - 0.5
            };
            let sample_y_at = |py: f32| -> f32 {
                let model_y_norm = ly0 + (py + 0.5) / out_h as f32 * lh;
                model_y_norm * proto_h as f32 - 0.5
            };
            let s_x_min = sample_x_at(px0 as f32);
            let s_x_max = sample_x_at((px1 as f32) - 1.0);
            let s_y_min = sample_y_at(py0 as f32);
            let s_y_max = sample_y_at((py1 as f32) - 1.0);
            // Floor min, ceil max+1 to include both bilinear neighbours.
            // Start indices are clamped to the last valid index.
            let proto_x0 = (s_x_min.floor() as isize)
                .max(0)
                .min(proto_w.saturating_sub(1) as isize) as usize;
            let proto_x1 = ((s_x_max.ceil() as isize) + 1).max(0).min(proto_w as isize) as usize;
            let proto_y0 = (s_y_min.floor() as isize)
                .max(0)
                .min(proto_h.saturating_sub(1) as isize) as usize;
            let proto_y1 = ((s_y_max.ceil() as isize) + 1).max(0).min(proto_h as isize) as usize;
            let roi_w = proto_x1.saturating_sub(proto_x0).max(1);
            let roi_h = proto_y1.saturating_sub(proto_y0).max(1);

            // Step 2 — precompute f32 logits at every proto-roi pixel.
            // logits[(py - proto_y0) * roi_w + (px - proto_x0)] = dot(coeff, proto[py, px, :])
            // The raw dot products are stored without the `acc_scale` multiply.
            if !acc_scale.is_finite() || acc_scale <= 0.0 {
                return Err(crate::Error::NotSupported(format!(
                    "acc_scale must be finite and positive for sign-threshold optimization (got {acc_scale})"
                )));
            }
            let _ = acc_scale;
            let mut logits = super::filled(&[roi_h, roi_w], 0.0_f32)?;
            for ly_idx in 0..roi_h {
                let py = proto_y0 + ly_idx;
                let row_base = py * stride_y + proto_x0 * num_protos;
                let row = protos.get(row_base..row_base + roi_w * num_protos);
                let out = &mut logits[ly_idx * roi_w..(ly_idx + 1) * roi_w];
                if row.is_some_and(|p| row_dot(coeff, p, out)) {
                    continue;
                }
                for lx_idx in 0..roi_w {
                    let pix_base = row_base + lx_idx * num_protos;
                    let mut acc = 0.0_f32;
                    // 4-wide unroll.
                    let mut k = 0;
                    let chunks = num_protos / 4;
                    for _ in 0..chunks {
                        acc += coeff[k] * load_f32(&protos[pix_base + k], 0.0)
                            + coeff[k + 1] * load_f32(&protos[pix_base + k + 1], 0.0)
                            + coeff[k + 2] * load_f32(&protos[pix_base + k + 2], 0.0)
                            + coeff[k + 3] * load_f32(&protos[pix_base + k + 3], 0.0);
                        k += 4;
                    }
                    while k < num_protos {
                        acc += coeff[k] * load_f32(&protos[pix_base + k], 0.0);
                        k += 1;
                    }
                    logits[ly_idx * roi_w + lx_idx] = acc;
                }
            }

            // Step 3 — bilinear upsample logits → binary mask by sign
            // threshold. The sample coordinates are precomputed in lookup
            // tables.
            let roi_last_x = roi_w.saturating_sub(1);
            let roi_last_y = roi_h.saturating_sub(1);

            // X-coordinate LUT (shared across all rows).
            let x_coords: Vec<(u32, u32, f32)> = edgefirst_tensor::alloc::try_collect((0..bbox_w)
                .map(|xi| {
                    let sample_x = sample_x_at((px0 + xi) as f32) - proto_x0 as f32;
                    let x_floor = sample_x.floor();
                    let x_lo = (x_floor as isize).max(0).min(roi_last_x as isize) as u32;
                    let x_hi = (x_lo as usize + 1).min(roi_w - 1) as u32;
                    let x_frac = (sample_x - x_floor).clamp(0.0, 1.0);
                    (x_lo, x_hi, x_frac)
                }))?;

            // Writes the output tile through a contiguous slice.
            let mut tile_buf = super::filled(&[bbox_h, bbox_w], 0u8)?;
            for yi in 0..bbox_h {
                let sample_y = sample_y_at((py0 + yi) as f32) - proto_y0 as f32;
                let y_floor = sample_y.floor();
                let y_lo = (y_floor as isize).max(0).min(roi_last_y as isize) as usize;
                let y_hi = (y_lo + 1).min(roi_h - 1);
                let y_frac = (sample_y - y_floor).clamp(0.0, 1.0);
                let row_lo = &logits[y_lo * roi_w..y_lo * roi_w + roi_w];
                let row_hi = &logits[y_hi * roi_w..y_hi * roi_w + roi_w];
                let out_row = &mut tile_buf[yi * bbox_w..(yi + 1) * bbox_w];
                for (xi, &(x_lo, x_hi, x_frac)) in x_coords.iter().enumerate() {
                    let (xl, xh) = (x_lo as usize, x_hi as usize);
                    let l0 = row_lo[xl] + (row_lo[xh] - row_lo[xl]) * x_frac;
                    let l1 = row_hi[xl] + (row_hi[xh] - row_hi[xl]) * x_frac;
                    let logit = l0 + (l1 - l0) * y_frac;
                    out_row[xi] = if logit > 0.0 { 255 } else { 0 };
                }
            }
            // Wrap into the expected Array3<u8> shape [bbox_h, bbox_w, 1].
            let tile = ndarray::Array3::from_shape_vec((bbox_h, bbox_w, 1), tile_buf)
                .expect("tile_buf length matches bbox_h * bbox_w");
            Ok(edgefirst_tensor::Segmentation {
                xmin,
                ymin,
                xmax,
                ymax,
                segmentation: crate::cpu::masks::mask_to_tensor(tile.view())?,
            })
        })
        .try_collect_ordered()
}

#[cfg(test)]
mod tests {
    use super::CPUProcessor;
    use edgefirst_tensor::{BoundingBox, DetectBox, ProtoData, ProtoLayout};
    use edgefirst_tensor::{Quantization, Tensor, TensorDyn};

    const PROTO_H: usize = 4;
    const PROTO_W: usize = 4;
    const NUM_PROTOS: usize = 8;

    fn det(xmin: f32, ymin: f32, xmax: f32, ymax: f32) -> DetectBox {
        DetectBox {
            bbox: BoundingBox {
                xmin,
                ymin,
                xmax,
                ymax,
            },
            score: 0.9,
            label: 0,
        }
    }

    fn make_i8_quant(shape: &[usize], data: &[i8], scale: f32, zp: i32) -> TensorDyn {
        let t = Tensor::<i8>::from_slice(data, shape).unwrap();
        let t = t
            .with_quantization(Quantization::per_tensor(scale, zp))
            .unwrap();
        t.into()
    }

    fn make_i16_quant(shape: &[usize], data: &[i16], scale: f32, zp: i32) -> TensorDyn {
        let t = Tensor::<i16>::from_slice(data, shape).unwrap();
        let t = t
            .with_quantization(Quantization::per_tensor(scale, zp))
            .unwrap();
        t.into()
    }

    fn make_i16_raw(shape: &[usize], data: &[i16]) -> TensorDyn {
        let t = Tensor::<i16>::from_slice(data, shape).unwrap();
        t.into()
    }

    fn make_f32(shape: &[usize], data: &[f32]) -> TensorDyn {
        let t = Tensor::<f32>::from_slice(data, shape).unwrap();
        t.into()
    }

    fn gen_protos_i8(h: usize, w: usize, k: usize) -> Vec<i8> {
        (0..h * w * k).map(|i| (i % 127) as i8).collect()
    }

    fn gen_coeffs_i16(n: usize, k: usize) -> Vec<i16> {
        (0..n * k)
            .map(|i| ((i as i32 % 201) - 100) as i16)
            .collect()
    }

    fn gen_coeffs_i8(n: usize, k: usize) -> Vec<i8> {
        (0..n * k).map(|i| ((i as i32 % 201) - 100) as i8).collect()
    }

    // ── Proto-resolution: i16×i8 fast path (quantized) ─────────────

    #[test]
    fn materialize_proto_i16_i8_quant_produces_masks() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.1, 0.1, 0.9, 0.9)];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            0,
        );
        let coeffs = make_i16_quant(&[1, NUM_PROTOS], &gen_coeffs_i16(1, NUM_PROTOS), 0.01, 0);
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let result = cpu.materialize_segmentations(&detect, &proto_data, None);
        assert!(result.is_ok(), "materialize failed: {:?}", result.err());
        let segs = result.unwrap();
        assert_eq!(segs.len(), 1);
        let seg = &segs[0];
        assert!(seg.segmentation.shape()[0] > 0);
        assert!(seg.segmentation.shape()[1] > 0);
    }

    // ── Proto-resolution: i16 missing quant → f32 fallback ─────────

    #[test]
    fn materialize_proto_i16_no_quant_falls_back_to_f32() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.2, 0.2, 0.8, 0.8)];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            0,
        );
        // I16 coefficients without quantization.
        let coeffs = make_i16_raw(&[1, NUM_PROTOS], &gen_coeffs_i16(1, NUM_PROTOS));
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let result = cpu.materialize_segmentations(&detect, &proto_data, None);
        assert!(
            result.is_ok(),
            "missing coeff quant should fall back to f32 path, got: {:?}",
            result.err()
        );
        assert_eq!(result.unwrap().len(), 1);
    }

    // ── Scaled: i16×i8 fast path (quantized) ───────────────────────

    #[test]
    fn materialize_scaled_i16_i8_quant_produces_masks() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.1, 0.1, 0.9, 0.9)];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            0,
        );
        let coeffs = make_i16_quant(&[1, NUM_PROTOS], &gen_coeffs_i16(1, NUM_PROTOS), 0.01, 0);
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let result = cpu.materialize_scaled_segmentations(&detect, &proto_data, None, 64, 64);
        assert!(
            result.is_ok(),
            "materialize_scaled failed: {:?}",
            result.err()
        );
        let segs = result.unwrap();
        assert_eq!(segs.len(), 1);
        let seg = &segs[0];
        assert!(seg.segmentation.shape()[0] > 0);
        assert!(seg.segmentation.shape()[1] > 0);
    }

    // ── Scaled: i16 missing quant → f32 fallback ───────────────────

    #[test]
    fn materialize_scaled_i16_no_quant_falls_back_to_f32() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.2, 0.2, 0.8, 0.8)];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            0,
        );
        let coeffs = make_i16_raw(&[1, NUM_PROTOS], &gen_coeffs_i16(1, NUM_PROTOS));
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let result = cpu.materialize_scaled_segmentations(&detect, &proto_data, None, 64, 64);
        assert!(
            result.is_ok(),
            "missing coeff quant should fall back to f32 path, got: {:?}",
            result.err()
        );
        assert_eq!(result.unwrap().len(), 1);
    }

    // ── i16×i8 parity with f32 reference ───────────────────────────

    #[test]
    fn materialize_proto_i16_i8_matches_f32_reference() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.1, 0.1, 0.9, 0.9), det(0.3, 0.3, 0.7, 0.7)];
        let n_det = detect.len();
        let scale_c = 0.01_f32;
        let scale_p = 0.02_f32;
        let raw_protos = gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS);
        let raw_coeffs = gen_coeffs_i16(n_det, NUM_PROTOS);

        // Build f32 reference (dequantized manually).
        let protos_f32: Vec<f32> = raw_protos.iter().map(|&v| v as f32 * scale_p).collect();
        let coeffs_f32: Vec<f32> = raw_coeffs.iter().map(|&v| v as f32 * scale_c).collect();
        let proto_data_f32 = ProtoData {
            mask_coefficients: make_f32(&[n_det, NUM_PROTOS], &coeffs_f32),
            protos: make_f32(&[PROTO_H, PROTO_W, NUM_PROTOS], &protos_f32),
            layout: ProtoLayout::Nhwc,
        };

        let proto_data_int = ProtoData {
            mask_coefficients: make_i16_quant(&[n_det, NUM_PROTOS], &raw_coeffs, scale_c, 0),
            protos: make_i8_quant(&[PROTO_H, PROTO_W, NUM_PROTOS], &raw_protos, scale_p, 0),
            layout: ProtoLayout::Nhwc,
        };

        let segs_f32 = cpu
            .materialize_segmentations(&detect, &proto_data_f32, None)
            .unwrap();
        let segs_int = cpu
            .materialize_segmentations(&detect, &proto_data_int, None)
            .unwrap();

        assert_eq!(segs_f32.len(), segs_int.len());
        for (sf, si) in segs_f32.iter().zip(segs_int.iter()) {
            assert_eq!(sf.segmentation.shape(), si.segmentation.shape());
            use edgefirst_tensor::{TensorMapTrait as _, TensorTrait as _};
            let mf = sf
                .segmentation
                .as_typed::<u8>()
                .unwrap()
                .map_read()
                .unwrap();
            let mi = si
                .segmentation
                .as_typed::<u8>()
                .unwrap()
                .map_read()
                .unwrap();
            let (af, ai) = (mf.as_slice(), mi.as_slice());
            let total = af.len();
            let mismatches = af.iter().zip(ai.iter()).filter(|(a, b)| a != b).count();
            let pct = mismatches as f64 / total as f64 * 100.0;
            assert!(
                pct < 5.0,
                "mask mismatch {mismatches}/{total} ({pct:.1}%) exceeds 5% threshold"
            );
        }
    }

    // ── Multiple detections ────────────────────────────────────────

    #[test]
    fn materialize_proto_i16_multiple_detections() {
        let cpu = CPUProcessor::new();
        let detect = vec![
            det(0.0, 0.0, 0.5, 0.5),
            det(0.5, 0.5, 1.0, 1.0),
            det(0.1, 0.1, 0.3, 0.3),
        ];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            0,
        );
        let coeffs = make_i16_quant(&[3, NUM_PROTOS], &gen_coeffs_i16(3, NUM_PROTOS), 0.01, 0);
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let segs = cpu
            .materialize_segmentations(&detect, &proto_data, None)
            .unwrap();
        assert_eq!(segs.len(), 3);
    }

    // ── Empty detections ───────────────────────────────────────────

    #[test]
    fn materialize_proto_i16_empty_detections() {
        let cpu = CPUProcessor::new();
        let detect: Vec<DetectBox> = vec![];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            0,
        );
        let coeffs = make_i16_quant(&[0, NUM_PROTOS], &[], 0.01, 0);
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let segs = cpu
            .materialize_segmentations(&detect, &proto_data, None)
            .unwrap();
        assert!(segs.is_empty());
    }

    // ── Scaled parity ──────────────────────────────────────────────

    #[test]
    fn materialize_scaled_i16_i8_matches_f32_reference() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.1, 0.1, 0.9, 0.9)];
        let scale_c = 0.01_f32;
        let scale_p = 0.02_f32;
        let raw_protos = gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS);
        let raw_coeffs = gen_coeffs_i16(1, NUM_PROTOS);

        let protos_f32: Vec<f32> = raw_protos.iter().map(|&v| v as f32 * scale_p).collect();
        let coeffs_f32: Vec<f32> = raw_coeffs.iter().map(|&v| v as f32 * scale_c).collect();
        let proto_data_f32 = ProtoData {
            mask_coefficients: make_f32(&[1, NUM_PROTOS], &coeffs_f32),
            protos: make_f32(&[PROTO_H, PROTO_W, NUM_PROTOS], &protos_f32),
            layout: ProtoLayout::Nhwc,
        };
        let proto_data_int = ProtoData {
            mask_coefficients: make_i16_quant(&[1, NUM_PROTOS], &raw_coeffs, scale_c, 0),
            protos: make_i8_quant(&[PROTO_H, PROTO_W, NUM_PROTOS], &raw_protos, scale_p, 0),
            layout: ProtoLayout::Nhwc,
        };

        let (w, h) = (64_u32, 64_u32);
        let segs_f32 = cpu
            .materialize_scaled_segmentations(&detect, &proto_data_f32, None, w, h)
            .unwrap();
        let segs_int = cpu
            .materialize_scaled_segmentations(&detect, &proto_data_int, None, w, h)
            .unwrap();

        assert_eq!(segs_f32.len(), segs_int.len());
        for (sf, si) in segs_f32.iter().zip(segs_int.iter()) {
            assert_eq!(sf.segmentation.shape(), si.segmentation.shape());
            use edgefirst_tensor::{TensorMapTrait as _, TensorTrait as _};
            let mf = sf
                .segmentation
                .as_typed::<u8>()
                .unwrap()
                .map_read()
                .unwrap();
            let mi = si
                .segmentation
                .as_typed::<u8>()
                .unwrap()
                .map_read()
                .unwrap();
            let (af, ai) = (mf.as_slice(), mi.as_slice());
            let total = af.len();
            let mismatches = af.iter().zip(ai.iter()).filter(|(a, b)| a != b).count();
            let pct = mismatches as f64 / total as f64 * 100.0;
            assert!(
                pct < 5.0,
                "scaled mask mismatch {mismatches}/{total} ({pct:.1}%) exceeds 5% threshold"
            );
        }
    }

    // ── i8×i8 path ─────────────────────────────────────────────────

    #[test]
    fn materialize_proto_i8_i8_regression() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.1, 0.1, 0.9, 0.9)];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            0,
        );
        let coeffs = make_i8_quant(&[1, NUM_PROTOS], &gen_coeffs_i8(1, NUM_PROTOS), 0.01, 0);
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let result = cpu.materialize_segmentations(&detect, &proto_data, None);
        assert!(result.is_ok(), "i8×i8 regression: {:?}", result.err());
        assert_eq!(result.unwrap().len(), 1);
    }

    #[test]
    fn materialize_proto_i8_i8_is_the_exact_integer_sign() {
        use edgefirst_tensor::{TensorMapTrait as _, TensorTrait as _};
        let cpu = CPUProcessor::new();
        let (h, w) = (13usize, 29usize);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as i64
        };
        let detect = vec![
            det(0.0, 0.0, 1.0, 1.0),
            det(0.1, 0.2, 0.7, 0.9),
            det(0.9, 0.9, 1.0, 1.0),
            det(0.31, 0.4, 0.33, 0.45),
        ];
        for k in [32usize, 7] {
            let protos: Vec<i8> = (0..h * w * k).map(|_| (next() % 256 - 128) as i8).collect();
            let coeffs: Vec<i8> = (0..detect.len() * k)
                .map(|_| (next() % 256 - 128) as i8)
                .collect();
            let mut nchw = vec![0i8; protos.len()];
            for (i, &v) in protos.iter().enumerate() {
                nchw[(i % k) * h * w + i / k] = v;
            }
            // (200, -300) lies outside i8: the scalar loop runs.
            for (zc, zp) in [(20, -115), (0, 0), (-128, 127), (200, -300)] {
                for (layout, data, shape) in [
                    (ProtoLayout::Nhwc, &protos, [h, w, k]),
                    (ProtoLayout::Nchw, &nchw, [k, h, w]),
                ] {
                    let proto_data = ProtoData {
                        mask_coefficients: make_i8_quant(&[detect.len(), k], &coeffs, 0.01, zc),
                        protos: make_i8_quant(&shape, data, 0.02, zp),
                        layout,
                    };
                    let segs = cpu
                        .materialize_segmentations(&detect, &proto_data, None)
                        .unwrap();
                    for (i, (d, seg)) in detect.iter().zip(&segs).enumerate() {
                        let (x0, y0, _, _, roi_w, roi_h) = super::bbox_to_proto_roi(d, w, h);
                        let c = &coeffs[i * k..(i + 1) * k];
                        let m = seg
                            .segmentation
                            .as_typed::<u8>()
                            .unwrap()
                            .map_read()
                            .unwrap();
                        let got = m.as_slice();
                        assert_eq!(got.len(), roi_h * roi_w);
                        for (j, &g) in got.iter().enumerate() {
                            let px = (y0 + j / roi_w) * w + x0 + j % roi_w;
                            let logit: i64 = c
                                .iter()
                                .enumerate()
                                .map(|(q, &cv)| {
                                    (i64::from(cv) - i64::from(zc))
                                        * (i64::from(protos[px * k + q]) - i64::from(zp))
                                })
                                .sum();
                            let want = if logit > 0 { 255 } else { 0 };
                            assert_eq!(g, want, "{layout:?} k {k} zc {zc} zp {zp} det {i} px {j}");
                        }
                    }
                }
            }
        }
    }

    /// Deterministic xorshift values for the sweep tests.
    struct Sweep(u64);

    impl Sweep {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }

        fn i8(&mut self) -> i8 {
            (self.next() >> 56) as u8 as i8
        }
    }

    #[test]
    fn nhwc_i8_logits_shared_equal_the_scalar_loop() {
        let (h, w) = (9usize, 23usize);
        let mut rng = Sweep(0x9e37_79b9_7f4a_7c15);
        for k in [32usize, 7, 40] {
            let protos: Vec<i8> = (0..h * w * k).map(|_| rng.i8()).collect();
            let coeff: Vec<i8> = (0..k).map(|_| rng.i8()).collect();
            let sums: Vec<i32> = protos
                .chunks_exact(k)
                .map(|p| p.iter().map(|&v| i32::from(v)).sum())
                .collect();
            for (zp_c, zp_p) in [(20, -115), (0, 0), (-128, 127), (127, -128)] {
                for (x0, y0, roi_w, roi_h) in [(0, 0, w, h), (3, 2, 17, 5), (22, 8, 1, 1)] {
                    let crop = super::NhwcCrop {
                        proto_w: w,
                        num_protos: k,
                        x0,
                        y0,
                        roi_w,
                    };
                    let mut want = vec![0i32; roi_w * roi_h];
                    super::nhwc_i8_logits_scalar(
                        &coeff, zp_c, &protos, zp_p, &sums, crop, &mut want,
                    );
                    #[cfg(target_arch = "aarch64")]
                    for dotprod in [false, std::arch::is_aarch64_feature_detected!("dotprod")] {
                        let mut got = vec![i32::MIN; roi_w * roi_h];
                        // SAFETY: `dotprod` is true only when FEAT_DotProd was detected.
                        unsafe {
                            super::nhwc_i8_logits_shared(
                                dotprod, &coeff, zp_c, &protos, zp_p, crop, &mut got,
                            )
                        }
                        .unwrap();
                        assert_eq!(
                            got, want,
                            "k {k} zp ({zp_c}, {zp_p}) crop ({x0}, {y0}) dotprod {dotprod}"
                        );
                    }
                    for (j, &l) in want.iter().enumerate() {
                        let px = (y0 + j / roi_w) * w + x0 + j % roi_w;
                        let exact: i64 = coeff
                            .iter()
                            .zip(&protos[px * k..(px + 1) * k])
                            .map(|(&c, &p)| {
                                (i64::from(c) - i64::from(zp_c)) * (i64::from(p) - i64::from(zp_p))
                            })
                            .sum();
                        assert_eq!(i64::from(l), exact);
                    }
                }
            }
        }
    }

    /// A sign flip between two f32 dot products of the same data: `|margin|` (exact, float64) in
    /// units of `2⁻²⁴ · mag`, where `mag` bounds what either sum's rounding scales with.
    struct Flips {
        count: usize,
        total: usize,
        worst: f64,
    }

    impl Flips {
        /// A flip needs `|margin| ≤ (3K + 12)·u·M`, the sum of every path's rounding bound.
        fn bound(k: usize) -> f64 {
            (3 * k + 12) as f64
        }

        fn record(&mut self, name: &str, k: usize, new: bool, old: bool, margin: f64, mag: f64) {
            self.total += 1;
            if new == old {
                return;
            }
            self.count += 1;
            let units = margin.abs() / (mag * f64::from(f32::EPSILON) / 2.0);
            self.worst = self.worst.max(units / Self::bound(k));
            assert!(
                units <= Self::bound(k),
                "{name} k {k}: flip at margin {margin} = {units:.1} units > {}",
                Self::bound(k)
            );
        }
    }

    /// A sequential four-term dot product.
    fn sequential(coeff: &[f32], p: impl Fn(usize) -> f32) -> f32 {
        let k = coeff.len();
        let mut acc = 0.0_f32;
        let mut i = 0;
        while i + 4 <= k {
            acc += coeff[i] * p(i)
                + coeff[i + 1] * p(i + 1)
                + coeff[i + 2] * p(i + 2)
                + coeff[i + 3] * p(i + 3);
            i += 4;
        }
        while i < k {
            acc += coeff[i] * p(i);
            i += 1;
        }
        acc
    }

    #[test]
    fn float_sign_paths_flip_only_near_zero() {
        use edgefirst_tensor::QuantMode;
        let mut rng = Sweep(0x2545_f491_4f6c_dd1d);
        let mut flips = Flips {
            count: 0,
            total: 0,
            worst: 0.0,
        };
        let px = 8usize;
        for k in [32usize, 7, 40] {
            for _ in 0..400 {
                // f32 and f16 protos: each pixel's last channel cancels the rest, so sums sit at
                // the rounding level of the threshold.
                let coeff: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0).collect();
                let c_last = if coeff[k - 1] == 0.0 {
                    1.0
                } else {
                    coeff[k - 1]
                };
                let mut coeff = coeff;
                coeff[k - 1] = c_last;
                let mut pf = vec![0f32; px * k];
                for row in pf.chunks_exact_mut(k) {
                    let mut s = 0f64;
                    for (v, &c) in row.iter_mut().zip(&coeff).take(k - 1) {
                        *v = rng.unit() * 3.0;
                        s += f64::from(c) * f64::from(*v);
                    }
                    row[k - 1] = (-s / f64::from(c_last)) as f32;
                }
                let ph: Vec<half::f16> = pf.iter().map(|&v| half::f16::from_f32(v)).collect();
                let new_f32 =
                    super::fused_dot_sign_f32_slice(&pf, &coeff, 1, px, 0, 0, 1, px, k).unwrap();
                let new_f16 =
                    super::fused_dot_sign_f16_slice(&ph, &coeff, 1, px, 0, 0, 1, px, k).unwrap();
                let old_f16 =
                    super::fused_dot_sign_f16_slice_scalar(&ph, &coeff, px, 0, 0, 1, px, k)
                        .unwrap();
                let mut scaled = vec![0f32; px];
                let scaled_ok = super::row_dot_f32(&coeff, &pf, &mut scaled);
                for j in 0..px {
                    let pj = |i: usize| pf[j * k + i];
                    let hj = |i: usize| ph[j * k + i].to_f32();
                    let exact = |p: &dyn Fn(usize) -> f32| -> (f64, f64) {
                        coeff
                            .iter()
                            .enumerate()
                            .fold((0.0, 0.0), |(s, m), (i, &c)| {
                                let t = f64::from(c) * f64::from(p(i));
                                (s + t, m + t.abs())
                            })
                    };
                    let (m32, a32) = exact(&pj);
                    let old32 = sequential(&coeff, pj) > 0.0;
                    flips.record("f32", k, new_f32[[0, j, 0]] == 255, old32, m32, a32);
                    if scaled_ok {
                        flips.record("scaled f32", k, scaled[j] > 0.0, old32, m32, a32);
                    }
                    let (m16, a16) = exact(&hj);
                    flips.record(
                        "f16",
                        k,
                        new_f16[[0, j, 0]] == 255,
                        old_f16[[0, j, 0]] == 255,
                        m16,
                        a16,
                    );
                }

                // i8 protos with float coefficients: the last coefficient cancels the rest.
                let p8: Vec<i8> = (0..k).map(|_| rng.i8()).collect();
                let zp = (rng.next() % 41) as i32 - 20;
                let scale = 0.0213_f32;
                let last = i32::from(p8[k - 1]) - zp;
                if last == 0 {
                    continue;
                }
                let mut c8: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0).collect();
                let s: f64 = (0..k - 1)
                    .map(|i| f64::from(c8[i]) * f64::from(i32::from(p8[i]) - zp))
                    .sum();
                c8[k - 1] = (-s / f64::from(last)) as f32;
                let quant = edgefirst_tensor::Quantization::per_tensor(scale, zp);
                assert!(matches!(quant.mode(), QuantMode::PerTensor { .. }));
                let new_dq = super::fused_dequant_dot_sign_i8_slice(
                    &p8, &c8, &quant, 1, 1, 0, 0, 1, 1, k, false,
                )
                .unwrap();
                let sc: Vec<f32> = c8.iter().map(|&c| c * scale).collect();
                let zp_offset = zp as f32 * sc.iter().take(k).sum::<f32>();
                let old_dq = sequential(&sc, |i| p8[i] as f32) > zp_offset;
                let (mut mdq, mut adq) = (-f64::from(zp_offset), f64::from(zp_offset).abs());
                for (&c, &p) in sc.iter().zip(&p8) {
                    mdq += f64::from(c) * f64::from(p);
                    adq += (f64::from(c) * f64::from(p)).abs();
                }
                flips.record("i8 dequant", k, new_dq[[0, 0, 0]] == 255, old_dq, mdq, adq);

                let mut shifted = [0f32];
                let zpf = zp as f32;
                if super::row_dot_i8_shifted(zpf, &c8, &p8, &mut shifted) {
                    let old = sequential(&c8, |i| p8[i] as f32 - zpf) > 0.0;
                    let (mut m, mut a) = (0f64, 0f64);
                    for (&c, &p) in c8.iter().zip(&p8) {
                        m += f64::from(c) * (f64::from(p) - f64::from(zpf));
                        a += (f64::from(c) * f64::from(p)).abs()
                            + (f64::from(c) * f64::from(zpf)).abs();
                    }
                    flips.record("scaled i8", k, shifted[0] > 0.0, old, m, a);
                }
            }
        }
        println!(
            "float sign paths: {} of {} values flip, worst margin {:.3} of (3K + 12)·2⁻²⁴·M",
            flips.count, flips.total, flips.worst
        );
        #[cfg(target_arch = "aarch64")]
        assert!(flips.count > 0, "no near-threshold value flipped");
    }

    // ── Non-zero zero_point ────────────────────────────────────────

    #[test]
    fn materialize_proto_i16_nonzero_zp() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.1, 0.1, 0.9, 0.9)];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            -10,
        );
        let coeffs = make_i16_quant(&[1, NUM_PROTOS], &gen_coeffs_i16(1, NUM_PROTOS), 0.01, 5);
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let result = cpu.materialize_segmentations(&detect, &proto_data, None);
        assert!(result.is_ok(), "nonzero zp failed: {:?}", result.err());
        assert_eq!(result.unwrap().len(), 1);
    }

    // ── Scaled: non-zero zero_point ────────────────────────────────

    #[test]
    fn materialize_scaled_i16_nonzero_zp() {
        let cpu = CPUProcessor::new();
        let detect = vec![det(0.1, 0.1, 0.9, 0.9)];
        let protos = make_i8_quant(
            &[PROTO_H, PROTO_W, NUM_PROTOS],
            &gen_protos_i8(PROTO_H, PROTO_W, NUM_PROTOS),
            0.02,
            -10,
        );
        let coeffs = make_i16_quant(&[1, NUM_PROTOS], &gen_coeffs_i16(1, NUM_PROTOS), 0.01, 5);
        let proto_data = ProtoData {
            mask_coefficients: coeffs,
            protos,
            layout: ProtoLayout::Nhwc,
        };
        let result = cpu.materialize_scaled_segmentations(&detect, &proto_data, None, 64, 64);
        assert!(
            result.is_ok(),
            "scaled nonzero zp failed: {:?}",
            result.err()
        );
        assert_eq!(result.unwrap().len(), 1);
    }

    /// Every mask of `segs` as bytes.
    fn mask_bytes(segs: &[edgefirst_tensor::Segmentation]) -> Vec<Vec<u8>> {
        use edgefirst_tensor::{TensorMapTrait as _, TensorTrait as _};
        segs.iter()
            .map(|s| {
                let m = s.segmentation.as_typed::<u8>().unwrap().map_read().unwrap();
                m.as_slice().to_vec()
            })
            .collect()
    }

    /// `i16` coefficients over NHWC `i8` protos give the same masks as the same data in NCHW.
    #[test]
    fn i16_masks_match_between_nhwc_and_nchw() {
        let (h, w, k) = (24usize, 20usize, 32usize);
        let mut rng = Sweep(0x6a09_e667_f3bc_c908);
        let nhwc: Vec<i8> = (0..h * w * k).map(|_| rng.i8()).collect();
        let mut nchw = vec![0i8; nhwc.len()];
        for (p, px) in nhwc.chunks_exact(k).enumerate() {
            for (c, &v) in px.iter().enumerate() {
                nchw[c * h * w + p] = v;
            }
        }
        let detect = vec![
            det(0.1, 0.1, 0.9, 0.9),
            det(0.0, 0.0, 0.4, 0.6),
            det(0.55, 0.3, 1.0, 1.0),
            det(0.3, 0.45, 0.35, 0.5),
        ];
        let coeffs: Vec<i16> = (0..detect.len() * k)
            .map(|_| (rng.i8() as i16) * 100 + rng.i8() as i16)
            .collect();
        let cpu = CPUProcessor::new();
        for (zp_c, zp_p) in [(20, -115), (0, -115), (-300, 0), (0, 0), (40000, 3)] {
            let data = |layout: ProtoLayout| {
                let (shape, src) = match layout {
                    ProtoLayout::Nhwc => ([h, w, k], &nhwc),
                    ProtoLayout::Nchw => ([k, h, w], &nchw),
                };
                ProtoData {
                    mask_coefficients: make_i16_quant(&[detect.len(), k], &coeffs, 0.01, zp_c),
                    protos: make_i8_quant(&shape, src, 0.02, zp_p),
                    layout,
                }
            };
            let (a, b) = (data(ProtoLayout::Nhwc), data(ProtoLayout::Nchw));
            let ctx = format!("zp ({zp_c}, {zp_p})");
            let proto = |d: &ProtoData| cpu.materialize_segmentations(&detect, d, None);
            let (pa, pb) = (proto(&a).unwrap(), proto(&b).unwrap());
            assert_eq!(mask_bytes(&pa), mask_bytes(&pb), "proto {ctx}");
            let scaled = |d: &ProtoData| {
                cpu.materialize_scaled_segmentations(&detect, d, None, 97, 61)
                    .unwrap()
            };
            assert_eq!(
                mask_bytes(&scaled(&a)),
                mask_bytes(&scaled(&b)),
                "scaled {ctx}"
            );
        }
    }

    /// `f32` coefficients over NHWC `i8` protos give the same masks as the same data in NCHW.
    /// Every product and sum is exact in `f32`.
    #[test]
    fn f32_coefficient_masks_match_between_nhwc_and_nchw() {
        use edgefirst_tensor::{Tensor, TensorDyn};
        let (h, w, k) = (24usize, 20usize, 32usize);
        let mut rng = Sweep(0x3c6e_f372_fe94_f82b);
        let nhwc: Vec<i8> = (0..h * w * k).map(|_| rng.i8()).collect();
        let mut nchw = vec![0i8; nhwc.len()];
        for (p, px) in nhwc.chunks_exact(k).enumerate() {
            for (c, &v) in px.iter().enumerate() {
                nchw[c * h * w + p] = v;
            }
        }
        let detect = vec![
            det(0.1, 0.1, 0.9, 0.9),
            det(0.0, 0.0, 0.4, 0.6),
            det(0.55, 0.3, 1.0, 1.0),
            det(0.3, 0.45, 0.35, 0.5),
        ];
        let coeffs: Vec<f32> = (0..detect.len() * k)
            .map(|_| f32::from(rng.i8()) / 8.0)
            .collect();
        let cpu = CPUProcessor::new();
        for zp_p in [-115, 0, 3] {
            let data = |layout: ProtoLayout| {
                let (shape, src) = match layout {
                    ProtoLayout::Nhwc => ([h, w, k], &nhwc),
                    ProtoLayout::Nchw => ([k, h, w], &nchw),
                };
                ProtoData {
                    mask_coefficients: TensorDyn::F32(
                        Tensor::<f32>::from_slice(&coeffs, &[detect.len(), k]).unwrap(),
                    ),
                    protos: make_i8_quant(&shape, src, 0.03125, zp_p),
                    layout,
                }
            };
            let masks = |layout| {
                let segs = cpu
                    .materialize_segmentations(&detect, &data(layout), None)
                    .unwrap();
                mask_bytes(&segs)
            };
            let (a, b) = (masks(ProtoLayout::Nhwc), masks(ProtoLayout::Nchw));
            assert!(a.iter().flatten().any(|&v| v == 255) && a.iter().flatten().any(|&v| v == 0));
            assert_eq!(a, b, "zp {zp_p}");
        }
    }

    /// The fused dot product and proto sum equal the dot product and a separate sum.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dot_sum_i16_i8_is_the_dot_and_the_sum() {
        let mut rng = Sweep(0xbb67_ae85_84ca_a73b);
        for k in [0usize, 1, 7, 8, 9, 32, 40, 100] {
            let c: Vec<i16> = (0..k).map(|_| (rng.next() >> 48) as i16).collect();
            let p: Vec<i8> = (0..k).map(|_| rng.i8()).collect();
            // SAFETY: both slices hold `k` elements.
            let (dot, sum) = unsafe { super::dot_sum_i16_i8_neon(c.as_ptr(), p.as_ptr(), k) };
            // SAFETY: as above.
            let want = unsafe { super::dot_i16_i8_neon(c.as_ptr(), p.as_ptr(), k) };
            assert_eq!(dot, want, "k {k}");
            assert_eq!(sum, p.iter().map(|&v| i32::from(v)).sum::<i32>(), "k {k}");
        }
    }
}
