// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Internal YOLO decoder kernels.
//!
//! All items in this module are `pub(crate)`. The public API surface for
//! decoding is [`crate::Decoder`] + [`crate::DecoderBuilder`].

use ndarray::{
    parallel::prelude::{IntoParallelIterator, ParallelIterator},
    s, Array2, Array3, ArrayView1, ArrayView2, ArrayView3, Axis,
};

use crate::alloc::TryCollectOrdered;
use num_traits::{AsPrimitive, Float, PrimInt, Signed, WrappingAdd, WrappingMul, WrappingSub};

use crate::{
    alloc,
    byte::{
        decode_candidates_quant, nms_class_aware_int_on, nms_extra_class_aware_int_on,
        nms_extra_int_on, nms_int_on, quantize_score_threshold,
    },
    configs::Nms,
    dequant_detect_box,
    float::{
        decode_candidates, nms_class_aware_float_on, nms_extra_class_aware_float_on,
        nms_extra_float_on, nms_float_on,
    },
    instance_mask::{dequant_protos, threshold_mask, FloatPlan, Isa, QuantPlan},
    neon_dispatch::{sort_by_int_score_desc, sort_by_score_desc},
    BBoxTypeTrait, BoundingBox, DecoderResult, DetectBox, DetectBoxQuantized, ProtoData,
    ProtoLayout, Quantization, Segmentation, XYWH, XYXY,
};

/// Maximum number of above-threshold candidates the test-only seg-det
/// wrappers feed to NMS, applied as a top-K-by-score truncation before
/// NMS. Matches the Ultralytics `max_nms` default.
#[cfg(test)]
pub(crate) const MAX_NMS_CANDIDATES: usize = 30_000;

/// Default detection cap for the test-only shims when the output `Vec` has
/// no capacity; matches the `DecoderBuilder` `max_det` default.
#[cfg(test)]
pub(crate) const DEFAULT_MAX_DETECTIONS: usize = 300;

/// A decode candidate the pre-NMS cap, NMS and the `max_det` cap rank by
/// score: a float or quantized box, alone or with a payload (anchor index,
/// mask coefficients).
pub(crate) trait ScoredCandidate: Sized + Send + Sync {
    /// Score used for ranking. Quantized boxes rank on the raw quantized
    /// score.
    type Score: Copy;

    fn score_key(&self) -> Self::Score;

    /// Ascending comparison of two scores.
    fn cmp_score(a: &Self::Score, b: &Self::Score) -> std::cmp::Ordering;

    /// Sort `boxes` by descending score, equal scores keeping their order. `boxes` is unchanged
    /// on error.
    fn sort_desc(boxes: &mut Vec<Self>) -> DecoderResult<()>;

    /// Run NMS in `mode` over `boxes` on `isa`, stopping once `max_det` survive.
    fn suppress(
        isa: Isa,
        mode: Nms,
        iou: f32,
        max_det: usize,
        boxes: Vec<Self>,
    ) -> DecoderResult<Vec<Self>>;
}

impl ScoredCandidate for DetectBox {
    type Score = f32;
    fn score_key(&self) -> f32 {
        self.score
    }
    fn cmp_score(a: &f32, b: &f32) -> std::cmp::Ordering {
        a.total_cmp(b)
    }
    fn sort_desc(boxes: &mut Vec<Self>) -> DecoderResult<()> {
        sort_by_score_desc(boxes, |b| b.score_key())
    }
    fn suppress(
        isa: Isa,
        mode: Nms,
        iou: f32,
        max_det: usize,
        boxes: Vec<Self>,
    ) -> DecoderResult<Vec<Self>> {
        dispatch_nms_float(isa, Some(mode), iou, Some(max_det), boxes)
    }
}

impl<S: PrimInt + AsPrimitive<f32> + Send + Sync> ScoredCandidate for DetectBoxQuantized<S> {
    type Score = S;
    fn score_key(&self) -> S {
        self.score
    }
    fn cmp_score(a: &S, b: &S) -> std::cmp::Ordering {
        a.cmp(b)
    }
    fn sort_desc(boxes: &mut Vec<Self>) -> DecoderResult<()> {
        sort_by_int_score_desc(boxes, |b| b.score_key())
    }
    fn suppress(
        isa: Isa,
        mode: Nms,
        iou: f32,
        max_det: usize,
        boxes: Vec<Self>,
    ) -> DecoderResult<Vec<Self>> {
        dispatch_nms_int(isa, Some(mode), iou, Some(max_det), boxes)
    }
}

impl<E: Send + Sync> ScoredCandidate for (DetectBox, E) {
    type Score = f32;
    fn score_key(&self) -> f32 {
        self.0.score
    }
    fn cmp_score(a: &f32, b: &f32) -> std::cmp::Ordering {
        a.total_cmp(b)
    }
    fn sort_desc(boxes: &mut Vec<Self>) -> DecoderResult<()> {
        sort_by_score_desc(boxes, |b| b.score_key())
    }
    fn suppress(
        isa: Isa,
        mode: Nms,
        iou: f32,
        max_det: usize,
        boxes: Vec<Self>,
    ) -> DecoderResult<Vec<Self>> {
        dispatch_nms_extra_float(isa, Some(mode), iou, Some(max_det), boxes)
    }
}

impl<S: PrimInt + AsPrimitive<f32> + Send + Sync, E: Send + Sync> ScoredCandidate
    for (DetectBoxQuantized<S>, E)
{
    type Score = S;
    fn score_key(&self) -> S {
        self.0.score
    }
    fn cmp_score(a: &S, b: &S) -> std::cmp::Ordering {
        a.cmp(b)
    }
    fn sort_desc(boxes: &mut Vec<Self>) -> DecoderResult<()> {
        sort_by_int_score_desc(boxes, |b| b.score_key())
    }
    fn suppress(
        isa: Isa,
        mode: Nms,
        iou: f32,
        max_det: usize,
        boxes: Vec<Self>,
    ) -> DecoderResult<Vec<Self>> {
        dispatch_nms_extra_int(isa, Some(mode), iou, Some(max_det), boxes)
    }
}

/// Keep the `top_k` highest-scoring candidates in place, in their original
/// order. No-op when `top_k` is 0 (unbounded) or when `boxes.len() <= top_k`.
///
/// Equal scores at the cut keep the earlier candidates. Runs in O(N): one
/// partial select over a copy of the scores, then one `retain` pass.
pub(crate) fn truncate_to_top_k_by_score<T: ScoredCandidate>(
    boxes: &mut Vec<T>,
    top_k: usize,
) -> DecoderResult<()> {
    use std::cmp::Ordering;
    if top_k == 0 || boxes.len() <= top_k {
        return Ok(());
    }
    let mut scores: Vec<T::Score> = alloc::try_collect(boxes.iter().map(T::score_key))?;
    let (higher, kth, _) = scores.select_nth_unstable_by(top_k - 1, |a, b| T::cmp_score(b, a));
    let kth = *kth;
    let above = higher
        .iter()
        .filter(|s| T::cmp_score(s, &kth) == Ordering::Greater)
        .count();
    let mut ties = top_k - above;
    boxes.retain(|b| match T::cmp_score(&b.score_key(), &kth) {
        Ordering::Greater => true,
        Ordering::Equal if ties > 0 => {
            ties -= 1;
            true
        }
        _ => false,
    });
    Ok(())
}

/// Cap, suppress and cap again on `isa`, the decode's tier: the shared tail of every NMS decode
/// path.
///
/// With NMS enabled, keeps the `pre_nms_top_k` highest-scoring candidates
/// (0 = unbounded), runs NMS in `nms`'s mode, and returns at most `max_det`
/// survivors in descending score order. With NMS bypassed (`nms = None`),
/// returns the `max_det` highest-scoring candidates in descending score
/// order. Equal scores keep candidate (anchor) order throughout.
pub(crate) fn nms_and_cap<T: ScoredCandidate>(
    isa: Isa,
    mut boxes: Vec<T>,
    nms: Option<Nms>,
    iou_threshold: f32,
    pre_nms_top_k: usize,
    max_det: usize,
) -> DecoderResult<Vec<T>> {
    let mut boxes = match nms {
        Some(mode) => {
            {
                let _s = tracing::trace_span!(
                    "decoder.nms_get_boxes.top_k",
                    k = pre_nms_top_k,
                    n = boxes.len()
                )
                .entered();
                truncate_to_top_k_by_score(&mut boxes, pre_nms_top_k)?;
            }
            let _s =
                tracing::trace_span!("decoder.nms_get_boxes.suppress", n = boxes.len()).entered();
            T::suppress(isa, mode, iou_threshold, max_det, boxes)?
        }
        None => {
            truncate_to_top_k_by_score(&mut boxes, max_det)?;
            T::sort_desc(&mut boxes)?;
            boxes
        }
    };
    boxes.truncate(max_det);
    Ok(boxes)
}

/// Dispatches to the appropriate NMS function based on mode for float boxes.
///
/// `max_det` is the post-NMS detection cap; when present the greedy loop
/// stops once that many survivors are confirmed. Pass `None` to run the
/// full suppression.
///
/// `nms` must be a concrete mode, not `Nms::Auto`.
pub(crate) fn dispatch_nms_float(
    isa: Isa,
    nms: Option<Nms>,
    iou: f32,
    max_det: Option<usize>,
    boxes: Vec<DetectBox>,
) -> DecoderResult<Vec<DetectBox>> {
    debug_assert_ne!(
        nms,
        Some(Nms::Auto),
        "Nms::Auto must be resolved by the builder"
    );
    match nms {
        Some(Nms::ClassAgnostic) => nms_float_on(isa, iou, max_det, boxes),
        Some(Nms::ClassAware | Nms::Auto) => nms_class_aware_float_on(isa, iou, max_det, boxes),
        None => Ok(boxes), // bypass NMS
    }
}

/// Dispatches to the appropriate NMS function based on mode for float boxes
/// with extra data. `nms` must be a concrete mode (see [`dispatch_nms_float`]).
pub(super) fn dispatch_nms_extra_float<E: Send + Sync>(
    isa: Isa,
    nms: Option<Nms>,
    iou: f32,
    max_det: Option<usize>,
    boxes: Vec<(DetectBox, E)>,
) -> DecoderResult<Vec<(DetectBox, E)>> {
    debug_assert_ne!(
        nms,
        Some(Nms::Auto),
        "Nms::Auto must be resolved by the builder"
    );
    match nms {
        Some(Nms::ClassAgnostic) => nms_extra_float_on(isa, iou, max_det, boxes),
        Some(Nms::ClassAware | Nms::Auto) => {
            nms_extra_class_aware_float_on(isa, iou, max_det, boxes)
        }
        None => Ok(boxes), // bypass NMS
    }
}

/// Dispatches to the appropriate NMS function based on mode for quantized
/// boxes. `nms` must be a concrete mode (see [`dispatch_nms_float`]).
pub(crate) fn dispatch_nms_int<SCORE: PrimInt + AsPrimitive<f32> + Send + Sync>(
    isa: Isa,
    nms: Option<Nms>,
    iou: f32,
    max_det: Option<usize>,
    boxes: Vec<DetectBoxQuantized<SCORE>>,
) -> DecoderResult<Vec<DetectBoxQuantized<SCORE>>> {
    debug_assert_ne!(
        nms,
        Some(Nms::Auto),
        "Nms::Auto must be resolved by the builder"
    );
    match nms {
        Some(Nms::ClassAgnostic) => nms_int_on(isa, iou, max_det, boxes),
        Some(Nms::ClassAware | Nms::Auto) => nms_class_aware_int_on(isa, iou, max_det, boxes),
        None => Ok(boxes), // bypass NMS
    }
}

/// Dispatches to the appropriate NMS function based on mode for quantized boxes
/// with extra data. `nms` must be a concrete mode (see [`dispatch_nms_float`]).
fn dispatch_nms_extra_int<SCORE: PrimInt + AsPrimitive<f32> + Send + Sync, E: Send + Sync>(
    isa: Isa,
    nms: Option<Nms>,
    iou: f32,
    max_det: Option<usize>,
    boxes: Vec<(DetectBoxQuantized<SCORE>, E)>,
) -> DecoderResult<Vec<(DetectBoxQuantized<SCORE>, E)>> {
    debug_assert_ne!(
        nms,
        Some(Nms::Auto),
        "Nms::Auto must be resolved by the builder"
    );
    match nms {
        Some(Nms::ClassAgnostic) => nms_extra_int_on(isa, iou, max_det, boxes),
        Some(Nms::ClassAware | Nms::Auto) => nms_extra_class_aware_int_on(isa, iou, max_det, boxes),
        None => Ok(boxes), // bypass NMS
    }
}

/// Detection cap for the test-only seg-det shims: the caller's `Vec`
/// capacity, else [`DEFAULT_MAX_DETECTIONS`].
#[cfg(test)]
#[inline]
pub(crate) fn cap_or_default<T>(v: &Vec<T>) -> usize {
    if v.capacity() > 0 {
        v.capacity()
    } else {
        DEFAULT_MAX_DETECTIONS
    }
}

// ─── Public free decode_yolo_* convenience wrappers ────────────────────────
//
// These wrappers take the detection cap (`max_det`) and the pre-NMS
// candidate cap (`pre_nms_top_k`) explicitly.

/// Decodes YOLO detection outputs from quantized tensors into detection boxes.
///
/// Boxes are expected to be in XYWH format.
///
/// Expected shapes of inputs:
/// - output: (4 + num_classes, num_boxes)
///
/// At most `pre_nms_top_k` candidates (0 = unbounded) enter NMS, and at most
/// `max_det` detections are returned.
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_yolo_det<BOX: PrimInt + AsPrimitive<f32> + Send + Sync>(
    output: (ArrayView2<BOX>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<BOX>,
{
    impl_yolo_quant::<XYWH, _>(
        output,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
        output_boxes,
    )
}

/// Decodes YOLO detection outputs from float tensors into detection boxes.
///
/// Boxes are expected to be in XYWH format.
///
/// Expected shapes of inputs:
/// - output: (4 + num_classes, num_boxes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_yolo_det_float<T>(
    output: ArrayView2<T>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    T: Float + AsPrimitive<f32> + Send + Sync + 'static,
    f32: AsPrimitive<T>,
{
    impl_yolo_float::<XYWH, _>(
        output,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
        output_boxes,
    )
}

/// Appends to `candidates` the candidates of one part of a YOLO detection
/// or segmentation output split along its anchor axis, each with its anchor
/// index plus `offset`, the part's first anchor in the joined output. Scores
/// are dequantized by the part's own quantization and candidates keep anchor
/// order. A part whose largest value dequantizes below `score_threshold`
/// appends nothing.
///
/// Expected shape of `part`: (4 + num_classes + num_protos, num_part_boxes),
/// boxes in XYWH.
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes and scores disagree in shape, and
/// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed)
/// when `candidates` cannot grow.
#[allow(clippy::too_many_arguments)]
pub(crate) fn yolo_part_candidates_quant<T: PrimInt + AsPrimitive<f32> + Send + Sync>(
    isa: Isa,
    part: (ArrayView2<T>, Quantization),
    num_protos: usize,
    offset: usize,
    score_threshold: f32,
    multi_label: bool,
    candidates: &mut Vec<(DetectBox, usize)>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<T>,
{
    let (output, quant) = part;
    let (boxes, scores, _) = postprocess_yolo_seg(&output, num_protos);
    yolo_split_part_candidates_quant(
        isa,
        (boxes, quant),
        (scores, quant),
        offset,
        score_threshold,
        multi_label,
        candidates,
    )
}

/// [`yolo_part_candidates_quant`] for a part whose boxes and scores are
/// separate tensors, each with its own quantization. A part whose largest
/// score dequantizes below `score_threshold` appends nothing.
///
/// Expected shapes: `boxes` (num_part_boxes, 4) in XYWH, `scores`
/// (num_part_boxes, num_classes).
///
/// # Errors
/// As [`yolo_part_candidates_quant`].
pub(crate) fn yolo_split_part_candidates_quant<
    BOX: PrimInt + AsPrimitive<f32> + Send + Sync,
    SCORE: PrimInt + AsPrimitive<f32> + Send + Sync,
>(
    isa: Isa,
    boxes: (ArrayView2<BOX>, Quantization),
    scores: (ArrayView2<SCORE>, Quantization),
    offset: usize,
    score_threshold: f32,
    multi_label: bool,
    candidates: &mut Vec<(DetectBox, usize)>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<SCORE>,
{
    let (boxes, quant_boxes) = boxes;
    let (scores, quant_scores) = scores;
    if score_threshold / quant_scores.scale + quant_scores.zero_point as f32
        > SCORE::max_value().as_()
    {
        return Ok(());
    }
    let found = decode_candidates_quant::<XYWH, _, _, _>(
        isa,
        multi_label,
        quantize_score_threshold(score_threshold, quant_scores),
        boxes,
        scores,
        quant_boxes,
        |b, i| (dequant_detect_box(&b, quant_scores), i + offset),
    )?;
    alloc::try_extend(candidates, found)
}

/// [`yolo_part_candidates_quant`] for a float part, compared against
/// `score_threshold` in the part's own type.
///
/// # Errors
/// As [`yolo_part_candidates_quant`].
pub(crate) fn yolo_part_candidates_float<T: Float + AsPrimitive<f32> + Send + Sync>(
    isa: Isa,
    part: ArrayView2<T>,
    num_protos: usize,
    offset: usize,
    score_threshold: f32,
    multi_label: bool,
    candidates: &mut Vec<(DetectBox, usize)>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<T>,
{
    let (boxes, scores, _) = postprocess_yolo_seg(&part, num_protos);
    yolo_split_part_candidates_float(
        isa,
        boxes,
        scores,
        offset,
        score_threshold,
        multi_label,
        candidates,
    )
}

/// [`yolo_split_part_candidates_quant`] for float boxes and scores. A
/// candidate is kept when its score is at or above `score_threshold` as an
/// `f32`.
///
/// # Errors
/// As [`yolo_part_candidates_quant`].
pub(crate) fn yolo_split_part_candidates_float<T: Float + AsPrimitive<f32> + Send + Sync>(
    isa: Isa,
    boxes: ArrayView2<T>,
    scores: ArrayView2<T>,
    offset: usize,
    score_threshold: f32,
    multi_label: bool,
    candidates: &mut Vec<(DetectBox, usize)>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<T>,
{
    let mut found =
        decode_candidates::<XYWH, _, _>(isa, multi_label, score_threshold.as_(), boxes, scores)?;
    found.retain(|(b, _)| b.score >= score_threshold);
    alloc::try_extend(candidates, found.into_iter().map(|(b, i)| (b, i + offset)))
}

/// Runs `per_part` on the survivors of each part of a joined output and
/// returns its results in the order of `survivors`.
///
/// Each survivor's index is an anchor of the joined output; `offsets` holds
/// each part's first anchor, ascending from zero. `per_part` receives the
/// part's index and its survivors, in their order in `survivors`, with
/// part-local anchor indices, and returns one result per survivor in that
/// order.
///
/// # Errors
/// Returns the first error of `per_part`,
/// [`DecoderError::Internal`](crate::DecoderError::Internal) when it returns
/// a different number of results, and
/// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed)
/// when the groups cannot be allocated.
pub(crate) fn map_by_part<R>(
    survivors: Vec<(DetectBox, usize)>,
    offsets: &[usize],
    mut per_part: impl FnMut(usize, Vec<(DetectBox, usize)>) -> crate::DecoderResult<Vec<R>>,
) -> crate::DecoderResult<Vec<R>> {
    let n = survivors.len();
    let mut groups = alloc::try_collect(
        (0..offsets.len()).map(|_| (Vec::<usize>::new(), Vec::<(DetectBox, usize)>::new())),
    )?;
    for (position, (b, anchor)) in survivors.into_iter().enumerate() {
        let part = offsets.partition_point(|&o| o <= anchor).saturating_sub(1);
        let (positions, boxes) = &mut groups[part];
        alloc::try_push(positions, position)?;
        alloc::try_push(boxes, (b, anchor - offsets[part]))?;
    }
    let mut slots: Vec<Option<R>> = alloc::try_collect((0..n).map(|_| None))?;
    for (part, (positions, boxes)) in groups.into_iter().enumerate() {
        if boxes.is_empty() {
            continue;
        }
        let results = per_part(part, boxes)?;
        if results.len() != positions.len() {
            return Err(crate::DecoderError::Internal(format!(
                "part {part} returned {} results for {} survivors",
                results.len(),
                positions.len()
            )));
        }
        for (position, r) in positions.into_iter().zip(results) {
            slots[position] = Some(r);
        }
    }
    alloc::try_collect_results(slots.into_iter().map(|r| {
        r.ok_or_else(|| crate::DecoderError::Internal("survivor without a result".into()))
    }))
}

/// Test-only seg-det quantized decode shim.
///
/// Boxes are expected to be in XYWH format. Expected shapes:
/// - `boxes`: `(4 + num_classes + num_protos, num_boxes)`
/// - `protos`: `(proto_height, proto_width, num_protos)`
///
/// # Errors
/// Returns `DecoderError::InvalidShape` if bounding boxes are not normalized.
#[cfg(test)]
pub(crate) fn decode_yolo_segdet_quant<
    BOX: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + AsPrimitive<f32> + Send + Sync,
    PROTO: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + AsPrimitive<f32> + Send + Sync,
>(
    boxes: (ArrayView2<BOX>, Quantization),
    protos: (ArrayView3<PROTO>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> Result<(), crate::DecoderError>
where
    f32: AsPrimitive<BOX>,
{
    // No `normalized` flag or `input_dims`: box normalization is a no-op.
    let cap = cap_or_default(output_boxes);
    impl_yolo_segdet_quant::<XYWH, _, _>(
        boxes,
        protos,
        score_threshold,
        iou_threshold,
        nms,
        MAX_NMS_CANDIDATES,
        cap,
        None,
        None,
        false, // multi_label
        output_boxes,
        output_masks,
    )
}

/// Test-only seg-det float decode shim. See [`decode_yolo_segdet_quant`].
#[cfg(test)]
pub(crate) fn decode_yolo_segdet_float<T>(
    boxes: ArrayView2<T>,
    protos: ArrayView3<T>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> Result<(), crate::DecoderError>
where
    T: Float + AsPrimitive<f32> + Send + Sync + 'static,
    f32: AsPrimitive<T>,
{
    // No `normalized` flag or `input_dims`: box normalization is a no-op.
    let cap = cap_or_default(output_boxes);
    impl_yolo_segdet_float::<XYWH, _, _>(
        boxes,
        protos,
        score_threshold,
        iou_threshold,
        nms,
        MAX_NMS_CANDIDATES,
        cap,
        None,
        None,
        false, // multi_label
        output_boxes,
        output_masks,
    )
}

/// Decodes YOLO split detection outputs from quantized tensors into detection
/// boxes.
///
/// Boxes are expected to be in XYWH format.
///
/// Expected shapes of inputs:
/// - boxes: (4, num_boxes)
/// - scores: (num_classes, num_boxes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_yolo_split_det_quant<
    BOX: PrimInt + AsPrimitive<i32> + AsPrimitive<f32> + Send + Sync,
    SCORE: PrimInt + AsPrimitive<f32> + Send + Sync,
>(
    boxes: (ArrayView2<BOX>, Quantization),
    scores: (ArrayView2<SCORE>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<SCORE>,
{
    impl_yolo_split_quant::<XYWH, _, _>(
        boxes,
        scores,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
        output_boxes,
    )
}

/// Decodes YOLO split detection outputs from float tensors into detection
/// boxes.
///
/// Boxes are expected to be in XYWH format.
///
/// Expected shapes of inputs:
/// - boxes: (4, num_boxes)
/// - scores: (num_classes, num_boxes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_yolo_split_det_float<T>(
    boxes: ArrayView2<T>,
    scores: ArrayView2<T>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    T: Float + AsPrimitive<f32> + Send + Sync + 'static,
    f32: AsPrimitive<T>,
{
    impl_yolo_split_float::<XYWH, _, _>(
        boxes,
        scores,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
        output_boxes,
    )
}

/// Decodes end-to-end YOLO detection outputs (post-NMS from model).
/// Expects an array of shape `(6, N)`, where the first dimension (rows)
/// corresponds to the 6 per-detection features
/// `[x1, y1, x2, y2, conf, class]` and the second dimension (columns)
/// indexes the `N` detections.
/// Boxes are output directly without NMS (the model already applied NMS).
///
/// Coordinates may be normalized `[0, 1]` or absolute pixel values depending
/// on the model configuration. The caller should check
/// `decoder.normalized_boxes()` to determine which.
///
/// # Errors
///
/// Returns `DecoderError::InvalidShape` if `output` has fewer than 6 rows.
pub(crate) fn decode_yolo_end_to_end_det_float<T>(
    output: ArrayView2<T>,
    score_threshold: f32,
    max_det: usize,
    output_boxes: &mut Vec<DetectBox>,
) -> Result<(), crate::DecoderError>
where
    T: Float + AsPrimitive<f32> + Send + Sync + 'static,
    f32: AsPrimitive<T>,
{
    // Validate input shape: need at least 6 rows (x1, y1, x2, y2, conf, class)
    if output.shape()[0] < 6 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "End-to-end detection output requires at least 6 rows, got {}",
            output.shape()[0]
        )));
    }

    // Input shape: (6, N) -> transpose to (N, 4) for boxes and (N, 1) for scores
    let boxes = output.slice(s![0..4, ..]).reversed_axes();
    let scores = output.slice(s![4..5, ..]).reversed_axes();
    let classes = output.slice(s![5, ..]);
    let mut boxes = decode_candidates::<XYXY, _, _>(
        Isa::current()?,
        false,
        score_threshold.as_(),
        boxes,
        scores,
    )?;
    boxes.truncate(max_det);
    output_boxes.clear();
    output_boxes
        .try_reserve(boxes.len())
        .map_err(|_| alloc::vec_error::<DetectBox>(boxes.len()))?;
    for (mut b, i) in boxes.into_iter() {
        b.label = classes[i].as_() as usize;
        output_boxes.push(b);
    }
    Ok(())
}

/// Decodes end-to-end YOLO detection + segmentation outputs (post-NMS from
/// model).
///
/// Input shapes:
/// - detection: (6 + num_protos, N) where rows are [x1, y1, x2, y2, conf,
///   class, mask_coeff_0, ..., mask_coeff_31]
/// - protos: (proto_height, proto_width, num_protos)
///
/// Boxes are output directly without NMS (model already applied NMS).
/// Coordinates may be normalized [0,1] or pixel values depending on model
/// config.
///
/// # Errors
///
/// Returns `DecoderError::InvalidShape` if:
/// - output has fewer than 7 rows (6 base + at least 1 mask coefficient)
/// - protos shape doesn't match mask coefficients count
pub(crate) fn decode_yolo_end_to_end_segdet_float<T>(
    output: ArrayView2<T>,
    protos: ArrayView3<T>,
    score_threshold: f32,
    max_det: usize,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<crate::Segmentation>,
) -> Result<(), crate::DecoderError>
where
    T: Float + AsPrimitive<f32> + Send + Sync + 'static,
    f32: AsPrimitive<T>,
{
    let (boxes, scores, classes, mask_coeff) =
        postprocess_yolo_end_to_end_segdet(&output, protos.dim().2)?;
    let cap = max_det;
    let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
        boxes,
        scores,
        classes,
        score_threshold,
        cap,
    )?;

    impl_yolo_split_segdet_process_masks(boxes, mask_coeff, protos, output_boxes, output_masks)
}

/// Decodes split end-to-end YOLO detection outputs (post-NMS from model).
///
/// Input shapes (after batch dim removed):
/// - boxes: (4, N) — xyxy pixel coordinates
/// - scores: (1, N) — confidence of the top class
/// - classes: (1, N) — class index of the top class
///
/// Boxes are output directly without NMS (model already applied NMS).
pub(crate) fn decode_yolo_split_end_to_end_det_float<T: Float + AsPrimitive<f32>>(
    boxes: ArrayView2<T>,
    scores: ArrayView2<T>,
    classes: ArrayView2<T>,
    score_threshold: f32,
    max_det: usize,
    output_boxes: &mut Vec<DetectBox>,
) -> Result<(), crate::DecoderError> {
    let n = boxes.shape()[1];

    let cap = max_det;
    output_boxes.clear();

    let (boxes, scores, classes) = postprocess_yolo_split_end_to_end_det(boxes, scores, &classes)?;

    for i in 0..n {
        let score: f32 = scores[[i, 0]].as_();
        if score < score_threshold {
            continue;
        }
        if output_boxes.len() >= cap {
            break;
        }
        alloc::try_push(
            output_boxes,
            DetectBox {
                bbox: BoundingBox {
                    xmin: boxes[[i, 0]].as_(),
                    ymin: boxes[[i, 1]].as_(),
                    xmax: boxes[[i, 2]].as_(),
                    ymax: boxes[[i, 3]].as_(),
                },
                score,
                label: classes[i].as_() as usize,
            },
        )?;
    }
    Ok(())
}

/// Decodes split end-to-end YOLO detection + segmentation outputs.
///
/// Input shapes (after batch dim removed):
/// - boxes: (4, N) — xyxy pixel coordinates
/// - scores: (1, N) — confidence
/// - classes: (1, N) — class index
/// - mask_coeff: (num_protos, N) — mask coefficients per detection
/// - protos: (proto_h, proto_w, num_protos) — prototype masks
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_yolo_split_end_to_end_segdet_float<T>(
    boxes: ArrayView2<T>,
    scores: ArrayView2<T>,
    classes: ArrayView2<T>,
    mask_coeff: ArrayView2<T>,
    protos: ArrayView3<T>,
    score_threshold: f32,
    max_det: usize,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<crate::Segmentation>,
) -> Result<(), crate::DecoderError>
where
    T: Float + AsPrimitive<f32> + Send + Sync + 'static,
    f32: AsPrimitive<T>,
{
    let (boxes, scores, classes, mask_coeff) =
        postprocess_yolo_split_end_to_end_segdet(boxes, scores, &classes, mask_coeff)?;
    let cap = max_det;
    let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
        boxes,
        scores,
        classes,
        score_threshold,
        cap,
    )?;

    impl_yolo_split_segdet_process_masks(boxes, mask_coeff, protos, output_boxes, output_masks)
}

#[allow(clippy::type_complexity)]
pub(crate) fn postprocess_yolo_end_to_end_segdet<'a, T>(
    output: &'a ArrayView2<'_, T>,
    num_protos: usize,
) -> Result<
    (
        ArrayView2<'a, T>,
        ArrayView2<'a, T>,
        ArrayView1<'a, T>,
        ArrayView2<'a, T>,
    ),
    crate::DecoderError,
> {
    // Validate input shape: need at least 7 rows (6 base + at least 1 mask coeff)
    if output.shape()[0] < 7 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "End-to-end segdet output requires at least 7 rows, got {}",
            output.shape()[0]
        )));
    }

    let num_mask_coeffs = output.shape()[0] - 6;
    if num_mask_coeffs != num_protos {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Mask coefficients count ({}) doesn't match protos count ({})",
            num_mask_coeffs, num_protos
        )));
    }

    // Input shape: (6+num_protos, N) -> transpose for postprocessing
    let boxes = output.slice(s![0..4, ..]).reversed_axes();
    let scores = output.slice(s![4..5, ..]).reversed_axes();
    let classes = output.slice(s![5, ..]);
    let mask_coeff = output.slice(s![6.., ..]).reversed_axes();
    Ok((boxes, scores, classes, mask_coeff))
}

/// Postprocess yolo split end to end det by reversing axes of boxes,
/// scores, and flattening the class tensor.
/// Expected input shapes:
/// - boxes: (4, N)
/// - scores: (1, N)
/// - classes: (1, N)
#[allow(clippy::type_complexity)]
pub(crate) fn postprocess_yolo_split_end_to_end_det<'a, 'b, 'c, BOXES, SCORES, CLASS>(
    boxes: ArrayView2<'a, BOXES>,
    scores: ArrayView2<'b, SCORES>,
    classes: &'c ArrayView2<CLASS>,
) -> Result<
    (
        ArrayView2<'a, BOXES>,
        ArrayView2<'b, SCORES>,
        ArrayView1<'c, CLASS>,
    ),
    crate::DecoderError,
> {
    let num_boxes = boxes.shape()[1];
    if boxes.shape()[0] != 4 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end box_coords must be 4, got {}",
            boxes.shape()[0]
        )));
    }

    if scores.shape()[0] != 1 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end scores num_classes must be 1, got {}",
            scores.shape()[0]
        )));
    }

    if classes.shape()[0] != 1 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end classes num_classes must be 1, got {}",
            classes.shape()[0]
        )));
    }

    if scores.shape()[1] != num_boxes {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end scores must have same num_boxes as boxes ({}), got {}",
            num_boxes,
            scores.shape()[1]
        )));
    }

    if classes.shape()[1] != num_boxes {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end classes must have same num_boxes as boxes ({}), got {}",
            num_boxes,
            classes.shape()[1]
        )));
    }

    let boxes = boxes.reversed_axes();
    let scores = scores.reversed_axes();
    let classes = classes.slice(s![0, ..]);
    Ok((boxes, scores, classes))
}

/// Postprocess yolo split end to end segdet by reversing axes of boxes,
/// scores, mask tensors and flattening the class tensor.
#[allow(clippy::type_complexity)]
pub(crate) fn postprocess_yolo_split_end_to_end_segdet<
    'a,
    'b,
    'c,
    'd,
    BOXES,
    SCORES,
    CLASS,
    MASK,
>(
    boxes: ArrayView2<'a, BOXES>,
    scores: ArrayView2<'b, SCORES>,
    classes: &'c ArrayView2<CLASS>,
    mask_coeff: ArrayView2<'d, MASK>,
) -> Result<
    (
        ArrayView2<'a, BOXES>,
        ArrayView2<'b, SCORES>,
        ArrayView1<'c, CLASS>,
        ArrayView2<'d, MASK>,
    ),
    crate::DecoderError,
> {
    let num_boxes = boxes.shape()[1];
    if boxes.shape()[0] != 4 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end box_coords must be 4, got {}",
            boxes.shape()[0]
        )));
    }

    if scores.shape()[0] != 1 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end scores num_classes must be 1, got {}",
            scores.shape()[0]
        )));
    }

    if classes.shape()[0] != 1 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end classes num_classes must be 1, got {}",
            classes.shape()[0]
        )));
    }

    if scores.shape()[1] != num_boxes {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end scores must have same num_boxes as boxes ({}), got {}",
            num_boxes,
            scores.shape()[1]
        )));
    }

    if classes.shape()[1] != num_boxes {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end classes must have same num_boxes as boxes ({}), got {}",
            num_boxes,
            classes.shape()[1]
        )));
    }

    if mask_coeff.shape()[1] != num_boxes {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Split end-to-end mask_coeff must have same num_boxes as boxes ({}), got {}",
            num_boxes,
            mask_coeff.shape()[1]
        )));
    }

    let boxes = boxes.reversed_axes();
    let scores = scores.reversed_axes();
    let classes = classes.slice(s![0, ..]);
    let mask_coeff = mask_coeff.reversed_axes();
    Ok((boxes, scores, classes, mask_coeff))
}
/// Internal implementation of YOLO decoding for quantized tensors.
///
/// Expected shapes of inputs:
/// - output: (4 + num_classes, num_boxes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_quant<B: BBoxTypeTrait, T: PrimInt + AsPrimitive<f32> + Send + Sync>(
    output: (ArrayView2<T>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<T>,
{
    let _span = tracing::trace_span!("decoder.decode.yolo_quant_flat").entered();
    let (boxes, quant_boxes) = output;
    let (boxes_tensor, scores_tensor) = postprocess_yolo(&boxes);

    let isa = Isa::current()?;
    let boxes = {
        let score_threshold = quantize_score_threshold(score_threshold, quant_boxes);
        decode_candidates_quant::<B, _, _, _>(
            isa,
            multi_label,
            score_threshold,
            boxes_tensor,
            scores_tensor,
            quant_boxes,
            |b, _| b,
        )?
    };

    let boxes = nms_and_cap(isa, boxes, nms, iou_threshold, pre_nms_top_k, max_det)?;
    output_boxes.clear();
    alloc::try_extend(
        output_boxes,
        boxes.iter().map(|b| dequant_detect_box(b, quant_boxes)),
    )
}

/// Internal implementation of YOLO decoding for float tensors.
///
/// Expected shapes of inputs:
/// - output: (4 + num_classes, num_boxes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_float<B: BBoxTypeTrait, T: Float + AsPrimitive<f32> + Send + Sync>(
    output: ArrayView2<T>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<T>,
{
    let _span = tracing::trace_span!("decoder.decode.yolo_float_flat").entered();
    let (boxes_tensor, scores_tensor) = postprocess_yolo(&output);
    let isa = Isa::current()?;
    let boxes = decode_candidates::<B, _, _>(
        isa,
        multi_label,
        score_threshold.as_(),
        boxes_tensor,
        scores_tensor,
    )?;
    let boxes: Vec<DetectBox> = alloc::try_collect(boxes.into_iter().map(|(b, _)| b))?;
    output_boxes.clear();
    alloc::try_extend(
        output_boxes,
        nms_and_cap(isa, boxes, nms, iou_threshold, pre_nms_top_k, max_det)?,
    )
}

/// Internal implementation of YOLO split detection decoding for quantized
/// tensors.
///
/// Expected shapes of inputs:
/// - boxes: (4, num_boxes)
/// - scores: (num_classes, num_boxes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_split_quant<
    B: BBoxTypeTrait,
    BOX: PrimInt + AsPrimitive<f32> + Send + Sync,
    SCORE: PrimInt + AsPrimitive<f32> + Send + Sync,
>(
    boxes: (ArrayView2<BOX>, Quantization),
    scores: (ArrayView2<SCORE>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<SCORE>,
{
    let _span = tracing::trace_span!("decoder.decode.yolo_quant_split").entered();
    let (boxes_tensor, quant_boxes) = boxes;
    let (scores_tensor, quant_scores) = scores;

    let boxes_tensor = boxes_tensor.reversed_axes();
    let scores_tensor = scores_tensor.reversed_axes();

    let isa = Isa::current()?;
    let boxes = {
        let score_threshold = quantize_score_threshold(score_threshold, quant_scores);
        decode_candidates_quant::<B, _, _, _>(
            isa,
            multi_label,
            score_threshold,
            boxes_tensor,
            scores_tensor,
            quant_boxes,
            |b, _| b,
        )?
    };

    let boxes = nms_and_cap(isa, boxes, nms, iou_threshold, pre_nms_top_k, max_det)?;
    output_boxes.clear();
    alloc::try_extend(
        output_boxes,
        boxes.iter().map(|b| dequant_detect_box(b, quant_scores)),
    )
}

/// Internal implementation of YOLO split detection decoding for float tensors.
///
/// Expected shapes of inputs:
/// - boxes: (4, num_boxes)
/// - scores: (num_classes, num_boxes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_split_float<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Send + Sync,
    SCORE: Float + AsPrimitive<f32> + Send + Sync,
>(
    boxes_tensor: ArrayView2<BOX>,
    scores_tensor: ArrayView2<SCORE>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<()>
where
    f32: AsPrimitive<SCORE>,
{
    let _span = tracing::trace_span!("decoder.decode.yolo_float_split").entered();
    let boxes_tensor = boxes_tensor.reversed_axes();
    let scores_tensor = scores_tensor.reversed_axes();
    let isa = Isa::current()?;
    let boxes = decode_candidates::<B, _, _>(
        isa,
        multi_label,
        score_threshold.as_(),
        boxes_tensor,
        scores_tensor,
    )?;
    let boxes: Vec<DetectBox> = alloc::try_collect(boxes.into_iter().map(|(b, _)| b))?;
    output_boxes.clear();
    alloc::try_extend(
        output_boxes,
        nms_and_cap(isa, boxes, nms, iou_threshold, pre_nms_top_k, max_det)?,
    )
}

/// Appends each detection to `output_boxes` and its mask to `output_masks`.
pub(crate) fn push_masks(
    boxes: Vec<(DetectBox, BoundingBox, Array3<u8>)>,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> DecoderResult<()> {
    output_boxes.try_reserve(boxes.len()).map_err(|_| {
        alloc::vec_error::<DetectBox>(output_boxes.len().saturating_add(boxes.len()))
    })?;
    output_masks.try_reserve(boxes.len()).map_err(|_| {
        alloc::vec_error::<Segmentation>(output_masks.len().saturating_add(boxes.len()))
    })?;
    for (b, roi, m) in boxes.into_iter() {
        let segmentation = crate::mask_to_tensor(m.view())?;
        output_boxes.push(b);
        output_masks.push(Segmentation {
            xmin: roi.xmin,
            ymin: roi.ymin,
            xmax: roi.xmax,
            ymax: roi.ymax,
            segmentation,
        });
    }
    Ok(())
}

/// Divide each survivor's bbox by `(input_w, input_h)` when the schema
/// declares `normalized: false`, giving coordinates in `[0, 1]`.
///
/// No-op when `normalized` is `Some(true)` / `None`, when `input_dims`
/// is `None`, or when there are no survivors.
#[inline]
pub(crate) fn maybe_normalize_boxes_in_place(
    boxes: &mut [(DetectBox, usize)],
    normalized: Option<bool>,
    input_dims: Option<(usize, usize)>,
) {
    if normalized != Some(false) {
        return;
    }
    let Some((w, h)) = input_dims else {
        return;
    };
    if w == 0 || h == 0 {
        return;
    }
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    for (b, _) in boxes.iter_mut() {
        b.bbox.xmin *= inv_w;
        b.bbox.ymin *= inv_h;
        b.bbox.xmax *= inv_w;
        b.bbox.ymax *= inv_h;
    }
}

/// Internal implementation of YOLO detection segmentation decoding for
/// quantized tensors.
///
/// Expected shapes of inputs:
/// - boxes: (4 + num_classes + num_protos, num_boxes)
/// - protos: (proto_height, proto_width, num_protos)
///
/// # Errors
/// Returns `DecoderError::InvalidShape` if bounding boxes are not normalized.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_segdet_quant<
    B: BBoxTypeTrait,
    BOX: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + AsPrimitive<f32> + Send + Sync,
    PROTO: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + AsPrimitive<f32> + Send + Sync,
>(
    boxes: (ArrayView2<BOX>, Quantization),
    protos: (ArrayView3<PROTO>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    normalized: Option<bool>,
    input_dims: Option<(usize, usize)>,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> Result<(), crate::DecoderError>
where
    f32: AsPrimitive<BOX>,
{
    let (boxes, quant_boxes) = boxes;
    let num_protos = protos.0.dim().2;

    let (boxes_tensor, scores_tensor, mask_tensor) = postprocess_yolo_seg(&boxes, num_protos);
    let mut boxes = impl_yolo_split_segdet_quant_get_boxes::<B, _, _>(
        (boxes_tensor, quant_boxes),
        (scores_tensor, quant_boxes),
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
    )?;
    maybe_normalize_boxes_in_place(&mut boxes, normalized, input_dims);

    impl_yolo_split_segdet_quant_process_masks::<_, _>(
        boxes,
        (mask_tensor, quant_boxes),
        protos,
        output_boxes,
        output_masks,
    )
}

/// Internal implementation of YOLO detection segmentation decoding for
/// float tensors.
///
/// Expected shapes of inputs:
/// - boxes: (4 + num_classes + num_protos, num_boxes)
/// - protos: (proto_height, proto_width, num_protos)
///
/// # Panics
/// Panics if shapes don't match the expected dimensions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_segdet_float<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Send + Sync,
    PROTO: Float + AsPrimitive<f32> + Send + Sync,
>(
    boxes: ArrayView2<BOX>,
    protos: ArrayView3<PROTO>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    normalized: Option<bool>,
    input_dims: Option<(usize, usize)>,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> Result<(), crate::DecoderError>
where
    f32: AsPrimitive<BOX>,
{
    let num_protos = protos.dim().2;
    let (boxes_tensor, scores_tensor, mask_tensor) = postprocess_yolo_seg(&boxes, num_protos);
    let mut boxes = impl_yolo_segdet_get_boxes::<B, _, _>(
        boxes_tensor,
        scores_tensor,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
    )?;
    maybe_normalize_boxes_in_place(&mut boxes, normalized, input_dims);
    impl_yolo_split_segdet_process_masks(boxes, mask_tensor, protos, output_boxes, output_masks)
}

/// Score-filters float boxes (argmax or multi-label), runs NMS, and returns
/// the survivors with their anchor indices, sorted by score and capped at
/// `max_det`.
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_segdet_get_boxes<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Send + Sync,
    SCORE: Float + AsPrimitive<f32> + Send + Sync,
>(
    boxes_tensor: ArrayView2<BOX>,
    scores_tensor: ArrayView2<SCORE>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
) -> crate::DecoderResult<Vec<(DetectBox, usize)>>
where
    f32: AsPrimitive<SCORE>,
{
    impl_yolo_segdet_get_boxes_on::<B, _, _>(
        Isa::current()?,
        boxes_tensor,
        scores_tensor,
        score_threshold.as_(),
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
    )
}

/// [`impl_yolo_segdet_get_boxes`] on `isa`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_segdet_get_boxes_on<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Send + Sync,
    SCORE: Float + AsPrimitive<f32> + Send + Sync,
>(
    isa: Isa,
    boxes_tensor: ArrayView2<BOX>,
    scores_tensor: ArrayView2<SCORE>,
    score_threshold: SCORE,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
) -> crate::DecoderResult<Vec<(DetectBox, usize)>> {
    crate::byte::check_candidate_shapes(boxes_tensor.dim(), scores_tensor.dim())?;
    let span = tracing::trace_span!(
        "decoder.nms_get_boxes",
        n_candidates = tracing::field::Empty,
        n_detections = tracing::field::Empty,
    );
    let _guard = span.enter();

    // Multi-label emits one candidate per (anchor, class) above threshold;
    // argmax emits one per anchor.
    let boxes = {
        let _s = tracing::trace_span!("decoder.nms_get_boxes.score_filter").entered();
        decode_candidates::<B, _, _>(
            isa,
            multi_label,
            score_threshold,
            boxes_tensor,
            scores_tensor,
        )?
    };
    span.record("n_candidates", boxes.len());

    let boxes = nms_and_cap(isa, boxes, nms, iou_threshold, pre_nms_top_k, max_det)?;
    span.record("n_detections", boxes.len());

    Ok(boxes)
}

pub(crate) fn impl_yolo_end_to_end_segdet_get_boxes<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Send + Sync,
    SCORE: Float + AsPrimitive<f32> + Send + Sync,
    CLASS: AsPrimitive<f32> + Send + Sync,
>(
    boxes: ArrayView2<BOX>,
    scores: ArrayView2<SCORE>,
    classes: ArrayView1<CLASS>,
    score_threshold: f32,
    max_boxes: usize,
) -> crate::DecoderResult<Vec<(DetectBox, usize)>>
where
    f32: AsPrimitive<SCORE>,
{
    let isa = Isa::current()?;
    let mut boxes = decode_candidates::<B, _, _>(isa, false, score_threshold.as_(), boxes, scores)?;
    boxes.truncate(max_boxes);
    for (b, ind) in &mut boxes {
        b.label = classes[*ind].as_().round() as usize;
    }
    Ok(boxes)
}

pub(crate) fn impl_yolo_split_segdet_process_masks<
    MASK: Float + AsPrimitive<f32> + Send + Sync,
    PROTO: Float + AsPrimitive<f32> + Send + Sync,
>(
    boxes: Vec<(DetectBox, usize)>,
    masks_tensor: ArrayView2<MASK>,
    protos_tensor: ArrayView3<PROTO>,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> Result<(), crate::DecoderError> {
    let _span = tracing::trace_span!(
        "decoder.decode.process_masks",
        n = boxes.len(),
        mode = "float"
    )
    .entered();

    let boxes = decode_segdet_f32(boxes, masks_tensor, protos_tensor)?;
    output_boxes.clear();
    output_masks.clear();
    push_masks(boxes, output_boxes, output_masks)
}
/// Expected input shapes:
/// - boxes_tensor: (num_boxes, 4)
/// - scores_tensor: (num_boxes, num_classes)
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_split_segdet_quant_get_boxes<
    B: BBoxTypeTrait,
    BOX: PrimInt + AsPrimitive<f32> + Send + Sync,
    SCORE: PrimInt + AsPrimitive<f32> + Send + Sync,
>(
    boxes: (ArrayView2<BOX>, Quantization),
    scores: (ArrayView2<SCORE>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    multi_label: bool,
) -> crate::DecoderResult<Vec<(DetectBox, usize)>>
where
    f32: AsPrimitive<SCORE>,
{
    let (boxes_tensor, quant_boxes) = boxes;
    let (scores_tensor, quant_scores) = scores;

    let span = tracing::trace_span!(
        "decoder.nms_get_boxes",
        n_candidates = tracing::field::Empty,
        n_detections = tracing::field::Empty,
    );
    let _guard = span.enter();

    let isa = Isa::current()?;
    let boxes = {
        let _s = tracing::trace_span!("decoder.nms_get_boxes.score_filter").entered();
        let score_threshold = quantize_score_threshold(score_threshold, quant_scores);
        decode_candidates_quant::<B, _, _, _>(
            isa,
            multi_label,
            score_threshold,
            boxes_tensor,
            scores_tensor,
            quant_boxes,
            |b, i| (b, i),
        )?
    };
    span.record("n_candidates", boxes.len());

    let boxes = nms_and_cap(isa, boxes, nms, iou_threshold, pre_nms_top_k, max_det)?;
    let result: Vec<_> = {
        let _s =
            tracing::trace_span!("decoder.nms_get_boxes.dequant_boxes", n = boxes.len()).entered();
        alloc::try_collect(
            boxes
                .into_iter()
                .map(|(b, i)| (dequant_detect_box(&b, quant_scores), i)),
        )?
    };
    span.record("n_detections", result.len());

    Ok(result)
}

pub(crate) fn impl_yolo_split_segdet_quant_process_masks<
    MASK: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + AsPrimitive<f32> + Send + Sync,
    PROTO: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + AsPrimitive<f32> + Send + Sync,
>(
    boxes: Vec<(DetectBox, usize)>,
    mask_coeff: (ArrayView2<MASK>, Quantization),
    protos: (ArrayView3<PROTO>, Quantization),
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> Result<(), crate::DecoderError> {
    let _span = tracing::trace_span!(
        "decoder.decode.process_masks",
        n = boxes.len(),
        mode = "quant"
    )
    .entered();
    let (masks, quant_masks) = mask_coeff;
    let (protos, quant_protos) = protos;

    let boxes = decode_segdet_quant(boxes, masks, protos, quant_masks, quant_protos)?;
    output_boxes.clear();
    output_masks.clear();
    push_masks(boxes, output_boxes, output_masks)
}

/// Internal implementation of YOLO split detection segmentation decoding for
/// float tensors.
///
/// Expected shapes of inputs:
/// - boxes_tensor: (4, num_boxes)
/// - scores_tensor: (num_classes, num_boxes)
/// - mask_tensor: (num_protos, num_boxes)
/// - protos: (proto_height, proto_width, num_protos)
///
/// # Errors
/// Returns `DecoderError::InvalidShape` if bounding boxes are not normalized.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_split_segdet_float<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Send + Sync,
    SCORE: Float + AsPrimitive<f32> + Send + Sync,
    MASK: Float + AsPrimitive<f32> + Send + Sync,
    PROTO: Float + AsPrimitive<f32> + Send + Sync,
>(
    boxes_tensor: ArrayView2<BOX>,
    scores_tensor: ArrayView2<SCORE>,
    mask_tensor: ArrayView2<MASK>,
    protos: ArrayView3<PROTO>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    normalized: Option<bool>,
    input_dims: Option<(usize, usize)>,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
    output_masks: &mut Vec<Segmentation>,
) -> Result<(), crate::DecoderError>
where
    f32: AsPrimitive<SCORE>,
{
    let (boxes_tensor, scores_tensor, mask_tensor) =
        postprocess_yolo_split_segdet(boxes_tensor, scores_tensor, mask_tensor);

    let mut boxes = impl_yolo_segdet_get_boxes::<B, _, _>(
        boxes_tensor,
        scores_tensor,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
    )?;
    maybe_normalize_boxes_in_place(&mut boxes, normalized, input_dims);
    impl_yolo_split_segdet_process_masks(boxes, mask_tensor, protos, output_boxes, output_masks)
}

// ---------------------------------------------------------------------------
// Proto-extraction variants: return ProtoData instead of materialized masks
// ---------------------------------------------------------------------------

/// Proto-extraction variant of `impl_yolo_segdet_quant`.
/// Runs NMS but returns raw `ProtoData` instead of materialized masks.
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_segdet_quant_proto<
    B: BBoxTypeTrait,
    BOX: PrimInt
        + AsPrimitive<i64>
        + AsPrimitive<i128>
        + AsPrimitive<f32>
        + AsPrimitive<i8>
        + Send
        + Sync,
    PROTO: PrimInt
        + AsPrimitive<i64>
        + AsPrimitive<i128>
        + AsPrimitive<f32>
        + AsPrimitive<i8>
        + Send
        + Sync,
>(
    boxes: (ArrayView2<BOX>, Quantization),
    protos: (ArrayView3<PROTO>, Quantization),
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    normalized: Option<bool>,
    input_dims: Option<(usize, usize)>,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<ProtoData>
where
    f32: AsPrimitive<BOX>,
{
    let (boxes_arr, quant_boxes) = boxes;
    let (protos_arr, quant_protos) = protos;
    let num_protos = protos_arr.dim().2;

    let (boxes_tensor, scores_tensor, mask_tensor) = postprocess_yolo_seg(&boxes_arr, num_protos);

    let mut det_indices = impl_yolo_split_segdet_quant_get_boxes::<B, _, _>(
        (boxes_tensor, quant_boxes),
        (scores_tensor, quant_boxes),
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
    )?;
    maybe_normalize_boxes_in_place(&mut det_indices, normalized, input_dims);

    extract_proto_data_quant(
        Isa::current()?,
        det_indices,
        mask_tensor,
        quant_boxes,
        protos_arr,
        quant_protos,
        output_boxes,
    )
}

/// Proto-extraction variant of `impl_yolo_segdet_float`.
/// Runs NMS but returns raw `ProtoData` instead of materialized masks.
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_segdet_float_proto<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
    PROTO: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
>(
    boxes: ArrayView2<BOX>,
    protos: ArrayView3<PROTO>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    normalized: Option<bool>,
    input_dims: Option<(usize, usize)>,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<ProtoData>
where
    f32: AsPrimitive<BOX>,
{
    let num_protos = protos.dim().2;
    let (boxes_tensor, scores_tensor, mask_tensor) = postprocess_yolo_seg(&boxes, num_protos);

    let mut boxes = impl_yolo_segdet_get_boxes::<B, _, _>(
        boxes_tensor,
        scores_tensor,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
    )?;
    maybe_normalize_boxes_in_place(&mut boxes, normalized, input_dims);

    extract_proto_data_float(boxes, mask_tensor, protos, output_boxes)
}

/// Proto-extraction variant of `impl_yolo_split_segdet_float`.
/// Runs NMS but returns raw `ProtoData` instead of materialized masks.
///
/// # Errors
/// Returns [`DecoderError::InvalidShape`](crate::DecoderError::InvalidShape)
/// when boxes are not `[N, 4]` or scores do not have one row per box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn impl_yolo_split_segdet_float_proto<
    B: BBoxTypeTrait,
    BOX: Float + AsPrimitive<f32> + Send + Sync,
    SCORE: Float + AsPrimitive<f32> + Send + Sync,
    MASK: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
    PROTO: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
>(
    boxes_tensor: ArrayView2<BOX>,
    scores_tensor: ArrayView2<SCORE>,
    mask_tensor: ArrayView2<MASK>,
    protos: ArrayView3<PROTO>,
    score_threshold: f32,
    iou_threshold: f32,
    nms: Option<Nms>,
    pre_nms_top_k: usize,
    max_det: usize,
    normalized: Option<bool>,
    input_dims: Option<(usize, usize)>,
    multi_label: bool,
    output_boxes: &mut Vec<DetectBox>,
) -> crate::DecoderResult<ProtoData>
where
    f32: AsPrimitive<SCORE>,
{
    let (boxes_tensor, scores_tensor, mask_tensor) =
        postprocess_yolo_split_segdet(boxes_tensor, scores_tensor, mask_tensor);
    let mut det_indices = impl_yolo_segdet_get_boxes::<B, _, _>(
        boxes_tensor,
        scores_tensor,
        score_threshold,
        iou_threshold,
        nms,
        pre_nms_top_k,
        max_det,
        multi_label,
    )?;
    maybe_normalize_boxes_in_place(&mut det_indices, normalized, input_dims);

    extract_proto_data_float(det_indices, mask_tensor, protos, output_boxes)
}

/// Proto-extraction variant of `decode_yolo_end_to_end_segdet_float`.
pub(crate) fn decode_yolo_end_to_end_segdet_float_proto<T>(
    output: ArrayView2<T>,
    protos: ArrayView3<T>,
    score_threshold: f32,
    max_det: usize,
    output_boxes: &mut Vec<DetectBox>,
) -> Result<ProtoData, crate::DecoderError>
where
    T: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
    f32: AsPrimitive<T>,
{
    let (boxes, scores, classes, mask_coeff) =
        postprocess_yolo_end_to_end_segdet(&output, protos.dim().2)?;
    let cap = max_det;
    let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
        boxes,
        scores,
        classes,
        score_threshold,
        cap,
    )?;

    extract_proto_data_float(boxes, mask_coeff, protos, output_boxes)
}

/// Proto-extraction variant of `decode_yolo_split_end_to_end_segdet_float`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_yolo_split_end_to_end_segdet_float_proto<T>(
    boxes: ArrayView2<T>,
    scores: ArrayView2<T>,
    classes: ArrayView2<T>,
    mask_coeff: ArrayView2<T>,
    protos: ArrayView3<T>,
    score_threshold: f32,
    max_det: usize,
    output_boxes: &mut Vec<DetectBox>,
) -> Result<ProtoData, crate::DecoderError>
where
    T: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
    f32: AsPrimitive<T>,
{
    let (boxes, scores, classes, mask_coeff) =
        postprocess_yolo_split_end_to_end_segdet(boxes, scores, &classes, mask_coeff)?;
    let cap = max_det;
    let boxes = impl_yolo_end_to_end_segdet_get_boxes::<XYXY, _, _, _>(
        boxes,
        scores,
        classes,
        score_threshold,
        cap,
    )?;

    extract_proto_data_float(boxes, mask_coeff, protos, output_boxes)
}

/// Helper: extract ProtoData from float mask coefficients + protos.
///
/// Builds [`ProtoData`] with both `protos` and `mask_coefficients` as
/// [`edgefirst_tensor::TensorDyn`]. Preserves the native element type for
/// `f16` and `f32`; narrows `f64` to `f32`. `mask_coefficients` shape is
/// `[num_detections, num_protos]`.
pub(super) fn extract_proto_data_float<
    MASK: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
    PROTO: Float + AsPrimitive<f32> + Copy + Send + Sync + FloatProtoElem,
>(
    det_indices: Vec<(DetectBox, usize)>,
    mask_tensor: ArrayView2<MASK>,
    protos: ArrayView3<PROTO>,
    output_boxes: &mut Vec<DetectBox>,
) -> DecoderResult<ProtoData> {
    let _span = tracing::trace_span!(
        "decoder.decode_proto.extract_proto_data",
        mode = "float",
        n = det_indices.len(),
        num_protos = mask_tensor.ncols(),
        layout = "nhwc",
    )
    .entered();

    let num_protos = mask_tensor.ncols();
    let n = det_indices.len();

    // Per-detection coefficients packed row-major into a contiguous buffer
    // in the source dtype. Shape: [N, num_protos]; N may be 0.
    let mut coeff_rows: Vec<MASK> = alloc::try_vec_with_capacity(alloc::mul(n, num_protos)?)?;
    output_boxes.clear();
    output_boxes
        .try_reserve(n)
        .map_err(|_| alloc::vec_error::<DetectBox>(n))?;
    for (det, idx) in det_indices {
        output_boxes.push(det);
        let row = mask_tensor.row(idx);
        coeff_rows.extend(row.iter().copied());
    }

    let mask_coefficients = MASK::slice_into_tensor_dyn(&coeff_rows, &[n, num_protos])?;
    let protos_tensor = PROTO::arrayview3_into_tensor_dyn(protos)?;

    Ok(ProtoData {
        mask_coefficients,
        protos: protos_tensor,
        layout: ProtoLayout::Nhwc,
    })
}

/// Helper: extract ProtoData from quantized mask coefficients + protos.
///
/// Keeps i8 protos raw, attaching the dequantization params as
/// [`edgefirst_tensor::Quantization::per_tensor`] metadata on the proto
/// tensor. Protos of any other integer type (u8, i16, u16) are
/// dequantized to f32 NHWC. Mask coefficients stay raw for i8 and i16 and
/// are dequantized to f32 otherwise. The dtypes do not depend on whether
/// any detection survived.
pub(crate) fn extract_proto_data_quant<
    MASK: PrimInt + AsPrimitive<f32> + AsPrimitive<i8> + Send + Sync + 'static,
    PROTO: PrimInt + AsPrimitive<f32> + AsPrimitive<i8> + Send + Sync + 'static,
>(
    isa: Isa,
    det_indices: Vec<(DetectBox, usize)>,
    mask_tensor: ArrayView2<MASK>,
    quant_masks: Quantization,
    protos: ArrayView3<PROTO>,
    quant_protos: Quantization,
    output_boxes: &mut Vec<DetectBox>,
) -> DecoderResult<ProtoData> {
    use edgefirst_tensor::{Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait};

    let span = tracing::trace_span!(
        "decoder.decode_proto.extract_proto_data",
        mode = "quant",
        n = det_indices.len(),
        num_protos = tracing::field::Empty,
        layout = tracing::field::Empty,
    );
    let _guard = span.enter();

    let num_protos = mask_tensor.ncols();
    let n = det_indices.len();
    span.record("num_protos", num_protos);
    let coeff_len = alloc::mul(n, num_protos)?;
    output_boxes.clear();
    output_boxes
        .try_reserve(n)
        .map_err(|_| alloc::vec_error::<DetectBox>(n))?;

    // Mask coefficients: i8 and i16 stay raw; other types are dequantized
    // to f32.
    let mask_coefficients: TensorDyn = if std::any::TypeId::of::<MASK>()
        == std::any::TypeId::of::<i8>()
    {
        let mut coeff_i8 = alloc::try_vec_with_capacity::<i8>(coeff_len)?;
        for (det, idx) in det_indices {
            output_boxes.push(det);
            let row = mask_tensor.row(idx);
            coeff_i8.extend(row.iter().map(|v| {
                let v_i8: i8 = v.as_();
                v_i8
            }));
        }
        let coeff_tensor = Tensor::<i8>::new(&[n, num_protos], Some(TensorMemory::Mem), None)?;
        if n > 0 {
            let mut m = coeff_tensor.map()?;
            m.as_mut_slice().copy_from_slice(&coeff_i8);
        }
        let coeff_quant =
            edgefirst_tensor::Quantization::per_tensor(quant_masks.scale, quant_masks.zero_point);
        let coeff_tensor = coeff_tensor.with_quantization(coeff_quant)?;
        coeff_tensor.into()
    } else if std::any::TypeId::of::<MASK>() == std::any::TypeId::of::<i16>() {
        // i16 coefficients stay raw.
        let mut coeff_i16 = alloc::try_vec_with_capacity::<i16>(coeff_len)?;
        for (det, idx) in det_indices {
            output_boxes.push(det);
            let row = mask_tensor.row(idx);
            coeff_i16.extend(row.iter().map(|v| {
                let v_f32: f32 = v.as_();
                v_f32 as i16
            }));
        }
        let coeff_tensor = Tensor::<i16>::new(&[n, num_protos], Some(TensorMemory::Mem), None)?;
        if n > 0 {
            let mut m = coeff_tensor.map()?;
            m.as_mut_slice().copy_from_slice(&coeff_i16);
        }
        let coeff_quant =
            edgefirst_tensor::Quantization::per_tensor(quant_masks.scale, quant_masks.zero_point);
        let coeff_tensor = coeff_tensor.with_quantization(coeff_quant)?;
        coeff_tensor.into()
    } else {
        // Other types (u8, u16, etc.): dequantize to f32.
        let scale = quant_masks.scale;
        let zp = quant_masks.zero_point as f32;
        let mut coeff_f32 = alloc::try_vec_with_capacity::<f32>(coeff_len)?;
        for (det, idx) in det_indices {
            output_boxes.push(det);
            let row = mask_tensor.row(idx);
            coeff_f32.extend(row.iter().map(|v| {
                let v_f32: f32 = v.as_();
                (v_f32 - zp) * scale
            }));
        }
        let coeff_tensor = Tensor::<f32>::new(&[n, num_protos], Some(TensorMemory::Mem), None)?;
        if n > 0 {
            let mut m = coeff_tensor.map()?;
            m.as_mut_slice().copy_from_slice(&coeff_f32);
        }
        coeff_tensor.into()
    };

    let (protos, layout) = quant_protos_tensor(isa, protos, quant_protos, n > 0)?;
    span.record("layout", tracing::field::debug(&layout));
    Ok(ProtoData {
        mask_coefficients,
        protos,
        layout,
    })
}

/// The proto tensor of a [`ProtoData`] for quantized `protos`: i8 protos
/// stay raw in their physical layout with the dequantization parameters
/// attached; protos of any other integer type are dequantized to f32 NHWC.
/// The values are copied only when `copy` is set.
///
/// # Errors
/// Returns [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed)
/// or a tensor error when the tensor cannot be created or mapped.
pub(crate) fn quant_protos_tensor<
    PROTO: PrimInt + AsPrimitive<f32> + AsPrimitive<i8> + Send + Sync + 'static,
>(
    isa: Isa,
    protos: ArrayView3<PROTO>,
    quant_protos: Quantization,
    copy: bool,
) -> DecoderResult<(edgefirst_tensor::TensorDyn, ProtoLayout)> {
    if std::any::TypeId::of::<PROTO>() != std::any::TypeId::of::<i8>() {
        let tensor = dequantized_protos_tensor(isa, protos, quant_protos, copy)?;
        return Ok((tensor.into(), ProtoLayout::Nhwc));
    }
    let (tensor, layout) = raw_i8_protos_tensor(protos, copy)?;
    let tensor_quant =
        edgefirst_tensor::Quantization::per_tensor(quant_protos.scale, quant_protos.zero_point);
    Ok((tensor.with_quantization(tensor_quant)?.into(), layout))
}

/// `protos` dequantized to f32 in logical `[H, W, K]` order, or zeros of that shape without
/// `copy`.
fn dequantized_protos_tensor<PROTO: PrimInt + AsPrimitive<f32> + Send + Sync + 'static>(
    isa: Isa,
    protos: ArrayView3<PROTO>,
    quant_protos: Quantization,
    copy: bool,
) -> DecoderResult<edgefirst_tensor::Tensor<f32>> {
    use edgefirst_tensor::{Tensor, TensorMapTrait, TensorMemory, TensorTrait};

    let (h, w, k) = protos.dim();
    if !copy {
        return Ok(crate::recycle::tensor_zeroed::<f32>(&[h, w, k])?);
    }
    let scale = quant_protos.scale;
    let zp = quant_protos.zero_point as f32;
    let protos_tensor = Tensor::<f32>::new(&[h, w, k], Some(TensorMemory::Mem), None)?;
    {
        let mut m = protos_tensor.map()?;
        let dst = m.as_mut_slice();
        if !dequant_protos(isa, &protos, quant_protos, dst) {
            for (d, s) in dst.iter_mut().zip(protos.iter()) {
                let v: f32 = s.as_();
                *d = (v - zp) * scale;
            }
        }
    }
    Ok(protos_tensor)
}

/// `protos`, whose elements are `i8`, copied raw in their physical layout, which the returned
/// layout names; zeros of that shape without `copy`. A layout that is neither contiguous
/// `[H, W, K]` nor contiguous `[K, H, W]` is copied element by element as `[H, W, K]`.
fn raw_i8_protos_tensor<PROTO: PrimInt + AsPrimitive<i8> + 'static>(
    protos: ArrayView3<PROTO>,
    copy: bool,
) -> DecoderResult<(edgefirst_tensor::Tensor<i8>, ProtoLayout)> {
    use edgefirst_tensor::{Tensor, TensorMapTrait, TensorMemory, TensorTrait};

    let (h, w, k) = protos.dim();
    let planar = protos.ndim() == 3 && protos.strides() == [w as isize, 1, (h * w) as isize];
    let contiguous = protos.is_standard_layout() || planar;
    let (proto_shape, proto_layout) = if planar && !protos.is_standard_layout() {
        ([k, h, w], ProtoLayout::Nchw)
    } else {
        ([h, w, k], ProtoLayout::Nhwc)
    };
    if !copy {
        let zeroed = crate::recycle::tensor_zeroed::<i8>(&proto_shape)?;
        return Ok((zeroed, proto_layout));
    }
    if contiguous && std::any::TypeId::of::<PROTO>() == std::any::TypeId::of::<i8>() {
        // SAFETY: `PROTO` is `i8` and the view covers `protos.len()` contiguous elements in
        // its physical layout.
        let src: &[i8] =
            unsafe { std::slice::from_raw_parts(protos.as_ptr() as *const i8, protos.len()) };
        let tensor = match crate::recycle::tensor_from_slice(src, &proto_shape)? {
            Some(tensor) => tensor,
            None => Tensor::<i8>::from_slice(src, &proto_shape)?,
        };
        return Ok((tensor, proto_layout));
    }
    let protos_tensor = Tensor::<i8>::new(&proto_shape, Some(TensorMemory::Mem), None)?;
    {
        let mut m = protos_tensor.map()?;
        for (d, s) in m.as_mut_slice().iter_mut().zip(protos.iter()) {
            let v_i8: i8 = s.as_();
            *d = v_i8;
        }
    }
    Ok((protos_tensor, proto_layout))
}

/// Per-float-dtype construction of an [`edgefirst_tensor::TensorDyn`] from a
/// flat slice or a 3-D `ArrayView`. Each implementor either passes its element
/// type straight to `Tensor::from_slice` / `Tensor::from_arrayview3`, or
/// narrows `f64` to `f32`.
///
/// Implemented for `f32`, `f64`, and `half::f16`.
pub trait FloatProtoElem: Copy + 'static {
    /// Wrap a flat slice with the given `shape` as a tensor of this element
    /// type.
    fn slice_into_tensor_dyn(
        values: &[Self],
        shape: &[usize],
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn>;

    /// Wrap a 3-D `ArrayView` (the proto-mask layout) as a tensor of this
    /// element type.
    fn arrayview3_into_tensor_dyn(
        view: ArrayView3<'_, Self>,
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn>;
}

impl FloatProtoElem for f32 {
    fn slice_into_tensor_dyn(
        values: &[f32],
        shape: &[usize],
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn> {
        edgefirst_tensor::Tensor::<f32>::from_slice(values, shape).map(Into::into)
    }
    fn arrayview3_into_tensor_dyn(
        view: ArrayView3<'_, f32>,
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn> {
        if let Some(values) = view.as_slice() {
            let (h, w, c) = view.dim();
            if let Some(tensor) = crate::recycle::tensor_from_slice(values, &[h, w, c])? {
                return Ok(tensor.into());
            }
        }
        edgefirst_tensor::Tensor::<f32>::from_arrayview3(view).map(Into::into)
    }
}

impl FloatProtoElem for half::f16 {
    fn slice_into_tensor_dyn(
        values: &[half::f16],
        shape: &[usize],
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn> {
        edgefirst_tensor::Tensor::<half::f16>::from_slice(values, shape).map(Into::into)
    }
    fn arrayview3_into_tensor_dyn(
        view: ArrayView3<'_, half::f16>,
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn> {
        if let Some(values) = view.as_slice() {
            let (h, w, c) = view.dim();
            if let Some(tensor) = crate::recycle::tensor_from_slice(values, &[h, w, c])? {
                return Ok(tensor.into());
            }
        }
        edgefirst_tensor::Tensor::<half::f16>::from_arrayview3(view).map(Into::into)
    }
}

impl FloatProtoElem for f64 {
    fn slice_into_tensor_dyn(
        values: &[f64],
        shape: &[usize],
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn> {
        let narrowed: Vec<f32> =
            edgefirst_tensor::alloc::try_collect(values.iter().map(|&v| v as f32))?;
        edgefirst_tensor::Tensor::<f32>::from_slice(&narrowed, shape).map(Into::into)
    }
    fn arrayview3_into_tensor_dyn(
        view: ArrayView3<'_, f64>,
    ) -> edgefirst_tensor::Result<edgefirst_tensor::TensorDyn> {
        use edgefirst_tensor::{TensorMapTrait, TensorTrait};
        let (h, w, c) = view.dim();
        let t = edgefirst_tensor::Tensor::<f32>::new(
            &[h, w, c],
            Some(edgefirst_tensor::TensorMemory::Mem),
            None,
        )?;
        {
            let mut m = t.map()?;
            for (d, &s) in m.as_mut_slice().iter_mut().zip(view.iter()) {
                *d = s as f32;
            }
        }
        Ok(t.into())
    }
}

fn postprocess_yolo<'a, T>(
    output: &'a ArrayView2<'_, T>,
) -> (ArrayView2<'a, T>, ArrayView2<'a, T>) {
    let boxes_tensor = output.slice(s![..4, ..,]).reversed_axes();
    let scores_tensor = output.slice(s![4.., ..,]).reversed_axes();
    (boxes_tensor, scores_tensor)
}

pub(crate) fn postprocess_yolo_seg<'a, T>(
    output: &'a ArrayView2<'_, T>,
    num_protos: usize,
) -> (ArrayView2<'a, T>, ArrayView2<'a, T>, ArrayView2<'a, T>) {
    assert!(
        output.shape()[0] > num_protos + 4,
        "Output shape is too short: {} <= {} + 4",
        output.shape()[0],
        num_protos
    );
    let num_classes = output.shape()[0] - 4 - num_protos;
    let boxes_tensor = output.slice(s![..4, ..,]).reversed_axes();
    let scores_tensor = output.slice(s![4..(num_classes + 4), ..,]).reversed_axes();
    let mask_tensor = output.slice(s![(num_classes + 4).., ..,]).reversed_axes();
    (boxes_tensor, scores_tensor, mask_tensor)
}

pub(crate) fn postprocess_yolo_split_segdet<'a, 'b, 'c, BOX, SCORE, MASK>(
    boxes_tensor: ArrayView2<'a, BOX>,
    scores_tensor: ArrayView2<'b, SCORE>,
    mask_tensor: ArrayView2<'c, MASK>,
) -> (
    ArrayView2<'a, BOX>,
    ArrayView2<'b, SCORE>,
    ArrayView2<'c, MASK>,
) {
    let boxes_tensor = boxes_tensor.reversed_axes();
    let scores_tensor = scores_tensor.reversed_axes();
    let mask_tensor = mask_tensor.reversed_axes();
    (boxes_tensor, scores_tensor, mask_tensor)
}

fn decode_segdet_f32<
    MASK: Float + AsPrimitive<f32> + Send + Sync + 'static,
    PROTO: Float + AsPrimitive<f32> + Send + Sync + 'static,
>(
    boxes: Vec<(DetectBox, usize)>,
    masks: ArrayView2<MASK>,
    protos: ArrayView3<PROTO>,
) -> Result<Vec<(DetectBox, BoundingBox, Array3<u8>)>, crate::DecoderError> {
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    if masks.shape()[1] != protos.shape()[2] {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Mask coefficients count ({}) doesn't match protos channel count ({})",
            masks.shape()[1],
            protos.shape()[2],
        )));
    }
    decode_segdet_f32_on(Isa::current()?, boxes, masks, protos)
}

/// [`decode_segdet_f32`] on `isa`, after its checks.
pub(crate) fn decode_segdet_f32_on<
    MASK: Float + AsPrimitive<f32> + Send + Sync + 'static,
    PROTO: Float + AsPrimitive<f32> + Send + Sync + 'static,
>(
    isa: Isa,
    boxes: Vec<(DetectBox, usize)>,
    masks: ArrayView2<MASK>,
    protos: ArrayView3<PROTO>,
) -> Result<Vec<(DetectBox, BoundingBox, Array3<u8>)>, crate::DecoderError> {
    if let Some(plan) = FloatPlan::new::<PROTO>(isa, &protos) {
        let (h, w, _) = protos.dim();
        return boxes
            .into_par_iter()
            .map(|b| {
                let (crop, roi) = proto_crop(h, w, &b.0.bbox)?;
                Ok((b.0, roi, plan.mask(masks.row(b.1), crop)?))
            })
            .try_collect_ordered();
    }
    boxes
        .into_par_iter()
        .map(|b| {
            let ind = b.1;
            // `protobox` returns the cropped proto slice and a `roi` snapped
            // to the proto grid; the detection bbox is unchanged.
            let (protos, roi) = protobox(&protos, &b.0.bbox)?;
            Ok((b.0, roi, make_segmentation(masks.row(ind), protos.view())?))
        })
        .try_collect_ordered()
}

pub(crate) fn decode_segdet_quant<
    MASK: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + Send + Sync + 'static,
    PROTO: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + Send + Sync + 'static,
>(
    boxes: Vec<(DetectBox, usize)>,
    masks: ArrayView2<MASK>,
    protos: ArrayView3<PROTO>,
    quant_masks: Quantization,
    quant_protos: Quantization,
) -> Result<Vec<(DetectBox, BoundingBox, Array3<u8>)>, crate::DecoderError> {
    if boxes.is_empty() {
        return Ok(Vec::new());
    }
    if masks.shape()[1] != protos.shape()[2] {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Mask coefficients count ({}) doesn't match protos channel count ({})",
            masks.shape()[1],
            protos.shape()[2],
        )));
    }
    decode_segdet_quant_on(
        Isa::current()?,
        boxes,
        masks,
        protos,
        quant_masks,
        quant_protos,
    )
}

/// [`decode_segdet_quant`] on `isa`, after its checks.
pub(crate) fn decode_segdet_quant_on<
    MASK: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + Send + Sync + 'static,
    PROTO: PrimInt + AsPrimitive<i64> + AsPrimitive<i128> + Send + Sync + 'static,
>(
    isa: Isa,
    boxes: Vec<(DetectBox, usize)>,
    masks: ArrayView2<MASK>,
    protos: ArrayView3<PROTO>,
    quant_masks: Quantization,
    quant_protos: Quantization,
) -> Result<Vec<(DetectBox, BoundingBox, Array3<u8>)>, crate::DecoderError> {
    if let Some(plan) = QuantPlan::new::<MASK, PROTO>(isa, &protos, quant_masks, quant_protos) {
        let (h, w, _) = protos.dim();
        return alloc::try_collect_results(boxes.into_iter().map(|b| {
            let (crop, roi) = proto_crop(h, w, &b.0.bbox.to_canonical())?;
            Ok((b.0, roi, plan.mask(masks.row(b.1), crop)?))
        }));
    }

    let total_bits = MASK::zero().count_zeros() + PROTO::zero().count_zeros() + 5; // 32 protos is 2^5
    alloc::try_collect_results(boxes.into_iter().map(|b| {
        let i = b.1;
        // `roi` is the crop snapped to the proto grid; the bbox is
        // unchanged.
        let (protos, roi) = protobox(&protos, &b.0.bbox.to_canonical())?;
        let seg = match total_bits {
            0..=64 => make_segmentation_quant::<MASK, PROTO, i64>(
                masks.row(i),
                protos.view(),
                quant_masks,
                quant_protos,
            )?,
            65..=128 => make_segmentation_quant::<MASK, PROTO, i128>(
                masks.row(i),
                protos.view(),
                quant_masks,
                quant_protos,
            )?,
            _ => {
                return Err(crate::DecoderError::NotSupported(format!(
                    "Unsupported bit width ({total_bits}) for segmentation computation"
                )));
            }
        };
        Ok((b.0, roi, seg))
    }))
}

fn protobox<'a, T>(
    protos: &'a ArrayView3<T>,
    roi: &BoundingBox,
) -> Result<(ArrayView3<'a, T>, BoundingBox), crate::DecoderError> {
    let (crop, roi_norm) = proto_crop(protos.dim().0, protos.dim().1, roi)?;
    let cropped = protos.slice(s![crop.y0..crop.y1, crop.x0..crop.x1, ..]);
    Ok((cropped, roi_norm))
}

/// The proto-grid cells under `roi` (normalized), and that rectangle snapped to the grid.
pub(crate) fn proto_crop(
    proto_h: usize,
    proto_w: usize,
    roi: &BoundingBox,
) -> Result<(crate::instance_mask::Crop, BoundingBox), crate::DecoderError> {
    let width = proto_w as f32;
    let height = proto_h as f32;

    // Coordinates above `NORM_LIMIT` are treated as pixel-space and
    // rejected.
    const NORM_LIMIT: f32 = 2.0;
    if roi.xmin > NORM_LIMIT
        || roi.ymin > NORM_LIMIT
        || roi.xmax > NORM_LIMIT
        || roi.ymax > NORM_LIMIT
    {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Bounding box coordinates appear un-normalized (pixel-space). \
             Got bbox=({:.2}, {:.2}, {:.2}, {:.2}) but expected values in [0, 1]. \
             Two ways to fix this: \
             (1) declare `Detection::normalized = false` in the model schema \
             AND make sure the schema's `input.shape` / `input.dshape` carries \
             the model input dims so the decoder can divide by (W, H) before NMS \
             (verify with `Decoder::input_dims().is_some()`); or \
             (2) normalize the boxes in-graph before decode().",
            roi.xmin, roi.ymin, roi.xmax, roi.ymax,
        )));
    }

    let cells = [
        (roi.xmin * width).clamp(0.0, width) as usize,
        (roi.ymin * height).clamp(0.0, height) as usize,
        (roi.xmax * width).clamp(0.0, width).ceil() as usize,
        (roi.ymax * height).clamp(0.0, height).ceil() as usize,
    ];
    let [x0, y0, x1, y1] = cells;

    let roi_norm = [
        x0 as f32 / width,
        y0 as f32 / height,
        x1 as f32 / width,
        y1 as f32 / height,
    ]
    .into();

    // An inverted box crops nothing.
    let crop = crate::instance_mask::Crop {
        x0,
        y0,
        x1: x1.max(x0),
        y1: y1.max(y0),
    };
    Ok((crop, roi_norm))
}

/// Compute a single instance segmentation mask from mask coefficients and
/// proto maps (float path).
///
/// Computes `sigmoid(coefficients · protos)` and maps to `[0, 255]`.
/// Returns an `(H, W, 1)` u8 array.
fn make_segmentation<
    MASK: Float + AsPrimitive<f32> + Send + Sync,
    PROTO: Float + AsPrimitive<f32> + Send + Sync,
>(
    mask: ArrayView1<MASK>,
    protos: ArrayView3<PROTO>,
) -> DecoderResult<Array3<u8>> {
    let (h, w, k) = protos.dim();
    let hw = alloc::mul(h, w)?;

    let mut coeff = alloc::try_vec_with_capacity::<f32>(mask.len())?;
    coeff.extend(mask.iter().map(|x| x.as_()));
    let mut proto = alloc::try_vec_with_capacity::<f32>(alloc::mul(hw, k)?)?;
    proto.extend(protos.iter().map(|x| x.as_()));
    let mut logits = alloc::try_vec_filled(hw, 0f32)?;
    {
        let coeff = ArrayView2::from_shape((1, coeff.len()), &coeff)?;
        let proto = ArrayView2::from_shape((hw, k), &proto)?.reversed_axes();
        let mut out = ndarray::ArrayViewMut2::from_shape((1, hw), &mut logits)?;
        // ABORT: matrixmultiply's `sgemm` allocates its packing buffers and aborts when that
        // allocation fails.
        ndarray::linalg::general_mat_mul(1.0, &coeff, &proto, 0.0, &mut out);
    }

    let mut values = alloc::try_vec_with_capacity(hw)?;
    values.extend(logits.iter().map(|x| {
        let sigmoid = 1.0 / (1.0 + (-*x).exp());
        (sigmoid * 255.0).round() as u8
    }));
    Ok(Array3::from_shape_vec((h, w, 1), values)?)
}

/// Compute a single instance segmentation mask from quantized mask
/// coefficients and proto maps.
///
/// Computes `Σ (m − zm)(p − zp)` per pixel in `DEST`, applies the combined
/// scale and the sigmoid, and maps to `[0, 255]`. The arithmetic wraps modulo
/// `DEST`'s width. Returns an `(H, W, 1)` u8 array.
fn make_segmentation_quant<
    MASK: PrimInt + AsPrimitive<DEST> + Send + Sync,
    PROTO: PrimInt + AsPrimitive<DEST> + Send + Sync,
    DEST: PrimInt + 'static + Signed + AsPrimitive<f32> + WrappingAdd + WrappingSub + WrappingMul,
>(
    mask: ArrayView1<MASK>,
    protos: ArrayView3<PROTO>,
    quant_masks: Quantization,
    quant_protos: Quantization,
) -> Result<Array3<u8>, crate::DecoderError>
where
    i32: AsPrimitive<DEST>,
{
    /// Coefficients converted on the stack; more channels take a heap copy.
    const STACK_K: usize = 256;
    let (h, w, k) = protos.dim();
    let zm: DEST = quant_masks.zero_point.as_();
    let zp: DEST = quant_protos.zero_point.as_();
    let combined_scale = quant_masks.scale * quant_protos.scale;
    let mut stack = [DEST::zero(); STACK_K];
    let heap: Vec<DEST>;
    let coeff: &[DEST] = if k <= STACK_K {
        for (d, &m) in stack.iter_mut().zip(mask.iter()) {
            *d = m.as_().wrapping_sub(&zm);
        }
        &stack[..k]
    } else {
        heap = alloc::try_collect(mask.iter().map(|&m| m.as_().wrapping_sub(&zm)))?;
        &heap
    };
    let term = |c: DEST, p: PROTO| c.wrapping_mul(&p.as_().wrapping_sub(&zp));
    let mut values = alloc::try_vec_with_capacity(alloc::mul(h, w)?)?;
    for px in protos.lanes(Axis(2)) {
        let dot = match px.as_slice() {
            Some(p) => {
                // Four partial sums.
                let mut acc = [DEST::zero(); 4];
                let (cv, pv) = (coeff.chunks_exact(4), p.chunks_exact(4));
                let (ct, pt) = (cv.remainder(), pv.remainder());
                for (c, p) in cv.zip(pv) {
                    for ((a, &c), &p) in acc.iter_mut().zip(c).zip(p) {
                        *a = a.wrapping_add(&term(c, p));
                    }
                }
                let tail = ct
                    .iter()
                    .zip(pt)
                    .fold(DEST::zero(), |s, (&c, &p)| s.wrapping_add(&term(c, p)));
                acc.iter().fold(tail, |s, a| s.wrapping_add(a))
            }
            None => coeff
                .iter()
                .zip(px.iter())
                .fold(DEST::zero(), |s, (&c, &p)| s.wrapping_add(&term(c, p))),
        };
        let val: f32 = dot.as_() * combined_scale;
        let sigmoid = 1.0 / (1.0 + (-val).exp());
        values.push((sigmoid * 255.0).round() as u8);
    }
    Array3::from_shape_vec((h, w, 1), values)
        .map_err(|e| crate::DecoderError::Internal(format!("mask shape: {e}")))
}

/// Converts Yolo Instance Segmentation into a 2D mask.
///
/// The input segmentation is expected to have shape (H, W, 1).
///
/// The output mask will have shape (H, W), with values 0 or 1 based on the
/// threshold.
///
/// # Errors
///
/// Returns `DecoderError::InvalidShape` if the input segmentation does not
/// have shape (H, W, 1).
///
/// The CPU tier (`EDGEFIRST_DECODER_FORCE_KERNEL`) is resolved on each call.
pub(crate) fn yolo_segmentation_to_mask(
    segmentation: ArrayView3<u8>,
    threshold: u8,
) -> Result<Array2<u8>, crate::DecoderError> {
    if segmentation.shape()[2] != 1 {
        return Err(crate::DecoderError::InvalidShape(format!(
            "Yolo Instance Segmentation should have shape (H, W, 1), got (H, W, {})",
            segmentation.shape()[2]
        )));
    }
    if let Some(mask) = threshold_mask(Isa::current_or_scalar(), &segmentation, threshold)? {
        return Ok(mask);
    }
    alloc::mapv(&segmentation.slice(s![.., .., 0]), |x| {
        if x >= threshold {
            1
        } else {
            0
        }
    })
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn float_part_candidates_keep_the_f32_threshold_for_f16_scores() {
        use half::f16;
        let below = f16::from_f32(0.4);
        assert!(below.to_f32() < 0.4);
        let above = f16::from_bits(below.to_bits() + 1);
        let boxes = Array2::from_elem((2, 4), f16::from_f32(0.5));
        let scores = Array2::from_shape_vec((2, 1), vec![below, above]).unwrap();
        let mut candidates = Vec::new();
        yolo_split_part_candidates_float(
            Isa::current().unwrap(),
            boxes.view(),
            scores.view(),
            10,
            0.4,
            false,
            &mut candidates,
        )
        .unwrap();
        let anchors: Vec<usize> = candidates.iter().map(|(_, i)| *i).collect();
        assert_eq!(anchors, [11]);
    }

    #[test]
    fn part_candidates_skip_a_part_whose_range_ends_below_the_threshold() {
        let part = Array2::from_shape_vec((5, 1), vec![10i8, 10, 4, 4, 127]).unwrap();
        let quant = Quantization::new(1.0 / 1024.0, -128);
        let isa = Isa::current().unwrap();
        let mut candidates = Vec::new();
        let mut run = |threshold| {
            yolo_part_candidates_quant(
                isa,
                (part.view(), quant),
                0,
                7,
                threshold,
                false,
                &mut candidates,
            )
        };
        run(0.25).unwrap();
        run(0.24).unwrap();
        assert_eq!(candidates.len(), 1);
        assert!((candidates[0].0.score - 255.0 / 1024.0).abs() < 1e-6);
        assert_eq!(candidates[0].1, 7);
    }

    /// Labels a kernel keeps for one anchor whose two classes both clear the
    /// threshold, decoded multi-label under `nms`.
    fn multi_label_kernel_labels(nms: Nms) -> Vec<Vec<usize>> {
        // Feature-major [4 + nc, N] with N = 1, nc = 2.
        let flat = Array2::from_shape_vec((6, 1), vec![0.5f32, 0.5, 0.2, 0.2, 0.9, 0.8]).unwrap();
        let flat_q = flat.mapv(|v| (v * 100.0).round() as i8);
        let q = Quantization::new(0.01, 0);
        let (boxes, scores) = (flat.slice(s![..4, ..]), flat.slice(s![4.., ..]));
        let (boxes_q, scores_q) = (flat_q.slice(s![..4, ..]), flat_q.slice(s![4.., ..]));
        let sorted = |mut v: Vec<usize>| {
            v.sort_unstable();
            v
        };
        let of = |b: &[DetectBox]| sorted(b.iter().map(|b| b.label).collect());
        let of_idx = |b: &[(DetectBox, usize)]| sorted(b.iter().map(|b| b.0.label).collect());
        let mut out = Vec::new();
        let mut v = Vec::new();
        impl_yolo_float::<XYWH, f32>(flat.view(), 0.5, 0.5, Some(nms), 0, 8, true, &mut v).unwrap();
        out.push(of(&v));
        impl_yolo_quant::<XYWH, i8>((flat_q.view(), q), 0.5, 0.5, Some(nms), 0, 8, true, &mut v)
            .unwrap();
        out.push(of(&v));
        impl_yolo_split_float::<XYWH, f32, f32>(
            boxes,
            scores,
            0.5,
            0.5,
            Some(nms),
            0,
            8,
            true,
            &mut v,
        )
        .unwrap();
        out.push(of(&v));
        impl_yolo_split_quant::<XYWH, i8, i8>(
            (boxes_q, q),
            (scores_q, q),
            0.5,
            0.5,
            Some(nms),
            0,
            8,
            true,
            &mut v,
        )
        .unwrap();
        out.push(of(&v));
        let r = impl_yolo_segdet_get_boxes::<XYWH, f32, f32>(
            boxes.reversed_axes(),
            scores.reversed_axes(),
            0.5,
            0.5,
            Some(nms),
            0,
            8,
            true,
        )
        .unwrap();
        out.push(of_idx(&r));
        let r = impl_yolo_split_segdet_quant_get_boxes::<XYWH, i8, i8>(
            (boxes_q.reversed_axes(), q),
            (scores_q.reversed_axes(), q),
            0.5,
            0.5,
            Some(nms),
            0,
            8,
            true,
        )
        .unwrap();
        out.push(of_idx(&r));
        out
    }

    #[test]
    fn multi_label_honours_class_agnostic_nms_on_every_kernel() {
        // Agnostic NMS over the multi-label candidates suppresses the
        // lower-scoring class of the shared bbox.
        for (path, labels) in multi_label_kernel_labels(Nms::ClassAgnostic)
            .into_iter()
            .enumerate()
        {
            assert_eq!(labels, vec![0], "kernel {path}: class-agnostic");
        }
        for (path, labels) in multi_label_kernel_labels(Nms::ClassAware)
            .into_iter()
            .enumerate()
        {
            assert_eq!(labels, vec![0, 1], "kernel {path}: class-aware");
        }
    }

    // ========================================================================
    // Tests for decode_yolo_end_to_end_det_float
    // ========================================================================

    #[test]
    fn test_end_to_end_det_basic_filtering() {
        // Create synthetic end-to-end detection output: (6, N) where rows are
        // [x1, y1, x2, y2, conf, class]
        // 3 detections: one above threshold, two below
        let data: Vec<f32> = vec![
            // Detection 0: high score (0.9)
            0.1, 0.2, 0.3, // x1 values
            0.1, 0.2, 0.3, // y1 values
            0.5, 0.6, 0.7, // x2 values
            0.5, 0.6, 0.7, // y2 values
            0.9, 0.1, 0.2, // confidence scores
            0.0, 1.0, 2.0, // class indices
        ];
        let output = Array2::from_shape_vec((6, 3), data).unwrap();

        let mut boxes = Vec::with_capacity(10);
        decode_yolo_end_to_end_det_float(output.view(), 0.5, cap_or_default(&boxes), &mut boxes)
            .unwrap();

        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].label, 0);
        assert!((boxes[0].score - 0.9).abs() < 0.01);
        assert!((boxes[0].bbox.xmin - 0.1).abs() < 0.01);
        assert!((boxes[0].bbox.ymin - 0.1).abs() < 0.01);
        assert!((boxes[0].bbox.xmax - 0.5).abs() < 0.01);
        assert!((boxes[0].bbox.ymax - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_end_to_end_det_all_pass_threshold() {
        let data: Vec<f32> = vec![
            10.0, 20.0, // x1
            10.0, 20.0, // y1
            50.0, 60.0, // x2
            50.0, 60.0, // y2
            0.8, 0.7, // conf (both above 0.5)
            1.0, 2.0, // class
        ];
        let output = Array2::from_shape_vec((6, 2), data).unwrap();

        let mut boxes = Vec::with_capacity(10);
        decode_yolo_end_to_end_det_float(output.view(), 0.5, cap_or_default(&boxes), &mut boxes)
            .unwrap();

        assert_eq!(boxes.len(), 2);
        assert_eq!(boxes[0].label, 1);
        assert_eq!(boxes[1].label, 2);
    }

    #[test]
    fn test_end_to_end_det_none_pass_threshold() {
        let data: Vec<f32> = vec![
            10.0, 20.0, // x1
            10.0, 20.0, // y1
            50.0, 60.0, // x2
            50.0, 60.0, // y2
            0.1, 0.2, // conf (both below 0.5)
            1.0, 2.0, // class
        ];
        let output = Array2::from_shape_vec((6, 2), data).unwrap();

        let mut boxes = Vec::with_capacity(10);
        decode_yolo_end_to_end_det_float(output.view(), 0.5, cap_or_default(&boxes), &mut boxes)
            .unwrap();

        assert_eq!(boxes.len(), 0);
    }

    #[test]
    fn test_end_to_end_det_capacity_limit() {
        let data: Vec<f32> = vec![
            0.1, 0.2, 0.3, 0.4, 0.5, // x1
            0.1, 0.2, 0.3, 0.4, 0.5, // y1
            0.5, 0.6, 0.7, 0.8, 0.9, // x2
            0.5, 0.6, 0.7, 0.8, 0.9, // y2
            0.9, 0.9, 0.9, 0.9, 0.9, // conf (all pass)
            0.0, 1.0, 2.0, 3.0, 4.0, // class
        ];
        let output = Array2::from_shape_vec((6, 5), data).unwrap();

        let mut boxes = Vec::with_capacity(2); // Only allow 2 boxes
        decode_yolo_end_to_end_det_float(output.view(), 0.5, cap_or_default(&boxes), &mut boxes)
            .unwrap();

        assert_eq!(boxes.len(), 2);
    }

    #[test]
    fn test_end_to_end_det_empty_output() {
        let output = Array2::<f32>::zeros((6, 0));

        let mut boxes = Vec::with_capacity(10);
        decode_yolo_end_to_end_det_float(output.view(), 0.5, cap_or_default(&boxes), &mut boxes)
            .unwrap();

        assert_eq!(boxes.len(), 0);
    }

    #[test]
    fn test_end_to_end_det_pixel_coordinates() {
        let data: Vec<f32> = vec![
            100.0, // x1
            200.0, // y1
            300.0, // x2
            400.0, // y2
            0.95,  // conf
            5.0,   // class
        ];
        let output = Array2::from_shape_vec((6, 1), data).unwrap();

        let mut boxes = Vec::with_capacity(10);
        decode_yolo_end_to_end_det_float(output.view(), 0.5, cap_or_default(&boxes), &mut boxes)
            .unwrap();

        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].label, 5);
        assert!((boxes[0].bbox.xmin - 100.0).abs() < 0.01);
        assert!((boxes[0].bbox.ymin - 200.0).abs() < 0.01);
        assert!((boxes[0].bbox.xmax - 300.0).abs() < 0.01);
        assert!((boxes[0].bbox.ymax - 400.0).abs() < 0.01);
    }

    #[test]
    fn test_end_to_end_det_invalid_shape() {
        let output = Array2::<f32>::zeros((5, 3));

        let mut boxes = Vec::with_capacity(10);
        let result = decode_yolo_end_to_end_det_float(
            output.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
        );

        assert!(result.is_err());
        assert!(matches!(
            result,
            Err(crate::DecoderError::InvalidShape(s)) if s.contains("at least 6 rows")
        ));
    }

    // ========================================================================
    // Tests for decode_yolo_end_to_end_segdet_float
    // ========================================================================

    #[test]
    fn test_end_to_end_segdet_basic() {
        // Create synthetic segdet output: (6 + num_protos, N)
        // Detection format: [x1, y1, x2, y2, conf, class, mask_coeff_0..31]
        let num_protos = 32;
        let num_detections = 2;
        let num_features = 6 + num_protos;

        let mut data = vec![0.0f32; num_features * num_detections];
        // Detection 0: passes threshold
        data[0] = 0.1; // x1[0]
        data[1] = 0.5; // x1[1]
        data[num_detections] = 0.1; // y1[0]
        data[num_detections + 1] = 0.5; // y1[1]
        data[2 * num_detections] = 0.4; // x2[0]
        data[2 * num_detections + 1] = 0.9; // x2[1]
        data[3 * num_detections] = 0.4; // y2[0]
        data[3 * num_detections + 1] = 0.9; // y2[1]
        data[4 * num_detections] = 0.9; // conf[0] - passes
        data[4 * num_detections + 1] = 0.3; // conf[1] - fails
        data[5 * num_detections] = 1.0; // class[0]
        data[5 * num_detections + 1] = 2.0; // class[1]
        for i in 6..num_features {
            data[i * num_detections] = 0.1;
            data[i * num_detections + 1] = 0.1;
        }

        let output = Array2::from_shape_vec((num_features, num_detections), data).unwrap();

        // Create protos tensor: (proto_height, proto_width, num_protos)
        let protos = Array3::<f32>::zeros((16, 16, num_protos));

        let mut boxes = Vec::with_capacity(10);
        let mut masks = Vec::with_capacity(10);
        decode_yolo_end_to_end_segdet_float(
            output.view(),
            protos.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
            &mut masks,
        )
        .unwrap();

        assert_eq!(boxes.len(), 1);
        assert_eq!(masks.len(), 1);
        assert_eq!(boxes[0].label, 1);
        assert!((boxes[0].score - 0.9).abs() < 0.01);
    }

    #[test]
    fn test_end_to_end_segdet_mask_coordinates() {
        let num_protos = 32;
        let num_features = 6 + num_protos;

        let mut data = vec![0.0f32; num_features];
        data[0] = 0.2; // x1
        data[1] = 0.2; // y1
        data[2] = 0.8; // x2
        data[3] = 0.8; // y2
        data[4] = 0.95; // conf
        data[5] = 3.0; // class

        let output = Array2::from_shape_vec((num_features, 1), data).unwrap();
        let protos = Array3::<f32>::zeros((16, 16, num_protos));

        let mut boxes = Vec::with_capacity(10);
        let mut masks = Vec::with_capacity(10);
        decode_yolo_end_to_end_segdet_float(
            output.view(),
            protos.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
            &mut masks,
        )
        .unwrap();

        assert_eq!(boxes.len(), 1);
        assert_eq!(masks.len(), 1);

        // Mask region is the proto-grid-aligned crop and encloses the
        // post-NMS bbox; on a 16x16 grid each side may snap by up to
        // 1/16 = 0.0625.
        let step = 1.0 / 16.0;
        assert!(masks[0].xmin <= boxes[0].bbox.xmin);
        assert!(masks[0].ymin <= boxes[0].bbox.ymin);
        assert!(masks[0].xmax >= boxes[0].bbox.xmax);
        assert!(masks[0].ymax >= boxes[0].bbox.ymax);
        assert!((boxes[0].bbox.xmin - masks[0].xmin) < step);
        assert!((boxes[0].bbox.ymin - masks[0].ymin) < step);
        assert!((masks[0].xmax - boxes[0].bbox.xmax) < step);
        assert!((masks[0].ymax - boxes[0].bbox.ymax) < step);
    }

    #[test]
    fn test_end_to_end_segdet_empty_output() {
        let num_protos = 32;
        let output = Array2::<f32>::zeros((6 + num_protos, 0));
        let protos = Array3::<f32>::zeros((16, 16, num_protos));

        let mut boxes = Vec::with_capacity(10);
        let mut masks = Vec::with_capacity(10);
        decode_yolo_end_to_end_segdet_float(
            output.view(),
            protos.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
            &mut masks,
        )
        .unwrap();

        assert_eq!(boxes.len(), 0);
        assert_eq!(masks.len(), 0);
    }

    #[test]
    fn test_end_to_end_segdet_capacity_limit() {
        let num_protos = 32;
        let num_detections = 5;
        let num_features = 6 + num_protos;

        let mut data = vec![0.0f32; num_features * num_detections];
        // All detections pass threshold
        for i in 0..num_detections {
            data[i] = 0.1 * (i as f32); // x1
            data[num_detections + i] = 0.1 * (i as f32); // y1
            data[2 * num_detections + i] = 0.1 * (i as f32) + 0.2; // x2
            data[3 * num_detections + i] = 0.1 * (i as f32) + 0.2; // y2
            data[4 * num_detections + i] = 0.9; // conf
            data[5 * num_detections + i] = i as f32; // class
        }

        let output = Array2::from_shape_vec((num_features, num_detections), data).unwrap();
        let protos = Array3::<f32>::zeros((16, 16, num_protos));

        let mut boxes = Vec::with_capacity(2); // Limit to 2
        let mut masks = Vec::with_capacity(2);
        decode_yolo_end_to_end_segdet_float(
            output.view(),
            protos.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
            &mut masks,
        )
        .unwrap();

        assert_eq!(boxes.len(), 2);
        assert_eq!(masks.len(), 2);
    }

    #[test]
    fn test_end_to_end_segdet_invalid_shape_too_few_rows() {
        let output = Array2::<f32>::zeros((6, 3));
        let protos = Array3::<f32>::zeros((16, 16, 32));

        let mut boxes = Vec::with_capacity(10);
        let mut masks = Vec::with_capacity(10);
        let result = decode_yolo_end_to_end_segdet_float(
            output.view(),
            protos.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
            &mut masks,
        );

        assert!(result.is_err());
        assert!(matches!(
            result,
            Err(crate::DecoderError::InvalidShape(s)) if s.contains("at least 7 rows")
        ));
    }

    #[test]
    fn test_end_to_end_segdet_invalid_shape_protos_mismatch() {
        let num_protos = 32;
        let output = Array2::<f32>::zeros((6 + 16, 3)); // 16 mask coeffs
        let protos = Array3::<f32>::zeros((16, 16, num_protos)); // 32 protos

        let mut boxes = Vec::with_capacity(10);
        let mut masks = Vec::with_capacity(10);
        let result = decode_yolo_end_to_end_segdet_float(
            output.view(),
            protos.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
            &mut masks,
        );

        assert!(result.is_err());
        assert!(matches!(
            result,
            Err(crate::DecoderError::InvalidShape(s)) if s.contains("doesn't match protos count")
        ));
    }

    // ========================================================================
    // Tests for decode_yolo_split_end_to_end_segdet_float
    // ========================================================================

    #[test]
    fn test_split_end_to_end_segdet_basic() {
        // Create synthetic segdet output: (6 + num_protos, N)
        // Detection format: [x1, y1, x2, y2, conf, class, mask_coeff_0..31]
        let num_protos = 32;
        let num_detections = 2;
        let num_features = 6 + num_protos;

        let mut data = vec![0.0f32; num_features * num_detections];
        // Detection 0: passes threshold
        data[0] = 0.1; // x1[0]
        data[1] = 0.5; // x1[1]
        data[num_detections] = 0.1; // y1[0]
        data[num_detections + 1] = 0.5; // y1[1]
        data[2 * num_detections] = 0.4; // x2[0]
        data[2 * num_detections + 1] = 0.9; // x2[1]
        data[3 * num_detections] = 0.4; // y2[0]
        data[3 * num_detections + 1] = 0.9; // y2[1]
        data[4 * num_detections] = 0.9; // conf[0] - passes
        data[4 * num_detections + 1] = 0.3; // conf[1] - fails
        data[5 * num_detections] = 1.0; // class[0]
        data[5 * num_detections + 1] = 2.0; // class[1]
        for i in 6..num_features {
            data[i * num_detections] = 0.1;
            data[i * num_detections + 1] = 0.1;
        }

        let output = Array2::from_shape_vec((num_features, num_detections), data).unwrap();
        let box_coords = output.slice(s![..4, ..]);
        let scores = output.slice(s![4..5, ..]);
        let classes = output.slice(s![5..6, ..]);
        let mask_coeff = output.slice(s![6.., ..]);
        // Create protos tensor: (proto_height, proto_width, num_protos)
        let protos = Array3::<f32>::zeros((16, 16, num_protos));

        let mut boxes = Vec::with_capacity(10);
        let mut masks = Vec::with_capacity(10);
        decode_yolo_split_end_to_end_segdet_float(
            box_coords,
            scores,
            classes,
            mask_coeff,
            protos.view(),
            0.5,
            cap_or_default(&boxes),
            &mut boxes,
            &mut masks,
        )
        .unwrap();

        assert_eq!(boxes.len(), 1);
        assert_eq!(masks.len(), 1);
        assert_eq!(boxes[0].label, 1);
        assert!((boxes[0].score - 0.9).abs() < 0.01);
    }

    // ========================================================================
    // Tests for yolo_segmentation_to_mask
    // ========================================================================

    #[test]
    fn test_segmentation_to_mask_basic() {
        // Create a 4x4x1 segmentation with values above and below threshold
        let data: Vec<u8> = vec![
            100, 200, 50, 150, // row 0
            10, 255, 128, 64, // row 1
            0, 127, 128, 255, // row 2
            64, 64, 192, 192, // row 3
        ];
        let segmentation = Array3::from_shape_vec((4, 4, 1), data).unwrap();

        let mask = yolo_segmentation_to_mask(segmentation.view(), 128).unwrap();

        // Values >= 128 should be 1, others 0
        assert_eq!(mask[[0, 0]], 0); // 100 < 128
        assert_eq!(mask[[0, 1]], 1); // 200 >= 128
        assert_eq!(mask[[0, 2]], 0); // 50 < 128
        assert_eq!(mask[[0, 3]], 1); // 150 >= 128
        assert_eq!(mask[[1, 1]], 1); // 255 >= 128
        assert_eq!(mask[[1, 2]], 1); // 128 >= 128
        assert_eq!(mask[[2, 0]], 0); // 0 < 128
        assert_eq!(mask[[2, 1]], 0); // 127 < 128
    }

    #[test]
    fn test_segmentation_to_mask_all_above() {
        let segmentation = Array3::from_elem((4, 4, 1), 255u8);
        let mask = yolo_segmentation_to_mask(segmentation.view(), 128).unwrap();
        assert!(mask.iter().all(|&x| x == 1));
    }

    #[test]
    fn test_segmentation_to_mask_all_below() {
        let segmentation = Array3::from_elem((4, 4, 1), 64u8);
        let mask = yolo_segmentation_to_mask(segmentation.view(), 128).unwrap();
        assert!(mask.iter().all(|&x| x == 0));
    }

    #[test]
    fn test_segmentation_to_mask_invalid_shape() {
        let segmentation = Array3::from_elem((4, 4, 3), 128u8);
        let result = yolo_segmentation_to_mask(segmentation.view(), 128);

        assert!(result.is_err());
        assert!(matches!(
            result,
            Err(crate::DecoderError::InvalidShape(s)) if s.contains("(H, W, 1)")
        ));
    }

    // ========================================================================
    // Tests for protobox / NORM_LIMIT
    // ========================================================================

    #[test]
    fn test_protobox_clamps_edge_coordinates() {
        // bbox with xmax=1.0
        let protos = Array3::<f32>::zeros((16, 16, 4));
        let view = protos.view();
        let roi = BoundingBox {
            xmin: 0.5,
            ymin: 0.5,
            xmax: 1.0,
            ymax: 1.0,
        };
        let result = protobox(&view, &roi);
        assert!(result.is_ok(), "protobox should accept xmax=1.0");
        let (cropped, _roi_norm) = result.unwrap();
        assert!(cropped.shape()[0] > 0);
        assert!(cropped.shape()[1] > 0);
        assert_eq!(cropped.shape()[2], 4);
    }

    #[test]
    fn test_protobox_rejects_wildly_out_of_range() {
        // bbox with coords > NORM_LIMIT (e.g. 3.0) returns error
        let protos = Array3::<f32>::zeros((16, 16, 4));
        let view = protos.view();
        let roi = BoundingBox {
            xmin: 0.0,
            ymin: 0.0,
            xmax: 3.0,
            ymax: 3.0,
        };
        let result = protobox(&view, &roi);
        assert!(
            matches!(result, Err(crate::DecoderError::InvalidShape(s)) if s.contains("un-normalized")),
            "protobox should reject coords > NORM_LIMIT"
        );
    }

    #[test]
    fn test_protobox_accepts_slightly_over_one() {
        // bbox with coords at 1.5 (within NORM_LIMIT=2.0) succeeds
        let protos = Array3::<f32>::zeros((16, 16, 4));
        let view = protos.view();
        let roi = BoundingBox {
            xmin: 0.0,
            ymin: 0.0,
            xmax: 1.5,
            ymax: 1.5,
        };
        let result = protobox(&view, &roi);
        assert!(
            result.is_ok(),
            "protobox should accept coords <= NORM_LIMIT (2.0)"
        );
        let (cropped, _roi_norm) = result.unwrap();
        // Coordinates above 1.0 clamp to the boundary: the entire proto map
        // is selected.
        assert_eq!(cropped.shape()[0], 16);
        assert_eq!(cropped.shape()[1], 16);
    }

    #[test]
    fn test_segdet_float_proto_no_panic() {
        // Simulates YOLOv8n-seg: output0 = [116, 8400] (4 box + 80 class + 32 mask coeff)
        // output1 (protos) = [32, 160, 160]
        let num_proposals = 100;
        let num_classes = 80;
        let num_mask_coeffs = 32;
        let rows = 4 + num_classes + num_mask_coeffs; // 116

        // Fill boxes with valid xywh data so some detections pass the threshold.
        // Layout is [116, num_proposals] row-major: row 0=cx, 1=cy, 2=w, 3=h,
        // rows 4..84=class scores, rows 84..116=mask coefficients.
        let mut data = vec![0.0f32; rows * num_proposals];
        for i in 0..num_proposals {
            let row = |r: usize| r * num_proposals + i;
            data[row(0)] = 320.0; // cx
            data[row(1)] = 320.0; // cy
            data[row(2)] = 50.0; // w
            data[row(3)] = 50.0; // h
            data[row(4)] = 0.9; // class-0 score
        }
        let boxes = ndarray::Array2::from_shape_vec((rows, num_proposals), data).unwrap();

        // Protos in HWC order.
        let protos = ndarray::Array3::<f32>::zeros((160, 160, num_mask_coeffs));

        let mut output_boxes = Vec::with_capacity(300);

        let proto_data = impl_yolo_segdet_float_proto::<XYWH, _, _>(
            boxes.view(),
            protos.view(),
            0.5,
            0.7,
            Some(Nms::ClassAgnostic),
            MAX_NMS_CANDIDATES,
            300,
            None,
            None,
            false, // multi_label
            &mut output_boxes,
        )
        .unwrap();

        assert!(!output_boxes.is_empty());
        let coeffs_shape = proto_data.mask_coefficients.shape();
        assert_eq!(coeffs_shape[0], output_boxes.len());
        assert_eq!(coeffs_shape[1], num_mask_coeffs);
    }

    // ========================================================================
    // Pre-NMS top-K cap (MAX_NMS_CANDIDATES)
    // ========================================================================

    /// 50 000 above-threshold candidates with NMS bypassed are truncated
    /// to `MAX_NMS_CANDIDATES`.
    #[test]
    fn test_pre_nms_cap_truncates_excess_candidates() {
        let n: usize = 50_000;
        let num_classes = 1;

        // Identical boxes with distinct, descending scores.
        let mut boxes_data = Vec::with_capacity(n * 4);
        let mut scores_data = Vec::with_capacity(n * num_classes);
        for i in 0..n {
            boxes_data.extend_from_slice(&[0.1f32, 0.1, 0.5, 0.5]);
            // score_i = 0.99 - i * 1e-7: above the 0.1 threshold and
            // strictly decreasing.
            scores_data.push(0.99 - (i as f32) * 1e-7);
        }
        let boxes = Array2::from_shape_vec((n, 4), boxes_data).unwrap();
        let scores = Array2::from_shape_vec((n, num_classes), scores_data).unwrap();

        let result = impl_yolo_segdet_get_boxes::<XYXY, _, _>(
            boxes.view(),
            scores.view(),
            0.1,
            1.0,                             // IoU 1.0 → NMS suppresses nothing
            Some(Nms::ClassAgnostic),        // NMS enabled
            crate::yolo::MAX_NMS_CANDIDATES, // pre_nms_top_k
            usize::MAX,                      // no post-NMS truncation
            false,                           // multi_label
        )
        .unwrap();

        assert_eq!(
            result.len(),
            crate::yolo::MAX_NMS_CANDIDATES,
            "pre-NMS cap should truncate to MAX_NMS_CANDIDATES; got {}",
            result.len()
        );
        // The highest scores are the first indices, so survivor 0 scores
        // ~0.99.
        let top_score = result[0].0.score;
        assert!(
            top_score > 0.98,
            "highest-ranked survivor should have the largest score, got {top_score}"
        );
    }

    /// The quantized split path truncates to `MAX_NMS_CANDIDATES` before
    /// NMS.
    #[test]
    fn test_pre_nms_cap_truncates_excess_candidates_quant() {
        use crate::Quantization;
        let n: usize = 50_000;
        let num_classes = 1;

        // i8 boxes: value 50 dequantizes to 0.5 with scale=0.01, zp=0.
        let boxes_data = (0..n).flat_map(|_| [10i8, 10, 50, 50]).collect::<Vec<_>>();
        let boxes = Array2::from_shape_vec((n, 4), boxes_data).unwrap();
        let quant_boxes = Quantization {
            scale: 0.01,
            zero_point: 0,
        };

        // u8 scores (250 - i % 200) with scale 0.00392, zp 0: all above the
        // 0.5 threshold.
        let scores_data: Vec<u8> = (0..n)
            .map(|i| 250u8.saturating_sub((i % 200) as u8))
            .collect();
        let scores = Array2::from_shape_vec((n, num_classes), scores_data).unwrap();
        let quant_scores = Quantization {
            scale: 0.00392,
            zero_point: 0,
        };

        let result = impl_yolo_split_segdet_quant_get_boxes::<XYXY, _, _>(
            (boxes.view(), quant_boxes),
            (scores.view(), quant_scores),
            0.1,
            1.0,                             // IoU 1.0 → NMS suppresses nothing
            Some(Nms::ClassAgnostic),        // NMS enabled
            crate::yolo::MAX_NMS_CANDIDATES, // pre_nms_top_k
            usize::MAX,                      // no post-NMS truncation
            false,
        )
        .unwrap();

        assert_eq!(
            result.len(),
            crate::yolo::MAX_NMS_CANDIDATES,
            "quant path pre-NMS cap should truncate to MAX_NMS_CANDIDATES; got {}",
            result.len()
        );
    }

    /// The YoloSegDet path (combined `(4 + nc + nm, N)` detection tensor +
    /// separate protos) pairs each surviving detection with the mask
    /// coefficient row at the anchor index the box came from.
    #[test]
    fn segdet_combined_tensor_pairs_detection_with_matching_mask_row() {
        let nc = 2; // num_classes
        let nm = 2; // num_protos
        let n = 3; // num_anchors
        let feat = 4 + nc + nm; // 8

        // Tensor layout: (8, 3) rows=features, cols=anchors.
        // Row indices:  0..4 = xywh, 4..6 = scores, 6..8 = mask_coefs.
        //
        //         anchor 0 | anchor 1 | anchor 2
        // xc       0.2      | 0.5      | 0.8
        // yc       0.2      | 0.5      | 0.8
        // w        0.1      | 0.1      | 0.1
        // h        0.1      | 0.1      | 0.1
        // s[0]     0.9      | 0.0      | 0.8   (class 0)
        // s[1]     0.0      | 0.0      | 0.0   (class 1 — always loses)
        // m[0]     3.0      | 0.0      | -3.0  (high for a0, low for a2)
        // m[1]     3.0      | 0.0      | -3.0
        //
        // Proto[0] = Proto[1] = all-ones (8x8), so
        //   mask(a0) = sigmoid(3 + 3) ≈ 0.9975 → 254
        //   mask(a2) = sigmoid(-3 + -3) ≈ 0.0025 → 1
        let mut data = vec![0.0f32; feat * n];
        let set = |d: &mut [f32], r: usize, c: usize, v: f32| d[r * n + c] = v;
        set(&mut data, 0, 0, 0.2);
        set(&mut data, 1, 0, 0.2);
        set(&mut data, 2, 0, 0.1);
        set(&mut data, 3, 0, 0.1);
        set(&mut data, 0, 1, 0.5);
        set(&mut data, 1, 1, 0.5);
        set(&mut data, 2, 1, 0.1);
        set(&mut data, 3, 1, 0.1);
        set(&mut data, 0, 2, 0.8);
        set(&mut data, 1, 2, 0.8);
        set(&mut data, 2, 2, 0.1);
        set(&mut data, 3, 2, 0.1);
        set(&mut data, 4, 0, 0.9);
        set(&mut data, 4, 2, 0.8);
        set(&mut data, 6, 0, 3.0);
        set(&mut data, 7, 0, 3.0);
        set(&mut data, 6, 2, -3.0);
        set(&mut data, 7, 2, -3.0);

        let output = Array2::from_shape_vec((feat, n), data).unwrap();
        let protos = Array3::<f32>::from_elem((8, 8, nm), 1.0);

        let mut boxes: Vec<DetectBox> = Vec::with_capacity(10);
        let mut masks: Vec<Segmentation> = Vec::with_capacity(10);
        decode_yolo_segdet_float(
            output.view(),
            protos.view(),
            0.5,
            0.5,
            Some(Nms::ClassAgnostic),
            &mut boxes,
            &mut masks,
        )
        .unwrap();

        assert_eq!(
            boxes.len(),
            2,
            "two anchors above threshold should survive (a0 score=0.9, a2 score=0.8); got {}",
            boxes.len()
        );

        // Match results to anchors by box centre: anchor 0 is at (0.2,
        // 0.2), anchor 2 at (0.8, 0.8).
        for (b, m) in boxes.iter().zip(masks.iter()) {
            let cx = (b.bbox.xmin + b.bbox.xmax) * 0.5;
            let mean = {
                use edgefirst_tensor::{TensorMapTrait as _, TensorTrait as _};
                let t = m.segmentation.as_u8().expect("mask must be U8");
                let map = t.map_read().expect("map mask");
                let s = map.as_slice();
                let total: u32 = s.iter().map(|&v| v as u32).sum();
                total as f32 / s.len() as f32
            };
            if cx < 0.3 {
                // anchor 0: mask values ≈ 254
                assert!(
                    mean > 200.0,
                    "anchor 0 detection (centre {cx:.2}) should have high-value mask; got mean {mean}"
                );
            } else if cx > 0.7 {
                // anchor 2: mask values ≈ 1
                assert!(
                    mean < 50.0,
                    "anchor 2 detection (centre {cx:.2}) should have low-value mask; got mean {mean}"
                );
            } else {
                panic!("unexpected detection centre {cx:.2}");
            }
        }
    }

    // ========================================================================
    // Tests for truncate_to_top_k_by_score (float and quantized)
    // ========================================================================

    /// Helper: build a Vec of (DetectBox, ()) with the given scores.
    fn make_float_boxes(scores: &[f32]) -> Vec<(DetectBox, ())> {
        scores
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                (
                    DetectBox {
                        bbox: BoundingBox {
                            xmin: 0.0,
                            ymin: 0.0,
                            xmax: 1.0,
                            ymax: 1.0,
                        },
                        score: s,
                        label: i,
                    },
                    (),
                )
            })
            .collect()
    }

    /// Helper: build a Vec of (DetectBoxQuantized<i8>, ()) with the given scores.
    fn make_quant_boxes(scores: &[i8]) -> Vec<(DetectBoxQuantized<i8>, ())> {
        scores
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                (
                    DetectBoxQuantized {
                        bbox: BoundingBox {
                            xmin: 0.0,
                            ymin: 0.0,
                            xmax: 1.0,
                            ymax: 1.0,
                        },
                        score: s,
                        label: i,
                    },
                    (),
                )
            })
            .collect()
    }

    #[test]
    fn truncate_float_top_k_zero_is_unbounded() {
        let mut boxes = make_float_boxes(&[0.9, 0.1, 0.5, 0.3, 0.7]);
        let original_len = boxes.len();
        truncate_to_top_k_by_score(&mut boxes, 0).unwrap();
        assert_eq!(
            boxes.len(),
            original_len,
            "top_k=0 should keep all candidates (no-limit semantics)"
        );
    }

    #[test]
    fn truncate_float_top_k_normal() {
        let mut boxes = make_float_boxes(&[0.9, 0.1, 0.5, 0.3, 0.7]);
        truncate_to_top_k_by_score(&mut boxes, 3).unwrap();
        assert_eq!(boxes.len(), 3);
        // The top-3 scores are 0.9, 0.7, 0.5.
        let mut retained: Vec<f32> = boxes.iter().map(|(b, _)| b.score).collect();
        retained.sort_by(|a, b| b.total_cmp(a));
        assert_eq!(retained, vec![0.9, 0.7, 0.5]);
    }

    #[test]
    fn truncate_float_top_k_noop_when_under_cap() {
        let mut boxes = make_float_boxes(&[0.9, 0.5]);
        truncate_to_top_k_by_score(&mut boxes, 10).unwrap();
        assert_eq!(boxes.len(), 2, "should be no-op when len <= top_k");
    }

    #[test]
    fn truncate_quant_top_k_zero_is_unbounded() {
        let mut boxes = make_quant_boxes(&[120, -50, 30, -10, 80]);
        let original_len = boxes.len();
        truncate_to_top_k_by_score(&mut boxes, 0).unwrap();
        assert_eq!(
            boxes.len(),
            original_len,
            "top_k=0 should keep all candidates (no-limit semantics)"
        );
    }

    #[test]
    fn truncate_quant_top_k_normal() {
        let mut boxes = make_quant_boxes(&[120, -50, 30, -10, 80]);
        truncate_to_top_k_by_score(&mut boxes, 3).unwrap();
        assert_eq!(boxes.len(), 3);
        let mut retained: Vec<i8> = boxes.iter().map(|(b, _)| b.score).collect();
        retained.sort_by(|a, b| b.cmp(a));
        assert_eq!(retained, vec![120, 80, 30]);
    }

    #[test]
    fn truncate_quant_top_k_noop_when_under_cap() {
        let mut boxes = make_quant_boxes(&[120, 80]);
        truncate_to_top_k_by_score(&mut boxes, 10).unwrap();
        assert_eq!(boxes.len(), 2, "should be no-op when len <= top_k");
    }

    /// 200 candidates scoring 0.5 except five at 0.9 near the end: a cap of
    /// 10 keeps the five 0.9s and the five lowest-index 0.5s, in candidate
    /// order.
    fn tie_scene() -> (Vec<f32>, Vec<usize>) {
        let scores: Vec<f32> = (0..200)
            .map(|i| if (150..155).contains(&i) { 0.9 } else { 0.5 })
            .collect();
        let expected = (0..5).chain(150..155).collect();
        (scores, expected)
    }

    #[test]
    fn truncate_breaks_boundary_ties_by_candidate_order() {
        let (scores, expected) = tie_scene();
        let mut boxes = make_float_boxes(&scores);
        truncate_to_top_k_by_score(&mut boxes, 10).unwrap();
        let kept: Vec<usize> = boxes.iter().map(|(b, _)| b.label).collect();
        assert_eq!(kept, expected);

        let q: Vec<i8> = scores.iter().map(|&s| (s * 100.0) as i8).collect();
        let mut boxes = make_quant_boxes(&q);
        truncate_to_top_k_by_score(&mut boxes, 10).unwrap();
        let kept: Vec<usize> = boxes.iter().map(|(b, _)| b.label).collect();
        assert_eq!(kept, expected);
    }

    #[test]
    fn nms_and_cap_ties_at_pre_nms_cap_keep_lowest_anchors() {
        // Every candidate shares one bbox and label, so NMS keeps exactly one:
        // the first of the equal-score survivors of the pre-NMS cap.
        let (scores, _) = tie_scene();
        let boxes: Vec<(DetectBox, usize)> = make_float_boxes(&scores)
            .into_iter()
            .map(|(mut b, ())| {
                let anchor = b.label;
                b.label = 0;
                (b, anchor)
            })
            .collect();
        let mut low = boxes.clone();
        for (b, _) in &mut low {
            b.score = 0.5;
        }
        let kept = nms_and_cap(
            Isa::current_or_scalar(),
            low,
            Some(Nms::ClassAware),
            0.5,
            10,
            300,
        )
        .unwrap();
        assert_eq!(kept.iter().map(|(_, a)| *a).collect::<Vec<_>>(), vec![0]);
        let kept = nms_and_cap(
            Isa::current_or_scalar(),
            boxes,
            Some(Nms::ClassAware),
            0.5,
            10,
            300,
        )
        .unwrap();
        assert_eq!(kept.iter().map(|(_, a)| *a).collect::<Vec<_>>(), vec![150]);
    }

    #[test]
    fn nms_and_cap_bypass_keeps_highest_scores() {
        // Anchor order is not score order: the cap keeps the highest scores,
        // in descending score order.
        let boxes = make_float_boxes(&[0.1, 0.2, 0.9, 0.3, 0.8, 0.8]);
        let kept = nms_and_cap(Isa::current_or_scalar(), boxes.clone(), None, 0.5, 0, 3).unwrap();
        let labels: Vec<usize> = kept.iter().map(|(b, _)| b.label).collect();
        assert_eq!(labels, vec![2, 4, 5]);
        // Without truncation every candidate stays, in score order.
        let kept = nms_and_cap(Isa::current_or_scalar(), boxes, None, 0.5, 0, 300).unwrap();
        let labels: Vec<usize> = kept.iter().map(|(b, _)| b.label).collect();
        assert_eq!(labels, vec![2, 4, 5, 3, 1, 0]);

        let q = make_quant_boxes(&[10, 20, 90, 30, 80, 80]);
        let kept = nms_and_cap(Isa::current_or_scalar(), q, None, 0.5, 0, 2).unwrap();
        let labels: Vec<usize> = kept.iter().map(|(b, _)| b.label).collect();
        assert_eq!(labels, vec![2, 4]);
    }

    #[test]
    fn nms_and_cap_pre_nms_top_k_zero_is_unbounded() {
        // 400 disjoint boxes: a cap of 300 drops 100 before NMS, 0 keeps all.
        let boxes: Vec<(DetectBox, usize)> = (0..400)
            .map(|i| {
                let x = i as f32;
                (
                    DetectBox {
                        bbox: BoundingBox {
                            xmin: x,
                            ymin: 0.0,
                            xmax: x + 0.5,
                            ymax: 0.5,
                        },
                        score: 0.5 + (i % 7) as f32 * 0.01,
                        label: 0,
                    },
                    i,
                )
            })
            .collect();
        let capped = nms_and_cap(
            Isa::current_or_scalar(),
            boxes.clone(),
            Some(Nms::ClassAware),
            0.5,
            300,
            1000,
        )
        .unwrap();
        assert_eq!(capped.len(), 300);
        let all = nms_and_cap(
            Isa::current_or_scalar(),
            boxes,
            Some(Nms::ClassAware),
            0.5,
            0,
            1000,
        )
        .unwrap();
        assert_eq!(all.len(), 400);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "Nms::Auto must be resolved by the builder")]
    fn dispatch_nms_float_rejects_unresolved_auto() {
        dispatch_nms_float(
            Isa::current_or_scalar(),
            Some(Nms::Auto),
            0.5,
            None,
            Vec::new(),
        )
        .unwrap();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "Nms::Auto must be resolved by the builder")]
    fn dispatch_nms_int_rejects_unresolved_auto() {
        dispatch_nms_int::<i8>(
            Isa::current_or_scalar(),
            Some(Nms::Auto),
            0.5,
            None,
            Vec::new(),
        )
        .unwrap();
    }
}
