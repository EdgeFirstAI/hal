// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! SAHI-style tiled-inference postprocessing: lift per-tile detections to
//! full-frame coordinates and merge them across tiles.
//!
//! A high-resolution frame is covered by a uniform overlapping grid of tiles
//! (geometry lives in the `edgefirst-image` crate). Each tile is run through
//! the small tile-input model and decoded independently to normalized `[0,1]`
//! detections over the model input. This module lifts those to full-frame
//! pixels ([`lift_tile_boxes`]) and merges duplicates at tile seams
//! ([`merge_tiled_detections`]) with a greedy, class-aware pass under the IOS
//! (intersection-over-smaller) match metric. [`TiledFrameAccumulator`] is a
//! streaming collector: a pipelined runtime pushes each tile's detections as
//! inference completes and finalizes once the frame's last tile arrives.
//!
//! # Merge mode
//!
//! [`MergeMode::KeepBest`] is the default: the highest-scoring box of each
//! matched group is kept unchanged and the boxes it matched are dropped.
//! [`MergeMode::Union`] replaces each matched group with its enclosing union
//! carrying the group's max score.
//!
//! # Per-tile decode
//!
//! Run the per-tile [`crate::Decoder`] with a low score threshold (e.g.
//! 0.05), class-aware NMS and a modest per-tile `max_det`. The merge's own
//! [`MergeConfig::score_threshold`] defaults to `0.0`; final score gating
//! belongs there.
//!
//! # Limitations
//!
//! Objects larger than one tile are not reconstructed: every tile sees only
//! a fragment. Keep-best reports the highest-scoring fragment;
//! [`MergeMode::Union`] grows the kept box over the fragments that match it.
//! Choose a tile size that exceeds the largest expected object, or add a
//! full-frame downscaled pass as one extra tile in the accumulator.

use crate::float::{box_area, intersection_area, ios_value, iou_value};
use crate::{alloc, BoundingBox, DecoderResult, DetectBox};
// `TilePlacement` is part of this module's public surface.
pub use edgefirst_decoder_abi::TilePlacement;
use edgefirst_tensor::unletter_norm;

edgefirst_tensor::ef_vocabulary! {
    /// Overlap metric used by the tiled-detection merge to decide whether two boxes
    /// belong to the same object.
    ///
    /// The code is the one the C `EF_MATCH_METRIC_*` enumerators and the
    /// Python `MatchMetric` enum use.
    #[derive(Default)]
    pub enum MatchMetric {
        /// Intersection-over-Union (standard NMS metric).
        Iou = 0, "iou", IOU,
        /// Intersection-over-Smaller (default): `inter / min(area_a, area_b)`.
        #[default]
        Ios = 1, "ios", IOS,
    }
    #[doc(hidden)]
    pub mod match_metric_code;
}

impl MatchMetric {
    /// Metric value in `[0, 1]` for two boxes.
    #[inline]
    pub fn value(self, a: &BoundingBox, b: &BoundingBox) -> f32 {
        match self {
            MatchMetric::Iou => iou_value(a, b),
            MatchMetric::Ios => ios_value(a, b),
        }
    }
}

edgefirst_tensor::ef_vocabulary! {
    /// What the tiled-detection merge emits for a group of boxes the match
    /// metric has joined.
    ///
    /// [`Self::KeepBest`] is the default. See the
    /// [module docs](self#merge-mode).
    ///
    /// The code is the one the C `EF_MERGE_MODE_*` enumerators and the
    /// Python `MergeMode` enum use.
    #[derive(Default)]
    pub enum MergeMode {
        /// Keep the group's highest-scoring box — its coordinates and its score
        /// — and drop the boxes it matched. Greedy NMS under the configured
        /// metric. Default.
        ///
        /// The kept box is not grown, rescored or relabelled. It is emitted
        /// [canonicalized](crate::BoundingBox::to_canonical).
        #[default]
        KeepBest = 0, "keep_best", KEEP_BEST,
        /// Replace the group with its enclosing union carrying the group's max
        /// score: the GREEDYNMM merge.
        Union = 1, "union", UNION,
    }
    #[doc(hidden)]
    pub mod merge_mode_code;
}

/// Configuration for the tiled-detection merge.
///
/// The defaults are IoS at 0.5, class-aware, [`MergeMode::KeepBest`],
/// `max_det` 300 and no score gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MergeConfig {
    /// Overlap metric (default [`MatchMetric::Ios`]).
    pub metric: MatchMetric,
    /// Merge two boxes when `metric.value(a, b) >= threshold` (default 0.5).
    pub threshold: f32,
    /// Merge across classes when true (default false).
    pub class_agnostic: bool,
    /// Cap on returned detections after the merge (default 300).
    pub max_det: usize,
    /// Drop merged groups whose max score is below this (default 0.0 = keep
    /// all).
    pub score_threshold: f32,
    /// What a matched group becomes (default [`MergeMode::KeepBest`]).
    pub mode: MergeMode,
}

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            metric: MatchMetric::Ios,
            threshold: 0.5,
            class_agnostic: false,
            max_det: 300,
            score_threshold: 0.0,
            mode: MergeMode::KeepBest,
        }
    }
}

/// Lift tile-local normalized `[0,1]` xyxy detections (over the model
/// input) to full-frame pixel xyxy: optionally invert the letterbox, then
/// `full = origin + norm * crop_size`. Consumes and rewrites `boxes` in place.
///
/// # Examples
/// ```
/// use edgefirst_decoder::tiling::{lift_tile_boxes, TilePlacement};
/// use edgefirst_decoder::{BoundingBox, DetectBox};
///
/// let placement = TilePlacement {
///     index: 0, count: 1,
///     origin: (100.0, 200.0), crop_size: (640.0, 640.0),
///     content_region: None, frame_dims: (3840.0, 2160.0),
/// };
/// let tile_local = DetectBox { bbox: BoundingBox::new(0.0, 0.0, 1.0, 1.0), score: 0.9, label: 0 };
/// let lifted = lift_tile_boxes(vec![tile_local], &placement);
/// assert_eq!(lifted[0].bbox, BoundingBox::new(100.0, 200.0, 740.0, 840.0));
/// ```
#[must_use]
pub fn lift_tile_boxes(mut boxes: Vec<DetectBox>, placement: &TilePlacement) -> Vec<DetectBox> {
    let _s = tracing::trace_span!("decoder.tiled.lift", boxes = boxes.len()).entered();
    let (ox, oy) = placement.origin;
    let (cw, ch) = placement.crop_size;
    for d in &mut boxes {
        let n = match placement.content_region {
            Some(lb) => unletter_norm(d.bbox, lb),
            None => d.bbox,
        };
        d.bbox = BoundingBox {
            xmin: ox + n.xmin * cw,
            ymin: oy + n.ymin * ch,
            xmax: ox + n.xmax * cw,
            ymax: oy + n.ymax * ch,
        };
    }
    boxes
}

/// Match metric using precomputed areas. Equivalent to
/// [`MatchMetric::value`].
#[inline]
fn metric_value_with_areas(
    metric: MatchMetric,
    a: &BoundingBox,
    area_a: f32,
    b: &BoundingBox,
    area_b: f32,
) -> f32 {
    let inter = intersection_area(a, b);
    let denom = match metric {
        MatchMetric::Iou => area_a + area_b - inter,
        MatchMetric::Ios => area_a.min(area_b),
    };
    inter / denom.max(1e-9)
}

/// Greedy merge of lifted full-frame detections:
///
/// 1. Sort descending by score, ties broken by ascending original index.
/// 2. For each unused `base` in order, find later unused boxes (same class
///    unless `class_agnostic`) whose `metric.value(base, cand) >= threshold`,
///    matched against the original base box, and mark them used. With
///    [`MergeMode::KeepBest`] (default) the base box is emitted unchanged
///    (canonicalized); with [`MergeMode::Union`] the group is replaced by its
///    enclosing union carrying the group's max score. Either way the output
///    carries the base's label.
/// 3. Drop groups below `score_threshold` and truncate to `max_det`.
///
/// Operates in pixel space.
///
/// # Examples
/// ```
/// use edgefirst_decoder::tiling::{merge_tiled_detections, MatchMetric, MergeConfig, MergeMode};
/// use edgefirst_decoder::{BoundingBox, DetectBox};
///
/// // A fragment (B) fully inside the full detection (A): IoS=1.0, IoU≈0.17.
/// let a = DetectBox { bbox: BoundingBox::new(100.0, 100.0, 400.0, 300.0), score: 0.9, label: 0 };
/// let b = DetectBox { bbox: BoundingBox::new(350.0, 100.0, 400.0, 300.0), score: 0.7, label: 0 };
///
/// // IOS matches the fragment; keep-best (the default) suppresses it and
/// // leaves A's box unchanged…
/// let ios = merge_tiled_detections(vec![a, b], &MergeConfig::default())?;
/// assert_eq!(ios.len(), 1);
/// assert_eq!(ios[0].bbox, a.bbox);
/// assert_eq!(ios[0].score, 0.9);
///
/// // …while IOU leaves the two separate.
/// let cfg = MergeConfig { metric: MatchMetric::Iou, ..MergeConfig::default() };
/// assert_eq!(merge_tiled_detections(vec![a, b], &cfg)?.len(), 2);
///
/// // A box that extends past A at IoS 0.5: keep-best returns A as is, and
/// // union mode grows A to the group's enclosing union.
/// let c = DetectBox { bbox: BoundingBox::new(350.0, 100.0, 450.0, 300.0), score: 0.7, label: 0 };
/// let keep = merge_tiled_detections(vec![a, c], &MergeConfig::default())?;
/// assert_eq!(keep[0].bbox, a.bbox);
/// let union = MergeConfig { mode: MergeMode::Union, ..MergeConfig::default() };
/// let grown = merge_tiled_detections(vec![a, c], &union)?;
/// assert_eq!(grown.len(), 1);
/// assert_eq!(grown[0].bbox, BoundingBox::new(100.0, 100.0, 450.0, 300.0));
/// # Ok::<(), edgefirst_decoder::DecoderError>(())
/// ```
///
/// # Errors
///
/// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed) when the working buffers or the output
/// cannot be allocated.
pub fn merge_tiled_detections(
    dets: Vec<DetectBox>,
    cfg: &MergeConfig,
) -> DecoderResult<Vec<DetectBox>> {
    if dets.is_empty() {
        return Ok(dets);
    }
    merge_slice(&dets, cfg)
}

/// [`merge_tiled_detections`] over a borrowed slice.
fn merge_slice(dets: &[DetectBox], cfg: &MergeConfig) -> DecoderResult<Vec<DetectBox>> {
    if dets.is_empty() {
        return Ok(Vec::new());
    }

    // Descending score, ties by ascending original index.
    let mut order: Vec<usize> = alloc::try_collect(0..dets.len())?;
    order.sort_unstable_by(|&i, &j| dets[j].score.total_cmp(&dets[i].score).then(i.cmp(&j)));

    // Canonicalize each box and precompute its area.
    let boxes: Vec<BoundingBox> = alloc::try_collect(dets.iter().map(|d| d.bbox.to_canonical()))?;
    let areas: Vec<f32> = alloc::try_collect(boxes.iter().map(box_area))?;

    let n = dets.len();
    let mut used = alloc::try_vec_filled(n, false)?;
    let mut out: Vec<DetectBox> = alloc::try_vec_with_capacity(n)?;

    for oi in 0..n {
        let i = order[oi];
        if used[i] {
            continue;
        }
        used[i] = true;
        let base_box = boxes[i];
        let base_area = areas[i];
        let base_label = dets[i].label;
        // What the group becomes: keep-best leaves these unchanged; union
        // grows the box over every matched candidate and takes the max score.
        let mut out_box = base_box;
        let mut out_score = dets[i].score;

        for &j in &order[(oi + 1)..] {
            if used[j] {
                continue;
            }
            if !cfg.class_agnostic && dets[j].label != base_label {
                continue;
            }
            // Metric measured against the original base box, using cached
            // areas.
            if metric_value_with_areas(cfg.metric, &base_box, base_area, &boxes[j], areas[j])
                >= cfg.threshold
            {
                used[j] = true;
                match cfg.mode {
                    MergeMode::KeepBest => {}
                    MergeMode::Union => {
                        let c = boxes[j];
                        out_box.xmin = out_box.xmin.min(c.xmin);
                        out_box.ymin = out_box.ymin.min(c.ymin);
                        out_box.xmax = out_box.xmax.max(c.xmax);
                        out_box.ymax = out_box.ymax.max(c.ymax);
                        out_score = out_score.max(dets[j].score);
                    }
                }
            }
        }

        out.push(DetectBox {
            bbox: out_box,
            score: out_score,
            label: base_label,
        });
    }

    if cfg.score_threshold > 0.0 {
        out.retain(|d| d.score >= cfg.score_threshold);
    }
    out.truncate(cfg.max_det);
    Ok(out)
}

/// Streaming collector for one frame's tiled detections. A pipelined runtime
/// pushes each tile's per-tile-decoded boxes as inference completes (any
/// order), then finalizes once every tile has arrived. Not internally
/// synchronized; keep one accumulator per in-flight frame.
#[derive(Debug, Clone)]
pub struct TiledFrameAccumulator {
    frame_dims: (f32, f32),
    tiles_total: usize,
    /// Per-tile-index arrival flags.
    seen: Vec<bool>,
    received: usize,
    dets: Vec<DetectBox>,
    cfg: MergeConfig,
}

impl TiledFrameAccumulator {
    /// Create an accumulator for a frame with `tiles_total` tiles. `frame_dims`
    /// is `(frame_w, frame_h)` in pixels, used by [`Self::finalize_normalized`].
    /// `est_per_tile` pre-reserves the detection buffer.
    ///
    /// # Examples
    /// ```
    /// use edgefirst_decoder::tiling::{MergeConfig, TiledFrameAccumulator};
    /// let acc = TiledFrameAccumulator::new((1920.0, 1080.0), 12, MergeConfig::default(), 16)?;
    /// assert_eq!(acc.remaining(), 12);
    /// assert!(!acc.is_complete());
    /// # Ok::<(), edgefirst_decoder::DecoderError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed) when the arrival flags or the
    /// pre-reserved detection buffer cannot be allocated.
    pub fn new(
        frame_dims: (f32, f32),
        tiles_total: usize,
        cfg: MergeConfig,
        est_per_tile: usize,
    ) -> DecoderResult<Self> {
        Ok(Self {
            frame_dims,
            tiles_total,
            seen: alloc::try_vec_filled(tiles_total, false)?,
            received: 0,
            dets: alloc::try_vec_with_capacity(alloc::mul(tiles_total, est_per_tile)?)?,
            cfg,
        })
    }

    /// Lift one tile's per-tile-decoded boxes to full-frame pixels and append
    /// them. Idempotent per `placement.index`: a duplicate, out-of-range, or
    /// foreign placement (one whose `count` disagrees with this accumulator's
    /// `tiles_total`, i.e. from a different plan/frame) is ignored and its boxes
    /// dropped. Returns `true` if the tile was newly accepted, `false`
    /// otherwise.
    ///
    /// # Errors
    ///
    /// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed) when the detection buffer cannot
    /// grow to hold the tile's boxes; the tile is then not accepted.
    pub fn push_tile(
        &mut self,
        tile_boxes: Vec<DetectBox>,
        placement: &TilePlacement,
    ) -> DecoderResult<bool> {
        let idx = placement.index;
        // Reject placements from a different plan, out-of-range indices and
        // duplicates.
        if placement.count != self.tiles_total || idx >= self.tiles_total || self.seen[idx] {
            return Ok(false);
        }
        alloc::try_extend(&mut self.dets, lift_tile_boxes(tile_boxes, placement))?;
        self.seen[idx] = true;
        self.received += 1;
        Ok(true)
    }

    /// True once every tile of the frame has been pushed (by distinct index).
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.received >= self.tiles_total
    }

    /// Tiles still outstanding.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.tiles_total.saturating_sub(self.received)
    }

    /// Merge all accumulated detections into full-frame **pixel** boxes.
    ///
    /// # Errors
    ///
    /// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed) when the merge cannot allocate.
    pub fn finalize(self) -> DecoderResult<Vec<DetectBox>> {
        self.merge()
    }

    /// Merge then renormalize to `[0,1]` by `frame_dims`.
    ///
    /// Returns an empty list when `frame_dims` are non-finite or non-positive.
    ///
    /// # Errors
    ///
    /// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed) when the merge cannot allocate.
    pub fn finalize_normalized(self) -> DecoderResult<Vec<DetectBox>> {
        self.merge_normalized()
    }

    /// [`Self::finalize`] without consuming the accumulator: the pushed tiles
    /// are kept whether the merge succeeds or fails.
    ///
    /// # Errors
    ///
    /// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed) when the merge cannot allocate.
    pub fn merge(&self) -> DecoderResult<Vec<DetectBox>> {
        let span = tracing::trace_span!(
            "decoder.tiled.merge",
            tiles = self.tiles_total,
            boxes_in = self.dets.len(),
            boxes_out = tracing::field::Empty,
        );
        let _s = span.enter();
        let out = merge_slice(&self.dets, &self.cfg)?;
        span.record("boxes_out", out.len());
        Ok(out)
    }

    /// [`Self::finalize_normalized`] without consuming the accumulator: the
    /// pushed tiles are kept whether the merge succeeds or fails.
    ///
    /// # Errors
    ///
    /// [`DecoderError::AllocationFailed`](crate::DecoderError::AllocationFailed) when the merge cannot allocate.
    pub fn merge_normalized(&self) -> DecoderResult<Vec<DetectBox>> {
        let (fw, fh) = self.frame_dims;
        if !(fw.is_finite() && fh.is_finite() && fw > 0.0 && fh > 0.0) {
            return Ok(Vec::new());
        }
        let inv_w = 1.0 / fw;
        let inv_h = 1.0 / fh;
        let mut merged = self.merge()?;
        for d in &mut merged {
            d.bbox.xmin *= inv_w;
            d.bbox.xmax *= inv_w;
            d.bbox.ymin *= inv_h;
            d.bbox.ymax *= inv_h;
        }
        Ok(merged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(b: [f32; 4], score: f32, label: usize) -> DetectBox {
        DetectBox {
            bbox: BoundingBox::new(b[0], b[1], b[2], b[3]),
            score,
            label,
        }
    }

    // --- lift -------------------------------------------------------------

    fn placement(origin: (f32, f32), crop: (f32, f32)) -> TilePlacement {
        TilePlacement {
            index: 0,
            count: 1,
            origin,
            crop_size: crop,
            content_region: None,
            frame_dims: (3840.0, 2160.0),
        }
    }

    #[test]
    fn lift_no_letterbox_matches_origin_plus_scale() {
        let p = placement((100.0, 200.0), (640.0, 640.0));
        let lifted = lift_tile_boxes(
            vec![
                det([0.0, 0.0, 1.0, 1.0], 0.9, 0),
                det([0.25, 0.5, 0.75, 1.0], 0.8, 0),
            ],
            &p,
        );
        assert_eq!(lifted[0].bbox, BoundingBox::new(100.0, 200.0, 740.0, 840.0));
        assert_eq!(lifted[1].bbox, BoundingBox::new(260.0, 520.0, 580.0, 840.0));
    }

    #[test]
    fn lift_with_letterbox_inverts_then_scales() {
        // A box filling the letterbox content region fills the crop after
        // un-padding.
        let mut p = placement((0.0, 0.0), (640.0, 640.0));
        p.content_region = Some([0.1, 0.1, 0.9, 0.9]);
        let lifted = lift_tile_boxes(vec![det([0.1, 0.1, 0.9, 0.9], 0.9, 0)], &p);
        let b = lifted[0].bbox;
        assert!((b.xmin - 0.0).abs() < 1e-3);
        assert!((b.ymin - 0.0).abs() < 1e-3);
        assert!((b.xmax - 640.0).abs() < 1e-3);
        assert!((b.ymax - 640.0).abs() < 1e-3);
    }

    #[test]
    fn lift_empty_is_empty() {
        let p = placement((0.0, 0.0), (640.0, 640.0));
        assert!(lift_tile_boxes(vec![], &p).is_empty());
    }

    #[test]
    fn lift_roundtrip_with_letterbox() {
        // Project a known full-frame box into tile-normalized (letterboxed)
        // coords, then lift it back and confirm it returns to the original.
        let p = TilePlacement {
            index: 0,
            count: 1,
            origin: (100.0, 200.0),
            crop_size: (640.0, 640.0),
            content_region: Some([0.1, 0.1, 0.9, 0.9]),
            frame_dims: (1920.0, 1080.0),
        };
        // Full-frame target [228,328,420,520] -> crop-normalized (subtract origin,
        // /crop) -> letterbox-normalized (scale by lb extent + offset).
        let crop_n = [
            (228.0 - 100.0) / 640.0,
            (328.0 - 200.0) / 640.0,
            (420.0 - 100.0) / 640.0,
            (520.0 - 200.0) / 640.0,
        ];
        let [lx0, ly0, lx1, ly1] = [0.1, 0.1, 0.9, 0.9];
        let model_n = det(
            [
                lx0 + crop_n[0] * (lx1 - lx0),
                ly0 + crop_n[1] * (ly1 - ly0),
                lx0 + crop_n[2] * (lx1 - lx0),
                ly0 + crop_n[3] * (ly1 - ly0),
            ],
            0.9,
            0,
        );
        let lifted = lift_tile_boxes(vec![model_n], &p);
        let b = lifted[0].bbox;
        assert!((b.xmin - 228.0).abs() < 1e-2, "xmin {}", b.xmin);
        assert!((b.ymin - 328.0).abs() < 1e-2, "ymin {}", b.ymin);
        assert!((b.xmax - 420.0).abs() < 1e-2, "xmax {}", b.xmax);
        assert!((b.ymax - 520.0).abs() < 1e-2, "ymax {}", b.ymax);
    }

    #[test]
    fn lift_letterbox_clamp_fires_and_no_div_by_zero() {
        // A box outside the letterbox content region clamps to the edge; a
        // degenerate (zero-span) letterbox axis gives a finite result.
        let p = TilePlacement {
            index: 0,
            count: 1,
            origin: (0.0, 0.0),
            crop_size: (640.0, 640.0),
            content_region: Some([0.1, 0.1, 0.9, 0.9]),
            frame_dims: (640.0, 640.0),
        };
        // Box at the very top-left, outside [0.1,0.1] content origin.
        let lifted = lift_tile_boxes(vec![det([0.0, 0.0, 0.05, 0.05], 0.9, 0)], &p);
        assert_eq!(lifted[0].bbox.xmin, 0.0);
        assert_eq!(lifted[0].bbox.ymin, 0.0);

        // Degenerate letterbox (lx0 == lx1): unit scale, finite result.
        let pd = TilePlacement {
            content_region: Some([0.5, 0.1, 0.5, 0.9]),
            ..p
        };
        let out = lift_tile_boxes(vec![det([0.2, 0.2, 0.8, 0.8], 0.9, 0)], &pd);
        assert!(out[0].bbox.xmin.is_finite() && out[0].bbox.xmax.is_finite());
    }

    // --- merge: the canonical IOS-vs-IOU case ----------------------------

    #[test]
    fn ios_merges_fragment_iou_does_not() {
        // B fully inside A (IoS=1.0, IoU=0.167).
        let a = det([100.0, 100.0, 400.0, 300.0], 0.9, 0);
        let b = det([350.0, 100.0, 400.0, 300.0], 0.7, 0);

        let ios = merge_tiled_detections(
            vec![a, b],
            &MergeConfig {
                metric: MatchMetric::Ios,
                threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ios.len(), 1);
        assert_eq!(ios[0].bbox, BoundingBox::new(100.0, 100.0, 400.0, 300.0));
        assert_eq!(ios[0].score, 0.9);

        let iou = merge_tiled_detections(
            vec![a, b],
            &MergeConfig {
                metric: MatchMetric::Iou,
                threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(iou.len(), 2);
    }

    #[test]
    fn merge_respects_class_unless_agnostic() {
        let a = det([100.0, 100.0, 400.0, 300.0], 0.9, 0);
        let b = det([350.0, 100.0, 400.0, 300.0], 0.7, 1); // different class

        let aware = merge_tiled_detections(vec![a, b], &MergeConfig::default()).unwrap();
        assert_eq!(aware.len(), 2);

        let agnostic = merge_tiled_detections(
            vec![a, b],
            &MergeConfig {
                class_agnostic: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(agnostic.len(), 1);
        // Merged box keeps the base (highest-score) label.
        assert_eq!(agnostic[0].label, 0);
        assert_eq!(
            agnostic[0].bbox,
            BoundingBox::new(100.0, 100.0, 400.0, 300.0)
        );
    }

    #[test]
    fn merge_enclosing_union_for_partial_overlap() {
        // `Union` mode: two boxes overlapping >=0.5 IoS merge to their
        // enclosing union carrying the group's max score.
        let a = det([0.0, 0.0, 100.0, 100.0], 0.9, 0);
        let b = det([50.0, 0.0, 150.0, 100.0], 0.8, 0); // IoS = 0.5
        let merged = merge_tiled_detections(
            vec![a, b],
            &MergeConfig {
                metric: MatchMetric::Ios,
                threshold: 0.5,
                mode: MergeMode::Union,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].bbox, BoundingBox::new(0.0, 0.0, 150.0, 100.0));
        assert_eq!(merged[0].score, 0.9);
    }

    #[test]
    fn keep_best_keeps_base_box_unchanged_for_partial_overlap() {
        // The lower-scoring box extends beyond the base and matches at IoS
        // >= 0.5: `KeepBest` suppresses it and leaves the base box's
        // coordinates and score unchanged.
        let a = det([0.0, 0.0, 100.0, 100.0], 0.9, 0);
        let b = det([50.0, 0.0, 150.0, 100.0], 0.8, 0); // IoS = 0.5
        let merged = merge_tiled_detections(
            vec![a, b],
            &MergeConfig {
                metric: MatchMetric::Ios,
                threshold: 0.5,
                mode: MergeMode::KeepBest,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].bbox, a.bbox);
        assert_eq!(merged[0].score, a.score);
        assert_eq!(merged[0].label, a.label);

        // The default config is keep-best.
        let by_default = merge_tiled_detections(vec![a, b], &MergeConfig::default()).unwrap();
        assert_eq!(by_default.len(), 1);
        assert_eq!(by_default[0].bbox, a.bbox);
        assert_eq!(by_default[0].score, a.score);
    }

    #[test]
    fn keep_best_still_suppresses_every_matched_box_in_the_group() {
        // Three same-class boxes chained through the base collapse to the
        // base alone; a box matched only against a suppressed box survives.
        let base = det([0.0, 0.0, 100.0, 100.0], 0.9, 0);
        let right = det([50.0, 0.0, 150.0, 100.0], 0.8, 0); // IoS 0.5 with base
        let inside = det([10.0, 10.0, 40.0, 40.0], 0.7, 0); // fully inside base
        let far = det([140.0, 0.0, 200.0, 100.0], 0.6, 0); // IoS 1/6 with base
        let merged =
            merge_tiled_detections(vec![base, right, inside, far], &MergeConfig::default())
                .unwrap();
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].bbox, base.bbox);
        assert_eq!(merged[0].score, 0.9);
        assert_eq!(merged[1].bbox, far.bbox);
        assert_eq!(merged[1].score, 0.6);
    }

    #[test]
    fn default_merge_mode_is_keep_best() {
        assert_eq!(MergeConfig::default().mode, MergeMode::KeepBest);
        assert_eq!(MergeMode::default(), MergeMode::KeepBest);
    }

    #[test]
    fn merge_disjoint_boxes_pass_through() {
        let a = det([0.0, 0.0, 10.0, 10.0], 0.9, 0);
        let b = det([100.0, 100.0, 110.0, 110.0], 0.8, 0);
        let merged = merge_tiled_detections(vec![a, b], &MergeConfig::default()).unwrap();
        assert_eq!(merged.len(), 2);
    }

    #[test]
    fn merge_empty_is_empty() {
        assert!(merge_tiled_detections(vec![], &MergeConfig::default())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn merge_threshold_boundary_is_inclusive() {
        // IoS exactly == threshold merges.
        let a = det([0.0, 0.0, 100.0, 100.0], 0.9, 0);
        let b = det([50.0, 0.0, 150.0, 100.0], 0.8, 0); // IoS = 0.5 exactly
        let merged = merge_tiled_detections(
            vec![a, b],
            &MergeConfig {
                metric: MatchMetric::Ios,
                threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(merged.len(), 1);
    }

    #[test]
    fn merge_score_threshold_drops_low_groups() {
        let a = det([0.0, 0.0, 10.0, 10.0], 0.3, 0);
        let b = det([100.0, 100.0, 110.0, 110.0], 0.8, 0);
        let merged = merge_tiled_detections(
            vec![a, b],
            &MergeConfig {
                score_threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].score, 0.8);
    }

    #[test]
    fn merge_max_det_caps_highest_scoring() {
        let dets: Vec<DetectBox> = (0..10)
            .map(|i| {
                det(
                    [i as f32 * 50.0, 0.0, i as f32 * 50.0 + 10.0, 10.0],
                    1.0 - i as f32 * 0.05,
                    0,
                )
            })
            .collect();
        let merged = merge_tiled_detections(
            dets,
            &MergeConfig {
                max_det: 3,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(merged.len(), 3);
        assert!(merged[0].score >= merged[1].score);
        assert!(merged[1].score >= merged[2].score);
    }

    #[test]
    fn merge_max_det_exact_boundary() {
        // N disjoint boxes; max_det == N keeps all, max_det == N-1 drops one.
        let make = || -> Vec<DetectBox> {
            (0..5)
                .map(|i| {
                    det(
                        [i as f32 * 50.0, 0.0, i as f32 * 50.0 + 10.0, 10.0],
                        1.0 - i as f32 * 0.05,
                        0,
                    )
                })
                .collect()
        };
        assert_eq!(
            merge_tiled_detections(
                make(),
                &MergeConfig {
                    max_det: 5,
                    ..Default::default()
                }
            )
            .unwrap()
            .len(),
            5
        );
        assert_eq!(
            merge_tiled_detections(
                make(),
                &MergeConfig {
                    max_det: 4,
                    ..Default::default()
                }
            )
            .unwrap()
            .len(),
            4
        );
    }

    #[test]
    fn merge_score_threshold_boundary_is_inclusive() {
        // A group whose max score == score_threshold is kept (>=).
        let a = det([0.0, 0.0, 10.0, 10.0], 0.5, 0);
        let merged = merge_tiled_detections(
            vec![a],
            &MergeConfig {
                score_threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(merged.len(), 1);
    }

    // --- accumulator ------------------------------------------------------

    fn empty_placement(index: usize, count: usize) -> TilePlacement {
        TilePlacement {
            index,
            count,
            origin: (0.0, 0.0),
            crop_size: (640.0, 640.0),
            content_region: None,
            frame_dims: (640.0, 640.0),
        }
    }

    #[test]
    fn accumulator_fan_in_fence() {
        let mut acc =
            TiledFrameAccumulator::new((640.0, 640.0), 3, MergeConfig::default(), 8).unwrap();
        assert!(!acc.is_complete());
        assert_eq!(acc.remaining(), 3);
        assert!(acc.push_tile(vec![], &empty_placement(0, 3)).unwrap());
        assert!(acc.push_tile(vec![], &empty_placement(1, 3)).unwrap());
        assert!(!acc.is_complete());
        assert_eq!(acc.remaining(), 1);
        assert!(acc.push_tile(vec![], &empty_placement(2, 3)).unwrap());
        assert!(acc.is_complete());
        assert_eq!(acc.remaining(), 0);
        assert!(acc.finalize().unwrap().is_empty());
    }

    #[test]
    fn accumulator_dedups_and_ignores_overpush() {
        let mut acc =
            TiledFrameAccumulator::new((640.0, 640.0), 2, MergeConfig::default(), 8).unwrap();
        assert!(acc.push_tile(vec![], &empty_placement(0, 2)).unwrap());
        // Duplicate index 0 is ignored.
        assert!(!acc.push_tile(vec![], &empty_placement(0, 2)).unwrap());
        assert_eq!(acc.remaining(), 1);
        assert!(!acc.is_complete());
        assert!(acc.push_tile(vec![], &empty_placement(1, 2)).unwrap());
        assert!(acc.is_complete());
        // Out-of-range index is ignored.
        assert!(!acc.push_tile(vec![], &empty_placement(2, 2)).unwrap());
        assert_eq!(acc.remaining(), 0);
    }

    #[test]
    fn accumulator_rejects_foreign_plan_count() {
        // A placement from a different plan (count != tiles_total) is
        // rejected.
        let mut acc =
            TiledFrameAccumulator::new((640.0, 640.0), 3, MergeConfig::default(), 8).unwrap();
        assert!(!acc.push_tile(vec![], &empty_placement(0, 4)).unwrap());
        assert_eq!(acc.remaining(), 3);
        assert!(!acc.is_complete());
        // The same index from the matching plan is accepted.
        assert!(acc.push_tile(vec![], &empty_placement(0, 3)).unwrap());
        assert_eq!(acc.remaining(), 2);
    }

    #[test]
    fn accumulator_out_of_order_equals_in_order() {
        let cfg = MergeConfig::default();
        let frame = (1280.0, 640.0);
        // Two tiles side by side, a box near the seam in each.
        let p0 = TilePlacement {
            index: 0,
            count: 2,
            origin: (0.0, 0.0),
            crop_size: (640.0, 640.0),
            content_region: None,
            frame_dims: frame,
        };
        let p1 = TilePlacement {
            index: 1,
            count: 2,
            origin: (640.0, 0.0),
            crop_size: (640.0, 640.0),
            content_region: None,
            frame_dims: frame,
        };
        let t0 = vec![det([0.9, 0.4, 1.0, 0.6], 0.8, 0)];
        let t1 = vec![det([0.0, 0.4, 0.1, 0.6], 0.9, 0)];

        let mut a = TiledFrameAccumulator::new(frame, 2, cfg, 8).unwrap();
        a.push_tile(t0.clone(), &p0).unwrap();
        a.push_tile(t1.clone(), &p1).unwrap();
        let in_order = a.finalize().unwrap();

        let mut b = TiledFrameAccumulator::new(frame, 2, cfg, 8).unwrap();
        b.push_tile(t1, &p1).unwrap();
        b.push_tile(t0, &p0).unwrap();
        let out_order = b.finalize().unwrap();

        assert_eq!(in_order.len(), out_order.len());
        for (x, y) in in_order.iter().zip(out_order.iter()) {
            assert_eq!(x.bbox, y.bbox);
            assert_eq!(x.score, y.score);
        }
    }

    #[test]
    fn finalize_normalized_equals_finalize_over_frame_dims() {
        let cfg = MergeConfig::default();
        let frame = (1280.0, 640.0);
        let p = TilePlacement {
            index: 0,
            count: 1,
            origin: (100.0, 50.0),
            crop_size: (640.0, 640.0),
            content_region: None,
            frame_dims: frame,
        };
        let boxes = vec![det([0.1, 0.1, 0.4, 0.4], 0.9, 0)];

        let mut a = TiledFrameAccumulator::new(frame, 1, cfg, 8).unwrap();
        a.push_tile(boxes.clone(), &p).unwrap();
        let px = a.finalize().unwrap();

        let mut b = TiledFrameAccumulator::new(frame, 1, cfg, 8).unwrap();
        b.push_tile(boxes, &p).unwrap();
        let norm = b.finalize_normalized().unwrap();

        assert_eq!(px.len(), norm.len());
        let (fw, fh) = frame;
        for (p, n) in px.iter().zip(norm.iter()) {
            assert!((n.bbox.xmin - p.bbox.xmin / fw).abs() < 1e-4);
            assert!((n.bbox.ymin - p.bbox.ymin / fh).abs() < 1e-4);
            assert!((n.bbox.xmax - p.bbox.xmax / fw).abs() < 1e-4);
            assert!((n.bbox.ymax - p.bbox.ymax / fh).abs() < 1e-4);
        }
    }

    #[test]
    fn finalize_normalized_rejects_invalid_frame_dims() {
        let cfg = MergeConfig::default();
        let boxes = vec![det([10.0, 10.0, 40.0, 40.0], 0.9, 0)];
        for frame in [
            (0.0, 640.0),
            (1280.0, 0.0),
            (f32::NAN, 640.0),
            (1280.0, f32::INFINITY),
        ] {
            let p = TilePlacement {
                index: 0,
                count: 1,
                origin: (0.0, 0.0),
                crop_size: (640.0, 640.0),
                content_region: None,
                frame_dims: frame,
            };
            let mut acc = TiledFrameAccumulator::new(frame, 1, cfg, 8).unwrap();
            acc.push_tile(boxes.clone(), &p).unwrap();
            assert!(
                acc.finalize_normalized().unwrap().is_empty(),
                "expected empty for frame_dims={frame:?}"
            );
        }
    }

    // --- end-to-end: accumulator -> merge -> tracker ----------------------

    /// A whole object in one tile and a contained fragment in an overlapping
    /// tile merge under IOS into one detection and one track; IOU leaves two
    /// detections and two tracks.
    #[cfg(feature = "tracker")]
    #[test]
    fn e2e_ios_one_track_iou_two_tracks() {
        use edgefirst_tracker::{ByteTrackBuilder, Tracker};

        // Two tiles of a 2-tile frame, each lifted via a whole-frame
        // placement: tile 0 yields the full object, tile 1 a contained
        // fragment.
        let p0 = TilePlacement {
            index: 0,
            count: 2,
            origin: (0.0, 0.0),
            crop_size: (640.0, 640.0),
            content_region: None,
            frame_dims: (640.0, 640.0),
        };
        let p1 = TilePlacement { index: 1, ..p0 };
        let full = det(
            [100.0 / 640.0, 100.0 / 640.0, 400.0 / 640.0, 300.0 / 640.0],
            0.9,
            0,
        );
        let frag = det(
            [350.0 / 640.0, 100.0 / 640.0, 400.0 / 640.0, 300.0 / 640.0],
            0.7,
            0,
        );

        let run = |metric: MatchMetric| -> (usize, usize) {
            let cfg = MergeConfig {
                metric,
                threshold: 0.5,
                ..Default::default()
            };
            let mut acc = TiledFrameAccumulator::new((640.0, 640.0), 2, cfg, 4).unwrap();
            acc.push_tile(vec![full], &p0).unwrap();
            acc.push_tile(vec![frag], &p1).unwrap();
            let merged = acc.finalize_normalized().unwrap();
            let mut tracker = ByteTrackBuilder::new().build::<DetectBox>();
            tracker.update(&merged, 1_000).unwrap();
            (merged.len(), tracker.get_active_tracks().unwrap().len())
        };

        let (ios_merged, ios_tracks) = run(MatchMetric::Ios);
        assert_eq!(ios_merged, 1, "IOS should merge the fragment");
        assert_eq!(ios_tracks, 1, "merged detection yields one track");

        let (iou_merged, iou_tracks) = run(MatchMetric::Iou);
        assert_eq!(iou_merged, 2, "IOU should leave the fragment separate");
        assert_eq!(iou_tracks, 2, "two detections yield two tracks");
    }
}
