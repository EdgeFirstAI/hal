// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Tiled inference: merging detections from many tiles back into one frame.
//!
//! The tiling entry points that take an `ImageProcessor` (planning a grid,
//! allocating a tile batch, blitting into it) are in `libedgefirst-image`.

use std::ffi::c_int;

use edgefirst_decoder::tiling::{
    lift_tile_boxes, merge_tiled_detections, MatchMetric, MergeConfig, MergeMode,
    TiledFrameAccumulator,
};
use edgefirst_decoder_abi::{EfMergeConfig, EfTilePlacement, TilePlacement};
use edgefirst_tensor::alloc::try_collect;
use edgefirst_tensor::{BoundingBox, DetectBox};

use crate::decode::{tf, EfDetectBox, EfDetectBoxList};
use crate::last_error::{fail, invalid, shield_ptr, shield_status, shield_value, shield_void};

fn merge_config_from(c: &EfMergeConfig, what: &str) -> Result<MergeConfig, c_int> {
    let metric = MatchMetric::from_code(c.metric)
        .ok_or_else(|| invalid(&format!("{what}: unknown match metric {}", c.metric)))?;
    let mode = MergeMode::from_code(c.mode)
        .ok_or_else(|| invalid(&format!("{what}: unknown merge mode {}", c.mode)))?;
    Ok(MergeConfig {
        metric,
        threshold: c.threshold,
        class_agnostic: c.class_agnostic != 0,
        max_det: c.max_det,
        score_threshold: c.score_threshold,
        mode,
    })
}

fn to_rust(b: &EfDetectBox) -> DetectBox {
    DetectBox {
        bbox: BoundingBox {
            xmin: b.xmin,
            ymin: b.ymin,
            xmax: b.xmax,
            ymax: b.ymax,
        },
        score: b.score,
        label: b.label as usize,
    }
}

fn to_c(d: &DetectBox) -> EfDetectBox {
    EfDetectBox {
        xmin: d.bbox.xmin,
        ymin: d.bbox.ymin,
        xmax: d.bbox.xmax,
        ymax: d.bbox.ymax,
        score: d.score,
        label: d.label as u32,
    }
}

/// Copy `count` caller boxes, allocating fallibly.
///
/// # Safety
/// `boxes` must point to `count` elements when `count` is not 0.
unsafe fn copy_boxes(
    boxes: *const EfDetectBox,
    count: usize,
    what: &'static str,
) -> Result<Vec<DetectBox>, c_int> {
    if count == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: the caller's contract.
    let src = unsafe { std::slice::from_raw_parts(boxes, count) };
    try_collect(src.iter().map(to_rust)).map_err(tf(what))
}

/// The C layout of `boxes`, in a new list.
fn list_of(boxes: &[DetectBox], what: &'static str) -> Result<*mut EfDetectBoxList, c_int> {
    Ok(crate::decode::box_list_from(
        try_collect(boxes.iter().map(to_c)).map_err(tf(what))?,
    ))
}

/// Fill `out` with the library's default merge configuration.
///
/// The default `mode` is `0` (keep-best): the highest-scoring box of each
/// matched group is kept and the boxes it matched are dropped. Set `mode = 1`
/// for the enclosing-union merge.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` `out`.
///
/// # Safety
/// `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn ef_merge_config_default(out: *mut EfMergeConfig) -> c_int {
    unsafe {
        shield_status(|| {
            if out.is_null() {
                return Err(invalid("ef_merge_config_default: null output"));
            }
            let d = MergeConfig::default();
            *out = EfMergeConfig {
                metric: d.metric.code(),
                threshold: d.threshold,
                class_agnostic: i32::from(d.class_agnostic),
                max_det: d.max_det,
                score_threshold: d.score_threshold,
                mode: d.mode.code(),
            };
            Ok(())
        })
    }
}

/// Accumulates detections from every tile of one frame.
pub struct EfTiledFrameAccumulator {
    inner: Option<TiledFrameAccumulator>,
}

/// Create an accumulator for a frame of `tiles_total` tiles, merging as
/// `cfg` says, including its `mode`.
///
/// @return the accumulator, or `NULL` with `errno` set: `EINVAL` for a null
///         `cfg`, zero tiles, or a `metric` or `mode` value this library does
///         not know; `ENOMEM` when the accumulator's buffers cannot be
///         allocated, `ef_decoder_last_error_bytes` then holding the size.
///
/// # Safety
/// `cfg` must be valid.
#[no_mangle]
pub unsafe extern "C" fn ef_tiled_frame_accumulator_new(
    frame_width: f32,
    frame_height: f32,
    tiles_total: usize,
    cfg: *const EfMergeConfig,
    est_per_tile: usize,
) -> *mut EfTiledFrameAccumulator {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_tiled_frame_accumulator_new";
            if cfg.is_null() || tiles_total == 0 {
                return Err(invalid(&format!("{WHAT}: null config or zero tiles")));
            }
            let c = merge_config_from(&*cfg, WHAT)?;
            let acc = TiledFrameAccumulator::new(
                (frame_width, frame_height),
                tiles_total,
                c,
                est_per_tile,
            )
            .map_err(|e| fail(WHAT, &e))?;
            Ok(Box::into_raw(Box::new(EfTiledFrameAccumulator {
                inner: Some(acc),
            })))
        })
    }
}

/// Free an accumulator. Freeing `NULL` is a no-op.
///
/// # Safety
/// `a` must be `NULL` or have come from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_tiled_frame_accumulator_free(a: *mut EfTiledFrameAccumulator) {
    unsafe {
        shield_void(|| {
            if !a.is_null() {
                drop(Box::from_raw(a));
            }
        })
    }
}

/// Add one tile's detections.
///
/// Idempotent per tile index. A duplicate index, an out-of-range one, or a
/// placement from a different plan (its `count` disagreeing with this
/// accumulator's tile total) is ignored and its detections dropped.
///
/// Use [`ef_tiled_frame_accumulator_is_complete`] to test for completion.
///
/// @return 1 when the tile was newly accepted, 0 when it was ignored as a
///         duplicate or foreign placement, or -1 with `errno` set: `EINVAL`
///         for a bad argument or after finalize; `ENOMEM` when the
///         detections cannot be stored.
///
/// # Safety
/// `boxes` must point to `count` elements; `placement` must be valid.
#[no_mangle]
pub unsafe extern "C" fn ef_tiled_frame_accumulator_push_tile(
    a: *mut EfTiledFrameAccumulator,
    boxes: *const EfDetectBox,
    count: usize,
    placement: *const EfTilePlacement,
) -> c_int {
    unsafe {
        shield_value(-1, || {
            const WHAT: &str = "ef_tiled_frame_accumulator_push_tile";
            if a.is_null() || placement.is_null() || (boxes.is_null() && count != 0) {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            let Some(acc) = (*a).inner.as_mut() else {
                return Err(invalid(&format!("{WHAT}: the accumulator was finalized")));
            };
            let tile = copy_boxes(boxes, count, WHAT)?;
            let p = TilePlacement::from(&*placement);
            acc.push_tile(tile, &p)
                .map(c_int::from)
                .map_err(|e| fail(WHAT, &e))
        })
    }
}

/// Whether every tile has been seen.
///
/// @return 1 when complete, 0 when not, or -1 with `errno` `EINVAL` for a
///         `NULL` accumulator or one already finalized.
///
/// # Safety
/// `a` must be `NULL` or valid.
#[no_mangle]
pub unsafe extern "C" fn ef_tiled_frame_accumulator_is_complete(
    a: *const EfTiledFrameAccumulator,
) -> c_int {
    unsafe {
        shield_value(-1, || {
            let Some(a) = a.as_ref() else {
                return Err(invalid(
                    "ef_tiled_frame_accumulator_is_complete: null accumulator",
                ));
            };
            match a.inner.as_ref() {
                Some(i) => Ok(c_int::from(i.is_complete())),
                None => Err(invalid(
                    "ef_tiled_frame_accumulator_is_complete: the accumulator was finalized",
                )),
            }
        })
    }
}

/// How many tiles are still outstanding.
///
/// @return the count, or 0 with `errno` `EINVAL` for a `NULL` accumulator or
///         one already finalized. Set `errno` to 0 before the call to tell
///         zero outstanding from a failure.
///
/// # Safety
/// `a` must be `NULL` or valid.
#[no_mangle]
pub unsafe extern "C" fn ef_tiled_frame_accumulator_remaining(
    a: *const EfTiledFrameAccumulator,
) -> usize {
    unsafe {
        shield_value(0, || {
            let Some(a) = a.as_ref() else {
                return Err(invalid(
                    "ef_tiled_frame_accumulator_remaining: null accumulator",
                ));
            };
            match a.inner.as_ref() {
                Some(i) => Ok(i.remaining()),
                None => Err(invalid(
                    "ef_tiled_frame_accumulator_remaining: the accumulator was finalized",
                )),
            }
        })
    }
}

/// Merge every pushed tile into one detection list.
///
/// A successful call consumes the accumulator's contents: a second call
/// fails. A failed call keeps them, so the call may be made again.
///
/// `normalized` non-zero returns frame-normalized coordinates.
///
/// @return a list the caller frees with `ef_detect_box_list_free`, or `NULL`
///         with `errno` set: `EINVAL` for a `NULL` accumulator or one already
///         finalized; `ENOMEM` when the merge cannot allocate; `EIO` on an
///         internal error.
///
/// # Safety
/// `a` must be valid.
#[no_mangle]
pub unsafe extern "C" fn ef_tiled_frame_accumulator_finalize(
    a: *mut EfTiledFrameAccumulator,
    normalized: c_int,
) -> *mut crate::decode::EfDetectBoxList {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_tiled_frame_accumulator_finalize";
            let Some(a) = a.as_mut() else {
                return Err(invalid(&format!("{WHAT}: null accumulator")));
            };
            let Some(acc) = a.inner.as_ref() else {
                return Err(invalid(&format!("{WHAT}: the accumulator was finalized")));
            };
            let merged = if normalized != 0 {
                acc.merge_normalized()
            } else {
                acc.merge()
            };
            let merged = merged.map_err(|e| fail(WHAT, &e))?;
            let list = list_of(&merged, WHAT)?;
            a.inner = None;
            Ok(list)
        })
    }
}

/// Lift a tile's detections into frame coordinates.
///
/// @return a list the caller frees with `ef_detect_box_list_free`, or `NULL`
///         with `errno` set: `EINVAL` for a `NULL` `placement`, or `NULL`
///         `boxes` with a non-zero `count`; `ENOMEM` when an allocation
///         fails.
///
/// # Safety
/// `boxes` must point to `count` elements; `placement` must be valid.
#[no_mangle]
pub unsafe extern "C" fn ef_lift_tile_boxes(
    boxes: *const EfDetectBox,
    count: usize,
    placement: *const EfTilePlacement,
) -> *mut crate::decode::EfDetectBoxList {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_lift_tile_boxes";
            if placement.is_null() || (boxes.is_null() && count != 0) {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            let input = copy_boxes(boxes, count, WHAT)?;
            let p = TilePlacement::from(&*placement);
            list_of(&lift_tile_boxes(input, &p), WHAT)
        })
    }
}

/// Merge overlapping detections that already share one coordinate space,
/// merging as `cfg` says, including its `mode`.
///
/// @return a list the caller frees with `ef_detect_box_list_free`, or `NULL`
///         with `errno` set: `EINVAL` for a null `cfg`, a null `boxes` with a
///         non-zero `count`, or a `metric` or `mode` value this library does
///         not know; `ENOMEM` when an allocation fails.
///
/// # Safety
/// `boxes` must point to `count` elements; `cfg` must be valid.
#[no_mangle]
pub unsafe extern "C" fn ef_merge_tiled_detections(
    boxes: *const EfDetectBox,
    count: usize,
    cfg: *const EfMergeConfig,
) -> *mut EfDetectBoxList {
    unsafe {
        shield_ptr(|| {
            const WHAT: &str = "ef_merge_tiled_detections";
            if cfg.is_null() || (boxes.is_null() && count != 0) {
                return Err(invalid(&format!("{WHAT}: null argument")));
            }
            let c = merge_config_from(&*cfg, WHAT)?;
            let input = copy_boxes(boxes, count, WHAT)?;
            let merged = merge_tiled_detections(input, &c).map_err(|e| fail(WHAT, &e))?;
            list_of(&merged, WHAT)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{ef_detect_box_list_free, ef_detect_box_list_get, ef_detect_box_list_len};
    use crate::last_error::outcome;

    /// The library default, written over a struct whose every field holds
    /// another value.
    fn cfg() -> EfMergeConfig {
        let mut c = EfMergeConfig {
            metric: 0,
            threshold: 0.0,
            class_agnostic: 0,
            max_det: 0,
            score_threshold: 0.0,
            mode: 99,
        };
        unsafe { ef_merge_config_default(&mut c) };
        c
    }

    fn ebox(b: [f32; 4], score: f32, label: u32) -> EfDetectBox {
        EfDetectBox {
            xmin: b[0],
            ymin: b[1],
            xmax: b[2],
            ymax: b[3],
            score,
            label,
        }
    }

    /// Copy the boxes out of a list and free it.
    unsafe fn drain(l: *mut crate::decode::EfDetectBoxList) -> Vec<EfDetectBox> {
        unsafe {
            assert!(!l.is_null(), "merge returned NULL");
            let n = ef_detect_box_list_len(l);
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let mut b = EfDetectBox::default();
                assert_eq!(ef_detect_box_list_get(l, i, &mut b), 0);
                out.push(b);
            }
            ef_detect_box_list_free(l);
            out
        }
    }

    /// A partial-overlap pair: `b` matches `a` at IoS exactly 0.5 and extends
    /// past it.
    fn overlapping_pair() -> [EfDetectBox; 2] {
        [
            ebox([0.0, 0.0, 100.0, 100.0], 0.9, 0),
            ebox([50.0, 0.0, 150.0, 100.0], 0.8, 0),
        ]
    }

    fn placement(index: usize, count: usize) -> EfTilePlacement {
        EfTilePlacement {
            index,
            count,
            origin_x: 0.0,
            origin_y: 0.0,
            crop_width: 1.0,
            crop_height: 1.0,
            has_content_region: 0,
            content_region: [0.0; 4],
            frame_width: 640.0,
            frame_height: 480.0,
        }
    }

    #[test]
    fn the_default_merge_metric_is_intersection_over_smaller() {
        let c = cfg();
        assert_eq!(c.metric, 1, "default must be IoS, not IoU");
    }

    #[test]
    fn the_default_merge_mode_is_keep_best() {
        let c = cfg();
        assert_eq!(c.mode, 0, "default must be keep-best (0), not union (1)");
        assert_eq!(c.metric, 1, "IoS stays the default metric");
        assert_eq!(c.threshold, 0.5);
        assert_eq!(c.max_det, 300);
        assert_eq!(
            outcome(unsafe { ef_merge_config_default(std::ptr::null_mut()) }),
            libc::EINVAL
        );
    }

    #[test]
    fn keep_best_keeps_the_base_box_and_union_encloses_it() {
        unsafe {
            let boxes = overlapping_pair();

            let mut keep = cfg();
            keep.mode = 0;
            let out = drain(ef_merge_tiled_detections(boxes.as_ptr(), 2, &keep));
            assert_eq!(out.len(), 1);
            assert_eq!(
                [out[0].xmin, out[0].ymin, out[0].xmax, out[0].ymax],
                [0.0, 0.0, 100.0, 100.0],
                "keep-best must leave the base box exactly as decoded"
            );
            assert_eq!(out[0].score, 0.9);

            let mut union = cfg();
            union.mode = 1;
            let out = drain(ef_merge_tiled_detections(boxes.as_ptr(), 2, &union));
            assert_eq!(out.len(), 1);
            assert_eq!(
                [out[0].xmin, out[0].ymin, out[0].xmax, out[0].ymax],
                [0.0, 0.0, 150.0, 100.0],
                "union must grow the base box to the group's enclosing union"
            );
            assert_eq!(out[0].score, 0.9);
        }
    }

    #[test]
    fn a_default_config_merges_keep_best_through_both_entry_points() {
        unsafe {
            let boxes = overlapping_pair();
            let c = cfg();
            let out = drain(ef_merge_tiled_detections(boxes.as_ptr(), 2, &c));
            assert_eq!(out.len(), 1);
            assert_eq!(
                [out[0].xmin, out[0].ymin, out[0].xmax, out[0].ymax],
                [0.0, 0.0, 100.0, 100.0]
            );

            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 4);
            assert!(!a.is_null());
            let p = placement(0, 1);
            // Whole-frame placement with a unit crop: boxes lift unchanged.
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, boxes.as_ptr(), 2, &p),
                1
            );
            let out = drain(ef_tiled_frame_accumulator_finalize(a, 0));
            ef_tiled_frame_accumulator_free(a);
            assert_eq!(out.len(), 1);
            assert_eq!(
                [out[0].xmin, out[0].ymin, out[0].xmax, out[0].ymax],
                [0.0, 0.0, 100.0, 100.0]
            );
        }
    }

    #[test]
    fn an_accumulator_honours_an_explicit_union_mode() {
        unsafe {
            let boxes = overlapping_pair();
            let p = placement(0, 1);

            let mut union = cfg();
            union.mode = 1;
            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &union, 4);
            assert!(!a.is_null());
            assert_eq!(ef_tiled_frame_accumulator_remaining(a), 1);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, boxes.as_ptr(), 2, &p),
                1
            );
            assert_eq!(ef_tiled_frame_accumulator_is_complete(a), 1);
            let out = drain(ef_tiled_frame_accumulator_finalize(a, 0));
            ef_tiled_frame_accumulator_free(a);
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].xmax, 150.0, "union mode reaches the accumulator");

            assert!(ef_tiled_frame_accumulator_new(640.0, 480.0, 0, &union, 4).is_null());
            assert!(ef_tiled_frame_accumulator_new(640.0, 480.0, 1, std::ptr::null(), 4).is_null());
        }
    }

    #[test]
    fn a_refused_finalize_keeps_the_tiles_and_a_retry_succeeds() {
        unsafe {
            let c = cfg();
            let n = 8192usize;
            let boxes: Vec<EfDetectBox> = (0..n)
                .map(|i| {
                    let x = (i % 64) as f32 * 10.0;
                    let y = (i / 64) as f32 * 10.0;
                    ebox([x, y, x + 5.0, y + 5.0], 0.5 + i as f32 / (4 * n) as f32, 0)
                })
                .collect();
            let a = ef_tiled_frame_accumulator_new(640.0, 1280.0, 1, &c, n);
            assert!(!a.is_null());
            let p = placement(0, 1);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, boxes.as_ptr(), n, &p),
                1
            );

            let refused = {
                let _armed = crate::test_alloc::fail_from(64 * 1024);
                errno::set_errno(errno::Errno(0));
                ef_tiled_frame_accumulator_finalize(a, 0)
            };
            assert!(refused.is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            assert!(crate::last_error::ef_decoder_last_error_bytes() >= 64 * 1024);
            assert_eq!(
                ef_tiled_frame_accumulator_is_complete(a),
                1,
                "a refused finalize keeps the pushed tiles"
            );

            let out = drain(ef_tiled_frame_accumulator_finalize(a, 0));
            assert_eq!(out.len(), c.max_det);
            errno::set_errno(errno::Errno(0));
            assert!(ef_tiled_frame_accumulator_finalize(a, 0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            ef_tiled_frame_accumulator_free(a);
        }
    }

    #[test]
    fn an_unknown_mode_is_refused() {
        unsafe {
            let mut c = cfg();
            c.mode = 99;
            assert!(ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 1).is_null());
            assert!(ef_merge_tiled_detections(std::ptr::null(), 0, &c).is_null());

            let mut c = cfg();
            c.metric = 99;
            assert!(ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 1).is_null());
            assert!(ef_merge_tiled_detections(std::ptr::null(), 0, &c).is_null());

            let c = cfg();
            assert!(ef_merge_tiled_detections(std::ptr::null(), 0, std::ptr::null()).is_null());
            assert!(ef_merge_tiled_detections(std::ptr::null(), 3, &c).is_null());
            let empty = ef_merge_tiled_detections(std::ptr::null(), 0, &c);
            assert!(!empty.is_null());
            assert_eq!(ef_detect_box_list_len(empty), 0);
            ef_detect_box_list_free(empty);
        }
    }

    #[test]
    fn an_accumulator_reports_progress_and_completes() {
        unsafe {
            let c = cfg();
            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, 2, &c, 4);
            assert!(!a.is_null());
            assert_eq!(ef_tiled_frame_accumulator_remaining(a), 2);
            assert_eq!(ef_tiled_frame_accumulator_is_complete(a), 0);

            let b = [EfDetectBox {
                xmin: 0.1,
                ymin: 0.1,
                xmax: 0.2,
                ymax: 0.2,
                score: 0.9,
                label: 0,
            }];
            let p0 = placement(0, 2);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, b.as_ptr(), 1, &p0),
                1,
                "a first, in-range tile is newly accepted"
            );
            assert_eq!(
                ef_tiled_frame_accumulator_is_complete(a),
                0,
                "one of two tiles is not a complete frame"
            );
            assert_eq!(ef_tiled_frame_accumulator_remaining(a), 1);

            let p1 = placement(1, 2);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, b.as_ptr(), 1, &p1),
                1,
                "the second tile is also newly accepted"
            );
            assert_eq!(ef_tiled_frame_accumulator_is_complete(a), 1);

            let merged = ef_tiled_frame_accumulator_finalize(a, 0);
            assert!(!merged.is_null());
            ef_detect_box_list_free(merged);
            ef_tiled_frame_accumulator_free(a);
        }
    }

    #[test]
    fn a_retried_or_foreign_tile_is_ignored_rather_than_double_counted() {
        unsafe {
            let c = cfg();
            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, 2, &c, 4);
            let p0 = placement(0, 2);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, std::ptr::null(), 0, &p0),
                1
            );
            assert_eq!(ef_tiled_frame_accumulator_remaining(a), 1);

            // Same index again.
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, std::ptr::null(), 0, &p0),
                0,
                "a duplicate index must be ignored"
            );
            assert_eq!(
                ef_tiled_frame_accumulator_remaining(a),
                1,
                "a retry must not advance completion"
            );

            // A placement from a plan with a different tile count.
            let foreign = placement(1, 7);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, std::ptr::null(), 0, &foreign),
                0,
                "a placement from another plan must be rejected"
            );
            assert_eq!(ef_tiled_frame_accumulator_remaining(a), 1);

            // Out of range.
            let oob = placement(5, 2);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, std::ptr::null(), 0, &oob),
                0
            );
            ef_tiled_frame_accumulator_free(a);
        }
    }

    #[test]
    fn finalize_is_destructive_and_says_so() {
        unsafe {
            let c = cfg();
            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 1);
            let p = placement(0, 1);
            ef_tiled_frame_accumulator_push_tile(a, std::ptr::null(), 0, &p);
            let first = ef_tiled_frame_accumulator_finalize(a, 0);
            assert!(!first.is_null());
            ef_detect_box_list_free(first);

            assert!(
                ef_tiled_frame_accumulator_finalize(a, 0).is_null(),
                "a second finalize must fail, not return an empty result"
            );
            let p2 = placement(0, 1);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, std::ptr::null(), 0, &p2),
                -1,
                "pushing after finalize must fail"
            );
            ef_tiled_frame_accumulator_free(a);
        }
    }

    #[test]
    fn an_empty_tile_is_valid_but_a_null_array_with_a_count_is_not() {
        unsafe {
            let c = cfg();
            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 1);
            let p = placement(0, 1);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a, std::ptr::null(), 0, &p),
                1,
                "a tile with no detections is a valid tile"
            );
            let a2 = ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 1);
            assert_eq!(
                ef_tiled_frame_accumulator_push_tile(a2, std::ptr::null(), 5, &p),
                -1
            );
            ef_tiled_frame_accumulator_free(a);
            ef_tiled_frame_accumulator_free(a2);
        }
    }

    #[test]
    fn an_unknown_metric_is_refused() {
        unsafe {
            let mut c = cfg();
            c.metric = 99;
            assert!(ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 1).is_null());
            assert!(ef_merge_tiled_detections(std::ptr::null(), 0, &c).is_null());
        }
    }

    #[test]
    fn lift_and_merge_accept_an_empty_input() {
        unsafe {
            let c = cfg();
            let p = placement(0, 1);
            let lifted = ef_lift_tile_boxes(std::ptr::null(), 0, &p);
            assert!(!lifted.is_null());
            assert_eq!(ef_detect_box_list_len(lifted), 0);
            ef_detect_box_list_free(lifted);

            let merged = ef_merge_tiled_detections(std::ptr::null(), 0, &c);
            assert!(!merged.is_null());
            ef_detect_box_list_free(merged);

            assert!(ef_lift_tile_boxes(std::ptr::null(), 0, std::ptr::null()).is_null());
        }
    }

    #[test]
    fn null_accumulator_arguments_are_errors_not_crashes() {
        unsafe {
            let c = cfg();
            assert!(ef_tiled_frame_accumulator_new(1.0, 1.0, 0, &c, 1).is_null());
            assert!(ef_tiled_frame_accumulator_new(1.0, 1.0, 1, std::ptr::null(), 1).is_null());
            errno::set_errno(errno::Errno(0));
            assert_eq!(ef_tiled_frame_accumulator_remaining(std::ptr::null()), 0);
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert_eq!(
                outcome(ef_tiled_frame_accumulator_is_complete(std::ptr::null())),
                libc::EINVAL
            );
            assert!(ef_tiled_frame_accumulator_finalize(std::ptr::null_mut(), 0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            ef_tiled_frame_accumulator_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn an_accumulator_for_an_impossible_tile_count_is_enomem_with_its_size() {
        unsafe {
            let c = cfg();
            errno::set_errno(errno::Errno(0));
            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, usize::MAX, &c, 1);
            assert!(a.is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            assert_eq!(crate::last_error::ef_decoder_last_error_bytes(), usize::MAX);
            assert!(crate::last_error::last_message().starts_with("ef_tiled_frame_accumulator_new"));

            assert!(ef_tiled_frame_accumulator_new(640.0, 480.0, 0, &c, 1).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert_eq!(crate::last_error::ef_decoder_last_error_bytes(), 0);
        }
    }

    #[test]
    fn a_finalized_accumulator_refuses_further_use() {
        unsafe {
            let c = cfg();
            let a = ef_tiled_frame_accumulator_new(640.0, 480.0, 1, &c, 1);
            assert!(!a.is_null());
            let l = ef_tiled_frame_accumulator_finalize(a, 0);
            assert!(!l.is_null());
            ef_detect_box_list_free(l);
            assert!(ef_tiled_frame_accumulator_finalize(a, 0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            let p = placement(0, 1);
            assert_eq!(
                outcome(ef_tiled_frame_accumulator_push_tile(
                    a,
                    std::ptr::null(),
                    0,
                    &p
                )),
                libc::EINVAL
            );
            ef_tiled_frame_accumulator_free(a);
        }
    }
}
