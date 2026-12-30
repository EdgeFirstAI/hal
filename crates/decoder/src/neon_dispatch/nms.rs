// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Greedy NMS on the NEON tiers: `prim::neon_nms` over the boxes gathered into padded
//! coordinate arrays, with the same keep/suppress decisions as the scalar loops in `float.rs`
//! and `byte.rs`.

use super::Isa;
use crate::alloc;
use crate::{BoundingBox, DecoderResult};
use std::cmp::Reverse;

/// Boxes below which NMS runs the scalar loop on every tier.
pub(crate) const NMS_MIN_BOXES: usize = 16;

/// Boxes below which the public NMS functions run the scalar loop without resolving the tier.
pub(crate) const NMS_LOOKUP_MIN_BOXES: usize = 20;

/// The tier a public NMS over `n` boxes runs: [`Isa::current_or_scalar`], or the scalar code
/// below [`NMS_LOOKUP_MIN_BOXES`].
pub(crate) fn nms_isa(n: usize) -> Isa {
    if n < NMS_LOOKUP_MIN_BOXES {
        Isa::SCALAR
    } else {
        Isa::current_or_scalar()
    }
}

/// Boxes up to which NMS sorts in place and tests every pair in one f32 pass over stack arrays.
const SMALL_NMS_BOXES: usize = 64;

/// Boxes from which the score sort runs on the rayon pool.
const PAR_SORT_MIN_BOXES: usize = 1 << 14;

/// Sort `boxes` by descending `score` in IEEE total order, equal scores keeping their order.
/// `boxes` is unchanged on error.
pub(crate) fn sort_by_score_desc<T>(
    boxes: &mut [T],
    score: impl Fn(&T) -> f32,
) -> DecoderResult<()> {
    let n = boxes.len();
    if n < 2 {
        return Ok(());
    }
    if n <= SMALL_NMS_BOXES {
        boxes.sort_by(|a, b| score(b).total_cmp(&score(a)));
        return Ok(());
    }
    if u32::try_from(n).is_err() {
        return Err(alloc::OVERFLOW);
    }
    // Keys: descending score in the high half, the position in the low half.
    let mut keys: Vec<u64> = alloc::try_collect(boxes.iter().enumerate().map(|(k, b)| {
        let bits = score(b).to_bits();
        let ascending = if bits >> 31 == 0 {
            bits | 0x8000_0000
        } else {
            !bits
        };
        (u64::from(!ascending) << 32) | k as u64
    }))?;
    permute_by_sorted_keys(boxes, &mut keys, |&key| (key & 0xFFFF_FFFF) as u32)
}

/// Score values a counting sort of integer scores spans at most.
const COUNTING_SORT_MAX_SCORES: usize = 1 << 16;

/// Sort `boxes` by descending integer `score`, equal scores keeping their order.
/// `boxes` is unchanged on error.
pub(crate) fn sort_by_int_score_desc<T, S: num_traits::PrimInt + Send>(
    boxes: &mut [T],
    score: impl Fn(&T) -> S,
) -> DecoderResult<()> {
    let n = boxes.len();
    if n < 2 {
        return Ok(());
    }
    if n <= SMALL_NMS_BOXES {
        boxes.sort_by_key(|b| Reverse(score(b)));
        return Ok(());
    }
    if u32::try_from(n).is_err() {
        return Err(alloc::OVERFLOW);
    }
    if let Some(mut order) = counting_order_desc(boxes, &score)? {
        permute(boxes, &mut order);
        return Ok(());
    }
    let mut keys: Vec<(Reverse<S>, u32)> = alloc::try_collect(
        boxes
            .iter()
            .enumerate()
            .map(|(k, b)| (Reverse(score(b)), k as u32)),
    )?;
    permute_by_sorted_keys(boxes, &mut keys, |key| key.1)
}

/// The index in `boxes` of each box in descending `score` order, equal scores in index order, by
/// a counting sort; `None` when the scores span more than [`COUNTING_SORT_MAX_SCORES`] values or
/// more than four per box.
fn counting_order_desc<T, S: num_traits::PrimInt>(
    boxes: &[T],
    score: impl Fn(&T) -> S,
) -> DecoderResult<Option<Vec<u32>>> {
    let n = boxes.len();
    let Some(first) = boxes.first().map(&score) else {
        return Ok(None);
    };
    let (lo, hi) = boxes.iter().fold((first, first), |(lo, hi), b| {
        let s = score(b);
        (lo.min(s), hi.max(s))
    });
    let (Some(lo), Some(hi)) = (lo.to_i64(), hi.to_i64()) else {
        return Ok(None);
    };
    let span = hi.checked_sub(lo).and_then(|d| usize::try_from(d).ok());
    let Some(span) = span.filter(|&span| span < COUNTING_SORT_MAX_SCORES && span / 4 <= n) else {
        return Ok(None);
    };
    let rank = |b: &T| {
        let below = score(b).to_i64().map_or(0, |s| hi.wrapping_sub(s));
        usize::try_from(below).map_or(span, |r| r.min(span))
    };
    let mut next = alloc::try_vec_filled(span + 2, 0u32)?;
    let mut order = alloc::try_vec_filled(n, 0u32)?;
    for b in boxes {
        next[rank(b) + 1] += 1;
    }
    for r in 0..=span {
        next[r + 1] += next[r];
    }
    for (k, b) in boxes.iter().enumerate() {
        let slot = &mut next[rank(b)];
        if let Some(o) = order.get_mut(*slot as usize) {
            *o = k as u32;
        }
        *slot += 1;
    }
    Ok(Some(order))
}

/// Sorts `keys` ascending and reorders `boxes` to match, `position` giving the index in `boxes`
/// each key was made from. `boxes` is unchanged on error.
fn permute_by_sorted_keys<T, K: Ord + Send>(
    boxes: &mut [T],
    keys: &mut [K],
    position: impl Fn(&K) -> u32,
) -> DecoderResult<()> {
    use rayon::slice::ParallelSliceMut;
    let mut order = alloc::try_vec_with_capacity(keys.len())?;
    if keys.len() >= PAR_SORT_MIN_BOXES {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }
    order.extend(keys.iter().map(position));
    permute(boxes, &mut order);
    Ok(())
}

/// Reorders `boxes` so that position `p` holds the box that was at `order[p]`; `order` must be a
/// permutation of the indices of `boxes` and is left as the identity.
fn permute<T>(boxes: &mut [T], order: &mut [u32]) {
    if order.len() != boxes.len() {
        return;
    }
    for start in 0..order.len() {
        let mut at = start;
        loop {
            let from = order[at] as usize;
            order[at] = at as u32;
            if from == start || from >= boxes.len() {
                break;
            }
            boxes.swap(at, from);
            at = from;
        }
    }
}

/// A class-aware NMS groups with a counting sort when its largest label is at most four times
/// the box count plus this.
#[cfg(target_arch = "aarch64")]
const COUNTING_SORT_SPARE_LABELS: usize = 1024;

/// Box indices grouped by label, each group in ascending index order, and the end of each
/// group in that list.
#[cfg(target_arch = "aarch64")]
fn group_by_label<T>(
    boxes: &[T],
    label: impl Fn(&T) -> usize,
) -> DecoderResult<(Vec<u32>, Vec<u32>)> {
    let n = boxes.len();
    let max = boxes.iter().map(&label).max().unwrap_or(0);
    let mut order = alloc::try_vec_filled(n, 0u32)?;
    let mut ends = Vec::new();
    if max <= 4 * n + COUNTING_SORT_SPARE_LABELS {
        let mut next = alloc::try_vec_filled(max + 2, 0u32)?;
        for b in boxes {
            next[label(b) + 1] += 1;
        }
        for l in 0..=max {
            next[l + 1] += next[l];
            if next[l + 1] != next[l] {
                alloc::try_push(&mut ends, next[l + 1])?;
            }
        }
        for (k, b) in boxes.iter().enumerate() {
            let slot = &mut next[label(b)];
            order[*slot as usize] = k as u32;
            *slot += 1;
        }
    } else {
        let mut keyed: Vec<(usize, u32)> =
            alloc::try_collect(boxes.iter().enumerate().map(|(k, b)| (label(b), k as u32)))?;
        keyed.sort_unstable();
        for (k, pair) in keyed.iter().enumerate() {
            order[k] = pair.1;
            if keyed.get(k + 1).is_none_or(|next| next.0 != pair.0) {
                alloc::try_push(&mut ends, k as u32 + 1)?;
            }
        }
    }
    Ok((order, ends))
}

/// The power of two that brings coordinates of magnitude up to `max` into `(32, 64]`; `None` for
/// a zero or non-finite `max`.
#[cfg(target_arch = "aarch64")]
fn f16_coordinate_scale(max: f32) -> Option<f32> {
    if !(max.is_finite() && max >= f32::MIN_POSITIVE) {
        return None;
    }
    let scale = 2f32.powi(6 - max.log2().ceil() as i32);
    (scale.is_finite() && scale > 0.0).then_some(scale)
}

/// How a group's overlap tests run.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct Overlap {
    iou: f32,
    /// Survivors after which a pass stops.
    cap: usize,
    /// The coordinate scale of FP16 tests; `None` for f32 tests.
    f16_scale: Option<f32>,
}

/// The smallest scaled box side the FP16 tests take.
#[cfg(target_arch = "aarch64")]
const F16_MIN_SIDE: f32 = 1.0 / 64.0;

/// Coordinate arrays and flags of one group of boxes, reused from group to group.
#[cfg(target_arch = "aarch64")]
#[derive(Default)]
struct Gathered {
    coords: Vec<f32>,
    flags: Vec<u32>,
    half: Vec<half::f16>,
    half_flags: Vec<u16>,
}

#[cfg(target_arch = "aarch64")]
impl Gathered {
    /// Greedy NMS over the boxes `group` indexes, in that order, updating `dead`, with the
    /// tests `overlap` describes. A group holding a box with a side below [`F16_MIN_SIDE`]
    /// after scaling (or an inverted one) takes the f32 tests.
    fn suppress<T>(
        &mut self,
        boxes: &[T],
        group: impl ExactSizeIterator<Item = usize> + Clone,
        bbox: &impl Fn(&T) -> &BoundingBox,
        dead: &mut [bool],
        overlap: Overlap,
    ) -> DecoderResult<bool> {
        use edgefirst_kernels::prim::neon_convert::narrow_f32_to_f16_neon;
        use edgefirst_kernels::prim::neon_nms::{
            nms_greedy_neon, nms_greedy_neon_fp16, LANES, LANES_FP16,
        };
        let Overlap {
            iou,
            cap,
            f16_scale,
        } = overlap;
        let m = group.len();
        let is_dead = |k: usize, i: usize| k >= m || dead.get(i).copied().unwrap_or(true);
        let mut fp16 = false;
        if let Some(scale) = f16_scale {
            let np = m.next_multiple_of(LANES_FP16);
            self.coords.clear();
            alloc::try_resize(&mut self.coords, alloc::mul(4, np)?, 0.0)?;
            let (cx, rest) = self.coords.split_at_mut(np);
            let (cy, rest) = rest.split_at_mut(np);
            let (w, h) = rest.split_at_mut(np);
            fp16 = true;
            for (k, i) in group.clone().enumerate() {
                let Some(r) = boxes.get(i).map(bbox) else {
                    return Ok(false);
                };
                cx[k] = (r.xmin + r.xmax) * (0.5 * scale);
                cy[k] = (r.ymin + r.ymax) * (0.5 * scale);
                w[k] = (r.xmax - r.xmin) * scale;
                h[k] = (r.ymax - r.ymin) * scale;
                fp16 &= w[k] >= F16_MIN_SIDE && h[k] >= F16_MIN_SIDE;
            }
            if fp16 {
                self.half.clear();
                alloc::try_resize(&mut self.half, alloc::mul(4, np)?, half::f16::ZERO)?;
                let fields = &mut self.half[..];
                self.half_flags.clear();
                alloc::try_resize(&mut self.half_flags, np, !0)?;
                for (k, i) in group.clone().enumerate() {
                    self.half_flags[k] = if is_dead(k, i) { !0 } else { 0 };
                }
                // SAFETY: NEON is part of the aarch64 baseline, and a scale is only given on
                // a CPU with FEAT_FP16.
                let ran = unsafe {
                    narrow_f32_to_f16_neon(&self.coords, fields);
                    let (cx, rest) = fields.split_at_mut(np);
                    let (cy, rest) = rest.split_at_mut(np);
                    let (w, h) = rest.split_at_mut(np);
                    let iou = half::f16::from_f32(iou);
                    nms_greedy_neon_fp16([cx, cy, w, h], iou, cap, &mut self.half_flags)
                };
                if !ran {
                    return Ok(false);
                }
            }
        }
        if !fp16 {
            let np = m.next_multiple_of(LANES);
            self.coords.clear();
            alloc::try_resize(&mut self.coords, alloc::mul(4, np)?, 0.0)?;
            let (xmin, rest) = self.coords.split_at_mut(np);
            let (ymin, rest) = rest.split_at_mut(np);
            let (xmax, ymax) = rest.split_at_mut(np);
            for (k, i) in group.clone().enumerate() {
                let Some(r) = boxes.get(i).map(bbox) else {
                    return Ok(false);
                };
                (xmin[k], ymin[k], xmax[k], ymax[k]) = (r.xmin, r.ymin, r.xmax, r.ymax);
            }
            self.flags.clear();
            alloc::try_resize(&mut self.flags, np, !0)?;
            for (k, i) in group.clone().enumerate() {
                self.flags[k] = if is_dead(k, i) { !0 } else { 0 };
            }
            let coords = [xmin, ymin, xmax, ymax];
            // SAFETY: NEON is part of the aarch64 baseline.
            if !unsafe { nms_greedy_neon(coords, None, iou, cap, false, &mut self.flags) } {
                return Ok(false);
            }
        }
        for (k, i) in group.enumerate() {
            let flagged = if fp16 {
                self.half_flags[k] != 0
            } else {
                self.flags[k] != 0
            };
            if let Some(d) = dead.get_mut(i) {
                *d = flagged;
            }
        }
        Ok(true)
    }
}

/// [`nms_dead`] in one f32 pass over every box, labels compared in the kernel, on stack arrays
/// for at most [`SMALL_NMS_BOXES`] boxes; `flag_rest` flags the boxes after the last survivor too.
/// `None` for a label above `u32::MAX`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn single_pass_dead<T>(
    boxes: &[T],
    bbox: impl Fn(&T) -> &BoundingBox,
    class_aware: bool,
    label: impl Fn(&T) -> usize,
    dead: impl Fn(&T) -> bool,
    iou: f32,
    cap: usize,
    flag_rest: bool,
) -> DecoderResult<Option<Vec<bool>>> {
    use edgefirst_kernels::prim::neon_nms::{nms_greedy_neon, LANES};
    let n = boxes.len();
    let np = n.next_multiple_of(LANES);
    let mut stack_coords = [0f32; 4 * SMALL_NMS_BOXES];
    let mut stack_words = [0u32; 2 * SMALL_NMS_BOXES];
    let (mut heap_coords, mut heap_words);
    let (coords, words) = if np <= SMALL_NMS_BOXES {
        (&mut stack_coords[..4 * np], &mut stack_words[..2 * np])
    } else {
        heap_coords = alloc::try_vec_filled(alloc::mul(4, np)?, 0f32)?;
        heap_words = alloc::try_vec_filled(alloc::mul(2, np)?, 0u32)?;
        (&mut heap_coords[..], &mut heap_words[..])
    };
    let (xmin, rest) = coords.split_at_mut(np);
    let (ymin, rest) = rest.split_at_mut(np);
    let (xmax, ymax) = rest.split_at_mut(np);
    let (flags, labels) = words.split_at_mut(np);
    flags.fill(!0);
    for (k, b) in boxes.iter().enumerate() {
        let r = bbox(b);
        (xmin[k], ymin[k], xmax[k], ymax[k]) = (r.xmin, r.ymin, r.xmax, r.ymax);
        flags[k] = if dead(b) { !0 } else { 0 };
        if class_aware {
            let Ok(l) = u32::try_from(label(b)) else {
                return Ok(None);
            };
            labels[k] = l;
        }
    }
    let labels = class_aware.then_some(labels);
    let coords = [xmin, ymin, xmax, ymax];
    // SAFETY: NEON is part of the aarch64 baseline.
    let ran = unsafe { nms_greedy_neon(coords, labels, iou, cap, flag_rest, flags) };
    if !ran {
        return Ok(None);
    }
    Ok(Some(alloc::try_collect(
        flags.iter().take(n).map(|&f| f != 0),
    )?))
}

/// The suppression flags of a greedy NMS over `boxes`, sorted by descending score, on `isa`.
///
/// Box `k` is flagged when `dead(&boxes[k])` holds (the scalar loops' "already suppressed"
/// score) or an earlier unflagged box overlaps it (`jaccard(b_k, b_i, iou)`, and with its label
/// when `class_aware`), the scan stopping once `cap` boxes have survived and leaving the boxes
/// after the last survivor as `dead` gives them; the caller outputs the first `cap` unflagged
/// boxes that `kept` accepts, and those equal the scalar loop's.
///
/// More than [`SMALL_NMS_BOXES`] boxes that are each dead or kept run class-aware NMS one label
/// at a time (each label's pass stopping at `cap` survivors of its own), and with
/// [`Isa::f16_nms`] and finite coordinates a pass over more than [`SMALL_NMS_BOXES`] boxes runs
/// its overlap tests in FP16 on centres and sizes scaled by a power of two (a pass holding a box
/// too thin for f16 areas takes the f32 tests). Boxes that include a live one the caller does
/// not keep (a NaN score) run the one pass over every box.
///
/// `None` when the caller runs its scalar loop: the scalar tier, fewer than [`NMS_MIN_BOXES`]
/// boxes, or a label above `u32::MAX` in the one pass over every box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nms_dead<T>(
    isa: Isa,
    boxes: &[T],
    bbox: impl Fn(&T) -> &BoundingBox,
    class_aware: bool,
    label: impl Fn(&T) -> usize,
    dead: impl Fn(&T) -> bool,
    kept: impl Fn(&T) -> bool,
    iou: f32,
    cap: usize,
) -> DecoderResult<Option<Vec<bool>>> {
    if isa.is_scalar() || boxes.len() < NMS_MIN_BOXES || u32::try_from(boxes.len()).is_err() {
        return Ok(None);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = boxes.len();
        // A box the caller drops fills a place, so the boxes after the last survivor matter.
        let rest = !boxes.iter().all(|b| dead(b) || kept(b));
        if n <= SMALL_NMS_BOXES || rest {
            return single_pass_dead(boxes, bbox, class_aware, label, dead, iou, cap, rest);
        }
        // The coordinate scale of the FP16 tests, found only when a group is large enough to
        // take them.
        let f16_scale = || {
            let max = boxes.iter().map(&bbox).fold(0f32, |m, r| {
                m.max(r.xmin.abs())
                    .max(r.ymin.abs())
                    .max(r.xmax.abs())
                    .max(r.ymax.abs())
            });
            let finite = boxes.iter().map(&bbox).all(|r| {
                r.xmin.is_finite() && r.ymin.is_finite() && r.xmax.is_finite() && r.ymax.is_finite()
            });
            finite.then(|| f16_coordinate_scale(max)).flatten()
        };
        if !class_aware {
            let overlap = Overlap {
                iou,
                cap,
                f16_scale: isa.f16_nms().then(f16_scale).flatten(),
            };
            if overlap.f16_scale.is_none() {
                // Without an FP16 scale the tests run as the one f32 pass.
                return single_pass_dead(boxes, bbox, false, label, dead, iou, cap, false);
            }
            let mut flags: Vec<bool> = alloc::try_collect(boxes.iter().map(&dead))?;
            let ran = Gathered::default().suppress(boxes, 0..n, &bbox, &mut flags, overlap)?;
            return Ok(ran.then_some(flags));
        }
        let (order, ends) = group_by_label(boxes, label)?;
        let mut largest = 0u32;
        let mut start = 0u32;
        for &end in &ends {
            largest = largest.max(end - start);
            start = end;
        }
        let fp16 = isa.f16_nms() && largest as usize > SMALL_NMS_BOXES;
        let f16_scale = fp16.then(f16_scale).flatten();
        let mut flags: Vec<bool> = alloc::try_collect(boxes.iter().map(&dead))?;
        let mut gathered = Gathered::default();
        let mut start = 0usize;
        for &end in &ends {
            let group = order.get(start..end as usize).unwrap_or(&[]);
            start = end as usize;
            // A group of at most `SMALL_NMS_BOXES` boxes takes the f32 tests.
            let overlap = Overlap {
                iou,
                cap,
                f16_scale: f16_scale.filter(|_| group.len() > SMALL_NMS_BOXES),
            };
            if group.len() >= 2
                && !gathered.suppress(
                    boxes,
                    group.iter().map(|&i| i as usize),
                    &bbox,
                    &mut flags,
                    overlap,
                )?
            {
                return Ok(None);
            }
        }
        Ok(Some(flags))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (boxes, bbox, class_aware, label, dead, kept, iou, cap);
        Ok(None)
    }
}

/// `[jaccard(a, b[k], iou); 4]` as one NEON vector on `isa`; `None` when the caller runs the
/// scalar tests (scalar tier).
pub(crate) fn jaccard4_kernel(
    isa: Isa,
    a: &BoundingBox,
    b: &[BoundingBox; 4],
    iou: f32,
) -> Option<[bool; 4]> {
    #[cfg(test)]
    jaccard4_ran::record(!isa.is_scalar());
    if isa.is_scalar() {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let b = b.map(<[f32; 4]>::from);
        // SAFETY: NEON is part of the aarch64 baseline.
        Some(unsafe { edgefirst_kernels::prim::neon_nms::jaccard4_neon((*a).into(), &b, iou) })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (a, b, iou);
        None
    }
}

/// Whether the calling thread's last [`jaccard4_kernel`] call ran on a NEON tier.
#[cfg(test)]
pub(crate) mod jaccard4_ran {
    use std::cell::Cell;

    thread_local! {
        static RAN: Cell<Option<bool>> = const { Cell::new(None) };
    }

    pub(super) fn record(neon: bool) {
        RAN.with(|r| r.set(Some(neon)));
    }

    /// The last call's tier since the previous `take`, `Some(true)` for NEON.
    pub(crate) fn take() -> Option<bool> {
        RAN.with(Cell::take)
    }
}

/// The boxes of `boxes` not flagged in `dead` that `keep` accepts, in order, at most `cap`.
pub(crate) fn keep_unflagged<T>(
    mut boxes: Vec<T>,
    dead: Vec<bool>,
    keep: impl Fn(&T) -> bool,
    cap: usize,
) -> Vec<T> {
    let mut dead = dead.into_iter();
    let mut taken = 0;
    boxes.retain(|b| {
        let alive = dead.next().is_some_and(|d| !d) && taken < cap && keep(b);
        taken += usize::from(alive);
        alive
    });
    boxes
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
