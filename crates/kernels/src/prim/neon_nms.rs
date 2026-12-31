// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! NEON greedy non-maximum suppression over boxes sorted by descending score.
//!
//! Boxes are a structure of arrays (`xmin`, `ymin`, `xmax`, `ymax`, optional labels) padded to a
//! multiple of four, with a suppression flag per box. Each overlap test is the decoder's scalar
//! `float::jaccard(b_j, b_i, iou)` lane for lane: `FMAXNM`/`FMINNM` (what `f32::max`/`f32::min`
//! compile to), `inter = max(right − left, 0) · max(bottom − top, 0)`,
//! `union = (area_j + area_i) − inter`, overlap when `inter > iou · union`, every step rounded
//! and none fused, so each decision equals the scalar one on every input, NaN, infinite and
//! zero-area boxes included. [`nms_greedy_neon`] and [`jaccard4_neon`] use only ARMv8.0 Advanced
//! SIMD instructions; [`nms_greedy_neon_fp16`] runs the test in FP16 on centre and size, eight
//! boxes per vector.

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*; // NOSONAR

use half::f16;

use super::fp16_asm::{
    fabd_f16x8, fadd_f16x8, fcmgt_f16x8, fmax_f16x8, fmin_f16x8, fmul_f16x8, fsub_f16x8,
};

/// Boxes per vector.
pub const LANES: usize = 4;

/// Boxes per vector of the FP16 kernel.
pub const LANES_FP16: usize = 8;

/// Lanes below `k` in a block, for the block holding the last kept boxes.
const BELOW_LANE: [[u32; 4]; 4] = [[0, 0, 0, 0], [!0, 0, 0, 0], [!0, !0, 0, 0], [!0, !0, !0, 0]];

/// The reference box `i`, broadcast.
struct Reference {
    xmin: float32x4_t,
    ymin: float32x4_t,
    xmax: float32x4_t,
    ymax: float32x4_t,
    area: float32x4_t,
    iou: float32x4_t,
}

impl Reference {
    #[inline(always)]
    fn new(b: [f32; 4], iou: f32) -> Self {
        let [xmin, ymin, xmax, ymax] = b;
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            Self {
                xmin: vdupq_n_f32(xmin),
                ymin: vdupq_n_f32(ymin),
                xmax: vdupq_n_f32(xmax),
                ymax: vdupq_n_f32(ymax),
                area: vdupq_n_f32((xmax - xmin) * (ymax - ymin)),
                iou: vdupq_n_f32(iou),
            }
        }
    }

    /// Lanes where `jaccard(b, self, iou)` holds for the four boxes `b`.
    #[inline(always)]
    fn overlaps(&self, b: [float32x4_t; 4]) -> uint32x4_t {
        let [xmin, ymin, xmax, ymax] = b;
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let left = vmaxnmq_f32(xmin, self.xmin);
            let top = vmaxnmq_f32(ymin, self.ymin);
            let right = vminnmq_f32(xmax, self.xmax);
            let bottom = vminnmq_f32(ymax, self.ymax);
            let inter = vmulq_f32(
                vmaxnmq_f32(vsubq_f32(right, left), zero),
                vmaxnmq_f32(vsubq_f32(bottom, top), zero),
            );
            let area = vmulq_f32(vsubq_f32(xmax, xmin), vsubq_f32(ymax, ymin));
            let union = vsubq_f32(vaddq_f32(area, self.area), inter);
            vcgtq_f32(inter, vmulq_f32(self.iou, union))
        }
    }

    /// [`Self::overlaps`] for four vectors of boxes, one operation at a time across them.
    #[inline(always)]
    fn overlaps4(&self, b: [[float32x4_t; 4]; 4]) -> [uint32x4_t; 4] {
        const K: [usize; 4] = [0, 1, 2, 3];
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let left = b.map(|[xmin, ..]| vmaxnmq_f32(xmin, self.xmin));
            let right = b.map(|[_, _, xmax, _]| vminnmq_f32(xmax, self.xmax));
            let top = b.map(|[_, ymin, ..]| vmaxnmq_f32(ymin, self.ymin));
            let bottom = b.map(|[.., ymax]| vminnmq_f32(ymax, self.ymax));
            let w = K.map(|k| vsubq_f32(right[k], left[k]));
            let h = K.map(|k| vsubq_f32(bottom[k], top[k]));
            let bw = b.map(|[xmin, _, xmax, _]| vsubq_f32(xmax, xmin));
            let bh = b.map(|[_, ymin, _, ymax]| vsubq_f32(ymax, ymin));
            let w = w.map(|v| vmaxnmq_f32(v, zero));
            let h = h.map(|v| vmaxnmq_f32(v, zero));
            let area = K.map(|k| vmulq_f32(bw[k], bh[k]));
            let inter = K.map(|k| vmulq_f32(w[k], h[k]));
            let sum = area.map(|a| vaddq_f32(a, self.area));
            let union = K.map(|k| vsubq_f32(sum[k], inter[k]));
            let bound = union.map(|u| vmulq_f32(self.iou, u));
            K.map(|k| vcgtq_f32(inter[k], bound[k]))
        }
    }
}

/// Greedy NMS: in index order, each box not flagged in `dead` is flagged when it overlaps a box
/// kept before it (`jaccard(b_j, b_i, iou)`, and only a box with its label when `labels` is
/// given) and kept otherwise, until `cap` boxes are kept (one box for a `cap` of zero). The
/// boxes after the last one kept keep their flags, or with `rest` are flagged when they overlap
/// a kept box. On return `dead[j] != 0` marks the boxes flagged before the call and those
/// suppressed.
///
/// The four coordinate slices, `labels` and `dead` must share one length, a multiple of
/// [`LANES`]; padding boxes must be flagged dead. The coordinates and labels are overwritten.
/// Returns `false` and writes nothing for other lengths.
///
/// # Safety
/// The CPU must support NEON (every aarch64 CPU does).
#[target_feature(enable = "neon")]
pub unsafe fn nms_greedy_neon(
    coords: [&mut [f32]; 4],
    labels: Option<&mut [u32]>,
    iou: f32,
    cap: usize,
    rest: bool,
    dead: &mut [u32],
) -> bool {
    let n = dead.len();
    if !n.is_multiple_of(LANES)
        || coords.iter().any(|c| c.len() != n)
        || labels.as_ref().is_some_and(|l| l.len() != n)
    {
        return false;
    }
    let [xmin, ymin, xmax, ymax] = coords.map(<[f32]>::as_mut_ptr);
    let labels = labels.map(<[u32]>::as_mut_ptr);
    let d = dead.as_mut_ptr();
    // The kept boxes are packed at the front of the coordinate arrays.
    let mut kept = 0usize;
    let mut full = false;
    // SAFETY: `j < n` and `kept <= j`; every block `k..k + 4` read starts below `kept`, a
    // multiple of four, so it ends at or below `n`.
    unsafe {
        for j in 0..n {
            if *d.add(j) != 0 {
                continue;
            }
            let b = [*xmin.add(j), *ymin.add(j), *xmax.add(j), *ymax.add(j)];
            let label = labels.map(|l| *l.add(j));
            let r = Reference::new(b, iou);
            let load = |k: usize| {
                [
                    vld1q_f32(xmin.add(k)),
                    vld1q_f32(ymin.add(k)),
                    vld1q_f32(xmax.add(k)),
                    vld1q_f32(ymax.add(k)),
                ]
            };
            let same = label.map(|l| vdupq_n_u32(l));
            let hit = |k: usize| match (labels, same) {
                (Some(l), Some(same)) => {
                    vandq_u32(r.overlaps(load(k)), vceqq_u32(vld1q_u32(l.add(k)), same))
                }
                _ => r.overlaps(load(k)),
            };
            let mut suppressed = false;
            let mut k = 0;
            while k + 4 * LANES <= kept {
                let o = [k, k + LANES, k + 2 * LANES, k + 3 * LANES];
                let mut m = r.overlaps4(o.map(load));
                if let (Some(l), Some(same)) = (labels, same) {
                    for (m, k) in m.iter_mut().zip(o) {
                        *m = vandq_u32(*m, vceqq_u32(vld1q_u32(l.add(k)), same));
                    }
                }
                let any = vorrq_u32(vorrq_u32(m[0], m[1]), vorrq_u32(m[2], m[3]));
                if vmaxvq_u32(any) != 0 {
                    suppressed = true;
                    break;
                }
                k += 4 * LANES;
            }
            while !suppressed && k + LANES <= kept {
                suppressed = vmaxvq_u32(hit(k)) != 0;
                k += LANES;
            }
            if !suppressed && k < kept {
                let below = vld1q_u32(BELOW_LANE[kept - k].as_ptr());
                suppressed = vmaxvq_u32(vandq_u32(hit(k), below)) != 0;
            }
            if suppressed {
                *d.add(j) = !0;
                continue;
            }
            if full {
                continue;
            }
            *xmin.add(kept) = b[0];
            *ymin.add(kept) = b[1];
            *xmax.add(kept) = b[2];
            *ymax.add(kept) = b[3];
            if let (Some(l), Some(label)) = (labels, label) {
                *l.add(kept) = label;
            }
            kept += 1;
            if kept >= cap {
                if !rest {
                    break;
                }
                full = true;
            }
        }
    }
    true
}

/// Lanes below `k` in a block of eight.
const BELOW_LANE_FP16: [[u16; 8]; 8] = {
    let mut t = [[0u16; 8]; 8];
    let mut k = 0;
    while k < 8 {
        let mut lane = 0;
        while lane < k {
            t[k][lane] = !0;
            lane += 1;
        }
        k += 1;
    }
    t
};

/// `p` as eight f16 lanes.
///
/// # Safety
/// `p` must point at eight readable `f16`.
#[inline(always)]
unsafe fn load_f16x8(p: *const f16) -> uint16x8_t {
    // SAFETY: the caller guarantees eight readable values; `f16` is a transparent `u16`.
    unsafe { vld1q_u16(p.cast::<u16>()) }
}

/// Greedy NMS with every overlap test in FP16, eight boxes per vector, over boxes given as
/// `[cx, cy, w, h]` (centre and size): in index order, each box not flagged in `dead` is flagged
/// when `inter > iou · (area_j + area_i − inter)` holds against a box kept before it and kept
/// otherwise, stopping once `cap` boxes are kept (after the first kept box for a `cap` of
/// zero). On return `dead[j] != 0` marks the boxes flagged before the call and, up to the last
/// box kept, those suppressed; later boxes keep their flags.
///
/// The overlap along an axis is `max(min(w_j/2 + w_i/2 − |c_j − c_i|, w_j, w_i), 0)`. Each step
/// is rounded to f16: a pair within about 2⁻⁹ of the threshold may be decided differently than
/// [`nms_greedy_neon`] decides it. Sizes must be at a scale where areas and their sums stay
/// finite and normal in f16; a box with a NaN field never suppresses and is never suppressed.
///
/// The box slices and `dead` must share one length, a multiple of [`LANES_FP16`]; padding boxes
/// must be flagged dead. The boxes are overwritten. Returns `false` and writes nothing for
/// other lengths.
///
/// # Safety
/// The CPU must support FEAT_FP16.
#[target_feature(enable = "neon")]
pub unsafe fn nms_greedy_neon_fp16(
    boxes: [&mut [f16]; 4],
    iou: f16,
    cap: usize,
    dead: &mut [u16],
) -> bool {
    const L: usize = LANES_FP16;
    let n = dead.len();
    if !n.is_multiple_of(L) || boxes.iter().any(|c| c.len() != n) {
        return false;
    }
    let [cx, cy, w, h] = boxes.map(<[f16]>::as_mut_ptr);
    let d = dead.as_mut_ptr();
    // The kept boxes are packed at the front of the box arrays.
    let mut kept = 0usize;
    // SAFETY: `j < n` and `kept <= j`; every block `k..k + 8` read starts below `kept`, a
    // multiple of eight, so it ends at or below `n`; the caller guarantees FEAT_FP16.
    unsafe {
        let half = vdupq_n_u16(f16::from_f32_const(0.5).to_bits());
        let zero = vdupq_n_u16(0);
        let viou = vdupq_n_u16(iou.to_bits());
        for j in 0..n {
            if *d.add(j) != 0 {
                continue;
            }
            let b = [*cx.add(j), *cy.add(j), *w.add(j), *h.add(j)];
            let [rcx, rcy, rw, rh] = b.map(|v| vdupq_n_u16(v.to_bits()));
            let (rex, rey) = (fmul_f16x8(rw, half), fmul_f16x8(rh, half));
            let rarea = fmul_f16x8(rw, rh);
            // Four blocks advance one operation at a time.
            let hit4 = |k: usize| {
                let o = [k, k + L, k + 2 * L, k + 3 * L];
                let i = [0, 1, 2, 3];
                let bw = o.map(|k| load_f16x8(w.add(k)));
                let bh = o.map(|k| load_f16x8(h.add(k)));
                let dx = o.map(|k| fabd_f16x8(load_f16x8(cx.add(k)), rcx));
                let dy = o.map(|k| fabd_f16x8(load_f16x8(cy.add(k)), rcy));
                let ex = bw.map(|v| fmul_f16x8(v, half));
                let ey = bh.map(|v| fmul_f16x8(v, half));
                let sx = ex.map(|v| fadd_f16x8(v, rex));
                let sy = ey.map(|v| fadd_f16x8(v, rey));
                let px = i.map(|i| fsub_f16x8(sx[i], dx[i]));
                let py = i.map(|i| fsub_f16x8(sy[i], dy[i]));
                let px = i.map(|i| fmin_f16x8(px[i], bw[i]));
                let py = i.map(|i| fmin_f16x8(py[i], bh[i]));
                let px = px.map(|v| fmin_f16x8(v, rw));
                let py = py.map(|v| fmin_f16x8(v, rh));
                let px = px.map(|v| fmax_f16x8(v, zero));
                let py = py.map(|v| fmax_f16x8(v, zero));
                let area = i.map(|i| fmul_f16x8(bw[i], bh[i]));
                let sum = area.map(|v| fadd_f16x8(v, rarea));
                let inter = i.map(|i| fmul_f16x8(px[i], py[i]));
                let union = i.map(|i| fsub_f16x8(sum[i], inter[i]));
                let bound = union.map(|u| fmul_f16x8(viou, u));
                i.map(|i| fcmgt_f16x8(inter[i], bound[i]))
            };
            let hit = |k: usize| {
                let (bw, bh) = (load_f16x8(w.add(k)), load_f16x8(h.add(k)));
                let px = fsub_f16x8(
                    fadd_f16x8(fmul_f16x8(bw, half), rex),
                    fabd_f16x8(load_f16x8(cx.add(k)), rcx),
                );
                let py = fsub_f16x8(
                    fadd_f16x8(fmul_f16x8(bh, half), rey),
                    fabd_f16x8(load_f16x8(cy.add(k)), rcy),
                );
                let px = fmin_f16x8(fmin_f16x8(px, bw), rw);
                let py = fmin_f16x8(fmin_f16x8(py, bh), rh);
                let inter = fmul_f16x8(fmax_f16x8(px, zero), fmax_f16x8(py, zero));
                let union = fsub_f16x8(fadd_f16x8(fmul_f16x8(bw, bh), rarea), inter);
                fcmgt_f16x8(inter, fmul_f16x8(viou, union))
            };
            let mut suppressed = false;
            let mut k = 0;
            while k + 4 * L <= kept {
                let m = hit4(k);
                let any = vorrq_u16(vorrq_u16(m[0], m[1]), vorrq_u16(m[2], m[3]));
                if vmaxvq_u16(any) != 0 {
                    suppressed = true;
                    break;
                }
                k += 4 * L;
            }
            while !suppressed && k + L <= kept {
                suppressed = vmaxvq_u16(hit(k)) != 0;
                k += L;
            }
            if !suppressed && k < kept {
                let below = vld1q_u16(BELOW_LANE_FP16[kept - k].as_ptr());
                suppressed = vmaxvq_u16(vandq_u16(hit(k), below)) != 0;
            }
            if suppressed {
                *d.add(j) = !0;
                continue;
            }
            *cx.add(kept) = b[0];
            *cy.add(kept) = b[1];
            *w.add(kept) = b[2];
            *h.add(kept) = b[3];
            kept += 1;
            if kept >= cap {
                break;
            }
        }
    }
    true
}

/// `[jaccard(a, b[k], iou); 4]` for four boxes `[xmin, ymin, xmax, ymax]`, equal to the scalar
/// test on every input (`jaccard` is symmetric in its boxes).
///
/// # Safety
/// The CPU must support NEON (every aarch64 CPU does).
#[inline]
#[target_feature(enable = "neon")]
pub unsafe fn jaccard4_neon(a: [f32; 4], b: &[[f32; 4]; 4], iou: f32) -> [bool; 4] {
    // `LD4` de-interleaves the four boxes into coordinate vectors.
    // SAFETY: `b` holds 16 contiguous f32.
    let v = unsafe { vld4q_f32(b.as_ptr().cast::<f32>()) };
    let m = Reference::new(a, iou).overlaps([v.0, v.1, v.2, v.3]);
    let mut out = [0u32; 4];
    // SAFETY: `out` holds four u32.
    unsafe { vst1q_u32(out.as_mut_ptr(), m) };
    out.map(|x| x != 0)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
