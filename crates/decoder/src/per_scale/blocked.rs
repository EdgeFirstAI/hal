// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! In-place reads of NC1HWC2 (channel-blocked) per-scale inputs.
//!
//! An NC1HWC2 level tensor `[1, c1, h, w, c2]` holds `c1` blocks of `c2`
//! channels, each block an `[h * w, c2]` array: channels `k * c2 ..
//! (k + 1) * c2` of anchor `a` are the `c2` elements at `(k * h * w + a) * c2`.
//! The functions here copy the logical channels of the anchors being decoded
//! into NHWC rows for the level kernels, and never read a padding channel.

use super::kernels::dispatch::InputView;
use super::outputs::LayoutScratch;
use super::prefilter::prefetch;
use crate::{alloc, DecoderError, DecoderResult};

/// Kept anchors the gather prefetches ahead of the one it copies.
const GATHER_AHEAD: usize = 8;

/// Geometry of one NC1HWC2 level input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Blocked {
    /// Anchors in the level, `h * w`.
    pub(crate) anchors: usize,
    /// Channels per block.
    pub(crate) c2: usize,
}

impl Blocked {
    /// The geometry of an NC1HWC2 input of `shape` holding `len` elements
    /// for `anchors` anchors of `row` logical channels.
    ///
    /// # Errors
    ///
    /// [`DecoderError::InvalidShape`] when `shape` is not `[1, c1, h, w, c2]`
    /// with `h * w == anchors`, `row` is zero or more than `c1 * c2`, or
    /// `len` is not the shape's element count.
    pub(crate) fn new(
        shape: &[usize],
        anchors: usize,
        row: usize,
        len: usize,
        role: &str,
        level: usize,
    ) -> DecoderResult<Self> {
        let bad = || {
            DecoderError::InvalidShape(format!(
                "{role} (level {level}): nc1hwc2 input of shape {shape:?} and {len} elements \
                 does not hold {anchors} anchors of {row} channels"
            ))
        };
        let &[1, c1, h, w, c2] = shape else {
            return Err(bad());
        };
        let slots = c1.checked_mul(c2).ok_or_else(bad)?;
        let total = slots.checked_mul(anchors).ok_or_else(bad)?;
        if c2 == 0 || h.checked_mul(w) != Some(anchors) || row == 0 || row > slots || total != len {
            return Err(bad());
        }
        Ok(Self { anchors, c2 })
    }

    /// Element offset of channel `c` of anchor `a`.
    #[inline(always)]
    pub(crate) fn offset(&self, a: usize, c: usize) -> usize {
        ((c / self.c2) * self.anchors + a) * self.c2 + c % self.c2
    }
}

/// `dst.copy_from_slice(src)`, with fixed-size copies for the block widths
/// NPUs use.
#[inline(always)]
fn copy_lanes<T: Copy>(dst: &mut [T], src: &[T]) {
    macro_rules! fixed {
        ($($n:literal),*) => {
            $(
                if let (Ok(d), Ok(s)) = (<&mut [T; $n]>::try_from(&mut *dst), <&[T; $n]>::try_from(src)) {
                    *d = *s;
                    return;
                }
            )*
        };
    }
    fixed!(16, 8, 4);
    dst.copy_from_slice(src);
}

/// Copy channels `0..row` of anchors `start .. start + n` of `src` into the
/// first `n` NHWC rows of `dst`, one block at a time. `start + n` must not
/// exceed `g.anchors`.
///
/// # Panics
///
/// When `dst` holds fewer than `n * row` elements, and in debug builds when
/// the anchors lie outside `g`.
pub(crate) fn gather_range<T: Copy>(
    src: &[T],
    g: Blocked,
    start: usize,
    n: usize,
    row: usize,
    dst: &mut [T],
) {
    debug_assert!(
        start.checked_add(n).is_some_and(|end| end <= g.anchors),
        "anchors {start}..{start}+{n} outside the {} of the level",
        g.anchors
    );
    let c2 = g.c2;
    let dst = &mut dst[..n * row];
    let mut first = 0;
    while first < row {
        let lanes = c2.min(row - first);
        let base = g.offset(start, first);
        let block = &src[base..base + n * c2];
        for (out, run) in dst.chunks_exact_mut(row).zip(block.chunks_exact(c2)) {
            copy_lanes(&mut out[first..first + lanes], &run[..lanes]);
        }
        first += c2;
    }
}

/// Copy channels `0..row` of each anchor in `anchors` of `src` into
/// successive NHWC rows of `dst`. Every anchor must be below `g.anchors`.
///
/// # Panics
///
/// When `dst` holds fewer than `anchors.len() * row` elements, and in debug
/// builds when an anchor lies outside `g`.
pub(crate) fn gather_anchors<T: Copy>(
    src: &[T],
    g: Blocked,
    anchors: &[u32],
    row: usize,
    dst: &mut [T],
) {
    debug_assert!(
        anchors.iter().all(|&a| (a as usize) < g.anchors),
        "an anchor lies outside the {} of the level",
        g.anchors
    );
    let c2 = g.c2;
    let rows = dst[..anchors.len() * row].chunks_exact_mut(row);
    for (k, (out, &a)) in rows.zip(anchors).enumerate() {
        if let Some(&ahead) = anchors.get(k + GATHER_AHEAD) {
            let mut first = 0;
            while first < row {
                prefetch(src.as_ptr().wrapping_add(g.offset(ahead as usize, first)));
                first += c2;
            }
        }
        let a = a as usize;
        let mut first = 0;
        while first < row {
            let lanes = c2.min(row - first);
            let at = g.offset(a, first);
            copy_lanes(&mut out[first..first + lanes], &src[at..at + lanes]);
            first += c2;
        }
    }
}

/// [`gather_range`] over an [`InputView`] into the matching `scratch`
/// field, returning a view of the `n` rows.
///
/// # Errors
///
/// [`DecoderError::AllocationFailed`] when the scratch cannot grow.
pub(crate) fn gather_range_view<'s>(
    src: &InputView<'_>,
    g: Blocked,
    start: usize,
    n: usize,
    row: usize,
    scratch: &'s mut LayoutScratch,
) -> DecoderResult<InputView<'s>> {
    let len = alloc::mul(n, row)?;
    macro_rules! range {
        ($s:expr, $ensure:ident, $variant:ident) => {{
            let dst = scratch.$ensure(len)?;
            gather_range($s, g, start, n, row, dst);
            InputView::$variant(dst)
        }};
    }
    Ok(match *src {
        InputView::I8(s) => range!(s, ensure_i8, I8),
        InputView::U8(s) => range!(s, ensure_u8, U8),
        InputView::I16(s) => range!(s, ensure_i16, I16),
        InputView::U16(s) => range!(s, ensure_u16, U16),
        InputView::F16(s) => range!(s, ensure_f16, F16),
        InputView::F32(s) => range!(s, ensure_f32, F32),
    })
}

/// [`gather_anchors`] over an [`InputView`] into the matching `scratch`
/// field, returning a view of the packed rows.
///
/// # Errors
///
/// [`DecoderError::AllocationFailed`] when the scratch cannot grow.
pub(crate) fn gather_anchors_view<'s>(
    src: &InputView<'_>,
    g: Blocked,
    anchors: &[u32],
    row: usize,
    scratch: &'s mut LayoutScratch,
) -> DecoderResult<InputView<'s>> {
    let len = alloc::mul(anchors.len(), row)?;
    macro_rules! gather {
        ($s:expr, $ensure:ident, $variant:ident) => {{
            let dst = scratch.$ensure(len)?;
            gather_anchors($s, g, anchors, row, dst);
            InputView::$variant(dst)
        }};
    }
    Ok(match *src {
        InputView::I8(s) => gather!(s, ensure_i8, I8),
        InputView::U8(s) => gather!(s, ensure_u8, U8),
        InputView::I16(s) => gather!(s, ensure_i16, I16),
        InputView::U16(s) => gather!(s, ensure_u16, U16),
        InputView::F16(s) => gather!(s, ensure_f16, F16),
        InputView::F32(s) => gather!(s, ensure_f32, F32),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configs::DimName;
    use crate::schema::Nc1hwc2Geometry;

    /// NC1HWC2 data for `channels` logical channels of an `h x w` level:
    /// logical `(c, a)` holds `value(c, a)` and every padding slot `junk`.
    fn blocked(
        channels: usize,
        c1: usize,
        h: usize,
        w: usize,
        c2: usize,
        junk: i16,
    ) -> (Vec<i16>, Blocked) {
        let hw = h * w;
        let mut v = vec![junk; c1 * hw * c2];
        let g = Blocked::new(&[1, c1, h, w, c2], hw, channels, v.len(), "t", 0).unwrap();
        for c in 0..channels {
            for a in 0..hw {
                v[g.offset(a, c)] = value(c, a);
            }
        }
        (v, g)
    }

    fn value(c: usize, a: usize) -> i16 {
        (c * 131 + a * 7) as i16 % 1000
    }

    /// The geometry's offset is the layout's `(((n * C1 + c / C2) * H + h) * W + w) * C2 + c % C2`.
    #[test]
    fn offset_matches_the_layout_formula() {
        let (c1, h, w, c2) = (6, 3, 5, 16);
        let geometry = Nc1hwc2Geometry::from_dims(
            "t",
            &[1, c1, h, w, c2],
            &[
                (DimName::Batch, 1),
                (DimName::NumClasses, 80),
                (DimName::Height, h),
                (DimName::Width, w),
            ],
        )
        .unwrap();
        let g = Blocked::new(&[1, c1, h, w, c2], h * w, 80, c1 * h * w * c2, "t", 0).unwrap();
        for c in 0..80 {
            for y in 0..h {
                for x in 0..w {
                    let expected = (((c / c2) * h + y) * w + x) * c2 + c % c2;
                    assert_eq!(g.offset(y * w + x, c), expected, "c={c} y={y} x={x}");
                    assert_eq!(geometry.offset(0, c, y, x), expected, "c={c} y={y} x={x}");
                }
            }
        }
        assert_eq!(
            g.offset(h * w - 1, 79),
            4 * h * w * c2 + (h * w - 1) * c2 + 15
        );
    }

    /// Padded channel counts: 80 channels in 6 blocks of 16 (96 slots), 1
    /// channel in 2 blocks of 16 (32 slots), 64 channels in 4 full blocks;
    /// a gather returns the logical channels and no padding.
    #[test]
    fn gathers_skip_padding_channels() {
        for (channels, c1) in [(80, 6), (1, 2), (64, 4), (33, 4)] {
            let (src, g) = blocked(channels, c1, 4, 5, 16, -999);
            let n = 4 * 5;
            let mut range = vec![0i16; n * channels];
            gather_range(&src, g, 0, n, channels, &mut range);
            for a in 0..n {
                for c in 0..channels {
                    assert_eq!(
                        range[a * channels + c],
                        value(c, a),
                        "{channels}: a={a} c={c}"
                    );
                }
            }

            let mut part = vec![0i16; 7 * channels];
            gather_range(&src, g, 9, 7, channels, &mut part);
            assert_eq!(part, range[9 * channels..16 * channels], "{channels}");

            let anchors = [19u32, 0, 3, 3, 12, 1, 18, 4, 5, 6, 7, 8, 9, 10];
            let mut packed = vec![0i16; anchors.len() * channels];
            gather_anchors(&src, g, &anchors, channels, &mut packed);
            for (k, &a) in anchors.iter().enumerate() {
                let a = a as usize;
                assert_eq!(
                    packed[k * channels..(k + 1) * channels],
                    range[a * channels..(a + 1) * channels],
                    "{channels}: anchor {a}"
                );
            }
            assert!(!range.contains(&-999), "{channels}");
        }
    }

    /// Block widths other than 16 read the same channels.
    #[test]
    fn gathers_follow_the_block_width() {
        for c2 in [8, 4, 3] {
            let channels: usize = 20;
            let c1 = channels.div_ceil(c2);
            let (src, g) = blocked(channels, c1, 2, 3, c2, -1);
            let mut rows = vec![0i16; 6 * channels];
            gather_range(&src, g, 0, 6, channels, &mut rows);
            for a in 0..6 {
                for c in 0..channels {
                    assert_eq!(rows[a * channels + c], value(c, a), "c2={c2}");
                }
            }
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "outside")]
    fn a_range_past_the_level_panics_in_debug_builds() {
        let g = Blocked::new(&[1, 2, 2, 2, 16], 4, 20, 2 * 4 * 16, "t", 0).unwrap();
        let src = vec![0u8; 2 * 4 * 16];
        let mut dst = vec![0u8; 2 * 20];
        gather_range(&src, g, 3, 2, 20, &mut dst);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "outside")]
    fn an_anchor_past_the_level_panics_in_debug_builds() {
        let g = Blocked::new(&[1, 2, 2, 2, 16], 4, 20, 2 * 4 * 16, "t", 0).unwrap();
        let src = vec![0u8; 2 * 4 * 16];
        let mut dst = vec![0u8; 20];
        gather_anchors(&src, g, &[4], 20, &mut dst);
    }

    #[test]
    fn geometry_is_checked_against_the_tensor() {
        let ok = Blocked::new(&[1, 6, 4, 5, 16], 20, 80, 6 * 20 * 16, "scores", 0);
        assert!(ok.is_ok());
        for (shape, anchors, row, len) in [
            (&[1, 6, 4, 5, 16][..], 20, 97, 6 * 20 * 16),
            (&[1, 6, 4, 5, 16][..], 20, 0, 6 * 20 * 16),
            (&[1, 6, 4, 5, 16][..], 21, 80, 6 * 20 * 16),
            (&[1, 6, 4, 5, 16][..], 20, 80, 6 * 20 * 16 - 1),
            (&[2, 6, 4, 5, 16][..], 20, 80, 2 * 6 * 20 * 16),
            (&[1, 6, 4, 5, 0][..], 20, 0, 0),
            (&[1, 80, 4, 5][..], 20, 80, 80 * 20),
        ] {
            let r = Blocked::new(shape, anchors, row, len, "scores", 0);
            assert!(
                matches!(r, Err(DecoderError::InvalidShape(_))),
                "{shape:?} {anchors} {row} {len}: {r:?}"
            );
        }
    }
}
