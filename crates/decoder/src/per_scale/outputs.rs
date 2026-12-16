// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Output buffer storage and zero-copy view types for the per-scale decoder.
//!
//! The decoder owns three flat output `Vec<F>`s (boxes, scores,
//! mask_coefs) and an optional `Array4<F>` for protos. They are allocated
//! once and overwritten in place each frame. Callers receive
//! `DecodedOutputsRef<'_>` views borrowed from the decoder.

use super::kernels::dispatch::DstSliceMut;
use super::DecodeDtype;
use crate::{alloc, DecoderResult};
use half::f16;
use ndarray::{Array4, ArrayView2, ArrayView4};

/// Owned output buffers, reused frame-to-frame.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct DecodedOutputBuffers {
    pub(crate) boxes: Buffer,
    pub(crate) scores: Buffer,
    pub(crate) mask_coefs: Option<Buffer>,
    /// Protos, NHWC `[1, H_p, W_p, NM]`, always f32.
    pub(crate) protos: Option<Array4<f32>>,

    /// Per-frame transpose scratch for NCHW children, filled by
    /// `pipeline::run` when a level is declared NCHW. Each per-dtype field
    /// grows on first use and is reused on later frames. The `ensure_*`
    /// methods size the fields.
    pub(crate) layout_scratch: LayoutScratch,

    /// Per-level compact-decode scratch for the score prefilter, built on
    /// the first prefiltered frame.
    pub(crate) prefilter: Vec<super::prefilter::LevelScratch>,

    /// Per-level exp tables for the 8-bit DFL box kernels, built on the
    /// first frame and rebuilt when a level's box scale changes.
    pub(crate) dfl_tables: Vec<edgefirst_kernels::prim::dfl_lut::DflExpTable>,

    /// Per-level decoded-score tables for 8-bit score tensors, built on the
    /// first frame and rebuilt when a level's score quantization changes.
    pub(crate) score_tables: Vec<super::score_lut::ScoreTable>,

    /// The dense parallel path's pieces and the thread count they were cut
    /// for, rebuilt when the count changes.
    pub(crate) pieces: (usize, Vec<super::pipeline::Piece>),

    /// One row tile per thread of the dense parallel path, holding the
    /// anchors of the NC1HWC2 piece the thread decodes; empty for plans
    /// without an NC1HWC2 level.
    pub(crate) tiles: Vec<std::sync::Mutex<LayoutScratch>>,
}

/// Per-dtype scratch for rows copied out of NCHW and NC1HWC2 inputs,
/// allocated on first use.
#[derive(Debug, Default)]
#[allow(dead_code)]
pub(crate) struct LayoutScratch {
    pub(crate) i8: Vec<i8>,
    pub(crate) u8: Vec<u8>,
    pub(crate) i16: Vec<i16>,
    pub(crate) u16: Vec<u16>,
    pub(crate) f16: Vec<f16>,
    pub(crate) f32: Vec<f32>,
}

impl LayoutScratch {
    /// Grow the i8 scratch to at least `n` elements; return the prefix
    /// of length `n`. New elements are zero-initialized.
    ///
    /// # Errors
    ///
    /// [`crate::DecoderError::AllocationFailed`] when the scratch cannot grow.
    #[allow(dead_code)]
    pub(crate) fn ensure_i8(&mut self, n: usize) -> DecoderResult<&mut [i8]> {
        if self.i8.len() < n {
            alloc::try_resize(&mut self.i8, n, 0)?;
        }
        Ok(&mut self.i8[..n])
    }

    #[allow(dead_code)]
    pub(crate) fn ensure_u8(&mut self, n: usize) -> DecoderResult<&mut [u8]> {
        if self.u8.len() < n {
            alloc::try_resize(&mut self.u8, n, 0)?;
        }
        Ok(&mut self.u8[..n])
    }

    #[allow(dead_code)]
    pub(crate) fn ensure_i16(&mut self, n: usize) -> DecoderResult<&mut [i16]> {
        if self.i16.len() < n {
            alloc::try_resize(&mut self.i16, n, 0)?;
        }
        Ok(&mut self.i16[..n])
    }

    #[allow(dead_code)]
    pub(crate) fn ensure_u16(&mut self, n: usize) -> DecoderResult<&mut [u16]> {
        if self.u16.len() < n {
            alloc::try_resize(&mut self.u16, n, 0)?;
        }
        Ok(&mut self.u16[..n])
    }

    #[allow(dead_code)]
    pub(crate) fn ensure_f16(&mut self, n: usize) -> DecoderResult<&mut [f16]> {
        if self.f16.len() < n {
            alloc::try_resize(&mut self.f16, n, f16::ZERO)?;
        }
        Ok(&mut self.f16[..n])
    }

    #[allow(dead_code)]
    pub(crate) fn ensure_f32(&mut self, n: usize) -> DecoderResult<&mut [f32]> {
        if self.f32.len() < n {
            alloc::try_resize(&mut self.f32, n, 0.0)?;
        }
        Ok(&mut self.f32[..n])
    }
}

/// Dtype-tagged owned buffer.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) enum Buffer {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

impl DecodedOutputBuffers {
    /// Allocate buffers sized for the plan.
    #[allow(dead_code)]
    pub(crate) fn new(
        out_dtype: DecodeDtype,
        total_anchors: usize,
        num_classes: usize,
        num_mask_coefs: usize,
        proto_shape: Option<&[usize]>,
    ) -> DecoderResult<Self> {
        let alloc_buf = |n: usize| -> DecoderResult<Buffer> {
            Ok(match out_dtype {
                DecodeDtype::F32 => Buffer::F32(alloc::try_vec_filled(n, 0.0)?),
                DecodeDtype::F16 => Buffer::F16(alloc::try_vec_filled(n, f16::ZERO)?),
            })
        };
        let protos = match proto_shape {
            Some(&[a, b, c, d]) => Some(alloc::array_zeros((a, b, c, d))?),
            _ => None,
        };
        // Room for the prefilter's last pack: up to one pack, less an anchor,
        // past the anchor count.
        let capacity = total_anchors
            .checked_add(super::prefilter::PACK_ANCHORS - 1)
            .ok_or(alloc::OVERFLOW)?;
        let mask_coefs = if num_mask_coefs > 0 {
            Some(Buffer::F32(alloc::try_vec_filled(
                alloc::mul(num_mask_coefs, capacity)?,
                0.0,
            )?))
        } else {
            None
        };
        Ok(Self {
            boxes: alloc_buf(alloc::mul(4, capacity)?)?,
            scores: alloc_buf(alloc::mul(num_classes, capacity)?)?,
            mask_coefs,
            protos,
            layout_scratch: LayoutScratch::default(),
            prefilter: Vec::new(),
            dfl_tables: Vec::new(),
            score_tables: Vec::new(),
            pieces: (0, Vec::new()),
            tiles: Vec::new(),
        })
    }

    /// Get a mutable dispatch slice for the boxes buffer.
    #[allow(dead_code)]
    pub(crate) fn boxes_dst(&mut self) -> DstSliceMut<'_> {
        match &mut self.boxes {
            Buffer::F32(v) => DstSliceMut::F32(v),
            Buffer::F16(v) => DstSliceMut::F16(v),
        }
    }

    /// Mutable dispatch slice for one level's anchor range in the boxes buffer.
    /// `level_start` and `level_len` are in anchor units (×4 for the boxes buffer).
    #[allow(dead_code)]
    pub(crate) fn boxes_level_slice(
        &mut self,
        level_start: usize,
        level_len: usize,
    ) -> DstSliceMut<'_> {
        let start = level_start * 4;
        let end = start + level_len * 4;
        match &mut self.boxes {
            Buffer::F32(v) => DstSliceMut::F32(&mut v[start..end]),
            Buffer::F16(v) => DstSliceMut::F16(&mut v[start..end]),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn scores_level_slice(
        &mut self,
        level_start: usize,
        level_len: usize,
        num_classes: usize,
    ) -> DstSliceMut<'_> {
        let start = level_start * num_classes;
        let end = start + level_len * num_classes;
        match &mut self.scores {
            Buffer::F32(v) => DstSliceMut::F32(&mut v[start..end]),
            Buffer::F16(v) => DstSliceMut::F16(&mut v[start..end]),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn mask_coefs_level_slice(
        &mut self,
        level_start: usize,
        level_len: usize,
        num_mc: usize,
    ) -> Option<DstSliceMut<'_>> {
        let start = level_start * num_mc;
        let end = start + level_len * num_mc;
        match self.mask_coefs.as_mut()? {
            Buffer::F32(v) => Some(DstSliceMut::F32(&mut v[start..end])),
            Buffer::F16(v) => Some(DstSliceMut::F16(&mut v[start..end])),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn protos_dst(&mut self) -> Option<DstSliceMut<'_>> {
        self.protos.as_mut()?.as_slice_mut().map(DstSliceMut::F32)
    }

    /// Snapshot the pre-NMS buffers as owned f32 ndarrays, widening f16
    /// buffers to f32.
    #[doc(hidden)]
    pub(crate) fn snapshot_owned_f32(
        &self,
        total_anchors: usize,
        num_classes: usize,
        num_mc: usize,
    ) -> DecoderResult<crate::per_scale::PreNmsCapture> {
        let widen = |buf: &Buffer, n: usize, k: usize| -> DecoderResult<ndarray::Array2<f32>> {
            let len = alloc::mul(n, k)?;
            let widened = match buf {
                Buffer::F32(v) => alloc::try_to_vec(&v[..len])?,
                Buffer::F16(v) => alloc::try_collect(v[..len].iter().map(|h| h.to_f32()))?,
            };
            Ok(ndarray::Array2::from_shape_vec((n, k), widened)?)
        };
        let boxes_xywh = widen(&self.boxes, total_anchors, 4)?;
        let scores = widen(&self.scores, total_anchors, num_classes)?;
        let mask_coefs = self
            .mask_coefs
            .as_ref()
            .map(|b| widen(b, total_anchors, num_mc))
            .transpose()?;
        let protos = self.protos.as_ref().map(alloc::to_owned).transpose()?;
        Ok(crate::per_scale::PreNmsCapture {
            boxes_xywh,
            scores,
            mask_coefs,
            protos,
        })
    }
}

// Free helpers that take a single field by mutable reference instead of
// `&mut DecodedOutputBuffers`.

/// `boxes_level_slice` for use with disjoint field borrows.
#[allow(dead_code)]
pub(crate) fn boxes_level_slice_of(
    buffer: &mut Buffer,
    level_start: usize,
    level_len: usize,
) -> DstSliceMut<'_> {
    let start = level_start * 4;
    let end = start + level_len * 4;
    match buffer {
        Buffer::F32(v) => DstSliceMut::F32(&mut v[start..end]),
        Buffer::F16(v) => DstSliceMut::F16(&mut v[start..end]),
    }
}

/// `scores_level_slice` for use with disjoint field borrows.
#[allow(dead_code)]
pub(crate) fn scores_level_slice_of(
    buffer: &mut Buffer,
    level_start: usize,
    level_len: usize,
    num_classes: usize,
) -> DstSliceMut<'_> {
    let start = level_start * num_classes;
    let end = start + level_len * num_classes;
    match buffer {
        Buffer::F32(v) => DstSliceMut::F32(&mut v[start..end]),
        Buffer::F16(v) => DstSliceMut::F16(&mut v[start..end]),
    }
}

/// `mask_coefs_level_slice` for use with disjoint field borrows.
#[allow(dead_code)]
pub(crate) fn mask_coefs_level_slice_of(
    buffer: &mut Buffer,
    level_start: usize,
    level_len: usize,
    num_mc: usize,
) -> DstSliceMut<'_> {
    let start = level_start * num_mc;
    let end = start + level_len * num_mc;
    match buffer {
        Buffer::F32(v) => DstSliceMut::F32(&mut v[start..end]),
        Buffer::F16(v) => DstSliceMut::F16(&mut v[start..end]),
    }
}

/// Zero-copy view returned to the caller; borrows from the decoder's buffers.
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct DecodedOutputsRef<'a> {
    pub(crate) boxes: BufferRef<'a>,
    pub(crate) scores: BufferRef<'a>,
    /// Mask coefficients `[N, NM]`, always f32.
    pub(crate) mask_coefs: Option<&'a [f32]>,
    /// Protos `[1, H_p, W_p, NM]`, always f32.
    pub(crate) protos: Option<ArrayView4<'a, f32>>,
    /// Anchors held in `boxes` / `scores` / `mask_coefs`: every anchor of
    /// the plan, or only those the score prefilter kept.
    pub(crate) total_anchors: usize,
    pub(crate) num_classes: usize,
    pub(crate) num_mask_coefs: usize,
}

#[derive(Debug)]
#[allow(dead_code)]
pub(crate) enum BufferRef<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
}

impl<'a> BufferRef<'a> {
    /// View as an `(N, cols)` 2-D array.
    #[allow(dead_code)]
    pub(crate) fn as_array_view2_f32(
        &self,
        rows: usize,
        cols: usize,
    ) -> Option<ArrayView2<'a, f32>> {
        if let BufferRef::F32(s) = self {
            ArrayView2::from_shape((rows, cols), s).ok()
        } else {
            None
        }
    }

    #[allow(dead_code)]
    pub(crate) fn as_array_view2_f16(
        &self,
        rows: usize,
        cols: usize,
    ) -> Option<ArrayView2<'a, f16>> {
        if let BufferRef::F16(s) = self {
            ArrayView2::from_shape((rows, cols), s).ok()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_alloc_f32_correct_sizes() {
        let b = DecodedOutputBuffers::new(DecodeDtype::F32, 8400, 80, 32, Some(&[1, 160, 160, 32]))
            .unwrap();
        let n = 8400 + crate::per_scale::prefilter::PACK_ANCHORS - 1;
        match &b.boxes {
            Buffer::F32(v) => assert_eq!(v.len(), 4 * n),
            _ => panic!(),
        }
        match &b.scores {
            Buffer::F32(v) => assert_eq!(v.len(), 80 * n),
            _ => panic!(),
        }
        match b.mask_coefs.as_ref().unwrap() {
            Buffer::F32(v) => assert_eq!(v.len(), 32 * n),
            _ => panic!(),
        }
        assert_eq!(b.protos.as_ref().unwrap().shape(), &[1, 160, 160, 32]);
    }

    #[test]
    fn buffers_alloc_f16_correct_sizes() {
        let b = DecodedOutputBuffers::new(DecodeDtype::F16, 100, 80, 0, None).unwrap();
        let n = 100 + crate::per_scale::prefilter::PACK_ANCHORS - 1;
        match &b.boxes {
            Buffer::F16(v) => assert_eq!(v.len(), 4 * n),
            _ => panic!(),
        }
        match &b.scores {
            Buffer::F16(v) => assert_eq!(v.len(), 80 * n),
            _ => panic!(),
        }
        assert!(b.mask_coefs.is_none());
        assert!(b.protos.is_none());
    }

    #[test]
    fn buffers_detection_only_no_mc() {
        let b = DecodedOutputBuffers::new(DecodeDtype::F32, 100, 80, 0, None).unwrap();
        assert!(b.mask_coefs.is_none());
        assert!(b.protos.is_none());
    }

    #[test]
    fn boxes_level_slice_carves_disjoint_ranges() {
        let mut b = DecodedOutputBuffers::new(DecodeDtype::F32, 100, 80, 0, None).unwrap();
        // First level (anchor_offset=0, h*w=64)
        let s1 = b.boxes_level_slice(0, 64);
        if let DstSliceMut::F32(v) = s1 {
            assert_eq!(v.len(), 4 * 64);
            v[0] = 1.0;
        } else {
            panic!()
        }
        // Second level (anchor_offset=64, h*w=36)
        let s2 = b.boxes_level_slice(64, 36);
        if let DstSliceMut::F32(v) = s2 {
            assert_eq!(v.len(), 4 * 36);
            v[0] = 2.0;
        } else {
            panic!()
        }
        match &b.boxes {
            Buffer::F32(v) => {
                assert!((v[0] - 1.0).abs() < 1e-9);
                assert!((v[256] - 2.0).abs() < 1e-9); // 4 * 64
            }
            _ => panic!(),
        }
    }

    #[test]
    fn buffer_ref_array_view2_f32() {
        let v = vec![1.0_f32, 2.0, 3.0, 4.0];
        let r = BufferRef::F32(&v);
        let a = r.as_array_view2_f32(2, 2).unwrap();
        assert_eq!(a[[0, 0]], 1.0);
        assert_eq!(a[[1, 1]], 4.0);
        assert!(r.as_array_view2_f16(2, 2).is_none()); // wrong dtype
    }
}
