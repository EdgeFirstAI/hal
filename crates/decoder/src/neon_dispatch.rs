// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The decoder's CPU tier and its typed dispatch to the shared NEON kernels in
//! `edgefirst_kernels::prim`, for the YOLO candidate filters, the generic dequantize, NMS,
//! ModelPack decode, semantic segmentation decode and the instance masks (`instance_mask`).
//!
//! [`Isa`] comes from `EDGEFIRST_DECODER_FORCE_KERNEL`: `Decoder::decode*` paths resolve it with
//! [`Isa::current`], which fails with `ForcedKernelUnavailable` for a forced tier the CPU lacks or
//! an unknown name, and pass it down; the public infallible helpers (`dequantize_cpu*`,
//! `dequantize_ndarray`, `postprocess_boxes_*`, `nms_*`, `jaccard_batch4`, `segmentation_to_mask`)
//! use [`Isa::current_or_scalar`], which runs the scalar code instead. On NEON tiers `i8`, `u8`,
//! `i16`, `u16`, `f32` and `f16` scores take `prim::neon_candidates` (argmax over class columns or
//! a contiguous row, and threshold positions), and `i8`/`u8`/`i16`/`u16` → `f32`/`f16` dequantize
//! takes the `scale_bias` kernels; every kernel equals the scalar code bit for bit. The `*_kernel`
//! functions report the kernel family that ran, [`Ran::Scalar`] meaning the caller runs its scalar
//! code. The candidate scans shared by the float and quantized filters also live here, and the NMS
//! (`nms`), ModelPack (`modelpack`) and semantic segmentation (`semantic`) dispatch in submodules.

use edgefirst_kernels::CpuFeatures;
use ndarray::{Array, ArrayView, ArrayView1, ArrayView2, Dimension, ShapeBuilder};
use num_traits::AsPrimitive;
use rayon::slice::ParallelSliceMut;
use std::mem::MaybeUninit;

use crate::alloc;
use crate::per_scale::kernels::decoder_cpu_features;
use crate::DecoderResult;

mod modelpack;
mod nms;
pub(crate) mod semantic;

pub(crate) use modelpack::{channel_argmax, seg_normalize_array, seg_to_u8_array, SplitDecode};
pub(crate) use nms::{
    jaccard4_kernel, keep_unflagged, nms_dead, nms_isa, sort_by_int_score_desc, sort_by_score_desc,
};

/// Candidate filters over fewer score elements than this run on the calling thread.
pub(crate) const PAR_MIN_SCORES: usize = 1 << 16;

/// Row-major float scores below this many elements take the flat multi-label scan on a NEON tier.
pub(crate) const PAR_MIN_ROW_SCORES: usize = 1 << 19;

/// Score rows per rayon task in the row-major candidate scans.
pub(crate) const ROWS_PER_TASK: usize = 64;

/// Anchor ranges of the parallel column argmax start on multiples of this, a whole number of
/// register tiles for every score type.
const COLUMN_PIECE_ALIGN: usize = 64;

/// The instruction set a decode, filter, dequantize or mask call runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Isa {
    neon: bool,
    fp16: bool,
    dotprod: bool,
    f16_nms: bool,
}

impl Isa {
    /// The scalar code.
    pub(crate) const SCALAR: Self = Self {
        neon: false,
        fp16: false,
        dotprod: false,
        f16_nms: false,
    };

    /// The best instruction set `f` allows on this CPU.
    pub(crate) fn of(f: &CpuFeatures) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: f.neon_baseline,
                fp16: f.fp16_usable(),
                dotprod: f.dotprod_usable(),
                f16_nms: false,
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = f;
            Self::SCALAR
        }
    }

    /// The tier `EDGEFIRST_DECODER_FORCE_KERNEL` selects; an unavailable or unknown forced tier
    /// is `ForcedKernelUnavailable`.
    pub(crate) fn current() -> DecoderResult<Self> {
        Ok(Self::of(&decoder_cpu_features()?))
    }

    /// [`Self::current`] for the public infallible helpers, which run the scalar code on an
    /// unavailable or unknown forced tier.
    pub(crate) fn current_or_scalar() -> Self {
        decoder_cpu_features().map_or(Self::SCALAR, |f| Self::of(&f))
    }

    /// Whether only the scalar code runs.
    pub(crate) fn is_scalar(self) -> bool {
        !self.neon
    }

    /// Whether the FP16 kernels may run.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) fn fp16(self) -> bool {
        self.fp16
    }

    /// `self` with the NMS overlap tests in FP16 when the FP16 kernels may run.
    pub(crate) fn with_f16_nms(self) -> Self {
        Self {
            f16_nms: self.fp16,
            ..self
        }
    }

    /// Whether NMS runs its overlap tests in FP16.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) fn f16_nms(self) -> bool {
        self.f16_nms
    }

    /// Whether the `sdot` kernels may run.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) fn dotprod(self) -> bool {
        self.dotprod
    }
}

/// `x` as f32, exactly; on aarch64 an f16 takes one `FCVT`.
#[inline(always)]
pub(crate) fn widen<T: AsPrimitive<f32>>(x: T) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if let Some(h) = cast_one::<T, half::f16>(x) {
        let out: f32;
        // SAFETY: a register-only conversion every aarch64 CPU has.
        unsafe {
            core::arch::asm!(
                "fmov {t:s}, {bits:w}",
                "fcvt {t:s}, {t:h}",
                bits = in(reg) u32::from(h.to_bits()),
                t = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        return out;
    }
    x.as_()
}

/// The kernel family a dispatch ran.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ran {
    Scalar,
    Neon,
    NeonFp16,
}

/// Every tier this CPU can run, by its `EDGEFIRST_DECODER_FORCE_KERNEL` name.
#[cfg(test)]
pub(crate) fn tiers() -> Vec<(&'static str, Isa)> {
    ["scalar", "neon", "neon_fp16", "neon_dotprod"]
        .into_iter()
        .filter_map(|t| {
            crate::per_scale::kernels::decoder_cpu_features_from(Some(t))
                .ok()
                .map(|f| (t, Isa::of(&f)))
        })
        .collect()
}

/// `s` as a slice of `U` when `T` is `U`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn cast<T: 'static, U: 'static>(s: &[T]) -> Option<&[U]> {
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<U>()).then(|| {
        // SAFETY: `T` and `U` are the same type.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<U>(), s.len()) }
    })
}

/// `v` as a `U` when `T` is `U`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn cast_one<T: Copy + 'static, U: Copy + 'static>(v: T) -> Option<U> {
    cast::<T, U>(std::slice::from_ref(&v)).and_then(|s| s.first().copied())
}

/// `cols` as slices of `U` when `T` is `U`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn cast_cols<'a, 'b, T: 'static, U: 'static>(cols: &'a [&'b [T]]) -> Option<&'a [&'b [U]]> {
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<U>()).then(|| {
        // SAFETY: `T` and `U` are the same type, so `&[T]` and `&[U]` are too.
        unsafe { std::slice::from_raw_parts(cols.as_ptr().cast::<&'b [U]>(), cols.len()) }
    })
}

/// `s` as possibly uninitialized elements, for kernels that only write initialized values.
///
/// # Safety
/// Only initialized values may be written through the returned slice.
pub(crate) unsafe fn as_uninit<T>(s: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has `T`'s layout; the caller writes only initialized values.
    unsafe { &mut *(s as *mut [T] as *mut [MaybeUninit<T>]) }
}

/// `dst` as a mutable slice of `U` when `T` is `U`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn cast_mut<T: 'static, U: 'static>(dst: &mut [T]) -> Option<&mut [U]> {
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<U>()).then(|| {
        // SAFETY: `T` and `U` are the same type.
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<U>(), dst.len()) }
    })
}

/// For each anchor `i` the class `c` with the largest `cols[c][i]` as the scalar fold picks it,
/// `keep(i, c)` in anchor order unless that score is below `threshold`.
pub(crate) fn column_argmax_kernel<T: Copy + 'static>(
    isa: Isa,
    cols: &[&[T]],
    threshold: T,
    keep: impl FnMut(usize, usize),
) -> Ran {
    if isa.is_scalar() {
        return Ran::Scalar;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use edgefirst_kernels::prim::neon_candidates as nc;
        macro_rules! run {
            ($u:ty, $kernel:path, $tier:expr) => {
                if let (Some(c), Some(t)) = (cast_cols::<T, $u>(cols), cast_one::<T, $u>(threshold))
                {
                    // SAFETY: NEON is baseline; `Isa::of` saw FEAT_FP16 for the FP16 kernels.
                    let ran = unsafe { $kernel(c, t, keep) };
                    return if ran { $tier } else { Ran::Scalar };
                }
            };
        }
        run!(i8, nc::column_argmax_i8_neon, Ran::Neon);
        run!(u8, nc::column_argmax_u8_neon, Ran::Neon);
        run!(i16, nc::column_argmax_i16_neon, Ran::Neon);
        run!(u16, nc::column_argmax_u16_neon, Ran::Neon);
        run!(f32, nc::column_argmax_f32_neon, Ran::Neon);
        if isa.fp16() {
            run!(half::f16, nc::column_argmax_f16_neon_fp16, Ran::NeonFp16);
        }
        run!(half::f16, nc::column_argmax_f16_neon, Ran::Neon);
        Ran::Scalar
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (cols, threshold, keep);
        Ran::Scalar
    }
}

/// `hit(i)` for each position of `src` at or above `threshold`, in order.
pub(crate) fn ge_indices_kernel<T: Copy + 'static>(
    isa: Isa,
    src: &[T],
    threshold: T,
    hit: impl FnMut(usize),
) -> Ran {
    if isa.is_scalar() {
        return Ran::Scalar;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use edgefirst_kernels::prim::neon_candidates as nc;
        macro_rules! run {
            ($u:ty, $kernel:path, $tier:expr) => {
                if let (Some(s), Some(t)) = (cast::<T, $u>(src), cast_one::<T, $u>(threshold)) {
                    // SAFETY: as in `column_argmax_kernel`.
                    unsafe { $kernel(s, t, hit) };
                    return $tier;
                }
            };
        }
        run!(i8, nc::ge_indices_i8_neon, Ran::Neon);
        run!(u8, nc::ge_indices_u8_neon, Ran::Neon);
        run!(i16, nc::ge_indices_i16_neon, Ran::Neon);
        run!(u16, nc::ge_indices_u16_neon, Ran::Neon);
        run!(f32, nc::ge_indices_f32_neon, Ran::Neon);
        if isa.fp16() {
            run!(half::f16, nc::ge_indices_f16_neon_fp16, Ran::NeonFp16);
        }
        run!(half::f16, nc::ge_indices_f16_neon, Ran::Neon);
        Ran::Scalar
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (src, threshold, hit);
        Ran::Scalar
    }
}

/// `x · scale + bias` (`x · scale` without a bias) of `src` into `dst` as `F` arithmetic computes
/// it, bit for bit; every element of `dst` is written unless this returns [`Ran::Scalar`].
pub(crate) fn scale_bias<T: 'static, F: Copy + 'static>(
    isa: Isa,
    src: &[T],
    scale: F,
    bias: Option<F>,
    dst: &mut [MaybeUninit<F>],
) -> Ran {
    if isa.is_scalar() || src.len() != dst.len() {
        return Ran::Scalar;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use edgefirst_kernels::prim::{neon_convert as nc, neon_fp16 as nf};
        macro_rules! run {
            ($s:ty, $d:ty, $kernel:path, $tier:expr) => {
                if let (Some(s), Some(sc), Some(d)) = (
                    cast::<T, $s>(src),
                    cast_one::<F, $d>(scale),
                    cast_mut::<MaybeUninit<F>, MaybeUninit<$d>>(dst),
                ) {
                    let b = bias.and_then(cast_one::<F, $d>);
                    // SAFETY: as in `column_argmax_kernel`.
                    unsafe { $kernel(s, sc, b, d) };
                    return $tier;
                }
            };
        }
        run!(i8, f32, nc::scale_bias_i8_to_f32_neon, Ran::Neon);
        run!(u8, f32, nc::scale_bias_u8_to_f32_neon, Ran::Neon);
        run!(i16, f32, nc::scale_bias_i16_to_f32_neon, Ran::Neon);
        run!(u16, f32, nc::scale_bias_u16_to_f32_neon, Ran::Neon);
        if isa.fp16() {
            run!(
                i8,
                half::f16,
                nf::scale_bias_i8_to_f16_neon_fp16,
                Ran::NeonFp16
            );
            run!(
                u8,
                half::f16,
                nf::scale_bias_u8_to_f16_neon_fp16,
                Ran::NeonFp16
            );
            run!(
                i16,
                half::f16,
                nf::scale_bias_i16_to_f16_neon_fp16,
                Ran::NeonFp16
            );
            run!(
                u16,
                half::f16,
                nf::scale_bias_u16_to_f16_neon_fp16,
                Ran::NeonFp16
            );
        }
        run!(i8, half::f16, nc::scale_bias_i8_to_f16_neon, Ran::Neon);
        run!(u8, half::f16, nc::scale_bias_u8_to_f16_neon, Ran::Neon);
        run!(i16, half::f16, nc::scale_bias_i16_to_f16_neon, Ran::Neon);
        run!(u16, half::f16, nc::scale_bias_u16_to_f16_neon, Ran::Neon);
        Ran::Scalar
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (src, scale, bias, dst);
        Ran::Scalar
    }
}

/// [`scale_bias`] of every element of `view` into an array with `map`'s layout, written once;
/// `None` when the caller maps it.
pub(crate) fn scale_bias_array<T: 'static, F: Copy + 'static, D: Dimension>(
    isa: Isa,
    view: &ArrayView<'_, T, D>,
    scale: F,
    bias: Option<F>,
) -> DecoderResult<Option<Array<F, D>>> {
    if isa.is_scalar() {
        return Ok(None);
    }
    map_array(view, |src, dst| {
        scale_bias(isa, src, scale, bias, dst) != Ran::Scalar
    })
}

/// `kernel` of every element of `view` in memory order into an array with `map`'s layout,
/// written once; `None` when `view` has a negative stride or is not contiguous, or `kernel`
/// returns `false` (and then must have written nothing).
pub(crate) fn map_array<T, U, D: Dimension>(
    view: &ArrayView<'_, T, D>,
    kernel: impl FnOnce(&[T], &mut [MaybeUninit<U>]) -> bool,
) -> DecoderResult<Option<Array<U, D>>> {
    let Some(strides) = alloc::memory_order_strides(view) else {
        return Ok(None);
    };
    let Some(src) = view.as_slice_memory_order() else {
        return Ok(None);
    };
    let n = src.len();
    let mut out: Vec<U> = alloc::try_vec_with_capacity(n)?;
    let Some(dst) = out.spare_capacity_mut().get_mut(..n) else {
        return Ok(None);
    };
    if !kernel(src, dst) {
        return Ok(None);
    }
    // SAFETY: `kernel` wrote all `n` elements, within the capacity.
    unsafe { out.set_len(n) };
    // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
    // axes, and aborts when that allocation fails.
    Ok(Array::from_shape_vec(view.raw_dim().strides(strides), out).ok())
}

/// The score columns as slices when every class column is contiguous (the transposed view of a
/// `[C, N]` output).
pub(crate) fn score_columns<'a, T>(
    scores: &'a ArrayView2<'_, T>,
) -> DecoderResult<Option<Vec<&'a [T]>>> {
    if scores.dim().0 > 1 && scores.strides()[0] != 1 {
        return Ok(None);
    }
    let mut cols = alloc::try_vec_with_capacity(scores.dim().1)?;
    for c in scores.columns() {
        let Some(c) = c.to_slice() else {
            return Ok(None);
        };
        alloc::try_push(&mut cols, c)?;
    }
    Ok(Some(cols))
}

/// `(anchor, class)` of every anchor whose best class clears `threshold`, in anchor order, from
/// contiguous class columns; ranges of anchors run on the rayon pool when the scores are large.
/// `None` when `isa` has no kernel for `T`.
pub(crate) fn column_argmax<T: Copy + Send + Sync + 'static>(
    isa: Isa,
    cols: &[&[T]],
    threshold: T,
) -> DecoderResult<Option<Vec<(usize, usize)>>> {
    if isa.is_scalar() {
        return Ok(None);
    }
    let Some(n) = cols.first().map(|c| c.len()) else {
        return Ok(None);
    };
    let scan = |start: usize, end: usize, kept: &mut Vec<(usize, usize)>| -> DecoderResult<bool> {
        let mut range = alloc::try_vec_with_capacity(cols.len())?;
        for c in cols {
            let Some(c) = c.get(start..end) else {
                return Ok(false);
            };
            alloc::try_push(&mut range, c)?;
        }
        let mut failed = Ok(());
        let ran = column_argmax_kernel(isa, &range, threshold, |i, c| {
            if failed.is_ok() {
                failed = alloc::try_push(kept, (start + i, c));
            }
        });
        failed?;
        Ok(ran != Ran::Scalar)
    };
    if n * cols.len() < PAR_MIN_SCORES {
        let mut kept = Vec::new();
        return Ok(scan(0, n, &mut kept)?.then_some(kept));
    }
    let piece = n
        .div_ceil(2 * rayon::current_num_threads())
        .next_multiple_of(COLUMN_PIECE_ALIGN);
    let ran = std::sync::atomic::AtomicBool::new(true);
    let kept = alloc::par_ranges(n, piece, |r, kept| {
        if !scan(r.start, r.end, kept)? {
            ran.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    })?;
    Ok(ran.into_inner().then_some(kept))
}

/// `(anchor, class)` of every score at or above `threshold`, ordered by anchor then class, from
/// contiguous class columns; `None` when `isa` has no kernel for `T`.
pub(crate) fn column_hits<T: Copy + Send + Sync + 'static>(
    isa: Isa,
    cols: &[&[T]],
    threshold: T,
) -> DecoderResult<Option<Vec<(usize, usize)>>> {
    if isa.is_scalar() {
        return Ok(None);
    }
    let scan = |c: usize, hits: &mut Vec<(usize, usize)>| -> DecoderResult<bool> {
        let mut failed = Ok(());
        let ran = ge_indices_kernel(isa, cols[c], threshold, |i| {
            if failed.is_ok() {
                failed = alloc::try_push(hits, (i, c));
            }
        });
        failed?;
        Ok(ran != Ran::Scalar)
    };
    let n: usize = cols.iter().map(|c| c.len()).sum();
    let ran = std::sync::atomic::AtomicBool::new(true);
    let piece = if n < PAR_MIN_SCORES { cols.len() } else { 1 };
    let mut hits = if piece == cols.len() {
        let mut hits = Vec::new();
        for c in 0..cols.len() {
            if !scan(c, &mut hits)? {
                return Ok(None);
            }
        }
        hits
    } else {
        alloc::par_ranges(cols.len(), piece, |r, hits| {
            for c in r {
                if !scan(c, hits)? {
                    ran.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            }
            Ok(())
        })?
    };
    if !ran.into_inner() {
        return Ok(None);
    }
    hits.par_sort_unstable();
    Ok(Some(hits))
}

/// The position of the largest score of `row` as the scalar fold picks it when that score is at
/// or above `threshold` (`None` when it is below), with the tier that found it; `None` when the
/// caller folds (scalar tier, other types, short rows, NaN).
#[inline(always)]
pub(crate) fn row_argmax_at_least_kernel<T: Copy + 'static>(
    isa: Isa,
    row: &[T],
    threshold: T,
) -> Option<(Option<usize>, Ran)> {
    if isa.is_scalar() {
        return None;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use edgefirst_kernels::prim::neon_candidates as nc;
        macro_rules! run {
            ($u:ty, $kernel:path, $tier:expr) => {
                if let (Some(r), Some(t)) = (cast::<T, $u>(row), cast_one::<T, $u>(threshold)) {
                    // SAFETY: as in `column_argmax_kernel`.
                    return unsafe { $kernel(r, t) }.map(|found| (found.map(|(_, i)| i), $tier));
                }
            };
        }
        run!(i8, nc::row_argmax_at_least_i8_neon, Ran::Neon);
        run!(u8, nc::row_argmax_at_least_u8_neon, Ran::Neon);
        run!(i16, nc::row_argmax_at_least_i16_neon, Ran::Neon);
        run!(u16, nc::row_argmax_at_least_u16_neon, Ran::Neon);
        run!(f32, nc::row_argmax_at_least_f32_neon, Ran::Neon);
        if isa.fp16() {
            run!(
                half::f16,
                nc::row_argmax_at_least_f16_neon_fp16,
                Ran::NeonFp16
            );
        }
        run!(half::f16, nc::row_argmax_at_least_f16_neon, Ran::Neon);
        None
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (row, threshold);
        None
    }
}

/// [`crate::arg_max`] of a score row unless its score is below `threshold`, on `isa` when the
/// row is contiguous.
#[inline(always)]
pub(crate) fn row_arg_max_at_least<T: PartialOrd + Copy + 'static>(
    isa: Isa,
    row: ArrayView1<T>,
    threshold: T,
) -> Option<(T, usize)> {
    if let Some(r) = row.to_slice() {
        match row_argmax_at_least_kernel(isa, r, threshold) {
            Some((None, _)) => return None,
            Some((Some(i), _)) => {
                if let Some(&s) = r.get(i) {
                    return Some((s, i));
                }
            }
            None => {}
        }
    }
    let (score, label) = crate::arg_max(row);
    (score.partial_cmp(&threshold) != Some(std::cmp::Ordering::Less)).then_some((score, label))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
