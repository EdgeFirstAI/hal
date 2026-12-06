// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Fallible allocation of the decoder's vectors and arrays.
//!
//! Every function returns [`DecoderError::AllocationFailed`] carrying the
//! requested size in bytes when the allocator refuses the request or the size
//! overflows `usize` (reported as `usize::MAX`).

use std::alloc::Layout;
use std::ops::Range;

use ndarray::{
    Array, ArrayBase, ArrayView, Axis, CowArray, Data, Dimension, ErrorKind, RemoveAxis,
    ShapeBuilder, ShapeError,
};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

pub(crate) use edgefirst_tensor::alloc::{
    try_extend_from_slice, try_push, try_resize, try_to_vec, try_vec_filled, try_vec_with_capacity,
};

use crate::{DecoderError, DecoderResult};

/// The error for an allocation whose size overflowed `usize`.
pub(crate) const OVERFLOW: DecoderError = DecoderError::AllocationFailed { bytes: usize::MAX };

/// [`edgefirst_tensor::alloc::try_collect`] returning a [`DecoderResult`].
pub(crate) fn try_collect<T>(iter: impl IntoIterator<Item = T>) -> DecoderResult<Vec<T>> {
    Ok(edgefirst_tensor::alloc::try_collect(iter)?)
}

/// Collects `Ok` items into a `Vec`, stopping at the first `Err`.
pub(crate) fn try_collect_results<T>(
    iter: impl IntoIterator<Item = DecoderResult<T>>,
) -> DecoderResult<Vec<T>> {
    let iter = iter.into_iter();
    let mut v = try_vec_with_capacity(iter.size_hint().0)?;
    for item in iter {
        try_push(&mut v, item?)?;
    }
    Ok(v)
}

/// An owned copy of `s`.
pub(crate) fn try_string(s: &str) -> DecoderResult<String> {
    let mut out = String::new();
    out.try_reserve_exact(s.len())
        .map_err(|_| DecoderError::AllocationFailed { bytes: s.len() })?;
    out.push_str(s);
    Ok(out)
}

/// The error for a vector of `len` elements of `T`.
pub(crate) fn vec_error<T>(len: usize) -> DecoderError {
    DecoderError::AllocationFailed {
        bytes: len.saturating_mul(std::mem::size_of::<T>()),
    }
}

/// Appends every item of `iter` to `v` after reserving room for all of them.
/// `v` is unchanged on error.
pub(crate) fn try_extend<T, I>(v: &mut Vec<T>, iter: I) -> DecoderResult<()>
where
    I: IntoIterator<Item = T>,
    I::IntoIter: ExactSizeIterator,
{
    let iter = iter.into_iter();
    v.try_reserve(iter.len())
        .map_err(|_| vec_error::<T>(v.len().saturating_add(iter.len())))?;
    v.extend(iter);
    Ok(())
}

/// Reserves room in `v` for `total` elements in all.
pub(crate) fn reserve_output<T>(v: &mut Vec<T>, total: usize) -> DecoderResult<()> {
    v.try_reserve(total.saturating_sub(v.len()))
        .map_err(|_| vec_error::<T>(total))
}

/// Element types whose all-zero bit pattern is the value zero.
///
/// # Safety
///
/// Every bit of an implementor's storage zero must be a valid value of it.
pub(crate) unsafe trait Zeroed: Copy {}

// SAFETY: an integer with every bit zero is the integer zero.
unsafe impl Zeroed for u16 {}
// SAFETY: an IEEE 754 single with every bit zero is positive zero.
unsafe impl Zeroed for f32 {}

/// A `Vec` of `len` zeros taken zeroed from the allocator.
///
/// # Errors
///
/// [`DecoderError::AllocationFailed`] with `len * size_of::<T>()` bytes, or
/// `usize::MAX` when that size exceeds `isize::MAX`.
pub(crate) fn try_vec_zeroed<T: Zeroed>(len: usize) -> DecoderResult<Vec<T>> {
    let layout = Layout::array::<T>(len).map_err(|_| OVERFLOW)?;
    if layout.size() == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: `layout` has a non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<T>();
    if ptr.is_null() {
        return Err(vec_error::<T>(len));
    }
    // SAFETY: `ptr` comes from the global allocator with the size and
    // alignment of `[T; len]`, the allocation a `Vec<T>` of capacity `len`
    // owns, and its `len` elements are all-zero bytes, which `T: Zeroed`
    // makes valid values.
    Ok(unsafe { Vec::from_raw_parts(ptr, len, len) })
}

/// An empty `Vec` with room for `capacity` elements, or the requested size
/// in bytes when the allocator refuses it, for a rayon job's init closure.
pub(crate) fn scratch_with_capacity<T>(capacity: usize) -> Result<Vec<T>, usize> {
    let mut v = Vec::new();
    v.try_reserve_exact(capacity)
        .map_err(|_| capacity.saturating_mul(std::mem::size_of::<T>()))?;
    Ok(v)
}

/// A `Vec` of `len` clones of `value`, or the requested size in bytes when
/// the allocator refuses it, for a rayon job's init closure.
pub(crate) fn scratch_filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, usize> {
    let mut v = scratch_with_capacity(len)?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.resize(len, value);
    Ok(v)
}

/// The scratch a rayon job's init closure allocated, or the allocation
/// error for the size it was refused.
pub(crate) fn job_scratch<T>(scratch: &mut Result<T, usize>) -> DecoderResult<&mut T> {
    scratch
        .as_mut()
        .map_err(|&mut bytes| DecoderError::AllocationFailed { bytes })
}

/// `a * b`, or the overflow allocation error.
pub(crate) fn mul(a: usize, b: usize) -> DecoderResult<usize> {
    a.checked_mul(b).ok_or(OVERFLOW)
}

/// The element count of `shape`, or the overflow allocation error.
pub(crate) fn shape_len(shape: &[usize]) -> DecoderResult<usize> {
    shape.iter().try_fold(1usize, |acc, &d| mul(acc, d))
}

/// An array of `shape` holding clones of `elem`, in the layout `shape`
/// describes.
pub(crate) fn array_from_elem<A: Clone, D: Dimension, Sh: ShapeBuilder<Dim = D>>(
    shape: Sh,
    elem: A,
) -> DecoderResult<Array<A, D>> {
    // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
    // axes, and aborts when that allocation fails.
    let shape = shape.into_shape_with_order();
    let len = shape.raw_dim().size_checked().ok_or(OVERFLOW)?;
    let v = try_vec_filled(len, elem)?;
    Ok(Array::from_shape_vec(shape, v)?)
}

/// An array of `shape` filled with zeros.
pub(crate) fn array_zeros<A: Clone + num_traits::Zero, D: Dimension, Sh: ShapeBuilder<Dim = D>>(
    shape: Sh,
) -> DecoderResult<Array<A, D>> {
    array_from_elem(shape, A::zero())
}

/// `f` of every element of `a`, as `ArrayBase::mapv` lays it out: the
/// strides of `a` when `a` is contiguous in memory, else the standard
/// layout.
pub(crate) fn mapv<A: Clone, B, S: Data<Elem = A>, D: Dimension>(
    a: &ArrayBase<S, D>,
    mut f: impl FnMut(A) -> B,
) -> DecoderResult<Array<B, D>> {
    let mut out = try_vec_with_capacity(a.len())?;
    if let Some(src) = a.as_slice_memory_order() {
        // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
        // axes, and aborts when that allocation fails.
        let mut strides = a.raw_dim();
        for (d, &s) in strides.slice_mut().iter_mut().zip(a.strides()) {
            *d = s as usize;
        }
        out.extend(src.iter().map(|x| f(x.clone())));
        // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
        // axes, and aborts when that allocation fails.
        return Ok(Array::from_shape_vec(a.raw_dim().strides(strides), out)?);
    }
    out.extend(a.iter().map(|x| f(x.clone())));
    // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
    // axes, and aborts when that allocation fails.
    Ok(Array::from_shape_vec(a.raw_dim(), out)?)
}

/// An owned copy of `a` in the layout of [`mapv`].
pub(crate) fn to_owned<A: Clone, S: Data<Elem = A>, D: Dimension>(
    a: &ArrayBase<S, D>,
) -> DecoderResult<Array<A, D>> {
    mapv(a, |x| x)
}

/// `a` borrowed when it is in standard layout, else an owned standard-layout
/// copy.
pub(crate) fn standard_layout<'a, A: Clone, D: Dimension>(
    a: ndarray::ArrayView<'a, A, D>,
) -> DecoderResult<CowArray<'a, A, D>> {
    if a.is_standard_layout() {
        return Ok(CowArray::from(a));
    }
    Ok(CowArray::from(standard_layout_copy(a)?))
}

/// A copy of `a` in standard layout.
///
/// # Errors
///
/// [`DecoderError::AllocationFailed`] when the copy cannot be allocated.
pub(crate) fn standard_layout_copy<A: Clone, D: Dimension>(
    a: ndarray::ArrayView<'_, A, D>,
) -> DecoderResult<Array<A, D>> {
    let mut out = try_vec_with_capacity(a.len())?;
    out.extend(a.iter().cloned());
    // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
    // axes, and aborts when that allocation fails.
    Ok(Array::from_shape_vec(a.raw_dim(), out)?)
}

/// `arrays` joined along `axis`, laid out as `ndarray::concatenate` lays
/// them out.
///
/// # Errors
///
/// [`DecoderError::NDArrayShape`] when `arrays` is empty, `axis` is out of
/// bounds or the shapes differ off `axis`, and
/// [`DecoderError::AllocationFailed`] when the output cannot be allocated.
pub(crate) fn concatenate<A: Clone, D: RemoveAxis>(
    axis: Axis,
    arrays: &[ArrayView<'_, A, D>],
) -> DecoderResult<Array<A, D>> {
    let first = arrays
        .first()
        .ok_or_else(|| ShapeError::from_kind(ErrorKind::Unsupported))?;
    if axis.index() >= first.ndim() {
        return Err(ShapeError::from_kind(ErrorKind::OutOfBounds).into());
    }
    let len = arrays
        .iter()
        .try_fold(0usize, |acc, a| acc.checked_add(a.len()))
        .ok_or(OVERFLOW)?;
    // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
    // axes, and aborts when that allocation fails.
    let mut dim = first.raw_dim();
    dim.slice_mut()[axis.index()] = 0;
    let mut out = Array::from_shape_vec(dim, try_vec_with_capacity(len)?)?;
    for a in arrays {
        out.append(axis, a.clone())?;
    }
    Ok(out)
}

/// The strides of `a` as the unsigned dimension `from_shape_vec` takes, when
/// none is negative.
pub(crate) fn memory_order_strides<S: Data, D: Dimension>(a: &ArrayBase<S, D>) -> Option<D> {
    if a.strides().iter().any(|&s| s < 0) {
        return None;
    }
    // ABORT: ndarray heap-allocates the dimension and stride storage of an `IxDyn` above four
    // axes, and aborts when that allocation fails.
    let mut strides = a.raw_dim();
    for (d, &s) in strides.slice_mut().iter_mut().zip(a.strides()) {
        *d = s as usize;
    }
    Some(strides)
}

/// Collects an indexed parallel iterator of results in order.
pub(crate) trait TryCollectOrdered<T: Send>:
    IndexedParallelIterator<Item = DecoderResult<T>> + Sized
{
    /// # Errors
    ///
    /// The first item error by index, or
    /// [`DecoderError::AllocationFailed`] when the output cannot be
    /// allocated.
    fn try_collect_ordered(self) -> DecoderResult<Vec<T>> {
        let mut results = try_vec_with_capacity(self.len())?;
        self.collect_into_vec(&mut results);
        let mut items = try_vec_with_capacity(results.len())?;
        for result in results {
            try_push(&mut items, result?)?;
        }
        Ok(items)
    }
}

impl<T: Send, I: IndexedParallelIterator<Item = DecoderResult<T>>> TryCollectOrdered<T> for I {}

/// Runs `f` over consecutive ranges of at most `piece` indices covering
/// `0..n` on the rayon pool, each appending to its own vector, and
/// concatenates the vectors in range order.
///
/// # Errors
///
/// The first error `f` returns by range, or
/// [`DecoderError::AllocationFailed`] when the output cannot be allocated.
pub(crate) fn par_ranges<O: Send>(
    n: usize,
    piece: usize,
    f: impl Fn(Range<usize>, &mut Vec<O>) -> DecoderResult<()> + Sync + Send,
) -> DecoderResult<Vec<O>> {
    let piece = piece.max(1);
    let parts = (0..n.div_ceil(piece))
        .into_par_iter()
        .map(|k| {
            let mut out = Vec::new();
            f(k * piece..((k + 1) * piece).min(n), &mut out)?;
            Ok(out)
        })
        .try_collect_ordered()?;
    concat(parts)
}

/// The vectors of `parts` joined in order.
pub(crate) fn concat<O>(mut parts: Vec<Vec<O>>) -> DecoderResult<Vec<O>> {
    if parts.len() == 1 {
        return Ok(parts.pop().unwrap_or_default());
    }
    let total = parts
        .iter()
        .try_fold(0usize, |acc, p| acc.checked_add(p.len()))
        .ok_or(OVERFLOW)?;
    let mut out = try_vec_with_capacity(total)?;
    for p in parts {
        out.extend(p);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{s, Array2, ShapeBuilder};

    #[test]
    fn mapv_keeps_layout_and_values() {
        let c = Array2::from_shape_vec((2, 3), (0..6).collect()).unwrap();
        let f = Array2::from_shape_vec((2, 3).f(), (0..6).collect()).unwrap();
        for a in [&c, &f] {
            let m = mapv(a, |x: i32| x * 2).unwrap();
            assert_eq!(m, a.mapv(|x| x * 2));
            assert_eq!(m.strides(), a.mapv(|x| x * 2).strides());
        }
        let strided = c.slice(s![.., ..;2]);
        assert_eq!(to_owned(&strided).unwrap(), strided.to_owned());
        let reversed = c.slice(s![..;-1, ..]);
        assert_eq!(to_owned(&reversed).unwrap(), reversed.to_owned());
        let m = mapv(&reversed, |x| x * 2).unwrap();
        assert_eq!(m, reversed.map(|x| x * 2));
        assert_eq!(m.strides(), reversed.map(|x| x * 2).strides());
    }

    #[test]
    fn concatenate_matches_ndarray() {
        let a = ndarray::Array3::from_shape_vec((1, 2, 3), (0..6).collect::<Vec<i32>>()).unwrap();
        let b = ndarray::Array3::from_shape_vec((1, 1, 3), (6..9).collect::<Vec<i32>>()).unwrap();
        let views = [a.view(), b.view()];
        let ours = concatenate(Axis(1), &views).unwrap();
        let theirs = ndarray::concatenate(Axis(1), &views).unwrap();
        assert_eq!(ours, theirs);
        assert_eq!(ours.strides(), theirs.strides());
        let c = ndarray::Array3::from_shape_vec((1, 2, 1), vec![9, 10]).unwrap();
        let views = [a.view(), c.view()];
        assert_eq!(
            concatenate(Axis(2), &views).unwrap().strides(),
            ndarray::concatenate(Axis(2), &views).unwrap().strides()
        );
        assert!(concatenate::<i32, ndarray::Ix3>(Axis(0), &[]).is_err());
        assert!(concatenate(Axis(3), &views).is_err());
        assert!(concatenate(Axis(1), &views).is_err());
    }

    #[test]
    fn standard_layout_borrows_or_copies() {
        let c = Array2::from_shape_vec((2, 3), (0..6).collect::<Vec<i32>>()).unwrap();
        assert!(standard_layout(c.view()).unwrap().is_view());
        let t = standard_layout(c.t()).unwrap();
        assert!(t.is_owned());
        assert_eq!(t, c.t());
        assert!(t.is_standard_layout());
    }

    #[test]
    fn array_from_elem_and_overflow() {
        let a = array_zeros::<f32, _, _>((2, 3)).unwrap();
        assert_eq!(a, Array2::<f32>::zeros((2, 3)));
        let f = array_from_elem((2, 3).f(), 1u8).unwrap();
        assert_eq!(f.strides(), Array2::from_elem((2, 3).f(), 1u8).strides());
        assert!(matches!(
            array_zeros::<u8, _, _>((usize::MAX, 2)),
            Err(DecoderError::AllocationFailed { bytes: usize::MAX })
        ));
        assert!(matches!(
            mul(usize::MAX, 2),
            Err(DecoderError::AllocationFailed { .. })
        ));
        assert_eq!(shape_len(&[2, 3, 4]).unwrap(), 24);
    }

    #[test]
    fn try_vec_zeroed_is_zeros_or_overflow() {
        assert_eq!(try_vec_zeroed::<u16>(5).unwrap(), [0u16; 5]);
        let f = try_vec_zeroed::<f32>(3).unwrap();
        assert_eq!(f.capacity(), 3);
        assert!(f.iter().all(|v| v.to_bits() == 0));
        assert!(try_vec_zeroed::<u16>(0).unwrap().is_empty());
        assert!(matches!(
            try_vec_zeroed::<u16>(usize::MAX),
            Err(DecoderError::AllocationFailed { bytes: usize::MAX })
        ));
    }

    #[test]
    fn par_ranges_concatenates_in_order() {
        let v = par_ranges(1000, 7, |r, out| {
            for i in r.filter(|i| i % 3 == 0) {
                try_push(out, i)?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(v, (0..1000).filter(|i| i % 3 == 0).collect::<Vec<_>>());
        assert!(par_ranges(0, 7, |_, _: &mut Vec<u8>| Ok(()))
            .unwrap()
            .is_empty());
        let e = par_ranges(100, 7, |r, _: &mut Vec<u8>| {
            if r.start >= 50 {
                Err(DecoderError::AllocationFailed { bytes: r.start })
            } else {
                Ok(())
            }
        });
        assert!(matches!(
            e,
            Err(DecoderError::AllocationFailed { bytes: 56 })
        ));
    }

    #[test]
    fn try_collect_results_stops_at_error() {
        assert_eq!(
            try_collect_results((0..5).map(Ok)).unwrap(),
            [0, 1, 2, 3, 4]
        );
        let e = try_collect_results((0..5).map(|i| if i == 3 { Err(OVERFLOW) } else { Ok(i) }));
        assert!(e.is_err());
    }
}
