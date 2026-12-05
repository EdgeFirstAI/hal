// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Fallible allocation.
//!
//! Every function returns [`Error::AllocationFailed`] carrying the requested
//! size in bytes when the allocator refuses the request or the size overflows
//! `usize`. An overflowed size is reported as `usize::MAX`.

use crate::error::{Error, Result};

/// The error for a request of `len` elements of `T`.
fn failed<T>(len: usize) -> Error {
    Error::AllocationFailed {
        bytes: len.saturating_mul(std::mem::size_of::<T>()),
    }
}

/// Size in bytes of `len` elements of `T`.
///
/// # Errors
///
/// [`Error::AllocationFailed`] when the size overflows `usize`.
pub fn byte_size<T>(len: usize) -> Result<usize> {
    len.checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| failed::<T>(len))
}

/// Number of elements in a tensor of `shape`.
///
/// # Errors
///
/// [`Error::AllocationFailed`] when the count overflows `usize`.
#[cfg_attr(edgefirst_tensor_dynamic, allow(dead_code))]
pub(crate) fn shape_len(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(Error::AllocationFailed { bytes: usize::MAX })
}

/// Size in bytes of a tensor of `shape` with `T` elements.
///
/// # Errors
///
/// [`Error::AllocationFailed`] when the size overflows `usize`.
#[cfg_attr(edgefirst_tensor_dynamic, allow(dead_code))]
pub(crate) fn shape_bytes<T>(shape: &[usize]) -> Result<usize> {
    byte_size::<T>(shape_len(shape)?)
}

/// An empty `Vec` with room for at least `capacity` elements.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with `capacity * size_of::<T>()` bytes.
pub fn try_vec_with_capacity<T>(capacity: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(capacity)
        .map_err(|_| failed::<T>(capacity))?;
    Ok(v)
}

/// A `Vec` of `len` clones of `value`.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with `len * size_of::<T>()` bytes.
pub fn try_vec_filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut v = try_vec_with_capacity(len)?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.resize(len, value);
    Ok(v)
}

/// Resizes `v` to `len` elements, filling new slots with `value`. `v` is
/// unchanged on error.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with `len * size_of::<T>()` bytes.
pub fn try_resize<T: Clone>(v: &mut Vec<T>, len: usize, value: T) -> Result<()> {
    if let Some(additional) = len.checked_sub(v.len()) {
        v.try_reserve(additional).map_err(|_| failed::<T>(len))?;
    }
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.resize(len, value);
    Ok(())
}

/// Appends a clone of every element of `src` to `v`. `v` is unchanged on
/// error.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with the byte size of the combined length.
pub fn try_extend_from_slice<T: Clone>(v: &mut Vec<T>, src: &[T]) -> Result<()> {
    v.try_reserve(src.len())
        .map_err(|_| failed::<T>(v.len().saturating_add(src.len())))?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.extend_from_slice(src);
    Ok(())
}

/// A `Vec` holding a clone of every element of `src`.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with the byte size of `src`.
pub fn try_to_vec<T: Clone>(src: &[T]) -> Result<Vec<T>> {
    let mut v = try_vec_with_capacity(src.len())?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.extend_from_slice(src);
    Ok(v)
}

/// Collects `iter` into a `Vec`, reserving the iterator's lower size bound
/// first and growing before each push past capacity.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with the byte size of the length that could not
/// be reserved.
pub fn try_collect<T>(iter: impl IntoIterator<Item = T>) -> Result<Vec<T>> {
    let iter = iter.into_iter();
    let mut v = try_vec_with_capacity(iter.size_hint().0)?;
    for item in iter {
        try_push(&mut v, item)?;
    }
    Ok(v)
}

/// Appends `value` to `v`.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with the byte size of `v.len() + 1` elements.
pub fn try_push<T>(v: &mut Vec<T>, value: T) -> Result<()> {
    if v.len() == v.capacity() {
        v.try_reserve(1)
            .map_err(|_| failed::<T>(v.len().saturating_add(1)))?;
    }
    v.push(value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    fn byte_size_multiplies_and_reports_overflow() {
        assert_eq!(byte_size::<u32>(3).unwrap(), 12);
        assert!(matches!(
            byte_size::<u32>(usize::MAX / 2),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn try_vec_filled_holds_len_copies() {
        assert_eq!(try_vec_filled(4, 7u8).unwrap(), vec![7; 4]);
        assert!(try_vec_filled(0, 7u8).unwrap().is_empty());
    }

    #[test]
    fn try_vec_with_capacity_reserves_and_refuses_an_impossible_capacity() {
        let v = try_vec_with_capacity::<u16>(100).unwrap();
        assert!(v.is_empty());
        assert!(v.capacity() >= 100);
        assert!(matches!(
            try_vec_with_capacity::<u8>(usize::MAX),
            Err(Error::AllocationFailed { bytes: usize::MAX })
        ));
    }

    #[test]
    fn try_resize_grows_with_value_keeps_contents_and_truncates() {
        let mut v = vec![1u8, 2];
        try_resize(&mut v, 5, 9).unwrap();
        assert_eq!(v, [1, 2, 9, 9, 9]);
        try_resize(&mut v, 1, 0).unwrap();
        assert_eq!(v, [1]);
        assert!(matches!(
            try_resize(&mut v, usize::MAX, 0),
            Err(Error::AllocationFailed { bytes: usize::MAX })
        ));
        assert_eq!(v, [1]);
    }

    #[test]
    fn try_extend_from_slice_appends() {
        let mut v = vec![1u32];
        try_extend_from_slice(&mut v, &[2, 3]).unwrap();
        assert_eq!(v, [1, 2, 3]);
    }

    #[test]
    fn try_to_vec_copies() {
        assert_eq!(try_to_vec(&[4i64, 5, 6]).unwrap(), [4, 5, 6]);
    }

    #[test]
    fn try_collect_equals_collect() {
        assert_eq!(try_collect(0..1000).unwrap(), (0..1000).collect::<Vec<_>>());
        let filtered = (0..1000).filter(|x| x % 3 == 0);
        assert_eq!(
            try_collect(filtered.clone()).unwrap(),
            filtered.collect::<Vec<_>>()
        );
    }

    #[test]
    fn try_push_appends_past_capacity() {
        let mut v = Vec::new();
        for i in 0..100u8 {
            try_push(&mut v, i).unwrap();
        }
        assert_eq!(v, (0..100).collect::<Vec<_>>());
    }
}
