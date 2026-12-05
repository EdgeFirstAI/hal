// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Fallible allocation.
//!
//! Every function returns [`KernelError::AllocationFailed`] carrying the
//! requested size in bytes when the allocator refuses the request or the size
//! overflows `usize`. An overflowed size is reported as `usize::MAX`.

use crate::error::{KernelError, Result};

/// The error for a request of `len` elements of `T`.
fn failed<T>(len: usize) -> KernelError {
    KernelError::AllocationFailed {
        bytes: len.saturating_mul(std::mem::size_of::<T>()),
    }
}

/// An empty `Vec` with room for at least `capacity` elements.
///
/// # Errors
///
/// [`KernelError::AllocationFailed`] with `capacity * size_of::<T>()` bytes.
pub(crate) fn try_vec_with_capacity<T>(capacity: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(capacity)
        .map_err(|_| failed::<T>(capacity))?;
    Ok(v)
}

/// A `Vec` of `len` clones of `value`.
///
/// # Errors
///
/// [`KernelError::AllocationFailed`] with `len * size_of::<T>()` bytes.
pub(crate) fn try_vec_filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut v = try_vec_with_capacity(len)?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.resize(len, value);
    Ok(v)
}

/// A `Vec` holding a clone of every element of `src`.
///
/// # Errors
///
/// [`KernelError::AllocationFailed`] with the byte size of `src`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn try_to_vec<T: Clone>(src: &[T]) -> Result<Vec<T>> {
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
/// [`KernelError::AllocationFailed`] with the byte size of the length that
/// could not be reserved.
pub(crate) fn try_collect<T>(iter: impl IntoIterator<Item = T>) -> Result<Vec<T>> {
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
/// [`KernelError::AllocationFailed`] with the byte size of `v.len() + 1`
/// elements.
fn try_push<T>(v: &mut Vec<T>, value: T) -> Result<()> {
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
    use crate::KernelError;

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
            Err(KernelError::AllocationFailed { bytes: usize::MAX })
        ));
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
