// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Fallible allocation returning [`TrackerError::AllocationFailed`] with the
//! requested size in bytes, `usize::MAX` when the size overflows.

use crate::TrackerError;

/// The error for a request of `len` elements of `T`.
pub(crate) fn failed<T>(len: usize) -> TrackerError {
    TrackerError::AllocationFailed {
        bytes: len.saturating_mul(std::mem::size_of::<T>()),
    }
}

/// An empty `Vec` with room for at least `capacity` elements.
pub(crate) fn try_vec_with_capacity<T>(capacity: usize) -> Result<Vec<T>, TrackerError> {
    let mut v = Vec::new();
    v.try_reserve_exact(capacity)
        .map_err(|_| failed::<T>(capacity))?;
    Ok(v)
}

/// A `Vec` of `len` clones of `value`.
pub(crate) fn try_vec_filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, TrackerError> {
    let mut v = try_vec_with_capacity(len)?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.resize(len, value);
    Ok(v)
}

/// Collects `iter` into a `Vec`, reserving the iterator's lower size bound
/// first and growing before each push past capacity.
pub(crate) fn try_collect<T>(iter: impl IntoIterator<Item = T>) -> Result<Vec<T>, TrackerError> {
    let iter = iter.into_iter();
    let mut v = try_vec_with_capacity(iter.size_hint().0)?;
    for item in iter {
        if v.len() == v.capacity() {
            v.try_reserve(1)
                .map_err(|_| failed::<T>(v.len().saturating_add(1)))?;
        }
        v.push(item);
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_vec_with_capacity_reserves_and_refuses_an_impossible_capacity() {
        let v = try_vec_with_capacity::<u16>(100).unwrap();
        assert!(v.is_empty());
        assert!(v.capacity() >= 100);
        assert_eq!(
            try_vec_with_capacity::<u8>(usize::MAX),
            Err(TrackerError::AllocationFailed { bytes: usize::MAX })
        );
    }

    #[test]
    fn try_vec_filled_holds_len_copies() {
        assert_eq!(try_vec_filled(4, 7u8).unwrap(), vec![7; 4]);
        assert!(try_vec_filled(0, 7u8).unwrap().is_empty());
    }

    #[test]
    fn try_collect_equals_collect() {
        let filtered = (0..1000).filter(|x| x % 3 == 0);
        assert_eq!(
            try_collect(filtered.clone()).unwrap(),
            filtered.collect::<Vec<_>>()
        );
    }

    #[test]
    fn failed_reports_bytes_saturating() {
        assert_eq!(
            failed::<u32>(3),
            TrackerError::AllocationFailed { bytes: 12 }
        );
        assert_eq!(
            failed::<u32>(usize::MAX),
            TrackerError::AllocationFailed { bytes: usize::MAX }
        );
    }
}
