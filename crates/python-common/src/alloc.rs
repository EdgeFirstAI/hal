// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Fallible allocation and allocation-failure errors.
//!
//! Every helper raises `MemoryError` naming the requested size in bytes when
//! the allocator refuses the request or the size overflows `usize`. An
//! overflowed size is reported as `usize::MAX`.

use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyMemoryError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PySequence, PyString};
use pyo3::Borrowed;

/// `MemoryError` for a failed allocation of `bytes` bytes.
pub fn memory_error(bytes: usize) -> PyErr {
    PyMemoryError::new_err(format!("cannot allocate {bytes} bytes"))
}

/// `MemoryError` for a request of `len` elements of `T`.
fn failed<T>(len: usize) -> PyErr {
    memory_error(len.saturating_mul(std::mem::size_of::<T>()))
}

/// An empty `Vec` with room for at least `capacity` elements.
///
/// # Errors
///
/// `MemoryError` with `capacity * size_of::<T>()` bytes.
pub fn try_vec_with_capacity<T>(capacity: usize) -> PyResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(capacity)
        .map_err(|_| failed::<T>(capacity))?;
    Ok(v)
}

/// A `Vec` of `len` clones of `value`.
///
/// # Errors
///
/// `MemoryError` with `len * size_of::<T>()` bytes.
pub fn try_vec_filled<T: Clone>(len: usize, value: T) -> PyResult<Vec<T>> {
    let mut v = try_vec_with_capacity(len)?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.resize(len, value);
    Ok(v)
}

/// Appends `value` to `v`.
///
/// # Errors
///
/// `MemoryError` with the byte size of `v.len() + 1` elements.
pub fn try_push<T>(v: &mut Vec<T>, value: T) -> PyResult<()> {
    if v.len() == v.capacity() {
        v.try_reserve(1)
            .map_err(|_| failed::<T>(v.len().saturating_add(1)))?;
    }
    v.push(value);
    Ok(())
}

/// Collects `iter` into a `Vec`, reserving the iterator's lower size bound
/// first and growing before each push past capacity.
///
/// # Errors
///
/// `MemoryError` with the byte size of the length that could not be reserved.
pub fn try_collect<T>(iter: impl IntoIterator<Item = T>) -> PyResult<Vec<T>> {
    let iter = iter.into_iter();
    let mut v = try_vec_with_capacity(iter.size_hint().0)?;
    for item in iter {
        try_push(&mut v, item)?;
    }
    Ok(v)
}

/// Collects an iterator of results into a `Vec`, stopping at the first error.
///
/// # Errors
///
/// The first error of `iter`, or `MemoryError` as [`try_collect`].
pub fn try_collect_results<T, E: From<PyErr>>(
    iter: impl IntoIterator<Item = Result<T, E>>,
) -> Result<Vec<T>, E> {
    let iter = iter.into_iter();
    let mut v = try_vec_with_capacity(iter.size_hint().0)?;
    for item in iter {
        try_push(&mut v, item?)?;
    }
    Ok(v)
}

/// Appends a clone of every element of `src` to `v`. `v` is unchanged on
/// error.
///
/// # Errors
///
/// `MemoryError` with the byte size of the combined length.
pub fn try_extend_from_slice<T: Clone>(v: &mut Vec<T>, src: &[T]) -> PyResult<()> {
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
/// `MemoryError` with the byte size of `src`.
pub fn try_to_vec<T: Clone>(src: &[T]) -> PyResult<Vec<T>> {
    let mut v = try_vec_with_capacity(src.len())?;
    #[allow(clippy::disallowed_methods, reason = "capacity reserved above")]
    v.extend_from_slice(src);
    Ok(v)
}

/// The strings of `items` joined by `sep`.
///
/// # Errors
///
/// `MemoryError` with the joined length in bytes.
pub fn try_join<S: AsRef<str>>(items: &[S], sep: &str) -> PyResult<String> {
    let len = items.iter().map(|s| s.as_ref().len()).fold(
        sep.len().saturating_mul(items.len().saturating_sub(1)),
        usize::saturating_add,
    );
    let mut out = String::new();
    out.try_reserve_exact(len).map_err(|_| memory_error(len))?;
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(sep);
        }
        out.push_str(s.as_ref());
    }
    Ok(out)
}

/// A `bytes` object holding a copy of `data`.
///
/// # Errors
///
/// `MemoryError` when Python cannot allocate it.
pub fn py_bytes<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, data.len(), |buf| {
        buf.copy_from_slice(data);
        Ok(())
    })
}

/// A sequence argument extracted into a `Vec`, as PyO3 extracts `Vec<T>`,
/// with fallible allocation.
///
/// Accepts any object passing `PySequence_Check` except `str`.
///
/// # Errors
///
/// `TypeError` for a `str` or a non-sequence, the element's extraction error,
/// or `MemoryError` when the `Vec` cannot be allocated.
#[derive(Debug)]
pub struct SeqArg<T>(pub Vec<T>);

impl<T> Default for SeqArg<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<'py, T: FromPyObjectOwned<'py>> FromPyObject<'_, 'py> for SeqArg<T> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err("Can't extract `str` to `Vec`"));
        }
        let seq = obj.cast::<PySequence>()?;
        let mut v = try_vec_with_capacity(seq.len().unwrap_or(0))?;
        for item in obj.try_iter()? {
            try_push(&mut v, item?.extract::<T>().map_err(Into::into)?)?;
        }
        Ok(Self(v))
    }
}

impl<T> std::ops::Deref for SeqArg<T> {
    type Target = Vec<T>;

    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T> IntoIterator for SeqArg<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a SeqArg<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// The size in bytes of the allocation an error reports as failed.
pub trait AllocationFailure {
    /// `Some(bytes)` when the error is an allocation failure, else `None`.
    fn allocation_bytes(&self) -> Option<usize>;
}

/// `MemoryError` when `err` is an allocation failure, else `other(err)`.
pub fn memory_error_or<E: AllocationFailure>(err: E, other: impl FnOnce(E) -> PyErr) -> PyErr {
    match err.allocation_bytes() {
        Some(bytes) => memory_error(bytes),
        None => other(err),
    }
}

#[cfg(feature = "tensor")]
impl AllocationFailure for edgefirst_tensor::Error {
    fn allocation_bytes(&self) -> Option<usize> {
        match self {
            edgefirst_tensor::Error::AllocationFailed { bytes } => Some(*bytes),
            _ => None,
        }
    }
}

#[cfg(feature = "image")]
impl AllocationFailure for edgefirst_image::Error {
    fn allocation_bytes(&self) -> Option<usize> {
        match self {
            edgefirst_image::Error::AllocationFailed { bytes } => Some(*bytes),
            edgefirst_image::Error::Tensor(e) => e.allocation_bytes(),
            #[cfg(feature = "codec")]
            edgefirst_image::Error::Codec(e) => e.allocation_bytes(),
            _ => None,
        }
    }
}

#[cfg(feature = "codec")]
impl AllocationFailure for edgefirst_codec::CodecError {
    fn allocation_bytes(&self) -> Option<usize> {
        match self {
            edgefirst_codec::CodecError::AllocationFailed { bytes } => Some(*bytes),
            edgefirst_codec::CodecError::Tensor(e) => e.allocation_bytes(),
            _ => None,
        }
    }
}

#[cfg(feature = "decoder")]
impl AllocationFailure for edgefirst_decoder::DecoderError {
    fn allocation_bytes(&self) -> Option<usize> {
        match self {
            edgefirst_decoder::DecoderError::AllocationFailed { bytes } => Some(*bytes),
            edgefirst_decoder::DecoderError::Tensor(e) => e.allocation_bytes(),
            _ => None,
        }
    }
}

#[cfg(feature = "decoder")]
impl AllocationFailure for edgefirst_decoder::model_config::ModelConfigError {
    fn allocation_bytes(&self) -> Option<usize> {
        match self {
            edgefirst_decoder::model_config::ModelConfigError::Schema(e) => e.allocation_bytes(),
            _ => None,
        }
    }
}

#[cfg(feature = "kernels")]
impl AllocationFailure for edgefirst_kernels::KernelError {
    fn allocation_bytes(&self) -> Option<usize> {
        match self {
            edgefirst_kernels::KernelError::AllocationFailed { bytes } => Some(*bytes),
            _ => None,
        }
    }
}

#[cfg(feature = "tracker")]
impl AllocationFailure for edgefirst_tracker::TrackerError {
    fn allocation_bytes(&self) -> Option<usize> {
        match self {
            edgefirst_tracker::TrackerError::AllocationFailed { bytes } => Some(*bytes),
            _ => None,
        }
    }
}

#[cfg(all(test, feature = "image", feature = "codec"))]
mod tests {
    use super::AllocationFailure;
    use edgefirst_codec::CodecError;

    #[test]
    fn image_error_reports_a_codec_allocation_failure() {
        let e = edgefirst_image::Error::Codec(CodecError::AllocationFailed { bytes: 42 });
        assert_eq!(e.allocation_bytes(), Some(42));
        let e = edgefirst_image::Error::Codec(CodecError::Tensor(
            edgefirst_tensor::Error::AllocationFailed { bytes: 43 },
        ));
        assert_eq!(e.allocation_bytes(), Some(43));
        let e = edgefirst_image::Error::Codec(CodecError::Tensor(
            edgefirst_tensor::Error::InvalidSize(3),
        ));
        assert_eq!(e.allocation_bytes(), None);
    }
}
