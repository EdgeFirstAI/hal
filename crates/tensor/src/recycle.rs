// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Host-memory tensors whose buffers return to a [`TensorRecycler`] when the tensors are
//! dropped.

use crate::error::Result;
use crate::{Element, Tensor};
use std::sync::{Arc, Mutex};

/// Buffers a recycler keeps at most.
#[cfg(not(edgefirst_tensor_dynamic))]
const KEPT_BUFFERS: usize = 2;

#[derive(Debug, Default)]
struct Kept {
    free: Mutex<Vec<Vec<u64>>>,
}

/// Keeps the buffers of dropped tensors for the tensors it makes next.
///
/// A tensor from [`tensor_from_slice`](Self::tensor_from_slice) owns its buffer until it is
/// dropped; the buffer then returns to the recycler, which keeps at most two and frees them
/// when it is dropped. A tensor that outlives its recycler frees its own buffer. Clones share
/// the kept buffers. On the dynamic tensor backend every tensor is allocated and nothing is
/// kept.
#[derive(Debug, Clone, Default)]
pub struct TensorRecycler {
    kept: Arc<Kept>,
}

impl TensorRecycler {
    /// A recycler holding no buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of buffers held for later tensors.
    pub fn kept_buffers(&self) -> usize {
        self.kept.free.lock().map_or(0, |free| free.len())
    }

    /// Frees the held buffers. Tensors already made keep theirs.
    pub fn release(&self) {
        if let Ok(mut free) = self.kept.free.lock() {
            free.clear();
            free.shrink_to_fit();
        }
    }

    /// A host-memory tensor of `shape` holding a copy of `values`, in a held buffer when one
    /// is large enough.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShape`](crate::Error::InvalidShape) if `values.len()` is not `shape`'s
    /// element count, [`Error::InvalidSize`](crate::Error::InvalidSize) if `shape` is empty,
    /// and [`Error::AllocationFailed`](crate::Error::AllocationFailed) when a buffer cannot be
    /// allocated.
    pub fn tensor_from_slice<T: Element + Copy>(
        &self,
        values: &[T],
        shape: &[usize],
    ) -> Result<Tensor<T>> {
        #[cfg(not(edgefirst_tensor_dynamic))]
        if let Some(tensor) = self.lend(values, shape)? {
            return Ok(tensor);
        }
        Tensor::<T>::from_slice(values, shape)
    }

    /// [`Self::tensor_from_slice`] in a lent buffer; `None` for an empty `values`, a `shape`
    /// of another element count or an element the buffers cannot align.
    #[cfg(not(edgefirst_tensor_dynamic))]
    fn lend<T: Element + Copy>(&self, values: &[T], shape: &[usize]) -> Result<Option<Tensor<T>>> {
        let bytes = std::mem::size_of_val(values);
        let fits = std::mem::align_of::<T>() <= std::mem::align_of::<u64>()
            && shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(values.len());
        if bytes == 0 || !fits {
            return Ok(None);
        }
        let words = bytes.div_ceil(std::mem::size_of::<u64>());
        let mut buffer = match self.kept.free.lock() {
            Ok(mut free) => match free.iter().position(|b| b.capacity() >= words) {
                Some(at) => free.swap_remove(at),
                None => free.pop().unwrap_or_default(),
            },
            Err(_) => Vec::new(),
        };
        buffer.clear();
        buffer
            .try_reserve_exact(words)
            .map_err(|_| crate::Error::AllocationFailed { bytes })?;
        let ptr = buffer.as_mut_ptr().cast::<T>();
        // SAFETY: the buffer holds at least `bytes` bytes, aligned for `T`, and does not
        // overlap `values`.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), ptr, values.len()) };
        let lease = Lease {
            words: buffer,
            kept: Arc::downgrade(&self.kept),
        };
        // SAFETY: `ptr` is valid for `values.len()` initialized elements until `lease`, which
        // owns the buffer, is dropped with the tensor's backing.
        let tensor = unsafe { Tensor::<T>::from_foreign(ptr, shape, Some(Box::new(lease)), None) }?;
        Ok(Some(tensor))
    }
}

/// A buffer lent to a tensor, returned to its recycler when the tensor is dropped.
#[cfg(not(edgefirst_tensor_dynamic))]
struct Lease {
    words: Vec<u64>,
    kept: std::sync::Weak<Kept>,
}

#[cfg(not(edgefirst_tensor_dynamic))]
impl Drop for Lease {
    fn drop(&mut self) {
        let Some(kept) = self.kept.upgrade() else {
            return;
        };
        let Ok(mut free) = kept.free.lock() else {
            return;
        };
        if free.len() < KEPT_BUFFERS && free.try_reserve(1).is_ok() {
            free.push(std::mem::take(&mut self.words));
        }
    }
}

#[cfg(all(test, not(edgefirst_tensor_dynamic)))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::{TensorMapTrait, TensorMemory, TensorTrait};

    fn address<T: Element + Copy>(tensor: &Tensor<T>) -> usize {
        tensor.map().unwrap().as_slice().as_ptr() as usize
    }

    #[test]
    fn a_dropped_tensor_lends_its_buffer_to_the_next_one() {
        let recycler = TensorRecycler::new();
        let first: Vec<i8> = (0..96).map(|v| v as i8).collect();
        let tensor = recycler.tensor_from_slice(&first, &[4, 4, 6]).unwrap();
        assert_eq!(tensor.memory(), TensorMemory::Mem);
        assert_eq!(tensor.shape(), &[4, 4, 6]);
        assert_eq!(tensor.map().unwrap().as_slice(), &first[..]);
        let held = address(&tensor);
        let second: Vec<f32> = (0..12).map(|v| v as f32 * 0.5).collect();
        let other = recycler.tensor_from_slice(&second, &[2, 6]).unwrap();
        assert_ne!(address(&other), held);
        assert_eq!(tensor.map().unwrap().as_slice(), &first[..]);
        drop(tensor);
        assert_eq!(recycler.kept_buffers(), 1);
        let again = recycler.tensor_from_slice(&second, &[3, 4]).unwrap();
        assert_eq!(address(&again), held);
        assert_eq!(again.map().unwrap().as_slice(), &second[..]);
        assert_eq!(other.map().unwrap().as_slice(), &second[..]);
        drop(recycler);
        assert_eq!(again.map().unwrap().as_slice(), &second[..]);
    }

    #[test]
    fn a_recycler_keeps_a_bounded_number_of_buffers_and_releases_them() {
        let recycler = TensorRecycler::new();
        let values = [7u8; 64];
        let tensors: Vec<_> = (0..KEPT_BUFFERS + 2)
            .map(|_| recycler.tensor_from_slice(&values, &[64]).unwrap())
            .collect();
        drop(tensors);
        assert_eq!(recycler.kept_buffers(), KEPT_BUFFERS);
        assert_eq!(recycler.clone().kept_buffers(), KEPT_BUFFERS);
        recycler.release();
        assert_eq!(recycler.kept_buffers(), 0);
    }

    #[test]
    fn shapes_are_checked_and_empty_tensors_are_allocated() {
        let recycler = TensorRecycler::new();
        assert!(recycler
            .tensor_from_slice(&[1i8, 2, 3, 4], &[3, 2])
            .is_err());
        let empty = recycler.tensor_from_slice::<i8>(&[], &[0, 2]).unwrap();
        assert_eq!(empty.shape(), &[0, 2]);
        drop(empty);
        assert_eq!(recycler.kept_buffers(), 0);
    }
}
