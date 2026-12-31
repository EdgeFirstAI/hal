// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Host-memory tensors whose buffers return to a [`TensorRecycler`] when the tensors are
//! dropped.

use crate::error::Result;
use crate::{Element, Tensor};
use std::sync::{Arc, Mutex};

/// Buffers a recycler keeps at most.
const KEPT_BUFFERS: usize = 2;

#[derive(Debug, Default)]
struct Kept {
    /// One slot per held buffer; a slot without storage is empty.
    free: Mutex<[Vec<u64>; KEPT_BUFFERS]>,
}

/// Keeps the buffers of dropped tensors for the tensors it makes next.
///
/// A tensor from [`tensor_from_slice`](Self::tensor_from_slice) or
/// [`tensor_zeroed`](Self::tensor_zeroed) owns its buffer until it is dropped; the buffer then
/// returns to the recycler, which keeps at most two and frees them when it is dropped. A
/// request larger than every held buffer frees the smallest held one and allocates a new
/// buffer. A tensor that outlives its recycler frees its own buffer. Clones share the kept
/// buffers. On the dynamic tensor backend every tensor is allocated and nothing is kept.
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
        self.kept
            .free
            .lock()
            .map_or(0, |free| free.iter().filter(|b| b.capacity() > 0).count())
    }

    /// Frees the held buffers. Tensors already made keep theirs.
    pub fn release(&self) {
        if let Ok(mut free) = self.kept.free.lock() {
            *free = Default::default();
        }
    }

    /// A host-memory tensor of `shape` holding a copy of `values`, in a held buffer when one
    /// is large enough. Its buffer returns to the recycler when the tensor is dropped.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShape`](crate::Error::InvalidShape) if `values.len()` is not `shape`'s
    /// element count, [`Error::InvalidSize`](crate::Error::InvalidSize) if `shape` is empty,
    /// and [`Error::AllocationFailed`](crate::Error::AllocationFailed) when a buffer cannot be
    /// allocated; the held buffers are then unchanged.
    pub fn tensor_from_slice<T: Element + Copy>(
        &self,
        values: &[T],
        shape: &[usize],
    ) -> Result<Tensor<T>> {
        #[cfg(not(edgefirst_tensor_dynamic))]
        if shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) == Some(values.len()) {
            // SAFETY: the buffer holds `values.len()` elements and does not overlap `values`.
            let fill = |ptr: *mut T| unsafe {
                std::ptr::copy_nonoverlapping(values.as_ptr(), ptr, values.len());
            };
            if let Some(tensor) = self.lend(values.len(), shape, fill)? {
                return Ok(tensor);
            }
        }
        Tensor::<T>::from_slice(values, shape)
    }

    /// A host-memory tensor of `shape` with every element zero, in a held buffer when one is
    /// large enough. Its buffer returns to the recycler when the tensor is dropped.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSize`](crate::Error::InvalidSize) if `shape` is empty, and
    /// [`Error::AllocationFailed`](crate::Error::AllocationFailed) when a buffer cannot be
    /// allocated; the held buffers are then unchanged.
    pub fn tensor_zeroed<T: Element>(&self, shape: &[usize]) -> Result<Tensor<T>> {
        #[cfg(not(edgefirst_tensor_dynamic))]
        if let Some(len) = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) {
            // SAFETY: the buffer holds `len` elements, and all-zero bytes are every element
            // type's zero.
            let fill = |ptr: *mut T| unsafe { std::ptr::write_bytes(ptr, 0, len) };
            if let Some(tensor) = self.lend(len, shape, fill)? {
                return Ok(tensor);
            }
        }
        Tensor::<T>::new(shape, Some(crate::TensorMemory::Mem), None)
    }

    /// A tensor of `shape`'s `len` elements in a lent buffer that `fill` initializes; `None`
    /// for no elements, an empty `shape` or an element the buffers cannot align.
    #[cfg(not(edgefirst_tensor_dynamic))]
    fn lend<T: Element>(
        &self,
        len: usize,
        shape: &[usize],
        fill: impl FnOnce(*mut T),
    ) -> Result<Option<Tensor<T>>> {
        let Some(bytes) = len.checked_mul(std::mem::size_of::<T>()) else {
            return Err(crate::Error::AllocationFailed { bytes: usize::MAX });
        };
        if bytes == 0 || shape.is_empty() || std::mem::align_of::<T>() > std::mem::align_of::<u64>()
        {
            return Ok(None);
        }
        let mut buffer = self.kept.buffer(bytes)?;
        let ptr = buffer.as_mut_ptr().cast::<T>();
        fill(ptr);
        let lease = Lease {
            words: buffer,
            kept: Arc::downgrade(&self.kept),
        };
        // SAFETY: `ptr` is valid for `len` initialized elements until `lease`, which owns the
        // buffer, is dropped with the tensor's backing.
        let tensor = unsafe { Tensor::<T>::from_foreign(ptr, shape, Some(Box::new(lease)), None) }?;
        Ok(Some(tensor))
    }
}

#[cfg(not(edgefirst_tensor_dynamic))]
impl Kept {
    /// An empty buffer with room for `bytes` bytes: a held one when it is large enough, or a
    /// new one that replaces a smaller held one. The held buffers are unchanged on error.
    fn buffer(&self, bytes: usize) -> Result<Vec<u64>> {
        let words = bytes.div_ceil(std::mem::size_of::<u64>());
        let mut free = self.free.lock().ok();
        let slots = free.as_deref_mut().map(|slots| &mut slots[..]);
        let slots = slots.unwrap_or_default();
        if let Some(slot) = slots.iter_mut().find(|b| b.capacity() >= words) {
            let mut buffer = std::mem::take(slot);
            buffer.clear();
            return Ok(buffer);
        }
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(words)
            .map_err(|_| crate::Error::AllocationFailed { bytes })?;
        let smallest = slots
            .iter_mut()
            .filter(|b| b.capacity() > 0)
            .min_by_key(|b| b.capacity());
        if let Some(slot) = smallest {
            *slot = Vec::new();
        }
        Ok(buffer)
    }

    /// Holds `buffer` in an empty slot, or frees it when every slot is taken.
    fn hold(&self, buffer: Vec<u64>) {
        if let Ok(mut free) = self.free.lock() {
            if let Some(slot) = free.iter_mut().find(|b| b.capacity() == 0) {
                *slot = buffer;
            }
        }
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
        if let Some(kept) = self.kept.upgrade() {
            kept.hold(std::mem::take(&mut self.words));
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
    fn a_buffer_that_cannot_grow_stays_held() {
        let recycler = TensorRecycler::new();
        drop(recycler.tensor_from_slice(&[5u8; 4096], &[4096]).unwrap());
        assert_eq!(recycler.kept_buffers(), 1);
        let refused = recycler.kept.buffer(usize::MAX - 7);
        assert!(matches!(
            refused,
            Err(crate::Error::AllocationFailed { bytes }) if bytes == usize::MAX - 7
        ));
        assert_eq!(recycler.kept_buffers(), 1);
        let tensor = recycler.tensor_from_slice(&[6u8; 4096], &[4096]).unwrap();
        assert_eq!(recycler.kept_buffers(), 0);
        assert!(tensor.map().unwrap().as_slice().iter().all(|&v| v == 6));
        let other = recycler.tensor_from_slice(&[7u8; 64], &[64]).unwrap();
        let held = [address(&tensor), address(&other)];
        drop((tensor, other));
        assert_eq!(recycler.kept_buffers(), KEPT_BUFFERS);
        assert!(recycler.kept.buffer(usize::MAX - 7).is_err());
        assert_eq!(recycler.kept_buffers(), KEPT_BUFFERS);
        let again = recycler.tensor_from_slice(&[8u8; 4096], &[4096]).unwrap();
        assert_eq!(address(&again), held[0]);
    }

    #[test]
    fn a_larger_request_replaces_the_smallest_held_buffer() {
        for large_first in [true, false] {
            let recycler = TensorRecycler::new();
            let large = recycler.tensor_from_slice(&[1u8; 4096], &[4096]).unwrap();
            let small = recycler.tensor_from_slice(&[2u8; 64], &[64]).unwrap();
            let kept = address(&large);
            if large_first {
                drop(large);
                drop(small);
            } else {
                drop(small);
                drop(large);
            }
            assert_eq!(recycler.kept_buffers(), KEPT_BUFFERS);
            let larger = recycler.tensor_from_slice(&[3u8; 8192], &[8192]).unwrap();
            assert_eq!(recycler.kept_buffers(), 1, "large first {large_first}");
            let again = recycler.tensor_from_slice(&[4u8; 4096], &[4096]).unwrap();
            assert_eq!(address(&again), kept, "large first {large_first}");
            assert_eq!(recycler.kept_buffers(), 0);
            assert!(larger.map().unwrap().as_slice().iter().all(|&v| v == 3));
        }
    }

    #[test]
    fn a_zeroed_tensor_clears_the_buffer_it_is_lent() {
        let recycler = TensorRecycler::new();
        let first = recycler.tensor_from_slice(&[0x55u8; 96], &[96]).unwrap();
        let held = address(&first);
        drop(first);
        let zeroed = recycler.tensor_zeroed::<f32>(&[2, 3, 4]).unwrap();
        assert_eq!(address(&zeroed), held);
        assert_eq!(zeroed.shape(), &[2, 3, 4]);
        assert!(zeroed.map().unwrap().as_slice().iter().all(|&v| v == 0.0));
        let empty = recycler.tensor_zeroed::<i8>(&[0, 4]).unwrap();
        assert_eq!(empty.shape(), &[0, 4]);
        assert!(recycler.tensor_zeroed::<i8>(&[]).is_err());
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
