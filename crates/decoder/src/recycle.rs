// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The recycler the prototype tensors of the decode running on the calling thread come from.

use std::cell::RefCell;

use edgefirst_tensor::{Element, Tensor, TensorRecycler};

thread_local! {
    static CURRENT: RefCell<Option<TensorRecycler>> = const { RefCell::new(None) };
}

/// Restores the calling thread's previous recycler when dropped.
pub(crate) struct Scope(Option<TensorRecycler>);

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.with(|current| current.replace(self.0.take()));
    }
}

/// Makes `recycler` the one [`tensor_from_slice`] draws from on the calling thread until the
/// returned scope is dropped.
pub(crate) fn enter(recycler: &TensorRecycler) -> Scope {
    Scope(CURRENT.with(|current| current.replace(Some(recycler.clone()))))
}

/// A host-memory tensor of `shape` holding a copy of `values` from the calling thread's
/// recycler; `None` without one, when the caller allocates the tensor.
///
/// # Errors
/// The errors of [`TensorRecycler::tensor_from_slice`].
pub(crate) fn tensor_from_slice<T: Element + Copy>(
    values: &[T],
    shape: &[usize],
) -> edgefirst_tensor::Result<Option<Tensor<T>>> {
    let Some(recycler) = CURRENT.with(|current| current.borrow().clone()) else {
        return Ok(None);
    };
    recycler.tensor_from_slice(values, shape).map(Some)
}

/// A host-memory tensor of `shape` with every element zero, from the calling thread's recycler
/// when it has one.
///
/// # Errors
/// The errors of [`TensorRecycler::tensor_zeroed`].
pub(crate) fn tensor_zeroed<T: Element>(shape: &[usize]) -> edgefirst_tensor::Result<Tensor<T>> {
    match CURRENT.with(|current| current.borrow().clone()) {
        Some(recycler) => recycler.tensor_zeroed(shape),
        None => Tensor::<T>::new(shape, Some(edgefirst_tensor::TensorMemory::Mem), None),
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use edgefirst_tensor::{TensorMapTrait, TensorTrait};

    #[test]
    fn tensors_come_from_the_recycler_in_scope() {
        let values = [1i8, 2, 3, 4];
        assert!(tensor_from_slice(&values, &[2, 2]).unwrap().is_none());
        let (outer, inner) = (TensorRecycler::new(), TensorRecycler::new());
        let _outer = enter(&outer);
        {
            let _inner = enter(&inner);
            let tensor = tensor_from_slice(&values, &[2, 2]).unwrap().unwrap();
            assert_eq!(tensor.map().unwrap().as_slice(), &values[..]);
            assert!(tensor_from_slice(&values, &[3, 2]).is_err());
        }
        let tensor = tensor_from_slice(&values, &[4]).unwrap().unwrap();
        assert_eq!(tensor.shape(), &[4]);
    }
}
