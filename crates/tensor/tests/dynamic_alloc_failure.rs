// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The `dynamic` backend under a refusing allocator, and the library's
//! `ENOMEM` reaching Rust as [`Error::AllocationFailed`] with its size.
//!
//! # Running this file
//!
//! The test binary links against `libedgefirst_tensor`; build it first:
//!
//! ```sh
//! make test-tensor-dynamic
//! ```

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(edgefirst_tensor_dynamic)]

use edgefirst_alloc_fault::{fail_allocations_from, FailingAllocator, THRESHOLD};
use edgefirst_tensor::{
    CpuAccess, DType, Error, PixelFormat, Quantization, TensorDyn, TensorMemory,
};

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

/// Channels whose `f32` scales alone reach [`THRESHOLD`].
const CHANNELS: usize = THRESHOLD / 4;

#[test]
fn a_refused_quantization_read_caches_nothing_and_a_retry_reads_it() {
    let _held = fail_allocations_from(usize::MAX);
    let scales: Vec<f32> = (0..CHANNELS).map(|i| 0.5 + i as f32 / 1024.0).collect();
    let zero_points: Vec<i32> = (0..CHANNELS).map(|i| (i % 7) as i32 - 3).collect();
    let q = Quantization::per_channel(scales, zero_points, 0).expect("per-channel");
    let mut tensor =
        TensorDyn::new(&[CHANNELS, 2], DType::I8, Some(TensorMemory::Mem), None).expect("tensor");
    tensor.set_quantization(q.clone()).expect("set");
    // SAFETY: `into_raw` yields the owned handle, which `from_raw` adopts
    // without its cached quantization.
    let tensor = unsafe { TensorDyn::from_raw(tensor.into_raw()) };
    drop(_held);

    {
        let _armed = fail_allocations_from(THRESHOLD);
        match tensor.quantization() {
            Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, CHANNELS * 4),
            other => panic!("expected AllocationFailed, got {other:?}"),
        }
    }
    let _held = fail_allocations_from(usize::MAX);
    assert_eq!(tensor.quantization().expect("disarmed"), Some(&q));
}

#[test]
fn the_library_enomem_is_allocation_failed_with_its_size() {
    const BYTES: usize = 1 << 50;
    let _held = fail_allocations_from(usize::MAX);
    match TensorDyn::new(&[BYTES], DType::U8, Some(TensorMemory::Mem), None) {
        Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, BYTES),
        other => panic!("builder: expected AllocationFailed, got {:?}", other.err()),
    }
    match TensorDyn::image(
        1 << 24,
        1 << 24,
        PixelFormat::Rgba,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    ) {
        Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, 1 << 50),
        other => panic!("image: expected AllocationFailed, got {:?}", other.err()),
    }
    let mut small =
        TensorDyn::new(&[4, 4], DType::U8, Some(TensorMemory::Mem), None).expect("tensor");
    match small.reshape(&[3]) {
        Err(Error::AllocationFailed { .. }) | Ok(()) => {
            panic!("a 16-element tensor reshaped to 3 elements")
        }
        Err(_) => {}
    }
}
