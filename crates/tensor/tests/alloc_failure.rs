// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Tensor creation under a refusing allocator returns
//! [`Error::AllocationFailed`] and the process continues.
//!
//! Every test holds the allocator's arming lock for its whole body: armed at
//! [`THRESHOLD`] for the refused calls, armed at `usize::MAX` (which refuses
//! nothing) for the repeats that must succeed.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_alloc_fault::{fail_allocations_from, FailingAllocator, THRESHOLD};
use edgefirst_tensor::alloc::{
    try_collect, try_extend_from_slice, try_push, try_resize, try_vec_with_capacity,
};
use edgefirst_tensor::scratch::{ScratchImage, ScratchVec};
use edgefirst_tensor::{
    CpuAccess, DType, Error, PixelFormat, Quantization, Tensor, TensorDyn, TensorMemory,
    TensorTrait,
};

#[global_allocator]
static ALLOCATOR: FailingAllocator = FailingAllocator;

/// Asserts `result` is an allocation failure of at least `at_least` bytes.
fn assert_allocation_failed<T>(result: Result<T, Error>, at_least: usize) {
    match result {
        Err(Error::AllocationFailed { bytes }) => assert!(
            bytes >= at_least,
            "{bytes} bytes reported, expected at least {at_least}"
        ),
        Err(other) => panic!("expected AllocationFailed, got {other:?}"),
        Ok(_) => panic!("expected AllocationFailed, got a tensor"),
    }
}

#[test]
fn mem_tensor_new_reports_allocation_failure() {
    {
        let _armed = fail_allocations_from(THRESHOLD);
        assert_allocation_failed(
            Tensor::<u8>::new(&[1 << 20], Some(TensorMemory::Mem), None),
            1 << 20,
        );
    }
    let _held = fail_allocations_from(usize::MAX);
    let t = Tensor::<u8>::new(&[1 << 20], Some(TensorMemory::Mem), None).expect("disarmed");
    assert_eq!(t.size(), 1 << 20);
    assert!(t.map().expect("map").iter().all(|&b| b == 0));
}

#[test]
fn mem_image_reports_allocation_failure() {
    const BYTES: usize = 1920 * 1080 * 4;
    {
        let _armed = fail_allocations_from(THRESHOLD);
        assert_allocation_failed(
            Tensor::<u8>::image(
                1920,
                1080,
                PixelFormat::Rgba,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            ),
            BYTES,
        );
    }
    let _held = fail_allocations_from(usize::MAX);
    let t = Tensor::<u8>::image(
        1920,
        1080,
        PixelFormat::Rgba,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("disarmed");
    assert_eq!(t.size(), BYTES);
}

#[test]
fn dyn_image_reports_allocation_failure() {
    {
        let _armed = fail_allocations_from(THRESHOLD);
        assert_allocation_failed(
            TensorDyn::image(
                1920,
                1080,
                PixelFormat::Rgba,
                DType::U8,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            ),
            1920 * 1080 * 4,
        );
    }
    let _held = fail_allocations_from(usize::MAX);
    let t = TensorDyn::image(
        1920,
        1080,
        PixelFormat::Rgba,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("disarmed");
    assert_eq!(t.width(), Some(1920));
}

#[test]
fn sizes_that_overflow_usize_are_errors() {
    let _held = fail_allocations_from(usize::MAX);
    assert!(Tensor::<u8>::image(
        usize::MAX / 2,
        3,
        PixelFormat::Rgb,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .is_err());
    assert!(Tensor::<u8>::image(
        usize::MAX / 16,
        usize::MAX / 16,
        PixelFormat::Grey,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .is_err());
    assert!(Tensor::<u8>::image(
        64,
        usize::MAX / 2,
        PixelFormat::PlanarRgb,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .is_err());
    assert!(Tensor::<u8>::image(
        64,
        usize::MAX / 2,
        PixelFormat::Nv12,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .is_err());
    assert_allocation_failed(
        Tensor::<u32>::new(&[usize::MAX / 2, 3], Some(TensorMemory::Mem), None),
        0,
    );
    #[cfg(unix)]
    assert!(Tensor::<u32>::new(&[usize::MAX / 2, 3], Some(TensorMemory::Shm), None).is_err());
}

/// Run by `scripts/test-shm-full.sh` with a 1 MiB tmpfs over `/dev/shm`.
#[test]
#[ignore = "needs a 1 MiB /dev/shm"]
#[cfg(target_os = "linux")]
fn shm_creation_fails_cleanly_when_dev_shm_is_full() {
    let _held = fail_allocations_from(usize::MAX);
    match Tensor::<u8>::new(&[4 << 20], Some(TensorMemory::Shm), None) {
        Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, 4 << 20),
        Err(other) => panic!("expected AllocationFailed, got {other:?}"),
        Ok(_) => panic!("a 4 MiB segment was created on a 1 MiB /dev/shm"),
    }
    assert_allocation_failed(
        Tensor::<u8>::image(
            1920,
            1080,
            PixelFormat::Rgba,
            Some(TensorMemory::Shm),
            CpuAccess::ReadWrite,
        ),
        1920 * 1080 * 4,
    );
    let small = Tensor::<u8>::new(&[4096], Some(TensorMemory::Shm), None).expect("4 KiB segment");
    small.map().expect("map").fill(0x5A);
    assert!(small.map().expect("map").iter().all(|&b| b == 0x5A));
}

#[test]
fn scratch_vec_growth_failure_leaves_the_buffer_unchanged() {
    let mut buffer = ScratchVec::<u8>::new("scratch");
    {
        let _armed = fail_allocations_from(THRESHOLD);
        buffer.get(100).expect("below the threshold").fill(0xA5);
        let before = buffer.stats("test");
        assert_allocation_failed(buffer.get(1 << 20), 1 << 20);
        assert_eq!(buffer.stats("test"), before);
        assert_eq!(buffer.get(100).expect("held buffer"), &[0xA5; 100]);
    }
    let _held = fail_allocations_from(usize::MAX);
    let grown = buffer.get(1 << 20).expect("disarmed");
    assert_eq!(grown.len(), 1 << 20);
    assert_eq!(&grown[..100], &[0xA5; 100]);
    let stats = buffer.stats("test");
    assert_eq!((stats.allocations, stats.bytes), (2, 1 << 20));
}

#[test]
fn scratch_image_growth_failure_leaves_the_image_unchanged() {
    let mut image = ScratchImage::new("scratch");
    {
        let _armed = fail_allocations_from(THRESHOLD);
        image
            .view(
                64,
                64,
                PixelFormat::Rgba,
                DType::U8,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            )
            .expect("below the threshold");
        let before = image.stats("test");
        assert_allocation_failed(
            image.view(
                1920,
                1080,
                PixelFormat::Rgba,
                DType::U8,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            ),
            1920 * 1080 * 4,
        );
        assert_eq!(image.stats("test"), before);
        let again = image
            .view(
                64,
                64,
                PixelFormat::Rgba,
                DType::U8,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            )
            .expect("held image");
        assert_eq!(again.width(), Some(64));
        assert_eq!(image.stats("test").allocations, before.allocations);
    }
    let _held = fail_allocations_from(usize::MAX);
    let grown = image
        .view(
            1920,
            1080,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .expect("disarmed");
    assert_eq!(grown.height(), Some(1080));
    assert_eq!(image.stats("test").allocations, 2);
}

#[test]
fn a_refused_host_scratch_image_is_reported_and_a_granted_one_starts_on_a_cache_line() {
    const BYTES: usize = 641 * 481 * 3;
    let view = |image: &mut ScratchImage| {
        image.view(
            641,
            481,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
    };
    let mut image = ScratchImage::new("scratch");
    {
        let _armed = fail_allocations_from(THRESHOLD);
        assert_allocation_failed(view(&mut image), BYTES);
        assert_eq!(image.stats("test").allocations, 0);
    }
    let _held = fail_allocations_from(usize::MAX);
    let granted = view(&mut image).expect("disarmed");
    let map = granted.map_bytes(CpuAccess::Read).expect("map");
    assert_eq!(map.as_ptr() as usize % 64, 0);
    assert_eq!(map.len(), BYTES);
}

/// A `Vec<u8>` of `len` elements at exactly its capacity, below [`THRESHOLD`].
fn full_vec(len: usize) -> Vec<u8> {
    let mut v = try_vec_with_capacity::<u8>(len).expect("below the threshold");
    let capacity = v.capacity();
    try_resize(&mut v, capacity, 7).expect("within capacity");
    v
}

#[test]
fn a_refused_push_reports_the_grown_length_and_keeps_the_vec() {
    let mut v = full_vec(THRESHOLD / 2);
    let len = v.len();
    {
        let _armed = fail_allocations_from(THRESHOLD);
        match try_push(&mut v, 9) {
            Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, len + 1),
            other => panic!("expected AllocationFailed, got {other:?}"),
        }
        assert_eq!(v.len(), len);
        assert!(v.iter().all(|&b| b == 7));
    }
    let _held = fail_allocations_from(usize::MAX);
    try_push(&mut v, 9).expect("disarmed");
    assert_eq!((v.len(), v[len]), (len + 1, 9));
}

#[test]
fn a_refused_extend_reports_the_combined_length_and_keeps_the_vec() {
    let mut v = full_vec(THRESHOLD / 2);
    let len = v.len();
    let src = [3u8; THRESHOLD / 2];
    {
        let _armed = fail_allocations_from(THRESHOLD);
        match try_extend_from_slice(&mut v, &src) {
            Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, len + src.len()),
            other => panic!("expected AllocationFailed, got {other:?}"),
        }
        assert_eq!(v.len(), len);
    }
    let _held = fail_allocations_from(usize::MAX);
    try_extend_from_slice(&mut v, &src).expect("disarmed");
    assert_eq!(v.len(), len + src.len());
    assert_eq!(&v[len..], &src);
}

#[test]
fn a_refused_collect_reports_the_length_it_could_not_hold() {
    {
        let _armed = fail_allocations_from(THRESHOLD);
        match try_collect((0..THRESHOLD as u32).map(|i| i as u8)) {
            Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, THRESHOLD),
            other => panic!(
                "expected AllocationFailed, got {:?}",
                other.map(|v| v.len())
            ),
        }
        match try_collect((0..THRESHOLD as u32).filter(|_| true).map(|i| i as u8)) {
            Err(Error::AllocationFailed { bytes }) => {
                assert!(bytes > THRESHOLD / 2 && bytes <= THRESHOLD, "{bytes} bytes")
            }
            other => panic!(
                "expected AllocationFailed, got {:?}",
                other.map(|v| v.len())
            ),
        }
    }
    let _held = fail_allocations_from(usize::MAX);
    let all =
        try_collect((0..THRESHOLD as u32).filter(|_| true).map(|i| i as u8)).expect("disarmed");
    assert_eq!(all.len(), THRESHOLD);
    assert_eq!(all[THRESHOLD - 1], (THRESHOLD - 1) as u8);
}

#[test]
fn a_refused_quantization_copy_is_reported() {
    let channels = THRESHOLD / std::mem::size_of::<f32>();
    let q = {
        let _held = fail_allocations_from(usize::MAX);
        Quantization::per_channel(vec![0.5; channels], vec![3; channels], 0).expect("valid")
    };
    {
        let _armed = fail_allocations_from(THRESHOLD);
        assert_allocation_failed(q.try_clone(), THRESHOLD);
    }
    let _held = fail_allocations_from(usize::MAX);
    assert_eq!(q.try_clone().expect("disarmed"), q);
}
