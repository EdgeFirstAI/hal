// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Allocation on a Linux host without a usable DMA heap.
//!
//! Each test runs only when `is_dma_available()` is false, and skips
//! otherwise; `HAL_TEST_REQUIRE_NO_DMA=1` turns that skip into a failure.
//! `make test-no-dma` runs it under each `/dev/dma_heap` layout without a
//! usable heap.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(target_os = "linux")]

use edgefirst_tensor::{
    CpuAccess, Error, PixelFormat, Tensor, TensorMapTrait, TensorMemory, TensorTrait,
};

#[path = "support/no_dma_require.rs"]
mod no_dma_require;

fn no_dma_or_skip(what: &str) -> bool {
    no_dma_require::unavailable_or_skip(edgefirst_tensor::is_dma_available(), what)
}

#[test]
fn a_default_tensor_is_host_memory_and_writable() {
    if !no_dma_or_skip("a_default_tensor_is_host_memory_and_writable") {
        return;
    }
    let t = Tensor::<u8>::new(&[4096], None, None).expect("default allocation");
    assert_eq!(t.memory(), TensorMemory::Mem);
    let mut map = t.map().expect("map");
    map.as_mut_slice().fill(0xA5);
    assert!(map.as_slice().iter().all(|&b| b == 0xA5));
}

#[test]
fn a_default_image_is_host_memory_for_every_layout() {
    if !no_dma_or_skip("a_default_image_is_host_memory_for_every_layout") {
        return;
    }
    for format in [PixelFormat::Rgba, PixelFormat::Nv12, PixelFormat::PlanarRgb] {
        let t = Tensor::<u8>::image(640, 480, format, None, CpuAccess::ReadWrite)
            .unwrap_or_else(|e| panic!("default {format:?} image: {e:?}"));
        assert_eq!(t.memory(), TensorMemory::Mem, "{format:?}");
        assert_eq!(t.format(), Some(format));
    }
}

#[test]
fn an_explicit_dma_tensor_is_an_io_error() {
    if !no_dma_or_skip("an_explicit_dma_tensor_is_an_io_error") {
        return;
    }
    match Tensor::<u8>::new(&[4096], Some(TensorMemory::DmaBuf), None) {
        Err(Error::IoError(_)) => {}
        Err(other) => panic!("expected IoError, got {other:?}"),
        Ok(_) => panic!("expected IoError, got a tensor"),
    }
}

#[test]
fn an_explicit_dma_image_is_an_io_error() {
    if !no_dma_or_skip("an_explicit_dma_image_is_an_io_error") {
        return;
    }
    match Tensor::<u8>::image(
        640,
        480,
        PixelFormat::Rgba,
        Some(TensorMemory::DmaBuf),
        CpuAccess::ReadWrite,
    ) {
        Err(Error::IoError(_)) => {}
        Err(other) => panic!("expected IoError, got {other:?}"),
        Ok(_) => panic!("expected IoError, got a tensor"),
    }
}

#[test]
fn a_padded_stride_image_is_an_io_error() {
    if !no_dma_or_skip("a_padded_stride_image_is_an_io_error") {
        return;
    }
    match Tensor::<u8>::image_with_stride(
        640,
        480,
        PixelFormat::Rgba,
        2816,
        None,
        CpuAccess::ReadWrite,
    ) {
        Err(Error::IoError(_)) => {}
        Err(other) => panic!("expected IoError, got {other:?}"),
        Ok(_) => panic!("expected IoError, got a tensor"),
    }
}
