// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Allocation under each `/dev/dma_heap` layout that
//! `scripts/with-dma-heap-layout.sh` builds, named by
//! `HAL_TEST_DMA_HEAP_LAYOUT`. Without that variable every test skips.
//! `make test-dma-layouts` runs this file under every layout, against both
//! tensor backends.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(target_os = "linux")]

use edgefirst_tensor::{
    Contiguity, CpuAccess, DType, Error, ImageDesc, PixelFormat, TensorDyn, TensorMemory,
};

/// What a layout serves: `None` without a usable heap, else the contiguity
/// of an ordinary DMA allocation and of a write-only image, and whether a
/// contiguous request succeeds.
struct Layout {
    heap: Option<Contiguity>,
    write_only: Option<Contiguity>,
    contiguous: bool,
}

fn layout(what: &str) -> Option<Layout> {
    let Ok(name) = std::env::var("HAL_TEST_DMA_HEAP_LAYOUT") else {
        eprintln!("WARNING: SKIPPED: {what} - HAL_TEST_DMA_HEAP_LAYOUT is not set");
        return None;
    };
    use Contiguity::{Contiguous, NonContiguous};
    let (heap, write_only, contiguous) = match name.as_str() {
        "missing" | "closed" | "not-a-heap" => (None, None, false),
        "system" | "cma-broken" => (Some(NonContiguous), Some(NonContiguous), false),
        "reserved" => (Some(NonContiguous), Some(NonContiguous), true),
        "rockchip" => (Some(NonContiguous), Some(Contiguous), true),
        "cma" | "uncached-broken" => (Some(Contiguous), Some(Contiguous), true),
        other => panic!("unknown HAL_TEST_DMA_HEAP_LAYOUT {other}"),
    };
    Some(Layout {
        heap,
        write_only,
        contiguous,
    })
}

fn expect_io_error(result: Result<TensorDyn, Error>, what: &str) -> Error {
    match result {
        Err(e @ Error::IoError(_)) => e,
        Err(e) => panic!("{what}: expected IoError, got {e:?}"),
        Ok(t) => panic!("{what}: expected IoError, got {:?} memory", t.memory()),
    }
}

fn image(access: CpuAccess, contiguous: bool) -> Result<TensorDyn, Error> {
    TensorDyn::image_desc(
        &ImageDesc::new(640, 480, PixelFormat::Rgba, DType::U8)
            .with_memory(Some(TensorMemory::DmaBuf))
            .with_access(access)
            .with_contiguous(contiguous),
    )
}

#[test]
fn dma_availability_matches_the_layout() {
    let Some(layout) = layout("dma_availability_matches_the_layout") else {
        return;
    };
    assert_eq!(edgefirst_tensor::is_dma_available(), layout.heap.is_some());
}

#[test]
fn a_tensor_without_a_memory_type_is_host_memory() {
    if layout("a_tensor_without_a_memory_type_is_host_memory").is_none() {
        return;
    }
    let t = TensorDyn::new(&[4096], DType::U8, None, None).expect("tensor");
    assert_eq!(t.memory(), TensorMemory::Mem);
    let image = TensorDyn::image(
        640,
        480,
        PixelFormat::Nv12,
        DType::U8,
        None,
        CpuAccess::ReadWrite,
    )
    .expect("image");
    assert_eq!(image.memory(), TensorMemory::Mem);
}

#[test]
fn an_explicit_dma_tensor_is_served_or_an_io_error() {
    let Some(layout) = layout("an_explicit_dma_tensor_is_served_or_an_io_error") else {
        return;
    };
    let result = TensorDyn::new(&[4096], DType::U8, Some(TensorMemory::DmaBuf), None);
    match layout.heap {
        Some(contiguity) => {
            let t = result.expect("DMA tensor");
            assert_eq!(t.memory(), TensorMemory::DmaBuf);
            assert_eq!(t.contiguity(), contiguity);
        }
        None => {
            expect_io_error(result, "DMA tensor");
        }
    }
}

#[test]
fn a_write_only_image_falls_back_from_the_uncached_heap() {
    let Some(layout) = layout("a_write_only_image_falls_back_from_the_uncached_heap") else {
        return;
    };
    let result = image(CpuAccess::Write, false);
    match layout.write_only {
        Some(contiguity) => {
            let t = result.expect("write-only DMA image");
            assert_eq!(t.memory(), TensorMemory::DmaBuf);
            assert_eq!(t.contiguity(), contiguity);
        }
        None => {
            expect_io_error(result, "write-only DMA image");
        }
    }
}

#[test]
fn a_contiguous_image_needs_a_cma_heap() {
    let Some(layout) = layout("a_contiguous_image_needs_a_cma_heap") else {
        return;
    };
    for access in [CpuAccess::ReadWrite, CpuAccess::Write] {
        let result = image(access, true);
        if layout.contiguous {
            let t = result.unwrap_or_else(|e| panic!("{access:?} contiguous image: {e:?}"));
            assert_eq!(t.contiguity(), Contiguity::Contiguous);
        } else {
            let e = expect_io_error(result, "contiguous image");
            assert!(
                e.to_string().contains("/dev/dma_heap/linux,cma"),
                "the error does not name the CMA heap: {e}"
            );
        }
    }
}
