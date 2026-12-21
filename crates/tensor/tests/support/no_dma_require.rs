// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Policy for tests of behaviour on a host without a usable DMA heap.
//!
//! Such tests return early when `is_dma_available()` is true.
//! `HAL_TEST_REQUIRE_NO_DMA=1` turns that skip into a failure naming the test.
//!
//! A binary that includes this file checks the DMA heap when it starts. Each
//! compilation unit that includes it passes its own `is_dma_available()`
//! result in.

edgefirst_test_env::launch_check!(Dma);

/// `true` when `HAL_TEST_REQUIRE_NO_DMA=1` is set.
pub fn required() -> bool {
    edgefirst_test_env::no_dma_required()
}

/// `true` when the caller should run; `false` when it should return early,
/// after writing `SKIPPED: {what} - {why}` straight to stderr.
///
/// # Panics
///
/// When `HAL_TEST_REQUIRE_NO_DMA=1` and `dma_available` is `true`.
pub fn unavailable_or_skip(dma_available: bool, what: &str) -> bool {
    if !dma_available {
        return true;
    }
    let why = "this host has a usable DMA heap";
    assert!(
        !required(),
        "HAL_TEST_REQUIRE_NO_DMA=1 but {what} would have skipped while \
         reporting success: {why}"
    );
    edgefirst_test_env::skipped(what, why);
    false
}
