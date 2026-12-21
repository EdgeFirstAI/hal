// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! DMA-BUF test policy.
//!
//! Tests that need a DMA heap return early when `is_dma_available()` is false.
//! The skip becomes a failure naming the test and the reason when the DMA
//! tests must run here (`edgefirst_test_env::Feature::requirement`): a DMA
//! heap on this host allocates or fails, or the lane sets
//! `HAL_TEST_REQUIRE_DMA=1`.
//!
//! A binary that includes this file checks the DMA heap when it starts. Each
//! compilation unit that includes it passes its own `is_dma_available()`
//! result in.

edgefirst_test_env::launch_check!(Dma);

use edgefirst_test_env::Feature;

/// Why this host's DMA tests must run rather than skip, or `None` when they
/// may skip.
pub fn required() -> Option<String> {
    Feature::Dma.requirement()
}

/// The pure decision: `true` when `satisfied`; otherwise a failure when
/// `require` gives a reason the DMA tests must run, or a skip. The caller
/// reports the skip on a `false` return.
///
/// # Panics
///
/// When `require` is `Some` and `satisfied` is `false`. The message names
/// `what`, `why` and the requirement.
pub fn decide(satisfied: bool, require: Option<&str>, what: &str, why: &str) -> bool {
    edgefirst_test_env::decide(satisfied, require, what, why)
}

/// `true` when the caller should run; `false` when it should return early,
/// after writing `SKIPPED: {what} - {why}` straight to stderr.
///
/// # Panics
///
/// When [`required`] gives a reason and `available` is `false`.
pub fn available_or_skip(available: bool, what: &str) -> bool {
    let why = "no usable DMA heap (no /dev/dma_heap node, or the node is not \
               openable by this user)";
    let run = decide(available, required().as_deref(), what, why);
    if !run {
        edgefirst_test_env::skipped(what, why);
    }
    run
}
