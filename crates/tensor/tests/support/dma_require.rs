// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! DMA-BUF test policy.
//!
//! Tests that need a DMA heap return early when `is_dma_available()` is false.
//! The skip becomes a failure naming the test and the reason when
//! `edgefirst_test_env::dma_requirement` says the DMA tests must run: when
//! `HAL_TEST_REQUIRE_DMA=1` is set, or a DMA heap on this host allocates or
//! fails. A heap that refuses this user permission, or no heap, leaves the
//! skip a skip.
//!
//! A binary that includes this file runs `edgefirst_test_env::launch_check`
//! when it starts. Each compilation unit that includes it passes its own
//! `is_dma_available()` result in.

edgefirst_test_env::launch_check!();

/// Why this host's DMA tests must run rather than skip, or `None` when they
/// may skip.
pub fn required() -> Option<String> {
    edgefirst_test_env::dma_requirement()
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
    if satisfied {
        return true;
    }
    if let Some(cause) = require {
        panic!(
            "{what} would have skipped while reporting success: {why}; DMA tests \
             must run here because {cause}"
        );
    }
    false
}

/// `true` when the caller should run; `false` when it should return early,
/// after writing `SKIPPED: {what} - {why}` straight to stderr.
///
/// # Panics
///
/// When [`required`] gives a reason and `available` is `false`.
pub fn available_or_skip(available: bool, what: &str) -> bool {
    use std::io::Write;
    let why = "no usable DMA heap (no /dev/dma_heap node, or the node is not \
               openable by this user)";
    let run = decide(available, required().as_deref(), what, why);
    if !run {
        let _ = writeln!(&mut std::io::stderr(), "WARNING: SKIPPED: {what} - {why}");
    }
    run
}
