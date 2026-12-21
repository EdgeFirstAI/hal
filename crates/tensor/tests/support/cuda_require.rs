// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! CUDA test policy.
//!
//! When `edgefirst_tensor::is_cuda_available()` is false the CUDA tests skip.
//! The skip becomes a failure naming the test and the reason when the CUDA
//! tests must run here (`edgefirst_test_env::Feature::requirement`): a CUDA
//! runtime library on this host loads or fails to, or the lane sets
//! `HAL_TEST_REQUIRE_CUDA=1`.
//!
//! A binary that includes this file checks for a CUDA runtime when it starts.

edgefirst_test_env::launch_check!(Cuda);

/// Why this host's CUDA tests must run rather than skip, or `None` when they
/// may skip.
pub fn required() -> Option<String> {
    edgefirst_test_env::Feature::Cuda.requirement()
}

/// `true` when the caller should run; `false` when it should return early,
/// after writing `SKIPPED: {what} - {why}` straight to stderr.
///
/// # Panics
///
/// When [`required`] gives a reason and CUDA is unavailable.
pub fn cuda_available_or_skip(what: &str) -> bool {
    let why = "no CUDA runtime (no libcudart or cudart64_*.dll the loader can open)";
    let run = edgefirst_test_env::decide(
        edgefirst_tensor::is_cuda_available(),
        required().as_deref(),
        what,
        why,
    );
    if !run {
        edgefirst_test_env::skipped(what, why);
    }
    run
}
