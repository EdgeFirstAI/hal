// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! CUDA test policy: whether an unmet precondition skips a test or fails it.
//!
//! The CUDA tests in `gl/tests.rs` skip when a precondition -- a CUDA
//! runtime, a GL context, F32 render support, a PBO-backed destination,
//! CUDA-GL interop -- is unmet. Every one of those skips becomes a failure
//! when CUDA tests must run here ([`edgefirst_test_env::Feature::requirement`]):
//! the host offers a CUDA runtime or the lane sets `HAL_TEST_REQUIRE_CUDA=1`.
//!
//! [`cuda_available_or_skip`] and [`require_or_skip`] print
//! `SKIP {what}: {why}` when they return `false`. The test binary checks the
//! CUDA runtime against the host when it starts.

edgefirst_test_env::launch_check!(Cuda);

use edgefirst_test_env::Feature;

/// `true` when the caller should run; `false` when it should return early.
/// Prints `SKIP {what}: {why}` to stderr on a `false` return.
///
/// # Panics
///
/// When CUDA is unavailable and CUDA tests must run here. The message names
/// `what`, why the test would have skipped, and the requirement.
pub(crate) fn cuda_available_or_skip(what: &str) -> bool {
    let why = "no libcudart (a supported soname missing from cuda.rs's probe \
         list, or LD_LIBRARY_PATH does not reach the runtime)";
    require_or_skip(edgefirst_tensor::is_cuda_available(), what, why)
}

/// `true` when the caller should run; `false` when it should return early.
/// For preconditions inside a CUDA test other than the runtime itself: a GL
/// context, F32 render support, a PBO-backed destination, CUDA-GL interop.
/// Prints `SKIP {what}: {why}` to stderr on a `false` return.
///
/// # Panics
///
/// When `satisfied` is `false` and CUDA tests must run here. The message
/// names `what`, `why`, and the requirement.
pub(crate) fn require_or_skip(satisfied: bool, what: &str, why: &str) -> bool {
    let run =
        edgefirst_test_env::decide(satisfied, Feature::Cuda.requirement().as_deref(), what, why);
    if !run {
        crate::test_support::report_skip(&format!("{what}: {why}"));
    }
    run
}
