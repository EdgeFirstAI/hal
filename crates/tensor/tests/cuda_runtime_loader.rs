// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The CUDA runtime loader against a real libcudart.
//!
//! Without a runtime this skips; where the CUDA tests must run that skip is a
//! failure.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#[path = "support/cuda_require.rs"]
mod cuda_require;

edgefirst_test_env::launch_check!(Cuda);

use cuda_require::cuda_available_or_skip as cuda_or_skip;

#[test]
fn a_loaded_cuda_runtime_names_its_library_and_creates_a_stream() {
    const NAME: &str = "a_loaded_cuda_runtime_names_its_library_and_creates_a_stream";
    if !cuda_or_skip(NAME) {
        return;
    }
    let path = edgefirst_tensor::cuda_runtime_path()
        .expect("runtime_path is set whenever the runtime loaded");
    assert!(
        !path.as_os_str().is_empty(),
        "runtime_path must name the library the loader opened"
    );
    // Written straight to stderr.
    let _ = std::io::Write::write_fmt(
        &mut std::io::stderr(),
        format_args!("[cuda] runtime_path = {}\n", path.display()),
    );

    // A stream is required only under `HAL_TEST_REQUIRE_CUDA=1`.
    match edgefirst_tensor::stream_create() {
        Some(stream) => {
            assert!(!stream.is_null(), "a created stream is a real handle");
            // SAFETY: `stream` is live and destroyed exactly once.
            unsafe {
                assert!(edgefirst_tensor::stream_synchronize(stream));
                edgefirst_tensor::stream_destroy(stream);
            }
        }
        None => {
            if let Some(why) = cuda_require::required() {
                panic!(
                    "the loaded runtime could not create a stream, and it must here because {why}"
                );
            }
        }
    }
}
