// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `edgefirst.codec`: image decoding and encoding, H.264 and MJPEG video,
//! and the engines that run them.

use edgefirst_py_guard::py_guard;
use edgefirst_python_common::{buffer_stats, colorimetry, tensor};
use pyo3::prelude::*;

#[pymodule]
fn _codec(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Which edgefirst-tensor backend this extension was built against; wheels are always "dynamic".
    m.add(
        "__tensor_backend__",
        if cfg!(edgefirst_tensor_dynamic) {
            "dynamic"
        } else {
            "static"
        },
    )?;
    edgefirst_python_common::init_module();

    // The decode target; each extension registers its own copy of this class.
    m.add_class::<tensor::PyTensor>()?;
    m.add_class::<tensor::PyImageInfo>()?;
    m.add_class::<tensor::PyDctMethod>()?;
    m.add_class::<tensor::PyPixelFormat>()?;
    m.add_class::<tensor::PyTensorMemory>()?;
    m.add_class::<tensor::PyRegion>()?;
    m.add_class::<colorimetry::PyColorimetry>()?;
    m.add_class::<colorimetry::PyColorSpace>()?;
    m.add_class::<colorimetry::PyColorTransfer>()?;
    m.add_class::<colorimetry::PyColorEncoding>()?;
    m.add_class::<colorimetry::PyColorRange>()?;

    m.add_function(wrap_pyfunction!(tensor::set_dct_method, m)?)?;
    m.add_function(wrap_pyfunction!(tensor::set_output_format, m)?)?;
    m.add_function(wrap_pyfunction!(tensor::is_v4l2_available, m)?)?;
    m.add_class::<buffer_stats::PyCodecBufferStats>()?;
    m.add_function(wrap_pyfunction!(tensor::buffer_stats, m)?)?;
    m.add_function(wrap_pyfunction!(tensor::release_buffers, m)?)?;
    m.add_function(wrap_pyfunction!(tensor::decode_into, m)?)?;
    m.add_function(wrap_pyfunction!(tensor::decode_file_into, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    #[cfg(feature = "test-hooks")]
    m.add_function(wrap_pyfunction!(edgefirst_python_common::_test_panic, m)?)?;
    edgefirst_python_common::codec::register(m)?;
    Ok(())
}

#[py_guard]
#[pyfunction]
fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}
