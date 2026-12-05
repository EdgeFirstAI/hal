// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `BufferStats`: the size and usage of one internal buffer.

use crate::alloc::try_collect;
use edgefirst_py_guard::py_guard;
use edgefirst_tensor::{BufferMemory, BufferStats};
use pyo3::prelude::*;

/// The name of `memory`: `"heap"`, `"shm"`, `"dmabuf"`, `"gpu_texture"`,
/// `"driver_mapped"`, or `"other"` for a kind this version does not name.
fn memory_name(memory: BufferMemory) -> &'static str {
    match memory {
        BufferMemory::Heap => "heap",
        BufferMemory::Shm => "shm",
        BufferMemory::DmaBuf => "dmabuf",
        BufferMemory::GpuTexture => "gpu_texture",
        BufferMemory::DriverMapped => "driver_mapped",
        _ => "other",
    }
}

/// `stats` as Python objects of the class `T`.
///
/// # Errors
///
/// `MemoryError` when the list cannot be allocated.
pub(crate) fn to_py<T: From<BufferStats>>(stats: Vec<BufferStats>) -> PyResult<Vec<T>> {
    try_collect(stats.into_iter().map(T::from))
}

/// A `BufferStats` class registered in the Python module `$module`.
macro_rules! buffer_stats_class {
    ($(#[$meta:meta])* $ty:ident, $module:literal) => {
        $(#[$meta])*
        #[pyclass(name = "BufferStats", frozen, module = $module)]
        pub struct $ty(BufferStats);

        impl From<BufferStats> for $ty {
            fn from(stats: BufferStats) -> Self {
                Self(stats)
            }
        }

        #[py_guard]
        #[pymethods]
        impl $ty {
            /// The component that owns the buffer, such as ``"cpu"`` or ``"opengl"``.
            #[getter]
            fn backend(&self) -> &'static str {
                self.0.backend
            }

            /// The buffer's name within its component.
            #[getter]
            fn name(&self) -> &'static str {
                self.0.name
            }

            /// Where the buffer's storage lives: ``"heap"``, ``"shm"``,
            /// ``"dmabuf"``, ``"gpu_texture"``, ``"driver_mapped"``, or ``"other"``.
            #[getter]
            fn memory(&self) -> &'static str {
                memory_name(self.0.memory)
            }

            /// Bytes currently held; ``0`` after a release.
            #[getter]
            fn bytes(&self) -> usize {
                self.0.bytes
            }

            /// Allocations made since creation.
            #[getter]
            fn allocations(&self) -> u64 {
                self.0.allocations
            }

            /// Times the buffer was handed out since creation.
            #[getter]
            fn uses(&self) -> u64 {
                self.0.uses
            }

            fn __repr__(&self) -> String {
                repr(&self.0)
            }
        }
    };
}

fn repr(stats: &BufferStats) -> String {
    format!(
        "BufferStats(backend={:?}, name={:?}, memory={:?}, bytes={}, allocations={}, uses={})",
        stats.backend,
        stats.name,
        memory_name(stats.memory),
        stats.bytes,
        stats.allocations,
        stats.uses
    )
}

#[cfg(feature = "image")]
buffer_stats_class!(
    /// The size and usage counts of one internal buffer of an
    /// ``ImageProcessor``.
    PyImageBufferStats,
    "edgefirst.image"
);

#[cfg(feature = "codec")]
buffer_stats_class!(
    /// The size and usage counts of one internal buffer of an image
    /// decoder.
    PyCodecBufferStats,
    "edgefirst.codec"
);
