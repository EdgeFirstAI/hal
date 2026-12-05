// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The C API for `edgefirst-kernels`: quantized softmax, sigmoid, table lookup, DFL decode,
//! TFLite-exact int8 arithmetic and matrix multiplication, and fused DFL and attention blocks.
//!
//! Plans are built once with `ef_<op>_plan_new` and run any number of times, from any number
//! of threads, with `ef_<op>_plan_run`. Tensors are caller-owned `ef_kernel_view`s, so this
//! library links no sibling library.

#![cfg_attr(test, allow(clippy::disallowed_methods, clippy::disallowed_macros))]
pub mod error;
pub mod plans;
pub mod pool;
pub mod types;
pub mod view;

pub use error::{ef_kernels_last_error_bytes, ef_kernels_last_error_message};
pub use plans::*;
pub use types::*;

/// ABI version of this library's C surface.
///
/// It is bumped by any change to the layout of a C type, including a field added to any
/// params struct, and by any change to the meaning of a return value.
#[no_mangle]
pub extern "C" fn ef_kernels_abi_version() -> u32 {
    error::guard_value(0, || Ok(2))
}

#[cfg(test)]
mod tests;
