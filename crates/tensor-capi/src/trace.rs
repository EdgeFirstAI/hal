// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Chrome-JSON trace capture.

use std::ffi::{c_char, c_int};

#[cfg(feature = "tracing")]
use crate::last_error::invalid;
use crate::last_error::{set_last_error, shield_int, shield_value, shield_void};

/// Start a process-wide trace to `path`. Only one session per process.
///
/// @return 0 on success, or -1 with `errno` set: `EINVAL` for a `NULL` or
///         non-UTF-8 `path`; `EALREADY` when a session is active or the
///         process has used its session; `ENOTSUP` when the trace subscriber
///         cannot be installed; `ENOSYS` when tracing is not compiled in;
///         `EIO` on an internal error.
///
/// # Safety
/// `path` must be a NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn ef_start_tracing(path: *const c_char) -> c_int {
    shield_int(|| {
        #[cfg(not(feature = "tracing"))]
        {
            let _ = path;
            set_last_error("start_tracing: tracing is not compiled in");
            libc::ENOSYS
        }
        #[cfg(feature = "tracing")]
        {
            if path.is_null() {
                return invalid("start_tracing: null path");
            }
            // SAFETY: `path` is non-null and NUL-terminated by this
            // function's contract.
            let Ok(path_str) = (unsafe { std::ffi::CStr::from_ptr(path) }).to_str() else {
                return invalid("start_tracing: path is not UTF-8");
            };
            match edgefirst_tensor::trace::start_tracing(path_str) {
                Ok(()) => 0,
                Err(
                    e @ (edgefirst_tensor::trace::TracingError::AlreadyActive
                    | edgefirst_tensor::trace::TracingError::SessionExhausted),
                ) => {
                    set_last_error(&format!("start_tracing: {e}"));
                    libc::EALREADY
                }
                Err(e @ edgefirst_tensor::trace::TracingError::SubscriberInstallFailed(_)) => {
                    set_last_error(&format!("start_tracing: {e}"));
                    libc::ENOTSUP
                }
            }
        }
    })
}

/// Stop tracing and flush. No-op if inactive or tracing is not compiled in.
///
/// Returns nothing. An internal error leaves the last error
/// `"internal error"` and `errno` `EIO`.
#[no_mangle]
pub extern "C" fn ef_stop_tracing() {
    #[cfg(feature = "tracing")]
    shield_void(edgefirst_tensor::trace::stop_tracing);
    #[cfg(not(feature = "tracing"))]
    shield_void(|| {});
}

/// Whether a trace session is active.
///
/// @return 1 if a session is active, else 0; or -1 with `errno` set to
///         `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_is_tracing_active() -> c_int {
    shield_value(-1, || {
        #[cfg(feature = "tracing")]
        {
            Ok(i32::from(edgefirst_tensor::trace::is_tracing_active()))
        }
        #[cfg(not(feature = "tracing"))]
        {
            Ok(0)
        }
    })
}
