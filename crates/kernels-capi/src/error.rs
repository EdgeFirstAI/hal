// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The errno plus thread-local last-error convention shared by every entry point.
//!
//! Every entry point runs under a guard. A caught panic gives `-1` or `NULL`, `errno` `EIO`
//! and the last error "internal error"; a success leaves `errno` and the last error as they
//! were. The first guarded call in the process installs a panic hook that logs the payload at
//! `error` level through the `log` facade instead of printing it; it chains to the previous
//! hook only when `EF_PANIC_VERBOSE=1` or in this crate's own tests.

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use edgefirst_kernels::KernelError;

/// The `errno` a guarded entry point sets when it catches a panic.
pub(crate) const PANIC_ERRNO: c_int = libc::EIO;

/// The last-error message a guarded entry point records when it catches a panic.
pub(crate) const PANIC_MESSAGE: &str = "internal error";

thread_local! {
    static LAST: RefCell<CString> = RefCell::new(CString::default());
    static LAST_BYTES: Cell<usize> = const { Cell::new(0) };
}

/// Why an entry point failed, before it is mapped onto errno.
pub enum CError {
    /// A bad argument detected at the C boundary.
    Invalid(&'static str),
    /// An allocation of the given byte count the call needed was refused.
    NoMemory(&'static str, usize),
    /// A fault inside the library, such as a panicking pool task.
    Internal(&'static str),
    /// An error from the kernels library.
    Kernel(KernelError),
}

impl From<KernelError> for CError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}

impl CError {
    fn errno(&self) -> c_int {
        match self {
            Self::Invalid(_) => libc::EINVAL,
            Self::NoMemory(..) => libc::ENOMEM,
            Self::Internal(_) => libc::EIO,
            Self::Kernel(KernelError::AllocationFailed { .. }) => libc::ENOMEM,
            Self::Kernel(KernelError::Unsupported(_))
            | Self::Kernel(KernelError::ForcedTierUnavailable { .. }) => libc::ENOTSUP,
            Self::Kernel(_) => libc::EINVAL,
        }
    }

    fn message(&self) -> String {
        match self {
            Self::Invalid(m) | Self::Internal(m) => (*m).to_string(),
            Self::NoMemory(m, _) => (*m).to_string(),
            Self::Kernel(e) => e.to_string(),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::NoMemory(_, bytes) => *bytes,
            Self::Kernel(KernelError::AllocationFailed { bytes }) => *bytes,
            _ => 0,
        }
    }
}

/// Stores `msg` and its byte count as the thread's last error. NUL bytes in `msg` become `?`.
fn record(msg: &str, bytes: usize) {
    let c = CString::new(msg.replace('\0', "?")).unwrap_or_default();
    // The record is dropped when the thread-local is already destroyed.
    let _ = LAST.try_with(|l| *l.borrow_mut() = c);
    let _ = LAST_BYTES.try_with(|b| b.set(bytes));
}

/// The calling thread's C runtime `errno` slot.
#[cfg(windows)]
fn crt_errno() -> *mut c_int {
    extern "C" {
        fn _errno() -> *mut c_int;
    }
    // SAFETY: `_errno` takes no arguments and returns the calling thread's CRT errno slot.
    unsafe { _errno() }
}

/// Sets the calling thread's `errno`; on Windows the C runtime's `errno` first, then
/// `SetLastError`.
fn set_errno(code: c_int) {
    // SAFETY: `crt_errno` returns the calling thread's CRT errno slot.
    #[cfg(windows)]
    unsafe {
        *crt_errno() = code;
    }
    errno::set_errno(errno::Errno(code));
}

#[cfg(windows)]
type SavedErrno = (c_int, errno::Errno);
#[cfg(not(windows))]
type SavedErrno = errno::Errno;

fn save_errno() -> SavedErrno {
    #[cfg(windows)]
    {
        // SAFETY: `crt_errno` returns the calling thread's CRT errno slot.
        (unsafe { *crt_errno() }, errno::errno())
    }
    #[cfg(not(windows))]
    {
        errno::errno()
    }
}

fn restore_errno(saved: SavedErrno) {
    #[cfg(windows)]
    {
        let (crt, os) = saved;
        // SAFETY: `crt_errno` returns the calling thread's CRT errno slot.
        unsafe { *crt_errno() = crt };
        errno::set_errno(os);
    }
    #[cfg(not(windows))]
    errno::set_errno(saved);
}

fn report_panic() {
    record(PANIC_MESSAGE, 0);
    set_errno(PANIC_ERRNO);
}

/// Runs an entry point that returns a value. `f` returns the value, or the error to fail
/// with. On failure, or when `f` panics, `errno` is set and `fail` is returned. On success
/// `errno` is left as it was on entry.
pub(crate) fn guard_value<T>(fail: T, f: impl FnOnce() -> Result<T, CError>) -> T {
    let saved = save_errno();
    ensure_hook_installed();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => {
            restore_errno(saved);
            v
        }
        Ok(Err(e)) => {
            record(&e.message(), e.bytes());
            let code = e.errno();
            drop(e);
            set_errno(code);
            fail
        }
        Err(payload) => {
            drop(payload);
            report_panic();
            fail
        }
    }
}

/// Runs an entry point that returns an `int` status: `0`, or `-1` with `errno` set and the
/// last error recorded.
pub fn ffi(body: impl FnOnce() -> Result<(), CError>) -> c_int {
    guard_value(-1, || body().map(|()| 0))
}

/// Runs an entry point that returns nothing. A panic in `body` is caught and reported as
/// [`ffi`] reports one; otherwise `errno` is left as it was on entry.
pub(crate) fn guard_void(body: impl FnOnce()) {
    let saved = save_errno();
    ensure_hook_installed();
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(()) => restore_errno(saved),
        Err(payload) => {
            drop(payload);
            report_panic();
        }
    }
}

/// Message of the calling thread's last failed kernels call, `""` if none has failed.
///
/// A successful call leaves it unchanged. The pointer is valid until the same thread's next
/// failing kernels call; copy the text out if it must outlive that.
///
/// @return A NUL-terminated string; never NULL. Sets no `errno`.
#[no_mangle]
pub extern "C" fn ef_kernels_last_error_message() -> *const c_char {
    guard_value(c"".as_ptr(), || {
        Ok(LAST
            .try_with(|l| l.borrow().as_ptr())
            .unwrap_or(c"".as_ptr()))
    })
}

/// The size in bytes of the allocation the calling thread's last failing kernels call could
/// not make.
///
/// A successful call leaves it unchanged. Read it immediately after the call that failed with
/// `errno` `ENOMEM`, before making another.
///
/// @return The byte count; `SIZE_MAX` when the size overflowed. 0 when nothing has failed,
///         when the last failure was not an allocation failure, or when it reported no size.
///         Sets no `errno`.
#[no_mangle]
pub extern "C" fn ef_kernels_last_error_bytes() -> usize {
    guard_value(0, || Ok(LAST_BYTES.try_with(Cell::get).unwrap_or(0)))
}

/// Runs the hook install once per process.
static HOOK_ONCE: std::sync::Once = std::sync::Once::new();

/// Install the quiet panic hook, once per process: a panic's payload is
/// logged at `error` level instead of printed.
pub(crate) fn ensure_hook_installed() {
    HOOK_ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let payload = info.payload();
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                s
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.as_str()
            } else {
                "panic"
            };
            log::error!("internal error: {msg}");
            // Read on every panic.
            if cfg!(test) || std::env::var("EF_PANIC_VERBOSE").as_deref() == Ok("1") {
                previous(info);
            }
        }));
    });
}

/// An entry point that panics, for this crate's own tests.
#[cfg(test)]
pub(crate) extern "C" fn ef_kernels_test_panic() -> c_int {
    ffi(|| panic!("deliberate: test panic"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn last_message() -> String {
        // SAFETY: the pointer is read before this thread calls in again.
        unsafe { std::ffi::CStr::from_ptr(ef_kernels_last_error_message()) }
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn a_kernel_allocation_failure_is_enomem() {
        let e = CError::from(KernelError::AllocationFailed { bytes: 3 });
        assert_eq!(e.errno(), libc::ENOMEM);
        assert_eq!(e.message(), "cannot allocate 3 bytes");
        assert_eq!(e.bytes(), 3);
    }

    #[test]
    fn a_panicking_entry_point_returns_minus_one_with_eio_and_internal_error() {
        errno::set_errno(errno::Errno(0));
        assert_eq!(ef_kernels_test_panic(), -1);
        assert_eq!(errno::errno().0, libc::EIO);
        assert_eq!(last_message(), "internal error");
    }

    #[test]
    fn a_test_build_prints_the_panic_message() {
        let name = format!(
            "{}::a_panicking_entry_point_returns_minus_one_with_eio_and_internal_error",
            module_path!().split_once("::").expect("crate path").1
        );
        let out = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", &name, "--nocapture", "--test-threads=1"])
            .env_remove("EF_PANIC_VERBOSE")
            .output()
            .expect("test binary runs");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{name} did not run once and pass:\n{stdout}\n{stderr}"
        );
        assert!(
            stderr.contains("deliberate: test panic"),
            "the panic message is missing from stderr:\n{stderr}"
        );
    }

    #[test]
    fn a_panicking_pointer_entry_point_returns_null_with_eio_and_internal_error() {
        errno::set_errno(errno::Errno(0));
        let p: *mut u8 = guard_value(std::ptr::null_mut(), || panic!("deliberate: pointer panic"));
        assert!(p.is_null());
        assert_eq!(errno::errno().0, libc::EIO);
        assert_eq!(last_message(), "internal error");
    }

    #[test]
    fn a_panicking_void_entry_point_records_internal_error_and_eio() {
        errno::set_errno(errno::Errno(0));
        guard_void(|| panic!("deliberate: void panic"));
        assert_eq!(errno::errno().0, libc::EIO);
        assert_eq!(last_message(), "internal error");
    }

    #[test]
    fn a_failure_returns_minus_one_with_its_errno_and_message() {
        errno::set_errno(errno::Errno(0));
        assert_eq!(ffi(|| Err(CError::Invalid("the thing is NULL"))), -1);
        assert_eq!(errno::errno().0, libc::EINVAL);
        assert_eq!(last_message(), "the thing is NULL");
    }

    #[test]
    fn a_success_leaves_errno_and_the_last_error_unchanged() {
        assert_eq!(ffi(|| Err(CError::Invalid("the earlier failure"))), -1);
        errno::set_errno(errno::Errno(libc::EEXIST));
        assert_eq!(ffi(|| Ok(())), 0);
        assert_eq!(guard_value(0usize, || Ok(7)), 7);
        guard_void(|| {});
        assert_eq!(errno::errno().0, libc::EEXIST);
        assert_eq!(last_message(), "the earlier failure");
    }

    #[test]
    fn an_allocation_failure_is_enomem_and_records_its_size() {
        let e = KernelError::AllocationFailed { bytes: 4096 };
        assert_eq!(ffi(|| Err(e.into())), -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(ef_kernels_last_error_bytes(), 4096);
        assert_eq!(last_message(), "cannot allocate 4096 bytes");

        assert_eq!(ffi(|| Err(CError::NoMemory("cannot allocate x", 512))), -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(ef_kernels_last_error_bytes(), 512);

        assert_eq!(ffi(|| Err(CError::Invalid("not an allocation"))), -1);
        assert_eq!(
            ef_kernels_last_error_bytes(),
            0,
            "a later failure overwrites the byte count"
        );
    }

    #[test]
    fn a_fresh_thread_has_no_last_error() {
        std::thread::spawn(|| {
            assert_eq!(last_message(), "");
            assert_eq!(ef_kernels_last_error_bytes(), 0);
        })
        .join()
        .unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn a_failure_sets_both_the_crt_errno_and_the_last_error_code() {
        extern "C" {
            fn _errno() -> *mut c_int;
        }
        extern "system" {
            fn GetLastError() -> u32;
            fn SetLastError(code: u32);
        }
        unsafe {
            *_errno() = 0;
            SetLastError(0);
        }
        assert_eq!(ffi(|| Err(CError::Invalid("x"))), -1);
        assert_eq!(unsafe { *_errno() }, libc::EINVAL);
        assert_eq!(unsafe { GetLastError() }, libc::EINVAL as u32);
    }

    #[test]
    fn a_success_after_a_failed_system_call_leaves_errno_as_the_caller_set_it() {
        let probe = || {
            let _ = std::fs::File::open("/nonexistent/edgefirst-errno-probe");
            errno::errno().0
        };
        errno::set_errno(errno::Errno(0));
        let inside = guard_value(-1, || Ok(probe()));
        assert_ne!(inside, 0, "the failed open sets errno inside the call");
        assert_eq!(errno::errno().0, 0);
        guard_void(|| {
            assert_ne!(probe(), 0);
        });
        assert_eq!(errno::errno().0, 0);
    }
}
