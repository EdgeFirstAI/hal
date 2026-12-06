// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The C error convention, the advisory last-error detail, and the lazy
//! quiet panic hook.
//!
//! # The convention
//!
//! Every entry point runs under one of the guards here:
//!
//! * [`shield_int`] / [`shield_status`]: an `int` status, `0` on success and
//!   `-1` with `errno` set on failure.
//! * [`shield_value`]: a value, or a sentinel the entry point documents with
//!   `errno` set on failure.
//! * [`shield_ptr`] / [`shield_const_ptr`]: a pointer, or `NULL` with
//!   `errno` set on failure.
//! * [`shield_void`]: no return value.
//!
//! A guard catches any panic: the entry point returns its failure value,
//! `errno` is `EIO` ([`PANIC_ERRNO`]) and the last error is
//! `"internal error"` ([`PANIC_MESSAGE`]). A `void` entry point records the
//! same last error and `errno`.
//!
//! A failure that recorded no detail of its own records a short description
//! of its `errno`, so every failing call leaves a last error and a class.
//!
//! `errno` is the C runtime's `errno`. On Windows it is also the thread's
//! `GetLastError()` value.
//!
//! # The last error
//!
//! `ef_tensor_last_error_message` follows the `dlerror` convention: the
//! `-1`/`NULL` return and `errno` are the contract, and this string is an
//! advisory one-line reason for a log line. It is `""` when nothing has
//! failed, thread-local, and valid on the calling thread only until that
//! thread's next failing `tensor-capi` call. A successful call leaves it
//! unchanged.
//!
//! # The panic hook
//!
//! The first guarded call in the process installs, once, a panic hook that
//! logs the panic payload at `error` level through the `log` facade instead
//! of printing it. The hook stays installed for the rest of the process. It
//! chains to the hook that was active before it only when
//! `EF_PANIC_VERBOSE=1` is set, which is checked on every panic, or in this
//! crate's own tests.

use std::ffi::{c_char, c_int, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use edgefirst_tensor_abi::EfErrorClass;

/// The `errno` a guarded entry point sets when it catches a panic.
pub const PANIC_ERRNO: c_int = libc::EIO;

/// The last-error message a guarded entry point records when it catches a
/// panic.
pub const PANIC_MESSAGE: &str = "internal error";

/// The most bytes of a caller's string a failure detail repeats.
const ECHO_MAX: usize = 64;

thread_local! {
    /// The calling thread's most recent failure detail. Defaults to empty;
    /// only a failing call overwrites it.
    static LAST: std::cell::RefCell<CString> = std::cell::RefCell::new(CString::default());

    /// The class of that same failure. Written by every path that writes
    /// `LAST`: [`set_last_error`] resets it to `Unspecified`, and
    /// [`set_last_error_classified`] records a class.
    static LAST_CLASS: std::cell::Cell<EfErrorClass> =
        const { std::cell::Cell::new(EfErrorClass::Unspecified) };

    /// The byte count of that same failure when it was an allocation
    /// failure that reported one, else 0.
    static LAST_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };

    /// Number of failure details recorded on this thread.
    static RECORDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Record one line of failure detail for the calling thread, with the class
/// `Unspecified`. NUL bytes in `msg` are replaced by `?`.
pub(crate) fn set_last_error(msg: &str) {
    set_last_error_classified(EfErrorClass::Unspecified, msg);
}

/// Record one line of failure detail and its class for the calling thread.
/// NUL bytes in `msg` are replaced by `?`.
pub(crate) fn set_last_error_classified(class: EfErrorClass, msg: &str) {
    record(class, msg, 0);
}

/// Record one line of failure detail, its class and its byte count for the
/// calling thread. NUL bytes in `msg` are replaced by `?`.
fn record(class: EfErrorClass, msg: &str, bytes: usize) {
    let sanitized = if msg.contains('\0') {
        msg.replace('\0', "?")
    } else {
        msg.to_string()
    };
    let c = CString::new(sanitized).unwrap_or_default();
    let _ = LAST.try_with(|l| *l.borrow_mut() = c);
    let _ = LAST_CLASS.try_with(|c| c.set(class));
    let _ = LAST_BYTES.try_with(|b| b.set(bytes));
    let _ = RECORDS.try_with(|r| r.set(r.get().wrapping_add(1)));
}

/// The first [`ECHO_MAX`] bytes of a caller's string `s`, cut at a character
/// boundary, for a failure detail.
pub(crate) fn echo(s: &str) -> &str {
    if s.len() <= ECHO_MAX {
        return s;
    }
    let mut end = ECHO_MAX;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// The calling thread's last recorded class, for this crate's own tests.
#[cfg(test)]
pub(crate) fn last_class() -> EfErrorClass {
    LAST_CLASS.with(|c| c.get())
}

/// The outcome of a status entry point's return `rc`: 0, or the `errno` that
/// came with its -1. Panics on any other return.
#[cfg(test)]
pub(crate) fn outcome(rc: c_int) -> c_int {
    assert!(
        rc == 0 || rc == -1,
        "a status entry point returned {rc}, not 0 or -1"
    );
    if rc == 0 {
        0
    } else {
        errno::errno().0
    }
}

/// Number of failure details recorded on this thread so far.
pub(crate) fn records() -> u64 {
    RECORDS.try_with(std::cell::Cell::get).unwrap_or(0)
}

/// A recorded failure detail: its class, message and byte count.
pub(crate) struct Detail {
    class: EfErrorClass,
    msg: CString,
    bytes: usize,
}

/// Record a detail for `code` from its `errno` when nothing was recorded
/// since `before`, then return the calling thread's last detail.
pub(crate) fn settle_detail(code: c_int, before: u64) -> Detail {
    if records() == before {
        set_last_error_classified(class_of_errno(code), &describe_errno(code));
    }
    Detail {
        class: LAST_CLASS
            .try_with(std::cell::Cell::get)
            .unwrap_or(EfErrorClass::Unspecified),
        msg: LAST.try_with(|l| l.borrow().clone()).unwrap_or_default(),
        bytes: LAST_BYTES.try_with(std::cell::Cell::get).unwrap_or(0),
    }
}

/// Record `detail` again as the calling thread's last error.
pub(crate) fn replay_detail(detail: &Detail) {
    let _ = LAST.try_with(|l| *l.borrow_mut() = detail.msg.clone());
    let _ = LAST_CLASS.try_with(|c| c.set(detail.class));
    let _ = LAST_BYTES.try_with(|b| b.set(detail.bytes));
    let _ = RECORDS.try_with(|r| r.set(r.get().wrapping_add(1)));
}

/// The calling thread's C runtime `errno` slot.
#[cfg(windows)]
fn crt_errno() -> *mut c_int {
    extern "C" {
        fn _errno() -> *mut c_int;
    }
    // SAFETY: `_errno` takes no arguments and returns the calling thread's
    // CRT errno slot.
    unsafe { _errno() }
}

/// Set the calling thread's `errno`. On Windows, set the C runtime's
/// `errno` first and then `SetLastError`.
pub(crate) fn set_errno(code: c_int) {
    // SAFETY: `crt_errno` returns the calling thread's CRT errno slot.
    #[cfg(windows)]
    unsafe {
        *crt_errno() = code;
    }
    errno::set_errno(errno::Errno(code));
}

/// The calling thread's `errno` as a guard found it on entry: on Windows,
/// the C runtime's `errno` and the `GetLastError()` value.
#[cfg(windows)]
type SavedErrno = (c_int, errno::Errno);
/// The calling thread's `errno` as a guard found it on entry.
#[cfg(not(windows))]
type SavedErrno = errno::Errno;

/// Read the calling thread's `errno`.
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

/// Write back the `errno` [`save_errno`] read: on Windows, the C runtime's
/// `errno` first and then `SetLastError`.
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

/// Record `e`, prefixed by `what`, with its class and, for an allocation
/// failure, its byte count, and return the `errno`
/// [`crate::map::errno_for`] maps it to.
pub(crate) fn fail(what: &str, e: &edgefirst_tensor::Error) -> c_int {
    let bytes = match e {
        edgefirst_tensor::Error::AllocationFailed { bytes } => *bytes,
        _ => 0,
    };
    record(class_of(e), &format!("{what}: {e}"), bytes);
    crate::map::errno_for(e)
}

/// Record `msg` with the class `InvalidArgument` and return `EINVAL`.
pub(crate) fn invalid(msg: &str) -> c_int {
    set_last_error_classified(EfErrorClass::InvalidArgument, msg);
    libc::EINVAL
}

/// The class a failure that recorded none of its own is given, from its
/// `errno`.
fn class_of_errno(code: c_int) -> EfErrorClass {
    match code {
        libc::EINVAL => EfErrorClass::InvalidArgument,
        libc::ENOMEM => EfErrorClass::AllocationFailed,
        libc::ENOTSUP | libc::ENOSYS => EfErrorClass::NotSupported,
        libc::EACCES | libc::EBUSY => EfErrorClass::InvalidOperation,
        _ => EfErrorClass::Unspecified,
    }
}

/// The detail a failure that recorded none of its own is given, from its
/// `errno`.
fn describe_errno(code: c_int) -> String {
    let text = match code {
        libc::EINVAL => "invalid argument",
        libc::ENOMEM => "cannot allocate memory",
        libc::EIO => "input/output error",
        libc::ENOTSUP => "not supported",
        libc::ENOSYS => "not implemented on this platform",
        libc::EACCES => "access denied",
        libc::EBUSY => "busy",
        libc::ERANGE => "out of range",
        libc::EAGAIN => "would block",
        libc::ENOSPC => "buffer too small",
        libc::EALREADY => "already initialized",
        libc::EBADMSG => "bad message",
        libc::EDOM => "argument out of domain",
        _ => return format!("failed with errno {code}"),
    };
    text.to_string()
}

/// Report a failure with `code`: record a detail when the call recorded none
/// since `before`, then set `errno`. A `code` of 0 is reported as `EIO`.
fn report_failure(code: c_int, before: u64) {
    let code = if code == 0 { libc::EIO } else { code };
    if records() == before {
        set_last_error_classified(class_of_errno(code), &describe_errno(code));
    }
    set_errno(code);
}

/// Report a caught panic: the last error is [`PANIC_MESSAGE`] and `errno`
/// is [`PANIC_ERRNO`].
fn report_panic() {
    set_last_error(PANIC_MESSAGE);
    set_errno(PANIC_ERRNO);
}

/// Run an entry point that returns a value. `f` returns the value, or the
/// `errno` to fail with. On failure, or when `f` panics, `errno` is set and
/// `fail` is returned. On success `errno` is left as it was on entry.
pub(crate) fn shield_value<T>(fail: T, f: impl FnOnce() -> Result<T, c_int>) -> T {
    let saved = save_errno();
    ensure_hook_installed();
    let before = records();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => {
            restore_errno(saved);
            v
        }
        Ok(Err(code)) => {
            report_failure(code, before);
            fail
        }
        Err(payload) => {
            drop(payload);
            report_panic();
            fail
        }
    }
}

/// Run an entry point that returns an `int` status. `f` returns `0`, or the
/// `errno` to fail with. Returns `0`, or `-1` with `errno` set.
pub(crate) fn shield_int(f: impl FnOnce() -> c_int) -> c_int {
    shield_value(-1, || match f() {
        0 => Ok(0),
        code => Err(code),
    })
}

/// Run an entry point that returns an `int` status. `f` returns `Ok(())`, or
/// the `errno` to fail with. Returns `0`, or `-1` with `errno` set.
pub(crate) fn shield_status(f: impl FnOnce() -> Result<(), c_int>) -> c_int {
    shield_value(-1, || f().map(|()| 0))
}

/// Run an entry point that returns a pointer. `f` returns the pointer, or
/// the `errno` to fail with. Returns `NULL` with `errno` set on failure.
pub(crate) fn shield_ptr<T>(f: impl FnOnce() -> Result<*mut T, c_int>) -> *mut T {
    shield_value(std::ptr::null_mut(), f)
}

/// [`shield_ptr`] for an entry point that returns a `const` pointer.
pub(crate) fn shield_const_ptr<T>(f: impl FnOnce() -> Result<*const T, c_int>) -> *const T {
    shield_value(std::ptr::null(), f)
}

/// Run an entry point that returns nothing. A panic in `f` is caught and
/// reported as [`report_panic`] does; otherwise `errno` is left as it was on
/// entry.
pub(crate) fn shield_void(f: impl FnOnce()) {
    let saved = save_errno();
    ensure_hook_installed();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => restore_errno(saved),
        Err(payload) => {
            drop(payload);
            report_panic();
        }
    }
}

/// Map a backend error onto the wire class.
pub(crate) fn class_of(e: &edgefirst_tensor::Error) -> EfErrorClass {
    use edgefirst_tensor::Error as E;
    match e {
        E::InvalidArgument(_) | E::InvalidMemoryType(_) | E::InvalidSize(_) => {
            EfErrorClass::InvalidArgument
        }
        #[cfg(target_os = "linux")]
        E::UnknownBufferType(_) | E::UnknownDeviceType(..) => EfErrorClass::InvalidArgument,
        E::InvalidShape(_) | E::ShapeMismatch(_) | E::NdArrayError(_) => EfErrorClass::InvalidShape,
        E::InsufficientCapacity { .. } => EfErrorClass::InsufficientCapacity,
        E::BatchIndexOutOfBounds { .. } => EfErrorClass::BatchIndexOutOfBounds,
        E::RegionOutOfBounds { .. } => EfErrorClass::RegionOutOfBounds,
        E::NotImplemented(_) => EfErrorClass::NotSupported,
        E::InvalidOperation(_)
        | E::PboDisconnected
        | E::PboMapped
        | E::PartialWriteRequiresReadWrite(_)
        | E::CpuAccessDenied { .. } => EfErrorClass::InvalidOperation,
        E::QuantizationInvalid { .. } => EfErrorClass::QuantizationInvalid,
        E::AllocationFailed { .. } => EfErrorClass::AllocationFailed,
        E::IoError(_) => EfErrorClass::AllocationFailed,
        #[cfg(unix)]
        E::NixError(_) => EfErrorClass::AllocationFailed,
    }
}

/// Advisory detail for the calling thread's last failing `tensor-capi` call,
/// `""` if none has failed yet.
///
/// The returned pointer is valid only until this thread's next failing
/// `tensor-capi` call (or the thread's exit); a caller that wants to keep
/// the text must copy it out before calling in again. The string is a log
/// line and is not meant to be parsed. A call that caught an internal panic
/// records `"internal error"`.
///
/// Every failing call sets `errno`. On Windows it also sets
/// `GetLastError()` to the same value, after `errno`: read
/// `GetLastError()` when the caller's C runtime is not this library's.
///
/// @return the message; never `NULL`. Sets no `errno`.
///
/// # Safety
/// The returned pointer must not be read after this thread makes another
/// `tensor-capi` call, or after this thread exits.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_last_error_message() -> *const c_char {
    shield_value(c"".as_ptr(), || {
        Ok(LAST
            .try_with(|l| l.borrow().as_ptr())
            .unwrap_or(c"".as_ptr()))
    })
}

/// Which kind of failure the calling thread's last failing `ef_tensor_*`
/// call was; `EF_ERROR_CLASS_UNSPECIFIED` (0) if none has failed yet, or if
/// that failure recorded no class.
///
/// The companion to [`ef_tensor_last_error_message`]. Unlike that string,
/// this value may be programmed against.
///
/// Thread-local, set by every failing call, unchanged by a successful one.
/// Read it immediately after the call that returned `-1` or `NULL`, before
/// making another.
///
/// @return an `ef_error_class` code. Sets no `errno`.
///
/// # Safety
/// Safe to call at any time.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_last_error_class() -> u32 {
    shield_value(EfErrorClass::Unspecified as u32, || {
        Ok(LAST_CLASS
            .try_with(std::cell::Cell::get)
            .unwrap_or(EfErrorClass::Unspecified) as u32) // NOSONAR
    })
}

/// The size in bytes of the allocation the calling thread's last failing
/// `ef_tensor_*` call could not make.
///
/// The companion to [`ef_tensor_last_error_class`] for
/// `EF_ERROR_CLASS_ALLOCATION_FAILED`. Thread-local, set by every failing
/// call, unchanged by a successful one. Read it immediately after the call
/// that returned `-1` or `NULL`, before making another.
///
/// @return the byte count; `SIZE_MAX` when the size overflowed. 0 when
///         nothing has failed yet, when the last failure was not an
///         allocation failure, or when it reported no size. Sets no `errno`.
///
/// # Safety
/// Safe to call at any time.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_last_error_bytes() -> usize {
    shield_value(0, || {
        Ok(LAST_BYTES.try_with(std::cell::Cell::get).unwrap_or(0))
    })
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
pub(crate) unsafe extern "C" fn ef_tensor_test_panic() -> c_int {
    shield_int(|| panic!("deliberate: test panic"))
}

#[cfg(test)]
mod tests {
    use crate::handle::{ef_tensor_free, ef_tensor_new};
    use edgefirst_tensor_abi::EfTensorView;

    #[test]
    fn a_failing_map_records_detail_and_success_does_not_disturb_it() {
        let dims = [4u64];
        let t = unsafe { ef_tensor_new(0, dims.as_ptr(), 1) };
        let mut view = EfTensorView {
            ptr: std::ptr::null_mut(),
            len: 0,
        };
        assert_eq!(unsafe { crate::map::ef_tensor_map(t, 9, &mut view) }, -1);
        assert_eq!(errno::errno().0, libc::EINVAL);
        let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert!(msg.to_str().unwrap().contains("access"));

        // A subsequent successful map and unmap leave the recorded detail in
        // place.
        assert_eq!(unsafe { crate::map::ef_tensor_map(t, 1, &mut view) }, 0); // Read
        let msg_after_success =
            unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert!(
            msg_after_success.to_str().unwrap().contains("access"),
            "a successful call must not clear or overwrite the last failure detail"
        );
        assert_eq!(unsafe { crate::map::ef_tensor_unmap(t) }, 0);

        unsafe { ef_tensor_free(t) };
    }

    #[test]
    fn a_panicking_entry_point_returns_minus_one_with_eio_and_internal_error() {
        errno::set_errno(errno::Errno(0));
        let rc = unsafe { super::ef_tensor_test_panic() };
        assert_eq!(rc, -1);
        assert_eq!(errno::errno().0, libc::EIO);
        let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert_eq!(msg.to_str().unwrap(), "internal error");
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
    fn a_panicking_pointer_entry_point_returns_null_with_eio_and_resets_the_class() {
        use edgefirst_tensor_abi::EfErrorClass;
        // Leave a class behind, as an earlier failing call would.
        super::set_last_error_classified(EfErrorClass::RegionOutOfBounds, "earlier failure");
        errno::set_errno(errno::Errno(0));
        let p: *mut u8 = super::shield_ptr(|| panic!("deliberate: pointer boom"));
        assert!(p.is_null());
        assert_eq!(errno::errno().0, libc::EIO);
        assert_eq!(
            unsafe { super::ef_tensor_last_error_class() },
            EfErrorClass::Unspecified as u32,
            "a caught panic must reset the class to Unspecified, not leave a stale one"
        );
        let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert_eq!(msg.to_str().unwrap(), "internal error");
    }

    #[test]
    fn a_panicking_void_entry_point_records_internal_error_and_eio() {
        errno::set_errno(errno::Errno(0));
        super::shield_void(|| panic!("deliberate: void boom"));
        assert_eq!(errno::errno().0, libc::EIO);
        let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert_eq!(msg.to_str().unwrap(), "internal error");
    }

    #[test]
    fn a_failure_with_no_detail_of_its_own_records_one_from_its_errno() {
        use edgefirst_tensor_abi::EfErrorClass;
        super::set_last_error("earlier failure");
        assert_eq!(super::shield_int(|| libc::ENOMEM), -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert_eq!(msg.to_str().unwrap(), "cannot allocate memory");
        assert_eq!(super::last_class(), EfErrorClass::AllocationFailed);
    }

    #[test]
    fn a_failure_keeps_the_detail_it_recorded() {
        let rc = super::shield_int(|| super::invalid("the thing is NULL"));
        assert_eq!(rc, -1);
        assert_eq!(errno::errno().0, libc::EINVAL);
        let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert_eq!(msg.to_str().unwrap(), "the thing is NULL");
    }

    #[test]
    fn a_value_entry_point_returns_its_value_or_its_sentinel() {
        assert_eq!(super::shield_value(-1i64, || Ok(7)), 7);
        assert_eq!(super::shield_value(-1i64, || Err(libc::ERANGE)), -1);
        assert_eq!(errno::errno().0, libc::ERANGE);
    }

    #[test]
    fn a_successful_call_leaves_errno_alone() {
        errno::set_errno(errno::Errno(libc::EEXIST));
        assert_eq!(super::shield_int(|| 0), 0);
        assert_eq!(errno::errno().0, libc::EEXIST);
    }

    #[test]
    fn an_echo_is_cut_at_a_character_boundary() {
        assert_eq!(super::echo("NV12"), "NV12");
        let long = "é".repeat(100);
        assert_eq!(super::echo(&long).len(), super::ECHO_MAX);
        let odd = format!("a{long}");
        assert_eq!(super::echo(&odd).len(), super::ECHO_MAX - 1);
    }

    #[test]
    fn set_last_error_sanitizes_embedded_nul_bytes() {
        super::set_last_error("bad\0byte");
        let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
        assert_eq!(msg.to_str().unwrap(), "bad?byte");
    }

    #[test]
    fn no_failure_yet_on_this_thread_reads_as_empty() {
        // A fresh OS thread's thread-local starts at its default.
        let handle = std::thread::spawn(|| {
            let msg = unsafe { std::ffi::CStr::from_ptr(super::ef_tensor_last_error_message()) };
            msg.to_str().unwrap().to_string()
        });
        assert_eq!(handle.join().unwrap(), "");
    }

    #[cfg(windows)]
    #[test]
    fn a_failure_sets_both_the_crt_errno_and_the_last_error_code() {
        use std::ffi::c_int;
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
        assert_eq!(super::shield_int(|| libc::EINVAL), -1);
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
        let inside = super::shield_value(-1, || Ok(probe()));
        assert_ne!(inside, 0, "the failed open sets errno inside the call");
        assert_eq!(errno::errno().0, 0);
        super::shield_void(|| {
            assert_ne!(probe(), 0);
        });
        assert_eq!(errno::errno().0, 0);
    }
}
