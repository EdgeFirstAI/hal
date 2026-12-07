// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The C error convention, the advisory last-error detail, and the lazy
//! quiet panic hook.
//!
//! # The convention
//!
//! Every entry point runs under one of the guards here:
//!
//! * [`guard`]: an `int` status, `0` on success and `-1` with `errno` set on
//!   failure.
//! * [`guard_value`]: a value, or a sentinel the entry point documents with
//!   `errno` set on failure.
//! * [`guard_new`] / [`guard_ptr`] / [`guard_const_ptr`]: a pointer, or
//!   `NULL` with `errno` set on failure.
//! * [`guard_void`]: no return value.
//!
//! A guard catches any panic: the entry point returns its failure value,
//! `errno` is `EIO` ([`PANIC_ERRNO`]) and the last error is
//! `"internal error"` ([`PANIC_MESSAGE`]). A `void` entry point records the
//! same last error and `errno`.
//!
//! A failure that recorded no detail of its own records a short description
//! of its `errno`, so every failing call leaves a last error.
//!
//! `errno` is the C runtime's `errno`. On Windows it is also the thread's
//! `GetLastError()` value.
//!
//! # The last error
//!
//! `ef_codec_last_error_message` follows the `dlerror` convention: the
//! `-1`/`NULL` return and `errno` are the contract, and this string is an
//! advisory one-line reason for a log line. It is `""` when nothing has
//! failed, thread-local, and valid on the calling thread only until that
//! thread's next failing `codec-capi` call. A successful call leaves it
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

use edgefirst_codec::CodecError;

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

    /// The byte count of that same failure when it was an allocation
    /// failure, else 0.
    static LAST_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };

    /// Number of failure details recorded on this thread.
    static RECORDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Record one line of failure detail for the calling thread, with no byte
/// count. NUL bytes in `msg` are replaced by `?`.
pub(crate) fn set_last(msg: &str) {
    record(msg, 0);
}

/// Record one line of failure detail and its byte count for the calling
/// thread. NUL bytes in `msg` are replaced by `?`.
fn record(msg: &str, bytes: usize) {
    let sanitized = if msg.contains('\0') {
        msg.replace('\0', "?")
    } else {
        msg.to_string()
    };
    let c = CString::new(sanitized).unwrap_or_default();
    let _ = LAST.try_with(|l| *l.borrow_mut() = c);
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

/// The calling thread's last error message, for this crate's own tests.
#[cfg(test)]
pub(crate) fn last_message() -> String {
    // SAFETY: the pointer is read before this thread calls in again.
    unsafe { std::ffi::CStr::from_ptr(ef_codec_last_error_message()) }
        .to_string_lossy()
        .into_owned()
}

/// Number of failure details recorded on this thread so far.
fn records() -> u64 {
    RECORDS.try_with(std::cell::Cell::get).unwrap_or(0)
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

/// The `errno` for a tensor error: `EACCES` for a CPU access the tensor's
/// declaration does not cover, `ENOMEM` for an allocation failure, else
/// `EIO`.
fn tensor_errno(e: &edgefirst_tensor::Error) -> c_int {
    if e.cpu_access_denied().is_some() {
        return libc::EACCES;
    }
    match e {
        edgefirst_tensor::Error::AllocationFailed { .. } => libc::ENOMEM,
        _ => libc::EIO,
    }
}

/// The `errno` for a codec error: `EACCES` for a tensor whose declared CPU
/// access does not cover the work, `ENOSPC` for a destination too small,
/// `EAGAIN` when the caller holds every decoded frame, `ENOMEM` when an
/// allocation fails.
pub(crate) fn errno_for(e: &CodecError) -> c_int {
    match e {
        CodecError::InsufficientCapacity { .. } => libc::ENOSPC,
        CodecError::UnsupportedDtype(_)
        | CodecError::UnsupportedFormat(_)
        | CodecError::Unsupported(_) => libc::ENOTSUP,
        CodecError::InvalidData(_) => libc::EBADMSG,
        CodecError::Io(io) => match io.kind() {
            std::io::ErrorKind::NotFound => libc::ENOENT,
            std::io::ErrorKind::OutOfMemory => libc::ENOMEM,
            _ => libc::EIO,
        },
        CodecError::Tensor(t) => tensor_errno(t),
        CodecError::Device { .. } => libc::EIO,
        CodecError::NoDevice(_) => libc::ENODEV,
        CodecError::InvalidConfig(_) | CodecError::InvalidInput(_) => libc::EINVAL,
        CodecError::Timeout(_) => libc::ETIMEDOUT,
        CodecError::PoolExhausted { .. } => libc::EAGAIN,
        CodecError::AllocationFailed { .. } => libc::ENOMEM,
    }
}

/// The byte count of an allocation failure `e` carries, else 0.
fn bytes_of(e: &CodecError) -> usize {
    match e {
        CodecError::AllocationFailed { bytes }
        | CodecError::Tensor(edgefirst_tensor::Error::AllocationFailed { bytes }) => *bytes,
        _ => 0,
    }
}

/// Records `e`, with its byte count for an allocation failure, as the
/// thread's last error and returns its errno.
pub(crate) fn fail(e: &CodecError) -> c_int {
    record(&e.to_string(), bytes_of(e));
    errno_for(e)
}

/// [`fail`] for an error from `edgefirst-tensor`.
pub(crate) fn fail_tensor(e: &edgefirst_tensor::Error) -> c_int {
    let bytes = match e {
        edgefirst_tensor::Error::AllocationFailed { bytes } => *bytes,
        _ => 0,
    };
    record(&e.to_string(), bytes);
    tensor_errno(e)
}

/// Records a refused allocation of `bytes` bytes for `what` and returns
/// `ENOMEM`.
pub(crate) fn fail_alloc(what: &str, bytes: usize) -> c_int {
    record(&format!("{what}: cannot allocate {bytes} bytes"), bytes);
    libc::ENOMEM
}

/// A C string of `s` with any NUL replaced by `?`, allocated fallibly;
/// `ENOMEM` recorded for `what` when the allocation fails.
pub(crate) fn try_cstring(what: &str, s: &str) -> Result<CString, c_int> {
    let len = s.len().saturating_add(1);
    let mut bytes: Vec<u8> = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| fail_alloc(what, len))?;
    bytes.extend(s.bytes().map(|b| if b == 0 { b'?' } else { b }));
    Ok(CString::new(bytes).unwrap_or_default())
}

/// Records why a call failed and returns `rc`.
pub(crate) fn refuse(rc: c_int, why: &str) -> c_int {
    set_last(why);
    rc
}

/// Records a bad argument and returns `EINVAL`.
pub(crate) fn invalid(what: &str) -> c_int {
    refuse(libc::EINVAL, what)
}

/// The detail a failure that recorded none of its own is given, from its
/// `errno`.
fn describe_errno(code: c_int) -> String {
    let text = match code {
        libc::EINVAL => "invalid argument",
        libc::ENOMEM => "cannot allocate memory",
        libc::EIO => "input/output error",
        libc::ENOTSUP => "not supported",
        libc::EACCES => "access denied",
        libc::ENOSPC => "buffer too small",
        libc::ENODEV => "no such device",
        libc::EAGAIN => "resource temporarily unavailable",
        libc::ETIMEDOUT => "timed out",
        libc::EBADMSG => "bad message",
        libc::ENOENT => "no such file or directory",
        _ => return format!("failed with errno {code}"),
    };
    text.to_string()
}

/// Report a failure with `code`: record a detail when the call recorded none
/// since `before`, then set `errno`. A `code` of 0 is reported as `EIO`.
fn report_failure(code: c_int, before: u64) {
    let code = if code == 0 { libc::EIO } else { code };
    if records() == before {
        set_last(&describe_errno(code));
    }
    set_errno(code);
}

/// Report a caught panic: the last error is [`PANIC_MESSAGE`] and `errno`
/// is [`PANIC_ERRNO`].
fn report_panic() {
    set_last(PANIC_MESSAGE);
    set_errno(PANIC_ERRNO);
}

/// Run an entry point that returns a value. `f` returns the value, or the
/// `errno` to fail with. On failure, or when `f` panics, `errno` is set and
/// `fail` is returned. On success `errno` is left as it was on entry.
pub(crate) fn guard_value<T>(fail: T, f: impl FnOnce() -> Result<T, c_int>) -> T {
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

/// Run an entry point that returns an `int` status. `body` returns `0`, or
/// the `errno` to fail with. Returns `0`, or `-1` with `errno` set.
pub(crate) fn guard(body: impl FnOnce() -> c_int) -> c_int {
    guard_value(-1, || match body() {
        0 => Ok(0),
        code => Err(code),
    })
}

/// Run an entry point that returns a new object. `body` returns the object,
/// or the `errno` to fail with. Returns `NULL` with `errno` set on failure.
pub(crate) fn guard_new<T>(body: impl FnOnce() -> Result<T, c_int>) -> *mut T {
    guard_ptr(|| body().map(|v| Box::into_raw(Box::new(v))))
}

/// Run an entry point that returns a pointer. `body` returns the pointer, or
/// the `errno` to fail with. Returns `NULL` with `errno` set on failure.
pub(crate) fn guard_ptr<T>(body: impl FnOnce() -> Result<*mut T, c_int>) -> *mut T {
    guard_value(std::ptr::null_mut(), body)
}

/// [`guard_ptr`] for an entry point that returns a `const` pointer.
pub(crate) fn guard_const_ptr<T>(body: impl FnOnce() -> Result<*const T, c_int>) -> *const T {
    guard_value(std::ptr::null(), body)
}

/// Run an entry point that returns nothing. A panic in `body` is caught and
/// reported as [`report_panic`] does; otherwise `errno` is left as it was on
/// entry.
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

/// Advisory detail for the calling thread's last failing `codec-capi` call,
/// `""` if none has failed yet.
///
/// The returned pointer is valid only until this thread's next failing
/// `codec-capi` call (or the thread's exit); a caller that wants to keep the
/// text must copy it out before calling in again. The string is a log line
/// and is not meant to be parsed. A call that caught an internal panic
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
/// `codec-capi` call, or after this thread exits.
#[no_mangle]
pub unsafe extern "C" fn ef_codec_last_error_message() -> *const c_char {
    guard_value(c"".as_ptr(), || {
        Ok(LAST
            .try_with(|l| l.borrow().as_ptr())
            .unwrap_or(c"".as_ptr()))
    })
}

/// The size in bytes of the allocation the calling thread's last failing
/// `codec-capi` call could not make.
///
/// Thread-local, set by every failing call, unchanged by a successful one.
/// Read it immediately after the call that failed with `errno` `ENOMEM`,
/// before making another.
///
/// @return the byte count; `SIZE_MAX` when the size overflowed. 0 when
///         nothing has failed yet, when the last failure was not an
///         allocation failure, or when it reported no size. Sets no `errno`.
///
/// # Safety
/// Safe to call at any time.
#[no_mangle]
pub unsafe extern "C" fn ef_codec_last_error_bytes() -> usize {
    guard_value(0, || {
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
            if cfg!(test) || std::env::var("EF_PANIC_VERBOSE").as_deref() == Ok("1") {
                previous(info);
            }
        }));
    });
}

/// An entry point that panics, for this crate's own tests.
#[cfg(test)]
pub(crate) unsafe extern "C" fn ef_codec_test_panic() -> c_int {
    guard(|| panic!("deliberate: test panic"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use edgefirst_codec::{Codec, Direction, Engine, UnsupportedFeature};

    #[test]
    fn each_error_class_has_its_errno() {
        let cases = [
            (CodecError::NoDevice("x".into()), libc::ENODEV),
            (
                CodecError::Unsupported(UnsupportedFeature::Codec {
                    codec: Codec::Hevc,
                    direction: Direction::Encode,
                    engine: Engine::Auto,
                }),
                libc::ENOTSUP,
            ),
            (CodecError::PoolExhausted { held: 4, pool: 4 }, libc::EAGAIN),
            (CodecError::AllocationFailed { bytes: 64 }, libc::ENOMEM),
            (
                CodecError::Tensor(edgefirst_tensor::Error::AllocationFailed { bytes: 64 }),
                libc::ENOMEM,
            ),
            (
                CodecError::Io(std::io::Error::from(std::io::ErrorKind::OutOfMemory)),
                libc::ENOMEM,
            ),
            (
                CodecError::Tensor(edgefirst_tensor::Error::InvalidSize(3)),
                libc::EIO,
            ),
            (CodecError::Timeout("x".into()), libc::ETIMEDOUT),
            (CodecError::InvalidConfig("x".into()), libc::EINVAL),
            (CodecError::InvalidInput("x".into()), libc::EINVAL),
            (CodecError::InvalidData("x".into()), libc::EBADMSG),
            (
                CodecError::Io(std::io::Error::from(std::io::ErrorKind::NotFound)),
                libc::ENOENT,
            ),
            (
                CodecError::Io(std::io::Error::from(std::io::ErrorKind::PermissionDenied)),
                libc::EIO,
            ),
            (
                CodecError::InsufficientCapacity {
                    image: (2, 2),
                    tensor: (1, 1),
                },
                libc::ENOSPC,
            ),
        ];
        for (e, errno) in cases {
            assert_eq!(errno_for(&e), errno, "{e}");
        }
    }

    #[test]
    fn a_panicking_entry_point_returns_minus_one_with_eio_and_internal_error() {
        errno::set_errno(errno::Errno(0));
        let rc = unsafe { ef_codec_test_panic() };
        assert_eq!(rc, -1);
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
    fn a_panicking_pointer_entry_point_returns_null_with_eio() {
        errno::set_errno(errno::Errno(0));
        let p: *mut u8 = guard_new(|| -> Result<u8, c_int> { panic!("deliberate: new panic") });
        assert!(p.is_null());
        assert_eq!(errno::errno().0, libc::EIO);
        assert_eq!(last_message(), "internal error");
        errno::set_errno(errno::Errno(0));
        let p: *const u8 = guard_const_ptr(|| panic!("deliberate: pointer panic"));
        assert!(p.is_null());
        assert_eq!(errno::errno().0, libc::EIO);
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
        assert_eq!(guard(|| invalid("the thing is NULL")), -1);
        assert_eq!(errno::errno().0, libc::EINVAL);
        assert_eq!(last_message(), "the thing is NULL");
    }

    #[test]
    fn a_success_leaves_errno_and_the_last_error_unchanged() {
        assert_eq!(guard(|| invalid("the earlier failure")), -1);
        errno::set_errno(errno::Errno(libc::EEXIST));
        assert_eq!(guard(|| 0), 0);
        assert_eq!(guard_value(0usize, || Ok(7)), 7);
        assert!(!guard_ptr(|| Ok(std::ptr::NonNull::<u8>::dangling().as_ptr())).is_null());
        let p = guard_new(|| Ok(1u8));
        assert!(!p.is_null());
        drop(unsafe { Box::from_raw(p) });
        guard_void(|| {});
        assert_eq!(errno::errno().0, libc::EEXIST);
        assert_eq!(last_message(), "the earlier failure");
    }

    #[test]
    fn a_failure_with_no_detail_of_its_own_records_one_from_its_errno() {
        set_last("earlier failure");
        assert_eq!(guard(|| libc::ENOMEM), -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(last_message(), "cannot allocate memory");
        let p: *mut u8 = guard_new(|| -> Result<u8, c_int> { Err(libc::ENOTSUP) });
        assert!(p.is_null());
        assert_eq!(errno::errno().0, libc::ENOTSUP);
        assert_eq!(last_message(), "not supported");
        assert_eq!(guard(|| 1234), -1);
        assert_eq!(last_message(), "failed with errno 1234");
    }

    #[test]
    fn a_zero_errno_is_reported_as_eio() {
        assert!(guard_ptr(|| -> Result<*mut u8, c_int> { Err(0) }).is_null());
        assert_eq!(errno::errno().0, libc::EIO);
    }

    #[test]
    fn an_allocation_failure_is_enomem_and_records_its_size() {
        let e = CodecError::AllocationFailed { bytes: 4096 };
        assert_eq!(guard(|| fail(&e)), -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(unsafe { ef_codec_last_error_bytes() }, 4096);
        assert_eq!(last_message(), "cannot allocate 4096 bytes");

        let e = CodecError::Tensor(edgefirst_tensor::Error::AllocationFailed { bytes: 512 });
        assert_eq!(guard(|| fail(&e)), -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(unsafe { ef_codec_last_error_bytes() }, 512);

        let e = edgefirst_tensor::Error::AllocationFailed { bytes: usize::MAX };
        assert_eq!(guard(|| fail_tensor(&e)), -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(unsafe { ef_codec_last_error_bytes() }, usize::MAX);

        assert_eq!(guard(|| invalid("not an allocation")), -1);
        assert_eq!(
            unsafe { ef_codec_last_error_bytes() },
            0,
            "a later failure overwrites the byte count"
        );
    }

    #[test]
    fn a_refused_reservation_is_enomem_with_its_size() {
        let len = usize::MAX / 8;
        let rc = guard(
            || match edgefirst_tensor::alloc::try_vec_with_capacity::<u64>(len) {
                Ok(_) => 0,
                Err(e) => fail_tensor(&e),
            },
        );
        assert_eq!(rc, -1);
        assert_eq!(errno::errno().0, libc::ENOMEM);
        assert_eq!(unsafe { ef_codec_last_error_bytes() }, len * 8);
    }

    #[test]
    fn set_last_sanitizes_embedded_nul_bytes() {
        set_last("bad\0byte");
        assert_eq!(last_message(), "bad?byte");
    }

    #[test]
    fn no_failure_yet_on_this_thread_reads_as_empty() {
        let handle = std::thread::spawn(last_message);
        assert_eq!(handle.join().unwrap(), "");
    }

    #[test]
    fn a_c_string_replaces_nul_bytes() {
        let c = try_cstring("x", "a\0b").unwrap();
        assert_eq!(c.as_bytes(), b"a?b");
        assert_eq!(try_cstring("x", "").unwrap().as_bytes(), b"");
    }

    #[test]
    fn an_echo_is_cut_at_a_character_boundary() {
        assert_eq!(echo("NV12"), "NV12");
        let long = "é".repeat(100);
        assert_eq!(echo(&long).len(), ECHO_MAX);
        let odd = format!("a{long}");
        assert_eq!(echo(&odd).len(), ECHO_MAX - 1);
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
        assert_eq!(guard(|| libc::EINVAL), -1);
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
        let inside = super::guard_value(-1, || Ok(probe()));
        assert_ne!(inside, 0, "the failed open sets errno inside the call");
        assert_eq!(errno::errno().0, 0);
        super::guard_void(|| {
            assert_ne!(probe(), 0);
        });
        assert_eq!(errno::errno().0, 0);
    }
}
