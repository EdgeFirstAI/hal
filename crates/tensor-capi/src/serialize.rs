// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Serialization: a `(blob, handles)` pair.
//!
//! Export produces a self-describing byte blob, plus the handles it refers
//! to by index. File descriptors travel out of band (`SCM_RIGHTS` on a unix
//! socket, or `pidfd_getfd`).

use std::ffi::c_int;

use edgefirst_tensor::{blob, TensorMemory};

use crate::handle::{tensor_arg, EfTensor};
use crate::last_error::{fail, invalid, set_last_error, shield_int, shield_ptr};

/// Serialize a tensor into a caller-provided blob buffer and handle table.
///
/// Two-call pattern: pass `blob_cap`/`fds_cap` of 0 (or `NULL` buffers) to
/// learn the sizes required, then call again with buffers that large.
/// `*blob_len` and `*fds_len` are written even when the call fails with
/// `ENOSPC`.
///
/// A `NULL` `fds_out` is a zero-capacity handle table: it is refused only
/// when the export produced handles. An inline export, and every export on
/// a platform that shares by handle value inside the blob (Windows),
/// produces none: it succeeds with `fds_out, fds_cap` of `NULL, 0` and
/// reports `*fds_len == 0`.
///
/// The transport mode is chosen from the tensor's storage: a backing with a
/// shareable handle is exported by reference, and one without (`mem`, `pbo`)
/// is inlined.
///
/// @return 0 on success, or -1 with `errno` set: `ENOSPC` when a buffer is
///         too small (with the required lengths written), including a
///         `NULL` `fds_out` on an export that produced handles; `EINVAL` on
///         a null tensor, a null `blob_len` or a null `fds_len`; `ENOMEM`
///         when the blob cannot be allocated; `EIO` if the tensor cannot be
///         serialized or on an internal error.
///
/// # Safety
/// `blob` must be writable for `blob_cap` bytes and `fds` for `fds_cap` ints.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_export(
    t: *const EfTensor,
    blob_out: *mut u8,
    blob_cap: usize,
    blob_len: *mut usize,
    fds_out: *mut c_int,
    fds_cap: usize,
    fds_len: *mut usize,
) -> c_int {
    shield_int(|| {
        if blob_len.is_null() || fds_len.is_null() {
            return invalid("export: null blob_len or fds_len");
        }
        let inner = match tensor_arg(t, "export") {
            Ok(inner) => inner,
            Err(rc) => return rc,
        };
        // `mem` and `pbo` are inlined; every other storage is exported by
        // reference.
        let mode = match inner.memory() {
            TensorMemory::Mem | TensorMemory::Pbo => blob::TransportMode::Inline,
            _ => blob::TransportMode::Reference,
        };
        let (bytes, fds) = match blob::export(inner, mode) {
            Ok(v) => v,
            Err(e @ edgefirst_tensor::Error::AllocationFailed { .. }) => {
                return fail("export", &e);
            }
            Err(e) => {
                set_last_error(&format!("export: {e}"));
                return libc::EIO;
            }
        };

        // SAFETY: both are non-null and writable by this function's
        // contract. Written before the capacity check.
        unsafe {
            *blob_len = bytes.len();
            *fds_len = fds.len();
        }

        // A null handle table is zero capacity.
        let fds_cap = if fds_out.is_null() { 0 } else { fds_cap };
        if blob_out.is_null() || blob_cap < bytes.len() || fds_cap < fds.len() {
            set_last_error("export: a buffer is too small");
            return libc::ENOSPC;
        }
        // SAFETY: `blob_out` is writable for `blob_cap >= bytes.len()` bytes
        // and `fds_out` for `fds_cap >= fds.len()` ints.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), blob_out, bytes.len());
            for (i, fd) in fds.iter().enumerate() {
                *fds_out.add(i) = *fd as c_int;
            }
        }
        0
    })
}

/// Reconstruct a tensor from a blob and its handle table.
///
/// Import dups every handle it retains: the result is independent and the
/// sender may close its own copies as soon as this returns.
///
/// Every length and index inside `blob` is validated against the buffer and
/// against `fds_len` before use.
///
/// @return a new tensor the caller must free with `ef_tensor_free`, or
///         `NULL` with `errno` set: `EINVAL` for a `NULL` or empty blob, a
///         `NULL` `fds_in` with a nonzero `fds_len`, or a blob that does not
///         decode; `ENOMEM` when an allocation fails; `EIO` on an internal
///         error; or another errno translated from the backend's error.
///
/// # Safety
/// `blob` must be readable for `blob_len` bytes and `fds` for `fds_len` ints.
#[no_mangle]
pub unsafe extern "C" fn ef_tensor_import(
    blob_in: *const u8,
    blob_len: usize,
    fds_in: *const c_int,
    fds_len: usize,
) -> *mut EfTensor {
    shield_ptr(|| {
        if blob_in.is_null() || blob_len == 0 {
            return Err(invalid("import: null or empty blob"));
        }
        if fds_in.is_null() && fds_len != 0 {
            return Err(invalid("import: null fds with a nonzero fds_len"));
        }
        // SAFETY: readable for `blob_len` bytes by this function's contract.
        let bytes = unsafe { std::slice::from_raw_parts(blob_in, blob_len) };
        let fds: &[i32] = if fds_len == 0 {
            &[]
        } else {
            // SAFETY: readable for `fds_len` ints by this function's
            // contract.
            unsafe { std::slice::from_raw_parts(fds_in, fds_len) }
        };
        let t = blob::import(bytes, fds).map_err(|e| fail("import", &e))?;
        crate::handle::into_handle(t)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::last_error::outcome;

    fn mem_tensor() -> *mut EfTensor {
        let dims = [3u64, 8];
        let t = unsafe { crate::handle::ef_tensor_new(0, dims.as_ptr(), 2) };
        assert!(!t.is_null());
        t
    }

    #[test]
    fn a_zero_capacity_call_reports_the_sizes_required() {
        let t = mem_tensor();
        let (mut bl, mut fl) = (0usize, 0usize);
        let rc = unsafe {
            ef_tensor_export(
                t,
                std::ptr::null_mut(),
                0,
                &mut bl,
                std::ptr::null_mut(),
                0,
                &mut fl,
            )
        };
        assert_eq!(outcome(rc), libc::ENOSPC);
        assert!(
            bl > 0,
            "the caller must learn the blob size from a failed call"
        );
        unsafe { crate::handle::ef_tensor_free(t) };
    }

    #[test]
    fn a_two_call_export_then_import_round_trips() {
        let t = mem_tensor();
        let (mut bl, mut fl) = (0usize, 0usize);
        unsafe {
            ef_tensor_export(
                t,
                std::ptr::null_mut(),
                0,
                &mut bl,
                std::ptr::null_mut(),
                0,
                &mut fl,
            );
            let mut buf = vec![0u8; bl];
            let mut fds = vec![0 as c_int; fl.max(1)];
            let rc = ef_tensor_export(
                t,
                buf.as_mut_ptr(),
                buf.len(),
                &mut bl,
                fds.as_mut_ptr(),
                fds.len(),
                &mut fl,
            );
            assert_eq!(rc, 0);

            let got = ef_tensor_import(buf.as_ptr(), bl, fds.as_ptr(), fl);
            assert!(!got.is_null(), "a blob this library just wrote must import");
            assert_eq!(crate::handle::ef_tensor_ndim(got), 2);
            crate::handle::ef_tensor_free(got);
            crate::handle::ef_tensor_free(t);
        }
    }

    #[test]
    fn an_export_with_no_handles_accepts_a_null_handle_table() {
        let t = mem_tensor();
        let (mut bl, mut fl) = (0usize, 0usize);
        unsafe {
            ef_tensor_export(
                t,
                std::ptr::null_mut(),
                0,
                &mut bl,
                std::ptr::null_mut(),
                0,
                &mut fl,
            );
            let mut buf = vec![0u8; bl];
            let rc = ef_tensor_export(
                t,
                buf.as_mut_ptr(),
                buf.len(),
                &mut bl,
                std::ptr::null_mut(),
                0,
                &mut fl,
            );
            assert_eq!(rc, 0, "a handleless export must accept a null fds_out");
            assert_eq!(fl, 0, "an inline export carries no handles");

            let got = ef_tensor_import(buf.as_ptr(), bl, std::ptr::null(), 0);
            assert!(!got.is_null(), "the blob that export wrote must import");
            crate::handle::ef_tensor_free(got);
            crate::handle::ef_tensor_free(t);
        }
    }

    #[test]
    fn a_buffer_one_byte_too_small_is_refused_not_truncated() {
        let t = mem_tensor();
        let (mut bl, mut fl) = (0usize, 0usize);
        unsafe {
            ef_tensor_export(
                t,
                std::ptr::null_mut(),
                0,
                &mut bl,
                std::ptr::null_mut(),
                0,
                &mut fl,
            );
            let mut buf = vec![0u8; bl - 1];
            let mut fds = vec![0 as c_int; 4];
            let rc = ef_tensor_export(
                t,
                buf.as_mut_ptr(),
                buf.len(),
                &mut bl,
                fds.as_mut_ptr(),
                fds.len(),
                &mut fl,
            );
            assert_eq!(
                outcome(rc),
                libc::ENOSPC,
                "a short buffer must not be partially filled"
            );
            crate::handle::ef_tensor_free(t);
        }
    }

    #[test]
    fn null_arguments_are_errors_not_crashes() {
        let (mut bl, mut fl) = (0usize, 0usize);
        unsafe {
            assert_eq!(
                outcome(ef_tensor_export(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    &mut bl,
                    std::ptr::null_mut(),
                    0,
                    &mut fl
                )),
                libc::EINVAL
            );
            let t = mem_tensor();
            assert_eq!(
                outcome(ef_tensor_export(
                    t,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    &mut fl
                )),
                libc::EINVAL,
                "a null out-length has nowhere to report the requirement"
            );
            crate::handle::ef_tensor_free(t);
            assert!(ef_tensor_import(std::ptr::null(), 0, std::ptr::null(), 0).is_null());
        }
    }

    #[test]
    fn a_garbage_blob_is_refused_not_trusted() {
        let junk = [0xABu8; 128];
        assert!(
            unsafe { ef_tensor_import(junk.as_ptr(), junk.len(), std::ptr::null(), 0) }.is_null()
        );
    }
}
