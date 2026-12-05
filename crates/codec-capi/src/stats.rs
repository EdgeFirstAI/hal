// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Usage of the internal buffers an image decoder holds, and their release.

use std::ffi::{c_int, CStr};

use edgefirst_tensor_abi::{EfBufferMemory, EfBufferStats};

use crate::decoder::EfImageDecoder;
use crate::error::{guard, invalid, set_last};

/// The string reported for a backend or buffer missing from the tables.
const UNKNOWN: &CStr = c"unknown";

/// Every backend `ImageDecoder::buffer_stats` reports.
const BACKENDS: [&CStr; 1] = [c"codec"];

/// Every buffer name `ImageDecoder::buffer_stats` reports.
const NAMES: [&CStr; 6] = [
    c"png_scratch",
    c"input_buffer",
    c"mcu_scratch",
    c"huffman_cache",
    c"v4l2_output_buffer",
    c"v4l2_capture_scratch",
];

/// The entry of `table` spelling `s`, or [`UNKNOWN`].
fn static_cstr(table: &[&'static CStr], s: &str) -> &'static CStr {
    table
        .iter()
        .copied()
        .find(|c| c.to_bytes() == s.as_bytes())
        .unwrap_or(UNKNOWN)
}

/// The C entry for one buffer, its strings drawn from the static tables.
fn entry(s: &edgefirst_tensor::BufferStats) -> EfBufferStats {
    EfBufferStats {
        backend: static_cstr(&BACKENDS, s.backend).as_ptr(),
        name: static_cstr(&NAMES, s.name).as_ptr(),
        memory: EfBufferMemory::from(s.memory) as u32,
        bytes: s.bytes,
        allocations: s.allocations,
        uses: s.uses,
    }
}

/// Free every internal buffer [`ef_image_decoder_buffer_stats`] lists.
/// Allocation and use counts are kept, and the next decode allocates the
/// buffers it needs again. An open V4L2 JPEG decoder stops its stream to
/// free its driver buffer.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` decoder, or `EIO` on
///         an internal error.
///
/// # Safety
/// `d` must be `NULL` or a live decoder.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_release_buffers(d: *mut EfImageDecoder) -> c_int {
    guard(|| {
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("ef_image_decoder_release_buffers: the decoder is NULL");
        };
        d.inner.release_buffers();
        0
    })
}

/// Usage of every internal buffer the decoder holds: one entry per buffer,
/// each naming the backend `"codec"`. The entries are `png_scratch`,
/// `input_buffer`, `mcu_scratch` and `huffman_cache`, then, once the V4L2
/// JPEG decoder is open, `v4l2_output_buffer` (driver-mapped memory) and
/// `v4l2_capture_scratch` (DMA-BUF). The `ef_buffer_stats` type and
/// `ef_buffer_memory` codes are declared in `edgefirst/tensor.h`.
///
/// Writes `*count`, the number of entries, and when `capacity` is at least
/// that, the entries to `out`. A call with `out` `NULL` and `capacity` 0
/// asks for the count.
///
/// ```c
/// size_t n = 0;
/// ef_image_decoder_buffer_stats(d, NULL, 0, &n); // -1, ENOSPC
/// ef_buffer_stats *stats = calloc(n, sizeof *stats);
/// if (stats && ef_image_decoder_buffer_stats(d, stats, n, &n) == 0) {
///     for (size_t i = 0; i < n; i++)
///         printf("%s/%s: %ju bytes\n", stats[i].backend, stats[i].name,
///                (uintmax_t)stats[i].bytes);
/// }
/// free(stats);
/// ```
///
/// @return 0 with `*count` entries written, or -1 with `errno` set:
///         `ENOSPC` when `capacity` is less than the count, with `*count` set
///         to the count and nothing written to `out` (including a count
///         query); `EINVAL` for a `NULL` decoder or `count`, or a `NULL`
///         `out` with a non-zero `capacity`; `EIO` on an internal error.
///         `*count` is unchanged on any failure but `ENOSPC`.
///
/// # Safety
/// `d` must be `NULL` or a live decoder; `out` must be `NULL` or hold
/// `capacity` writable entries; `count` must be `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_image_decoder_buffer_stats(
    d: *const EfImageDecoder,
    out: *mut EfBufferStats,
    capacity: usize,
    count: *mut usize,
) -> c_int {
    const WHAT: &str = "ef_image_decoder_buffer_stats";
    guard(|| {
        // SAFETY: the caller's contract.
        let Some(d) = (unsafe { d.as_ref() }) else {
            return invalid(&format!("{WHAT}: the decoder is NULL"));
        };
        // SAFETY: the caller's contract.
        let Some(count) = (unsafe { count.as_mut() }) else {
            return invalid(&format!("{WHAT}: count is NULL"));
        };
        if out.is_null() && capacity != 0 {
            return invalid(&format!("{WHAT}: out is NULL with capacity {capacity}"));
        }
        let stats = d.inner.buffer_stats();
        let needed = stats.len();
        *count = needed;
        if capacity < needed {
            set_last(&format!(
                "{WHAT}: capacity {capacity} is less than the {needed} entries"
            ));
            return libc::ENOSPC;
        }
        for (i, s) in stats.iter().enumerate() {
            // SAFETY: `i < needed <= capacity`, and `out` holds `capacity`
            // writable entries.
            unsafe { out.add(i).write(entry(s)) };
        }
        0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{
        ef_image_decoder_decode_into, ef_image_decoder_free, ef_image_decoder_new,
    };
    use crate::error::outcome;
    use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorDyn, TensorMemory};
    use std::ffi::c_char;

    /// The text of a string `ef_buffer_stats` points at.
    fn text(p: *const c_char) -> String {
        // SAFETY: the library's strings are NUL-terminated and static.
        unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string()
    }

    /// A filled entry, as a caller's array may start.
    fn blank() -> EfBufferStats {
        EfBufferStats {
            backend: std::ptr::null(),
            name: std::ptr::null(),
            memory: u32::MAX,
            bytes: usize::MAX,
            allocations: u64::MAX,
            uses: u64::MAX,
        }
    }

    /// Every entry the decoder reports, through the C entry point.
    fn stats_of(d: *const EfImageDecoder) -> Vec<EfBufferStats> {
        let mut n = 0usize;
        let rc = unsafe { ef_image_decoder_buffer_stats(d, std::ptr::null_mut(), 0, &mut n) };
        assert!(n > 0, "a decoder always lists its CPU buffers");
        assert_eq!(outcome(rc), libc::ENOSPC);
        let mut out = vec![blank(); n];
        let mut written = 0usize;
        assert_eq!(
            unsafe { ef_image_decoder_buffer_stats(d, out.as_mut_ptr(), n, &mut written) },
            0
        );
        assert_eq!(written, n);
        out
    }

    /// A decoder after decoding a 4:2:0 JPEG on the CPU.
    fn warmed_decoder() -> *mut EfImageDecoder {
        let jpeg = include_bytes!("../../../testdata/coco_420_odd.jpg");
        let d = ef_image_decoder_new();
        assert!(!d.is_null());
        unsafe {
            assert_eq!(
                crate::decoder::ef_image_decoder_set_engine(
                    d,
                    crate::engine::EfCodecEngine::Cpu as u32
                ),
                0
            );
        }
        let dst = TensorDyn::image(
            640,
            480,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .unwrap()
        .into_raw();
        unsafe {
            assert_eq!(
                ef_image_decoder_decode_into(d, jpeg.as_ptr(), jpeg.len(), dst),
                0
            );
            edgefirst_tensor_ffi::ef_tensor_free(dst);
        }
        d
    }

    #[test]
    fn release_then_stats_shows_zero_bytes_and_keeps_the_counts() {
        let d = warmed_decoder();
        let before = stats_of(d);
        assert!(
            before.iter().any(|s| s.bytes > 0),
            "the decode holds a buffer"
        );
        assert_eq!(unsafe { ef_image_decoder_release_buffers(d) }, 0);
        let after = stats_of(d);
        assert_eq!(after.len(), before.len());
        for (b, a) in before.iter().zip(&after) {
            let name = format!("{}/{}", text(a.backend), text(a.name));
            assert_eq!(text(a.backend), "codec");
            assert_eq!(text(a.name), text(b.name));
            assert_ne!(text(a.name), "unknown", "{name}");
            assert_eq!(a.memory, b.memory, "{name}");
            assert_eq!(a.bytes, 0, "{name} still holds bytes");
            assert_eq!(a.allocations, b.allocations, "{name}");
            assert_eq!(a.uses, b.uses, "{name}");
        }
        unsafe { ef_image_decoder_free(d) };
    }

    #[test]
    fn a_capacity_too_small_is_enospc_with_the_count_needed() {
        let d = warmed_decoder();
        let needed = stats_of(d).len();
        assert!(needed > 1);
        let mut out = vec![blank(); needed - 1];
        let mut count = 0usize;
        errno::set_errno(errno::Errno(0));
        let rc =
            unsafe { ef_image_decoder_buffer_stats(d, out.as_mut_ptr(), needed - 1, &mut count) };
        assert_eq!(rc, -1);
        assert_eq!(errno::errno().0, libc::ENOSPC);
        assert_eq!(count, needed);
        assert!(
            out.iter()
                .all(|s| s.name.is_null() && s.bytes == usize::MAX),
            "nothing is written on ENOSPC"
        );
        unsafe { ef_image_decoder_free(d) };
    }

    #[test]
    fn invalid_arguments_are_einval_and_leave_the_count_alone() {
        let d = ef_image_decoder_new();
        assert!(!d.is_null());
        let mut out = [blank(); 8];
        let mut count = 7usize;
        unsafe {
            assert_eq!(
                outcome(ef_image_decoder_buffer_stats(
                    std::ptr::null(),
                    out.as_mut_ptr(),
                    8,
                    &mut count
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_decoder_buffer_stats(
                    d,
                    out.as_mut_ptr(),
                    8,
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_decoder_buffer_stats(
                    d,
                    std::ptr::null_mut(),
                    8,
                    &mut count
                )),
                libc::EINVAL
            );
            assert_eq!(count, 7);
            assert_eq!(
                outcome(ef_image_decoder_release_buffers(std::ptr::null_mut())),
                libc::EINVAL
            );
            ef_image_decoder_free(d);
        }
    }

    #[test]
    fn every_reported_buffer_has_its_rust_name_and_memory() {
        let d = warmed_decoder();
        let want = unsafe { (*d).inner.buffer_stats() };
        let got = stats_of(d);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(text(g.backend), w.backend);
            assert_eq!(text(g.name), w.name);
            assert_eq!(g.memory, EfBufferMemory::from(w.memory) as u32);
            assert_eq!(g.bytes, w.bytes);
            assert_eq!(g.allocations, w.allocations);
            assert_eq!(g.uses, w.uses);
        }
        unsafe { ef_image_decoder_free(d) };
    }

    #[test]
    fn the_driver_buffer_is_reported_as_driver_mapped() {
        let e = entry(&edgefirst_tensor::BufferStats {
            backend: "codec",
            name: "v4l2_output_buffer",
            memory: edgefirst_tensor::BufferMemory::DriverMapped,
            bytes: 4096,
            allocations: 1,
            uses: 2,
        });
        assert_eq!(text(e.backend), "codec");
        assert_eq!(text(e.name), "v4l2_output_buffer");
        assert_eq!(e.memory, EfBufferMemory::DriverMapped as u32);
    }

    #[test]
    fn a_name_missing_from_the_tables_reads_as_unknown() {
        assert_eq!(static_cstr(&NAMES, "mcu_scratch"), c"mcu_scratch");
        assert_eq!(static_cstr(&NAMES, "not_a_buffer"), UNKNOWN);
        assert_eq!(static_cstr(&BACKENDS, "cpu"), UNKNOWN);
    }

    /// The string literals `crates/codec/src` passes as buffer names and
    /// backends, outside its test files.
    fn names_in_the_codec_sources() -> (Vec<String>, Vec<String>) {
        fn literal_after(src: &str, at: usize) -> Option<String> {
            let rest = src[at..].trim_start();
            let rest = rest.strip_prefix('"')?;
            Some(rest[..rest.find('"')?].to_string())
        }
        fn const_value(src: &str, ident: &str) -> Option<String> {
            let decl = format!("const {ident}: &str =");
            let at = src.find(&decl)? + decl.len();
            literal_after(src, at)
        }
        fn walk(dir: &std::path::Path, files: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, files);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && path.file_name().is_some_and(|n| n != "tests.rs")
                {
                    files.push(path);
                }
            }
        }
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../codec/src"));
        let mut files = Vec::new();
        walk(root, &mut files);
        let (mut names, mut backends) = (Vec::new(), Vec::new());
        for file in files {
            let src = std::fs::read_to_string(&file).unwrap();
            for ctor in [
                "ScratchVec::new(",
                "ScratchImage::new(",
                "BufferCounters::new(",
            ] {
                for (at, _) in src.match_indices(ctor) {
                    let arg = at + ctor.len();
                    if let Some(lit) = literal_after(&src, arg) {
                        names.push(lit);
                    } else {
                        let ident: String = src[arg..]
                            .trim_start()
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if let Some(value) = const_value(&src, &ident) {
                            names.push(value);
                        }
                    }
                }
            }
            if let Some(b) = const_value(&src, "BACKEND") {
                backends.push(b);
            }
        }
        (names, backends)
    }

    #[test]
    fn the_tables_list_every_name_the_codec_crate_reports() {
        let (names, backends) = names_in_the_codec_sources();
        assert!(
            names.len() >= NAMES.len(),
            "found {} names, fewer than the table's {}",
            names.len(),
            NAMES.len()
        );
        for n in &names {
            assert_ne!(
                static_cstr(&NAMES, n),
                UNKNOWN,
                "buffer `{n}` is missing from NAMES"
            );
        }
        assert_eq!(backends.len(), BACKENDS.len());
        for b in &backends {
            assert_ne!(
                static_cstr(&BACKENDS, b),
                UNKNOWN,
                "backend `{b}` is missing from BACKENDS"
            );
        }
    }

    #[test]
    fn the_header_declares_the_functions_and_not_the_shared_types() {
        let codec_h = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/include/edgefirst/codec.h"
        ))
        .unwrap();
        for line in [
            "int ef_image_decoder_release_buffers(ef_image_decoder *d);",
            "int ef_image_decoder_buffer_stats(const ef_image_decoder *d,",
            "ef_buffer_stats *out,",
            "size_t capacity,",
            "size_t *count);",
        ] {
            assert!(codec_h.contains(line), "codec.h does not declare `{line}`");
        }
        for name in ["typedef struct ef_buffer_stats", "EF_BUFFER_MEMORY_HEAP"] {
            assert!(!codec_h.contains(name), "codec.h redeclares `{name}`");
        }
    }
}
