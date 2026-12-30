// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Usage of the internal buffers a processor holds, and their release.

use std::ffi::{c_int, CStr};

use edgefirst_tensor_abi::{EfBufferMemory, EfBufferStats};

use crate::last_error::{fail, invalid, set_last_error, shield_status};
use crate::processor::{processor_mut, processor_ref, EfImageProcessor};

/// The string reported for a backend or buffer missing from the tables.
const UNKNOWN: &CStr = c"unknown";

/// Every backend `ImageProcessor::buffer_stats` reports.
const BACKENDS: [&CStr; 2] = [c"cpu", c"opengl"];

/// Every buffer name `ImageProcessor::buffer_stats` reports.
const NAMES: [&CStr; 31] = [
    c"resizer",
    c"resize_rows",
    c"widen_scratch",
    c"resize_destride_scratch",
    c"resize_dst_destride_scratch",
    c"flip_rotate",
    c"nv_strip_scratch",
    c"nv_strip_y_pack",
    c"nv_strip_uv_pack",
    c"mm21_nv12",
    c"normalize_row_scratch",
    c"convert_tmp",
    c"convert_tmp2",
    c"convert_src_sub",
    c"bgra_src_scratch",
    c"packed_yuv_rgb",
    c"bgra_rgba",
    c"yuyv_stage",
    c"packed_rgb_intermediate",
    c"readback_scratch",
    c"render_texture",
    c"float_render_texture",
    c"proto_texture",
    c"proto_dequant_texture",
    c"proto_ssbo",
    c"segmentation_texture",
    c"source_texture",
    c"nv_luma_texture",
    c"nv_chroma_texture",
    c"mm21_luma_texture",
    c"mm21_chroma_texture",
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

/// Free every internal buffer [`ef_image_processor_buffer_stats`] lists, on
/// every backend the processor holds. Allocation and use counts are kept,
/// and the next convert allocates the buffers it needs again.
///
/// Every backend is released even when one fails.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` processor;
/// `ENOMEM` when an allocation fails; otherwise `EIO` or the backend's
/// `errno`.
///
/// # Safety
/// `p` must be `NULL` or a live processor.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_release_buffers(p: *mut EfImageProcessor) -> c_int {
    const WHAT: &str = "ef_image_processor_release_buffers";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_mut(p, WHAT) }?;
        proc.release_buffers().map_err(|e| fail(WHAT, &e))
    })
}

/// Usage of every internal buffer the processor holds: one entry per
/// buffer, the CPU backend's first, then the OpenGL backend's when the
/// processor holds one. Entries name the backend `"cpu"` or `"opengl"`; the
/// `ef_buffer_stats` type and `ef_buffer_memory` codes are declared in
/// `edgefirst/tensor.h`.
///
/// Writes `*count`, the number of entries, and when `capacity` is at least
/// that, the entries to `out`. A call with `out` `NULL` and `capacity` 0
/// asks for the count.
///
/// ```c
/// size_t n = 0;
/// ef_image_processor_buffer_stats(p, NULL, 0, &n); // -1, ENOSPC
/// ef_buffer_stats *stats = calloc(n, sizeof *stats);
/// if (stats && ef_image_processor_buffer_stats(p, stats, n, &n) == 0) {
///     for (size_t i = 0; i < n; i++)
///         printf("%s/%s: %ju bytes\n", stats[i].backend, stats[i].name,
///                (uintmax_t)stats[i].bytes);
/// }
/// free(stats);
/// ```
///
/// @return 0 with `*count` entries written, or -1 with `errno` set:
/// `ENOSPC` when `capacity` is less than the count, with `*count` set to the
/// count and nothing written to `out` (including a count query, unless the
/// processor holds no buffers); `EINVAL` for a `NULL` processor or `count`,
/// or a `NULL` `out` with a non-zero `capacity`; `ENOMEM` when an
/// allocation fails; otherwise `EIO` or the backend's `errno`. `*count` is
/// unchanged on any failure but `ENOSPC`.
///
/// # Safety
/// `p` must be `NULL` or a live processor; `out` must be `NULL` or hold
/// `capacity` writable entries; `count` must be `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_buffer_stats(
    p: *const EfImageProcessor,
    out: *mut EfBufferStats,
    capacity: usize,
    count: *mut usize,
) -> c_int {
    const WHAT: &str = "ef_image_processor_buffer_stats";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let proc = unsafe { processor_ref(p, WHAT) }?;
        // SAFETY: the caller's contract.
        let Some(count) = (unsafe { count.as_mut() }) else {
            return Err(invalid(&format!("{WHAT}: count is NULL")));
        };
        if out.is_null() && capacity != 0 {
            return Err(invalid(&format!(
                "{WHAT}: out is NULL with capacity {capacity}"
            )));
        }
        let stats = proc.buffer_stats().map_err(|e| fail(WHAT, &e))?;
        let needed = stats.len();
        *count = needed;
        if capacity < needed {
            set_last_error(&format!(
                "{WHAT}: capacity {capacity} is less than the {needed} entries"
            ));
            return Err(libc::ENOSPC);
        }
        for (i, s) in stats.iter().enumerate() {
            // SAFETY: `i < needed <= capacity`, and `out` holds `capacity`
            // writable entries.
            unsafe { out.add(i).write(entry(s)) };
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::last_error::outcome;
    use crate::processor::{
        ef_image_processor_convert, ef_image_processor_create_image, ef_image_processor_free,
        ef_image_processor_new, ef_image_processor_new_with_backend,
    };
    use std::ffi::c_char;

    /// The text of a string `ef_buffer_stats` points at.
    fn text(p: *const c_char) -> String {
        // SAFETY: the library's strings are NUL-terminated and static.
        unsafe { CStr::from_ptr(p) }.to_str().unwrap().to_string()
    }

    /// A zeroed entry, as a caller's array starts.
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

    /// Every entry the processor reports, through the C entry point.
    fn stats_of(p: *const EfImageProcessor) -> Vec<EfBufferStats> {
        let mut n = 0usize;
        let rc = unsafe { ef_image_processor_buffer_stats(p, std::ptr::null_mut(), 0, &mut n) };
        if n > 0 {
            assert_eq!(outcome(rc), libc::ENOSPC);
        }
        let mut out = vec![blank(); n];
        let mut written = 0usize;
        assert_eq!(
            unsafe { ef_image_processor_buffer_stats(p, out.as_mut_ptr(), n, &mut written) },
            0
        );
        assert_eq!(written, n);
        out
    }

    /// `p` after an RGBA to RGB convert that resizes, on images of
    /// `storage`, or of heap memory where `storage` cannot be allocated.
    fn warmed(p: *mut EfImageProcessor, storage: u32) -> *mut EfImageProcessor {
        assert!(!p.is_null());
        let rgba = c"rgba8";
        let rgb = c"rgb8";
        unsafe {
            let mut src =
                ef_image_processor_create_image(p, 640, 480, rgba.as_ptr(), 0, storage, 3);
            let mut dst = ef_image_processor_create_image(p, 320, 240, rgb.as_ptr(), 0, storage, 3);
            if src.is_null() || dst.is_null() {
                edgefirst_tensor_ffi::ef_tensor_free(src);
                edgefirst_tensor_ffi::ef_tensor_free(dst);
                src = ef_image_processor_create_image(p, 640, 480, rgba.as_ptr(), 0, 0, 3);
                dst = ef_image_processor_create_image(p, 320, 240, rgb.as_ptr(), 0, 0, 3);
            }
            assert!(!src.is_null() && !dst.is_null());
            assert_eq!(ef_image_processor_convert(p, src, dst, std::ptr::null()), 0);
            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(dst);
        }
        p
    }

    /// A CPU processor after an RGBA to RGB convert that resizes.
    fn warmed_cpu_processor() -> *mut EfImageProcessor {
        warmed(ef_image_processor_new_with_backend(1), 0)
    }

    /// Release `p`'s buffers and check every entry before and after; the
    /// number of OpenGL entries checked.
    fn release_and_check(p: *mut EfImageProcessor) -> usize {
        let before = stats_of(p);
        assert!(!before.is_empty());
        assert_eq!(text(before[0].backend), "cpu", "the CPU entries come first");
        assert!(
            before.iter().any(|s| s.bytes > 0),
            "the warm-up convert holds a buffer"
        );
        assert_eq!(unsafe { ef_image_processor_release_buffers(p) }, 0);
        let after = stats_of(p);
        assert_eq!(after.len(), before.len());
        let mut gl = 0;
        for (b, a) in before.iter().zip(&after) {
            let name = format!("{}/{}", text(a.backend), text(a.name));
            assert_eq!(text(a.backend), text(b.backend));
            assert_eq!(text(a.name), text(b.name));
            assert_ne!(text(a.name), "unknown", "{name}");
            assert_eq!(a.bytes, 0, "{name} still holds bytes");
            assert_eq!(a.allocations, b.allocations, "{name}");
            assert_eq!(a.uses, b.uses, "{name}");
            if text(a.backend) == "opengl" {
                gl += 1;
            }
        }
        gl
    }

    #[test]
    fn release_then_stats_shows_zero_bytes_and_keeps_the_counts() {
        let p = warmed_cpu_processor();
        assert_eq!(release_and_check(p), 0, "a CPU processor has no GL entries");
        unsafe { ef_image_processor_free(p) };

        let p = warmed(ef_image_processor_new(), 2);
        let gl = release_and_check(p);
        println!("{gl} opengl entries checked after release");
        unsafe { ef_image_processor_free(p) };
    }

    #[test]
    fn a_capacity_too_small_is_enospc_with_the_count_needed() {
        let p = warmed_cpu_processor();
        let needed = stats_of(p).len();
        assert!(needed > 1);
        let mut out = vec![blank(); needed - 1];
        let mut count = 0usize;
        errno::set_errno(errno::Errno(0));
        let rc =
            unsafe { ef_image_processor_buffer_stats(p, out.as_mut_ptr(), needed - 1, &mut count) };
        assert_eq!(rc, -1);
        assert_eq!(errno::errno().0, libc::ENOSPC);
        assert_eq!(count, needed);
        assert!(
            out.iter()
                .all(|s| s.name.is_null() && s.bytes == usize::MAX),
            "nothing is written on ENOSPC"
        );

        let mut count = 0usize;
        assert_eq!(
            outcome(unsafe {
                ef_image_processor_buffer_stats(p, std::ptr::null_mut(), 0, &mut count)
            }),
            libc::ENOSPC
        );
        assert_eq!(count, needed, "a count query reports the count");
        unsafe { ef_image_processor_free(p) };
    }

    #[test]
    fn invalid_arguments_are_einval_and_leave_the_count_alone() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null());
        let mut out = [blank(); 4];
        let mut count = 7usize;
        unsafe {
            assert_eq!(
                outcome(ef_image_processor_buffer_stats(
                    std::ptr::null(),
                    out.as_mut_ptr(),
                    4,
                    &mut count
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_processor_buffer_stats(
                    p,
                    out.as_mut_ptr(),
                    4,
                    std::ptr::null_mut()
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_image_processor_buffer_stats(
                    p,
                    std::ptr::null_mut(),
                    4,
                    &mut count
                )),
                libc::EINVAL
            );
            assert_eq!(count, 7);
            assert_eq!(
                outcome(ef_image_processor_release_buffers(std::ptr::null_mut())),
                libc::EINVAL
            );
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn every_reported_buffer_has_its_rust_name_and_memory() {
        let p = ef_image_processor_new();
        assert!(!p.is_null());
        let want = unsafe { (*p).inner.buffer_stats() }.unwrap();
        let got = stats_of(p);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(text(g.backend), w.backend);
            assert_eq!(text(g.name), w.name);
            assert_eq!(g.memory, EfBufferMemory::from(w.memory) as u32);
            assert_eq!(g.bytes, w.bytes);
            assert_eq!(g.allocations, w.allocations);
            assert_eq!(g.uses, w.uses);
        }
        assert!(
            got.iter().take_while(|s| text(s.backend) == "cpu").count() > 0,
            "the CPU entries come first"
        );
        unsafe { ef_image_processor_free(p) };
    }

    #[test]
    fn a_name_missing_from_the_tables_reads_as_unknown() {
        assert_eq!(static_cstr(&NAMES, "resizer"), c"resizer");
        assert_eq!(static_cstr(&NAMES, "not_a_buffer"), UNKNOWN);
        assert_eq!(static_cstr(&BACKENDS, "g2d"), UNKNOWN);
    }

    /// The string literals `crates/image/src` passes as buffer names and
    /// backends, outside its test files.
    fn names_in_the_image_sources() -> (Vec<String>, Vec<String>) {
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
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../image/src"));
        let mut files = Vec::new();
        walk(root, &mut files);
        let (mut names, mut backends) = (Vec::new(), Vec::new());
        for file in files {
            let src = std::fs::read_to_string(&file).unwrap();
            for ctor in [
                "ScratchVec::new(",
                "ScratchImage::new(",
                "BufferCounters::new(",
                "Texture::counted(",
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
    fn the_tables_list_every_name_the_image_crate_reports() {
        let (names, backends) = names_in_the_image_sources();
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
    fn the_headers_declare_the_entry_the_memory_codes_and_the_functions() {
        let read = |p: &str| std::fs::read_to_string(p).unwrap();
        let tensor_h = read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tensor-capi/include/edgefirst/tensor.h"
        ));
        for line in [
            "typedef struct ef_buffer_stats {",
            "EF_BUFFER_MEMORY_HEAP = 0,",
            "EF_BUFFER_MEMORY_SHM = 1,",
            "EF_BUFFER_MEMORY_DMABUF = 2,",
            "EF_BUFFER_MEMORY_GPU_TEXTURE = 3,",
            "EF_BUFFER_MEMORY_DRIVER_MAPPED = 4,",
            "EF_BUFFER_MEMORY_OTHER = 255,",
            "size_t bytes;",
        ] {
            assert!(
                tensor_h.contains(line),
                "tensor.h does not declare `{line}`"
            );
        }
        let image_h = read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/include/edgefirst/image.h"
        ));
        for line in [
            "int ef_image_processor_release_buffers(ef_image_processor *p);",
            "ef_buffer_stats *out,",
            "size_t capacity,",
            "size_t *count);",
        ] {
            assert!(image_h.contains(line), "image.h does not declare `{line}`");
        }
        for name in ["typedef struct ef_buffer_stats", "EF_BUFFER_MEMORY_HEAP"] {
            assert!(!image_h.contains(name), "image.h redeclares `{name}`");
        }
    }
}
