// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The C API for `edgefirst-tracker`: ByteTrack multi-object tracking.
//!
//! Takes detections as a plain `(const ef_detect_box *, size_t)` pair, the
//! view `ef_detect_box_list_data()`/`_len()` give back. `ef_detect_box` is
//! declared in `edgefirst/detect.h`.

#![cfg_attr(test, allow(clippy::disallowed_methods, clippy::disallowed_macros))]
pub mod bytetrack;
pub mod error;

pub use error::{ef_tracker_last_error_bytes, ef_tracker_last_error_message};

/// ABI version of this library's C surface.
///
/// It is bumped by any change to the layout of a C type and by any change to
/// the meaning of a return value.
#[no_mangle]
pub extern "C" fn ef_tracker_abi_version() -> u32 {
    error::guard_value(0, || Ok(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_text() -> String {
        std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/include/edgefirst/tracker.h"
        ))
        .expect("cbindgen wrote include/edgefirst/tracker.h")
    }

    /// Syntax-checks `src` against the headers with `-Werror -Wall`. `None`
    /// when no C compiler is available.
    fn cc_syntax_check(src: &str) -> Option<std::process::Output> {
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        match std::process::Command::new(&cc)
            .args([
                "-fsyntax-only",
                "-Werror",
                "-Wall",
                "-I",
                concat!(env!("CARGO_MANIFEST_DIR"), "/include"),
                "-I",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../decoder-capi/include"),
                "-I",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../decoder-abi/include"),
                "-I",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../tensor-capi/include"),
                src,
            ])
            .output()
        {
            Ok(o) => Some(o),
            Err(e) => {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr(),
                    "WARNING: SKIPPED: no C compiler ({cc}: {e})"
                );
                None
            }
        }
    }

    #[test]
    fn the_abi_version_is_2() {
        assert_eq!(ef_tracker_abi_version(), 2);
    }

    #[test]
    fn the_generated_header_exists_and_declares_the_abi_probe() {
        assert!(header_text().contains("ef_tracker_abi_version"));
    }

    #[test]
    fn the_header_carries_no_hal_symbols() {
        assert!(
            !header_text().contains("hal_"),
            "tracker.h must not carry hal_* symbols"
        );
    }

    #[test]
    fn tracker_h_includes_the_detect_header() {
        assert!(
            header_text().contains(r#"#include "edgefirst/detect.h""#),
            "tracker.h must include edgefirst/detect.h"
        );
    }

    #[test]
    fn no_rust_type_name_leaks_into_the_c_api() {
        let h = header_text();
        for rust_name in [
            "EfByteTrack",
            "EfTrackInfoList",
            "EfTrackInfo",
            "EfDetectBoxList",
        ] {
            assert!(
                !h.contains(rust_name),
                "the Rust type name `{rust_name}` leaked into tracker.h; add it to \
                 cbindgen.toml's [export.rename]"
            );
        }
    }

    #[test]
    fn the_header_survives_being_included_twice() {
        let src = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/c/test_double_include.c");
        let Some(out) = cc_syntax_check(src) else {
            return;
        };
        assert!(
            out.status.success(),
            "tracker.h failed to compile when included twice:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn the_shipped_artifact_is_libedgefirst_tracker_not_capi() {
        let mut dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        dir.pop();
        dir.pop();
        dir.push("target");
        dir.push("debug");
        let found: Vec<String> = std::fs::read_dir(&dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().to_string())
                    .filter(|n| n.starts_with("libedgefirst_tracker"))
                    .collect()
            })
            .unwrap_or_default();
        if found.is_empty() {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "WARNING: SKIPPED: nothing built; name not checked"
            );
            return;
        }
        assert!(
            !found.iter().any(|n| n.contains("_capi")),
            "must ship as libedgefirst_tracker.*, never ..._capi; found {found:?}. \
             If `[lib] name` is right these are STALE artifacts from a previous \
             name — cargo does not remove them on rename."
        );
    }
}
