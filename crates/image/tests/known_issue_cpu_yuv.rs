// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Known-issue probe for the `yuv` crate's RGB to RGBA shuffle.
//!
//! The probe calls `yuv::rgb_to_rgba` directly at widths that are not
//! multiples of 16 and counts the output pixels whose alpha is not 255.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use edgefirst_tensor::known_issue::probe;

// known-issue: https://github.com/EdgeFirstAI/hal/issues/362
#[test]
#[ignore = "known-issue probe"]
fn known_issue_cpu_yuv_rgb_tail_alpha() {
    let h = 4usize;
    let mut failures = Vec::new();
    for w in [600usize, 601, 615] {
        let src: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        let mut dst = vec![0u8; w * h * 4];
        yuv::rgb_to_rgba(
            &src,
            (w * 3) as u32,
            &mut dst,
            (w * 4) as u32,
            w as u32,
            h as u32,
        )
        .expect("yuv::rgb_to_rgba");
        let transparent = dst.chunks_exact(4).filter(|px| px[3] != 255).count();
        let percent = 100.0 * transparent as f64 / (w * h) as f64;
        probe::metric(&format!("percent_not_opaque_width_{w}"), percent);
        if transparent > 0 {
            failures.push(format!(
                "width {w}: {transparent} of {} pixels not opaque",
                w * h
            ));
        }
    }
    if !failures.is_empty() {
        probe::bug("rgb-tail-alpha", &failures.join("; "));
    }
}
