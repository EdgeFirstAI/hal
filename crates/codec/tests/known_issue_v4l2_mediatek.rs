// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Probes of the MediaTek codec drivers (`mtk-jpeg`) behaviour the V4L2
//! codec backends work around.
//!
//! Each probe runs alone in its own process, with the workaround on or off
//! as `edgefirst_tensor::known_issue` selects, and skips unless
//! `VIDIOC_QUERYCAP` names the MediaTek driver it probes. Test data comes
//! from `EDGEFIRST_TESTDATA_DIR`, or from the workspace `testdata/`
//! directory.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(all(target_os = "linux", feature = "v4l2"))]

use std::path::PathBuf;

use edgefirst_codec::{
    capabilities, peek_info, Codec, CodecError, Direction, Engine, ImageDecoder, ImageLoad,
};
use edgefirst_tensor::known_issue::probe::{self, Mode};
use edgefirst_tensor::{CpuAccess, Tensor, TensorMemory};
use edgefirst_v4l2::device::Device;

#[path = "common/sessions.rs"]
mod sessions;

/// The prefix of the MediaTek JPEG decoder's `VIDIOC_QUERYCAP` driver name.
const MTK_JPEG: &str = "mtk-jpeg";
/// The `D` (a kernel oops occurred) bit of `/proc/sys/kernel/tainted`.
const TAINT_DIE: u64 = 1 << 7;

fn testdata(name: &str) -> Vec<u8> {
    let root = std::env::var("EDGEFIRST_TESTDATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata"));
    let path = root.join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

/// The kernel taint flags.
fn taint() -> u64 {
    std::fs::read_to_string("/proc/sys/kernel/tainted")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// The node of the V4L2 JPEG decoder, when its `VIDIOC_QUERYCAP` driver
/// name starts with `driver`; otherwise reports the skip and returns `None`.
fn jpeg_decoder(driver: &str) -> Option<String> {
    let Some(node) = capabilities()
        .unwrap()
        .into_iter()
        .find(|c| {
            c.engine == Engine::V4l2 && c.codec == Codec::Jpeg && c.direction == Direction::Decode
        })
        .map(|c| c.device)
    else {
        probe::skip("no V4L2 JPEG decoder");
        return None;
    };
    let found = Device::open(&node)
        .map(|d| d.capabilities().driver.clone())
        .unwrap_or_default();
    if !found.starts_with(driver) {
        probe::skip(&format!("{node} is {found}, not {driver}"));
        return None;
    }
    probe::note(&format!("decoder {node} ({found})"));
    Some(node)
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/390
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_jpeg_greyscale() {
    let _sessions = sessions::take(1);
    if std::env::var("ALLOW_HANG").as_deref() != Ok("1") {
        return probe::skip("set ALLOW_HANG=1 to run a probe that can oops the kernel");
    }
    if jpeg_decoder(MTK_JPEG).is_none() {
        return;
    }
    let jpeg = testdata("grey.jpg");
    let info = peek_info(&jpeg).unwrap();
    let mut dst = Tensor::<u8>::image(
        info.width,
        info.height,
        info.format,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut decoder = ImageDecoder::new();
    decoder.set_engine(Engine::V4l2);

    let before = taint();
    let decoded = dst.load_image(&mut decoder, &jpeg);
    let after = taint();
    probe::note(&format!(
        "{}x{} greyscale JPEG: {}; kernel taint {before:#x} before, {after:#x} after",
        info.width,
        info.height,
        match &decoded {
            Ok(_) => "decoded".to_owned(),
            Err(e) => e.to_string(),
        }
    ));
    if before & TAINT_DIE == 0 && after & TAINT_DIE != 0 {
        let failure = "the kernel oopsed decoding a greyscale JPEG";
        if probe::mode() == Mode::Off {
            probe::bug("greyscale-oops", failure);
        }
        panic!("{failure}");
    }
    match probe::mode() {
        Mode::On => assert!(
            matches!(decoded, Err(CodecError::Unsupported(_))),
            "the V4L2 engine took a greyscale JPEG: {decoded:?}"
        ),
        Mode::Off => {
            decoded.expect("the device decodes a greyscale JPEG without an oops");
        }
    }
}
