// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! H.264 fixtures, their reference decodes and the picture hash they are
//! compared by.
//!
//! The reference hashes are FNV-1a hashes of the visible NV12 bytes of each
//! frame as FFmpeg decodes the fixture, in presentation order.

#![allow(dead_code)]

use edgefirst_tensor::{CpuAccess, PixelFormat, TensorDyn};

/// 10 frames of 640x480 then 10 of 1280x720, Baseline profile, each part
/// starting with its own SPS, PPS and IDR (x264).
pub const RESOLUTION_CHANGE_FILE: &str = "h264_resolution_change.h264";

/// [`picture_hash`] of each frame of [`RESOLUTION_CHANGE_FILE`].
pub const RESOLUTION_CHANGE: [u64; 20] = [
    0xa1bf4f84cdf2b986,
    0xfca591ffd85329b5,
    0x2004b49ed594567d,
    0xee49c411d81e999f,
    0x5071c5bca7fda7cf,
    0x5b7436a0a696718d,
    0x92f26f3fa2166e96,
    0x33839395f3d42a9e,
    0xe14b0deafbfa2387,
    0x9ff5cdb1638a095c,
    0x338dab745595f627,
    0xf8572ab0727cc038,
    0xd944b446041ec3dd,
    0xa7e631c3f6624e4d,
    0x780dec02b9ca0304,
    0xd893a8335c816c48,
    0x83d0f094f35fc4eb,
    0x865a9002bce7cc55,
    0x50131b5fbe969272,
    0xf07d7d444f1f9dd6,
];

/// The pictures of [`RESOLUTION_CHANGE_FILE`] that are IDRs.
pub const RESOLUTION_CHANGE_IDRS: [usize; 2] = [0, 10];

/// The bytes of the fixture `name`, from `EDGEFIRST_TESTDATA_DIR` or the
/// repository's `testdata`.
pub fn testdata(name: &str) -> Vec<u8> {
    let root = std::env::var("EDGEFIRST_TESTDATA_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("testdata")
        });
    let path = root.join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

/// FNV-1a over the visible NV12 bytes of a frame: luma rows, then chroma
/// rows, without row padding. The chroma plane is a tensor of its own, or
/// follows the luma rows in the same buffer. An MM21 frame hashes the same
/// bytes, read out of its tiles.
pub fn picture_hash(t: &TensorDyn) -> u64 {
    if t.format() == Some(PixelFormat::Mm21) {
        let (luma, chroma) = super::pictures::mm21_planes(t);
        return fnv1a(fnv1a(FNV_OFFSET, &luma), &chroma);
    }
    let (w, rows) = (t.width().unwrap(), t.height().unwrap());
    let stride = t.effective_row_stride().unwrap();
    let luma = t.map_bytes(CpuAccess::Read).unwrap();
    let h = (0..rows).fold(FNV_OFFSET, |h, y| {
        fnv1a(h, &luma[y * stride..y * stride + w])
    });
    let chroma_rows = 0..rows.div_ceil(2);
    match t.chroma_dyn() {
        Some(chroma) => {
            let cstride = chroma.effective_row_stride().unwrap();
            let cmap = chroma.map_bytes(CpuAccess::Read).unwrap();
            chroma_rows.fold(h, |h, y| fnv1a(h, &cmap[y * cstride..y * cstride + w]))
        }
        None => {
            let planes = PixelFormat::Nv12.plane_table(w, rows, stride).unwrap();
            let start = planes[1].offset as usize;
            chroma_rows.fold(h, |h, y| {
                fnv1a(h, &luma[start + y * stride..start + y * stride + w])
            })
        }
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a of `bytes`, continuing from `h`.
fn fnv1a(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(h, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
