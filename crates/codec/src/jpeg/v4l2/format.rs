// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Classify the driver-chosen CAPTURE pixel format.
//!
//! The codec emits native `NV12`/`NV16`/`GREY`/`NV24`; the hardware decode
//! path copies decoded planes into the tensor (no colour conversion). 4:2:0
//! JPEGs decode to `NV12`/`NV12M` (Y + CbCr copied through) or to three-plane
//! `YUV420`/`YUV420M` (Cb and Cr interleaved into NV12), 4:2:2 JPEGs to
//! three-plane `YUV422P`/`YUV422M` (Cb and Cr interleaved into NV16, or
//! averaged by row pairs into NV12), greyscale to `GREY` (Y through), and
//! 4:4:4 JPEGs (`YUV3`) are deinterleaved to `NV24` in the scratch copy-out
//! step (zero-copy is NV12/GREY only).

use edgefirst_v4l2::uapi;

/// `V4L2_PIX_FMT_YUV422P` (FourCC `422P`).
const V4L2_PIX_FMT_YUV422P: u32 = uapi::fourcc(b'4', b'2', b'2', b'P');
/// `V4L2_PIX_FMT_YUV422M` (FourCC `YM16`).
const V4L2_PIX_FMT_YUV422M: u32 = uapi::fourcc(b'Y', b'M', b'1', b'6');

/// A CAPTURE pixel layout the hardware may produce.
pub(crate) enum CapKind {
    /// Packed Y/Cb/Cr 4:4:4 (`V4L2_PIX_FMT_YUV24`). One plane.
    Yuv444Packed,
    /// 8-bit luma only (`V4L2_PIX_FMT_GREY`). One plane.
    Grey,
    /// Y plane + interleaved Cb/Cr at 4:2:0 (`V4L2_PIX_FMT_NV12`/`NV12M`).
    Nv12,
    /// Y, Cb and Cr planes at 4:2:0 (`V4L2_PIX_FMT_YUV420`/`YUV420M`).
    Yuv420Planar,
    /// Y, Cb and Cr planes at 4:2:2 (`V4L2_PIX_FMT_YUV422P`/`YUV422M`).
    Yuv422Planar,
}

impl CapKind {
    /// Whether the format has separate Y, Cb and Cr planes.
    pub(crate) fn is_planar(&self) -> bool {
        matches!(self, CapKind::Yuv420Planar | CapKind::Yuv422Planar)
    }

    /// Chroma plane rows of a planar format for `luma_rows` luma rows.
    pub(crate) fn chroma_rows(&self, luma_rows: usize) -> usize {
        match self {
            CapKind::Yuv420Planar => luma_rows.div_ceil(2),
            _ => luma_rows,
        }
    }
}

/// Classify a CAPTURE FourCC, or `None` if the codec does not consume it.
pub(crate) fn classify(fourcc: u32) -> Option<CapKind> {
    match fourcc {
        uapi::V4L2_PIX_FMT_YUV24 => Some(CapKind::Yuv444Packed),
        uapi::V4L2_PIX_FMT_GREY => Some(CapKind::Grey),
        uapi::V4L2_PIX_FMT_NV12 | uapi::V4L2_PIX_FMT_NV12M => Some(CapKind::Nv12),
        uapi::V4L2_PIX_FMT_YUV420 | uapi::V4L2_PIX_FMT_YUV420M => Some(CapKind::Yuv420Planar),
        V4L2_PIX_FMT_YUV422P | V4L2_PIX_FMT_YUV422M => Some(CapKind::Yuv422Planar),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_maps_known_capture_formats() {
        assert!(matches!(
            classify(uapi::V4L2_PIX_FMT_YUV24),
            Some(CapKind::Yuv444Packed)
        ));
        assert!(matches!(
            classify(uapi::V4L2_PIX_FMT_GREY),
            Some(CapKind::Grey)
        ));
        assert!(matches!(
            classify(uapi::V4L2_PIX_FMT_NV12),
            Some(CapKind::Nv12)
        ));
        assert!(matches!(
            classify(uapi::V4L2_PIX_FMT_NV12M),
            Some(CapKind::Nv12)
        ));
        for fourcc in [uapi::V4L2_PIX_FMT_YUV420, uapi::V4L2_PIX_FMT_YUV420M] {
            let kind = classify(fourcc).unwrap();
            assert!(matches!(kind, CapKind::Yuv420Planar) && kind.is_planar());
            assert_eq!(kind.chroma_rows(481), 241);
        }
        for fourcc in [V4L2_PIX_FMT_YUV422P, V4L2_PIX_FMT_YUV422M] {
            let kind = classify(fourcc).unwrap();
            assert!(matches!(kind, CapKind::Yuv422Planar) && kind.is_planar());
            assert_eq!(kind.chroma_rows(481), 481);
        }
        assert!(!CapKind::Nv12.is_planar());
        assert!(classify(uapi::V4L2_PIX_FMT_YUYV).is_none());
    }
}
