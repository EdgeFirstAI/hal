// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `PixelFormat` → DRM FourCC mapping through the [`drm_fourcc`] crate.

use crate::Error;
use drm_fourcc::DrmFourcc;
use edgefirst_tensor::PixelFormat;

// known-issue: https://github.com/EdgeFirstAI/hal/issues/317
/// Map a [`PixelFormat`] to its DRM FourCC code. At the EGL boundary the
/// [`DrmFourcc`] is consumed as its raw `u32` value (`EGL_LINUX_DRM_FOURCC`).
pub(super) fn pixel_format_to_drm(fmt: PixelFormat) -> Result<DrmFourcc, Error> {
    match fmt {
        PixelFormat::Rgba => Ok(DrmFourcc::Abgr8888),
        PixelFormat::Bgra => Ok(DrmFourcc::Argb8888),
        PixelFormat::Yuyv => Ok(DrmFourcc::Yuyv),
        PixelFormat::Vyuy => Ok(DrmFourcc::Vyuy),
        PixelFormat::Rgb => Ok(DrmFourcc::Bgr888),
        PixelFormat::Grey => Ok(DrmFourcc::R8),
        PixelFormat::Nv12 => Ok(DrmFourcc::Nv12),
        #[cfg(feature = "known-issues")]
        PixelFormat::Nv16 if maps_nv16_nv24() => Ok(DrmFourcc::Nv16),
        #[cfg(feature = "known-issues")]
        PixelFormat::Nv24 if maps_nv16_nv24() => Ok(DrmFourcc::Nv24),
        PixelFormat::PlanarRgb | PixelFormat::PlanarRgba => Ok(DrmFourcc::R8),
        _ => Err(Error::NotSupported(format!(
            "PixelFormat {fmt:?} has no DRM format mapping"
        ))),
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/317
/// Whether NV16 and NV24 map to their DRM FourCC codes and import as
/// two-plane YUV images.
#[cfg(feature = "known-issues")]
pub(super) fn maps_nv16_nv24() -> bool {
    edgefirst_tensor::known_issue::workaround_off(317)
}
