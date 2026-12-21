// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! V4L2 JPEG-decoder discovery.
//!
//! The probe is capability-based: any Linux device that exposes a JPEG
//! decoder through the V4L2 mem2mem API is discovered, with no device node,
//! driver name or output format built in.

use std::path::{Path, PathBuf};

use edgefirst_v4l2::device::{self, Device};
use edgefirst_v4l2::queue::BufType;
use edgefirst_v4l2::uapi;

/// Environment variable forcing the CPU decoder (skip all V4L2 probing).
const ENV_DISABLE: &str = "EDGEFIRST_DISABLE_V4L2";
/// Environment variable pinning a specific device node (skips enumeration).
const ENV_DEVICE: &str = "EDGEFIRST_CODEC_V4L2_DEVICE";
/// The prefix of the MediaTek JPEG decoder's `VIDIOC_QUERYCAP` driver name:
/// `mtk-jpeg-dec`, or `mtk-jpeg` on older kernels.
const MTK_JPEG: &str = "mtk-jpeg";

/// Which V4L2 streaming API a discovered node speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiVariant {
    /// `V4L2_CAP_VIDEO_M2M_MPLANE` — the `_MPLANE` buffer types.
    MultiPlanar,
    /// `V4L2_CAP_VIDEO_M2M` — the single-planar buffer types.
    SinglePlanar,
}

/// A discovered, capability-verified V4L2 JPEG decoder device.
///
/// Owns the open device node; dropping it (and every queue built from it)
/// closes the node and releases the M2M context.
pub struct ProbedDevice {
    pub dev: Device,
    pub api: ApiVariant,
    /// Whether the device is given greyscale (one-component) JPEGs.
    pub takes_greyscale: bool,
    /// Whether the device reports the geometry of a JPEG queued on a
    /// streaming session with `V4L2_EVENT_SOURCE_CHANGE` while no CAPTURE
    /// buffer is queued.
    pub reports_change_unprompted: bool,
}

impl ProbedDevice {
    /// The device node's path.
    pub fn path(&self) -> &Path {
        self.dev.path()
    }
}

/// Probe for an accessible V4L2 JPEG decoder.
///
/// Returns the first node that passes the capability checks, or `None` when
/// none is available or probing is disabled.
pub fn probe() -> Option<ProbedDevice> {
    if crate::jpeg::env_flag(ENV_DISABLE) {
        log::debug!("v4l2 jpeg decode disabled via {ENV_DISABLE}");
        return None;
    }

    for path in candidate_nodes() {
        if let Some(dev) = probe_node(&path) {
            log::info!(
                "v4l2 jpeg decoder discovered at {} ({:?})",
                dev.path().display(),
                dev.api
            );
            return Some(dev);
        }
    }
    log::debug!("no v4l2 jpeg decoder found; using cpu decoder");
    None
}

/// The ordered list of device nodes to try: an explicit override if set,
/// otherwise every streaming M2M node among `/dev/video*`, sorted
/// numerically.
#[allow(clippy::disallowed_macros, reason = "one path")]
fn candidate_nodes() -> Vec<PathBuf> {
    if let Some(dev) = std::env::var_os(ENV_DEVICE) {
        return vec![PathBuf::from(dev)];
    }
    // ABORT: edgefirst-v4l2 `device::enumerate` lists `/dev/video*` into a
    // `Vec`, and aborts when that allocation fails.
    device::enumerate()
        .unwrap_or_default()
        .into_iter()
        .filter(|node| {
            node.capabilities
                .as_ref()
                .is_ok_and(|c| c.is_m2m() && c.has_streaming())
        })
        .map(|node| node.path)
        .collect()
}

/// Open and capability-check a single node. Returns `Some` only if it is a
/// streaming M2M device whose coded (OUTPUT) queue advertises JPEG/MJPEG.
fn probe_node(path: &Path) -> Option<ProbedDevice> {
    // ABORT: edgefirst-v4l2 `Device::open` copies the path and the driver's
    // capability strings, and aborts when that allocation fails.
    let dev = Device::open(path).ok()?;
    let caps = dev.capabilities();
    if !caps.is_m2m() || !caps.has_streaming() {
        return None;
    }
    let (api, output) = match caps.output_buf_type()? {
        BufType::VideoOutputMplane => (ApiVariant::MultiPlanar, BufType::VideoOutputMplane),
        _ => (ApiVariant::SinglePlanar, BufType::VideoOutput),
    };
    // ABORT: edgefirst-v4l2 `Device::formats` collects the formats the
    // driver lists, and aborts when that allocation fails.
    let has_jpeg = dev
        .formats(output)
        .ok()?
        .iter()
        .any(|f| f.fourcc == uapi::V4L2_PIX_FMT_JPEG || f.fourcc == uapi::V4L2_PIX_FMT_MJPEG);
    let takes_greyscale = takes_greyscale(&caps.driver);
    let reports_change_unprompted = reports_change_unprompted(&caps.driver);
    has_jpeg.then_some(ProbedDevice {
        dev,
        api,
        takes_greyscale,
        reports_change_unprompted,
    })
}

/// Whether the driver `VIDIOC_QUERYCAP` names reports a new geometry on a
/// streaming session before a CAPTURE buffer is queued.
fn reports_change_unprompted(driver: &str) -> bool {
    !driver.starts_with(MTK_JPEG)
}

/// Whether the driver `VIDIOC_QUERYCAP` names is given greyscale JPEGs.
fn takes_greyscale(driver: &str) -> bool {
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/390
    !driver.starts_with(MTK_JPEG) || edgefirst_tensor::known_issue::workaround_off(390)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greyscale_follows_the_driver_name() {
        assert!(!takes_greyscale("mtk-jpeg-dec"));
        assert!(!takes_greyscale("mtk-jpeg"));
        assert!(takes_greyscale("mxc-jpeg"));
    }

    #[test]
    fn a_change_report_without_capture_follows_the_driver_name() {
        assert!(!reports_change_unprompted("mtk-jpeg-dec"));
        assert!(reports_change_unprompted("mxc-jpeg"));
    }
}
