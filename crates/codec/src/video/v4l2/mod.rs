// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! V4L2 stateful memory-to-memory video codecs.
//!
//! Devices are found by capability, not by node or driver name.

pub(crate) mod buffer_manager;
pub(crate) mod decoder;
pub(crate) mod encoder;
mod media;
pub(crate) mod mjpeg;

use std::path::PathBuf;

use edgefirst_v4l2::device::{self, Device};
use edgefirst_v4l2::queue::BufType;

use edgefirst_tensor::PixelFormat;

use crate::{Capability, Codec, CodecError, Direction, Engine, Transfer};

/// Adds the H.264 encoders and decoders present here to `out`, as the
/// encoder and decoder would find them.
///
/// # Errors
///
/// [`CodecError::AllocationFailed`] when a media controller graph cannot be
/// allocated.
#[allow(clippy::disallowed_macros, reason = "one entry per pixel format")]
pub(crate) fn capabilities(out: &mut Vec<Capability>) -> Result<(), CodecError> {
    let entry = |path: &std::path::Path, direction, formats| Capability {
        engine: Engine::V4l2,
        device: path.display().to_string(),
        codec: Codec::H264,
        direction,
        hardware: true,
        formats,
        transfer: Transfer::ZeroCopy,
    };
    for path in candidates(encoder::ENV_ENCODER)? {
        let Some(device) = M2mDevice::open(&path) else {
            continue;
        };
        for codec in [Codec::H264, Codec::Mjpeg] {
            let coded = encoder::coded_fourccs(codec);
            if coded.iter().any(|&f| device.lists(device.capture, f)) {
                let formats = encoder::input_formats(&device);
                if !formats.is_empty() {
                    let mut c = entry(&path, Direction::Encode, formats);
                    c.codec = codec;
                    out.push(c);
                }
            }
        }
    }
    for path in candidates(decoder::ENV_DECODER)? {
        if let Some(device) = M2mDevice::open(&path) {
            let formats = decoder::decoded_formats(&device);
            if !formats.is_empty() {
                out.push(entry(&path, Direction::Decode, formats));
            }
        }
    }
    if let Some(device) = crate::jpeg::v4l2_device() {
        out.push(Capability {
            device,
            codec: Codec::Mjpeg,
            formats: vec![PixelFormat::Nv12, PixelFormat::Grey],
            ..entry(std::path::Path::new(""), Direction::Decode, Vec::new())
        });
    }
    Ok(())
}

/// What a driver does that its V4L2 interface does not report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Quirks {
    /// Takes only DMA-BUFs registered with the Synaptics buffer manager
    /// (see [`buffer_manager`]).
    pub needs_registration: bool,
    /// Lists `V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME` but applies no control
    /// while streaming.
    pub ignores_force_key_frame: bool,
    /// Faults in the kernel when a second stream on one open file stops.
    pub streams_once: bool,
    /// Encodes the Baseline profile whatever
    /// `V4L2_CID_MPEG_VIDEO_H264_PROFILE` selects, at a level of its own
    /// whatever `V4L2_CID_MPEG_VIDEO_H264_LEVEL` selects.
    pub baseline_only: bool,
    /// Hands out `V4L2_MEMORY_MMAP` CAPTURE buffers with dirty CPU cache
    /// lines.
    pub dirty_capture_buffers: bool,
    /// Encodes a profile and level of its own, whatever
    /// `V4L2_CID_MPEG_VIDEO_H264_PROFILE` and `V4L2_CID_MPEG_VIDEO_H264_LEVEL`
    /// select, when the OUTPUT frame interval is set before streaming
    /// starts.
    pub early_frame_interval_overrides_coding: bool,
    /// Writes a VUI `num_units_in_tick` of zero when the OUTPUT frame
    /// interval is not set before streaming starts.
    pub zero_vui_timing: bool,
    /// Writes at least the H.264 level `encoder::level_floor` gives for the
    /// picture size, whatever lower level `V4L2_CID_MPEG_VIDEO_H264_LEVEL`
    /// selects.
    pub level_floor: bool,
    /// Reads OUTPUT rows at the frame width, whatever `bytesperline` it
    /// takes and reports.
    pub ignores_output_bytesperline: bool,
    /// Returns every picture of the old format before a resolution
    /// `V4L2_EVENT_SOURCE_CHANGE`, and no CAPTURE buffer flagged
    /// `V4L2_BUF_FLAG_LAST`.
    pub no_last_at_source_change: bool,
    /// Returns the empty CAPTURE buffer flagged `V4L2_BUF_FLAG_LAST` that
    /// ends a drain with a `bytesused` of its whole length, holding the
    /// data and timestamp it last held.
    pub full_empty_last_buffer: bool,
    /// Runs no job on an open file after a drain, whatever
    /// `V4L2_ENC_CMD_START` or streaming both queues off and on again.
    pub stopped_after_drain: bool,
}

impl Quirks {
    /// The quirks of the driver `VIDIOC_QUERYCAP` names, with the card it
    /// names.
    pub fn of(driver: &str, card: &str) -> Self {
        let mtk_vcodec_enc = card.starts_with("platform:");
        match driver {
            "berlin-h1-venc" => Self {
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
                needs_registration: !edgefirst_tensor::known_issue::workaround_off(374),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/375
                ignores_force_key_frame: !edgefirst_tensor::known_issue::workaround_off(375),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/376
                streams_once: !edgefirst_tensor::known_issue::workaround_off(376),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/377
                baseline_only: !edgefirst_tensor::known_issue::workaround_off(377),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/387
                dirty_capture_buffers: !edgefirst_tensor::known_issue::workaround_off(387),
                ..Self::default()
            },
            "mtk-jpeg-enc" => Self {
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/407
                full_empty_last_buffer: !edgefirst_tensor::known_issue::workaround_off(407),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/408
                stopped_after_drain: !edgefirst_tensor::known_issue::workaround_off(408),
                ..Self::default()
            },
            "mtk-vcodec-dec" => Self {
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/403
                no_last_at_source_change: !edgefirst_tensor::known_issue::workaround_off(403),
                ..Self::default()
            },
            "mtk-vcodec-enc" if mtk_vcodec_enc => Self {
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/406
                early_frame_interval_overrides_coding:
                    !edgefirst_tensor::known_issue::workaround_part_off(406, "frame-interval"),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/405
                zero_vui_timing: !edgefirst_tensor::known_issue::workaround_off(405),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/406
                level_floor: !edgefirst_tensor::known_issue::workaround_part_off(
                    406,
                    "level-floor",
                ),
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/404
                ignores_output_bytesperline: !edgefirst_tensor::known_issue::workaround_off(404),
                ..Self::default()
            },
            "syna-v4g-vdec" => Self {
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
                needs_registration: !edgefirst_tensor::known_issue::workaround_off(374),
                ..Self::default()
            },
            _ => Self::default(),
        }
    }
}

/// Maps a V4L2 error to [`CodecError::Device`], keeping the errno.
pub(crate) fn device_error(e: edgefirst_v4l2::Error) -> CodecError {
    let source = match e.errno() {
        Some(errno) => std::io::Error::from_raw_os_error(errno as i32),
        None => std::io::Error::other(e.to_string()),
    };
    CodecError::Device {
        op: e.op().to_owned(),
        source,
    }
}

/// An open memory-to-memory device and its queue types.
pub(crate) struct M2mDevice {
    pub dev: Device,
    /// Raw frames (application to device for an encoder).
    pub output: BufType,
    /// Compressed frames (device to application for an encoder).
    pub capture: BufType,
    /// What the driver does that its interface does not report.
    pub quirks: Quirks,
}

impl M2mDevice {
    /// Opens `path` if it is a streaming memory-to-memory device.
    pub fn open(path: &std::path::Path) -> Option<Self> {
        Self::try_open(path).ok().flatten()
    }

    /// Opens `path` if it is a streaming memory-to-memory device: `Ok(None)`
    /// when it is not one or cannot be opened, and
    /// [`CodecError::Device`] when its media controller describes it as a
    /// codec but it is busy or out of resources for another user.
    pub fn try_open(path: &std::path::Path) -> Result<Option<Self>, CodecError> {
        // ABORT: edgefirst-v4l2 `Device::open` copies the path and the driver's
        // capability strings, and aborts when that allocation fails.
        let dev = match Device::open(path) {
            Ok(dev) => dev,
            Err(e) if is_busy(&e) && media::is_codec_node(path)? => {
                let errno = e.errno().map_or(0, |n| n as i32);
                return Err(CodecError::Device {
                    op: format!("open {}", path.display()),
                    source: std::io::Error::from_raw_os_error(errno),
                });
            }
            Err(_) => return Ok(None),
        };
        Ok(Self::from_device(dev))
    }

    fn from_device(dev: Device) -> Option<Self> {
        let caps = dev.capabilities();
        if !caps.is_m2m() || !caps.has_streaming() {
            return None;
        }
        let output = caps.output_buf_type()?;
        let capture = caps.capture_buf_type()?;
        let quirks = Quirks::of(&caps.driver, &caps.card);
        Some(Self {
            dev,
            output,
            capture,
            quirks,
        })
    }

    /// Whether the queues use the multi-planar API.
    pub fn multiplanar(&self) -> bool {
        self.output.is_multiplanar()
    }

    /// Whether `buf_type` lists `fourcc`.
    pub fn lists(&self, buf_type: BufType, fourcc: u32) -> bool {
        // ABORT: edgefirst-v4l2 `Device::formats` collects the formats the
        // driver lists, and aborts when that allocation fails.
        self.dev
            .formats(buf_type)
            .is_ok_and(|f| f.iter().any(|f| f.fourcc == fourcc))
    }
}

/// The device nodes to try: the node in `env` when set, otherwise every
/// streaming memory-to-memory node, and every codec node that is busy or
/// out of resources, in numeric order.
///
/// # Errors
///
/// [`CodecError::AllocationFailed`] when a media controller graph cannot be
/// allocated.
#[allow(clippy::disallowed_macros, reason = "one path")]
pub(crate) fn candidates(env: &str) -> Result<Vec<PathBuf>, CodecError> {
    if let Some(path) = std::env::var_os(env) {
        return Ok(vec![PathBuf::from(path)]);
    }
    let mut out = Vec::new();
    // ABORT: edgefirst-v4l2 `device::enumerate` lists `/dev/video*` into a
    // `Vec`, and aborts when that allocation fails.
    for node in device::enumerate().unwrap_or_default() {
        let codec = match &node.capabilities {
            Ok(c) => c.is_m2m() && c.has_streaming(),
            Err(e) => is_busy(e) && media::is_codec_node(&node.path)?,
        };
        if codec {
            out.push(node.path);
        }
    }
    Ok(out)
}

/// Whether a failed open means the node is busy or out of resources.
fn is_busy(e: &edgefirst_v4l2::Error) -> bool {
    e.errno().is_some_and(|errno| {
        matches!(
            std::io::Error::from_raw_os_error(errno as i32).kind(),
            std::io::ErrorKind::OutOfMemory
                | std::io::ErrorKind::ResourceBusy
                | std::io::ErrorKind::WouldBlock
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quirks_follow_the_driver_name() {
        let encoder = Quirks::of("berlin-h1-venc", "");
        assert!(
            encoder.needs_registration
                && encoder.ignores_force_key_frame
                && encoder.streams_once
                && encoder.baseline_only
                && encoder.dirty_capture_buffers
        );
        assert_eq!(
            Quirks::of("syna-v4g-vdec", ""),
            Quirks {
                needs_registration: true,
                ..Quirks::default()
            }
        );
        let encoder = Quirks::of("mtk-vcodec-enc", "platform:mt8188");
        assert!(
            encoder.early_frame_interval_overrides_coding
                && encoder.zero_vui_timing
                && encoder.level_floor
                && encoder.ignores_output_bytesperline
        );
        assert!(!encoder.needs_registration && !encoder.baseline_only);
        assert_eq!(
            Quirks::of("mtk-jpeg-enc", "mtk-jpeg-enc"),
            Quirks {
                full_empty_last_buffer: true,
                stopped_after_drain: true,
                ..Quirks::default()
            }
        );
        assert_eq!(
            Quirks::of("mtk-vcodec-dec", "platform:mt8188"),
            Quirks {
                no_last_at_source_change: true,
                ..Quirks::default()
            }
        );
        assert_eq!(Quirks::of("hantro-vpu", ""), Quirks::default());
    }

    #[test]
    fn mediatek_encoder_quirks_follow_the_card() {
        assert_eq!(
            Quirks::of("mtk-vcodec-enc", "MT8188 video encoder"),
            Quirks::default()
        );
        assert_eq!(
            Quirks::of("mtk-vcodec-dec", "MT8173 video decoder"),
            Quirks::of("mtk-vcodec-dec", "platform:mt8188")
        );
    }
}
