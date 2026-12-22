// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! H.264 encoding on a V4L2 stateful encoder (kernel
//! `Documentation/userspace-api/media/v4l/dev-encoder.rst`).
//!
//! Source tensors are imported on the OUTPUT queue as DMA-BUF planes. NV12
//! uses the two-plane `NV12M` layout where the device offers it, so each
//! plane carries its own offset. A source the device cannot read in place
//! is copied into a DMA-BUF of the device's layout first. The bitstream
//! comes back in MMAP CAPTURE buffers and is copied out.
//!
//! Each source is tagged with a sequence number, and the caller's PTS is
//! looked up again when its access unit comes back.

use std::collections::{HashSet, VecDeque};
use std::io::{Seek, SeekFrom};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd};
use std::time::{Duration, Instant};

use edgefirst_tensor::alloc::{try_extend_from_slice, try_push, try_to_vec, try_vec_with_capacity};
use edgefirst_tensor::{CpuAccess, DType, PixelFormat, Tensor, TensorDyn, TensorMemory};
use edgefirst_v4l2::controls::{self, ControlInfo, ControlType, ControlValue};
use edgefirst_v4l2::device::{Fraction, Rect};
use edgefirst_v4l2::m2m::M2m;
use edgefirst_v4l2::queue::{Mapping, Memory, Plane};
use edgefirst_v4l2::uapi;

use super::buffer_manager::{self, BufferManager, CONTIGUOUS_HEAP};
use super::{candidates, device_error, M2mDevice};
use crate::video::copy;
use crate::video::h264::{self, AccessUnit};
use crate::video::h264_syntax;
use crate::video::{
    chroma_subsampling, log_profile_fallback, Bitrate, Coding, EncodedFrame, EncoderBackend,
    EncoderConfig, EncoderInfo, FrameOptions, H264Level, H264Profile,
};
use crate::{Codec, CodecError, Engine, Result, Transfer};

/// Environment variable naming the encoder node to use.
pub(crate) const ENV_ENCODER: &str = "EDGEFIRST_CODEC_V4L2_ENCODER";
/// How long the device may take to read one source frame.
const INPUT_TIMEOUT: Duration = Duration::from_secs(2);
/// How long to wait, once a source is read, for its access unit.
const OUTPUT_GRACE: Duration = Duration::from_millis(100);
/// How long a drain may take.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
/// CAPTURE (bitstream) buffers, at least.
const CAPTURE_BUFFERS: u32 = 4;
/// OUTPUT (source) buffer slots, at least.
const OUTPUT_BUFFERS: u32 = 2;
/// `V4L2_CID_JPEG_COMPRESSION_QUALITY`: `V4L2_CID_JPEG_CLASS_BASE` + 3.
const CID_JPEG_COMPRESSION_QUALITY: u32 = 0x009d_0903;
/// Alignment of the chroma plane in a two-plane staging buffer.
const PLANE_ALIGN: usize = 4096;

/// The smallest coded buffer the encoder asks for, in bytes.
const MIN_CODED_BUFFER: u32 = 64 * 1024;
/// The most source shapes whose copy is logged at info.
const LOGGED_SHAPES: usize = 256;

/// The CAPTURE formats that carry `codec`, in the order they are tried.
/// The VUI `num_units_in_tick` and `time_scale` of `frame_rate` frames a
/// second, two ticks a frame.
fn vui_timing(frame_rate: f64) -> (u32, u32) {
    const NUM_UNITS_IN_TICK: u32 = 1000;
    let time_scale = (frame_rate * f64::from(2 * NUM_UNITS_IN_TICK))
        .round()
        .clamp(1.0, f64::from(u32::MAX)) as u32;
    (NUM_UNITS_IN_TICK, time_scale)
}

/// The CAPTURE `sizeimage` the encoder asks for at `width` x `height`: one
/// 4:2:0 picture, rounded up to a whole page, and at least
/// [`MIN_CODED_BUFFER`]. The device may adjust it.
fn coded_buffer_size(width: u32, height: u32) -> u32 {
    let picture = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(3)
        / 2;
    let rounded = picture.next_multiple_of(PLANE_ALIGN as u64);
    u32::try_from(rounded)
        .unwrap_or(u32::MAX)
        .max(MIN_CODED_BUFFER)
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/406
/// The lowest H.264 level a device with [`Quirks::level_floor`] writes for a
/// `width` x `height` picture, by its macroblock count.
///
/// [`Quirks::level_floor`]: super::Quirks::level_floor
fn level_floor(width: u32, height: u32) -> H264Level {
    use H264Level as L;
    const FLOORS: [(u64, H264Level); 9] = [
        (396, L::L1_3),
        (660, L::L2_1),
        (1_350, L::L3_0),
        (3_600, L::L3_1),
        (5_120, L::L3_2),
        (8_160, L::L4_1),
        (8_704, L::L4_2),
        (19_200, L::L5_0),
        (32_640, L::L5_1),
    ];
    let mbs = u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    FLOORS
        .iter()
        .find(|&&(max, _)| mbs <= max)
        .map_or(L::L5_2, |&(_, level)| level)
}

pub(crate) fn coded_fourccs(codec: Codec) -> &'static [u32] {
    match codec {
        Codec::H264 => &[uapi::V4L2_PIX_FMT_H264],
        Codec::Mjpeg | Codec::Jpeg => &[uapi::V4L2_PIX_FMT_JPEG, uapi::V4L2_PIX_FMT_MJPEG],
        _ => &[],
    }
}

/// How a source's pixels are handed to the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// One plane (packed RGB and YUV formats).
    Packed,
    /// Semi-planar in one V4L2 plane: chroma follows luma at
    /// `bytesperline * height` (`NV12`).
    Contiguous,
    /// Semi-planar in two V4L2 planes, each with its own offset (`NV12M`).
    Split,
}

/// The V4L2 formats that can carry `format`, in order of preference.
#[allow(clippy::disallowed_macros, reason = "at most two formats")]
fn input_candidates(format: PixelFormat) -> Vec<(u32, Layout)> {
    match format {
        PixelFormat::Nv12 => vec![
            (uapi::V4L2_PIX_FMT_NV12M, Layout::Split),
            (uapi::V4L2_PIX_FMT_NV12, Layout::Contiguous),
        ],
        PixelFormat::Nv16 | PixelFormat::Nv24 | PixelFormat::PlanarRgb | PixelFormat::Mm21 => {
            Vec::new()
        }
        PixelFormat::PlanarRgba => Vec::new(),
        other => match other.to_fourcc() {
            0 => Vec::new(),
            fourcc => vec![(fourcc, Layout::Packed)],
        },
    }
}

/// The pixel formats `device`, an H.264 encoder, takes as sources.
pub(crate) fn input_formats(device: &M2mDevice) -> Vec<PixelFormat> {
    PixelFormat::all()
        .iter()
        .copied()
        .filter(|&format| {
            input_candidates(format).iter().any(|&(fourcc, layout)| {
                (layout != Layout::Split || device.multiplanar())
                    && device.lists(device.output, fourcc)
            })
        })
        .collect()
}

/// One plane of a source as the device will read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SourcePlane {
    /// Byte offset of the first pixel to encode in the DMA-BUF.
    offset: usize,
    /// Rows of this plane in the encoded picture.
    rows: usize,
}

/// Where the planes of a frame start, given where its buffers start.
///
/// `base` is the offset of the source image in its luma buffer and
/// `chroma_base` that of the chroma plane in its buffer; `strides` are the
/// luma and chroma row strides; `crop` is the picture's origin in pixels.
#[allow(clippy::disallowed_macros, reason = "at most two planes")]
fn source_planes(
    layout: Layout,
    format: PixelFormat,
    strides: [usize; 2],
    base: usize,
    chroma_base: usize,
    (x, y): (usize, usize),
    height: usize,
) -> Vec<SourcePlane> {
    let bpp = format.channels();
    let luma = SourcePlane {
        offset: base + y * strides[0] + x * bpp,
        rows: height,
    };
    match layout {
        Layout::Packed => vec![luma],
        Layout::Contiguous | Layout::Split => {
            let (_, vsub) = chroma_subsampling(format);
            let chroma = SourcePlane {
                offset: chroma_base + (y / vsub as usize) * strides[1] + x,
                rows: height / vsub as usize,
            };
            vec![luma, chroma]
        }
    }
}

/// The OUTPUT format the device set: how it reads a source.
#[derive(Debug, Clone, PartialEq, Eq)]
struct OutputFormat {
    /// `bytesperline` of the luma (or packed) plane and of the chroma plane.
    strides: [usize; 2],
    /// Height of the format. The one-plane `NV12` layout has its chroma
    /// `strides[0] * rows` bytes after the luma.
    rows: usize,
    /// `sizeimage` of each V4L2 plane.
    sizes: Vec<usize>,
}

impl OutputFormat {
    /// Byte offset and size of each V4L2 plane in one buffer that holds a
    /// whole picture in this format, and the buffer's size.
    #[allow(clippy::disallowed_macros, reason = "at most two planes")]
    fn buffer_planes(&self, layout: Layout) -> (Vec<(usize, usize)>, usize) {
        let [luma_stride, chroma_stride] = self.strides;
        let size = |i: usize| self.sizes.get(i).copied().unwrap_or(0);
        let luma = luma_stride * self.rows;
        let chroma = chroma_stride * self.rows.div_ceil(2);
        match layout {
            Layout::Packed => (vec![(0, size(0).max(luma))], size(0).max(luma)),
            Layout::Contiguous => {
                let len = size(0).max(luma + chroma);
                (vec![(0, len)], len)
            }
            Layout::Split => {
                let luma = size(0).max(luma);
                let start = luma.next_multiple_of(PLANE_ALIGN);
                let chroma = size(1).max(chroma);
                (vec![(0, luma), (start, chroma)], start + chroma)
            }
        }
    }

    /// Where each picture plane starts in a buffer laid out as
    /// [`buffer_planes`](Self::buffer_planes) describes, and its row pitch.
    #[allow(clippy::disallowed_macros, reason = "at most two planes")]
    fn picture_planes(&self, layout: Layout) -> Vec<copy::Plane> {
        let (planes, _) = self.buffer_planes(layout);
        let luma = copy::Plane {
            offset: 0,
            pitch: self.strides[0],
        };
        match layout {
            Layout::Packed => vec![luma],
            Layout::Contiguous => vec![
                luma,
                copy::Plane {
                    offset: self.strides[0] * self.rows,
                    pitch: self.strides[1],
                },
            ],
            Layout::Split => vec![
                luma,
                copy::Plane {
                    offset: planes[1].0,
                    pitch: self.strides[1],
                },
            ],
        }
    }
}

/// A plane of a source the device reads in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImportPlane {
    /// 0 for the source's DMA-BUF, 1 for its chroma tensor's.
    buffer: usize,
    offset: usize,
    end: usize,
}

/// The planes to import for a source whose planes are `planes`, with row
/// strides `strides`, in buffers of `lengths` bytes. `chroma_buffer` is the
/// buffer of the chroma plane; `same_buffer` says whether it is the luma's
/// DMA-BUF. Returns why the device cannot read the source in place instead.
#[allow(clippy::disallowed_macros, reason = "at most two planes")]
fn import_planes(
    layout: Layout,
    multiplanar: bool,
    device: &OutputFormat,
    planes: &[SourcePlane],
    strides: [usize; 2],
    lengths: [usize; 2],
    (chroma_buffer, same_buffer): (usize, bool),
) -> std::result::Result<Vec<ImportPlane>, String> {
    if strides[0] != device.strides[0] {
        return Err(format!(
            "the device reads rows {} bytes apart, the source's are {} apart",
            device.strides[0], strides[0]
        ));
    }
    if layout != Layout::Packed && strides[1] != device.strides[1] {
        return Err(format!(
            "the device reads chroma rows {} bytes apart, the source's are {} apart",
            device.strides[1], strides[1]
        ));
    }
    let end = |p: &SourcePlane, stride: usize| p.offset + stride * p.rows;
    let imports = match layout {
        Layout::Packed => vec![ImportPlane {
            buffer: 0,
            offset: planes[0].offset,
            end: end(&planes[0], strides[0]),
        }],
        Layout::Contiguous => {
            if !same_buffer {
                return Err(
                    "the device reads chroma from the luma buffer, the source has it in another"
                        .into(),
                );
            }
            let want = device.strides[0] * device.rows;
            let gap = planes[1].offset.checked_sub(planes[0].offset);
            if gap != Some(want) {
                return Err(format!(
                    "the device reads chroma {want} bytes after the luma, the source has it {}",
                    gap.map_or_else(|| "before".to_owned(), |g| format!("{g} bytes after"))
                ));
            }
            vec![ImportPlane {
                buffer: 0,
                offset: planes[0].offset,
                end: end(&planes[1], strides[1]),
            }]
        }
        Layout::Split => vec![
            ImportPlane {
                buffer: 0,
                offset: planes[0].offset,
                end: end(&planes[0], strides[0]),
            },
            ImportPlane {
                buffer: chroma_buffer,
                offset: planes[1].offset,
                end: end(&planes[1], strides[1]),
            },
        ],
    };
    for (i, p) in imports.iter().enumerate() {
        let length = lengths[p.buffer];
        if p.end > length {
            return Err(format!(
                "plane {i} ends at byte {} of a {length}-byte DMA-BUF",
                p.end
            ));
        }
        let min = device.sizes.get(i).copied().unwrap_or(0);
        if length < min {
            return Err(format!(
                "plane {i} is in a {length}-byte DMA-BUF, the device needs {min}"
            ));
        }
        if !multiplanar && p.offset != 0 {
            return Err(format!(
                "the device reads whole buffers, the source starts at byte {}",
                p.offset
            ));
        }
    }
    Ok(imports)
}

/// The device's streaming state, created by the first frame.
struct Stream {
    m2m: M2m,
    capture_maps: Vec<Mapping>,
    format: OutputFormat,
    /// The buffers sources the device cannot read in place are copied into:
    /// one that holds a whole picture, or one per V4L2 plane.
    staging: Vec<TensorDyn>,
    /// The planes of each OUTPUT buffer, when the device's own buffers hold
    /// the sources.
    output_maps: Vec<Vec<Mapping>>,
    next_output: u32,
    output_count: u32,
}

pub(crate) struct V4l2Encoder {
    device: M2mDevice,
    config: EncoderConfig,
    path: String,
    /// The CAPTURE format: H.264, or JPEG pictures.
    coded_fourcc: u32,
    input_fourcc: u32,
    layout: Layout,
    controls: Vec<ControlInfo>,
    can_stop: bool,
    stream: Option<Stream>,
    next_seq: u64,
    /// `(sequence, pts)` of sources whose access unit has not come back.
    in_flight: VecDeque<(u64, u64)>,
    pending: VecDeque<EncodedFrame>,
    /// NAL units that precede a picture, delivered in a buffer of their
    /// own, for the next access unit.
    headers: Vec<u8>,
    /// The stream's latest SPS and PPS, for key frames the device sends
    /// without them.
    parameter_sets: Vec<u8>,
    /// [`Memory::DmaBuf`] where sources are imported, [`Memory::Mmap`] where
    /// every source is copied into the device's own buffers.
    output_memory: Memory,
    /// The buffer manager that registers sources, on a device that takes
    /// only registered DMA-BUFs.
    buffer_manager: Option<BufferManager>,
    /// How the latest source reached the device.
    transfer: Transfer,
    /// The source shapes whose copy has been logged at info.
    copied: HashSet<CopyShape>,
    /// A stream has started on the open device node.
    streamed: bool,
    /// The H.264 profile and level the device was set to.
    coding: Coding,
    /// The H.264 profile the profile control was set to; `None` when the
    /// device keeps its default.
    profile: Option<H264Profile>,
}

/// A source's format, size, row stride and memory, and whether it is
/// cropped.
type CopyShape = (PixelFormat, (usize, usize), usize, String, bool);

impl V4l2Encoder {
    /// Opens the first device that encodes `config.codec` from
    /// `config.input_format`, and applies the configuration.
    pub fn open(config: EncoderConfig) -> Result<Self> {
        let formats = input_candidates(config.input_format);
        if formats.is_empty() {
            return Err(CodecError::UnsupportedFormat(config.input_format));
        }
        let codec = config.codec;
        let mut found_encoder = false;
        let mut last_err = None;
        let mut busy = None;
        for path in candidates(ENV_ENCODER)? {
            let device = match M2mDevice::try_open(&path) {
                Ok(Some(device)) => device,
                Ok(None) => continue,
                Err(e) => {
                    log::debug!("{e}");
                    busy.get_or_insert(e);
                    continue;
                }
            };
            let Some(&coded_fourcc) = coded_fourccs(codec)
                .iter()
                .find(|&&f| device.lists(device.capture, f))
            else {
                continue;
            };
            found_encoder = true;
            let Some(&(fourcc, layout)) = formats.iter().find(|&&(fourcc, layout)| {
                (layout != Layout::Split || device.multiplanar())
                    && device.lists(device.output, fourcc)
            }) else {
                log::debug!(
                    "{} does not take {} input",
                    path.display(),
                    config.input_format
                );
                continue;
            };
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
            let buffer_manager = if device.quirks.needs_registration {
                BufferManager::open_with_contiguous_heap()
            } else {
                None
            };
            let output_memory = if device.quirks.needs_registration && buffer_manager.is_none() {
                Memory::Mmap
            } else {
                Memory::DmaBuf
            };
            let mut enc = Self {
                device,
                config: config.clone(),
                path: path.display().to_string(),
                coded_fourcc,
                input_fourcc: fourcc,
                layout,
                controls: Vec::new(),
                can_stop: false,
                stream: None,
                next_seq: 1,
                in_flight: VecDeque::new(),
                pending: VecDeque::new(),
                headers: Vec::new(),
                parameter_sets: Vec::new(),
                output_memory,
                buffer_manager,
                transfer: if output_memory == Memory::Mmap {
                    Transfer::CpuCopy
                } else {
                    Transfer::ZeroCopy
                },
                copied: HashSet::new(),
                streamed: false,
                coding: (None, None),
                profile: None,
            };
            match enc.configure() {
                Ok(()) => {
                    log::info!(
                        "{codec} encoder {} ({}, {:?})",
                        enc.path,
                        uapi::fourcc_str(fourcc),
                        layout
                    );
                    return Ok(enc);
                }
                Err(e) => {
                    log::debug!("{}: {e}", enc.path);
                    last_err = Some(e);
                }
            }
        }
        Err(match (last_err, found_encoder, busy) {
            (Some(e), _, _) => e,
            (None, true, _) => CodecError::UnsupportedFormat(config.input_format),
            (None, false, Some(e)) => e,
            (None, false, None) => CodecError::NoDevice(format!("no V4L2 {codec} encoder found")),
        })
    }

    /// Applies the controls, sets the coded format and checks the picture
    /// size. Buffers wait for the first frame.
    fn configure(&mut self) -> Result<()> {
        let (w, h) = (self.config.width, self.config.height);
        let dev = &self.device.dev;

        // The controls are set before the CAPTURE format.
        // ABORT: edgefirst-v4l2 `controls::query_all` collects the driver's
        // controls and their menus, and aborts when that allocation fails.
        self.controls = controls::query_all(dev).map_err(device_error)?;
        if self.is_h264() {
            self.profile = self.apply_controls()?;
        } else {
            let quality = i32::from(self.config.jpeg_quality());
            if !self.set_control(CID_JPEG_COMPRESSION_QUALITY, quality)? {
                log::debug!("{}: no JPEG quality control", self.path);
            }
        }

        let mut cap = dev.format(self.device.capture).map_err(device_error)?;
        // SAFETY: the buffer type selects the union member.
        unsafe {
            if self.device.multiplanar() {
                let p = cap.pix_mp();
                p.pixelformat = self.coded_fourcc;
                p.width = w;
                p.height = h;
                p.num_planes = 1;
                p.plane_fmt[0].sizeimage = coded_buffer_size(w, h);
            } else {
                let p = cap.pix();
                p.pixelformat = self.coded_fourcc;
                p.width = w;
                p.height = h;
                p.sizeimage = coded_buffer_size(w, h);
            }
        }
        dev.set_format(&mut cap).map_err(device_error)?;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/330
        if self.is_h264() && !edgefirst_tensor::known_issue::workaround_off(330) {
            self.confirm_coding_controls();
        }
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/377
        self.coding = if self.is_h264() && !self.device.quirks.baseline_only {
            self.read_coding()
        } else {
            (None, None)
        };

        let mut out = dev.format(self.device.output).map_err(device_error)?;
        self.fill_output_format(&mut out, self.config.width, None);
        dev.try_format(&mut out).map_err(device_error)?;
        let (aw, ah) = self.format_size(&mut out);
        // An H.264 format may round the picture up to whole macroblocks.
        let (max_w, max_h) = if self.is_h264() {
            (w.next_multiple_of(16), h.next_multiple_of(16))
        } else {
            (w, h)
        };
        if aw < w || ah < h || aw > max_w || ah > max_h {
            return Err(CodecError::InvalidConfig(format!(
                "{} encodes {aw}x{ah}, not {w}x{h}",
                self.path
            )));
        }

        // known-issue: https://github.com/EdgeFirstAI/hal/issues/406
        if !self.device.quirks.early_frame_interval_overrides_coding {
            self.set_frame_interval();
        }

        let mut cmd = uapi::v4l2_encoder_cmd {
            cmd: uapi::V4L2_ENC_CMD_STOP,
            ..Default::default()
        };
        // SAFETY: `cmd` is a valid v4l2_encoder_cmd for the duration of the call.
        self.can_stop = unsafe {
            edgefirst_v4l2::ioctl::vidioc_try_encoder_cmd(dev.as_fd().as_raw_fd(), &mut cmd)
        }
        .is_ok();
        Ok(())
    }

    /// Sets the OUTPUT frame interval to the configured frame rate, where the
    /// device takes one.
    fn set_frame_interval(&self) {
        let interval = Fraction::new(
            1000,
            (self.config.frame_rate * 1000.0)
                .round()
                .clamp(1.0, f64::from(u32::MAX)) as u32,
        );
        if let Err(e) = self
            .device
            .dev
            .set_frame_interval(self.device.output, interval)
        {
            log::debug!("{}: frame interval not set: {e}", self.path);
        }
    }

    /// Opens the device node again and configures it.
    fn reopen(&mut self) -> Result<()> {
        log::debug!("{}: reopening for a new stream", self.path);
        self.device = M2mDevice::try_open(std::path::Path::new(&self.path))?.ok_or_else(|| {
            CodecError::NoDevice(format!("{} is no longer a V4L2 encoder", self.path))
        })?;
        self.streamed = false;
        self.configure()
    }

    /// Whether the stream is H.264 rather than JPEG pictures.
    fn is_h264(&self) -> bool {
        self.coded_fourcc == uapi::V4L2_PIX_FMT_H264
    }

    /// Writes the OUTPUT format for the configured height and `width`, with
    /// `stride` as every plane's `bytesperline` when given (the driver's
    /// choice when not).
    fn fill_output_format(&self, fmt: &mut uapi::v4l2_format, width: u32, stride: Option<usize>) {
        let (w, h) = (width, self.config.height);
        let bpl = stride.map_or(0, |s| s as u32);
        // SAFETY: the buffer type selects the union member.
        unsafe {
            if self.device.multiplanar() {
                let p = fmt.pix_mp();
                p.pixelformat = self.input_fourcc;
                p.width = w;
                p.height = h;
                p.field = uapi::V4L2_FIELD_NONE;
                p.num_planes = if self.layout == Layout::Split { 2 } else { 1 };
                for plane in &mut p.plane_fmt[..usize::from(p.num_planes)] {
                    plane.bytesperline = bpl;
                    plane.sizeimage = 0;
                }
            } else {
                let p = fmt.pix();
                p.pixelformat = self.input_fourcc;
                p.width = w;
                p.height = h;
                p.field = uapi::V4L2_FIELD_NONE;
                p.bytesperline = bpl;
                p.sizeimage = 0;
            }
        }
    }

    /// Width and height of a format of either API.
    fn format_size(&self, fmt: &mut uapi::v4l2_format) -> (u32, u32) {
        // SAFETY: the buffer type selects the union member.
        unsafe {
            if self.device.multiplanar() {
                let p = fmt.pix_mp();
                (p.width, p.height)
            } else {
                let p = fmt.pix();
                (p.width, p.height)
            }
        }
    }

    fn control(&self, id: u32) -> Option<&ControlInfo> {
        self.controls.iter().find(|c| c.id == id)
    }

    /// Sets control `id` to `value`. `Ok(false)` when the device lacks it.
    fn set_control(&self, id: u32, value: i32) -> Result<bool> {
        let Some(info) = self.control(id) else {
            return Ok(false);
        };
        let applied = controls::set(&self.device.dev, info, &ControlValue::Integer(value))
            .map_err(device_error)?;
        if applied != ControlValue::Integer(value) && info.control_type != ControlType::Button {
            log::warn!("{}: {} is {applied:?}, not {value}", self.path, info.name);
        }
        Ok(true)
    }

    /// Sets a control the configuration requires.
    fn require_control(&self, id: u32, value: i32, what: &str) -> Result<()> {
        match self.set_control(id, value) {
            Ok(true) => Ok(()),
            Ok(false) => Err(CodecError::InvalidConfig(format!(
                "{} cannot set the {what}",
                self.path
            ))),
            Err(e) => Err(CodecError::InvalidConfig(format!(
                "{} rejects the {what}: {e}",
                self.path
            ))),
        }
    }

    /// The profile and level the device's controls hold. `None` for one it
    /// has no control for, or whose value names no [`H264Profile`] or
    /// [`H264Level`].
    fn read_coding(&self) -> Coding {
        let read = |id: u32| {
            let info = self.control(id)?;
            match controls::get(&self.device.dev, info) {
                Ok(ControlValue::Integer(v)) => Some(v),
                Ok(other) => {
                    log::debug!("{}: {} reads {other:?}", self.path, info.name);
                    None
                }
                Err(e) => {
                    log::debug!("{}: cannot read the {}: {e}", self.path, info.name);
                    None
                }
            }
        };
        let profile = read(uapi::V4L2_CID_MPEG_VIDEO_H264_PROFILE)
            .and_then(|v| PROFILES.into_iter().find(|&p| profile_value(p) == v));
        let level = read(uapi::V4L2_CID_MPEG_VIDEO_H264_LEVEL)
            .and_then(|v| H264Level::ALL.into_iter().find(|&l| level_value(l) == v));
        (profile, level)
    }

    // known-issue: https://github.com/EdgeFirstAI/hal/issues/330
    /// Sets the profile and level again where setting the CAPTURE format
    /// changed the value the device reports.
    fn confirm_coding_controls(&self) {
        let profile = self.profile.unwrap_or(self.config.target_profile());
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/406
        let level = coding_level(&self.config, profile, self.device.quirks.level_floor);
        for c in coding_controls(self.profile, level) {
            let Some(info) = self.control(c.id) else {
                continue;
            };
            match controls::get(&self.device.dev, info) {
                Ok(ControlValue::Integer(v)) if v == c.value => {}
                Ok(other) => {
                    log::debug!(
                        "{}: {} reads {other:?} after the CAPTURE format, setting it again",
                        self.path,
                        c.what
                    );
                    self.set_coding_control(&c);
                }
                Err(e) => log::debug!("{}: cannot read back the {}: {e}", self.path, c.what),
            }
        }
    }

    /// Sets a profile or level, keeping the device default where the device
    /// has no such control or rejects the value.
    fn set_coding_control(&self, c: &CodingControl) {
        match self.set_control(c.id, c.value) {
            Ok(true) => {}
            Ok(false) => log::debug!("{}: no {} control, keeping its default", self.path, c.what),
            Err(e) => log::debug!(
                "{}: {} not set, keeping its default: {e}",
                self.path,
                c.what
            ),
        }
    }

    /// Sets the profile control to the first of `candidates` the control
    /// holds once set. Returns that profile, or `None`, with the control
    /// back at its default, when the device has no profile control or holds
    /// none of them.
    fn set_profile(
        &self,
        candidates: impl IntoIterator<Item = H264Profile>,
    ) -> Option<H264Profile> {
        let info = self.control(uapi::V4L2_CID_MPEG_VIDEO_H264_PROFILE)?;
        let mut touched = false;
        let chosen = choose_profile(candidates, |value| {
            if !menu_offers(info, value) {
                return None;
            }
            touched = true;
            match controls::set(&self.device.dev, info, &ControlValue::Integer(value)) {
                Ok(ControlValue::Integer(applied)) => Some(applied),
                Ok(other) => {
                    log::debug!("{}: {} is {other:?}", self.path, info.name);
                    None
                }
                Err(e) => {
                    log::debug!("{}: {} {value} not set: {e}", self.path, info.name);
                    None
                }
            }
        });
        if chosen.is_none() && touched {
            let default = ControlValue::Integer(info.default_value as i32);
            if let Err(e) = controls::set(&self.device.dev, info, &default) {
                log::debug!("{}: {} not reset: {e}", self.path, info.name);
            }
        }
        chosen
    }

    /// Applies the H.264 controls and returns the profile the profile
    /// control was set to.
    fn apply_controls(&self) -> Result<Option<H264Profile>> {
        let cfg = &self.config;
        for (id, value) in RATE_CONTROLS {
            if let Err(e) = self.set_control(id, value) {
                log::debug!("{}: rate control {id:#x} not set: {e}", self.path);
            }
        }
        let bps = i32::try_from(cfg.target_bitrate()).unwrap_or(i32::MAX);
        match cfg.bitrate {
            Bitrate::Bps(_) => {
                self.require_control(uapi::V4L2_CID_MPEG_VIDEO_BITRATE, bps, "bitrate")?;
            }
            Bitrate::Auto => match self.set_control(uapi::V4L2_CID_MPEG_VIDEO_BITRATE, bps) {
                Ok(true) => {}
                Ok(false) => log::debug!("{}: no bitrate control, keeping its default", self.path),
                Err(e) => log::debug!(
                    "{}: bitrate {bps} not set, keeping its default: {e}",
                    self.path
                ),
            },
        }
        if let Some(gop) = cfg.gop {
            let gop = i32::try_from(gop).unwrap_or(i32::MAX);
            self.require_control(uapi::V4L2_CID_MPEG_VIDEO_GOP_SIZE, gop, "GOP size")?;
            self.set_control(uapi::V4L2_CID_MPEG_VIDEO_H264_I_PERIOD, gop)?;
        }
        let requested = cfg.target_profile();
        let profile = match cfg.profile {
            Some(p) => self.set_profile(p.candidates()),
            None => self.set_profile([requested]),
        };
        log_profile_fallback(&self.path, requested, profile);
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/377
        if self.device.quirks.baseline_only
            && matches!(cfg.profile, Some(H264Profile::Main | H264Profile::High))
        {
            log::debug!(
                "{}: H.264 profile {requested:?} not available, writing Baseline",
                self.path
            );
        }
        let written = profile.unwrap_or(requested);
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/406
        let level = coding_level(cfg, written, self.device.quirks.level_floor);
        if let (Some(from), Some(to)) = (cfg.level_in(written), level) {
            if from != to {
                log::debug!(
                    "{}: H.264 level {from:?} raised to {to:?}, the lowest this device writes \
                     for a {}x{} picture",
                    self.path,
                    cfg.width,
                    cfg.height
                );
            }
        }
        for c in coding_controls(None, level) {
            self.set_coding_control(&c);
        }
        // Ask for the headers joined to the first frame, where the device allows it.
        let _ = self.set_control(
            uapi::V4L2_CID_MPEG_VIDEO_HEADER_MODE,
            uapi::V4L2_MPEG_VIDEO_HEADER_MODE_JOINED_WITH_1ST_FRAME,
        );
        let repeat = i32::from(cfg.repeat_headers);
        let repeated = self.set_control(uapi::V4L2_CID_MPEG_VIDEO_REPEAT_SEQ_HEADER, repeat)?
            | self.set_control(uapi::V4L2_CID_MPEG_VIDEO_PREPEND_SPSPPS_TO_IDR, repeat)?;
        if cfg.repeat_headers && !repeated {
            log::debug!(
                "{}: no control repeats the SPS and PPS, prepending them to key frames",
                self.path
            );
        }
        Ok(profile)
    }

    /// Sets the OUTPUT format, asking for `stride` as the row stride (the
    /// device's choice when `None`), and returns the format the device set.
    fn set_output_format(&self, stride: Option<usize>) -> Result<OutputFormat> {
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/404
        if self.device.quirks.ignores_output_bytesperline {
            if let Some(format) = stride.and_then(|s| self.set_padded_output_format(s)) {
                return Ok(format);
            }
            return self
                .apply_output_format(self.config.width, None)
                .map(|(f, _)| f);
        }
        self.apply_output_format(self.config.width, stride)
            .map(|(f, _)| f)
    }

    // known-issue: https://github.com/EdgeFirstAI/hal/issues/404
    /// Sets an OUTPUT format whose width spans `stride` bytes and crops it to
    /// the configured size, so the device reads rows `stride` bytes apart.
    /// `None` when the device cannot take a format of that width or that
    /// crop, or when `stride` is the configured width's tight row.
    fn set_padded_output_format(&self, stride: usize) -> Option<OutputFormat> {
        let (w, h) = (self.config.width, self.config.height);
        let row = copy::plane_shapes(self.config.input_format, w as usize, h as usize)
            .and_then(|s| s.first().map(|&(len, _)| len))
            .unwrap_or(w as usize);
        let bytes_per_pixel = row / (w as usize).max(1);
        if stride == row || bytes_per_pixel == 0 || !stride.is_multiple_of(bytes_per_pixel) {
            return None;
        }
        let width = u32::try_from(stride / bytes_per_pixel).ok()?;
        let format = match self.apply_output_format(width, Some(stride)) {
            Ok((format, set_width)) if set_width == width && format.strides[0] == stride => format,
            Ok(_) => {
                log::debug!(
                    "{}: no {width}-pixel OUTPUT format for {stride}-byte rows",
                    self.path
                );
                return None;
            }
            Err(e) => {
                log::debug!("{}: no {width}-pixel OUTPUT format: {e}", self.path);
                return None;
            }
        };
        let visible = Rect {
            left: 0,
            top: 0,
            width: w,
            height: h,
        };
        match self
            .device
            .dev
            .set_selection(self.device.output, uapi::V4L2_SEL_TGT_CROP, visible, 0)
        {
            Ok(r) if r == visible => Some(format),
            Ok(r) => {
                log::debug!("{}: OUTPUT crop is {r:?}, not {visible:?}", self.path);
                None
            }
            Err(e) => {
                log::debug!("{}: no OUTPUT crop: {e}", self.path);
                None
            }
        }
    }

    /// Sets the OUTPUT format at `width`, asking for `stride` as the row
    /// stride (the device's choice when `None`), and returns the format and
    /// the width the device set.
    fn apply_output_format(
        &self,
        width: u32,
        stride: Option<usize>,
    ) -> Result<(OutputFormat, u32)> {
        let dev = &self.device.dev;
        let mut out = dev.format(self.device.output).map_err(device_error)?;
        self.fill_output_format(&mut out, width, stride);
        dev.set_format(&mut out).map_err(device_error)?;
        let (strides, sizes) = self.plane_formats(&mut out);
        let (set_width, rows) = self.format_size(&mut out);
        let (w, h) = (self.config.width as usize, self.config.height as usize);
        let luma = strides.first().copied().unwrap_or(0);
        let chroma = strides.get(1).copied().filter(|&s| s != 0).unwrap_or(luma);
        let row = copy::plane_shapes(self.config.input_format, w, h)
            .and_then(|s| s.first().map(|&(len, _)| len))
            .unwrap_or(w);
        if luma < row || (rows as usize) < h {
            return Err(CodecError::InvalidConfig(format!(
                "{} reports a {luma}-byte row stride and {rows} rows for {w}x{h} {}",
                self.path, self.config.input_format
            )));
        }
        Ok((
            OutputFormat {
                strides: [luma, chroma],
                rows: rows as usize,
                sizes,
            },
            set_width,
        ))
    }

    /// Sets the OUTPUT format for sources with rows `stride` bytes apart,
    /// allocates both queues and starts streaming.
    fn start(&mut self, stride: usize) -> Result<()> {
        self.streamed = true;
        let format = self.set_output_format(Some(stride))?;
        let dev = &self.device.dev;

        let min = |id| {
            self.control(id)
                .and_then(|info| controls::get(dev, info).ok())
                .and_then(|v| match v {
                    ControlValue::Integer(n) => u32::try_from(n).ok(),
                    _ => None,
                })
                .unwrap_or(0)
        };
        let output_want = OUTPUT_BUFFERS.max(min(uapi::V4L2_CID_MIN_BUFFERS_FOR_OUTPUT));
        let capture_want = CAPTURE_BUFFERS.max(min(uapi::V4L2_CID_MIN_BUFFERS_FOR_CAPTURE));

        let mut m2m = M2m::new(dev, self.device.multiplanar()).map_err(device_error)?;
        let mut capture_maps = Vec::new();
        let mut output_maps = Vec::new();
        let started = (|| {
            // ABORT: edgefirst-v4l2 `Queue::request` allocates a flag per buffer
            // the driver grants, and aborts when that allocation fails.
            let output_count = m2m
                .output_mut()
                .request(self.output_memory, output_want)
                .map_err(device_error)?;
            let capture_count = m2m
                .capture_mut()
                .request(Memory::Mmap, capture_want)
                .map_err(device_error)?;
            if output_count == 0 || capture_count == 0 {
                return Err(CodecError::NoDevice(format!(
                    "{} allocated no buffers",
                    self.path
                )));
            }
            for index in 0..capture_count {
                // ABORT: edgefirst-v4l2 `Queue::map` collects a mapping per plane, and
                // aborts when that allocation fails.
                let mut maps = m2m.capture().map(index).map_err(device_error)?;
                if maps.is_empty() {
                    return Err(CodecError::NoDevice(format!(
                        "{} CAPTURE buffer {index} has no plane",
                        self.path
                    )));
                }
                capture_maps.push(maps.swap_remove(0));
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/387
                if self.device.quirks.dirty_capture_buffers {
                    let fd = m2m.capture().export(index, 0).map_err(device_error)?;
                    clean_cache(fd.as_fd())?;
                }
                m2m.capture()
                    .enqueue(index, &[Plane::mmap()], None)
                    .map_err(device_error)?;
            }
            if self.output_memory == Memory::Mmap {
                for index in 0..output_count {
                    // ABORT: edgefirst-v4l2 `Queue::map` collects a mapping per plane, and
                    // aborts when that allocation fails.
                    let maps = m2m.output().map(index).map_err(device_error)?;
                    try_push(&mut output_maps, maps)?;
                }
            }
            m2m.stream_on().map_err(device_error)?;
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/406
            if self.device.quirks.early_frame_interval_overrides_coding {
                self.set_frame_interval();
            }
            Ok(output_count)
        })();
        let output_count = match started {
            Ok(count) => count,
            Err(e) => {
                drop(capture_maps);
                drop(output_maps);
                // known-issue: https://github.com/EdgeFirstAI/hal/issues/333
                release(&mut m2m);
                return Err(e);
            }
        };
        self.stream = Some(Stream {
            m2m,
            capture_maps,
            format,
            staging: Vec::new(),
            output_maps,
            next_output: 0,
            output_count,
        });
        Ok(())
    }

    /// `bytesperline` and `sizeimage` of each plane of a format.
    #[allow(clippy::disallowed_macros, reason = "one plane")]
    fn plane_formats(&self, fmt: &mut uapi::v4l2_format) -> (Vec<usize>, Vec<usize>) {
        // SAFETY: the buffer type selects the union member.
        unsafe {
            if self.device.multiplanar() {
                let p = fmt.pix_mp();
                let n = usize::from(p.num_planes).min(p.plane_fmt.len());
                p.plane_fmt[..n]
                    .iter()
                    .map(|pl| (pl.bytesperline as usize, pl.sizeimage as usize))
                    .unzip()
            } else {
                let p = fmt.pix();
                (vec![p.bytesperline as usize], vec![p.sizeimage as usize])
            }
        }
    }

    // known-issue: https://github.com/EdgeFirstAI/hal/issues/333
    /// Stops streaming and frees the buffers; the next frame starts again.
    fn reset(&mut self) {
        if let Some(Stream {
            mut m2m,
            capture_maps,
            output_maps,
            ..
        }) = self.stream.take()
        {
            // Unmap before the buffers are freed.
            drop(capture_maps);
            drop(output_maps);
            release(&mut m2m);
        }
        self.in_flight.clear();
        self.headers.clear();
        self.parameter_sets.clear();
    }

    /// Checks `src` against the configuration and returns the picture's
    /// origin in it.
    fn check_source(&self, src: &TensorDyn, opts: &FrameOptions) -> Result<(usize, usize)> {
        let cfg = &self.config;
        let invalid = |what: String| Err(CodecError::InvalidInput(what));
        if src.format() != Some(cfg.input_format) {
            return invalid(format!(
                "source format {:?} is not the configured {}",
                src.format(),
                cfg.input_format
            ));
        }
        if src.dtype() != DType::U8 {
            return invalid(format!(
                "source elements are {:?}; {} is 8-bit",
                src.dtype(),
                cfg.input_format
            ));
        }
        let (sw, sh) = match (src.width(), src.height()) {
            (Some(w), Some(h)) => (w, h),
            _ => return invalid("source is not an image".into()),
        };
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        if src.view_origin().is_some() && self.layout != Layout::Packed {
            return invalid(format!(
                "a view of a {} image cannot be encoded in place; crop with FrameOptions::crop",
                cfg.input_format
            ));
        }
        let Some(crop) = opts.crop else {
            if (sw, sh) != (w, h) {
                return invalid(format!("source is {sw}x{sh}, the encoder {w}x{h}"));
            }
            return Ok((0, 0));
        };
        if (crop.width, crop.height) != (w, h) {
            return invalid(format!(
                "crop is {}x{}, the encoder {w}x{h}",
                crop.width, crop.height
            ));
        }
        if crop.x + crop.width > sw || crop.y + crop.height > sh {
            return invalid(format!(
                "crop {}x{}+{}+{} is outside the {sw}x{sh} source",
                crop.width, crop.height, crop.x, crop.y
            ));
        }
        let (hsub, vsub) = chroma_subsampling(cfg.input_format);
        if !crop.x.is_multiple_of(hsub as usize) || !crop.y.is_multiple_of(vsub as usize) {
            return invalid(format!(
                "crop origin {},{} is not on a {} chroma sample",
                crop.x, crop.y, cfg.input_format
            ));
        }
        Ok((crop.x, crop.y))
    }

    /// Queues `src`, or a copy of it in the device's layout, and waits
    /// until the device has read it.
    fn submit(
        &mut self,
        src: &TensorDyn,
        origin: (usize, usize),
        opts: &FrameOptions,
    ) -> Result<()> {
        let stride = src
            .effective_row_stride()
            .ok_or_else(|| CodecError::InvalidInput("source has no row stride".into()))?;
        let chroma = if self.layout != Layout::Packed && src.is_multiplane() {
            Some(src.chroma_dyn().ok_or_else(|| {
                CodecError::InvalidInput("multi-plane source has no chroma plane".into())
            })?)
        } else {
            None
        };
        if self.stream.is_none() {
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/376
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/408
            if self.streamed
                && (self.device.quirks.streams_once || self.device.quirks.stopped_after_drain)
            {
                self.reopen()?;
            }
            self.start(stride)?;
        }
        let device_memory = self.output_memory == Memory::Mmap;
        let import = if device_memory {
            self.note_copy(
                src,
                opts.crop.is_some(),
                "the device reads only its own buffers",
            );
            None
        } else {
            let imports = match self.source_imports(src, chroma.as_ref(), stride, origin)? {
                Ok(imports) => self
                    .register_source(src, chroma.as_ref())?
                    .map(|()| imports),
                Err(reason) => Err(reason),
            };
            match imports {
                Ok(imports) => Some(imports),
                Err(reason) => {
                    self.note_copy(src, opts.crop.is_some(), &reason);
                    self.copy_to_staging(src, origin, stride)?;
                    None
                }
            }
        };
        self.transfer = if import.is_some() {
            Transfer::ZeroCopy
        } else {
            Transfer::CpuCopy
        };

        // Force a key frame, for H.264 only.
        if opts.keyframe && self.coded_fourcc == uapi::V4L2_PIX_FMT_H264 {
            let info = self
                .controls
                .iter()
                .find(|c| c.id == uapi::V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME)
                .ok_or_else(|| {
                    CodecError::InvalidConfig(format!("{} cannot force key frames", self.path))
                })?;
            controls::set(&self.device.dev, info, &ControlValue::Integer(1))
                .map_err(device_error)?;
        }

        let seq = self.next_seq;
        self.next_seq += 1;
        let stream = self.stream.as_mut().expect("started above");
        let index = stream.next_output;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
        if !self.device.quirks.needs_registration {
            stream.next_output = (index + 1) % stream.output_count;
        }
        let stream = self.stream.as_ref().expect("started above");
        let luma_fd;
        let chroma_fd;
        let planes: Vec<Plane<'_>> = match &import {
            Some(imports) => {
                luma_fd = src.dmabuf()?;
                chroma_fd = chroma.as_ref().map(TensorDyn::dmabuf).transpose()?;
                let fds = [luma_fd, chroma_fd.unwrap_or(luma_fd)];
                let lengths = [dmabuf_size(fds[0])?, dmabuf_size(fds[1])?];
                imports
                    .iter()
                    .map(|p| Plane::DmaBuf {
                        fd: fds[p.buffer],
                        length: lengths[p.buffer] as u32,
                        bytesused: p.end as u32,
                        data_offset: p.offset as u32,
                    })
                    .collect()
            }
            None if device_memory => self
                .copy_to_device(src, origin, stride, index)?
                .into_iter()
                .map(|bytesused| Plane::Mmap { bytesused })
                .collect(),
            None => {
                let (planes, _) = stream.format.buffer_planes(self.layout);
                if stream.staging.len() > 1 {
                    stream
                        .staging
                        .iter()
                        .zip(&planes)
                        .map(|(buffer, &(_, size))| {
                            let fd = buffer.dmabuf()?;
                            Ok(Plane::DmaBuf {
                                fd,
                                length: dmabuf_size(fd)? as u32,
                                bytesused: size as u32,
                                data_offset: 0,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?
                } else {
                    let staging = stream.staging.first().expect("staged above");
                    let fd = staging.dmabuf()?;
                    let length = dmabuf_size(fd)?;
                    planes
                        .iter()
                        .map(|&(offset, size)| Plane::DmaBuf {
                            fd,
                            length: length as u32,
                            bytesused: (offset + size) as u32,
                            data_offset: offset as u32,
                        })
                        .collect()
                }
            }
        };
        stream
            .m2m
            .output()
            .enqueue(index, &planes, Some(Duration::from_micros(seq)))
            .map_err(device_error)?;
        self.in_flight.push_back((seq, opts.pts));

        let deadline = Instant::now() + INPUT_TIMEOUT;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(CodecError::Timeout(format!(
                    "{} did not read the source within {INPUT_TIMEOUT:?}",
                    self.path
                )));
            }
            let stream = self.stream.as_ref().expect("started above");
            let ready = stream.m2m.wait(Some(left)).map_err(device_error)?;
            if ready.capture {
                self.collect()?;
            }
            let stream = self.stream.as_ref().expect("started above");
            if ready.output {
                while let Some(done) = stream.m2m.output().dequeue().map_err(device_error)? {
                    if done.index == index {
                        return Ok(());
                    }
                }
            }
        }
    }

    // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
    /// Registers the DMA-BUFs of `src` with the buffer manager, where the
    /// device takes only registered ones, or says why the device cannot read
    /// them in place.
    fn register_source(
        &self,
        src: &TensorDyn,
        chroma: Option<&TensorDyn>,
    ) -> Result<std::result::Result<(), String>> {
        let Some(bm) = &self.buffer_manager else {
            return Ok(Ok(()));
        };
        let chroma_fd = chroma.map(TensorDyn::dmabuf).transpose()?;
        if self.layout == Layout::Split {
            let shared = match chroma_fd {
                Some(fd) => same_dmabuf(src.dmabuf()?, fd)?,
                None => true,
            };
            if shared {
                return Ok(Err(
                    "the device reads luma and chroma only from separate DMA-BUFs, \
                     and the source has both in one"
                        .into(),
                ));
            }
        }
        for fd in std::iter::once(src.dmabuf()?).chain(chroma_fd) {
            let heap = buffer_manager::exporter(fd);
            if heap.as_deref() != Some(CONTIGUOUS_HEAP) {
                return Ok(Err(format!(
                    "the device reads in place only DMA-BUFs from the {CONTIGUOUS_HEAP} heap, \
                     and the source's is from {}",
                    heap.as_deref().unwrap_or("an unknown exporter")
                )));
            }
            if let Err(e) = bm.register(fd) {
                return Ok(Err(format!(
                    "the buffer manager does not register the source: {e}"
                )));
            }
        }
        Ok(Ok(()))
    }

    /// The planes to import `src` from, or why the device cannot read it in
    /// place.
    fn source_imports(
        &self,
        src: &TensorDyn,
        chroma: Option<&TensorDyn>,
        stride: usize,
        origin: (usize, usize),
    ) -> Result<std::result::Result<Vec<ImportPlane>, String>> {
        if src.memory() != TensorMemory::DmaBuf {
            return Ok(Err(format!("the source is in {:?} memory", src.memory())));
        }
        let format = self.config.input_format;
        let stream = self
            .stream
            .as_ref()
            .expect("source_imports runs while streaming");
        let base = src.plane_offset().unwrap_or(0);
        let luma_fd = src.dmabuf()?;
        let luma_length = dmabuf_size(luma_fd)?;
        let (chroma_stride, chroma_base, chroma_length, same_buffer) = match chroma {
            Some(c) => {
                let fd = c.dmabuf()?;
                (
                    c.effective_row_stride().unwrap_or(stride),
                    c.plane_offset().unwrap_or(0),
                    dmabuf_size(fd)?,
                    same_dmabuf(luma_fd, fd)?,
                )
            }
            None => {
                let planes = format
                    .plane_table(src.width().unwrap_or(0), src.height().unwrap_or(0), stride)
                    .ok_or_else(|| {
                        CodecError::InvalidInput(format!("no plane layout for {format}"))
                    })?;
                let offset = planes.get(1).map_or(0, |p| p.offset as usize);
                (stride, base + offset, luma_length, true)
            }
        };
        let planes = source_planes(
            self.layout,
            format,
            [stride, chroma_stride],
            base,
            chroma_base,
            origin,
            self.config.height as usize,
        );
        Ok(import_planes(
            self.layout,
            self.device.multiplanar(),
            &stream.format,
            &planes,
            [stride, chroma_stride],
            [luma_length, chroma_length],
            (usize::from(chroma.is_some()), same_buffer),
        ))
    }

    /// Copies the picture at `origin` of `src` into the staging buffers, in
    /// the device's layout.
    fn copy_to_staging(
        &mut self,
        src: &TensorDyn,
        origin: (usize, usize),
        stride: usize,
    ) -> Result<()> {
        let layout = self.layout;
        let stream = self
            .stream
            .as_mut()
            .expect("copy_to_staging runs while streaming");
        if stream.staging.is_empty() {
            let (planes, len) = stream.format.buffer_planes(layout);
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
            let mut buffers = try_vec_with_capacity(planes.len())?;
            match &self.buffer_manager {
                Some(bm) if layout == Layout::Split => {
                    for &(_, size) in &planes {
                        let fd = bm.allocate_contiguous(size)?;
                        try_push(
                            &mut buffers,
                            TensorDyn::from(Tensor::<u8>::from_fd(fd, &[size], None)?),
                        )?;
                    }
                }
                Some(bm) => {
                    let fd = bm.allocate_contiguous(len)?;
                    try_push(
                        &mut buffers,
                        TensorDyn::from(Tensor::<u8>::from_fd(fd, &[len], None)?),
                    )?;
                }
                None => try_push(
                    &mut buffers,
                    TensorDyn::new(&[len], DType::U8, Some(TensorMemory::DmaBuf), None)?,
                )?,
            }
            if buffers.iter().any(|b| b.memory() != TensorMemory::DmaBuf) {
                return Err(CodecError::NoDevice(
                    "no DMA-BUF allocator for a staging buffer".into(),
                ));
            }
            stream.staging = buffers;
        }
        let stream = self.stream.as_ref().expect("allocated above");
        let mut maps = stream
            .staging
            .iter()
            .map(|b| b.map_bytes(CpuAccess::Write))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut dst: Vec<&mut [u8]> = maps.iter_mut().map(|m| &mut m[..]).collect();
        self.copy_into(src, origin, stride, &mut dst)
    }

    /// Copies the picture at `origin` of `src` into the device's OUTPUT
    /// buffer `index`. Returns the bytes used in each V4L2 plane.
    fn copy_to_device(
        &self,
        src: &TensorDyn,
        origin: (usize, usize),
        stride: usize,
        index: u32,
    ) -> Result<Vec<u32>> {
        let stream = self
            .stream
            .as_ref()
            .expect("copy_to_device runs while streaming");
        let maps = &stream.output_maps[index as usize];
        let mut dst: Vec<&mut [u8]> = maps
            .iter()
            // SAFETY: the buffer is not queued, so the device is not reading
            // it, and each slice is one whole mapping.
            .map(|m| unsafe { std::slice::from_raw_parts_mut(m.as_ptr(), m.len()) })
            .collect();
        self.copy_into(src, origin, stride, &mut dst)?;
        Ok(maps.iter().map(|m| m.len() as u32).collect())
    }

    /// Copies the picture at `origin` of `src` into `dst`, in the device's
    /// layout, repeating the last row of each plane down to the format's
    /// height. `dst` is one buffer that holds a whole picture, or one buffer
    /// per V4L2 plane.
    fn copy_into(
        &self,
        src: &TensorDyn,
        origin: (usize, usize),
        stride: usize,
        dst: &mut [&mut [u8]],
    ) -> Result<()> {
        let format = self.config.input_format;
        let size = (self.config.width as usize, self.config.height as usize);
        let stream = self
            .stream
            .as_ref()
            .expect("copy_into runs while streaming");
        let mut to = stream.format.picture_planes(self.layout);
        if dst.len() > 1 {
            to[1].offset = 0;
        }
        copy::copy_source_planes(format, size, src, origin, stride, dst, &to)?;
        let shapes = copy::plane_shapes(format, size.0, size.1)
            .ok_or(CodecError::UnsupportedFormat(format))?;
        let last = dst.len().saturating_sub(1);
        for (i, (&plane, &shape)) in to.iter().zip(&shapes).enumerate() {
            let rows = if i == 0 {
                stream.format.rows
            } else {
                stream.format.rows.div_ceil(2)
            };
            copy::repeat_last_row(&mut *dst[last.min(i)], plane, shape, rows)
                .map_err(CodecError::InvalidInput)?;
        }
        Ok(())
    }

    /// Logs a source copied into the device's layout: at info the first time
    /// for its shape, at debug afterwards.
    fn note_copy(&mut self, src: &TensorDyn, cropped: bool, reason: &str) {
        let size = (src.width().unwrap_or(0), src.height().unwrap_or(0));
        let stride = src.effective_row_stride().unwrap_or(0);
        let memory = format!("{:?}", src.memory());
        let shape = (self.config.input_format, size, stride, memory, cropped);
        if self.copied.len() >= LOGGED_SHAPES && !self.copied.contains(&shape) {
            self.copied.clear();
        }
        let level = if self.copied.insert(shape) {
            log::Level::Info
        } else {
            log::Level::Debug
        };
        log::log!(
            level,
            "{}: copying {} {}x{} sources ({stride}-byte rows, {:?} memory{}) into the device's layout: {reason}",
            self.path,
            self.config.input_format,
            size.0,
            size.1,
            src.memory(),
            if cropped { ", cropped" } else { "" },
        );
    }

    /// Allocates a source the device reads in place.
    fn source_tensor(&self) -> Result<TensorDyn> {
        let format = match &self.stream {
            Some(stream) => stream.format.clone(),
            None => self.set_output_format(None)?,
        };
        let pixel_format = self.config.input_format;
        let (w, h) = (self.config.width as usize, self.config.height as usize);
        let allocate = |len: usize| -> Result<std::os::fd::OwnedFd> {
            if let Some(bm) = &self.buffer_manager {
                return Ok(bm.allocate_contiguous(len)?);
            }
            let t = TensorDyn::new(&[len], DType::U8, Some(TensorMemory::DmaBuf), None)?;
            if t.memory() != TensorMemory::DmaBuf {
                return Err(CodecError::NoDevice("no DMA-BUF allocator".into()));
            }
            Ok(t.clone_fd()?)
        };
        let (planes, len) = format.buffer_planes(self.layout);
        let mut t = match self.layout {
            Layout::Packed => {
                let fd = allocate(len)?;
                let mut t = Tensor::<u8>::from_fd(fd, &[h, w, pixel_format.channels()], None)?;
                t.set_format(pixel_format)?;
                t
            }
            Layout::Contiguous | Layout::Split => {
                let (luma_fd, chroma_fd, chroma_offset) = if self.layout == Layout::Split {
                    (allocate(planes[0].1)?, allocate(planes[1].1)?, 0)
                } else {
                    let fd = allocate(len)?;
                    let chroma = fd.try_clone()?;
                    (fd, chroma, format.strides[0] * format.rows)
                };
                let luma = Tensor::<u8>::from_fd(luma_fd, &[h, w], None)?;
                let mut chroma = Tensor::<u8>::from_fd(chroma_fd, &[h.div_ceil(2), w], None)?;
                chroma.set_row_stride_unchecked(format.strides[1]);
                chroma.set_plane_offset(chroma_offset);
                Tensor::from_planes(luma, chroma, pixel_format)?
            }
        };
        t.set_row_stride(format.strides[0])?;
        Ok(TensorDyn::from(t))
    }

    /// Dequeues every finished bitstream buffer. Returns whether the drain
    /// has ended: a buffer carried `V4L2_BUF_FLAG_LAST`, or the queue reports
    /// end of stream (`EPIPE`), after which nothing more is dequeued until
    /// the encoder restarts.
    fn collect(&mut self) -> Result<bool> {
        loop {
            let stream = self.stream.as_ref().expect("collect runs while streaming");
            let done = match stream.m2m.capture().dequeue() {
                Ok(Some(done)) => done,
                Ok(None) => return Ok(false),
                Err(e) if e.kind() == edgefirst_v4l2::ErrorKind::EndOfStream => return Ok(true),
                Err(e) => return Err(device_error(e)),
            };
            let last = done.flags.is_last();
            let usage = done.planes().first().copied().unwrap_or_default();
            let start = usage.data_offset as usize;
            let end = usage.bytesused as usize;
            let map = &stream.capture_maps[done.index as usize];
            let bytes = if done.flags.is_error() || end <= start || end > map.len() {
                if done.flags.is_error() {
                    log::warn!(
                        "{}: CAPTURE buffer {} has the error flag",
                        self.path,
                        done.index
                    );
                }
                Ok(Vec::new())
            } else {
                // SAFETY: the buffer is dequeued, so the device is not writing it,
                // and `start..end` is inside the mapping.
                try_to_vec(unsafe {
                    std::slice::from_raw_parts(map.as_ptr().add(start), end - start)
                })
            };
            stream
                .m2m
                .capture()
                .enqueue(done.index, &[Plane::mmap()], None)
                .map_err(device_error)?;
            let mut bytes = bytes?;
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/407
            if self.device.quirks.full_empty_last_buffer {
                let seq = done.timestamp.as_micros();
                if done.flags.is_error() {
                    self.in_flight.retain(|&(s, _)| u128::from(s) != seq);
                } else if last && !self.in_flight.iter().any(|&(s, _)| u128::from(s) == seq) {
                    bytes.clear();
                }
            }
            if !bytes.is_empty() {
                self.accept(bytes, done.flags.is_keyframe(), done.timestamp)?;
            }
            if last {
                return Ok(true);
            }
        }
    }

    /// Queues an access unit, or holds a header-only buffer for the next
    /// one.
    fn accept(&mut self, bytes: Vec<u8>, keyframe_flag: bool, timestamp: Duration) -> Result<()> {
        if !self.is_h264() {
            let pts = self.take_pts(timestamp.as_micros() as u64);
            self.pending.push_back(EncodedFrame {
                keyframe: true,
                data: bytes,
                pts,
            });
            return Ok(());
        }
        let au = AccessUnit::parse(&bytes);
        if au.ends_previous() {
            match self.pending.back_mut() {
                Some(previous) => try_extend_from_slice(&mut previous.data, &bytes)?,
                None => log::debug!(
                    "{}: dropped {} bytes ending an access unit already returned",
                    self.path,
                    bytes.len()
                ),
            }
            return Ok(());
        }
        if !au.has_picture {
            // Parameter sets, SEI and delimiters precede a picture.
            try_extend_from_slice(&mut self.headers, &bytes)?;
            return Ok(());
        }
        let pts = self.take_pts(timestamp.as_micros() as u64);
        let mut data = std::mem::take(&mut self.headers);
        let au = if data.is_empty() {
            data = bytes;
            au
        } else {
            try_extend_from_slice(&mut data, &bytes)?;
            AccessUnit::parse(&data)
        };
        if au.parameter_sets {
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/405
            if self.device.quirks.zero_vui_timing {
                let (num_units_in_tick, time_scale) = vui_timing(self.config.frame_rate);
                if let Some(repaired) =
                    h264_syntax::repair_vui_timing(&data, num_units_in_tick, time_scale)?
                {
                    data = repaired;
                }
            }
            self.parameter_sets = h264::parameter_sets(&data)?;
            if self.is_h264() {
                self.check_picture_size()?;
            }
        } else if au.idr
            && self.config.repeat_headers
            && !self.parameter_sets.is_empty()
            && !edgefirst_tensor::known_issue::workaround_off(331)
        {
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/331
            // Prepend the parameter sets to an IDR that came without them.
            let mut with_headers =
                try_vec_with_capacity(self.parameter_sets.len().saturating_add(data.len()))?;
            try_extend_from_slice(&mut with_headers, &self.parameter_sets)?;
            try_extend_from_slice(&mut with_headers, &data)?;
            data = with_headers;
        }
        self.pending.push_back(EncodedFrame {
            keyframe: keyframe_flag || au.idr,
            data,
            pts,
        });
        Ok(())
    }

    /// Checks that each SPS in `parameter_sets` crops to the configured
    /// picture size.
    fn check_picture_size(&self) -> Result<()> {
        let want = (self.config.width as usize, self.config.height as usize);
        match h264_syntax::other_visible_size(&self.parameter_sets, want) {
            Some((w, h)) => Err(CodecError::InvalidConfig(format!(
                "{} encodes {w}x{h}, not {}x{}",
                self.path, want.0, want.1
            ))),
            None => Ok(()),
        }
    }

    /// The PTS of the source tagged `seq`, dropping older tags whose access
    /// units the device skipped.
    fn take_pts(&mut self, seq: u64) -> u64 {
        while let Some(&(s, pts)) = self.in_flight.front() {
            self.in_flight.pop_front();
            if s == seq {
                return pts;
            }
            if s > seq {
                self.in_flight.push_front((s, pts));
                break;
            }
            log::debug!("{}: no access unit for source {s}", self.path);
        }
        log::warn!("{}: access unit with unknown timestamp {seq}", self.path);
        0
    }

    /// Waits until the device has returned the access unit of every source
    /// it has read, adding them to `pending`.
    fn drain(&mut self) -> Result<()> {
        if self.can_stop {
            encoder_cmd(&self.device.dev, uapi::V4L2_ENC_CMD_STOP)?;
            let deadline = Instant::now() + DRAIN_TIMEOUT;
            loop {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    self.reset();
                    return Err(CodecError::Timeout(format!(
                        "{} did not finish draining within {DRAIN_TIMEOUT:?}",
                        self.path
                    )));
                }
                if self.wait_capture(left)? {
                    break;
                }
            }
        } else {
            // Without ENCODER_CMD, wait for the access units of every source
            // the device has read.
            while !self.in_flight.is_empty() {
                if !self.wait_capture(OUTPUT_GRACE)? {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Waits up to `timeout` for a bitstream buffer and collects it.
    fn wait_capture(&mut self, timeout: Duration) -> Result<bool> {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(false);
            }
            let stream = self
                .stream
                .as_ref()
                .expect("wait_capture runs while streaming");
            let ready = stream.m2m.wait(Some(left)).map_err(device_error)?;
            if ready.capture {
                return self.collect();
            }
            if ready.is_empty() {
                return Ok(false);
            }
            // Nothing else is in flight; drop stray OUTPUT completions.
            while stream
                .m2m
                .output()
                .dequeue()
                .map_err(device_error)?
                .is_some()
            {}
        }
    }
}

impl EncoderBackend for V4l2Encoder {
    fn encode(&mut self, src: &TensorDyn, opts: &FrameOptions) -> Result<Option<EncodedFrame>> {
        let origin = self.check_source(src, opts)?;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/375
        if opts.keyframe && self.stream.is_some() && self.device.quirks.ignores_force_key_frame {
            log::debug!("{}: restarting the stream for a key frame", self.path);
            self.drain()?;
            self.reset();
        }
        if let Err(e) = self.submit(src, origin, opts) {
            if matches!(e, CodecError::Timeout(_) | CodecError::Device { .. }) {
                self.reset();
            }
            return Err(e);
        }
        if self.pending.is_empty() && self.stream.is_some() {
            self.wait_capture(OUTPUT_GRACE)?;
        }
        Ok(self.pending.pop_front())
    }

    fn flush(&mut self) -> Result<Vec<EncodedFrame>> {
        if self.stream.is_none() {
            return Ok(self.pending.drain(..).collect());
        }
        self.drain()?;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/329
        #[cfg(feature = "known-issues")]
        if self.can_stop && edgefirst_tensor::known_issue::workaround_off(329) {
            log::debug!("{}: resuming with V4L2_ENC_CMD_START", self.path);
            encoder_cmd(&self.device.dev, uapi::V4L2_ENC_CMD_START)?;
            self.in_flight.clear();
            return Ok(self.pending.drain(..).collect());
        }
        // The next frame sets up a new stream, which opens with an IDR and its
        // parameter sets.
        self.reset();
        Ok(self.pending.drain(..).collect())
    }

    fn device(&self) -> String {
        self.path.clone()
    }

    fn info(&self) -> EncoderInfo {
        EncoderInfo {
            engine: Engine::V4l2,
            device: self.path.clone(),
            hardware: true,
            transfer: self.transfer,
            profile: self.coding.0,
            level: self.coding.1,
        }
    }

    fn create_source(&self) -> Result<TensorDyn> {
        self.source_tensor()
    }
}

impl Drop for V4l2Encoder {
    fn drop(&mut self) {
        self.reset();
    }
}

/// Issues `VIDIOC_ENCODER_CMD` with `cmd`.
fn encoder_cmd(dev: &edgefirst_v4l2::device::Device, cmd: u32) -> Result<()> {
    let mut c = uapi::v4l2_encoder_cmd {
        cmd,
        ..Default::default()
    };
    // SAFETY: `c` is a valid v4l2_encoder_cmd for the duration of the call.
    unsafe { edgefirst_v4l2::ioctl::vidioc_encoder_cmd(dev.as_fd().as_raw_fd(), &mut c) }
        .map(|_| ())
        .map_err(|errno| CodecError::Device {
            op: "VIDIOC_ENCODER_CMD".into(),
            source: std::io::Error::from_raw_os_error(errno as i32),
        })
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/333
/// Stops both queues and frees their buffers (`VIDIOC_REQBUFS(0)`).
fn release(m2m: &mut M2m) {
    #[cfg(feature = "known-issues")]
    if edgefirst_tensor::known_issue::workaround_off(333) {
        return;
    }
    if let Err(e) = m2m.capture_mut().free() {
        log::debug!("freeing the CAPTURE queue: {e}");
    }
    if let Err(e) = m2m.output_mut().free() {
        log::debug!("freeing the OUTPUT queue: {e}");
    }
}

/// Size of a DMA-BUF in bytes.
fn dmabuf_size(fd: BorrowedFd<'_>) -> Result<usize> {
    let mut file = std::fs::File::from(fd.try_clone_to_owned()?);
    Ok(file.seek(SeekFrom::End(0))? as usize)
}

/// Brackets the DMA-BUF `fd` with a read-write CPU access
/// (`DMA_BUF_IOCTL_SYNC`), which drops its CPU cache lines.
fn clean_cache(fd: BorrowedFd<'_>) -> Result<()> {
    const DMA_BUF_IOCTL_SYNC: libc::c_ulong = 0x4008_6200;
    const SYNC_RW: u64 = 3;
    const SYNC_END: u64 = 4;
    for flags in [SYNC_RW, SYNC_END | SYNC_RW] {
        // SAFETY: `fd` is an open DMA-BUF and `flags` is a `struct dma_buf_sync`.
        if unsafe { libc::ioctl(fd.as_raw_fd(), DMA_BUF_IOCTL_SYNC as _, &flags) } < 0 {
            return Err(CodecError::Io(std::io::Error::last_os_error()));
        }
    }
    Ok(())
}

/// Whether `a` and `b` refer to the same DMA-BUF.
fn same_dmabuf(a: BorrowedFd<'_>, b: BorrowedFd<'_>) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let stat = |fd: BorrowedFd<'_>| std::fs::File::from(fd.try_clone_to_owned()?).metadata();
    let (a, b) = (stat(a)?, stat(b)?);
    Ok((a.dev(), a.ino()) == (b.dev(), b.ino()))
}

/// Rate control, as `(control, value)`: constant bitrate, regulated per frame
/// and per macroblock.
const RATE_CONTROLS: [(u32, i32); 3] = [
    (
        uapi::V4L2_CID_MPEG_VIDEO_BITRATE_MODE,
        uapi::V4L2_MPEG_VIDEO_BITRATE_MODE_CBR,
    ),
    (uapi::V4L2_CID_MPEG_VIDEO_FRAME_RC_ENABLE, 1),
    (uapi::V4L2_CID_MPEG_VIDEO_MB_RC_ENABLE, 1),
];

/// Every H.264 profile the encoder sets.
const PROFILES: [H264Profile; 4] = [
    H264Profile::Baseline,
    H264Profile::ConstrainedBaseline,
    H264Profile::Main,
    H264Profile::High,
];

/// A profile or level control to set.
#[derive(Debug, PartialEq)]
struct CodingControl {
    id: u32,
    value: i32,
    what: String,
}

/// The first of `candidates` that `set` leaves the profile control holding.
/// `set` sets the control to a menu value and returns the value the control
/// then holds, or `None` when it does not take the value.
fn choose_profile(
    candidates: impl IntoIterator<Item = H264Profile>,
    mut set: impl FnMut(i32) -> Option<i32>,
) -> Option<H264Profile> {
    candidates.into_iter().find(|&p| {
        let value = profile_value(p);
        set(value) == Some(value)
    })
}

/// Whether menu control `info` lists `value`. True for a control that is
/// not a menu or lists no items.
fn menu_offers(info: &ControlInfo, value: i32) -> bool {
    info.control_type != ControlType::Menu
        || info.menu.is_empty()
        || info
            .menu
            .iter()
            .any(|m| i64::from(m.index) == i64::from(value))
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/406
/// The level to set for `cfg` written in `profile`: its level in `profile`
/// (see [`EncoderConfig::level`]), raised to [`level_floor`] for its picture
/// size when `level_floor` is set and that level is below it.
fn coding_level(cfg: &EncoderConfig, profile: H264Profile, level_floor: bool) -> Option<H264Level> {
    let floor = self::level_floor(cfg.width, cfg.height);
    match cfg.level_in(profile) {
        Some(level) if level_floor && level < floor => Some(floor),
        level => level,
    }
}

/// The controls that set `profile` and `level`, for each one given.
fn coding_controls(
    profile: Option<H264Profile>,
    level: Option<H264Level>,
) -> impl Iterator<Item = CodingControl> {
    let profile = profile.map(|profile| CodingControl {
        id: uapi::V4L2_CID_MPEG_VIDEO_H264_PROFILE,
        value: profile_value(profile),
        what: format!("H.264 profile {profile:?}"),
    });
    let level = level.map(|level| CodingControl {
        id: uapi::V4L2_CID_MPEG_VIDEO_H264_LEVEL,
        value: level_value(level),
        what: format!("H.264 level {level:?}"),
    });
    profile.into_iter().chain(level)
}

/// The `V4L2_CID_MPEG_VIDEO_H264_PROFILE` menu value of `profile`.
fn profile_value(profile: H264Profile) -> i32 {
    match profile {
        H264Profile::Baseline => uapi::V4L2_MPEG_VIDEO_H264_PROFILE_BASELINE,
        H264Profile::ConstrainedBaseline => uapi::V4L2_MPEG_VIDEO_H264_PROFILE_CONSTRAINED_BASELINE,
        H264Profile::Main => uapi::V4L2_MPEG_VIDEO_H264_PROFILE_MAIN,
        H264Profile::High => uapi::V4L2_MPEG_VIDEO_H264_PROFILE_HIGH,
    }
}

/// The `V4L2_CID_MPEG_VIDEO_H264_LEVEL` menu value of `level`.
fn level_value(level: H264Level) -> i32 {
    use H264Level as L;
    match level {
        L::L1_0 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_1_0,
        L::L1b => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_1B,
        L::L1_1 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_1_1,
        L::L1_2 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_1_2,
        L::L1_3 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_1_3,
        L::L2_0 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_2_0,
        L::L2_1 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_2_1,
        L::L2_2 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_2_2,
        L::L3_0 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_3_0,
        L::L3_1 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_3_1,
        L::L3_2 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_3_2,
        L::L4_0 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_4_0,
        L::L4_1 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_4_1,
        L::L4_2 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_4_2,
        L::L5_0 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_5_0,
        L::L5_1 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_5_1,
        L::L5_2 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_5_2,
        L::L6_0 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_6_0,
        L::L6_1 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_6_1,
        L::L6_2 => uapi::V4L2_MPEG_VIDEO_H264_LEVEL_6_2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_below_the_floor_is_raised_to_it() {
        use H264Level as L;
        let mut cfg = EncoderConfig::h264(1920, 1080, PixelFormat::Nv12, 30.0);
        for (asked, floored, want) in [
            (Some(L::L4_0), true, Some(L::L4_1)),
            (None, true, Some(L::L4_1)),
            (Some(L::L4_2), true, Some(L::L4_2)),
            (Some(L::L4_0), false, Some(L::L4_0)),
            (None, false, Some(L::L4_0)),
        ] {
            cfg.level = asked;
            assert_eq!(
                coding_level(&cfg, H264Profile::High, floored),
                want,
                "{asked:?}, floor {floored}"
            );
        }
    }

    #[test]
    fn the_level_floor_follows_the_macroblock_count() {
        use H264Level as L;
        for (w, h, level) in [
            (176, 144, L::L1_3),
            (352, 288, L::L1_3),
            (352, 480, L::L2_1),
            (352, 496, L::L3_0),
            (720, 480, L::L3_0),
            (720, 576, L::L3_1),
            (1280, 720, L::L3_1),
            (1280, 1024, L::L3_2),
            (1600, 900, L::L4_1),
            (1920, 1080, L::L4_1),
            (1920, 1104, L::L4_2),
            (2048, 1088, L::L4_2),
            (2560, 1440, L::L5_0),
            (2560, 2048, L::L5_1),
            (3840, 2160, L::L5_1),
            (3840, 2192, L::L5_2),
            (4096, 2160, L::L5_2),
        ] {
            assert_eq!(level_floor(w, h), level, "{w}x{h}");
        }
    }

    #[test]
    fn the_vui_timing_counts_two_ticks_a_frame() {
        assert_eq!(vui_timing(30.0), (1000, 60_000));
        assert_eq!(vui_timing(29.97), (1000, 59_940));
        assert_eq!(vui_timing(0.0), (1000, 1));
    }

    #[test]
    fn the_coded_buffer_holds_a_whole_picture() {
        assert_eq!(coded_buffer_size(1920, 1080), 3_112_960);
        assert_eq!(coded_buffer_size(640, 480), 462_848);
        assert_eq!(coded_buffer_size(16, 16), MIN_CODED_BUFFER);
        assert_eq!(coded_buffer_size(u32::MAX, u32::MAX), u32::MAX);
    }

    #[test]
    fn nv12_prefers_the_two_plane_layout() {
        assert_eq!(
            input_candidates(PixelFormat::Nv12),
            vec![
                (uapi::V4L2_PIX_FMT_NV12M, Layout::Split),
                (uapi::V4L2_PIX_FMT_NV12, Layout::Contiguous)
            ]
        );
        assert_eq!(
            input_candidates(PixelFormat::Yuyv),
            vec![(uapi::V4L2_PIX_FMT_YUYV, Layout::Packed)]
        );
        assert!(input_candidates(PixelFormat::PlanarRgb).is_empty());
        assert!(input_candidates(PixelFormat::Nv16).is_empty());
        assert!(input_candidates(PixelFormat::Mm21).is_empty());
    }

    #[test]
    fn whole_nv12_frame_planes() {
        // 1920x1080 NV12 with a 2048-byte stride at offset 4096; chroma right
        // after the luma rows.
        let base = 4096;
        let chroma = base + 2048 * 1080;
        let p = source_planes(
            Layout::Split,
            PixelFormat::Nv12,
            [2048, 2048],
            base,
            chroma,
            (0, 0),
            1080,
        );
        assert_eq!(
            p,
            vec![
                SourcePlane {
                    offset: base,
                    rows: 1080
                },
                SourcePlane {
                    offset: chroma,
                    rows: 540
                }
            ]
        );
    }

    #[test]
    fn cropped_nv12_planes_move_by_row_and_column() {
        let stride = 1920;
        let chroma = stride * 1080;
        let p = source_planes(
            Layout::Split,
            PixelFormat::Nv12,
            [stride, stride],
            0,
            chroma,
            (64, 32),
            720,
        );
        assert_eq!(p[0].offset, 32 * stride + 64);
        assert_eq!(p[1].offset, chroma + 16 * stride + 64);
        assert_eq!((p[0].rows, p[1].rows), (720, 360));
    }

    #[test]
    fn cropped_packed_planes_use_bytes_per_pixel() {
        let p = source_planes(
            Layout::Packed,
            PixelFormat::Yuyv,
            [2560, 2560],
            0,
            0,
            (10, 3),
            480,
        );
        assert_eq!(
            p,
            vec![SourcePlane {
                offset: 3 * 2560 + 20,
                rows: 480
            }]
        );
    }

    #[test]
    fn menu_values_follow_the_kernel_enums() {
        assert_eq!(profile_value(H264Profile::High), 4);
        assert_eq!(profile_value(H264Profile::ConstrainedBaseline), 1);
        assert_eq!(level_value(H264Level::L1_0), 0);
        assert_eq!(level_value(H264Level::L1b), 1);
        assert_eq!(level_value(H264Level::L4_0), 11);
        assert_eq!(level_value(H264Level::L6_2), 19);
    }

    #[test]
    fn coding_controls_set_only_the_values_given() {
        let summary = |profile, level| -> Vec<(u32, i32)> {
            coding_controls(profile, level)
                .map(|c| (c.id, c.value))
                .collect()
        };
        let profile = uapi::V4L2_CID_MPEG_VIDEO_H264_PROFILE;
        let level = uapi::V4L2_CID_MPEG_VIDEO_H264_LEVEL;
        assert_eq!(
            summary(Some(H264Profile::Main), Some(H264Level::L4_0)),
            [(profile, 2), (level, 11)]
        );
        assert_eq!(summary(None, Some(H264Level::L3_0)), [(level, 8)]);
        assert_eq!(summary(Some(H264Profile::High), None), [(profile, 4)]);
        assert!(summary(None, None).is_empty());
    }

    /// The profile [`choose_profile`] picks from `candidates` with a profile
    /// control that takes the values in `menu` and holds `clamp(value)` once
    /// set, and the values it set, in order.
    fn walk(
        candidates: impl IntoIterator<Item = H264Profile>,
        menu: &[i32],
        clamp: impl Fn(i32) -> i32,
    ) -> (Option<H264Profile>, Vec<i32>) {
        let mut tried = Vec::new();
        let chosen = choose_profile(candidates, |value| {
            tried.push(value);
            menu.contains(&value).then(|| clamp(value))
        });
        (chosen, tried)
    }

    #[test]
    fn the_first_profile_the_control_holds_is_chosen() {
        use H264Profile::{Baseline, ConstrainedBaseline, High, Main};
        let (cb, b, m, h) = (1, 0, 2, 4);
        let same = |v| v;
        assert_eq!(
            walk(High.candidates(), &[b, cb, m, h], same),
            (Some(High), vec![h])
        );
        assert_eq!(
            walk(High.candidates(), &[b, cb, m], same),
            (Some(Main), vec![h, m])
        );
        assert_eq!(
            walk(Main.candidates(), &[b, cb], same),
            (Some(Baseline), vec![m, b])
        );
        assert_eq!(
            walk(ConstrainedBaseline.candidates(), &[h], same),
            (Some(High), vec![cb, b, m, h])
        );
        assert_eq!(
            walk(High.candidates(), &[b, cb, m, h], |v| v.min(m)),
            (Some(Main), vec![h, m])
        );
        assert_eq!(
            walk(High.candidates(), &[b, cb, m, h], |_| 9),
            (None, vec![h, m, b, cb])
        );
        assert_eq!(walk([High], &[b, m], same), (None, vec![h]));
    }

    #[test]
    fn a_menu_offers_only_the_items_it_lists() {
        use edgefirst_v4l2::controls::{ControlFlags, MenuItem};
        let item = |index| MenuItem {
            index,
            name: Some(String::new()),
            value: None,
        };
        let mut info = ControlInfo {
            id: uapi::V4L2_CID_MPEG_VIDEO_H264_PROFILE,
            name: "H264 Profile".into(),
            control_type: ControlType::Menu,
            minimum: 0,
            maximum: 4,
            step: 1,
            default_value: 0,
            flags: ControlFlags::default(),
            elem_size: 4,
            elems: 1,
            dims: Vec::new(),
            menu: [0, 2, 4].map(item).into(),
        };
        assert!(menu_offers(&info, 0) && menu_offers(&info, 2) && menu_offers(&info, 4));
        assert!(!menu_offers(&info, 1) && !menu_offers(&info, 3));
        info.menu.clear();
        assert!(menu_offers(&info, 1));
        info.control_type = ControlType::Integer;
        info.menu = [0].map(item).into();
        assert!(menu_offers(&info, 3));
    }

    #[test]
    fn every_profile_and_level_has_its_own_control_value() {
        let profiles: HashSet<i32> = PROFILES.into_iter().map(profile_value).collect();
        assert_eq!(profiles.len(), PROFILES.len());
        let levels: HashSet<i32> = H264Level::ALL.into_iter().map(level_value).collect();
        assert_eq!(levels.len(), H264Level::ALL.len());
    }

    /// The one-plane layout of a device that pads 1080 rows to 1088.
    fn padded_1080p() -> OutputFormat {
        OutputFormat {
            strides: [1920, 1920],
            rows: 1088,
            sizes: vec![1920 * 1632],
        }
    }

    fn nv12_planes(stride: usize, chroma: usize, origin: (usize, usize)) -> Vec<SourcePlane> {
        source_planes(
            Layout::Contiguous,
            PixelFormat::Nv12,
            [stride, stride],
            0,
            chroma,
            origin,
            1080,
        )
    }

    #[test]
    fn a_tight_nv12_image_is_copied_where_the_device_pads_its_rows() {
        let planes = nv12_planes(1920, 1920 * 1080, (0, 0));
        let len = 1920 * 1620;
        let err = import_planes(
            Layout::Contiguous,
            true,
            &padded_1080p(),
            &planes,
            [1920, 1920],
            [len, len],
            (0, true),
        )
        .unwrap_err();
        assert!(err.contains("chroma 2088960 bytes after"), "{err}");
    }

    #[test]
    fn an_image_in_the_devices_layout_is_imported() {
        let planes = nv12_planes(1920, 1920 * 1088, (0, 0));
        let len = 1920 * 1632;
        let imports = import_planes(
            Layout::Contiguous,
            true,
            &padded_1080p(),
            &planes,
            [1920, 1920],
            [len, len],
            (1, true),
        )
        .unwrap();
        assert_eq!(
            imports,
            vec![ImportPlane {
                buffer: 0,
                offset: 0,
                end: 1920 * 1088 + 1920 * 540,
            }]
        );
    }

    #[test]
    fn a_stride_or_buffer_the_device_does_not_take_is_copied() {
        let device = padded_1080p();
        let planes = nv12_planes(2048, 2048 * 1088, (0, 0));
        let err = import_planes(
            Layout::Contiguous,
            true,
            &device,
            &planes,
            [2048, 2048],
            [1 << 22, 1 << 22],
            (0, true),
        )
        .unwrap_err();
        assert!(err.contains("2048 apart"), "{err}");

        let planes = nv12_planes(1920, 1920 * 1088, (0, 0));
        let err = import_planes(
            Layout::Contiguous,
            true,
            &device,
            &planes,
            [1920, 1920],
            [1920 * 1088, 1920 * 1088],
            (1, false),
        )
        .unwrap_err();
        assert!(err.contains("another"), "{err}");
    }

    #[test]
    fn a_crop_is_imported_in_two_planes() {
        // 1280x720 from a 1920x1080 source, on a device that takes the
        // source's stride.
        let device = OutputFormat {
            strides: [1920, 1920],
            rows: 720,
            sizes: vec![1920 * 720, 1920 * 360],
        };
        let chroma = 1920 * 1080;
        let planes = source_planes(
            Layout::Split,
            PixelFormat::Nv12,
            [1920, 1920],
            0,
            chroma,
            (320, 180),
            720,
        );
        let len = 1920 * 1620;
        let imports = import_planes(
            Layout::Split,
            true,
            &device,
            &planes,
            [1920, 1920],
            [len, len],
            (0, true),
        )
        .unwrap();
        assert_eq!(imports[0].offset, 180 * 1920 + 320);
        assert_eq!(imports[1].offset, chroma + 90 * 1920 + 320);
        assert_eq!(imports[1].buffer, 0);
        assert!(import_planes(
            Layout::Contiguous,
            true,
            &device,
            &planes,
            [1920, 1920],
            [len, len],
            (0, true),
        )
        .is_err());
    }

    #[test]
    fn staging_buffers_follow_the_device_layout() {
        let f = padded_1080p();
        assert_eq!(
            f.buffer_planes(Layout::Contiguous),
            (vec![(0, 1920 * 1632)], 1920 * 1632)
        );
        assert_eq!(f.picture_planes(Layout::Contiguous)[1].offset, 1920 * 1088);
        let split = OutputFormat {
            strides: [672, 672],
            rows: 480,
            sizes: vec![672 * 480, 672 * 240],
        };
        // The chroma plane starts on the next 4 KiB boundary.
        let (planes, len) = split.buffer_planes(Layout::Split);
        assert_eq!(planes, vec![(0, 672 * 480), (323_584, 672 * 240)]);
        assert_eq!(len, 323_584 + 672 * 240);
        assert_eq!(split.picture_planes(Layout::Split)[1].offset, 323_584);
    }
}
