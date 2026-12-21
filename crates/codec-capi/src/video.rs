// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Video encoding and decoding: tensors in, access units out, and back.
//!
//! Both directions push work in and pull results out. An encoder takes
//! source frames and queues finished access units, which the caller pulls
//! with [`ef_video_encoder_next_packet`]; a decoder takes access units and
//! queues decoded frames and format changes, pulled with
//! [`ef_video_decoder_next_event`]. Each object is used from one thread at a
//! time.

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, CStr, CString};

use edgefirst_codec::video::{
    Bitrate, DecodeEvent, DecodedFrame, DecoderConfig, EncodedFrame, EncoderConfig, FrameOptions,
    H264Level, H264Profile, OutputMemory, OutputPool, StreamInfo, VideoDecoder, VideoEncoder,
};
use edgefirst_tensor::alloc::try_vec_with_capacity;
use edgefirst_tensor::{PixelFormat, Region, TensorDyn};
use edgefirst_tensor_ffi::EfTensor;

use crate::engine::{codec_arg, engine_arg, engine_code, transfer_code};
use crate::error::{
    echo, fail, fail_alloc, fail_tensor, guard, guard_const_ptr, guard_new, guard_ptr, guard_value,
    guard_void, invalid, try_cstring,
};

/// Encode the frame as a key frame (an IDR picture); a flag of
/// [`ef_video_encoder_encode`].
pub const EF_VIDEO_ENCODE_KEYFRAME: u32 = 1;

/// A rectangle of an image, in pixels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EfCodecRegion {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

impl From<Region> for EfCodecRegion {
    fn from(r: Region) -> Self {
        let c = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        Self {
            x: c(r.x),
            y: c(r.y),
            width: c(r.width),
            height: c(r.height),
        }
    }
}

/// H.264 profile of an encoder.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EfH264Profile {
    /// High where the device offers it, else the device default.
    Auto = 0,
    /// Baseline.
    Baseline = 1,
    /// Constrained Baseline.
    ConstrainedBaseline = 2,
    /// Main.
    Main = 3,
    /// High.
    High = 4,
}

/// What [`ef_video_decoder_next_event`] returned.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EfVideoEvent {
    /// Nothing is ready: decode more, or flush.
    None = 0,
    /// A decoded frame, in presentation order.
    Frame = 1,
    /// The stream's size or format changed, or became known; read it with
    /// [`ef_video_decoder_stream_info`]. Frames after this have the new
    /// format; frames already returned keep their memory.
    Reconfigured = 2,
}

/// Whose memory a decoder writes its pictures to.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EfVideoMemory {
    /// The pool's tensors, which the device imports, or which each picture
    /// is copied into.
    Imported = 0,
    /// The device's own buffers, exported as DMA-BUFs, when it does not
    /// import the pool's. CPU reads of these may be uncached and slow.
    Exported = 1,
}

/// A pixel format argument, or `EINVAL` recorded as the last error.
///
/// # Safety
/// `format` must be `NULL` or a NUL-terminated string.
unsafe fn format_arg(format: *const c_char) -> Result<PixelFormat, c_int> {
    if format.is_null() {
        return Err(invalid("the pixel format is NULL"));
    }
    let Ok(s) = unsafe { CStr::from_ptr(format) }.to_str() else {
        return Err(invalid("the pixel format is not UTF-8"));
    };
    PixelFormat::from_str_code(s)
        .ok_or_else(|| invalid(&format!("{:?} is not a pixel format", echo(s))))
}

#[cfg(test)]
thread_local! {
    /// The number of upcoming queue reservations on this thread to refuse.
    static REFUSE_RESERVATIONS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Reserves room in `items` for `extra` more results, or returns the bytes
/// the grown queue needs.
fn grow<T>(items: &mut VecDeque<T>, extra: usize) -> Result<(), usize> {
    let bytes = items
        .len()
        .saturating_add(extra)
        .saturating_mul(std::mem::size_of::<T>());
    #[cfg(test)]
    if REFUSE_RESERVATIONS.with(|r| r.replace(r.get().saturating_sub(1))) > 0 {
        return Err(bytes);
    }
    items.try_reserve(extra).map_err(|_| bytes)
}

/// Results a codec produced that the caller has not pulled yet, in order:
/// `items`, then `pending`.
struct Queue<T> {
    items: VecDeque<T>,
    /// A batch `items` had no room for.
    pending: Option<Vec<T>>,
}

impl<T> Queue<T> {
    const fn new() -> Self {
        Self {
            items: VecDeque::new(),
            pending: None,
        }
    }

    /// Appends `batch` to an empty `items` in whichever of the two
    /// allocations is larger.
    fn adopt(&mut self, batch: Vec<T>) {
        if batch.capacity() > self.items.capacity() {
            self.items = VecDeque::from(batch);
        } else {
            self.items.extend(batch);
        }
    }

    /// Appends `batch`, or parks it in `pending` when `items` cannot grow.
    /// `pending` must be empty.
    fn push(&mut self, batch: Vec<T>) {
        if batch.is_empty() {
            return;
        }
        if self.items.is_empty() {
            self.adopt(batch);
        } else if grow(&mut self.items, batch.len()).is_ok() {
            self.items.extend(batch);
        } else {
            self.pending = Some(batch);
        }
    }

    /// Moves `pending` into `items`; `ENOMEM` recorded, with `pending`
    /// kept, when `items` cannot grow.
    fn settle(&mut self) -> Result<(), c_int> {
        let Some(batch) = self.pending.take() else {
            return Ok(());
        };
        if self.items.is_empty() {
            self.adopt(batch);
            return Ok(());
        }
        match grow(&mut self.items, batch.len()) {
            Ok(()) => {
                self.items.extend(batch);
                Ok(())
            }
            Err(bytes) => {
                self.pending = Some(batch);
                Err(fail_alloc("the queue", bytes))
            }
        }
    }

    /// Runs `produce` and queues its results. When `pending` cannot be moved
    /// into `items`, returns `ENOMEM` without running `produce`. Returns 0
    /// or the `errno` to fail with.
    fn run(&mut self, produce: impl FnOnce() -> Result<Vec<T>, c_int>) -> c_int {
        if let Err(code) = self.settle() {
            return code;
        }
        match produce() {
            Ok(batch) => {
                self.push(batch);
                0
            }
            Err(code) => code,
        }
    }

    /// Makes room for one result; `ENOMEM` recorded when there is none.
    fn reserve_one(&mut self) -> Result<(), c_int> {
        self.settle()?;
        grow(&mut self.items, 1).map_err(|bytes| fail_alloc("the queue", bytes))
    }

    /// Moves `pending` into an empty `items`.
    fn refill(&mut self) {
        if self.items.is_empty() {
            if let Some(batch) = self.pending.take() {
                self.adopt(batch);
            }
        }
    }

    fn front(&mut self) -> Option<&T> {
        self.refill();
        self.items.front()
    }

    fn pop_front(&mut self) -> Option<T> {
        self.refill();
        self.items.pop_front()
    }
}

/// Every level code, in the order of [`level_from`].
const LEVEL_CODES: [u32; 20] = [
    9, 10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62,
];

/// The code of `level`, as [`level_from`] reads it; 0 for `None`.
fn level_code(level: Option<H264Level>) -> u32 {
    level
        .and_then(|l| LEVEL_CODES.into_iter().find(|&c| level_from(c) == Some(l)))
        .unwrap_or(0)
}

/// The `ef_h264_profile` of `profile`; `EF_H264_PROFILE_AUTO` for `None`.
fn profile_code(profile: Option<H264Profile>) -> u32 {
    (match profile {
        Some(H264Profile::Baseline) => EfH264Profile::Baseline,
        Some(H264Profile::ConstrainedBaseline) => EfH264Profile::ConstrainedBaseline,
        Some(H264Profile::Main) => EfH264Profile::Main,
        Some(H264Profile::High) => EfH264Profile::High,
        _ => EfH264Profile::Auto,
    }) as u32
}

/// The level `code` names: the level number times ten, 9 for level 1b.
fn level_from(code: u32) -> Option<H264Level> {
    use H264Level::*;
    Some(match code {
        9 => L1b,
        10 => L1_0,
        11 => L1_1,
        12 => L1_2,
        13 => L1_3,
        20 => L2_0,
        21 => L2_1,
        22 => L2_2,
        30 => L3_0,
        31 => L3_1,
        32 => L3_2,
        40 => L4_0,
        41 => L4_1,
        42 => L4_2,
        50 => L5_0,
        51 => L5_1,
        52 => L5_2,
        60 => L6_0,
        61 => L6_1,
        62 => L6_2,
        _ => return None,
    })
}

/// The configuration of a video encoder.
pub struct EfVideoEncoderConfig {
    inner: EncoderConfig,
}

/// Creates an encoder configuration for `codec` (an `ef_codec`): sources of
/// `width` x `height` pixels in pixel format `format` (`"NV12"`, `"YUYV"`)
/// at a nominal `frame_rate`, on `EF_CODEC_ENGINE_AUTO`, with an automatic
/// bitrate, profile and level, the device's default GOP, and the parameter
/// sets repeated on every key frame.
///
/// @return the configuration, freed with
///         [`ef_video_encoder_config_free`]; `NULL` with `errno` `EINVAL`
///         for a value outside `ef_codec`, a `NULL` format or an unknown
///         pixel format.
///
/// # Safety
/// `format` must be `NULL` or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_new(
    codec: u32,
    width: u32,
    height: u32,
    format: *const c_char,
    frame_rate: f64,
) -> *mut EfVideoEncoderConfig {
    guard_new(|| {
        let codec = codec_arg(codec)?;
        let format = unsafe { format_arg(format) }?;
        Ok(EfVideoEncoderConfig {
            inner: EncoderConfig::new(codec, width, height, format, frame_rate),
        })
    })
}

/// Frees a configuration. Freeing `NULL` is a no-op.
///
/// # Safety
/// `c` must be `NULL` or have come from [`ef_video_encoder_config_new`].
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_free(c: *mut EfVideoEncoderConfig) {
    guard_void(|| {
        if !c.is_null() {
            drop(unsafe { Box::from_raw(c) });
        }
    })
}

/// Applies `set` to the configuration behind `c`.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
unsafe fn with_config(
    c: *mut EfVideoEncoderConfig,
    set: impl FnOnce(&mut EncoderConfig) -> Result<(), c_int>,
) -> c_int {
    guard(|| match unsafe { c.as_mut() } {
        Some(c) => set(&mut c.inner).err().unwrap_or(0),
        None => invalid("the configuration is NULL"),
    })
}

/// Selects the engine, an `ef_codec_engine`.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` configuration or a
///         value outside `ef_codec_engine`.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_set_engine(
    c: *mut EfVideoEncoderConfig,
    engine: u32,
) -> c_int {
    unsafe {
        with_config(c, |c| {
            c.engine = engine_arg(engine)?;
            Ok(())
        })
    }
}

/// Sets a constant target bitrate in bits per second; 0 chooses one from
/// the frame size and rate (0.16 bits per pixel, within 1 to 100 Mbps).
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` configuration.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_set_bitrate(
    c: *mut EfVideoEncoderConfig,
    bps: u32,
) -> c_int {
    unsafe {
        with_config(c, |c| {
            c.bitrate = if bps == 0 {
                Bitrate::Auto
            } else {
                Bitrate::Bps(bps)
            };
            Ok(())
        })
    }
}

/// Sets the frames from one key frame to the next; 0 keeps the device
/// default.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` configuration.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_set_gop(
    c: *mut EfVideoEncoderConfig,
    gop: u32,
) -> c_int {
    unsafe {
        with_config(c, |c| {
            c.gop = (gop != 0).then_some(gop);
            Ok(())
        })
    }
}

/// Whether to emit the parameter sets with every key frame (on by default).
/// The first frame always carries them.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` configuration.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_set_repeat_headers(
    c: *mut EfVideoEncoderConfig,
    repeat: bool,
) -> c_int {
    unsafe {
        with_config(c, |c| {
            c.repeat_headers = repeat;
            Ok(())
        })
    }
}

/// Sets the H.264 profile, an `ef_h264_profile`. A profile asked for is a
/// request: a device that does not offer it writes the highest profile it
/// offers below it, else the lowest it offers above it, else its default, in
/// the order Constrained Baseline, Baseline, Main, High.
/// [`ef_video_encoder_get_info`] reports the profile used.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` configuration or a
///         value outside `ef_h264_profile`.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_set_h264_profile(
    c: *mut EfVideoEncoderConfig,
    profile: u32,
) -> c_int {
    unsafe {
        with_config(c, |c| {
            c.profile = match profile {
                0 => None,
                1 => Some(H264Profile::Baseline),
                2 => Some(H264Profile::ConstrainedBaseline),
                3 => Some(H264Profile::Main),
                4 => Some(H264Profile::High),
                _ => return Err(invalid(&format!("{profile} is not an ef_h264_profile"))),
            };
            Ok(())
        })
    }
}

/// Sets the H.264 level: the level number times ten (`41` for 4.1), `9`
/// for level 1b, or 0 for the lowest level that covers the size, frame
/// rate and bitrate. A device that does not write the level asked for
/// writes another; [`ef_video_encoder_get_info`] reports it.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` configuration or a
///         level H.264 does not define.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_set_h264_level(
    c: *mut EfVideoEncoderConfig,
    level: u32,
) -> c_int {
    unsafe {
        with_config(c, |c| {
            c.level = match level {
                0 => None,
                n => Some(
                    level_from(n).ok_or_else(|| invalid(&format!("{n} is not an H.264 level")))?,
                ),
            };
            Ok(())
        })
    }
}

/// Sets the JPEG quality of MJPEG pictures, 1 (smallest) to 100 (best);
/// 0 uses the default, 85.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` configuration or a
///         quality above 100.
///
/// # Safety
/// `c` must be `NULL` or a live configuration.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_config_set_quality(
    c: *mut EfVideoEncoderConfig,
    quality: u32,
) -> c_int {
    unsafe {
        with_config(c, |c| {
            c.quality = match quality {
                0 => None,
                q @ 1..=100 => Some(q as u8),
                q => return Err(invalid(&format!("JPEG quality {q} is not within 1 to 100"))),
            };
            Ok(())
        })
    }
}

/// One encoded access unit.
#[repr(C)]
pub struct EfVideoPacket {
    /// The bytes: Annex B for H.264, a JPEG file for MJPEG.
    pub data: *const u8,
    /// Bytes at `data`.
    pub len: usize,
    /// The `pts` the source frame was passed with.
    pub pts: u64,
    /// The access unit is a key frame (an IDR picture).
    pub keyframe: bool,
}

/// What runs an open encoder, and how its sources reach it.
#[repr(C)]
pub struct EfVideoEncoderInfo {
    /// The engine, an `ef_codec_engine`.
    pub engine: u32,
    /// How a whole source of the configured size, in the memory the engine
    /// prefers (DMA-BUF; a D3D11 texture on Windows), reaches the encoder,
    /// an `ef_codec_transfer`. Crops and host-memory sources may take a
    /// copy where this says none. A Media Foundation hardware encoder
    /// decides on its first frame whether it reads sources in place, and
    /// reports `EF_CODEC_TRANSFER_GPU_COPY` until then. A V4L2 encoder
    /// reports how the latest source reached the device:
    /// `EF_CODEC_TRANSFER_CPU_COPY` when it was copied into the device's
    /// layout, `EF_CODEC_TRANSFER_ZERO_COPY` before the first frame and when
    /// the device read it in place, as it reads a source from
    /// [`ef_video_encoder_create_source`].
    /// A VideoToolbox encoder reports the route of the last frame,
    /// `EF_CODEC_TRANSFER_CPU_COPY` before the first.
    pub transfer: u32,
    /// The encoder is dedicated hardware rather than software the platform
    /// provides.
    pub hardware: bool,
    /// The device within the engine: a device node, or a transform's name.
    pub device: *const c_char,
    /// The H.264 profile of the stream, an `ef_h264_profile`. Once the
    /// encoder has returned a sequence parameter set, the profile the latest
    /// one carries; before that, the profile the encoder was set to, which
    /// can differ from the profile asked for. `EF_H264_PROFILE_AUTO` when
    /// not known: for MJPEG, for a profile `ef_h264_profile` does not name,
    /// and before the first sequence parameter set when the encoder chooses
    /// the profile itself.
    pub profile: u32,
    /// The H.264 level of the stream, numbered as
    /// [`ef_video_encoder_config_set_h264_level`] numbers it (`41` for 4.1,
    /// `9` for 1b) and reported as `profile` is; 0 when not known. It can
    /// differ from the level the configuration asked for.
    pub level: u32,
}

/// An opaque video encoder.
pub struct EfVideoEncoder {
    inner: VideoEncoder,
    ready: Queue<EncodedFrame>,
    /// The access unit [`ef_video_encoder_next_packet`] last returned.
    current: Option<EncodedFrame>,
    packet: EfVideoPacket,
    device: CString,
    info: EfVideoEncoderInfo,
}

/// Opens an encoder for the configuration, on the first engine to try that
/// runs the codec.
///
/// Platforms: Linux (V4L2 memory-to-memory encoders), Windows (Media
/// Foundation hardware encoder transforms), macOS and iOS (VideoToolbox, H.264
/// only). Elsewhere there is no engine and this fails with `ENODEV`.
///
/// On Linux the first V4L2 device that produces the codec and accepts the
/// input format is used (`EDGEFIRST_CODEC_V4L2_ENCODER` names one device
/// node). On Windows the first hardware encoder transform that takes the
/// input format is used (`EDGEFIRST_CODEC_MF_ENCODER` keeps only the
/// transforms whose name contains its value). Linux and Windows have no
/// software video encoder. On macOS and iOS VideoToolbox uses the hardware
/// encoder where there is one and Apple's software encoder otherwise.
///
/// @return the encoder, freed with [`ef_video_encoder_free`]; `NULL` with
///         `errno` `EINVAL` for a `NULL` or invalid configuration or one the
///         device rejects, `ENOTSUP` when no engine here encodes the codec or
///         takes the input format, `ENODEV` when there is no encoder,
///         `ENOMEM` when an allocation fails, otherwise `EIO` or the device's
///         `errno`.
///
/// # Safety
/// `c` must be `NULL` or a live configuration; it is not kept.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_new(
    c: *const EfVideoEncoderConfig,
) -> *mut EfVideoEncoder {
    guard_new(|| {
        let c = unsafe { c.as_ref() }.ok_or_else(|| invalid("the configuration is NULL"))?;
        let inner = VideoEncoder::new(c.inner.clone()).map_err(|e| fail(&e))?;
        Ok(EfVideoEncoder {
            inner,
            ready: Queue::new(),
            current: None,
            packet: EfVideoPacket {
                data: std::ptr::null(),
                len: 0,
                pts: 0,
                keyframe: false,
            },
            device: CString::default(),
            info: EfVideoEncoderInfo {
                engine: 0,
                transfer: 0,
                hardware: false,
                device: std::ptr::null(),
                profile: 0,
                level: 0,
            },
        })
    })
}

/// Frees an encoder, dropping access units not yet pulled. Freeing `NULL` is
/// a no-op.
///
/// # Safety
/// `e` must be `NULL` or have come from [`ef_video_encoder_new`].
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_free(e: *mut EfVideoEncoder) {
    guard_void(|| {
        if !e.is_null() {
            drop(unsafe { Box::from_raw(e) });
        }
    })
}

/// Encodes `src`, queueing any access unit that is ready.
///
/// `src` must have the configured pixel format and, without `crop`, the
/// configured size. `crop`, when not `NULL`, is the part of `src` to
/// encode, exactly the configured size. `pts` is returned unchanged on the
/// access unit; `flags` is 0 or `EF_VIDEO_ENCODE_KEYFRAME`.
///
/// On Linux and Windows, a source the device can read in place is read
/// there; [`ef_video_encoder_create_source`] allocates one. Any other
/// source, of any row stride and in any memory the CPU can read, is copied
/// into a buffer the device can read first. Either way the call returns
/// once `src` has been read, so the caller may reuse it afterwards.
///
/// On macOS and iOS, a source whose IOSurface is a CoreVideo `420v`, `420f`,
/// `yuvs` or `yuvf` surface of the configured size, with the row stride of
/// each surface plane and encoded without a crop, may be read in place;
/// [`ef_video_encoder_get_info`] reports the route. Its IOSurface may stay in
/// use (`IOSurfaceIsInUse` is true) after the call returns, until its frame
/// leaves the encoder (its access unit is queued, it is dropped, or
/// [`ef_video_encoder_flush`] returns). The caller must not reuse or
/// overwrite such a source while `IOSurfaceIsInUse` is true. CoreVideo
/// pixel buffer pools do not hand out a surface while it is in use. Other
/// sources are copied, and the caller may reuse them once the call returns.
///
/// Platforms: Linux, Windows, macOS and iOS.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument, unknown
///         flags, or a source that does not match the configuration;
///         `ETIMEDOUT` when the device does not finish in time, and on
///         VideoToolbox when the frame was not accepted because the encoder
///         holds too many frames (8 read in place, or 8 copied and not yet
///         submitted): submit it again later; `ENOMEM` when an allocation
///         fails, before the frame is encoded: pull access units with
///         [`ef_video_encoder_next_packet`], then encode it again; otherwise
///         `EIO` or the device's `errno`. The reason is in `ef_codec_last_error_message`.
///
/// # Safety
/// `e` must be `NULL` or a live encoder, `src` `NULL` or a live tensor
/// handle, and `crop` `NULL` or readable.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_encode(
    e: *mut EfVideoEncoder,
    src: *const EfTensor,
    pts: u64,
    flags: u32,
    crop: *const EfCodecRegion,
) -> c_int {
    guard(|| {
        let Some(e) = (unsafe { e.as_mut() }) else {
            return invalid("the encoder is NULL");
        };
        if src.is_null() {
            return invalid("the source tensor is NULL");
        }
        if flags & !EF_VIDEO_ENCODE_KEYFRAME != 0 {
            return invalid(&format!("unknown encode flags {flags:#x}"));
        }
        let opts = FrameOptions {
            pts,
            crop: unsafe { crop.as_ref() }.map(|r| {
                Region::new(
                    r.x as usize,
                    r.y as usize,
                    r.width as usize,
                    r.height as usize,
                )
            }),
            keyframe: flags & EF_VIDEO_ENCODE_KEYFRAME != 0,
        };
        let EfVideoEncoder { inner, ready, .. } = e;
        if let Err(code) = ready.reserve_one() {
            return code;
        }
        match unsafe { TensorDyn::with_raw(src as *mut EfTensor, |t| inner.encode(t, &opts)) } {
            Ok(au) => {
                ready.items.extend(au);
                0
            }
            Err(err) => fail(&err),
        }
    })
}

/// Allocates a source image of the configured size and pixel format in the
/// memory the encoder reads: one it reads in place, without a copy, where it
/// can.
///
/// On Linux the image is laid out as the V4L2 device reads it: its row
/// stride and, for NV12, the offset of its chroma plane can be larger than
/// the picture needs, and the chroma plane can be a buffer of its own. On
/// Windows it is a GPU image of the configured size for an encoder that
/// reads D3D11 textures, and a host-memory image, which the encoder copies
/// into its input sample, for one that does not. On macOS and iOS it is a
/// CoreVideo IOSurface: `420v` for NV12 and `yuvs` for YUYV, or `420f` and
/// `yuvf` once the stream's first source was full range. The encoder reads
/// it in place under the rule [`ef_video_encoder_encode`] states.
///
/// Platforms: Linux, Windows, macOS and iOS.
///
/// @return a tensor the caller owns, freed with `ef_tensor_free`; `NULL`
///         with `errno` `EINVAL` for a `NULL` encoder, `ENODEV` when there
///         is no GPU buffer allocator, `ENOMEM` when an allocation fails, or
///         `EIO` when the image cannot be allocated or the device does not
///         report its layout.
///
/// # Safety
/// `e` must be `NULL` or a live encoder.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_create_source(e: *const EfVideoEncoder) -> *mut EfTensor {
    guard_ptr(|| {
        let e = unsafe { e.as_ref() }.ok_or_else(|| invalid("the encoder is NULL"))?;
        e.inner
            .create_source()
            .map(TensorDyn::into_raw)
            .map_err(|err| fail(&err))
    })
}

/// Drains the encoder, queueing every access unit not yet queued. The
/// encoder accepts new frames afterwards.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` encoder;
///         `ENOMEM` when an allocation fails, and before the encoder is
///         drained when access units an earlier call queued cannot be moved
///         into the queue: pull access units with
///         [`ef_video_encoder_next_packet`], then flush again; otherwise
///         `EIO` or the device's `errno`. A call that returns 0 has queued
///         every access unit it drained.
///
/// # Safety
/// `e` must be `NULL` or a live encoder.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_flush(e: *mut EfVideoEncoder) -> c_int {
    guard(|| {
        let Some(e) = (unsafe { e.as_mut() }) else {
            return invalid("the encoder is NULL");
        };
        let EfVideoEncoder { inner, ready, .. } = e;
        ready.run(|| inner.flush().map_err(|err| fail(&err)))
    })
}

/// The next queued access unit, in decode order. It belongs to the encoder
/// and stays valid until the next call of this function or until the
/// encoder is freed.
///
/// @return the access unit; `NULL` with `errno` unchanged when none is
///         queued, or `NULL` with `errno` `EINVAL` for a `NULL` encoder. Set
///         `errno` to 0 before the call to tell the two apart.
///
/// # Safety
/// `e` must be `NULL` or a live encoder.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_next_packet(
    e: *mut EfVideoEncoder,
) -> *const EfVideoPacket {
    guard_const_ptr(|| {
        let e = unsafe { e.as_mut() }.ok_or_else(|| invalid("the encoder is NULL"))?;
        e.current = e.ready.pop_front();
        Ok(match &e.current {
            Some(au) => {
                e.packet = EfVideoPacket {
                    data: au.data.as_ptr(),
                    len: au.data.len(),
                    pts: au.pts,
                    keyframe: au.keyframe,
                };
                &e.packet
            }
            None => std::ptr::null(),
        })
    })
}

/// The engine and device that encode, how sources reach them, and the
/// stream's H.264 profile and level, valid until the next call of this
/// function or until the encoder is freed.
///
/// @return the information; `NULL` with `errno` `EINVAL` for a `NULL`
///         encoder or `ENOMEM` when an allocation fails.
///
/// # Safety
/// `e` must be `NULL` or a live encoder.
#[no_mangle]
pub unsafe extern "C" fn ef_video_encoder_get_info(
    e: *mut EfVideoEncoder,
) -> *const EfVideoEncoderInfo {
    guard_const_ptr(|| {
        let e = unsafe { e.as_mut() }.ok_or_else(|| invalid("the encoder is NULL"))?;
        let info = e.inner.info();
        e.device = try_cstring("the device name", &info.device)?;
        e.info = EfVideoEncoderInfo {
            engine: engine_code(info.engine),
            transfer: transfer_code(info.transfer),
            hardware: info.hardware,
            device: e.device.as_ptr(),
            profile: profile_code(info.profile),
            level: level_code(info.level),
        };
        Ok(&e.info as *const EfVideoEncoderInfo)
    })
}

/// Geometry and format of a stream's decoded pictures.
#[repr(C)]
pub struct EfVideoStreamInfo {
    /// Width of the visible picture in pixels.
    pub width: u32,
    /// Height of the visible picture in pixels.
    pub height: u32,
    /// The visible picture within the coded one.
    pub crop: EfCodecRegion,
    /// Width of the coded picture.
    pub coded_width: u32,
    /// Height of the coded picture.
    pub coded_height: u32,
    /// Pixel format of the decoded frames (`"NV12"`, or `"MM21"` from a
    /// decoder that writes only MediaTek's tiled format).
    pub format: *const c_char,
    /// Colorimetry the device reports, packed as `ef_tensor_colorimetry`
    /// returns it; 0 when it reports none.
    pub colorimetry: u32,
    /// Buffers in the output pool.
    pub buffers: u32,
    /// Whose memory the pictures are decoded into, an `ef_video_memory`.
    pub memory: u32,
    /// The engine that decodes, an `ef_codec_engine`.
    pub engine: u32,
    /// How each picture reaches its pool tensor, an `ef_codec_transfer`:
    /// written in place (V4L2), or copied out of the decoder's own surfaces
    /// on the GPU (Media Foundation with D3D11) or through CPU memory.
    pub transfer: u32,
}

/// An [`EfVideoStreamInfo`] and the string it points into.
struct StreamInfoC {
    info: EfVideoStreamInfo,
    _format: CString,
}

impl StreamInfoC {
    /// The C form of `s`; `ENOMEM` recorded when an allocation fails.
    fn from(s: &StreamInfo) -> Result<Box<Self>, c_int> {
        let c = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        let format = try_cstring("the pixel format name", s.format.as_str())?;
        Ok(Box::new(Self {
            info: EfVideoStreamInfo {
                width: c(s.width),
                height: c(s.height),
                crop: s.crop.into(),
                coded_width: c(s.coded_width),
                coded_height: c(s.coded_height),
                format: format.as_ptr(),
                colorimetry: s.colorimetry.map_or(0, |c| c.pack()),
                buffers: c(s.buffers),
                memory: match s.memory {
                    OutputMemory::Imported => EfVideoMemory::Imported,
                    OutputMemory::Exported => EfVideoMemory::Exported,
                } as u32,
                engine: engine_code(s.engine),
                transfer: transfer_code(s.transfer),
            },
            _format: format,
        }))
    }
}

/// An opaque video decoder.
pub struct EfVideoDecoder {
    inner: VideoDecoder,
    events: Queue<DecodeEvent>,
    /// The stream info of the last `EF_VIDEO_EVENT_RECONFIGURED` returned.
    info: Option<Box<StreamInfoC>>,
}

/// An opaque decoded frame. It holds its pool buffer until it is freed.
pub struct EfVideoFrame {
    inner: DecodedFrame,
}

fn open_decoder(config: DecoderConfig) -> Result<EfVideoDecoder, c_int> {
    Ok(EfVideoDecoder {
        inner: VideoDecoder::new(config).map_err(|e| fail(&e))?,
        events: Queue::new(),
        info: None,
    })
}

/// Opens a decoder for `codec` (an `ef_codec`) on `engine` (an
/// `ef_codec_engine`), which allocates its own frames: DMA-BUF tensors on
/// Linux, D3D11 textures on Windows (host memory where the process has no
/// D3D11 device), allocated again when the stream changes size. On macOS
/// and iOS each frame is one of VideoToolbox's own pixel buffers, lent as a
/// multiplane NV12 tensor over its IOSurface until the frame is freed.
///
/// `pool_count` is the frames the caller may hold at once, 4 if 0; the
/// device's own reference pictures and one buffer to decode into are added
/// to it. A V4L2 device takes a bounded number of buffers; a count beyond
/// that makes [`ef_video_decoder_decode`] fail with `EINVAL` once the
/// stream's format is known.
///
/// Platforms: Linux (V4L2 memory-to-memory decoders), Windows (Media
/// Foundation: Microsoft's H.264 decoder with DXVA, and MJPEG decoders),
/// macOS and iOS (VideoToolbox, H.264 only). Elsewhere there is no engine
/// and this fails with `ENODEV`.
///
/// @return the decoder, freed with [`ef_video_decoder_free`]; `NULL` with
///         `errno` `ENOTSUP` when no engine here decodes the codec, `ENODEV`
///         when there is no decoder, `EINVAL` for a value outside `ef_codec`
///         or `ef_codec_engine`, `ENOMEM` when an allocation fails, otherwise
///         `EIO` or the device's `errno`.
#[no_mangle]
pub extern "C" fn ef_video_decoder_new(
    codec: u32,
    engine: u32,
    pool_count: usize,
) -> *mut EfVideoDecoder {
    guard_new(|| {
        let config = DecoderConfig::new(codec_arg(codec)?)
            .with_engine(engine_arg(engine)?)
            .with_output(OutputPool::Allocate {
                count: if pool_count == 0 { 4 } else { pool_count },
            });
        open_decoder(config)
    })
}

/// Opens a decoder that decodes into the caller's tensors, one buffer each.
/// Each must be a different buffer: a pool that holds one buffer twice, as
/// the same handle or two handles over it, is `EINVAL`.
///
/// On success the decoder takes over the caller's reference to each tensor:
/// the caller must not free them. A caller that keeps using one takes its
/// own reference first with `ef_tensor_retain`; while that reference is
/// held, the decoder's CPU writes into the tensor (software decoders) are
/// refused. On failure the caller keeps its references.
///
/// On Windows, macOS and iOS pictures are copied into the pool, and each
/// tensor must be an NV12 image of exactly the stream's visible size (on
/// macOS and iOS one buffer or separate luma and chroma planes); such a
/// pool cannot follow a change of size. On Linux the device imports the
/// tensors' DMA-BUFs: there must be at least one more than the device keeps
/// for reference pictures, each large enough for the coded picture at the
/// row stride the device asks for, or decoding fails with `EINVAL` once the
/// stream's size is known. A tensor over one DMA-BUF serves a device that
/// writes NV12 into one buffer; a tensor with separate luma and chroma
/// planes serves both kinds of device. A device that cannot import the
/// pool's buffers refuses the pool with `ENOTSUP`.
///
/// Platforms: Linux, Windows, macOS and iOS.
///
/// @return as [`ef_video_decoder_new`], and `NULL` with `errno` `EINVAL` for
///         an empty pool, a `NULL` tensor, or a tensor that holds the same
///         buffer as another, or `ENOTSUP` for a device that does not decode
///         into the caller's buffers.
///
/// # Safety
/// `pool` must be `NULL` or point to `count` live tensor handles.
#[no_mangle]
pub unsafe extern "C" fn ef_video_decoder_new_with_pool(
    codec: u32,
    engine: u32,
    pool: *const *mut EfTensor,
    count: usize,
) -> *mut EfVideoDecoder {
    guard_new(|| {
        let codec = codec_arg(codec)?;
        let engine = engine_arg(engine)?;
        if pool.is_null() || count == 0 {
            return Err(invalid("the pool is empty"));
        }
        let raws = unsafe { std::slice::from_raw_parts(pool, count) };
        if raws.iter().any(|t| t.is_null()) {
            return Err(invalid("a pool tensor is NULL"));
        }
        // Take the decoder's references; the caller's are released on success.
        let mut tensors = try_vec_with_capacity(count).map_err(|e| fail_tensor(&e))?;
        for &raw in raws {
            if unsafe { edgefirst_tensor_ffi::ef_tensor_retain(raw) } != 0 {
                return Err(invalid("a pool tensor could not be retained"));
            }
            tensors.push(unsafe { TensorDyn::from_raw(raw) });
        }
        let config = DecoderConfig::new(codec)
            .with_engine(engine)
            .with_output(OutputPool::Provided(tensors));
        let decoder = open_decoder(config)?;
        for &raw in raws {
            unsafe { edgefirst_tensor_ffi::ef_tensor_free(raw) };
        }
        Ok(decoder)
    })
}

/// Frees a decoder, dropping events not yet pulled. Frames already pulled
/// stay valid until they are freed. Freeing `NULL` is a no-op.
///
/// # Safety
/// `d` must be `NULL` or have come from [`ef_video_decoder_new`] or
/// [`ef_video_decoder_new_with_pool`].
#[no_mangle]
pub unsafe extern "C" fn ef_video_decoder_free(d: *mut EfVideoDecoder) {
    guard_void(|| {
        if !d.is_null() {
            drop(unsafe { Box::from_raw(d) });
        }
    })
}

/// Decodes one access unit, queueing every frame and format change that is
/// ready.
///
/// Access units go in decode order: for H.264 an Annex B access unit (see
/// `edgefirst_codec::video::access_units` for splitting a byte stream), for
/// MJPEG one JPEG picture. `pts` is returned unchanged on the frame.
///
/// Platforms: Linux, Windows, macOS and iOS.
///
/// @return 0, or -1 with `errno` set: `EAGAIN` when the caller holds every
///         frame of the pool (free some, then decode the same access unit
///         again); `EBADMSG` for data the decoder cannot parse; `EINVAL` for
///         a `NULL` decoder, empty data, or a provided pool that does not fit
///         the stream; `ETIMEDOUT` when the device does not finish in time;
///         `ENOMEM` when an allocation fails, and before the access unit is
///         decoded when events an earlier call queued cannot be moved into
///         the queue: pull events with [`ef_video_decoder_next_event`], then
///         decode the same access unit again; otherwise `EIO` or the device's
///         `errno`. The reason is in `ef_codec_last_error_message`. A call
///         that returns 0 has queued every event the access unit produced.
///
/// # Safety
/// `d` must be `NULL` or a live decoder and `data` readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn ef_video_decoder_decode(
    d: *mut EfVideoDecoder,
    data: *const u8,
    len: usize,
    pts: u64,
) -> c_int {
    guard(|| {
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("the decoder is NULL");
        };
        if data.is_null() || len == 0 {
            return invalid("the access unit is empty");
        }
        let au = unsafe { std::slice::from_raw_parts(data, len) };
        let EfVideoDecoder { inner, events, .. } = d;
        events.run(|| inner.decode(au, pts).map_err(|err| fail(&err)))
    })
}

/// Drains the decoder at the end of the stream, queueing every frame not yet
/// queued.
///
/// On macOS and iOS a drain into a pool from
/// [`ef_video_decoder_new_with_pool`] queues every waiting frame or none.
///
/// @return 0, or -1 with `errno` set: `EAGAIN` when the caller holds frames
///         the drain needs (free some, then flush again); `EINVAL` for a
///         `NULL` decoder, and on Windows, macOS and iOS when a pool from
///         [`ef_video_decoder_new_with_pool`] holds fewer tensors than the
///         frames the drain releases; `ETIMEDOUT` when the device does not
///         finish draining; `ENOMEM` when an allocation fails, and before the
///         decoder is drained when events an earlier call queued cannot be
///         moved into the queue: pull events with
///         [`ef_video_decoder_next_event`], then flush again; otherwise `EIO`
///         or the device's `errno`. The reason is in
///         `ef_codec_last_error_message`. A call that returns 0 has queued
///         every event the drain produced.
///
/// # Safety
/// `d` must be `NULL` or a live decoder.
#[no_mangle]
pub unsafe extern "C" fn ef_video_decoder_flush(d: *mut EfVideoDecoder) -> c_int {
    guard(|| {
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("the decoder is NULL");
        };
        let EfVideoDecoder { inner, events, .. } = d;
        events.run(|| inner.flush().map_err(|err| fail(&err)))
    })
}

/// Pulls the next queued event into `*kind`, an `ef_video_event`.
///
/// For `EF_VIDEO_EVENT_FRAME`, `*frame` receives the frame, which the caller
/// frees with [`ef_video_frame_free`] to give its buffer back to the pool;
/// otherwise `*frame` is `NULL`. For `EF_VIDEO_EVENT_RECONFIGURED`,
/// [`ef_video_decoder_stream_info`] now describes the frames that follow.
/// `EF_VIDEO_EVENT_NONE` means the queue is empty.
///
/// @return 0, or -1 with `errno` `EINVAL` for a `NULL` argument, or
///         `ENOMEM` when an allocation fails (the event stays queued).
///
/// # Safety
/// `d` must be `NULL` or a live decoder; `kind` and `frame` `NULL` or
/// writable.
#[no_mangle]
pub unsafe extern "C" fn ef_video_decoder_next_event(
    d: *mut EfVideoDecoder,
    kind: *mut u32,
    frame: *mut *mut EfVideoFrame,
) -> c_int {
    guard(|| {
        if kind.is_null() || frame.is_null() {
            return invalid("kind and frame must not be NULL");
        }
        unsafe {
            *kind = EfVideoEvent::None as u32;
            *frame = std::ptr::null_mut();
        }
        let Some(d) = (unsafe { d.as_mut() }) else {
            return invalid("the decoder is NULL");
        };
        if let Some(DecodeEvent::Reconfigured(info)) = d.events.front() {
            match StreamInfoC::from(info) {
                Ok(c) => d.info = Some(c),
                Err(rc) => return rc,
            }
        }
        match d.events.pop_front() {
            Some(DecodeEvent::Frame(f)) => unsafe {
                *kind = EfVideoEvent::Frame as u32;
                *frame = Box::into_raw(Box::new(EfVideoFrame { inner: f }));
            },
            Some(DecodeEvent::Reconfigured(_)) => {
                unsafe { *kind = EfVideoEvent::Reconfigured as u32 };
            }
            None => {}
        }
        0
    })
}

/// The stream's geometry and format as of the last
/// `EF_VIDEO_EVENT_RECONFIGURED` pulled, valid until the next one is pulled
/// or the decoder is freed.
///
/// @return the information; `NULL` with `errno` unchanged before the first
///         `EF_VIDEO_EVENT_RECONFIGURED`, or `NULL` with `errno` `EINVAL`
///         for a `NULL` decoder. Set `errno` to 0 before the call to tell the
///         two apart.
///
/// # Safety
/// `d` must be `NULL` or a live decoder.
#[no_mangle]
pub unsafe extern "C" fn ef_video_decoder_stream_info(
    d: *const EfVideoDecoder,
) -> *const EfVideoStreamInfo {
    guard_const_ptr(|| {
        let d = unsafe { d.as_ref() }.ok_or_else(|| invalid("the decoder is NULL"))?;
        Ok(d.info.as_deref().map_or(std::ptr::null(), |i| &i.info))
    })
}

/// The decoded picture: an image tensor of the visible size.
///
/// The handle belongs to the frame and is valid until the frame is freed;
/// do not free it, or change its shape or format. Pass it to any EdgeFirst
/// library as a source. A caller that keeps it past the frame takes its own
/// reference with `ef_tensor_retain`, but the pool may decode a later
/// picture into the same memory once the frame is freed.
///
/// @return the tensor; `NULL` with `errno` `EINVAL` for a `NULL` frame.
///
/// # Safety
/// `f` must be `NULL` or a live frame.
#[no_mangle]
pub unsafe extern "C" fn ef_video_frame_tensor(f: *const EfVideoFrame) -> *mut EfTensor {
    guard_ptr(|| {
        unsafe { f.as_ref() }
            .map(|f| f.inner.tensor().as_raw())
            .ok_or_else(|| invalid("the frame is NULL"))
    })
}

/// The `pts` passed with the frame's access unit.
///
/// @return the `pts`; 0 with `errno` `EINVAL` for a `NULL` frame. A `pts`
///         of 0 is also returned for a frame passed 0: set `errno` to 0
///         before the call to tell the two apart.
///
/// # Safety
/// `f` must be `NULL` or a live frame.
#[no_mangle]
pub unsafe extern "C" fn ef_video_frame_pts(f: *const EfVideoFrame) -> u64 {
    guard_value(0, || {
        unsafe { f.as_ref() }
            .map(|f| f.inner.pts())
            .ok_or_else(|| invalid("the frame is NULL"))
    })
}

/// Whether the device reported an error decoding this picture, so it may be
/// partly wrong (a missing reference, a damaged slice).
///
/// @return `true` when it did; `false` when it did not, or with `errno`
///         `EINVAL` for a `NULL` frame. Set `errno` to 0 before the call to
///         tell the two apart.
///
/// # Safety
/// `f` must be `NULL` or a live frame.
#[no_mangle]
pub unsafe extern "C" fn ef_video_frame_corrupted(f: *const EfVideoFrame) -> bool {
    guard_value(false, || {
        unsafe { f.as_ref() }
            .map(|f| f.inner.corrupted())
            .ok_or_else(|| invalid("the frame is NULL"))
    })
}

/// Frees a frame, giving its buffer back to the decoder's pool. Freeing
/// `NULL` is a no-op.
///
/// # Safety
/// `f` must be `NULL` or have come from [`ef_video_decoder_next_event`].
#[no_mangle]
pub unsafe extern "C" fn ef_video_frame_free(f: *mut EfVideoFrame) {
    guard_void(|| {
        if !f.is_null() {
            drop(unsafe { Box::from_raw(f) });
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EfCodec, EfCodecEngine};
    use crate::error::{last_message, outcome};

    /// `EfCodecRegion` is four `uint32_t`.
    #[test]
    fn a_region_is_four_u32() {
        assert_eq!(std::mem::size_of::<EfCodecRegion>(), 16);
        assert_eq!(std::mem::align_of::<EfCodecRegion>(), 4);
    }

    #[test]
    fn a_null_encoder_makes_no_source() {
        assert!(unsafe { ef_video_encoder_create_source(std::ptr::null()) }.is_null());
        assert_eq!(errno::errno().0, libc::EINVAL);
        let why = last_message();
        assert!(why.contains("NULL"), "{why:?}");
    }

    #[test]
    fn every_h264_level_has_a_code() {
        let mut levels: Vec<H264Level> = LEVEL_CODES
            .iter()
            .map(|&c| level_from(c).unwrap())
            .collect();
        levels.dedup();
        assert_eq!(levels.len(), LEVEL_CODES.len());
        assert!(level_from(14).is_none());
        assert!(level_from(1).is_none());
        for code in LEVEL_CODES {
            assert_eq!(level_code(level_from(code)), code);
        }
        assert_eq!(level_code(None), 0);
    }

    #[test]
    fn every_h264_profile_has_its_setter_code() {
        for code in 0..=4 {
            unsafe {
                let c = ef_video_encoder_config_new(
                    EfCodec::H264 as u32,
                    64,
                    64,
                    c"NV12".as_ptr(),
                    30.0,
                );
                assert!(!c.is_null());
                assert_eq!(ef_video_encoder_config_set_h264_profile(c, code), 0);
                assert_eq!(profile_code((*c).inner.profile), code);
                ef_video_encoder_config_free(c);
            }
        }
    }

    #[test]
    fn the_configuration_setters_check_their_values() {
        unsafe {
            let c =
                ef_video_encoder_config_new(EfCodec::H264 as u32, 64, 64, c"NV12".as_ptr(), 30.0);
            assert!(!c.is_null());
            assert_eq!(
                outcome(ef_video_encoder_config_set_engine(c, 9)),
                libc::EINVAL
            );
            assert_eq!(
                ef_video_encoder_config_set_engine(c, EfCodecEngine::V4l2 as u32),
                0
            );
            assert_eq!(ef_video_encoder_config_set_bitrate(c, 2_000_000), 0);
            assert_eq!(ef_video_encoder_config_set_gop(c, 30), 0);
            assert_eq!(ef_video_encoder_config_set_repeat_headers(c, false), 0);
            assert_eq!(ef_video_encoder_config_set_h264_profile(c, 3), 0);
            assert_eq!(
                outcome(ef_video_encoder_config_set_h264_profile(c, 5)),
                libc::EINVAL
            );
            assert_eq!(ef_video_encoder_config_set_h264_level(c, 41), 0);
            assert_eq!(
                outcome(ef_video_encoder_config_set_h264_level(c, 43)),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_video_encoder_config_set_quality(c, 101)),
                libc::EINVAL
            );
            assert_eq!(ef_video_encoder_config_set_quality(c, 70), 0);
            let inner = &(*c).inner;
            assert_eq!(inner.engine, edgefirst_codec::Engine::V4l2);
            assert_eq!(inner.bitrate, Bitrate::Bps(2_000_000));
            assert_eq!(inner.gop, Some(30));
            assert!(!inner.repeat_headers);
            assert_eq!(inner.profile, Some(H264Profile::Main));
            assert_eq!(inner.level, Some(H264Level::L4_1));
            assert_eq!(inner.quality, Some(70));
            ef_video_encoder_config_free(c);

            assert!(ef_video_encoder_config_new(2, 64, 64, c"NV99".as_ptr(), 30.0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert!(ef_video_encoder_config_new(2, 64, 64, std::ptr::null(), 30.0).is_null());
            let long = std::ffi::CString::new("N".repeat(100_000)).unwrap();
            assert!(ef_video_encoder_config_new(2, 64, 64, long.as_ptr(), 30.0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert!(last_message().len() < 200);
            for rc in [
                ef_video_encoder_config_set_engine(std::ptr::null_mut(), 0),
                ef_video_encoder_config_set_bitrate(std::ptr::null_mut(), 0),
                ef_video_encoder_config_set_gop(std::ptr::null_mut(), 0),
                ef_video_encoder_config_set_repeat_headers(std::ptr::null_mut(), true),
                ef_video_encoder_config_set_h264_profile(std::ptr::null_mut(), 0),
                ef_video_encoder_config_set_h264_level(std::ptr::null_mut(), 0),
                ef_video_encoder_config_set_quality(std::ptr::null_mut(), 0),
            ] {
                assert_eq!(outcome(rc), libc::EINVAL);
            }
            ef_video_encoder_config_free(std::ptr::null_mut());
        }
    }

    /// A codec no engine runs is refused at open with `ENOTSUP` or `ENODEV`.
    #[test]
    fn a_codec_no_engine_runs_is_enotsup_or_enodev() {
        let d = ef_video_decoder_new(EfCodec::Av1 as u32, EfCodecEngine::Auto as u32, 0);
        assert!(d.is_null());
        assert!(matches!(errno::errno().0, libc::ENOTSUP | libc::ENODEV));
        assert!(!last_message().is_empty());
        unsafe {
            let c =
                ef_video_encoder_config_new(EfCodec::Vp9 as u32, 64, 64, c"NV12".as_ptr(), 30.0);
            assert!(ef_video_encoder_new(c).is_null());
            assert!(matches!(errno::errno().0, libc::ENOTSUP | libc::ENODEV));
            ef_video_encoder_config_free(c);
        }
    }

    #[test]
    fn null_handles_are_errors_not_crashes() {
        unsafe {
            let mut kind = 7;
            let mut frame = std::ptr::NonNull::dangling().as_ptr();
            assert_eq!(
                outcome(ef_video_decoder_next_event(
                    std::ptr::null_mut(),
                    &mut kind,
                    &mut frame
                )),
                libc::EINVAL
            );
            assert_eq!(kind, EfVideoEvent::None as u32);
            assert!(frame.is_null());
            assert_eq!(
                outcome(ef_video_decoder_decode(
                    std::ptr::null_mut(),
                    [0u8].as_ptr(),
                    1,
                    0
                )),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_video_decoder_flush(std::ptr::null_mut())),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_video_encoder_flush(std::ptr::null_mut())),
                libc::EINVAL
            );
            assert_eq!(
                outcome(ef_video_encoder_encode(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null()
                )),
                libc::EINVAL
            );
            let null_is_einval = |null: bool| {
                assert!(null);
                assert_eq!(errno::errno().0, libc::EINVAL);
                errno::set_errno(errno::Errno(0));
            };
            errno::set_errno(errno::Errno(0));
            null_is_einval(ef_video_decoder_stream_info(std::ptr::null()).is_null());
            null_is_einval(ef_video_encoder_next_packet(std::ptr::null_mut()).is_null());
            null_is_einval(ef_video_encoder_get_info(std::ptr::null_mut()).is_null());
            null_is_einval(ef_video_frame_tensor(std::ptr::null()).is_null());
            null_is_einval(ef_video_frame_pts(std::ptr::null()) == 0);
            null_is_einval(!ef_video_frame_corrupted(std::ptr::null()));
            ef_video_frame_free(std::ptr::null_mut());
            ef_video_decoder_free(std::ptr::null_mut());
            ef_video_encoder_free(std::ptr::null_mut());
            assert!(ef_video_decoder_new_with_pool(2, 0, std::ptr::null(), 0).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
        }
    }

    #[test]
    fn a_pool_holding_one_tensor_twice_is_refused_and_keeps_its_references() {
        use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorMemory};
        let t = TensorDyn::image(
            64,
            64,
            PixelFormat::Nv12,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .unwrap()
        .into_raw();
        unsafe {
            assert_eq!(edgefirst_tensor_ffi::ef_tensor_retain(t), 0);
            let pool = [t, t];
            let d = ef_video_decoder_new_with_pool(
                EfCodec::H264 as u32,
                EfCodecEngine::Auto as u32,
                pool.as_ptr(),
                pool.len(),
            );
            assert!(d.is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            let msg = last_message();
            assert!(msg.contains("same buffer"), "{msg:?}");
            // A CPU write map is refused while the caller holds two references.
            assert!(!TensorDyn::with_raw(t, |t| t
                .map_bytes(CpuAccess::Write)
                .is_ok()));
            edgefirst_tensor_ffi::ef_tensor_free(t);
            assert!(TensorDyn::with_raw(t, |t| t
                .map_bytes(CpuAccess::Write)
                .is_ok()));
            edgefirst_tensor_ffi::ef_tensor_free(t);
        }
    }

    fn refuse_reservations(n: u32) {
        REFUSE_RESERVATIONS.with(|r| r.set(n));
    }

    fn drain(q: &mut Queue<u32>) -> Vec<u32> {
        std::iter::from_fn(|| q.pop_front()).collect()
    }

    #[test]
    fn a_queue_takes_a_batch_whole_or_appends_it() {
        let mut q = Queue::new();
        assert_eq!(q.run(|| Ok(vec![1, 2])), 0);
        assert_eq!(q.run(|| Ok(vec![3])), 0);
        assert_eq!(q.run(|| Ok(Vec::new())), 0);
        assert_eq!(drain(&mut q), [1, 2, 3]);
    }

    #[test]
    fn a_refused_reservation_parks_the_batch_and_loses_nothing() {
        let mut q = Queue::new();
        assert_eq!(q.run(|| Ok(vec![1])), 0);
        refuse_reservations(1);
        assert_eq!(q.run(|| Ok(vec![2, 3])), 0);
        assert_eq!(q.pending.as_deref(), Some(&[2, 3][..]));
        assert_eq!(drain(&mut q), [1, 2, 3]);
        assert!(q.pending.is_none());
    }

    #[test]
    fn a_parked_batch_that_still_has_no_room_fails_before_the_codec_runs() {
        let mut q = Queue::new();
        assert_eq!(q.run(|| Ok(vec![1])), 0);
        refuse_reservations(1);
        assert_eq!(q.run(|| Ok(vec![2])), 0);

        refuse_reservations(1);
        let mut ran = false;
        let rc = q.run(|| {
            ran = true;
            Ok(vec![3])
        });
        assert_eq!(rc, libc::ENOMEM);
        assert!(!ran);
        assert!(crate::error::last_message().contains("the queue"));
        assert!(unsafe { crate::error::ef_codec_last_error_bytes() } > 0);
        assert_eq!(q.pending.as_deref(), Some(&[2][..]));

        refuse_reservations(1);
        assert_eq!(q.reserve_one(), Err(libc::ENOMEM));
        assert_eq!(q.pending.as_deref(), Some(&[2][..]));
    }

    #[test]
    fn draining_then_retrying_delivers_every_result_in_order() {
        let mut q = Queue::new();
        assert_eq!(q.run(|| Ok(vec![1])), 0);
        refuse_reservations(1);
        assert_eq!(q.run(|| Ok(vec![2, 3])), 0);
        refuse_reservations(1);
        assert_eq!(q.run(|| Ok(vec![4])), libc::ENOMEM);
        assert_eq!(drain(&mut q), [1, 2, 3]);
        assert_eq!(q.run(|| Ok(vec![4])), 0);
        assert_eq!(drain(&mut q), [4]);

        assert_eq!(q.run(|| Ok(vec![5])), 0);
        refuse_reservations(1);
        assert_eq!(q.run(|| Ok(vec![6])), 0);
        assert_eq!(q.run(|| Ok(vec![7, 8])), 0);
        assert!(q.pending.is_none());
        assert_eq!(q.front(), Some(&5));
        assert_eq!(drain(&mut q), [5, 6, 7, 8]);
    }

    #[test]
    fn an_empty_queue_keeps_the_larger_allocation() {
        let mut q: Queue<u32> = Queue::new();
        assert_eq!(q.run(|| Ok((0..64).collect())), 0);
        let grown = q.items.capacity();
        assert_eq!(drain(&mut q).len(), 64);
        assert_eq!(q.run(|| Ok(vec![1])), 0);
        assert_eq!(q.items.capacity(), grown);

        let big: Vec<u32> = (0..4 * grown as u32).collect();
        let big_capacity = big.capacity();
        assert_eq!(drain(&mut q), [1]);
        assert_eq!(q.run(move || Ok(big)), 0);
        assert_eq!(q.items.capacity(), big_capacity);
    }
}
