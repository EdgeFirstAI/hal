// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Optional V4L2 hardware JPEG-decoder backend (Linux only).
//!
//! Decodes JPEG through a V4L2 mem2mem device, emitting the codec's native
//! `NV12`/`GREY`. The device is probed lazily by capability; anything it
//! cannot drive falls back to the software decoder.
//!
//! Drives multi-planar M2M devices with a persistent streaming session. The
//! OUTPUT (coded) buffer is allocated once and survives geometry changes; the
//! CAPTURE side is `V4L2_MEMORY_DMABUF`. A hardware failure resets the
//! session and, after repeated failures, demotes the device to the CPU
//! decoder.
//!
//! Two CAPTURE targets, tried in order:
//! - **Zero-copy ([`CaptureTarget::DstDma`]):** when the destination is a DMA
//!   tensor with MCU(16)-aligned dimensions and the driver accepts a
//!   single-plane contiguous CAPTURE at the tensor pitch, the tensor's dmabuf
//!   fd is imported as the CAPTURE buffer and the hardware decodes into it.
//! - **Scratch ([`CaptureTarget::Scratch`]):** the hardware decodes into
//!   persistent codec-owned DMA scratch buffers, one per CAPTURE plane, and
//!   the planes are copied into the destination: `NV12`/`GREY` cropped,
//!   `YUV3` (packed 4:4:4) deinterleaved to `NV24`, three-plane 4:2:0 and
//!   4:2:2 interleaved to `NV12` and `NV16`.
//!
//! Hardware decode requires DMA buffer allocation (dma_heap). Platforms
//! without it, and single-planar M2M devices, use the CPU decoder.

mod device;
mod format;

use std::time::Duration;

use crate::error::CodecError;
use crate::jpeg::markers::JpegHeaders;
use crate::options::ImageInfo;
use crate::pixel::ImagePixel;
use device::{ApiVariant, ProbedDevice};
use edgefirst_tensor::scratch::BufferCounters;
use edgefirst_tensor::{BufferMemory, BufferStats, PixelFormat, Tensor, TensorMemory, TensorTrait};
use edgefirst_v4l2::m2m::M2m;
use edgefirst_v4l2::queue::{BufType, Dequeued, Mapping, Memory, Plane, Queue};
use edgefirst_v4l2::{events, uapi};
use format::CapKind;

/// Timeout waiting for the `SOURCE_CHANGE` event after queuing the JPEG.
const SOURCE_CHANGE_TIMEOUT: Duration = Duration::from_millis(200);
/// Timeout waiting for the hardware to finish a decode.
const DECODE_TIMEOUT: Duration = Duration::from_secs(2);
// known-issue: https://github.com/EdgeFirstAI/hal/issues/335
/// Maximum number of events drained by one `DQEVENT` loop.
const MAX_EVENTS: usize = 16;
/// Consecutive hardware failures after which the device is demoted to the CPU
/// decoder for the rest of the session.
const MAX_CONSECUTIVE_FAILURES: u32 = 8;
/// Minimum OUTPUT (coded) buffer allocation.
const OUT_SIZE_FLOOR: u32 = 2 * 1024 * 1024;
/// Minimum CAPTURE scratch allocation.
const SCRATCH_SIZE_FLOOR: usize = 2 * 1024 * 1024;
/// The most CAPTURE planes a decode writes, each in a scratch buffer of its
/// own.
const MAX_CAPTURE_PLANES: usize = 3;
/// Row width of the scratch tensor, a GREY image used as a linear byte buffer.
const SCRATCH_ROW_BYTES: usize = 4096;

/// Failure of a hardware decode attempt.
pub(crate) enum V4l2Decode {
    /// The hardware could not decode this image; the device has been reset and
    /// the caller should decode it on the CPU. Carries a short reason.
    Fallback(String),
    /// A deterministic input error the CPU decoder would also reject.
    Fatal(CodecError),
}

/// Internal decode error, mapped to [`V4l2Decode`] by the public entry point.
enum DecodeErr {
    /// A hardware/ioctl failure: reset the device and fall back to CPU.
    Reset(String),
    /// A configuration this backend does not drive (unsupported CAPTURE format,
    /// colorimetry mismatch, single-planar device): fall back to CPU.
    Unsupported(String),
    /// An error to surface to the caller (e.g. tensor mapping failure).
    Fatal(CodecError),
}

/// Availability probe: opens and drops the first working decoder device.
pub(crate) fn device_available() -> bool {
    device::probe().is_some()
}

/// The node of the V4L2 JPEG decoder, when there is one that this backend
/// drives (the multi-planar API).
pub(crate) fn probe_path() -> Option<std::path::PathBuf> {
    device::probe()
        .filter(|d| d.api == device::ApiVariant::MultiPlanar)
        .map(|d| d.path().to_owned())
}

/// Lazily-probed V4L2 backend state: the device is probed at most once and
/// the context is reused across decodes.
#[allow(clippy::large_enum_variant)]
#[derive(Default)]
pub(crate) enum V4l2Probe {
    #[default]
    Unprobed,
    Unavailable,
    Ready(V4l2Context),
}

impl V4l2Probe {
    /// Whether the last picture was decoded straight into its destination
    /// rather than copied out of the codec's own buffer.
    pub(crate) fn wrote_in_place(&self) -> bool {
        matches!(self, V4l2Probe::Ready(ctx)
            if matches!(&ctx.stream, Some(s) if matches!(s.cap.target, CaptureTarget::DstDma)))
    }

    /// Appends the usage of the OUTPUT buffer and the CAPTURE scratch,
    /// attributed to `backend`, to `out` once a decoder is open.
    pub(crate) fn buffer_stats(&self, backend: &'static str, out: &mut Vec<BufferStats>) {
        if let V4l2Probe::Ready(ctx) = self {
            out.push(ctx.output_counters.stats(backend));
            out.push(ctx.scratch_counters.stats(backend));
        }
    }

    /// The most entries [`Self::buffer_stats`] appends.
    pub(crate) const MAX_BUFFERS: usize = 2;

    /// Stops the stream, freeing its OUTPUT buffer, and frees the CAPTURE
    /// scratch. Counts are kept.
    pub(crate) fn release_buffers(&mut self) {
        if let V4l2Probe::Ready(ctx) = self {
            ctx.drop_stream();
            ctx.scratch = Default::default();
            ctx.scratch_counters.record_release();
        }
    }

    fn ensure_probed(&mut self) -> Option<&mut V4l2Context> {
        if matches!(self, V4l2Probe::Unprobed) {
            *self = match device::probe().and_then(V4l2Context::new) {
                Some(ctx) => V4l2Probe::Ready(ctx),
                None => V4l2Probe::Unavailable,
            };
        }
        match self {
            V4l2Probe::Ready(ctx) => Some(ctx),
            _ => None,
        }
    }

    /// Attempt to decode `data` into `dst` using the hardware backend.
    ///
    /// - `Ok(Some(info))` — decoded in hardware.
    /// - `Ok(None)` — no usable device; the caller uses the CPU decoder.
    /// - `Err(V4l2Decode::Fallback)` — transient or unsupported; the device is
    ///   reset and the caller decodes this image on the CPU.
    /// - `Err(V4l2Decode::Fatal)` — an error to surface.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_decode<T: ImagePixel>(
        &mut self,
        data: &[u8],
        headers: &JpegHeaders,
        dst: &mut Tensor<T>,
        output_fmt: PixelFormat,
        final_w: usize,
        final_h: usize,
        dst_stride: usize,
    ) -> Result<Option<ImageInfo>, V4l2Decode> {
        let Some(ctx) = self.ensure_probed() else {
            return Ok(None);
        };

        if ctx.device.api != ApiVariant::MultiPlanar {
            // Single-planar devices are not driven.
            return Ok(None);
        }
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/390
        if !ctx.device.takes_greyscale && headers.header.components.len() == 1 {
            return Err(V4l2Decode::Fallback(
                "the device is not given greyscale JPEGs".into(),
            ));
        }
        require_copy_out_access(dst, output_fmt, final_w, final_h).map_err(V4l2Decode::Fatal)?;

        let result = ctx.decode::<T>(data, dst, output_fmt, final_w, final_h, dst_stride);
        let out = match result {
            Ok(info) => {
                ctx.failures = 0;
                Ok(Some(info))
            }
            Err(DecodeErr::Reset(why)) => {
                // Hardware failure: reset and count it.
                ctx.fail_reset();
                Err(V4l2Decode::Fallback(why))
            }
            Err(DecodeErr::Unsupported(why)) => {
                // Unsupported configuration: reset the stream without counting a failure.
                ctx.drop_stream();
                Err(V4l2Decode::Fallback(why))
            }
            Err(DecodeErr::Fatal(e)) => {
                // Reset the stream, uncounted, when a buffer is left queued.
                if ctx.m2m.output().queued_count() != 0 || ctx.m2m.capture().queued_count() != 0 {
                    ctx.drop_stream();
                }
                Err(V4l2Decode::Fatal(e))
            }
        };

        // Demote a device that reached the failure limit.
        if let V4l2Probe::Ready(ctx) = self {
            if ctx.failures >= MAX_CONSECUTIVE_FAILURES {
                log::warn!(
                    "v4l2 jpeg decoder disabled after {} consecutive failures",
                    ctx.failures
                );
                *self = V4l2Probe::Unavailable;
            }
        }
        out
    }
}

/// The CPU access the decode needs on `dst`: `None` when the hardware can
/// decode straight into its DMA-BUF (a DMA destination, NV12/GREY output and
/// MCU(16)-aligned dimensions), else `Write` for the scratch copy-out.
fn dst_cpu_access(
    dma_capable: bool,
    output_fmt: PixelFormat,
    final_w: usize,
    final_h: usize,
) -> edgefirst_tensor::CpuAccess {
    let zero_copy = dma_capable
        && matches!(output_fmt, PixelFormat::Nv12 | PixelFormat::Grey)
        && final_w.is_multiple_of(16)
        && final_h.is_multiple_of(16);
    if zero_copy {
        edgefirst_tensor::CpuAccess::None
    } else {
        edgefirst_tensor::CpuAccess::Write
    }
}

/// Refuse, before anything is submitted, a destination whose declaration
/// does not cover the access the decode needs.
fn require_copy_out_access<T: ImagePixel>(
    dst: &Tensor<T>,
    output_fmt: PixelFormat,
    final_w: usize,
    final_h: usize,
) -> Result<(), CodecError> {
    let dma_capable = dst.memory() == TensorMemory::DmaBuf;
    let needed = dst_cpu_access(dma_capable, output_fmt, final_w, final_h);
    Ok(dst.cpu_access().require(needed)?)
}

/// Refuse a destination the scratch copy-out cannot write: one declared
/// without `Write` that only a zero-copy decode could have filled.
fn require_scratch_copy_out<T: ImagePixel>(dst: &Tensor<T>) -> Result<(), DecodeErr> {
    dst.cpu_access()
        .require(edgefirst_tensor::CpuAccess::Write)
        .map_err(|e| DecodeErr::Fatal(e.into()))
}

/// A persistent, capability-verified V4L2 decode context.
///
/// After the first decode the OUTPUT buffer and the CAPTURE scratch stay
/// allocated. A hardware failure drops the session.
pub(crate) struct V4l2Context {
    device: ProbedDevice,
    /// The OUTPUT (coded) and CAPTURE (raw) queues of the device.
    m2m: M2m,
    /// The live streaming session (both queues `STREAMON` with buffers
    /// attached), or `None` before the first decode / after a reset.
    stream: Option<Stream>,
    /// Persistent CAPTURE scratch: codec-owned DMA buffers, one per CAPTURE
    /// plane, the hardware decodes into when zero-copy is not possible. Each
    /// grows on a new high-water mark, and all survive stream resets.
    scratch: [Option<Tensor<u8>>; MAX_CAPTURE_PLANES],
    /// Usage of [`Self::scratch`].
    scratch_counters: BufferCounters,
    /// Usage of the OUTPUT buffer the stream maps.
    output_counters: BufferCounters,
    /// Set when DMA scratch allocation failed; non-zero-copy images then fall
    /// back to the CPU decoder for the rest of the session.
    scratch_failed: bool,
    /// Consecutive hardware-failure count.
    failures: u32,
    /// Set when the queued JPEG's OUTPUT buffer was dequeued while waiting
    /// for its source change.
    output_returned: bool,
    /// Makes a stream build fail once its OUTPUT buffer is mapped.
    #[cfg(test)]
    fail_after_output_map: bool,
}

/// A live V4L2 streaming session: both queues set up and `STREAMON`.
struct Stream {
    /// JPEG dimensions this session was configured for.
    jpeg_w: u32,
    jpeg_h: u32,
    /// The native output format the JPEG decodes to (`Nv12`/`Nv24`/`Grey`).
    /// Part of the reuse key.
    out_fmt: PixelFormat,
    /// Destination row pitch this session was configured for. Part of the
    /// reuse key for zero-copy; the scratch target ignores it.
    dst_stride: usize,
    /// Allocated OUTPUT plane size; a larger JPEG forces a full rebuild.
    out_sizeimage: u32,
    /// Mapped OUTPUT (coded) buffer — the JPEG is copied in here each frame.
    out_map: Mapping,
    /// Driver-chosen CAPTURE (raw) format and where the decode lands.
    cap: Capture,
}

/// The CAPTURE side of a stream: driver-chosen format and decode target.
/// The CAPTURE queue is DMABUF. A multi-plane 4:2:0 format (NV12M, YUV420M)
/// is renegotiated to single-plane NV12 where the driver allows; a planar
/// format the driver keeps takes a buffer per plane.
struct Capture {
    kind: CapKind,
    cap_h: usize,
    luma_stride: usize,
    /// Row stride of each chroma plane of a planar format.
    chroma_stride: usize,
    /// V4L2 buffers per picture: 1, or 3 for a planar format with a buffer
    /// per plane.
    buffers: usize,
    target: CaptureTarget,
}

/// What the device did with a JPEG queued before its CAPTURE side is set up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Parsed {
    /// It raised `V4L2_EVENT_SOURCE_CHANGE`.
    Signalled,
    /// It returned the JPEG flagged as an error.
    Rejected,
    /// Neither, within [`SOURCE_CHANGE_TIMEOUT`].
    Silent,
}

/// Where the hardware writes the decoded image.
enum CaptureTarget {
    /// Zero-copy: the destination tensor's dmabuf fd is imported per frame.
    DstDma,
    /// The context's persistent scratch dmabuf; planes are copied out after.
    Scratch,
}

impl V4l2Context {
    fn new(device: ProbedDevice) -> Option<Self> {
        let multiplanar = device.api == ApiVariant::MultiPlanar;
        let m2m = M2m::new(&device.dev, multiplanar)
            .map_err(|e| log::debug!("v4l2: cannot create queues: {e}"))
            .ok()?;
        Some(Self {
            device,
            m2m,
            stream: None,
            scratch: Default::default(),
            scratch_counters: BufferCounters::new("v4l2_capture_scratch", BufferMemory::DmaBuf),
            output_counters: BufferCounters::new("v4l2_output_buffer", BufferMemory::DriverMapped),
            scratch_failed: false,
            failures: 0,
            output_returned: false,
            #[cfg(test)]
            fail_after_output_map: false,
        })
    }

    /// Decode one image through one of three paths:
    /// - **reuse** — same geometry and format, OUTPUT fits: queue the JPEG;
    /// - **reconfigure** — geometry changed, the session keeps its buffers;
    /// - **rebuild** — first frame, OUTPUT overflow, or recovery: full setup.
    fn decode<T: ImagePixel>(
        &mut self,
        data: &[u8],
        dst: &mut Tensor<T>,
        output_fmt: PixelFormat,
        final_w: usize,
        final_h: usize,
        dst_stride: usize,
    ) -> Result<ImageInfo, DecodeErr> {
        let needed = ((data.len() + 4095) & !4095) as u32;
        let dma_capable = dst.memory() == TensorMemory::DmaBuf;
        let dst_capacity = dst.capacity_bytes();

        // With no scratch and a non-DMA destination there is no CAPTURE target.
        if self.scratch_failed && !dma_capable {
            return Err(DecodeErr::Unsupported(
                "hardware decode requires DMA buffers (dma_heap unavailable)".into(),
            ));
        }

        // Reuse requires identical geometry and native format, and a target the
        // destination supports: zero-copy needs a DMA destination at the configured
        // pitch; scratch fits any destination.
        let reuse = matches!(
            &self.stream,
            Some(s) if s.jpeg_w == final_w as u32
                && s.jpeg_h == final_h as u32
                && s.out_fmt == output_fmt
                && s.out_sizeimage >= needed
                && match s.cap.target {
                    CaptureTarget::DstDma => dma_capable && s.dst_stride == dst_stride,
                    CaptureTarget::Scratch => true,
                }
        );
        // Reconfigure keeps the OUTPUT buffer and re-imports the CAPTURE buffers;
        // it requires the OUTPUT capacity to fit.
        let reconfigure = !reuse
            && self.device.reports_change_unprompted
            && matches!(&self.stream, Some(s) if s.out_sizeimage >= needed);

        if reuse {
            if matches!(&self.stream, Some(s) if matches!(s.cap.target, CaptureTarget::Scratch)) {
                require_scratch_copy_out(dst)?;
            }
            self.requeue_output(data)?;
        } else if reconfigure {
            if let Err(e) = self.reconfigure_capture(
                data,
                output_fmt,
                final_w,
                final_h,
                dst_stride,
                dst_capacity,
                dma_capable,
            ) {
                match e {
                    // A failed reconfigure is retried as a full rebuild.
                    DecodeErr::Reset(why) => {
                        log::debug!("v4l2: reconfigure failed ({why}); rebuilding stream");
                        self.rebuild_stream(
                            data,
                            output_fmt,
                            final_w,
                            final_h,
                            dst_stride,
                            dst_capacity,
                            dma_capable,
                            needed,
                        )?;
                    }
                    other => return Err(other),
                }
            }
        } else {
            self.rebuild_stream(
                data,
                output_fmt,
                final_w,
                final_h,
                dst_stride,
                dst_capacity,
                dma_capable,
                needed,
            )?;
        }
        self.collect::<T>(dst, output_fmt, final_w, final_h, dst_stride)
    }

    /// Copy the JPEG into the mapped OUTPUT buffer and queue it. Both queues
    /// are streaming.
    fn requeue_output(&mut self, data: &[u8]) -> Result<(), DecodeErr> {
        let staged = self.stage_output(data)?;
        self.queue_output(staged, "QBUF OUTPUT")
    }

    /// Copy the JPEG into the mapped OUTPUT buffer, refusing while the driver
    /// holds it.
    fn stage_output(&mut self, data: &[u8]) -> Result<usize, DecodeErr> {
        if self.m2m.output().is_queued(0) {
            return Err(DecodeErr::Reset("OUTPUT buffer still queued".into()));
        }
        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| DecodeErr::Reset("no stream".into()))?;
        self.output_counters.record_use();
        // SAFETY: OUTPUT buffer 0 is not queued, so the driver does not access
        // it, and `self` is borrowed mutably.
        Ok(stage_jpeg(unsafe { stream.out_map.as_mut_slice() }, data))
    }

    fn queue_output(&self, staged: usize, what: &str) -> Result<(), DecodeErr> {
        self.m2m
            .output()
            .enqueue(
                0,
                &[Plane::Mmap {
                    bytesused: staged as u32,
                }],
                None,
            )
            .map_err(|e| DecodeErr::Reset(format!("{what}: {e}")))
    }

    /// Wait for the driver to raise `SOURCE_CHANGE` for the queued JPEG, or
    /// to return it flagged as an error, then drain the pending events. An
    /// OUTPUT buffer returned without an error sets
    /// [`Self::output_returned`].
    fn await_source_change(&mut self) -> Parsed {
        let parsed = match self.m2m.wait(Some(SOURCE_CHANGE_TIMEOUT)) {
            Ok(ready) if ready.event => Parsed::Signalled,
            Ok(ready) if ready.output => match self.m2m.output().dequeue() {
                Ok(Some(done)) if done.flags.is_error() => Parsed::Rejected,
                Ok(Some(_)) => {
                    self.output_returned = true;
                    Parsed::Silent
                }
                _ => Parsed::Silent,
            },
            Ok(_) => Parsed::Silent,
            Err(_) => match events::wait(&self.device.dev, Some(SOURCE_CHANGE_TIMEOUT)) {
                Ok(true) => Parsed::Signalled,
                _ => Parsed::Silent,
            },
        };
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/335
        #[cfg(feature = "known-issues")]
        if edgefirst_tensor::known_issue::workaround_part_off(335, "cap") {
            let until_empty = edgefirst_tensor::known_issue::workaround_part_off(335, "pending");
            while let Ok(Some(ev)) = events::dequeue(&self.device.dev) {
                if !until_empty && ev.pending() == 0 {
                    break;
                }
            }
            return parsed;
        }
        // ABORT: edgefirst-v4l2 `events::drain` collects up to `MAX_EVENTS`
        // events, and aborts when that allocation fails.
        let _ = events::drain(&self.device.dev, MAX_EVENTS);
        parsed
    }

    /// The driver's current CAPTURE format (`G_FMT`).
    fn capture_format(&self, what: &str) -> Result<uapi::v4l2_pix_format_mplane, DecodeErr> {
        let mut fmt = self
            .device
            .dev
            .format(BufType::VideoCaptureMplane)
            .map_err(|e| DecodeErr::Reset(format!("{what}: {e}")))?;
        // SAFETY: the multi-planar type selects the `pix_mp` payload.
        Ok(*unsafe { fmt.pix_mp() })
    }

    /// Tear down any existing stream, then set up the OUTPUT and CAPTURE queues
    /// for a new geometry, leaving the first JPEG queued and both queues
    /// streaming.
    #[allow(clippy::too_many_arguments)]
    fn rebuild_stream(
        &mut self,
        data: &[u8],
        output_fmt: PixelFormat,
        final_w: usize,
        final_h: usize,
        dst_stride: usize,
        dst_capacity: usize,
        dma_capable: bool,
        needed: u32,
    ) -> Result<(), DecodeErr> {
        let _span =
            tracing::trace_span!("codec.decode_jpeg.v4l2_rebuild", w = final_w, h = final_h)
                .entered();
        self.drop_stream();

        // Subscribe to source-change events.
        events::subscribe(&self.device.dev, uapi::V4L2_EVENT_SOURCE_CHANGE, 0, 0)
            .map_err(|e| DecodeErr::Reset(format!("SUBSCRIBE_EVENT: {e}")))?;

        // OUTPUT: set the JPEG format, allocate, map and stream.
        let out_request = needed.max(OUT_SIZE_FLOOR);
        let mut ofmt = uapi::v4l2_format {
            type_: uapi::V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
            ..Default::default()
        };
        // SAFETY: type_ selects the multi-planar variant.
        {
            let p = unsafe { ofmt.pix_mp() };
            p.width = final_w as u32;
            p.height = final_h as u32;
            p.pixelformat = uapi::V4L2_PIX_FMT_JPEG;
            p.field = uapi::V4L2_FIELD_NONE;
            p.num_planes = 1;
            p.plane_fmt[0].sizeimage = out_request;
        }
        self.device
            .dev
            .set_format(&mut ofmt)
            .map_err(|e| DecodeErr::Reset(format!("S_FMT OUTPUT: {e}")))?;

        // ABORT: edgefirst-v4l2 `Queue::request` allocates a flag per buffer
        // the driver grants, and aborts when that allocation fails.
        self.m2m
            .output_mut()
            .request(Memory::Mmap, 1)
            .map_err(|e| DecodeErr::Reset(format!("REQBUFS OUTPUT: {e}")))?;
        // ABORT: edgefirst-v4l2 `Queue::map` collects a mapping per plane, and
        // aborts when that allocation fails.
        let out_map = self
            .m2m
            .output()
            .map(0)
            .map_err(|e| DecodeErr::Reset(format!("mmap OUTPUT: {e}")))?
            .into_iter()
            .next()
            .ok_or_else(|| DecodeErr::Reset("mmap OUTPUT: no plane".into()))?;
        let olen = out_map.len();
        #[cfg(test)]
        if self.fail_after_output_map {
            return Err(DecodeErr::Reset("stream build failed".into()));
        }

        self.m2m
            .output()
            .stream_on()
            .map_err(|e| DecodeErr::Reset(format!("STREAMON OUTPUT: {e}")))?;

        // Queue the first JPEG.
        // SAFETY: the buffer was just allocated and has never been queued.
        let staged = stage_jpeg(unsafe { out_map.as_mut_slice() }, data);
        self.queue_output(staged, "QBUF OUTPUT")?;

        // Wait for the driver to determine the CAPTURE format.
        if self.await_source_change() == Parsed::Rejected {
            return Err(DecodeErr::Unsupported("the device refused the JPEG".into()));
        }

        let cap = self.configure_capture(
            output_fmt,
            final_w,
            final_h,
            dst_stride,
            dst_capacity,
            dma_capable,
        )?;

        self.stream = Some(Stream {
            jpeg_w: final_w as u32,
            jpeg_h: final_h as u32,
            out_fmt: output_fmt,
            dst_stride,
            out_sizeimage: olen.min(u32::MAX as usize) as u32,
            out_map,
            cap,
        });
        self.output_counters.record_allocation(olen);
        self.output_counters.record_use();
        Ok(())
    }

    /// Handle a geometry change: keep the OUTPUT buffer and rebuild only the
    /// CAPTURE queue.
    ///
    /// A `Reset` error is recovered by the caller with a full rebuild.
    #[allow(clippy::too_many_arguments)]
    fn reconfigure_capture(
        &mut self,
        data: &[u8],
        output_fmt: PixelFormat,
        final_w: usize,
        final_h: usize,
        dst_stride: usize,
        dst_capacity: usize,
        dma_capable: bool,
    ) -> Result<(), DecodeErr> {
        let _span = tracing::trace_span!(
            "codec.decode_jpeg.v4l2_reconfigure",
            w = final_w,
            h = final_h
        )
        .entered();
        // Stop and free only the CAPTURE queue; the OUTPUT queue keeps streaming.
        if self.stream.is_none() {
            return Err(DecodeErr::Reset("no stream to reconfigure".into()));
        }
        self.m2m
            .capture_mut()
            .free()
            .map_err(|e| DecodeErr::Reset(format!("free CAPTURE (reconf): {e}")))?;

        // Queue the new JPEG; the driver parses the header and retargets the
        // CAPTURE format.
        let staged = self.stage_output(data)?;
        self.queue_output(staged, "QBUF OUTPUT (reconf)")?;
        match self.await_source_change() {
            Parsed::Signalled => {}
            Parsed::Rejected => {
                return Err(DecodeErr::Unsupported("the device refused the JPEG".into()));
            }
            Parsed::Silent => {
                self.device.reports_change_unprompted = false;
                return Err(DecodeErr::Reset(
                    "no source change for the queued JPEG".into(),
                ));
            }
        }

        let cap = self.configure_capture(
            output_fmt,
            final_w,
            final_h,
            dst_stride,
            dst_capacity,
            dma_capable,
        )?;

        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| DecodeErr::Reset("no stream to reconfigure".into()))?;
        stream.jpeg_w = final_w as u32;
        stream.jpeg_h = final_h as u32;
        stream.out_fmt = output_fmt;
        stream.dst_stride = dst_stride;
        stream.cap = cap;
        Ok(())
    }

    /// Shared CAPTURE-side configuration: read the driver-parsed format,
    /// negotiate, pick the decode target (zero-copy, else scratch), request
    /// the DMABUF buffer, and start the CAPTURE queue. The caller must have
    /// the new JPEG queued on a streaming OUTPUT and the CAPTURE queue
    /// stopped with no buffers.
    fn configure_capture(
        &mut self,
        output_fmt: PixelFormat,
        final_w: usize,
        final_h: usize,
        dst_stride: usize,
        dst_capacity: usize,
        dma_capable: bool,
    ) -> Result<Capture, DecodeErr> {
        const CAP: u32 = uapi::V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;

        // Query the driver-chosen CAPTURE format for the queued JPEG.
        let mut cap = self.capture_format("G_FMT CAPTURE")?;

        // The driver reports MCU-padded dimensions; dimensions smaller than the
        // logical image mean a stale format.
        if (cap.width as usize) < final_w || (cap.height as usize) < final_h {
            return Err(DecodeErr::Reset(format!(
                "stale CAPTURE geometry {}x{} for {}x{} image",
                cap.width, cap.height, final_w, final_h
            )));
        }

        let mut kind = format::classify(cap.pixelformat).ok_or_else(|| {
            DecodeErr::Unsupported(format!(
                "capture format {} unsupported",
                uapi::fourcc_str(cap.pixelformat)
            ))
        })?;
        if let Some(planar) = planar_output(&kind).filter(|&f| f != output_fmt) {
            return Err(DecodeErr::Unsupported(format!(
                "{} capture decodes to {planar:?}, not {output_fmt:?}",
                uapi::fourcc_str(cap.pixelformat)
            )));
        }
        if !colorimetry_ok(cap.colorspace, cap.ycbcr_enc, cap.quantization) {
            return Err(DecodeErr::Unsupported(format!(
                "capture colorimetry (cs={}, enc={}, quant={}) not BT.601 full-range",
                cap.colorspace, cap.ycbcr_enc, cap.quantization
            )));
        }

        // A 4:4:4 JPEG yields YUV3 (packed 4:4:4). When the caller requested NV12,
        // negotiate it via S_FMT so the hardware downconverts 4:4:4 to 4:2:0.
        if matches!(kind, CapKind::Yuv444Packed) && matches!(output_fmt, PixelFormat::Nv12) {
            let mut nfmt = uapi::v4l2_format {
                type_: CAP,
                ..Default::default()
            };
            // SAFETY: mplane variant.
            {
                let p = unsafe { nfmt.pix_mp() };
                p.width = cap.width;
                p.height = cap.height;
                p.pixelformat = uapi::V4L2_PIX_FMT_NV12;
                p.field = uapi::V4L2_FIELD_NONE;
                p.colorspace = cap.colorspace;
                p.ycbcr_enc = cap.ycbcr_enc;
                p.quantization = cap.quantization;
                p.xfer_func = cap.xfer_func;
                p.num_planes = 1;
            }
            // If refused, `cap` and `kind` stay YUV3 and the scratch path
            // deinterleaves to NV24.
            let _ = self.device.dev.set_format(&mut nfmt);
            if let Ok(got) = self.capture_format("G_FMT CAPTURE (nv12)") {
                if let Some(new_kind) = format::classify(got.pixelformat) {
                    if matches!(new_kind, CapKind::Nv12) {
                        log::debug!(
                            "v4l2: negotiated 4:4:4 CAPTURE from YUV3 to NV12 (hardware 4:4:4→4:2:0)"
                        );
                        cap = got;
                        kind = new_kind;
                    } else {
                        log::debug!(
                            "v4l2: driver kept {} for 4:4:4 JPEG — will deinterleave to NV24",
                            uapi::fourcc_str(got.pixelformat)
                        );
                    }
                }
            }
        }

        // The driver's natural CAPTURE format, restored when zero-copy is refused.
        let cap0 = cap;

        // Zero-copy eligibility: DMA destination, NV12/GREY output and
        // MCU(16)-aligned dimensions.
        let want_zc = dst_cpu_access(dma_capable, output_fmt, final_w, final_h)
            == edgefirst_tensor::CpuAccess::None
            && matches!(kind, CapKind::Nv12 | CapKind::Grey);

        let mut dst_dma = false;
        if want_zc {
            // MCU(16)-aligned logical dimensions equal the driver's CAPTURE geometry.
            debug_assert_eq!(
                cap0.height as usize, final_h,
                "zero-copy requires the MCU-padded CAPTURE height to equal the image height"
            );
            debug_assert_eq!(
                cap0.width as usize, final_w,
                "zero-copy requires the MCU-padded CAPTURE width to equal the image width"
            );
            // Request a single-plane contiguous CAPTURE at the tensor pitch: the
            // whole NV12 (Y+CbCr) or GREY image is one fd at offset 0.
            let (target_fourcc, total_h) = match output_fmt {
                PixelFormat::Nv12 => (uapi::V4L2_PIX_FMT_NV12, cap0.height as usize * 3 / 2),
                _ => (uapi::V4L2_PIX_FMT_GREY, cap0.height as usize),
            };
            let mut sfmt = uapi::v4l2_format {
                type_: CAP,
                ..Default::default()
            };
            // SAFETY: mplane variant.
            {
                let p = unsafe { sfmt.pix_mp() };
                p.width = cap0.width;
                p.height = cap0.height;
                p.pixelformat = target_fourcc;
                p.field = uapi::V4L2_FIELD_NONE;
                p.colorspace = cap0.colorspace;
                p.ycbcr_enc = cap0.ycbcr_enc;
                p.quantization = cap0.quantization;
                p.xfer_func = cap0.xfer_func;
                p.num_planes = 1;
                p.plane_fmt[0].bytesperline = dst_stride as u32;
                p.plane_fmt[0].sizeimage = (dst_stride * total_h) as u32;
            }
            // Read back what the driver kept.
            let _ = self.device.dev.set_format(&mut sfmt);
            let cap_zc = self.capture_format("G_FMT CAPTURE (zc)")?;
            let ok = cap_zc.pixelformat == target_fourcc
                && cap_zc.num_planes == 1
                && cap_zc.width as usize == final_w
                && cap_zc.height as usize == final_h
                && cap_zc.plane_fmt[0].bytesperline as usize == dst_stride
                && dst_capacity >= cap_zc.plane_fmt[0].sizeimage as usize;
            if ok {
                cap = cap_zc;
                dst_dma = true;
            } else {
                // The driver refused single-plane contiguous output: restore its
                // natural format.
                let mut rfmt = uapi::v4l2_format {
                    type_: CAP,
                    ..Default::default()
                };
                // SAFETY: mplane variant.
                {
                    let p = unsafe { rfmt.pix_mp() };
                    *p = cap0;
                }
                let _ = self.device.dev.set_format(&mut rfmt);
                cap = cap0;
            }
        }

        if dst_dma {
            // Zero-copy: no driver buffers; the tensor fd is imported per frame in
            // `collect`.
            self.start_capture("dmabuf")?;
            return Ok(Capture {
                kind,
                cap_h: cap.height as usize,
                luma_stride: cap.plane_fmt[0].bytesperline as usize,
                chroma_stride: cap.plane_fmt[0].bytesperline as usize,
                buffers: 1,
                target: CaptureTarget::DstDma,
            });
        }

        // Scratch: the hardware decodes into the codec-owned DMA buffer and the
        // planes are copied out. Multi-plane 4:2:0 formats are renegotiated
        // to single-plane NV12; a three-plane 4:2:2 capture is kept.
        let mut single = cap;
        if cap.num_planes != 1 && !matches!(kind, CapKind::Yuv422Planar) {
            let mut sfmt = uapi::v4l2_format {
                type_: CAP,
                ..Default::default()
            };
            // SAFETY: mplane variant.
            {
                let p = unsafe { sfmt.pix_mp() };
                p.width = cap.width;
                p.height = cap.height;
                p.pixelformat = uapi::V4L2_PIX_FMT_NV12;
                p.field = uapi::V4L2_FIELD_NONE;
                p.colorspace = cap.colorspace;
                p.ycbcr_enc = cap.ycbcr_enc;
                p.quantization = cap.quantization;
                p.xfer_func = cap.xfer_func;
                p.num_planes = 1;
            }
            // Read back the result.
            let _ = self.device.dev.set_format(&mut sfmt);
            single = self.capture_format("G_FMT CAPTURE (scratch)")?;
        }
        let kind = format::classify(single.pixelformat).ok_or_else(|| {
            DecodeErr::Unsupported(format!(
                "capture format {} unsupported",
                uapi::fourcc_str(single.pixelformat)
            ))
        })?;
        // A planar format may take a buffer per plane; any other takes one.
        let buffers = single.num_planes as usize;
        if buffers != 1 && !(kind.is_planar() && buffers == 3) {
            return Err(DecodeErr::Unsupported(format!(
                "driver insists on a {buffers}-plane {} CAPTURE",
                uapi::fourcc_str(single.pixelformat)
            )));
        }
        let luma_stride = single.plane_fmt[0].bytesperline as usize;
        let chroma_stride = match (kind.is_planar(), buffers) {
            (true, 3) if single.plane_fmt[1].bytesperline != single.plane_fmt[2].bytesperline => {
                return Err(DecodeErr::Unsupported(format!(
                    "{} CAPTURE with Cb rows {} bytes apart and Cr rows {}",
                    uapi::fourcc_str(single.pixelformat),
                    single.plane_fmt[1].bytesperline,
                    single.plane_fmt[2].bytesperline
                )));
            }
            (true, 3) => single.plane_fmt[1].bytesperline as usize,
            (true, _) => luma_stride / 2,
            (false, _) => luma_stride,
        };
        let mut sizes = [0usize; 3];
        for (size, plane) in sizes.iter_mut().zip(&single.plane_fmt[..buffers]) {
            *size = plane.sizeimage as usize;
        }
        if !self.ensure_scratch(&sizes[..buffers]) {
            return Err(DecodeErr::Unsupported(
                "hardware decode requires DMA buffers (dma_heap unavailable)".into(),
            ));
        }
        self.start_capture("scratch")?;
        Ok(Capture {
            kind,
            cap_h: single.height as usize,
            luma_stride,
            chroma_stride,
            buffers,
            target: CaptureTarget::Scratch,
        })
    }

    /// Request the single DMABUF CAPTURE buffer and start the CAPTURE queue.
    fn start_capture(&mut self, target: &str) -> Result<(), DecodeErr> {
        // ABORT: edgefirst-v4l2 `Queue::request` allocates a flag per buffer
        // the driver grants, and aborts when that allocation fails.
        self.m2m
            .capture_mut()
            .request(Memory::DmaBuf, 1)
            .map_err(|e| DecodeErr::Reset(format!("REQBUFS CAPTURE ({target}): {e}")))?;
        self.m2m
            .capture()
            .stream_on()
            .map_err(|e| DecodeErr::Reset(format!("STREAMON CAPTURE: {e}")))
    }

    /// Queue `planes` as the CAPTURE buffer, wait for the decode, and dequeue
    /// the decoded CAPTURE buffer and, unless `output_returned`, the consumed
    /// OUTPUT buffer. Either buffer flagged as an error fails with
    /// `Unsupported`.
    fn decode_into(
        &self,
        planes: &[Plane<'_>],
        target: &str,
        output_returned: bool,
    ) -> Result<(), DecodeErr> {
        self.m2m
            .capture()
            .enqueue(0, planes, None)
            .map_err(|e| DecodeErr::Reset(format!("QBUF CAPTURE ({target}): {e}")))?;
        let capture_error = match dequeue_within(self.m2m.capture(), DECODE_TIMEOUT) {
            Ok(Some(done)) => done.flags.is_error(),
            Ok(None) => return Err(DecodeErr::Reset("CAPTURE decode timeout".into())),
            Err(e) => return Err(DecodeErr::Reset(format!("DQBUF CAPTURE ({target}): {e}"))),
        };
        let output_error = if output_returned {
            false
        } else {
            match dequeue_within(self.m2m.output(), DECODE_TIMEOUT) {
                Ok(Some(done)) => done.flags.is_error(),
                Ok(None) => return Err(DecodeErr::Reset("OUTPUT not returned".into())),
                Err(e) => return Err(DecodeErr::Reset(format!("DQBUF OUTPUT: {e}"))),
            }
        };
        if capture_error || output_error {
            return Err(DecodeErr::Unsupported("the device refused the JPEG".into()));
        }
        Ok(())
    }

    /// Ensure the persistent scratch holds a dmabuf of at least `sizes[i]`
    /// bytes for each CAPTURE plane `i`, growing on a new high-water mark.
    /// Returns whether the scratch is usable; a failed DMA allocation sets
    /// [`Self::scratch_failed`].
    fn ensure_scratch(&mut self, sizes: &[usize]) -> bool {
        for (plane, &size) in sizes.iter().enumerate() {
            if self.scratch[plane]
                .as_ref()
                .is_some_and(|s| s.capacity_bytes() >= size)
            {
                continue;
            }
            // Free the outgrown buffer before allocating its replacement.
            self.scratch[plane] = None;
            self.scratch_counters.record_release();
            let Some(t) = self.allocate_scratch(size) else {
                return false;
            };
            self.scratch[plane] = Some(t);
            let bytes = self
                .scratch
                .iter()
                .flatten()
                .map(|t| t.capacity_bytes())
                .sum();
            self.scratch_counters.record_allocation(bytes);
        }
        true
    }

    /// A scratch dmabuf of 3/2 of `size` bytes, and at least the floor;
    /// `None`, with [`Self::scratch_failed`] set, when DMA allocation fails.
    fn allocate_scratch(&mut self, size: usize) -> Option<Tensor<u8>> {
        let want = (size + size / 2).max(SCRATCH_SIZE_FLOOR);
        let rows = want.div_ceil(SCRATCH_ROW_BYTES);
        match Tensor::<u8>::image(
            SCRATCH_ROW_BYTES,
            rows,
            PixelFormat::Grey,
            Some(TensorMemory::DmaBuf),
            // The CPU only reads the capture planes, during copy-out.
            edgefirst_tensor::CpuAccess::Read,
        ) {
            Ok(t) => {
                log::debug!(
                    "v4l2: capture scratch dmabuf allocated ({} bytes)",
                    t.capacity_bytes()
                );
                Some(t)
            }
            Err(e) => {
                log::debug!("v4l2: no DMA scratch ({e}); hardware decode unavailable");
                self.scratch_failed = true;
                None
            }
        }
    }

    /// Queue the CAPTURE buffer for the session's target, wait for the decode,
    /// dequeue both buffers, and (for the scratch target) write the decoded
    /// pixels into `dst`.
    fn collect<T: ImagePixel>(
        &mut self,
        dst: &mut Tensor<T>,
        output_fmt: PixelFormat,
        final_w: usize,
        final_h: usize,
        dst_stride: usize,
    ) -> Result<ImageInfo, DecodeErr> {
        let output_returned = std::mem::take(&mut self.output_returned);
        let is_dst_dma = {
            let s = self
                .stream
                .as_ref()
                .ok_or_else(|| DecodeErr::Reset("no stream".into()))?;
            matches!(s.cap.target, CaptureTarget::DstDma)
        };
        let _span = tracing::trace_span!(
            "codec.decode_jpeg.v4l2_collect",
            target = if is_dst_dma { "dst_dma" } else { "scratch" },
        )
        .entered();

        if is_dst_dma {
            // Zero-copy: import the tensor's dmabuf fd as the CAPTURE buffer. The
            // whole image (Y, then CbCr for NV12) is one contiguous plane at offset 0.
            let capacity = dst.capacity_bytes();
            let dmabuf = dst.dmabuf().map_err(|e| DecodeErr::Fatal(e.into()))?;
            self.decode_into(&[dmabuf_plane(dmabuf, capacity)], "dmabuf", output_returned)?;
            return Ok(ImageInfo {
                width: final_w,
                height: final_h,
                format: output_fmt,
                row_stride: dst_stride,
                rotation_degrees: 0,
                flip_horizontal: false,
            });
        }

        // The copy-out writes `dst` on the CPU.
        require_scratch_copy_out(dst)?;
        self.scratch_counters.record_use();

        // Scratch: the hardware decodes into the codec-owned DMA buffers,
        // imported by capacity, then the planes are copied out.
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| DecodeErr::Reset("no stream".into()))?;
        let write = |src: &[&[u8]], dst: &mut Tensor<T>| {
            write_planes(
                &stream.cap,
                src,
                dst,
                output_fmt,
                final_w,
                final_h,
                dst_stride,
            )
        };
        match &self.scratch[..stream.cap.buffers] {
            [Some(y)] => {
                self.decode_into(&[scratch_plane(y)?], "scratch", output_returned)?;
                write(&[&map_scratch(y)?], dst)
            }
            [Some(y), Some(cb), Some(cr)] => {
                let planes = [scratch_plane(y)?, scratch_plane(cb)?, scratch_plane(cr)?];
                self.decode_into(&planes, "scratch", output_returned)?;
                write(
                    &[&map_scratch(y)?, &map_scratch(cb)?, &map_scratch(cr)?],
                    dst,
                )
            }
            _ => Err(DecodeErr::Reset("capture scratch missing".into())),
        }
    }

    /// Stop both queues and release their buffer pools, dropping the stream.
    /// The CAPTURE scratch is kept. Also cleans up queues left active by a failed
    /// rebuild. Errors are ignored.
    fn drop_stream(&mut self) {
        self.output_returned = false;
        let stream = self.stream.take();
        let active = |q: &Queue| q.is_streaming() || !q.is_empty();
        if stream.is_none() && !active(self.m2m.output()) && !active(self.m2m.capture()) {
            return;
        }
        // STREAMOFF capture, then output.
        let _ = self.m2m.stream_off();
        // Drop the OUTPUT mapping (munmap) before REQBUFS 0 frees its buffer.
        if stream.is_some() {
            self.output_counters.record_release();
        }
        drop(stream);
        let _ = self.m2m.capture_mut().free();
        let _ = self.m2m.output_mut().free();
    }

    /// Record a hardware failure and reset the device for the next attempt.
    fn fail_reset(&mut self) {
        self.drop_stream();
        self.failures = self.failures.saturating_add(1);
    }
}

impl Drop for V4l2Context {
    fn drop(&mut self) {
        self.drop_stream();
    }
}

/// Write the decoded CAPTURE planes into `dst`, cropping to the logical image.
/// Handles single-plane NV12, GREY, YUV3 (4:4:4 packed → NV24
/// deinterleave), and planar 4:2:0 and 4:2:2 (→ NV12 and NV16). `src` holds
/// the scratch buffers the hardware decoded into, one per CAPTURE plane.
fn write_planes<T: ImagePixel>(
    cap: &Capture,
    src: &[&[u8]],
    dst: &mut Tensor<T>,
    output_fmt: PixelFormat,
    final_w: usize,
    final_h: usize,
    dst_stride: usize,
) -> Result<ImageInfo, DecodeErr> {
    let _span = tracing::trace_span!(
        "codec.decode_jpeg.v4l2_copy_out",
        kind = match cap.kind {
            CapKind::Yuv444Packed => "yuv24_to_nv24",
            CapKind::Nv12 => "nv12",
            CapKind::Grey => "grey",
            CapKind::Yuv420Planar => "yuv420_planar",
            CapKind::Yuv422Planar => "yuv422_planar",
        },
    )
    .entered();
    let y_stride = cap.luma_stride;
    let Some(&first) = src.first() else {
        return Err(DecodeErr::Reset("no capture plane".into()));
    };
    if cap.kind.is_planar() {
        return write_planar(cap, src, dst, output_fmt, final_w, final_h, dst_stride);
    }

    // YUV3 to NV24: deinterleave packed [Y,Cb,Cr] triples
    // (V4L2_PIX_FMT_YUV24) into the semi-planar NV24 layout. Cb is at
    // [final_h*dst + y*2*dst + x*2], Cr at the next byte.
    if matches!(cap.kind, CapKind::Yuv444Packed) {
        if !matches!(output_fmt, PixelFormat::Nv24) {
            return Err(DecodeErr::Unsupported(format!(
                "4:4:4 YUV3 capture but output format is {output_fmt:?} (expected Nv24)"
            )));
        }
        let mut map = dst.map_write().map_err(|e| DecodeErr::Fatal(e.into()))?;
        let dst_bytes: &mut [T] = &mut map;
        // SAFETY: NV24 is u8; JPEG entry guarantees T == u8.
        let d: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(dst_bytes.as_mut_ptr() as *mut u8, dst_bytes.len())
        };
        deinterleave_yuv24_to_nv24(first, y_stride, d, dst_stride, final_w, final_h);
        drop(map);
        return Ok(ImageInfo {
            width: final_w,
            height: final_h,
            format: PixelFormat::Nv24,
            row_stride: dst_stride,
            rotation_degrees: 0,
            flip_horizontal: false,
        });
    }

    // Resolve the decoded planes from the single contiguous CAPTURE plane:
    // greyscale → Y only; NV12 → Y, then interleaved CbCr after the
    // (MCU-padded) luma plane.
    let (y_plane, chroma): (&[u8], Option<(&[u8], usize)>) = match &cap.kind {
        CapKind::Nv12 => {
            let ys = cap.luma_stride * cap.cap_h;
            (&first[..ys], Some((&first[ys..], cap.luma_stride)))
        }
        CapKind::Grey => (first, None),
        CapKind::Yuv444Packed | CapKind::Yuv420Planar | CapKind::Yuv422Planar => {
            unreachable!("handled above")
        }
    };

    // Derive the format written from what the hardware produced and
    // reconfigure `dst` when it differs.
    let actual_fmt = match &cap.kind {
        CapKind::Grey => PixelFormat::Grey,
        CapKind::Nv12 => PixelFormat::Nv12,
        CapKind::Yuv444Packed | CapKind::Yuv420Planar | CapKind::Yuv422Planar => {
            unreachable!("handled above")
        }
    };
    if actual_fmt != output_fmt {
        dst.configure_image(final_w, final_h, actual_fmt)
            .map_err(|e| DecodeErr::Fatal(e.into()))?;
    }

    let mut map = dst.map_write().map_err(|e| DecodeErr::Fatal(e.into()))?;
    let dst_bytes: &mut [T] = &mut map;
    // SAFETY: native NV12/GREY are u8; the JPEG entry guarantees T == u8.
    let d: &mut [u8] = unsafe {
        std::slice::from_raw_parts_mut(dst_bytes.as_mut_ptr() as *mut u8, dst_bytes.len())
    };

    // Crop to the logical image.
    match actual_fmt {
        PixelFormat::Grey => {
            for y in 0..final_h {
                let s = y * y_stride;
                let o = y * dst_stride;
                d[o..o + final_w].copy_from_slice(&y_plane[s..s + final_w]);
            }
        }
        PixelFormat::Nv12 => {
            let Some((cbcr, c_stride)) = chroma else {
                return Err(DecodeErr::Unsupported(
                    "NV12 output requires a chroma plane from the decoder".into(),
                ));
            };
            // Y plane.
            for y in 0..final_h {
                let s = y * y_stride;
                let o = y * dst_stride;
                d[o..o + final_w].copy_from_slice(&y_plane[s..s + final_w]);
            }
            // Interleaved CbCr plane: `ceil(final_h/2)` rows of `even(final_w)` bytes.
            let uv_base = final_h * dst_stride;
            copy_nv12_chroma(
                cbcr,
                c_stride,
                &mut d[uv_base..],
                dst_stride,
                final_w,
                final_h,
            );
        }
        other => {
            return Err(DecodeErr::Unsupported(format!(
                "output {other:?} unsupported"
            )));
        }
    }
    drop(map);

    Ok(ImageInfo {
        width: final_w,
        height: final_h,
        format: actual_fmt,
        row_stride: dst_stride,
        rotation_degrees: 0,
        flip_horizontal: false,
    })
}

/// A CAPTURE plane imported from `fd`, `length` bytes long.
fn dmabuf_plane(fd: std::os::fd::BorrowedFd<'_>, length: usize) -> Plane<'_> {
    Plane::DmaBuf {
        fd,
        length: length.min(u32::MAX as usize) as u32,
        bytesused: 0,
        data_offset: 0,
    }
}

/// A scratch buffer as a CAPTURE plane.
fn scratch_plane(t: &Tensor<u8>) -> Result<Plane<'_>, DecodeErr> {
    let dmabuf = t.dmabuf().map_err(|e| DecodeErr::Fatal(e.into()))?;
    Ok(dmabuf_plane(dmabuf, t.capacity_bytes()))
}

/// A scratch buffer mapped for the copy-out.
fn map_scratch(t: &Tensor<u8>) -> Result<edgefirst_tensor::view::HostView<'_, u8>, DecodeErr> {
    t.map_read().map_err(|e| DecodeErr::Fatal(e.into()))
}

/// The Y, Cb and Cr planes of a planar capture: one buffer per plane, or
/// three planes in one buffer, each chroma plane `cap.chroma_stride` wide.
fn planar_planes<'a>(cap: &Capture, src: &[&'a [u8]]) -> Result<[&'a [u8]; 3], DecodeErr> {
    if let [y, cb, cr] = *src {
        return Ok([y, cb, cr]);
    }
    let [one] = *src else {
        return Err(DecodeErr::Reset(format!(
            "{} capture buffers for a planar format",
            src.len()
        )));
    };
    let luma = cap.luma_stride * cap.cap_h;
    let chroma = cap.chroma_stride * cap.kind.chroma_rows(cap.cap_h);
    if one.len() < luma + 2 * chroma {
        return Err(DecodeErr::Reset("planar capture buffer too small".into()));
    }
    let (y, rest) = one.split_at(luma);
    let (cb, rest) = rest.split_at(chroma);
    Ok([y, cb, &rest[..chroma]])
}

/// The format a planar capture of `kind` is written in: NV12 for 4:2:0 and
/// NV16 for 4:2:2. `None` for a format that is not planar.
fn planar_output(kind: &CapKind) -> Option<PixelFormat> {
    match kind {
        CapKind::Yuv420Planar => Some(PixelFormat::Nv12),
        CapKind::Yuv422Planar => Some(PixelFormat::Nv16),
        _ => None,
    }
}

/// Writes a planar 4:2:0 or 4:2:2 capture into `dst` as NV12 or NV16, the
/// format `output_fmt` must be: Y copied through, Cb and Cr interleaved.
fn write_planar<T: ImagePixel>(
    cap: &Capture,
    src: &[&[u8]],
    dst: &mut Tensor<T>,
    output_fmt: PixelFormat,
    final_w: usize,
    final_h: usize,
    dst_stride: usize,
) -> Result<ImageInfo, DecodeErr> {
    let [y_plane, cb, cr] = planar_planes(cap, src)?;
    if planar_output(&cap.kind) != Some(output_fmt) {
        return Err(DecodeErr::Unsupported(format!(
            "planar capture but output format is {output_fmt:?}"
        )));
    }
    let mut map = dst.map_write().map_err(|e| DecodeErr::Fatal(e.into()))?;
    let dst_bytes: &mut [T] = &mut map;
    // SAFETY: NV12/NV16 are u8; the JPEG entry guarantees T == u8.
    let d: &mut [u8] = unsafe {
        std::slice::from_raw_parts_mut(dst_bytes.as_mut_ptr() as *mut u8, dst_bytes.len())
    };
    for y in 0..final_h {
        let s = y * cap.luma_stride;
        let o = y * dst_stride;
        d[o..o + final_w].copy_from_slice(&y_plane[s..s + final_w]);
    }
    let pairs = final_w.div_ceil(2);
    let c_stride = cap.chroma_stride;
    let chroma = &mut d[final_h * dst_stride..];
    for cy in 0..cap.kind.chroma_rows(final_h) {
        let out = &mut chroma[cy * dst_stride..cy * dst_stride + 2 * pairs];
        interleave_uv_row(
            chroma_row(cb, c_stride, cy, pairs),
            chroma_row(cr, c_stride, cy, pairs),
            out,
        );
    }
    drop(map);
    Ok(ImageInfo {
        width: final_w,
        height: final_h,
        format: output_fmt,
        row_stride: dst_stride,
        rotation_degrees: 0,
        flip_horizontal: false,
    })
}

/// The first `n` bytes of row `r` of a plane with rows `stride` bytes apart.
fn chroma_row(plane: &[u8], stride: usize, r: usize, n: usize) -> &[u8] {
    &plane[r * stride..r * stride + n]
}

/// Interleaves a Cb row and a Cr row into one CbCr row.
fn interleave_uv_row(cb: &[u8], cr: &[u8], out: &mut [u8]) {
    for ((pair, &b), &r) in out.chunks_exact_mut(2).zip(cb).zip(cr) {
        pair[0] = b;
        pair[1] = r;
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/328
/// Copy `data` into the OUTPUT buffer with metadata segments stripped,
/// returning the staged byte count.
///
/// APP0 (JFIF) and APP14 (Adobe) are kept. Falls back to a verbatim copy when
/// the marker walk fails.
fn stage_jpeg(out: &mut [u8], data: &[u8]) -> usize {
    match copy_jpeg_stripped(out, data) {
        Some(n) => n,
        None => {
            out[..data.len()].copy_from_slice(data);
            data.len()
        }
    }
}

/// Copy every pre-scan segment except APP1–APP13/APP15 and COM, then the
/// scan (SOS onward) verbatim. `None` when the stream doesn't parse as a
/// baseline marker sequence or doesn't fit.
fn copy_jpeg_stripped(out: &mut [u8], data: &[u8]) -> Option<usize> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    out.get_mut(..2)?.copy_from_slice(&data[..2]); // SOI
    let mut o = 2;
    let mut i = 2;
    loop {
        if i + 4 > data.len() || data[i] != 0xFF {
            return None;
        }
        let marker = data[i + 1];
        if marker == 0xDA {
            // SOS: copy the remainder verbatim.
            let rest = &data[i..];
            out.get_mut(o..o + rest.len())?.copy_from_slice(rest);
            return Some(o + rest.len());
        }
        // Fill bytes or standalone markers before SOS: hand the stream over verbatim.
        if marker == 0xFF || marker == 0x01 || (0xD0..=0xD9).contains(&marker) {
            return None;
        }
        let len = ((data[i + 2] as usize) << 8) | data[i + 3] as usize;
        if len < 2 || i + 2 + len > data.len() {
            return None;
        }
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/328
        let keep = edgefirst_tensor::known_issue::workaround_off(328)
            || !matches!(marker, 0xE1..=0xED | 0xEF | 0xFE);
        if keep {
            let seg = &data[i..i + 2 + len];
            out.get_mut(o..o + seg.len())?.copy_from_slice(seg);
            o += seg.len();
        }
        i += 2 + len;
    }
}

/// Deinterleave packed `[Y,Cb,Cr]` rows (`V4L2_PIX_FMT_YUV24`) into NV24:
/// a Y plane of `h` rows followed by an interleaved CbCr plane of `2h` rows
/// (each luma row owns two `dst_stride` UV rows). NEON-accelerated on
/// aarch64, scalar elsewhere.
fn deinterleave_yuv24_to_nv24(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    let (y_region, uv_region) = dst.split_at_mut(h * dst_stride);
    for row in 0..h {
        let s = &src[row * src_stride..][..w * 3];
        let dy = &mut y_region[row * dst_stride..][..w];
        let duv = &mut uv_region[row * 2 * dst_stride..][..w * 2];
        deinterleave_row(s, dy, duv, w);
    }
}

/// One row of YUV24 → NV24: `src` is exactly `3w` bytes, `dy` `w`, `duv` `2w`.
#[inline]
fn deinterleave_row(src: &[u8], dy: &mut [u8], duv: &mut [u8], w: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller's sub-slicing fixes the slice lengths; NEON is
        // baseline on aarch64.
        unsafe { deinterleave_row_neon(src, dy, duv, w) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    deinterleave_row_scalar(src, dy, duv, 0, w);
}

/// Scalar YUV24 row deinterleave from pixel `start` (the NEON tail).
fn deinterleave_row_scalar(src: &[u8], dy: &mut [u8], duv: &mut [u8], start: usize, w: usize) {
    for x in start..w {
        let s = x * 3;
        dy[x] = src[s];
        duv[2 * x] = src[s + 1];
        duv[2 * x + 1] = src[s + 2];
    }
}

/// NEON YUV24 row deinterleave: `vld3q_u8` splits 48 packed bytes into Y, Cb,
/// and Cr lanes; Y stores straight, Cb/Cr re-interleave via `vst2q_u8`.
/// 16 pixels per iteration, scalar tail.
///
/// # Safety
/// `src` must hold at least `3w` bytes, `dy` at least `w`, `duv` at least `2w`.
#[cfg(target_arch = "aarch64")]
unsafe fn deinterleave_row_neon(src: &[u8], dy: &mut [u8], duv: &mut [u8], w: usize) {
    use core::arch::aarch64::{uint8x16x2_t, vld3q_u8, vst1q_u8, vst2q_u8};
    let mut x = 0usize;
    while x + 16 <= w {
        // SAFETY: x+16 <= w, so 48 bytes are readable at src[3x], 16 writable
        // at dy[x] and 32 writable at duv[2x].
        let v = vld3q_u8(src.as_ptr().add(x * 3));
        vst1q_u8(dy.as_mut_ptr().add(x), v.0);
        vst2q_u8(duv.as_mut_ptr().add(x * 2), uint8x16x2_t(v.1, v.2));
        x += 16;
    }
    deinterleave_row_scalar(src, dy, duv, x, w);
}

/// Copy the interleaved NV12 CbCr plane from a hardware CAPTURE buffer into the
/// destination tensor, cropping to the logical image width.
///
/// An NV12 chroma row carries `ceil(final_w / 2)` (Cb, Cr) pairs, so each
/// row copies `final_w.next_multiple_of(2)` bytes.
///
/// # Arguments
///
/// * `src`       — the hardware CAPTURE chroma plane (may be MCU-rounded larger).
/// * `src_stride`  — bytes per row in `src` (MCU-rounded CAPTURE pitch).
/// * `dst`       — the destination chroma region starting at the UV plane base.
/// * `dst_stride`  — bytes per row in `dst` (64-aligned tensor pitch).
/// * `final_w`   — logical image width (may be odd).
/// * `final_h`   — logical image height (may be odd).
fn copy_nv12_chroma(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    final_w: usize,
    final_h: usize,
) {
    let chroma_w = final_w.next_multiple_of(2);
    for cy in 0..final_h.div_ceil(2) {
        let s = cy * src_stride;
        let o = cy * dst_stride;
        dst[o..o + chroma_w].copy_from_slice(&src[s..s + chroma_w]);
    }
}

/// Accept only BT.601 full-range (JFIF) colorimetry. `DEFAULT` (0) fields
/// defer to the colorspace, so a JPEG colorspace is accepted; anything
/// explicitly limited-range or non-601 is rejected.
fn colorimetry_ok(colorspace: u32, ycbcr_enc: u8, quantization: u8) -> bool {
    if colorspace == uapi::V4L2_COLORSPACE_JPEG {
        return true;
    }
    let enc_ok = ycbcr_enc == 0 || ycbcr_enc == uapi::V4L2_YCBCR_ENC_601;
    let quant_ok = quantization == uapi::V4L2_QUANTIZATION_DEFAULT
        || quantization == uapi::V4L2_QUANTIZATION_FULL_RANGE;
    enc_ok && quant_ok
}

/// Waits up to `timeout` for a finished buffer on `queue` and dequeues it;
/// `None` on timeout.
fn dequeue_within(queue: &Queue, timeout: Duration) -> edgefirst_v4l2::Result<Option<Dequeued>> {
    if !queue.wait(Some(timeout))? {
        return Ok(None);
    }
    queue.dequeue()
}

#[cfg(test)]
mod tests {
    use super::*;
    use edgefirst_tensor::TensorMapTrait;

    /// A failed stream build counts no OUTPUT buffer; a built one counts its
    /// driver-mapped buffer until the stream is dropped.
    #[test]
    fn output_buffer_is_counted_only_while_a_stream_holds_it() {
        let mut probe = V4l2Probe::default();
        let Some(ctx) = probe
            .ensure_probed()
            .filter(|c| c.device.api == ApiVariant::MultiPlanar)
        else {
            eprintln!("SKIPPED: no multi-planar V4L2 JPEG decoder");
            return;
        };
        let (w, h) = (640, 480);
        let src = edgefirst_tensor::TensorDyn::image(
            w,
            h,
            PixelFormat::Nv12,
            edgefirst_tensor::DType::U8,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        src.as_u8()
            .unwrap()
            .map_mut()
            .unwrap()
            .as_mut_slice()
            .iter_mut()
            .enumerate()
            .for_each(|(i, b)| *b = i as u8);
        let mut encoder = crate::ImageEncoder::new(crate::Codec::Jpeg).unwrap();
        encoder.set_engine(crate::Engine::Cpu);
        let data = encoder.encode(&src).unwrap();
        let mut dst = Tensor::<u8>::image(
            w,
            h,
            PixelFormat::Nv12,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::Write,
        )
        .unwrap();
        let stride = dst.effective_row_stride().unwrap();

        ctx.fail_after_output_map = true;
        let failed = ctx.decode::<u8>(&data, &mut dst, PixelFormat::Nv12, w, h, stride);
        assert!(matches!(failed, Err(DecodeErr::Reset(_))));
        let stats = ctx.output_counters.stats("v4l2");
        assert_eq!((stats.bytes, stats.allocations), (0, 0));
        assert_eq!(stats.memory, BufferMemory::DriverMapped);

        ctx.fail_after_output_map = false;
        match ctx.decode::<u8>(&data, &mut dst, PixelFormat::Nv12, w, h, stride) {
            Ok(_) => {}
            Err(DecodeErr::Unsupported(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(DecodeErr::Reset(why)) => panic!("hardware decode failed: {why}"),
            Err(DecodeErr::Fatal(e)) => panic!("hardware decode failed: {e}"),
        }
        let stats = ctx.output_counters.stats("v4l2");
        assert!(stats.bytes >= data.len());
        assert_eq!(stats.allocations, 1);

        ctx.drop_stream();
        assert_eq!(ctx.output_counters.stats("v4l2").bytes, 0);
    }

    #[test]
    fn zero_copy_needs_dma_nv12_or_grey_and_mcu_aligned_dims() {
        use edgefirst_tensor::CpuAccess::{None as ZeroCopy, Write as CopyOut};
        assert_eq!(dst_cpu_access(true, PixelFormat::Nv12, 640, 480), ZeroCopy);
        assert_eq!(dst_cpu_access(true, PixelFormat::Grey, 16, 16), ZeroCopy);
        assert_eq!(dst_cpu_access(false, PixelFormat::Nv12, 640, 480), CopyOut);
        assert_eq!(dst_cpu_access(true, PixelFormat::Nv24, 640, 480), CopyOut);
        assert_eq!(dst_cpu_access(true, PixelFormat::Nv12, 650, 480), CopyOut);
        assert_eq!(dst_cpu_access(true, PixelFormat::Nv12, 640, 470), CopyOut);
    }

    /// A destination the scratch copy-out writes is refused unless declared writable.
    #[test]
    fn copy_out_requires_a_declared_write() {
        use edgefirst_tensor::{CpuAccess, Error as TensorError};
        for (declared, refused) in [
            (CpuAccess::None, true),
            (CpuAccess::Read, true),
            (CpuAccess::Write, false),
            (CpuAccess::ReadWrite, false),
        ] {
            let dst =
                Tensor::<u8>::image(64, 48, PixelFormat::Nv12, Some(TensorMemory::Mem), declared)
                    .unwrap();
            match require_copy_out_access(&dst, PixelFormat::Nv12, 64, 48) {
                Err(CodecError::Tensor(TensorError::CpuAccessDenied {
                    requested: CpuAccess::Write,
                    ..
                })) => assert!(refused, "{declared:?}"),
                Ok(()) => assert!(!refused, "{declared:?}"),
                other => panic!("{declared:?}: {other:?}"),
            }
        }
    }

    /// `V4L2_YCBCR_ENC_709`.
    const ENC_709: u8 = 2;
    /// `V4L2_QUANTIZATION_LIM_RANGE`.
    const QUANT_LIMITED: u8 = 2;

    #[test]
    fn colorimetry_accepts_jpeg_and_full_range_601() {
        // JPEG colorspace.
        assert!(colorimetry_ok(
            uapi::V4L2_COLORSPACE_JPEG,
            ENC_709,
            QUANT_LIMITED
        ));
        // Explicit 601, full range.
        assert!(colorimetry_ok(
            uapi::V4L2_COLORSPACE_SRGB,
            uapi::V4L2_YCBCR_ENC_601,
            uapi::V4L2_QUANTIZATION_FULL_RANGE
        ));
        // Default (0) fields.
        assert!(colorimetry_ok(uapi::V4L2_COLORSPACE_SRGB, 0, 0));
    }

    #[test]
    fn colorimetry_rejects_non_601_or_limited_range() {
        // 709 encoding.
        assert!(!colorimetry_ok(
            uapi::V4L2_COLORSPACE_SRGB,
            ENC_709,
            uapi::V4L2_QUANTIZATION_FULL_RANGE
        ));
        // Limited-range quantization.
        assert!(!colorimetry_ok(
            uapi::V4L2_COLORSPACE_SRGB,
            uapi::V4L2_YCBCR_ENC_601,
            QUANT_LIMITED
        ));
    }

    /// `copy_nv12_chroma` with an odd `final_w` copies `even(final_w)` bytes per chroma
    /// row.
    /// A planar capture of `kind` in `buffers` scratch buffers: luma rows
    /// 8 bytes apart, chroma rows 4 bytes apart, 6 rows coded.
    fn planar_capture(kind: CapKind, buffers: usize) -> Capture {
        Capture {
            kind,
            cap_h: 6,
            luma_stride: 8,
            chroma_stride: 4,
            buffers,
            target: CaptureTarget::Scratch,
        }
    }

    /// Y samples `y * 16 + x`, Cb `100 + r * 4 + c`, Cr `200 + r * 4 + c`.
    fn planar_source(cap: &Capture) -> [Vec<u8>; 3] {
        let luma = (0..cap.cap_h * cap.luma_stride)
            .map(|i| ((i / cap.luma_stride) * 16 + i % cap.luma_stride) as u8)
            .collect();
        let rows = cap.kind.chroma_rows(cap.cap_h);
        let chroma = |base: usize| -> Vec<u8> {
            (0..rows * cap.chroma_stride)
                .map(|i| (base + i) as u8)
                .collect()
        };
        [luma, chroma(100), chroma(200)]
    }

    fn decode_planar(
        cap: &Capture,
        src: &[&[u8]],
        output_fmt: PixelFormat,
        (w, h): (usize, usize),
    ) -> (PixelFormat, Vec<u8>) {
        let mut dst = Tensor::<u8>::image(
            w,
            h,
            output_fmt,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let stride = dst.effective_row_stride().unwrap();
        let info = write_planes(cap, src, &mut dst, output_fmt, w, h, stride)
            .unwrap_or_else(|_| panic!("planar write failed"));
        let map = dst.map_read().unwrap();
        let rows = match info.format {
            PixelFormat::Nv16 => 2 * h,
            _ => h + h.div_ceil(2),
        };
        let bytes = (0..rows)
            .flat_map(|r| map[r * stride..r * stride + w.next_multiple_of(2)].to_vec())
            .collect();
        (info.format, bytes)
    }

    #[test]
    fn planar_4_2_0_interleaves_into_nv12() {
        let cap = planar_capture(CapKind::Yuv420Planar, 3);
        let [y, cb, cr] = planar_source(&cap);
        let (format, got) = decode_planar(&cap, &[&y, &cb, &cr], PixelFormat::Nv12, (6, 5));
        assert_eq!(format, PixelFormat::Nv12);
        let mut want = Vec::new();
        for r in 0..5 {
            want.extend((0..6).map(|x| (r * 16 + x) as u8));
        }
        for r in 0..3 {
            for c in 0..3 {
                want.extend([(100 + r * 4 + c) as u8, (200 + r * 4 + c) as u8]);
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn planar_4_2_0_in_one_buffer_matches_three() {
        let three = planar_capture(CapKind::Yuv420Planar, 3);
        let [y, cb, cr] = planar_source(&three);
        let one = planar_capture(CapKind::Yuv420Planar, 1);
        let contiguous = [y.clone(), cb.clone(), cr.clone()].concat();
        let size = (6, 6);
        assert_eq!(
            decode_planar(&one, &[&contiguous], PixelFormat::Nv12, size),
            decode_planar(&three, &[&y, &cb, &cr], PixelFormat::Nv12, size)
        );
        assert!(planar_planes(&one, &[&contiguous[..contiguous.len() - 1]]).is_err());
        assert!(planar_planes(&one, &[&y, &cb]).is_err());
    }

    #[test]
    fn planar_4_2_2_interleaves_into_nv16() {
        let cap = planar_capture(CapKind::Yuv422Planar, 3);
        let [y, cb, mut cr] = planar_source(&cap);
        cr[4] = 255;
        let (format, nv16) = decode_planar(&cap, &[&y, &cb, &cr], PixelFormat::Nv16, (4, 5));
        assert_eq!(format, PixelFormat::Nv16);
        let chroma = &nv16[5 * 4..];
        assert_eq!(&chroma[..4], &[100, 200, 101, 201]);
        assert_eq!(&chroma[4..8], &[104, 255, 105, 205]);
        assert_eq!(chroma.len(), 5 * 4);
    }

    #[test]
    fn a_planar_capture_writes_only_its_own_format() {
        assert_eq!(
            planar_output(&CapKind::Yuv420Planar),
            Some(PixelFormat::Nv12)
        );
        assert_eq!(
            planar_output(&CapKind::Yuv422Planar),
            Some(PixelFormat::Nv16)
        );
        assert_eq!(planar_output(&CapKind::Nv12), None);
        let cap = planar_capture(CapKind::Yuv422Planar, 3);
        let [y, cb, cr] = planar_source(&cap);
        let mut dst = Tensor::<u8>::image(
            4,
            5,
            PixelFormat::Nv12,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let stride = dst.effective_row_stride().unwrap();
        let src: [&[u8]; 3] = [&y, &cb, &cr];
        assert!(matches!(
            write_planes(&cap, &src, &mut dst, PixelFormat::Nv12, 4, 5, stride),
            Err(DecodeErr::Unsupported(_))
        ));
    }

    #[test]
    fn copy_nv12_chroma_odd_w_preserves_last_cr() {
        let final_w = 5usize;
        let final_h = 2usize;
        let src_stride = 8usize; // MCU-rounded (>= even(final_w)=6)
        let dst_stride = 64usize; // 64-aligned tensor pitch

        // Source chroma row: [Cb0, Cr0, Cb1, Cr1, Cb2, Cr2, PAD, PAD].
        let mut src = vec![0u8; src_stride];
        src[0] = 10; // Cb0
        src[1] = 11; // Cr0
        src[2] = 20; // Cb1
        src[3] = 21; // Cr1
        src[4] = 30; // Cb2
        src[5] = 31; // Cr2

        let mut dst = vec![0u8; dst_stride];
        copy_nv12_chroma(&src, src_stride, &mut dst, dst_stride, final_w, final_h);

        assert_eq!(
            &dst[..6],
            &src[..6],
            "copy_nv12_chroma: first 6 bytes (even(5)) must be copied verbatim"
        );
        assert_eq!(
            dst[5], 31,
            "copy_nv12_chroma: last Cr at byte 5 must be preserved for odd final_w=5"
        );
    }

    /// `copy_nv12_chroma` with an even `final_w` copies exactly `final_w` bytes per row.
    #[test]
    fn copy_nv12_chroma_even_w_no_extra_byte() {
        let final_w = 4usize; // even
        let final_h = 2usize;
        let src_stride = 8usize;
        let dst_stride = 64usize;

        let mut src = vec![0u8; src_stride];
        src[0] = 1;
        src[1] = 2;
        src[2] = 3;
        src[3] = 4; // last valid byte for even(4)=4
        src[4] = 99; // not copied

        let mut dst = vec![0u8; dst_stride];
        copy_nv12_chroma(&src, src_stride, &mut dst, dst_stride, final_w, final_h);

        assert_eq!(&dst[..4], &src[..4]);
        assert_eq!(
            dst[4], 0,
            "copy_nv12_chroma: byte beyond even(final_w) must remain untouched"
        );
    }

    /// Build a minimal marker sequence: SOI + the given segments + SOS + scan.
    fn fake_jpeg(segments: &[(u8, &[u8])]) -> Vec<u8> {
        let mut v = vec![0xFF, 0xD8];
        for (marker, payload) in segments {
            v.extend_from_slice(&[0xFF, *marker]);
            let len = (payload.len() + 2) as u16;
            v.extend_from_slice(&len.to_be_bytes());
            v.extend_from_slice(payload);
        }
        // SOS with a 6-byte header, fake entropy data and EOI.
        v.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0, 0, 63, 0]);
        v.extend_from_slice(&[0xAB; 32]);
        v.extend_from_slice(&[0xFF, 0xD9]);
        v
    }

    /// Metadata segments are stripped while DQT/SOF/DHT, APP0, APP14 and the
    /// scan survive byte-for-byte.
    #[test]
    fn stage_jpeg_strips_metadata_segments() {
        let evil_app13 = [
            b"Photoshop 3.0\x00".as_slice(),
            &[0xFF, 0xD8, 0xFF, 0xDA, 0x12, 0x34],
        ]
        .concat();
        let src = fake_jpeg(&[
            (0xE0, b"JFIF\x00"),                       // APP0: kept
            (0xE1, &[0x55; 64]),                       // EXIF: stripped
            (0xED, &evil_app13),                       // Photoshop IRB: stripped
            (0xDB, &[0x11; 65]),                       // DQT: kept
            (0xC0, &[8, 0, 16, 0, 16, 1, 1, 0x11, 0]), // SOF0: kept
            (0xEE, b"Adobe\x00"),                      // APP14: kept
            (0xC4, &[0x22; 20]),                       // DHT: kept
            (0xFE, b"comment"),                        // COM: stripped
        ]);
        let want = fake_jpeg(&[
            (0xE0, b"JFIF\x00"),
            (0xDB, &[0x11; 65]),
            (0xC0, &[8, 0, 16, 0, 16, 1, 1, 0x11, 0]),
            (0xEE, b"Adobe\x00"),
            (0xC4, &[0x22; 20]),
        ]);
        let mut out = vec![0u8; src.len()];
        let n = stage_jpeg(&mut out, &src);
        assert_eq!(&out[..n], &want[..]);
    }

    /// A stream that doesn't parse as plain marker segments is staged verbatim.
    #[test]
    fn stage_jpeg_falls_back_to_verbatim() {
        for bad in [
            &b"not a jpeg at all"[..],
            &[0xFF, 0xD8, 0x00, 0x00, 0xFF][..], // garbage after SOI
            &[0xFF, 0xD8, 0xFF, 0xE1, 0xFF, 0xFF, 0x00][..], // length overruns
        ] {
            let mut out = vec![0u8; bad.len()];
            let n = stage_jpeg(&mut out, bad);
            assert_eq!(&out[..n], bad);
        }
    }

    /// `deinterleave_yuv24_to_nv24` matches a reference for odd widths, padded
    /// strides and partial NEON tails.
    #[test]
    fn deinterleave_yuv24_matches_reference() {
        for &(w, h) in &[(37usize, 5usize), (16, 3), (1, 1), (64, 2), (53, 4)] {
            let src_stride = (w * 3).next_multiple_of(64);
            let dst_stride = w.next_multiple_of(64);
            let mut src = vec![0u8; src_stride * h];
            for (i, v) in src.iter_mut().enumerate() {
                *v = (i % 251) as u8;
            }
            let mut got = vec![0u8; 3 * h * dst_stride];
            deinterleave_yuv24_to_nv24(&src, src_stride, &mut got, dst_stride, w, h);

            let mut want = vec![0u8; 3 * h * dst_stride];
            let uv_base = h * dst_stride;
            for y in 0..h {
                for x in 0..w {
                    let s = y * src_stride + x * 3;
                    want[y * dst_stride + x] = src[s];
                    let u = uv_base + y * 2 * dst_stride + x * 2;
                    want[u] = src[s + 1];
                    want[u + 1] = src[s + 2];
                }
            }
            assert_eq!(got, want, "mismatch at {w}x{h}");
        }
    }

    fn testdata_file(name: &str) -> Option<Vec<u8>> {
        let root = std::env::var("EDGEFIRST_TESTDATA_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata")
            });
        std::fs::read(root.join(name)).ok()
    }

    /// On-target probe: alternates two JPEG geometries, rebuilding only the
    /// DMABUF CAPTURE queue against an oversized DMA scratch buffer while the
    /// OUTPUT queue keeps streaming.
    #[test]
    #[ignore = "on-target hardware probe; run with --ignored --nocapture on a JPEG M2M device"]
    fn probe_dmabuf_reconfigure() {
        let _sessions = crate::test_support::sessions::take(1);
        use std::time::Instant;
        const CAP: u32 = uapi::V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;

        let Some(dev) = device::probe() else {
            crate::test_support::report_skip(
                "probe_dmabuf_reconfigure - no v4l2 jpeg decoder on this host",
            );
            return;
        };
        if dev.api != ApiVariant::MultiPlanar {
            crate::test_support::report_skip(
                "probe_dmabuf_reconfigure - device is not multi-planar",
            );
            return;
        }
        let (Some(jpeg_a), Some(jpeg_b)) =
            (testdata_file("zidane.jpg"), testdata_file("giraffe.jpg"))
        else {
            crate::test_support::report_skip(
                "probe_dmabuf_reconfigure - testdata not found (set EDGEFIRST_TESTDATA_DIR)",
            );
            return;
        };

        // CAPTURE scratch: a 4 MiB DMA buffer.
        let Some(scratch) = crate::test_support::dma_allocated(
            Tensor::<u8>::image(
                4096,
                1024,
                PixelFormat::Grey,
                Some(TensorMemory::DmaBuf),
                edgefirst_tensor::CpuAccess::ReadWrite,
            ),
            "probe_dmabuf_reconfigure scratch DMA-BUF",
        ) else {
            return;
        };
        let scratch_fd = scratch.dmabuf().unwrap();
        let scratch_cap = scratch.capacity_bytes();

        let mut m2m = M2m::new(&dev.dev, true).expect("queues");
        events::subscribe(&dev.dev, uapi::V4L2_EVENT_SOURCE_CHANGE, 0, 0).expect("SUBSCRIBE_EVENT");

        // OUTPUT: one 2 MiB coded buffer, set up and streamed once.
        let mut ofmt = uapi::v4l2_format {
            type_: uapi::V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
            ..Default::default()
        };
        // SAFETY: type_ selects the multi-planar variant.
        {
            let p = unsafe { ofmt.pix_mp() };
            p.width = 1280;
            p.height = 720;
            p.pixelformat = uapi::V4L2_PIX_FMT_JPEG;
            p.field = uapi::V4L2_FIELD_NONE;
            p.num_planes = 1;
            p.plane_fmt[0].sizeimage = 2 * 1024 * 1024;
        }
        dev.dev.set_format(&mut ofmt).expect("S_FMT OUTPUT");
        m2m.output_mut()
            .request(Memory::Mmap, 1)
            .expect("REQBUFS OUTPUT");
        let out_map = m2m.output().map(0).expect("mmap OUTPUT").remove(0);
        m2m.output().stream_on().expect("STREAMON OUTPUT");

        for round in 0..10 {
            for (name, jpeg) in [("zidane 1280x720", &jpeg_a), ("giraffe 640x640", &jpeg_b)] {
                let t0 = Instant::now();
                if m2m.capture().is_streaming() {
                    m2m.capture_mut()
                        .free()
                        .expect("STREAMOFF + REQBUFS CAPTURE 0");
                }
                // SAFETY: the OUTPUT buffer is not queued, so the driver is not using it.
                let coded = unsafe { out_map.as_mut_slice() };
                coded[..jpeg.len()].copy_from_slice(jpeg);
                m2m.output()
                    .enqueue(
                        0,
                        &[Plane::Mmap {
                            bytesused: jpeg.len() as u32,
                        }],
                        None,
                    )
                    .expect("QBUF OUTPUT");
                let _ = events::wait(&dev.dev, Some(SOURCE_CHANGE_TIMEOUT));
                let _ = events::drain(&dev.dev, MAX_EVENTS);

                let mut gfmt = dev
                    .dev
                    .format(BufType::VideoCaptureMplane)
                    .expect("G_FMT CAPTURE");
                // SAFETY: mplane variant.
                let got = *unsafe { gfmt.pix_mp() };
                let t_gfmt = t0.elapsed();

                // S_FMT(CAP) single-plane NV12 while OUTPUT streams.
                let mut sfmt = uapi::v4l2_format {
                    type_: CAP,
                    ..Default::default()
                };
                // SAFETY: mplane variant.
                {
                    let p = unsafe { sfmt.pix_mp() };
                    p.width = got.width;
                    p.height = got.height;
                    p.pixelformat = uapi::V4L2_PIX_FMT_NV12;
                    p.field = uapi::V4L2_FIELD_NONE;
                    p.colorspace = got.colorspace;
                    p.num_planes = 1;
                }
                let sfmt_res = dev.dev.set_format(&mut sfmt);
                let mut gfmt2 = dev
                    .dev
                    .format(BufType::VideoCaptureMplane)
                    .expect("G_FMT CAPTURE (post S_FMT)");
                // SAFETY: mplane variant.
                let cap_fmt = *unsafe { gfmt2.pix_mp() };
                assert_eq!(
                    cap_fmt.num_planes, 1,
                    "probe requires the single-plane CAPTURE the backend uses"
                );
                let sizeimage = cap_fmt.plane_fmt[0].sizeimage as usize;
                assert!(
                    scratch_cap >= sizeimage,
                    "scratch too small: {scratch_cap} < {sizeimage}"
                );

                // REQBUFS(DMABUF) cost in isolation.
                let t1 = Instant::now();
                m2m.capture_mut()
                    .request(Memory::DmaBuf, 1)
                    .expect("REQBUFS CAPTURE dmabuf");
                let t_reqbufs = t1.elapsed();
                m2m.capture().stream_on().expect("STREAMON CAPTURE");

                // Queue with plane.length set to the scratch capacity.
                m2m.capture()
                    .enqueue(
                        0,
                        &[Plane::DmaBuf {
                            fd: scratch_fd,
                            length: scratch_cap as u32,
                            bytesused: 0,
                            data_offset: 0,
                        }],
                        None,
                    )
                    .expect("QBUF CAPTURE dmabuf");
                dequeue_within(m2m.capture(), DECODE_TIMEOUT)
                    .expect("DQBUF CAPTURE")
                    .expect("decode timeout");
                dequeue_within(m2m.output(), DECODE_TIMEOUT)
                    .expect("DQBUF OUTPUT")
                    .expect("OUTPUT not returned");
                let total = t0.elapsed();

                let sfmt_str = match &sfmt_res {
                    Ok(()) => "ok".to_string(),
                    Err(e) => format!("ERR({e})"),
                };
                eprintln!(
                    "round {round:2} {name:18} total={total:9.2?} hdr+gfmt={t_gfmt:9.2?} \
                     reqbufs={t_reqbufs:9.2?} s_fmt={sfmt_str} fmt={} {}x{} sizeimage={}",
                    uapi::fourcc_str(cap_fmt.pixelformat),
                    cap_fmt.width,
                    cap_fmt.height,
                    sizeimage,
                );
            }
        }

        let _ = m2m.stream_off();
        drop(out_map);
        let _ = m2m.capture_mut().free();
        let _ = m2m.output_mut().free();
    }

    /// Drive one M2M context at the given queue depth on a fixed JPEG and
    /// return steady-state decode FPS. OUTPUT buffers are prefilled once.
    fn run_throughput(dev: &ProbedDevice, jpeg: &[u8], depth: u32, frames: usize) -> Option<f64> {
        use std::time::Instant;
        const CAP: u32 = uapi::V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;

        let mut m2m = M2m::new(&dev.dev, true).ok()?;
        events::subscribe(&dev.dev, uapi::V4L2_EVENT_SOURCE_CHANGE, 0, 0).ok()?;

        // OUTPUT: `depth` buffers, all prefilled with the same JPEG.
        let mut ofmt = uapi::v4l2_format {
            type_: uapi::V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
            ..Default::default()
        };
        // SAFETY: mplane variant.
        {
            let p = unsafe { ofmt.pix_mp() };
            p.width = 1280;
            p.height = 720;
            p.pixelformat = uapi::V4L2_PIX_FMT_JPEG;
            p.field = uapi::V4L2_FIELD_NONE;
            p.num_planes = 1;
            p.plane_fmt[0].sizeimage = ((jpeg.len() + 4095) & !4095) as u32;
        }
        dev.dev.set_format(&mut ofmt).ok()?;
        let got_out = m2m.output_mut().request(Memory::Mmap, depth).ok()?;
        if got_out < depth {
            eprintln!("  driver clamped OUTPUT buffers: {depth} -> {got_out}");
        }
        let mut out_maps = Vec::new();
        for i in 0..got_out {
            let m = m2m.output().map(i).ok()?.remove(0);
            // SAFETY: the buffer was just allocated and is not queued.
            let staging = unsafe { m.as_mut_slice() };
            staging[..jpeg.len()].copy_from_slice(jpeg);
            out_maps.push(m);
        }
        let coded = [Plane::Mmap {
            bytesused: jpeg.len() as u32,
        }];
        m2m.output().stream_on().ok()?;
        m2m.output().enqueue(0, &coded, None).ok()?;
        let _ = events::wait(&dev.dev, Some(SOURCE_CHANGE_TIMEOUT));
        let _ = events::drain(&dev.dev, MAX_EVENTS);

        // CAPTURE: single-plane NV12, `depth` scratch dmabufs.
        let mut gfmt = dev.dev.format(BufType::VideoCaptureMplane).ok()?;
        // SAFETY: mplane variant.
        let got = *unsafe { gfmt.pix_mp() };
        let mut sfmt = uapi::v4l2_format {
            type_: CAP,
            ..Default::default()
        };
        // SAFETY: mplane variant.
        {
            let p = unsafe { sfmt.pix_mp() };
            p.width = got.width;
            p.height = got.height;
            p.pixelformat = uapi::V4L2_PIX_FMT_NV12;
            p.field = uapi::V4L2_FIELD_NONE;
            p.colorspace = got.colorspace;
            p.num_planes = 1;
        }
        dev.dev.set_format(&mut sfmt).ok()?;
        let mut gfmt = dev.dev.format(BufType::VideoCaptureMplane).ok()?;
        // SAFETY: mplane variant.
        let cap_fmt = *unsafe { gfmt.pix_mp() };
        if cap_fmt.num_planes != 1 {
            crate::test_support::report_skip("capture is not single-plane");
            return None;
        }
        let sizeimage = cap_fmt.plane_fmt[0].sizeimage as usize;

        let mut scratches = Vec::new();
        for _ in 0..depth {
            let rows = sizeimage.div_ceil(4096);
            let t = crate::test_support::dma_allocated(
                Tensor::<u8>::image(
                    4096,
                    rows,
                    PixelFormat::Grey,
                    Some(TensorMemory::DmaBuf),
                    edgefirst_tensor::CpuAccess::ReadWrite,
                ),
                "run_throughput capture DMA-BUF",
            )?;
            scratches.push(t);
        }
        let got_cap = m2m.capture_mut().request(Memory::DmaBuf, depth).ok()?;
        if got_cap < depth {
            eprintln!("  driver clamped CAPTURE buffers: {depth} -> {got_cap}");
        }
        m2m.capture().stream_on().ok()?;
        let queue_capture = |i: u32| {
            let t = &scratches[i as usize];
            m2m.capture().enqueue(
                i,
                &[Plane::DmaBuf {
                    fd: t.dmabuf().unwrap(),
                    length: t.capacity_bytes() as u32,
                    bytesused: 0,
                    data_offset: 0,
                }],
                None,
            )
        };

        // Fill both queues to the working depth.
        let live = depth.min(got_out).min(got_cap);
        for i in 0..live {
            queue_capture(i).ok()?;
        }
        for i in 1..live {
            m2m.output().enqueue(i, &coded, None).ok()?;
        }

        // Warm up, then measure: each completion requeues the same buffer pair.
        let warmup = 30usize;
        let mut t0 = Instant::now();
        for n in 0..(warmup + frames) {
            if n == warmup {
                t0 = Instant::now();
            }
            let Some(c) = dequeue_within(m2m.capture(), DECODE_TIMEOUT).ok()? else {
                eprintln!("  decode timeout at frame {n}");
                return None;
            };
            let o = dequeue_within(m2m.output(), DECODE_TIMEOUT).ok()??;
            m2m.output().enqueue(o.index, &coded, None).ok()?;
            queue_capture(c.index).ok()?;
        }
        let fps = frames as f64 / t0.elapsed().as_secs_f64();

        let _ = m2m.stream_off();
        drop(out_maps);
        let _ = m2m.capture_mut().free();
        let _ = m2m.output_mut().free();
        Some(fps)
    }

    /// On-target probe: hardware decode throughput (1280×720 4:2:0 to NV12)
    /// versus queue depth and context count.
    #[test]
    #[ignore = "on-target hardware probe; run with --ignored --nocapture on a JPEG M2M device"]
    fn probe_decode_throughput() {
        // Decoders the parallel arm keeps open at once.
        const CONTEXTS: [usize; 2] = [2, 4];
        let _sessions = crate::test_support::sessions::take(CONTEXTS[1]);
        let Some(jpeg) = testdata_file("zidane.jpg") else {
            crate::test_support::report_skip(
                "probe_decode_throughput - testdata not found (set EDGEFIRST_TESTDATA_DIR)",
            );
            return;
        };
        let frames = 300usize;

        for depth in [1u32, 2, 4] {
            let Some(dev) = device::probe() else {
                crate::test_support::report_skip(
                    "probe_decode_throughput - no v4l2 jpeg decoder on this host",
                );
                return;
            };
            match run_throughput(&dev, &jpeg, depth, frames) {
                Some(fps) => eprintln!("single context, depth {depth}: {fps:7.1} FPS"),
                None => eprintln!("single context, depth {depth}: failed"),
            }
        }

        // Parallel contexts: one fd per thread, depth 1 each.
        for contexts in CONTEXTS {
            let mut devs = Vec::new();
            for _ in 0..contexts {
                match device::probe() {
                    Some(d) => devs.push(d),
                    None => {
                        crate::test_support::report_skip(
                            "probe_decode_throughput - could not open a second context",
                        );
                        return;
                    }
                }
            }
            let t0 = std::time::Instant::now();
            std::thread::scope(|s| {
                for dev in &devs {
                    let jpeg = &jpeg;
                    s.spawn(move || {
                        if run_throughput(dev, jpeg, 1, frames).is_none() {
                            eprintln!("  parallel context failed");
                        }
                    });
                }
            });
            // The aggregate includes each thread's 30-frame warmup.
            let total = contexts * (frames + 30);
            let fps = total as f64 / t0.elapsed().as_secs_f64();
            eprintln!("{contexts} contexts, depth 1: {fps:7.1} FPS aggregate");
        }
    }

    /// Leaves `ctx` as a rebuild does when it fails after `STREAMON OUTPUT`:
    /// OUTPUT streaming with the JPEG queued, optionally a CAPTURE buffer
    /// requested, and no [`Stream`].
    fn leave_partial_setup(ctx: &mut V4l2Context, jpeg: &[u8], w: u32, h: u32, capture: bool) {
        let mut ofmt = uapi::v4l2_format {
            type_: uapi::V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE,
            ..Default::default()
        };
        // SAFETY: type_ selects the multi-planar variant.
        {
            let p = unsafe { ofmt.pix_mp() };
            p.width = w;
            p.height = h;
            p.pixelformat = uapi::V4L2_PIX_FMT_JPEG;
            p.field = uapi::V4L2_FIELD_NONE;
            p.num_planes = 1;
            p.plane_fmt[0].sizeimage = OUT_SIZE_FLOOR;
        }
        ctx.device.dev.set_format(&mut ofmt).expect("S_FMT OUTPUT");
        ctx.m2m
            .output_mut()
            .request(Memory::Mmap, 1)
            .expect("REQBUFS OUTPUT");
        let out_map = ctx.m2m.output().map(0).expect("mmap OUTPUT").remove(0);
        ctx.m2m.output().stream_on().expect("STREAMON OUTPUT");
        // SAFETY: the buffer was just allocated and has never been queued.
        let staged = stage_jpeg(unsafe { out_map.as_mut_slice() }, jpeg);
        assert!(ctx.queue_output(staged, "QBUF OUTPUT").is_ok());
        if capture {
            ctx.m2m
                .capture_mut()
                .request(Memory::DmaBuf, 1)
                .expect("REQBUFS CAPTURE");
        }
        assert!(ctx.stream.is_none());
    }

    /// A reset stops and frees the queues a failed rebuild left active, and the
    /// next decode succeeds on the hardware.
    #[test]
    fn v4l2_recovers_from_partial_setup() {
        let _sessions = crate::test_support::sessions::take(1);
        let Some(jpeg) = testdata_file("zidane.jpg") else {
            crate::test_support::report_skip("testdata not found (set EDGEFIRST_TESTDATA_DIR)");
            return;
        };
        let info = crate::peek_info(&jpeg).expect("peek zidane.jpg");
        let (w, h) = (info.width, info.height);

        for capture in [false, true] {
            let Some(dev) = device::probe() else {
                crate::test_support::report_skip("no v4l2 jpeg decoder on this host");
                return;
            };
            if dev.api != ApiVariant::MultiPlanar {
                crate::test_support::report_skip("v4l2 jpeg decoder is not multi-planar");
                return;
            }
            let mut ctx = V4l2Context::new(dev).expect("v4l2 context");
            leave_partial_setup(&mut ctx, &jpeg, w as u32, h as u32, capture);

            ctx.fail_reset();
            for (name, q) in [("OUTPUT", ctx.m2m.output()), ("CAPTURE", ctx.m2m.capture())] {
                assert!(
                    !q.is_streaming(),
                    "{name} still streaming (capture={capture})"
                );
                assert!(q.is_empty(), "{name} buffers not freed (capture={capture})");
            }

            let mut dst = Tensor::<u8>::image(
                w,
                h,
                PixelFormat::Nv12,
                Some(TensorMemory::Mem),
                edgefirst_tensor::CpuAccess::ReadWrite,
            )
            .expect("destination tensor");
            match ctx.decode::<u8>(&jpeg, &mut dst, PixelFormat::Nv12, w, h, w) {
                Ok(got) => assert_eq!((got.width, got.height), (w, h)),
                Err(DecodeErr::Reset(why) | DecodeErr::Unsupported(why)) => {
                    panic!("hardware decode after reset failed (capture={capture}): {why}")
                }
                Err(DecodeErr::Fatal(e)) => panic!("decode after reset (capture={capture}): {e}"),
            }
        }
    }
}
