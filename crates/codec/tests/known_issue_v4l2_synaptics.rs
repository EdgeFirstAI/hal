// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Probes of the Synaptics VPU drivers (`berlin-h1-venc`, `syna-v4g-vdec`)
//! behaviour the V4L2 codec backend works around.
//!
//! Each probe runs alone in its own process, with the workaround on or off
//! as `edgefirst_tensor::known_issue` selects, and skips unless
//! `VIDIOC_QUERYCAP` names a Synaptics VPU driver.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(all(target_os = "linux", feature = "v4l2"))]

use edgefirst_codec::video::{
    access_units, DecodeEvent, DecoderConfig, EncodedFrame, EncoderConfig, FrameOptions,
    H264Profile, VideoDecoder, VideoEncoder,
};
use edgefirst_codec::{capabilities, Codec, CodecError, Direction, Engine, Transfer};
use edgefirst_tensor::known_issue::probe::{self, Mode};
use edgefirst_tensor::{PixelFormat, Tensor, TensorDyn, TensorMemory};
use edgefirst_v4l2::device::Device;

#[path = "common/pictures.rs"]
mod pictures;
#[path = "common/reference.rs"]
mod reference;
#[path = "common/sessions.rs"]
mod sessions;

use pictures::{nv12, paint};

/// The `VIDIOC_QUERYCAP` driver name of the SL1680 H.264 encoder.
const H1_ENCODER: &str = "berlin-h1-venc";
/// The `VIDIOC_QUERYCAP` driver name of the SL1680 H.264 decoder.
const V4G_DECODER: &str = "syna-v4g-vdec";
/// The `VIDIOC_QUERYCAP` driver names of the SL1680 VPU nodes.
const VPU_DRIVERS: [&str; 2] = [H1_ENCODER, V4G_DECODER];
/// The `D` (a kernel oops occurred) bit of `/proc/sys/kernel/tainted`.
const TAINT_DIE: u64 = 1 << 7;

/// The node of the V4L2 H.264 encoder or decoder and its driver name, when
/// the driver is one of `drivers`; otherwise reports the skip and returns
/// `None`.
fn h264_node(direction: Direction, drivers: &[&str]) -> Option<(String, String)> {
    let role = match direction {
        Direction::Encode => "encoder",
        Direction::Decode => "decoder",
    };
    if !edgefirst_tensor::is_gpu_buffer_available() {
        probe::skip("no DMA-BUF heap");
        return None;
    }
    let Some(node) = capabilities()
        .unwrap()
        .into_iter()
        .find(|c| c.engine == Engine::V4l2 && c.codec == Codec::H264 && c.direction == direction)
        .map(|c| c.device)
    else {
        probe::skip(&format!("no V4L2 H.264 {role}"));
        return None;
    };
    let driver = match Device::open(&node) {
        Ok(dev) => dev.capabilities().driver.clone(),
        Err(e) => {
            probe::skip(&format!("{node} does not open: {e}"));
            return None;
        }
    };
    if !drivers.contains(&driver.as_str()) {
        probe::skip(&format!("the {role} {node} is driver {driver}"));
        return None;
    }
    probe::note(&format!("{role} {node} (driver {driver})"));
    Some((node, driver))
}

/// NAL unit types of the Annex B access unit `au`, in order.
fn nal_types(au: &[u8]) -> Vec<u8> {
    (0..au.len().saturating_sub(3))
        .filter(|&i| au[i..i + 3] == [0, 0, 1])
        .map(|i| au[i + 3] & 0x1f)
        .collect()
}

/// Whether `au` holds an IDR slice.
fn is_idr(au: &[u8]) -> bool {
    nal_types(au).contains(&5)
}

/// `profile_idc` of the first SPS in `au`.
fn sps_profile(au: &[u8]) -> Option<u8> {
    (0..au.len().saturating_sub(4))
        .find(|&i| au[i..i + 3] == [0, 0, 1] && au[i + 3] & 0x1f == 7)
        .map(|i| au[i + 4])
}

/// Encodes `frames` pictures of `src` with PTS `0..frames`, forcing a key
/// frame at index `forced`, and drains the encoder.
fn encode_frames(
    enc: &mut VideoEncoder,
    src: &TensorDyn,
    frames: usize,
    forced: Option<usize>,
) -> Result<Vec<EncodedFrame>, CodecError> {
    let mut out = Vec::new();
    for i in 0..frames {
        paint(src, i);
        let opts = FrameOptions {
            pts: i as u64,
            keyframe: forced == Some(i),
            ..FrameOptions::default()
        };
        out.extend(enc.encode(src, &opts)?);
    }
    out.extend(enc.flush()?);
    Ok(out)
}

/// The kernel taint flags.
fn taint() -> u64 {
    std::fs::read_to_string("/proc/sys/kernel/tainted")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/374
#[test]
#[ignore = "known-issue probe"]
fn known_issue_synaptics_vpu_dmabuf_import() {
    use edgefirst_v4l2::m2m::M2m;
    use edgefirst_v4l2::queue::{Memory, Plane};
    use edgefirst_v4l2::uapi;

    const SIZE: (u32, u32) = (640, 480);
    let _sessions = sessions::take(1);
    let Some((node, driver)) = h264_node(Direction::Encode, &VPU_DRIVERS) else {
        return;
    };

    if probe::mode() == Mode::On {
        let config = EncoderConfig::h264(SIZE.0, SIZE.1, PixelFormat::Nv12, 30.0);
        let mut enc = VideoEncoder::new(config).expect("encoder open");
        let created = enc.create_source().expect("create_source");
        for (what, src) in [
            ("create_source", created),
            ("default heap", nv12(SIZE.0 as usize, SIZE.1 as usize)),
        ] {
            let frames = encode_frames(&mut enc, &src, 3, None).expect("encode");
            assert_eq!(frames.len(), 3);
            probe::note(&format!(
                "{} access units from {what} sources, which reach the device by {:?}",
                frames.len(),
                enc.info().transfer
            ));
        }
        return;
    }

    let dev = Device::open(&node).expect("open the encoder");
    let Some(output) = dev
        .capabilities()
        .output_buf_type()
        .filter(|t| t.is_multiplanar())
    else {
        return probe::skip("the encoder has no multi-planar OUTPUT queue");
    };
    let mut fmt = dev.format(output).expect("VIDIOC_G_FMT");
    // SAFETY: the buffer type selects the union member.
    unsafe {
        let p = fmt.pix_mp();
        p.pixelformat = uapi::V4L2_PIX_FMT_NV12M;
        p.width = SIZE.0;
        p.height = SIZE.1;
        p.num_planes = 2;
    }
    dev.set_format(&mut fmt).expect("VIDIOC_S_FMT");
    // SAFETY: the buffer type selects the union member.
    let sizes: Vec<usize> = unsafe {
        let p = fmt.pix_mp();
        p.plane_fmt[..usize::from(p.num_planes)]
            .iter()
            .map(|pl| pl.sizeimage as usize)
            .collect()
    };
    let buffers: Vec<Tensor<u8>> = sizes
        .iter()
        .map(|&n| Tensor::<u8>::new(&[n], Some(TensorMemory::DmaBuf), None).expect("DMA-BUF"))
        .collect();
    let mut m2m = M2m::new(&dev, true).expect("V4L2 queues");
    m2m.output_mut()
        .request(Memory::DmaBuf, 1)
        .expect("VIDIOC_REQBUFS");
    let queued = {
        let planes = buffers
            .iter()
            .zip(&sizes)
            .map(|(b, &n)| {
                Ok(Plane::DmaBuf {
                    fd: b.dmabuf()?,
                    length: n as u32,
                    bytesused: n as u32,
                    data_offset: 0,
                })
            })
            .collect::<edgefirst_tensor::Result<Vec<_>>>()
            .expect("DMA-BUF fds");
        m2m.output().enqueue(0, &planes, None)
    };
    // The device closes without streaming; its queue is not set up again.
    drop(m2m);
    drop(dev);
    match queued {
        Ok(()) => probe::note(&format!("{driver} queued a DMA-BUF from a heap")),
        Err(e) => probe::bug(
            "dmabuf-import-refused",
            &format!("{driver}: VIDIOC_QBUF of a heap DMA-BUF on {node}: {e}"),
        ),
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/375
#[test]
#[ignore = "known-issue probe"]
fn known_issue_synaptics_h1_key_frames() {
    const FRAMES: usize = 60;
    const FORCED: usize = 10;
    let _sessions = sessions::take(1);
    if h264_node(Direction::Encode, &[H1_ENCODER]).is_none() {
        return;
    }
    let config = EncoderConfig::h264(640, 480, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let src = nv12(640, 480);
    let out = encode_frames(&mut enc, &src, FRAMES, Some(FORCED)).expect("encode");
    assert_eq!(out.len(), FRAMES, "one access unit per frame");

    let idrs: Vec<u64> = out
        .iter()
        .filter(|f| is_idr(&f.data))
        .map(|f| f.pts)
        .collect();
    probe::note(&format!("IDR PTS: {idrs:?}"));
    if !idrs.contains(&(FORCED as u64)) {
        let failure = format!("frame {FORCED} is not an IDR");
        if probe::mode() == Mode::Off {
            probe::bug("controls-ignored-while-streaming", &failure);
        }
        panic!("{failure}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/376
#[test]
#[ignore = "known-issue probe"]
fn known_issue_synaptics_h1_second_stream() {
    const FRAMES: usize = 5;
    let _sessions = sessions::take(1);
    if std::env::var("ALLOW_HANG").as_deref() != Ok("1") {
        return probe::skip("set ALLOW_HANG=1 to run a probe that can oops the kernel");
    }
    if h264_node(Direction::Encode, &[H1_ENCODER]).is_none() {
        return;
    }
    let before = taint();
    {
        let config = EncoderConfig::h264(640, 480, PixelFormat::Nv12, 30.0);
        let mut enc = VideoEncoder::new(config).expect("encoder open");
        let src = nv12(640, 480);
        for stream in 0..2 {
            let out = encode_frames(&mut enc, &src, FRAMES, None).expect("encode");
            assert_eq!(out.len(), FRAMES, "stream {stream}");
        }
    }
    let after = taint();
    probe::note(&format!(
        "kernel taint {before:#x} before, {after:#x} after"
    ));
    if before & TAINT_DIE == 0 && after & TAINT_DIE != 0 {
        let failure = "the kernel oopsed while two streams ran on one encoder";
        if probe::mode() == Mode::Off {
            probe::bug("second-stream-oops", failure);
        }
        panic!("{failure}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/377
#[test]
#[ignore = "known-issue probe"]
fn known_issue_synaptics_h1_baseline_only() {
    let _sessions = sessions::take(1);
    if h264_node(Direction::Encode, &[H1_ENCODER]).is_none() {
        return;
    }
    let mut config = EncoderConfig::h264(640, 480, PixelFormat::Nv12, 30.0);
    config.profile = Some(H264Profile::High);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let opened = enc.info().profile;
    let src = nv12(640, 480);
    let out = encode_frames(&mut enc, &src, 3, None).expect("encode");
    let profile = out.first().and_then(|f| sps_profile(&f.data));
    let reported = enc.info().profile;
    probe::note(&format!(
        "profile_idc {profile:?} for High (100); {opened:?} reported at open, {reported:?} after"
    ));
    let streamed = match profile {
        Some(66) => [H264Profile::Baseline, H264Profile::ConstrainedBaseline].as_slice(),
        Some(77) => &[H264Profile::Main],
        Some(100) => &[H264Profile::High],
        _ => &[],
    };
    assert!(
        reported.is_some_and(|p| streamed.contains(&p)),
        "{reported:?} reported for a stream with profile_idc {profile:?}"
    );
    if probe::mode() == Mode::On {
        assert_eq!(opened, None, "a profile reported before the first SPS");
        return;
    }
    if profile != Some(100) {
        let failure = format!("High was asked for and the SPS has profile_idc {profile:?}");
        if probe::mode() == Mode::Off {
            probe::bug("profile-not-applied", &failure);
        }
        panic!("{failure}");
    }
}

/// The offset and length of the longest run of at least `min` zero bytes
/// in `au`.
fn zero_run(au: &[u8], min: usize) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    let mut start = 0;
    for (i, &b) in au.iter().chain(std::iter::once(&1)).enumerate() {
        if b != 0 {
            let len = i - start;
            if len >= min && best.is_none_or(|(_, l)| len > l) {
                best = Some((start, len));
            }
            start = i + 1;
        }
    }
    best
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/387
#[test]
#[ignore = "known-issue probe"]
fn known_issue_synaptics_h1_dirty_capture_buffers() {
    const ENCODERS: usize = 10;
    const FRAMES: usize = 5;
    let _sessions = sessions::take(1);
    if h264_node(Direction::Encode, &[H1_ENCODER]).is_none() {
        return;
    }
    let mut corrupt = Vec::new();
    for run in 0..ENCODERS {
        let config = EncoderConfig::h264(640, 480, PixelFormat::Nv12, 30.0);
        let mut enc = VideoEncoder::new(config).expect("encoder open");
        let src = enc.create_source().expect("create_source");
        let out = encode_frames(&mut enc, &src, FRAMES, None).expect("encode");
        if enc.info().transfer != Transfer::ZeroCopy {
            return probe::skip("the encoder copies every source here");
        }
        assert_eq!(out.len(), FRAMES, "encoder {run}");
        for f in &out {
            if let Some((at, len)) = zero_run(&f.data, 16) {
                corrupt.push(format!(
                    "encoder {run} frame {}: {len} zero bytes at {at}",
                    f.pts
                ));
            }
        }
    }
    probe::note(&format!(
        "{} of {} access units hold a zero run",
        corrupt.len(),
        ENCODERS * FRAMES
    ));
    if !corrupt.is_empty() {
        let failure = corrupt.join("; ");
        if probe::mode() == Mode::Off {
            probe::bug("bitstream-zeroed", &failure);
        }
        panic!("{failure}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/378
#[test]
#[ignore = "known-issue probe"]
fn known_issue_synaptics_vdec_baseline_pictures() {
    const RUNS: usize = 10;
    const PICTURES: usize = 10;
    let _sessions = sessions::take(1);
    if h264_node(Direction::Decode, &[V4G_DECODER]).is_none() {
        return;
    }
    let stream = reference::testdata(reference::RESOLUTION_CHANGE_FILE);
    let units: Vec<&[u8]> = access_units(&stream).take(PICTURES).collect();
    let want = &reference::RESOLUTION_CHANGE[..PICTURES];

    let mut differing = 0;
    for run in 0..RUNS {
        let mut decoder = VideoDecoder::new(DecoderConfig::h264()).expect("decoder open");
        let mut hashes = Vec::new();
        let mut take = |events: Vec<DecodeEvent>| {
            for e in events {
                if let DecodeEvent::Frame(f) = e {
                    hashes.push(reference::picture_hash(f.tensor()));
                }
            }
        };
        for (pts, au) in units.iter().enumerate() {
            take(decoder.decode(au, pts as u64).expect("decode"));
        }
        take(decoder.flush().expect("flush"));
        assert_eq!(hashes.len(), PICTURES, "one picture per access unit");
        assert_eq!(
            hashes[0], want[0],
            "the IDR differs from the reference decode"
        );

        let wrong: Vec<usize> = (1..PICTURES).filter(|&n| hashes[n] != want[n]).collect();
        if !wrong.is_empty() {
            differing += 1;
            probe::note(&format!("run {run}: pictures {wrong:?} differ"));
        }
    }
    probe::note(&format!(
        "{differing} of {RUNS} decodes had pictures after the IDR that differ from the reference"
    ));
    if differing > 0 && probe::mode() == Mode::Off {
        probe::bug(
            "baseline-pictures-differ",
            &format!(
                "{differing} of {RUNS} decodes of a 640x480 Baseline stream had pictures after the IDR that differ from the reference"
            ),
        );
    }
}
