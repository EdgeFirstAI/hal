// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Probes of the MediaTek codec drivers (`mtk-jpeg`, `mtk-vcodec-enc`,
//! `mtk-vcodec-dec`) behaviour the V4L2 codec backends work around.
//!
//! Each probe runs alone in its own process, with the workaround on or off
//! as `edgefirst_tensor::known_issue` selects, and skips unless
//! `VIDIOC_QUERYCAP` names the MediaTek driver it probes. Test data comes
//! from `EDGEFIRST_TESTDATA_DIR`, or from the workspace `testdata/`
//! directory.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(all(target_os = "linux", feature = "v4l2"))]

use std::path::PathBuf;

use edgefirst_codec::video::{
    access_units, DecodeEvent, DecoderConfig, EncodedFrame, EncoderConfig, FrameOptions, H264Level,
    H264Profile, VideoDecoder, VideoEncoder,
};
use edgefirst_codec::{
    capabilities, peek_info, Codec, CodecError, Direction, Engine, ImageDecoder, ImageLoad,
    Transfer,
};
use edgefirst_tensor::known_issue::probe::{self, Mode};
use edgefirst_tensor::{CpuAccess, PixelFormat, Region, Tensor, TensorDyn, TensorMemory};
use edgefirst_v4l2::device::Device;

#[path = "common/pictures.rs"]
mod pictures;
#[path = "common/sessions.rs"]
mod sessions;

use pictures::{nv12, nv12_region, paint, psnr};

/// The prefix of the MediaTek JPEG decoder's `VIDIOC_QUERYCAP` driver name.
const MTK_JPEG: &str = "mtk-jpeg";
/// The MediaTek JPEG encoder's `VIDIOC_QUERYCAP` driver name.
const MTK_JPEG_ENC: &str = "mtk-jpeg-enc";
/// The MediaTek H.264 decoder's `VIDIOC_QUERYCAP` driver name.
const MTK_VDEC: &str = "mtk-vcodec-dec";
/// The MediaTek H.264 encoder's `VIDIOC_QUERYCAP` driver name.
const MTK_VENC: &str = "mtk-vcodec-enc";
/// The prefix of the `VIDIOC_QUERYCAP` card of the MediaTek H.264 encoder
/// built outside the kernel tree.
const MTK_VENC_CARD: &str = "platform:";
/// Pictures encoded before one drain: more than the V4L2 encoder's CAPTURE
/// buffers.
const JPEG_DRAIN_PICTURES: usize = 6;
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

/// The node of the V4L2 H.264 encoder, when its `VIDIOC_QUERYCAP` driver
/// name is [`MTK_VENC`] and its card begins with [`MTK_VENC_CARD`];
/// otherwise reports the skip and returns `None`.
fn venc_node() -> Option<String> {
    codec_node(Codec::H264, Direction::Encode, MTK_VENC, MTK_VENC_CARD)
}

/// The node of the V4L2 `codec` encoder or decoder in `direction`, when its
/// `VIDIOC_QUERYCAP` driver name is `driver` and its card begins with
/// `card`; otherwise reports the skip and returns `None`.
fn codec_node(codec: Codec, direction: Direction, driver: &str, card: &str) -> Option<String> {
    let Some(node) = capabilities()
        .unwrap()
        .into_iter()
        .find(|c| c.engine == Engine::V4l2 && c.codec == codec && c.direction == direction)
        .map(|c| c.device)
    else {
        probe::skip(&format!("no V4L2 {codec:?} {direction:?} device"));
        return None;
    };
    let (found, found_card) = Device::open(&node)
        .map(|d| {
            (
                d.capabilities().driver.clone(),
                d.capabilities().card.clone(),
            )
        })
        .unwrap_or_default();
    if found != driver || !found_card.starts_with(card) {
        probe::skip(&format!(
            "{node} is {found} ({found_card}), not {driver} ({card}...)"
        ));
        return None;
    }
    probe::note(&format!("{direction:?} {node} ({found}, {found_card})"));
    Some(node)
}

/// Encodes `count` frames of `src`, cropped to `crop` when given, and
/// drains the encoder.
fn encode_frames(
    enc: &mut VideoEncoder,
    src: &TensorDyn,
    count: usize,
    crop: Option<Region>,
) -> Vec<EncodedFrame> {
    let mut out = Vec::new();
    for i in 0..count {
        paint(src, i);
        let opts = FrameOptions {
            pts: i as u64,
            crop,
            ..FrameOptions::default()
        };
        out.extend(enc.encode(src, &opts).expect("encode"));
    }
    out.extend(enc.flush().expect("flush"));
    out
}

/// `profile_idc` and `level_idc` of the first SPS in `au`.
fn sps_profile_and_level(au: &[u8]) -> Option<(u8, u8)> {
    (0..au.len().saturating_sub(6))
        .find(|&i| au[i..i + 3] == [0, 0, 1] && au[i + 3] & 0x1f == 7)
        .map(|i| (au[i + 4], au[i + 6]))
}

/// Reads an H.264 RBSP bit by bit.
struct Bits {
    rbsp: Vec<u8>,
    pos: usize,
}

impl Bits {
    /// The RBSP of `nal` after its header byte, without emulation
    /// prevention bytes.
    fn new(nal: &[u8]) -> Self {
        let mut rbsp = Vec::with_capacity(nal.len());
        let mut zeros = 0;
        for &b in nal.iter().skip(1) {
            if zeros >= 2 && b == 3 {
                zeros = 0;
                continue;
            }
            zeros = if b == 0 { zeros + 1 } else { 0 };
            rbsp.push(b);
        }
        Self { rbsp, pos: 0 }
    }

    fn u(&mut self, n: usize) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.rbsp.get(self.pos / 8)?;
            v = (v << 1) | u32::from((byte >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        Some(v)
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.u(1)? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some((1u32 << zeros) - 1 + self.u(zeros)?)
    }

    fn se(&mut self) -> Option<i64> {
        let k = i64::from(self.ue()?);
        Some(if k % 2 == 1 { (k + 1) / 2 } else { -k / 2 })
    }

    fn skip_scaling_list(&mut self, size: usize) -> Option<()> {
        let (mut last, mut next) = (8i64, 8i64);
        for _ in 0..size {
            if next != 0 {
                next = (last + self.se()?).rem_euclid(256);
            }
            if next != 0 {
                last = next;
            }
        }
        Some(())
    }
}

/// `num_units_in_tick` and `time_scale` of the VUI timing of the first SPS
/// in `au`; `None` when it has none.
fn sps_vui_timing(au: &[u8]) -> Option<(u32, u32)> {
    let start = (0..au.len().saturating_sub(4))
        .find(|&i| au[i..i + 3] == [0, 0, 1] && au[i + 3] & 0x1f == 7)?;
    let mut b = Bits::new(&au[start + 3..]);
    let profile_idc = b.u(8)?;
    b.u(16)?;
    b.ue()?;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        let chroma_format_idc = b.ue()?;
        if chroma_format_idc == 3 {
            b.u(1)?;
        }
        b.ue()?;
        b.ue()?;
        b.u(1)?;
        if b.u(1)? == 1 {
            let lists = if chroma_format_idc == 3 { 12 } else { 8 };
            for i in 0..lists {
                if b.u(1)? == 1 {
                    b.skip_scaling_list(if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    b.ue()?;
    match b.ue()? {
        0 => {
            b.ue()?;
        }
        1 => {
            b.u(1)?;
            b.se()?;
            b.se()?;
            for _ in 0..b.ue()? {
                b.se()?;
            }
        }
        _ => {}
    }
    b.ue()?;
    b.u(1)?;
    b.ue()?;
    b.ue()?;
    if b.u(1)? == 0 {
        b.u(1)?;
    }
    b.u(1)?;
    if b.u(1)? == 1 {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    if b.u(1)? == 0 {
        return None;
    }
    if b.u(1)? == 1 && b.u(8)? == 255 {
        b.u(32)?;
    }
    if b.u(1)? == 1 {
        b.u(1)?;
    }
    if b.u(1)? == 1 {
        b.u(4)?;
        if b.u(1)? == 1 {
            b.u(24)?;
        }
    }
    if b.u(1)? == 1 {
        b.ue()?;
        b.ue()?;
    }
    if b.u(1)? == 0 {
        return None;
    }
    Some((b.u(32)?, b.u(32)?))
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/405
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_venc_zero_frame_rate() {
    let _sessions = sessions::take(1);
    if venc_node().is_none() {
        return;
    }
    let config = EncoderConfig::h264(1920, 1080, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let src = nv12(1920, 1080);
    let out = encode_frames(&mut enc, &src, 3, None);
    let timing = out.first().and_then(|f| sps_vui_timing(&f.data));
    probe::note(&format!(
        "30 fps asked for: VUI num_units_in_tick and time_scale {timing:?}"
    ));
    let rate = timing
        .filter(|&(tick, _)| tick != 0)
        .map(|(tick, scale)| f64::from(scale) / (2.0 * f64::from(tick)));
    if rate.is_none_or(|r| (r - 30.0).abs() > 0.01) {
        let failure = format!("30 fps was asked for and the VUI timing is {timing:?}");
        if probe::mode() == Mode::Off && timing.is_some_and(|(tick, _)| tick == 0) {
            probe::bug("zero-frame-rate", &failure);
        }
        panic!("{failure}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/406
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_venc_profile_override() {
    let _sessions = sessions::take(1);
    if venc_node().is_none() {
        return;
    }
    let mut config = EncoderConfig::h264(1920, 1080, PixelFormat::Nv12, 30.0);
    config.profile = Some(H264Profile::Baseline);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let src = nv12(1920, 1080);
    let out = encode_frames(&mut enc, &src, 3, None);
    let sps = out.first().and_then(|f| sps_profile_and_level(&f.data));
    probe::note(&format!(
        "profile_idc and level_idc {sps:?} for Baseline (66)"
    ));
    if sps.map(|(profile, _)| profile) != Some(66) {
        let failure = format!("Baseline was asked for and the SPS has {sps:?}");
        if probe::mode() == Mode::Off {
            probe::bug("profile-not-applied", &failure);
        }
        panic!("{failure}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/406
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_venc_level_floor() {
    let _sessions = sessions::take(1);
    if venc_node().is_none() {
        return;
    }
    let mut config = EncoderConfig::h264(1920, 1080, PixelFormat::Nv12, 30.0);
    config.level = Some(H264Level::L4_0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let opened = enc.info().level;
    let src = nv12(1920, 1080);
    let out = encode_frames(&mut enc, &src, 3, None);
    let streamed = enc.info().level;
    let sps = out.first().and_then(|f| sps_profile_and_level(&f.data));
    let set = match probe::mode() {
        Mode::On => 41,
        Mode::Off => 40,
    };
    probe::note(&format!(
        "level 4.0 asked for at 1920x1080, level_idc {set} set: profile_idc and level_idc \
         {sps:?}, level {opened:?} reported at open and {streamed:?} after"
    ));
    if sps.map(|(_, level)| level) != Some(set) {
        let failure = format!("level_idc {set} was set and the SPS has {sps:?}");
        if probe::mode() == Mode::Off {
            probe::bug("level-raised", &failure);
        }
        panic!("{failure}");
    }
    assert_eq!(
        opened, streamed,
        "the level reported at open is not the stream's"
    );
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/404
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_venc_padded_rows() {
    let _sessions = sessions::take(2);
    if venc_node().is_none() {
        return;
    }
    let crop = Region::new(0, 0, 640, 480);
    let mut enc = VideoEncoder::new(EncoderConfig::h264(640, 480, PixelFormat::Nv12, 30.0))
        .expect("encoder open");
    let src = nv12(1024, 480);
    paint(&src, 0);
    let want = nv12_region(&src, crop);
    let stride = src.effective_row_stride().unwrap_or(0);
    let out = encode_frames(&mut enc, &src, 3, Some(crop));
    let transfer = enc.info().transfer;
    let mut decoder = VideoDecoder::new(DecoderConfig::h264()).expect("decoder open");
    let mut events = Vec::new();
    for f in &out {
        events.extend(decoder.decode(&f.data, f.pts).expect("decode"));
    }
    events.extend(decoder.flush().expect("flush"));
    let got = events
        .into_iter()
        .find_map(|e| match e {
            DecodeEvent::Frame(f) => {
                let t = f.tensor();
                Some(nv12_region(
                    t,
                    Region::new(0, 0, t.width().unwrap(), t.height().unwrap()),
                ))
            }
            DecodeEvent::Reconfigured(_) => None,
        })
        .expect("a decoded picture");
    let db = psnr(&want, &got);
    probe::note(&format!(
        "640x480 crop of {stride}-byte rows: {transfer:?}, {db:.1} dB"
    ));
    if probe::mode() == Mode::On {
        assert_eq!(transfer, Transfer::ZeroCopy, "the padded source was copied");
    }
    if db <= 30.0 {
        let failure = format!("the decoded picture is {db:.1} dB from the source");
        if probe::mode() == Mode::Off {
            probe::bug("rows-misread", &failure);
        }
        panic!("{failure}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/403
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_vdec_source_change_without_last() {
    let _sessions = sessions::take(1);
    if codec_node(Codec::H264, Direction::Decode, MTK_VDEC, "").is_none() {
        return;
    }
    let stream = testdata("h264_resolution_change.h264");
    let mut decoder = VideoDecoder::new(DecoderConfig::h264()).expect("decoder open");
    let mut sizes = Vec::new();
    let mut pictures = 0;
    let mut record = |events: Vec<DecodeEvent>| {
        for event in events {
            match event {
                DecodeEvent::Frame(_) => pictures += 1,
                DecodeEvent::Reconfigured(info) => sizes.push((info.width, info.height)),
            }
        }
    };
    let mut failure = None;
    for (n, au) in access_units(&stream).enumerate() {
        match decoder.decode(au, n as u64) {
            Ok(events) => record(events),
            Err(e) => {
                failure = Some(format!("access unit {n}: {e}"));
                break;
            }
        }
    }
    if failure.is_none() {
        match decoder.flush() {
            Ok(events) => record(events),
            Err(e) => failure = Some(format!("flush: {e}")),
        }
    }
    probe::note(&format!("formats {sizes:?}, {pictures} pictures"));
    if failure.is_none() && (sizes != [(640, 480), (1280, 720)] || pictures != 20) {
        failure = Some(format!("formats {sizes:?} and {pictures} pictures"));
    }
    if let Some(failure) = failure {
        if probe::mode() == Mode::Off {
            probe::bug("no-last-buffer", &failure);
        }
        panic!("{failure}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/407
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_jpeg_enc_full_last_buffer() {
    let _sessions = sessions::take(1);
    if codec_node(Codec::Mjpeg, Direction::Encode, MTK_JPEG_ENC, "").is_none() {
        return;
    }
    let config = EncoderConfig::new(Codec::Mjpeg, 640, 480, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let src = nv12(640, 480);
    let mut failure = None;
    let mut extra = None;
    for count in [3, JPEG_DRAIN_PICTURES] {
        let out = encode_frames(&mut enc, &src, count, None);
        let sizes: Vec<usize> = out.iter().map(|f| f.data.len()).collect();
        let pts: Vec<u64> = out.iter().map(|f| f.pts).collect();
        let found = format!(
            "{count} pictures encoded to {} frames of {sizes:?} bytes, pts {pts:?}",
            out.len()
        );
        probe::note(&found);
        let pictures = &out[..out.len().min(count)];
        let complete = pictures.len() == count
            && pictures.iter().all(|f| f.data.starts_with(&[0xff, 0xd8]))
            && pictures.iter().map(|f| f.pts).eq(0..count as u64);
        if !complete || out.len() > count + 1 {
            failure.get_or_insert(found);
        } else if out.len() == count + 1 {
            extra.get_or_insert(found);
        }
    }
    if let Some(failure) = failure {
        panic!("{failure}");
    }
    if let Some(extra) = extra {
        if probe::mode() == Mode::Off {
            probe::bug("empty-last-picture", &extra);
        }
        panic!("{extra}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/408
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_jpeg_enc_stopped_after_drain() {
    let _sessions = sessions::take(1);
    if codec_node(Codec::Mjpeg, Direction::Encode, MTK_JPEG_ENC, "").is_none() {
        return;
    }
    let config = EncoderConfig::new(Codec::Mjpeg, 640, 480, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let src = nv12(640, 480);
    let first = encode_frames(&mut enc, &src, 3, None).len();
    let mut second = 0;
    let mut failure = None;
    let mut stopped = false;
    for i in 0..3 {
        paint(&src, i);
        let opts = FrameOptions {
            pts: i as u64,
            ..FrameOptions::default()
        };
        match enc.encode(&src, &opts) {
            Ok(frame) => second += usize::from(frame.is_some()),
            Err(e) => {
                stopped = i == 0 && matches!(e, CodecError::Timeout(_));
                failure = Some(format!("picture {i} after a drain: {e}"));
                break;
            }
        }
    }
    if failure.is_none() {
        match enc.flush() {
            Ok(frames) => second += frames.len(),
            Err(e) => failure = Some(format!("second drain: {e}")),
        }
    }
    probe::note(&format!(
        "3 pictures encoded to {first} frames, then to {second} after the drain"
    ));
    if failure.is_none() && second != 3 {
        failure = Some(format!(
            "3 pictures after a drain encoded to {second} frames"
        ));
    }
    if let Some(failure) = failure {
        if stopped && probe::mode() == Mode::Off {
            probe::bug("stopped-after-drain", &failure);
        }
        panic!("{failure}");
    }
}
