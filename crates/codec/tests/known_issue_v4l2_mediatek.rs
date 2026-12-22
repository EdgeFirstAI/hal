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

/// The node of the V4L2 H.264 encoder or decoder in `direction`, when its
/// `VIDIOC_QUERYCAP` driver name is `driver`; otherwise reports the skip
/// and returns `None`.
fn h264_node(direction: Direction, driver: &str) -> Option<String> {
    codec_node(Codec::H264, direction, driver)
}

/// The node of the V4L2 `codec` encoder or decoder in `direction`, when its
/// `VIDIOC_QUERYCAP` driver name is `driver`; otherwise reports the skip
/// and returns `None`.
fn codec_node(codec: Codec, direction: Direction, driver: &str) -> Option<String> {
    let Some(node) = capabilities()
        .unwrap()
        .into_iter()
        .find(|c| c.engine == Engine::V4l2 && c.codec == codec && c.direction == direction)
        .map(|c| c.device)
    else {
        probe::skip(&format!("no V4L2 {codec:?} {direction:?} device"));
        return None;
    };
    let found = Device::open(&node)
        .map(|d| d.capabilities().driver.clone())
        .unwrap_or_default();
    if found != driver {
        probe::skip(&format!("{node} is {found}, not {driver}"));
        return None;
    }
    probe::note(&format!("{direction:?} {node} ({found})"));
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

// known-issue: https://github.com/EdgeFirstAI/hal/issues/9993
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_venc_early_frame_interval() {
    let _sessions = sessions::take(1);
    if h264_node(Direction::Encode, MTK_VENC).is_none() {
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

// known-issue: https://github.com/EdgeFirstAI/hal/issues/9994
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_venc_level_floor() {
    let _sessions = sessions::take(1);
    if h264_node(Direction::Encode, MTK_VENC).is_none() {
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

// known-issue: https://github.com/EdgeFirstAI/hal/issues/9992
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_venc_padded_rows() {
    let _sessions = sessions::take(2);
    if h264_node(Direction::Encode, MTK_VENC).is_none() {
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

// known-issue: https://github.com/EdgeFirstAI/hal/issues/9991
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_vdec_source_change_without_last() {
    let _sessions = sessions::take(1);
    if h264_node(Direction::Decode, MTK_VDEC).is_none() {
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

// known-issue: https://github.com/EdgeFirstAI/hal/issues/9995
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mtk_jpeg_enc_full_last_buffer() {
    let _sessions = sessions::take(1);
    if codec_node(Codec::Mjpeg, Direction::Encode, MTK_JPEG_ENC).is_none() {
        return;
    }
    let config = EncoderConfig::new(Codec::Mjpeg, 640, 480, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let src = nv12(640, 480);
    let out = encode_frames(&mut enc, &src, 3, None);
    let sizes: Vec<usize> = out.iter().map(|f| f.data.len()).collect();
    probe::note(&format!(
        "3 pictures encoded to {} frames of {sizes:?} bytes",
        out.len()
    ));
    if out.len() != 3 || !out.iter().all(|f| f.data.starts_with(&[0xff, 0xd8])) {
        let failure = format!("3 pictures encoded to frames of {sizes:?} bytes");
        if probe::mode() == Mode::Off {
            probe::bug("empty-last-picture", &failure);
        }
        panic!("{failure}");
    }
}
