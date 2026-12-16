// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Hardware H.264 decoding. Each test skips (prints `SKIPPED` and passes)
//! where there is no decoder or no GPU buffer allocator (a DMA-BUF heap on
//! Linux, D3D11 on Windows); under `HAL_TEST_REQUIRE_DMA=1` a missing one
//! fails instead.
//!
//! The expected pictures are FNV-1a hashes of the visible NV12 bytes of
//! each frame as FFmpeg decodes the fixture, in presentation order.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use std::collections::{BTreeSet, VecDeque};

use edgefirst_codec::video::{
    access_units, DecodeEvent, DecodedFrame, DecoderConfig, EncodedFrame, EncoderConfig,
    FrameOptions, OutputMemory, OutputPool, StreamInfo, VideoDecoder, VideoEncoder,
};
use edgefirst_codec::{CodecError, Engine, Transfer, UnsupportedFeature};
use edgefirst_tensor::{CpuAccess, DType, PixelFormat, Tensor, TensorDyn, TensorMemory};

#[path = "common/pictures.rs"]
mod pictures;

#[path = "common/reference.rs"]
mod reference;
#[path = "common/sessions.rs"]
mod sessions;

use reference::{
    picture_hash, testdata, RESOLUTION_CHANGE, RESOLUTION_CHANGE_FILE, RESOLUTION_CHANGE_IDRS,
};

/// 30 frames of 1920x1080 Main profile with two B-frames between
/// references, GOP 15 (x264).
const MAIN_BFRAMES_FILE: &str = "h264_1080p_main_bframes.h264";
const MAIN_BFRAMES: [u64; 30] = [
    0xe698161fa65c8ba0,
    0xebee7174dbd0f4ea,
    0x449a6be07244aa1e,
    0xfb84ac037ed6298a,
    0x752ac1e45bf5f0f3,
    0xfc35c4efc08f4c18,
    0x1b4b83d9550bbf65,
    0xe1de97bb9ce7db1a,
    0xf560120fa345fcf6,
    0x6833f0bc3775b3c0,
    0x13b65ff0196c8f15,
    0x4cb9d98534a27bc7,
    0x215f2d77b2e3e0a5,
    0x37441abb43470f1d,
    0x5b496a4034f56bb9,
    0x558e34e748e5c5f4,
    0x5c4565ddc5d790d5,
    0x74b87442b09bfc40,
    0xcadde80e7d9c6ffa,
    0x49d0f4f1eaee590f,
    0x2d0d686dc82985a5,
    0x4c6218456542c034,
    0xabdf2c86ce62ab06,
    0x16d1a44710bf7825,
    0x36d5ba765e4ce5e5,
    0x11d38007e9f18d97,
    0x4b71086dd31eeeb7,
    0x109076f44515bc97,
    0xbf245f700c3506d2,
    0x9af53f3a1e11ce92,
];

/// Encodes `src`. On VideoToolbox, submits it again while the encoder
/// refuses it with [`CodecError::Timeout`].
fn encode(
    enc: &mut VideoEncoder,
    src: &TensorDyn,
    opts: &FrameOptions,
) -> Result<Option<EncodedFrame>, CodecError> {
    let vt = enc.info().engine == Engine::VideoToolbox;
    encode_retry::retry(
        || enc.encode(src, opts),
        |e| vt && matches!(e, CodecError::Timeout(_)),
    )
}

#[path = "support/encode_retry.rs"]
mod encode_retry;

fn skip(test: &str, why: &str) {
    use std::io::Write;
    let _ = writeln!(&mut std::io::stderr(), "WARNING: SKIPPED: {test} - {why}");
}

/// The DMA require gate: a skip here fails under `HAL_TEST_REQUIRE_DMA=1`.
#[path = "../../tensor/tests/support/dma_require.rs"]
mod dma_require;

/// Opens a decoder, or `None` (after printing why) when the platform has
/// none.
fn open(test: &str, config: DecoderConfig) -> Option<VideoDecoder> {
    let _ = env_logger::builder().is_test(true).try_init();
    if !dma_require::available_or_skip(edgefirst_tensor::is_gpu_buffer_available(), test) {
        return None;
    }
    match VideoDecoder::new(config) {
        Ok(d) => Some(d),
        Err(CodecError::NoDevice(why)) => {
            skip(test, &why);
            None
        }
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
        Err(e @ CodecError::Unsupported(UnsupportedFeature::DmaBufImport)) => {
            skip(test, &e.to_string());
            None
        }
        Err(e) => panic!("decoder open failed: {e}"),
    }
}

/// Whether the decoder copies pictures into a provided pool, which then holds
/// NV12 images of the stream's size.
fn copies_into_provided_pools() -> bool {
    cfg!(any(windows, target_os = "macos", target_os = "ios"))
}

/// `n` buffers for a provided pool that holds `w`x`h` pictures. A device
/// that decodes in place takes multiplane NV12 tensors of two DMA-BUFs: a
/// device that writes one buffer uses the first, sized for a whole padded
/// picture, and one that writes chroma to a buffer of its own (`NV12M` or
/// `MM21`) uses both. Where pictures are copied into the pool, each is an
/// NV12 image of exactly
/// that size.
fn provided_pool(n: usize, (w, h): (usize, usize)) -> Vec<TensorDyn> {
    (0..n)
        .map(|_| {
            if copies_into_provided_pools() {
                TensorDyn::image(
                    w,
                    h,
                    PixelFormat::Nv12,
                    DType::U8,
                    Some(TensorMemory::DmaBuf),
                    CpuAccess::ReadWrite,
                )
                .unwrap()
            } else {
                let (stride, rows) = (w.next_multiple_of(128), h.next_multiple_of(32));
                let luma = pool_buffer(&[rows * 2, stride]);
                let chroma = pool_buffer(&[rows, stride]);
                TensorDyn::from(Tensor::from_planes(luma, chroma, PixelFormat::Nv12).unwrap())
            }
        })
        .collect()
}

/// A DMA-BUF of `shape` bytes for a provided pool.
fn pool_buffer(shape: &[usize]) -> Tensor<u8> {
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/374
    #[cfg(all(target_os = "linux", feature = "v4l2"))]
    if let Ok(heap) = dma_heap::Heap::new(dma_heap::HeapKind::Custom(
        "/dev/dma_heap/CMA-CUST-reserved".into(),
    )) {
        let fd = heap.allocate(shape.iter().product()).unwrap();
        return Tensor::<u8>::from_fd(fd, shape, None).unwrap();
    }
    Tensor::<u8>::new(shape, Some(TensorMemory::DmaBuf), None).unwrap()
}

/// Everything a decode run produced.
#[derive(Default)]
struct Run {
    hashes: Vec<u64>,
    pts: Vec<u64>,
    sizes: Vec<(usize, usize)>,
    infos: Vec<StreamInfo>,
    corrupted: usize,
}

impl Run {
    fn frame(&mut self, f: &DecodedFrame) {
        let t = f.tensor();
        assert!(
            matches!(t.format(), Some(PixelFormat::Nv12 | PixelFormat::Mm21)),
            "{:?}",
            t.format()
        );
        assert_eq!(
            t.memory(),
            TensorMemory::DmaBuf,
            "frames are DMA-BUF tensors"
        );
        self.hashes.push(picture_hash(t));
        self.pts.push(f.pts());
        self.sizes.push((t.width().unwrap(), t.height().unwrap()));
        self.corrupted += usize::from(f.corrupted());
    }

    /// Records `events`, returning the frames for the caller to hold or
    /// drop.
    fn events(&mut self, events: Vec<DecodeEvent>) -> Vec<DecodedFrame> {
        let mut frames = Vec::new();
        for e in events {
            match e {
                DecodeEvent::Frame(f) => {
                    self.frame(&f);
                    frames.push(f);
                }
                DecodeEvent::Reconfigured(info) => self.infos.push(info),
            }
        }
        frames
    }
}

/// Decodes `stream` access unit by access unit, tagging each with its
/// index, then flushes.
fn decode_all(decoder: &mut VideoDecoder, stream: &[u8], run: &mut Run, first_pts: u64) -> usize {
    let mut n = 0;
    for au in access_units(stream) {
        run.events(decoder.decode(au, first_pts + n as u64).expect("decode"));
        n += 1;
    }
    run.events(decoder.flush().expect("flush"));
    n
}

/// Compares the pictures of `run` with a reference decode, all of them, or
/// on a decoder whose inter-predicted pictures differ from run to run the
/// IDRs (`idrs`) exactly and the others as a note.
fn assert_pictures(decoder: &VideoDecoder, run: &Run, reference: &[u64], idrs: &[usize]) {
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/378
    if decoder_driver(decoder).as_deref() == Some("syna-v4g-vdec")
        && !edgefirst_tensor::known_issue::workaround_off(378)
    {
        assert_eq!(
            run.hashes.len(),
            reference.len(),
            "one picture per access unit"
        );
        for (n, (got, want)) in run.hashes.iter().zip(reference).enumerate() {
            if got != want {
                assert!(
                    !idrs.contains(&n),
                    "IDR picture {n} differs from the reference decode"
                );
                eprintln!("known-issue 378: picture {n} differs");
            }
        }
        return;
    }
    assert_eq!(
        run.hashes, reference,
        "pictures differ from the reference decode"
    );
}

/// The `VIDIOC_QUERYCAP` driver name of a V4L2 decoder's node.
#[cfg(all(target_os = "linux", feature = "v4l2"))]
fn decoder_driver(decoder: &VideoDecoder) -> Option<String> {
    if decoder.engine() != Engine::V4l2 {
        return None;
    }
    let dev = edgefirst_v4l2::device::Device::open(decoder.device()).ok()?;
    Some(dev.capabilities().driver.clone())
}

#[cfg(not(all(target_os = "linux", feature = "v4l2")))]
fn decoder_driver(_decoder: &VideoDecoder) -> Option<String> {
    None
}

/// Every PTS in `first..first + n` came back exactly once.
fn assert_each_pts_once(pts: &[u64], first: u64, n: usize) {
    let got: BTreeSet<u64> = pts.iter().copied().collect();
    assert_eq!(got.len(), pts.len(), "a PTS came back twice: {pts:?}");
    assert_eq!(got, (first..first + n as u64).collect(), "PTS: {pts:?}");
}

#[test]
fn decodes_main_profile_with_b_frames_exactly() {
    let _sessions = sessions::take(1);
    let Some(mut decoder) = open(
        "decodes_main_profile_with_b_frames_exactly",
        DecoderConfig::h264(),
    ) else {
        return;
    };
    let stream = testdata(MAIN_BFRAMES_FILE);
    let mut run = Run::default();
    let units = decode_all(&mut decoder, &stream, &mut run, 0);

    assert_eq!(units, MAIN_BFRAMES.len());
    assert_eq!(run.hashes.len(), units, "one picture per access unit");
    assert_eq!(
        run.hashes, MAIN_BFRAMES,
        "pictures differ from the reference decode"
    );
    assert_each_pts_once(&run.pts, 0, units);
    assert_eq!(run.corrupted, 0);

    assert_eq!(run.infos.len(), 1, "one format: {:?}", run.infos);
    let info = &run.infos[0];
    assert_eq!((info.width, info.height), (1920, 1080));
    assert!(
        info.coded_height >= 1080 && info.coded_height % 16 == 0,
        "{info:?}"
    );
    assert!(
        matches!(info.format, PixelFormat::Nv12 | PixelFormat::Mm21),
        "{info:?}"
    );
    assert_eq!(decoder.stream_info(), Some(info));
}

#[test]
fn follows_a_mid_stream_resolution_change() {
    let _sessions = sessions::take(1);
    let Some(mut decoder) = open(
        "follows_a_mid_stream_resolution_change",
        DecoderConfig::h264(),
    ) else {
        return;
    };
    let stream = testdata(RESOLUTION_CHANGE_FILE);
    let mut run = Run::default();
    let units = decode_all(&mut decoder, &stream, &mut run, 0);

    assert_eq!(run.hashes.len(), units);
    assert_pictures(&decoder, &run, &RESOLUTION_CHANGE, &RESOLUTION_CHANGE_IDRS);
    let sizes: Vec<(usize, usize)> = run.infos.iter().map(|i| (i.width, i.height)).collect();
    assert_eq!(sizes, vec![(640, 480), (1280, 720)]);
    assert!(run.sizes[..10].iter().all(|&s| s == (640, 480)));
    assert!(run.sizes[10..].iter().all(|&s| s == (1280, 720)));
    assert_each_pts_once(&run.pts, 0, units);
}

#[test]
fn decodes_into_a_provided_pool() {
    let _sessions = sessions::take(1);
    if !dma_require::available_or_skip(
        edgefirst_tensor::is_gpu_buffer_available(),
        "decodes_into_a_provided_pool",
    ) {
        return;
    }
    let pool = provided_pool(12, (1920, 1080));
    let config = DecoderConfig::h264().with_output(OutputPool::Provided(pool));
    let Some(mut decoder) = open("decodes_into_a_provided_pool", config) else {
        return;
    };
    let mut run = Run::default();
    let units = decode_all(&mut decoder, &testdata(MAIN_BFRAMES_FILE), &mut run, 0);
    assert_eq!(run.hashes.len(), units);
    assert_eq!(run.hashes, MAIN_BFRAMES);
    assert_eq!(run.infos[0].buffers, 12);
    assert_eq!(run.infos[0].memory, OutputMemory::Imported);
    let engine = decoder.engine();
    assert_eq!(run.infos[0].engine, engine);
    // V4L2 decodes into the pool; Media Foundation copies each picture out
    // of its decoder, on the GPU when it decodes there (DXVA); VideoToolbox
    // copies each on the CPU.
    let transfer = match engine {
        Engine::MediaFoundation if decoder.device().contains("DXVA") => Transfer::GpuCopy,
        Engine::MediaFoundation | Engine::VideoToolbox => Transfer::CpuCopy,
        _ => Transfer::ZeroCopy,
    };
    assert_eq!(run.infos[0].transfer, transfer);
}

#[test]
fn frames_held_across_a_resolution_change_keep_their_provided_buffers() {
    let _sessions = sessions::take(1);
    let test = "frames_held_across_a_resolution_change_keep_their_provided_buffers";
    if !dma_require::available_or_skip(edgefirst_tensor::is_gpu_buffer_available(), test) {
        return;
    }
    if copies_into_provided_pools() {
        return skip(
            test,
            "a provided pool holds pictures of one size where the decoder copies into it",
        );
    }
    let pool = provided_pool(14, (1920, 1080));
    let config = DecoderConfig::h264().with_output(OutputPool::Provided(pool));
    let Some(mut decoder) = open(test, config) else {
        return;
    };
    // Hold the last pictures of the old format across the change.
    const HOLD: usize = 3;
    let mut held: VecDeque<(DecodedFrame, u64)> = VecDeque::new();
    let mut changed = false;
    let mut frames = 0;
    let mut take = |events: Vec<DecodeEvent>| {
        for e in events {
            let DecodeEvent::Frame(f) = e else { continue };
            frames += 1;
            changed |= f.tensor().width() != Some(640);
            if !changed {
                let hash = picture_hash(f.tensor());
                held.push_back((f, hash));
                if held.len() > HOLD {
                    held.pop_front();
                }
            }
        }
    };
    let stream = testdata(RESOLUTION_CHANGE_FILE);
    for (i, au) in access_units(&stream).enumerate() {
        take(decoder.decode(au, i as u64).expect("decode"));
    }
    take(decoder.flush().expect("flush"));
    assert_eq!(frames, RESOLUTION_CHANGE.len());
    assert_eq!(held.len(), HOLD);
    for (f, hash) in &held {
        assert_eq!(f.tensor().width(), Some(640));
        assert_eq!(
            picture_hash(f.tensor()),
            *hash,
            "picture {} was overwritten",
            f.pts()
        );
    }
}

#[test]
fn rejects_a_provided_pool_too_small_for_the_stream() {
    let _sessions = sessions::take(1);
    if !dma_require::available_or_skip(
        edgefirst_tensor::is_gpu_buffer_available(),
        "rejects_a_provided_pool_too_small_for_the_stream",
    ) {
        return;
    }
    let pool: Vec<TensorDyn> = if copies_into_provided_pools() {
        provided_pool(8, (640, 480))
    } else {
        (0..8)
            .map(|_| TensorDyn::from(pool_buffer(&[4096])))
            .collect()
    };
    let config = DecoderConfig::h264().with_output(OutputPool::Provided(pool));
    let Some(mut decoder) = open("rejects_a_provided_pool_too_small_for_the_stream", config) else {
        return;
    };
    let stream = testdata(MAIN_BFRAMES_FILE);
    let err = access_units(&stream)
        .enumerate()
        .find_map(|(i, au)| decoder.decode(au, i as u64).err())
        .expect("the pool cannot hold 1080p pictures");
    assert!(matches!(err, CodecError::InvalidConfig(_)), "{err}");
}

/// A pool of 40 held frames is either granted in full or refused.
#[test]
fn a_pool_the_device_cannot_cover_is_refused() {
    let _sessions = sessions::take(1);
    let count = 40;
    let Some(mut decoder) = open(
        "a_pool_the_device_cannot_cover_is_refused",
        DecoderConfig::h264().with_output(OutputPool::Allocate { count }),
    ) else {
        return;
    };
    let stream = testdata(MAIN_BFRAMES_FILE);
    for (i, au) in access_units(&stream).enumerate() {
        match decoder.decode(au, i as u64) {
            Ok(events) => {
                for event in events {
                    if let DecodeEvent::Reconfigured(info) = event {
                        assert!(
                            info.buffers > count,
                            "{} buffers cannot let the caller hold {count} frames",
                            info.buffers
                        );
                        return;
                    }
                }
            }
            Err(CodecError::InvalidConfig(why)) => {
                assert!(why.contains("granted"), "{why}");
                return;
            }
            Err(e) => panic!("{e}"),
        }
    }
    panic!("the stream never reported its format");
}

#[test]
fn a_small_pool_recycles_dropped_frames() {
    let _sessions = sessions::take(1);
    let Some(mut decoder) = open(
        "a_small_pool_recycles_dropped_frames",
        DecoderConfig::h264().with_output(OutputPool::Allocate { count: 1 }),
    ) else {
        return;
    };
    // A count of 1: hold one frame while decoding the next.
    let mut held = None;
    let mut run = Run::default();
    let stream = testdata(MAIN_BFRAMES_FILE);
    for (i, au) in access_units(&stream).enumerate() {
        let frames = run.events(decoder.decode(au, i as u64).expect("decode"));
        if let Some(last) = frames.into_iter().last() {
            held = Some(last);
        }
    }
    drop(held);
    run.events(decoder.flush().unwrap());
    assert_eq!(run.hashes, MAIN_BFRAMES);
    assert!(
        run.infos[0].buffers < MAIN_BFRAMES.len(),
        "the pool ({}) must be smaller than the stream to show reuse",
        run.infos[0].buffers
    );
}

#[test]
fn a_pool_with_nothing_to_spare_still_returns_every_picture() {
    let _sessions = sessions::take(1);
    let Some(mut decoder) = open(
        "a_pool_with_nothing_to_spare_still_returns_every_picture",
        DecoderConfig::h264().with_output(OutputPool::Allocate { count: 0 }),
    ) else {
        return;
    };
    // The caller drops every frame at once.
    let mut run = Run::default();
    decode_all(&mut decoder, &testdata(MAIN_BFRAMES_FILE), &mut run, 0);
    assert_eq!(run.hashes, MAIN_BFRAMES);
}

#[test]
fn holding_every_frame_exhausts_the_pool_until_frames_are_dropped() {
    let _sessions = sessions::take(1);
    let Some(mut decoder) = open(
        "holding_every_frame_exhausts_the_pool_until_frames_are_dropped",
        DecoderConfig::h264().with_output(OutputPool::Allocate { count: 2 }),
    ) else {
        return;
    };
    let stream = testdata(MAIN_BFRAMES_FILE);
    let mut run = Run::default();
    let mut held: Vec<DecodedFrame> = Vec::new();
    let mut exhausted = 0;
    for (i, au) in access_units(&stream).enumerate() {
        let events = match decoder.decode(au, i as u64) {
            Ok(events) => events,
            Err(CodecError::PoolExhausted { held: h, pool }) => {
                exhausted += 1;
                assert!(h > 0 && h <= pool, "{h} of {pool}");
                assert!(held.len() >= h, "the caller holds {} frames", held.len());
                // Drop the frames, then decode the same access unit again.
                held.clear();
                decoder
                    .decode(au, i as u64)
                    .expect("decodes once frames are dropped")
            }
            Err(e) => panic!("decode: {e}"),
        };
        held.extend(run.events(events));
    }
    held.clear();
    run.events(decoder.flush().unwrap());
    assert!(
        exhausted > 0,
        "a pool of {} never ran out",
        run.infos[0].buffers
    );
    assert_eq!(run.hashes, MAIN_BFRAMES, "no picture lost or repeated");
}

#[test]
fn decodes_again_after_a_flush() {
    let _sessions = sessions::take(1);
    let Some(mut decoder) = open("decodes_again_after_a_flush", DecoderConfig::h264()) else {
        return;
    };
    let stream = testdata(MAIN_BFRAMES_FILE);
    let mut first = Run::default();
    let n = decode_all(&mut decoder, &stream, &mut first, 0);
    let mut second = Run::default();
    decode_all(&mut decoder, &stream, &mut second, 1000);
    assert_eq!(first.hashes, MAIN_BFRAMES);
    assert_eq!(
        second.hashes, MAIN_BFRAMES,
        "the stream decodes the same after a flush"
    );
    assert_each_pts_once(&second.pts, 1000, n);
}

#[test]
fn decodes_what_the_hardware_encoder_produces() {
    let _sessions = sessions::take(2);
    let test = "decodes_what_the_hardware_encoder_produces";
    if !dma_require::available_or_skip(edgefirst_tensor::is_gpu_buffer_available(), test) {
        return;
    }
    let (w, h) = (640, 480);
    let mut encoder = match VideoEncoder::new(EncoderConfig::h264(
        w as u32,
        h as u32,
        PixelFormat::Nv12,
        30.0,
    )) {
        Ok(e) => e,
        Err(CodecError::NoDevice(why)) => return skip(test, &why),
        Err(e) => panic!("encoder open failed: {e}"),
    };
    let info = encoder.info();
    eprintln!("{test}: {} hardware {}", info.device, info.hardware);
    let Some(mut decoder) = open(test, DecoderConfig::h264()) else {
        return;
    };
    let src = TensorDyn::image(
        w,
        h,
        PixelFormat::Nv12,
        DType::U8,
        Some(TensorMemory::DmaBuf),
        CpuAccess::ReadWrite,
    )
    .unwrap();
    let mut units = Vec::new();
    for n in 0..30u64 {
        {
            let stride = src.effective_row_stride().unwrap();
            let mut px = src.map_bytes(CpuAccess::Write).unwrap();
            for (i, b) in px.iter_mut().enumerate() {
                *b = ((i % stride) as u64 / 4 + (i / stride) as u64 / 4 + 3 * n) as u8;
            }
        }
        let opts = FrameOptions {
            pts: n,
            ..FrameOptions::default()
        };
        units.extend(encode(&mut encoder, &src, &opts).unwrap());
    }
    units.extend(encoder.flush().unwrap());
    assert_eq!(units.len(), 30);

    let mut run = Run::default();
    for au in &units {
        run.events(decoder.decode(&au.data, au.pts).unwrap());
    }
    run.events(decoder.flush().unwrap());
    assert_eq!(run.hashes.len(), units.len(), "one picture per access unit");
    assert_eq!(
        run.pts,
        (0..30).collect::<Vec<_>>(),
        "no reordering without B-frames"
    );
    assert!(run.sizes.iter().all(|&s| s == (w, h)));
    assert_eq!(run.corrupted, 0);
}

/// More decoders than a device has sessions open one after another, each
/// dropped after its first picture, half of them before their stream is
/// drained.
#[test]
fn a_dropped_decoder_frees_its_session() {
    let _sessions = sessions::take(1);
    const ROUNDS: usize = 40;
    let stream = testdata(RESOLUTION_CHANGE_FILE);
    let units: Vec<&[u8]> = access_units(&stream).take(3).collect();
    for round in 0..ROUNDS {
        let Some(mut decoder) = open("a_dropped_decoder_frees_its_session", DecoderConfig::h264())
        else {
            assert_eq!(round, 0, "the decoder went away after {round} sessions");
            return;
        };
        let mut frames = 0;
        for (i, au) in units.iter().enumerate() {
            let events = decoder
                .decode(au, i as u64)
                .unwrap_or_else(|e| panic!("session {round}: {e}"));
            frames += events
                .iter()
                .filter(|e| matches!(e, DecodeEvent::Frame(_)))
                .count();
        }
        if round % 2 == 0 {
            let events = decoder
                .flush()
                .unwrap_or_else(|e| panic!("session {round}: {e}"));
            frames += events
                .iter()
                .filter(|e| matches!(e, DecodeEvent::Frame(_)))
                .count();
            assert_eq!(frames, units.len(), "session {round}");
        }
    }
}

#[test]
fn rejects_an_empty_access_unit() {
    let _sessions = sessions::take(1);
    let Some(mut decoder) = open("rejects_an_empty_access_unit", DecoderConfig::h264()) else {
        return;
    };
    assert!(matches!(
        decoder.decode(&[], 0),
        Err(CodecError::InvalidInput(_))
    ));
}

#[test]
fn rejects_a_pool_that_holds_one_buffer_twice() {
    let image = TensorDyn::image(
        64,
        64,
        PixelFormat::Grey,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .unwrap();
    let whole = edgefirst_tensor::Region {
        x: 0,
        y: 0,
        width: 64,
        height: 64,
    };
    let alias = image.view(whole).unwrap();
    let err = VideoDecoder::new(
        DecoderConfig::h264().with_output(OutputPool::Provided(vec![image, alias])),
    )
    .unwrap_err();
    assert!(
        matches!(&err, CodecError::InvalidConfig(m) if m.contains("same buffer")),
        "{err}"
    );
}

#[test]
fn rejects_an_empty_or_host_memory_pool() {
    let err =
        VideoDecoder::new(DecoderConfig::h264().with_output(OutputPool::Provided(Vec::new())))
            .unwrap_err();
    assert!(matches!(err, CodecError::InvalidConfig(_)), "{err}");

    let host = TensorDyn::new(&[4096], DType::U8, Some(TensorMemory::Mem), None).unwrap();
    let err =
        VideoDecoder::new(DecoderConfig::h264().with_output(OutputPool::Provided(vec![host])))
            .unwrap_err();
    assert!(matches!(err, CodecError::InvalidConfig(_)), "{err}");
}
