// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Encoding and decoding in place on the Synaptics SL1680 VPU, whose
//! drivers take only DMA-BUFs registered with `/dev/berlin-bm`.
//!
//! Each test skips unless the V4L2 codec it opens is the SL1680's. Where
//! this process can open `/dev/berlin-bm` read-write, a test checks that
//! the codec reads and writes cust-heap buffers in place; where it cannot,
//! that the encoder copies every source and the decoder refuses a provided
//! pool.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(all(target_os = "linux", feature = "v4l2"))]

use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
use std::os::unix::fs::MetadataExt;

use edgefirst_codec::video::{
    access_units, DecodeEvent, DecoderConfig, EncodedFrame, EncoderConfig, FrameOptions,
    OutputPool, VideoDecoder, VideoEncoder,
};
use edgefirst_codec::{
    capabilities, Codec, CodecError, Direction, Engine, Transfer, UnsupportedFeature,
};
use edgefirst_tensor::{CpuAccess, DType, PixelFormat, Region, Tensor, TensorDyn, TensorMemory};
use edgefirst_v4l2::device::Device;

#[path = "../../tensor/tests/support/dma_require.rs"]
mod dma_require;
#[path = "common/pictures.rs"]
mod pictures;
#[path = "common/reference.rs"]
mod reference;
#[path = "common/sessions.rs"]
mod sessions;

use pictures::{nv12_region, paint, psnr};

const ENCODER_DRIVER: &str = "berlin-h1-venc";
const DECODER_DRIVER: &str = "syna-v4g-vdec";
/// The heap whose buffers the encoder reads in place.
const CONTIGUOUS_HEAP: &str = "CMA-CUST-reserved";
/// A CMA heap whose buffers do not register.
const PLAIN_HEAP: &str = "reserved";
const SIZE: (usize, usize) = (640, 480);

fn skip(test: &str, why: &str) {
    use std::io::Write;
    let _ = writeln!(&mut std::io::stderr(), "WARNING: SKIPPED: {test} - {why}");
}

/// Whether this process can open the buffer manager read-write.
fn buffer_manager_opens() -> bool {
    opens_read_write("/dev/berlin-bm")
}

/// Whether this process can open the buffer manager and the heap the
/// encoder reads in place.
fn encoder_reads_in_place() -> bool {
    buffer_manager_opens() && opens_read_write(&format!("/dev/dma_heap/{CONTIGUOUS_HEAP}"))
}

fn opens_read_write(path: &str) -> bool {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .is_ok()
}

/// The `VIDIOC_QUERYCAP` driver name of the V4L2 node `node`.
fn driver(node: &str) -> Option<String> {
    Device::open(node)
        .ok()
        .map(|d| d.capabilities().driver.clone())
}

/// The node of the V4L2 H.264 codec in `direction`, when its driver is
/// `want`; otherwise reports the skip and returns `None`.
fn sl1680_node(test: &str, direction: Direction, want: &str) -> Option<String> {
    let _ = env_logger::builder().is_test(true).try_init();
    if !dma_require::available_or_skip(edgefirst_tensor::is_gpu_buffer_available(), test) {
        return None;
    }
    let node = capabilities()
        .unwrap()
        .into_iter()
        .find(|c| c.engine == Engine::V4l2 && c.codec == Codec::H264 && c.direction == direction)
        .map(|c| c.device);
    let found = node.as_deref().and_then(driver);
    if found.as_deref() != Some(want) {
        skip(
            test,
            &format!("the V4L2 H.264 {direction} is {found:?}, not {want}"),
        );
        return None;
    }
    node
}

/// The heap a DMA-BUF came from, from its fdinfo.
fn exporter(fd: BorrowedFd<'_>) -> Option<String> {
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", fd.as_raw_fd())).ok()?;
    info.lines()
        .find_map(|l| l.strip_prefix("exp_name:"))
        .map(|s| s.trim().to_owned())
}

/// `len` bytes from `/dev/dma_heap/<heap>`, or `None` when the heap does not
/// open.
fn heap_buffer(heap: &str, len: usize) -> Option<OwnedFd> {
    let heap = dma_heap::Heap::new(dma_heap::HeapKind::Custom(
        format!("/dev/dma_heap/{heap}").into(),
    ))
    .ok()?;
    Some(heap.allocate(len).expect("DMA heap allocation"))
}

/// `n` multiplane NV12 tensors for a `w`x`h` stream from `heap`, each a
/// luma buffer that holds a whole picture and a chroma buffer.
fn heap_pool(heap: &str, n: usize, (w, h): (usize, usize)) -> Option<Vec<TensorDyn>> {
    let (stride, rows) = (w.next_multiple_of(128), h.next_multiple_of(32));
    (0..n)
        .map(|_| {
            let luma = Tensor::<u8>::from_fd(
                heap_buffer(heap, rows * 2 * stride)?,
                &[rows * 2, stride],
                None,
            )
            .unwrap();
            let chroma =
                Tensor::<u8>::from_fd(heap_buffer(heap, rows * stride)?, &[rows, stride], None)
                    .unwrap();
            Some(TensorDyn::from(
                Tensor::from_planes(luma, chroma, PixelFormat::Nv12).unwrap(),
            ))
        })
        .collect()
}

/// The inode of a DMA-BUF.
fn inode(fd: BorrowedFd<'_>) -> u64 {
    let file = std::fs::File::from(fd.try_clone_to_owned().unwrap());
    file.metadata().unwrap().ino()
}

/// Encodes `src`, painted for each of `frames` pictures, and checks the
/// transfer after each.
fn encode_painted(
    enc: &mut VideoEncoder,
    src: &TensorDyn,
    frames: u64,
    transfer: Transfer,
) -> Vec<EncodedFrame> {
    let mut out = Vec::new();
    for pts in 0..frames {
        paint(src, pts as usize);
        let opts = FrameOptions {
            pts,
            ..FrameOptions::default()
        };
        out.extend(enc.encode(src, &opts).unwrap());
        assert_eq!(enc.info().transfer, transfer, "frame {pts}");
    }
    out.extend(enc.flush().unwrap());
    assert_eq!(out.len(), frames as usize, "one access unit per frame");
    out
}

/// The dense NV12 bytes of the first picture `stream` decodes to.
fn decode_first(stream: &[EncodedFrame]) -> Vec<u8> {
    let mut decoder = VideoDecoder::new(DecoderConfig::h264()).expect("decoder open");
    let mut events = Vec::new();
    for f in stream {
        events.extend(decoder.decode(&f.data, f.pts).expect("decode"));
    }
    events.extend(decoder.flush().expect("flush"));
    events
        .into_iter()
        .find_map(|e| match e {
            DecodeEvent::Frame(f) => {
                let t = f.tensor();
                let r = Region::new(0, 0, t.width().unwrap(), t.height().unwrap());
                Some(nv12_region(t, r))
            }
            DecodeEvent::Reconfigured(_) => None,
        })
        .expect("a decoded picture")
}

#[test]
fn a_created_source_is_encoded_in_place_with_the_buffer_manager() {
    const TEST: &str = "a_created_source_is_encoded_in_place_with_the_buffer_manager";
    let _sessions = sessions::take(2);
    if sl1680_node(TEST, Direction::Encode, ENCODER_DRIVER).is_none() {
        return;
    }
    let access = encoder_reads_in_place();
    let transfer = if access {
        Transfer::ZeroCopy
    } else {
        Transfer::CpuCopy
    };
    let config = EncoderConfig::h264(SIZE.0 as u32, SIZE.1 as u32, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    assert_eq!(enc.info().transfer, transfer, "before the first frame");

    let src = enc.create_source().unwrap();
    assert_eq!((src.width(), src.height()), (Some(SIZE.0), Some(SIZE.1)));
    if access {
        let chroma = src.chroma_dyn().expect("a two-plane source");
        for plane in [&src, &chroma] {
            assert_eq!(
                exporter(plane.dmabuf().unwrap()).as_deref(),
                Some(CONTIGUOUS_HEAP)
            );
        }
    }
    paint(&src, 0);
    let want = nv12_region(&src, Region::new(0, 0, SIZE.0, SIZE.1));
    let out = encode_painted(&mut enc, &src, 5, transfer);
    let db = psnr(&want, &decode_first(&out));
    assert!(
        db > 30.0,
        "the decoded picture is {db:.1} dB from the source"
    );
}

#[test]
fn a_source_from_another_heap_is_copied() {
    const TEST: &str = "a_source_from_another_heap_is_copied";
    let _sessions = sessions::take(2);
    if sl1680_node(TEST, Direction::Encode, ENCODER_DRIVER).is_none() {
        return;
    }
    let config = EncoderConfig::h264(SIZE.0 as u32, SIZE.1 as u32, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    let src = TensorDyn::image(
        SIZE.0,
        SIZE.1,
        PixelFormat::Nv12,
        DType::U8,
        Some(TensorMemory::DmaBuf),
        CpuAccess::ReadWrite,
    )
    .unwrap();
    assert_ne!(
        exporter(src.dmabuf().unwrap()).as_deref(),
        Some(CONTIGUOUS_HEAP)
    );
    paint(&src, 0);
    let want = nv12_region(&src, Region::new(0, 0, SIZE.0, SIZE.1));
    let out = encode_painted(&mut enc, &src, 3, Transfer::CpuCopy);
    let db = psnr(&want, &decode_first(&out));
    assert!(
        db > 30.0,
        "the decoded picture is {db:.1} dB from the source"
    );
}

#[test]
fn a_source_with_both_planes_in_one_buffer_is_copied() {
    const TEST: &str = "a_source_with_both_planes_in_one_buffer_is_copied";
    let _sessions = sessions::take(2);
    if sl1680_node(TEST, Direction::Encode, ENCODER_DRIVER).is_none() {
        return;
    }
    if !encoder_reads_in_place() {
        skip(TEST, "the encoder copies every source here");
        return;
    }
    let (w, h) = SIZE;
    let Some(fd) = heap_buffer(CONTIGUOUS_HEAP, w * h * 3 / 2) else {
        skip(TEST, &format!("{CONTIGUOUS_HEAP} does not open"));
        return;
    };
    let mut src = TensorDyn::from(Tensor::<u8>::from_fd(fd, &[h * 3 / 2, w], None).unwrap());
    src.set_format(PixelFormat::Nv12).unwrap();
    assert!(src.chroma_dyn().is_none(), "a one-buffer source");

    let config = EncoderConfig::h264(w as u32, h as u32, PixelFormat::Nv12, 30.0);
    let mut enc = VideoEncoder::new(config).expect("encoder open");
    paint(&src, 0);
    let want = nv12_region(&src, Region::new(0, 0, w, h));
    let out = encode_painted(&mut enc, &src, 3, Transfer::CpuCopy);
    let db = psnr(&want, &decode_first(&out));
    assert!(
        db > 30.0,
        "the decoded picture is {db:.1} dB from the source"
    );
}

#[test]
fn a_provided_pool_from_a_cust_heap_is_decoded_into() {
    const TEST: &str = "a_provided_pool_from_a_cust_heap_is_decoded_into";
    const PICTURES: usize = 10;
    let _sessions = sessions::take(1);
    if sl1680_node(TEST, Direction::Decode, DECODER_DRIVER).is_none() {
        return;
    }
    let Some(pool) = heap_pool(CONTIGUOUS_HEAP, 12, SIZE) else {
        return skip(
            TEST,
            &format!("/dev/dma_heap/{CONTIGUOUS_HEAP} does not open"),
        );
    };
    let pool_inodes: Vec<u64> = pool.iter().map(|t| inode(t.dmabuf().unwrap())).collect();
    let config = DecoderConfig::h264().with_output(OutputPool::Provided(pool));
    let mut decoder = match VideoDecoder::new(config) {
        Err(CodecError::Unsupported(UnsupportedFeature::DmaBufImport))
            if !buffer_manager_opens() =>
        {
            return;
        }
        other => other.expect("decoder open"),
    };
    assert!(
        buffer_manager_opens(),
        "a provided pool opened without the buffer manager"
    );

    let stream = reference::testdata(reference::RESOLUTION_CHANGE_FILE);
    let mut hashes = Vec::new();
    let mut take = |events: Vec<DecodeEvent>| {
        for e in events {
            if let DecodeEvent::Frame(f) = e {
                let t = f.tensor();
                assert!(
                    pool_inodes.contains(&inode(t.dmabuf().unwrap())),
                    "picture {} is not in a provided buffer",
                    f.pts()
                );
                hashes.push(reference::picture_hash(t));
            }
        }
    };
    for (pts, au) in access_units(&stream).take(PICTURES).enumerate() {
        take(decoder.decode(au, pts as u64).expect("decode"));
    }
    take(decoder.flush().expect("flush"));
    assert_eq!(hashes.len(), PICTURES, "one picture per access unit");
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/378
    assert_eq!(
        hashes[0],
        reference::RESOLUTION_CHANGE[0],
        "the IDR differs from the reference decode"
    );
}

#[test]
fn a_provided_pool_from_a_plain_heap_is_refused() {
    const TEST: &str = "a_provided_pool_from_a_plain_heap_is_refused";
    let _sessions = sessions::take(1);
    if sl1680_node(TEST, Direction::Decode, DECODER_DRIVER).is_none() {
        return;
    }
    let Some(pool) = heap_pool(PLAIN_HEAP, 12, SIZE) else {
        return skip(TEST, &format!("/dev/dma_heap/{PLAIN_HEAP} does not open"));
    };
    let config = DecoderConfig::h264().with_output(OutputPool::Provided(pool));
    match VideoDecoder::new(config) {
        Err(CodecError::Unsupported(UnsupportedFeature::DmaBufImport)) => {}
        Err(e) => panic!("expected DmaBufImport, got {e}"),
        Ok(_) => panic!("a pool from /dev/dma_heap/{PLAIN_HEAP} was accepted"),
    }
}
