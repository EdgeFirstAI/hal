// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Probes of the driver and library behaviour the codec crate works around.
//!
//! Each probe runs alone in its own process, with the workaround on or off
//! as `edgefirst_tensor::known_issue` selects, and skips where the host
//! lacks the device. Test data comes from `EDGEFIRST_TESTDATA_DIR`, or from
//! the workspace `testdata/` directory.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once};
use std::time::{Duration, Instant};

use edgefirst_codec::video::{
    access_units, DecodeEvent, DecodedFrame, DecoderConfig, EncodedFrame, EncoderConfig,
    FrameOptions, H264Profile, OutputPool, VideoDecoder, VideoEncoder,
};
use edgefirst_codec::{
    capabilities, peek_info, Codec, CodecError, Direction, Engine, ImageDecoder, ImageLoad,
};
use edgefirst_tensor::known_issue::probe::{self, Mode};
use edgefirst_tensor::{CpuAccess, Tensor, TensorMemory, TensorTrait};

#[path = "common/pictures.rs"]
mod pictures;
#[path = "common/sessions.rs"]
mod sessions;

use pictures::{nv12, paint};

const ZIDANE: &str = "zidane.jpg";
/// 30 frames of 1920x1080 Main profile with B-frames.
const MAIN_BFRAMES: &str = "h264_1080p_main_bframes.h264";
/// 10 frames of 640x480, then 10 of 1280x720.
const RESOLUTION_CHANGE: &str = "h264_resolution_change.h264";

fn testdata_path(name: &str) -> PathBuf {
    std::env::var("EDGEFIRST_TESTDATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("testdata")
        })
        .join(name)
}

fn testdata(name: &str) -> Vec<u8> {
    let path = testdata_path(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

/// Records the log lines of the codec and V4L2 crates and prints them.
struct LogLines {
    lines: Mutex<Vec<String>>,
}

static LOG: LogLines = LogLines {
    lines: Mutex::new(Vec::new()),
};

impl log::Log for LogLines {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        let target = metadata.target();
        target.starts_with("edgefirst_codec") || target.starts_with("edgefirst_v4l2")
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let line = record.args().to_string();
        eprintln!("[{}] {line}", record.level());
        self.lines.lock().unwrap().push(line);
    }

    fn flush(&self) {}
}

impl LogLines {
    /// The first recorded line that contains `needle`.
    fn find(&self, needle: &str) -> Option<String> {
        self.lines
            .lock()
            .unwrap()
            .iter()
            .find(|l| l.contains(needle))
            .cloned()
    }
}

/// Starts recording debug log lines and returns the recorder.
fn logs() -> &'static LogLines {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        if log::set_logger(&LOG).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
    });
    &LOG
}

/// `device` with the driver and name sysfs gives a video node.
fn describe(device: &str) -> String {
    let Some(node) = device.strip_prefix("/dev/") else {
        return device.to_owned();
    };
    let sys = Path::new("/sys/class/video4linux").join(node);
    let driver = std::fs::read_link(sys.join("device/driver"))
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "unknown".into());
    let name = std::fs::read_to_string(sys.join("name"))
        .map(|s| s.trim().to_owned())
        .unwrap_or_default();
    format!("{device} (driver {driver}, name \"{name}\")")
}

/// Opens a V4L2 H.264 encoder. `Ok(None)` after reporting the skip when the
/// host has none; a configuration the device refuses is returned.
fn open_encoder(config: EncoderConfig) -> Result<Option<VideoEncoder>, CodecError> {
    if !edgefirst_tensor::is_gpu_buffer_available() {
        probe::skip("no DMA-BUF heap");
        return Ok(None);
    }
    match VideoEncoder::new(config) {
        Ok(enc) if enc.info().engine == Engine::V4l2 => {
            probe::note(&format!("encoder {}", describe(&enc.device())));
            Ok(Some(enc))
        }
        Ok(enc) => {
            probe::skip(&format!("the encoder is {}, not V4L2", enc.device()));
            Ok(None)
        }
        Err(CodecError::NoDevice(why)) => {
            probe::skip(&why);
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Opens a V4L2 H.264 decoder, or `None` after reporting the skip when the
/// host has none.
fn open_decoder(config: DecoderConfig) -> Option<VideoDecoder> {
    if !edgefirst_tensor::is_gpu_buffer_available() {
        probe::skip("no DMA-BUF heap");
        return None;
    }
    match VideoDecoder::new(config) {
        Ok(dec) if dec.engine() == Engine::V4l2 => {
            probe::note(&format!("decoder {}", describe(&dec.device())));
            Some(dec)
        }
        Ok(dec) => {
            probe::skip(&format!("the decoder is {}, not V4L2", dec.device()));
            None
        }
        Err(CodecError::NoDevice(why)) => {
            probe::skip(&why);
            None
        }
        Err(e) => panic!("decoder open failed: {e}"),
    }
}

/// The NAL unit types of an Annex B access unit.
fn nal_types(au: &[u8]) -> Vec<u8> {
    (0..au.len().saturating_sub(3))
        .filter(|&i| au[i..i + 3] == [0, 0, 1])
        .map(|i| au[i + 3] & 0x1f)
        .collect()
}

/// `profile_idc` of the first SPS in `au`.
fn sps_profile(au: &[u8]) -> Option<u8> {
    (0..au.len().saturating_sub(4))
        .find(|&i| au[i..i + 3] == [0, 0, 1] && au[i + 3] & 0x1f == 7)
        .map(|i| au[i + 4])
}

/// Encodes `frames` pictures of `src` with PTS `first_pts` onward, forcing a
/// key frame at index `forced`, and drains the encoder.
fn encode_frames(
    enc: &mut VideoEncoder,
    src: &edgefirst_tensor::TensorDyn,
    frames: usize,
    first_pts: u64,
    forced: Option<usize>,
) -> Result<Vec<EncodedFrame>, CodecError> {
    let mut out = Vec::new();
    for i in 0..frames {
        paint(src, i);
        let opts = FrameOptions {
            pts: first_pts + i as u64,
            keyframe: forced == Some(i),
            ..FrameOptions::default()
        };
        out.extend(enc.encode(src, &opts)?);
    }
    out.extend(enc.flush()?);
    Ok(out)
}

/// The node of the V4L2 JPEG decoder, when the host has one.
fn v4l2_jpeg_decoder() -> Option<String> {
    capabilities()
        .unwrap()
        .into_iter()
        .find(|c| {
            c.engine == Engine::V4l2 && c.codec == Codec::Jpeg && c.direction == Direction::Decode
        })
        .map(|c| c.device)
}

/// Decodes `jpeg` with `decoder` into host memory and returns the bytes of
/// the tensor.
fn decode_jpeg(decoder: &mut ImageDecoder, jpeg: &[u8]) -> Result<Vec<u8>, CodecError> {
    let info = peek_info(jpeg)?;
    let mut dst = Tensor::<u8>::image(
        info.width,
        info.height,
        info.format,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )?;
    dst.load_image(decoder, jpeg)?;
    let map = dst.map()?;
    Ok(map.to_vec())
}

/// The mean and the largest absolute difference of two decodes.
fn difference(a: &[u8], b: &[u8]) -> (f64, u8) {
    assert_eq!(a.len(), b.len(), "the decodes differ in size");
    let mut max = 0u8;
    let mut sum = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x.abs_diff(y);
        max = max.max(d);
        sum += u64::from(d);
    }
    (sum as f64 / a.len().max(1) as f64, max)
}

/// A JPEG whose APP13 segment holds another JPEG: `000000122046.jpg` of COCO
/// val2017 when the test data has it, else `zidane.jpg` with a Photoshop
/// thumbnail resource that carries `coco_422_odd.jpg`. Returns the JPEG and
/// what it is.
fn jpeg_with_markers_in_appn() -> (Vec<u8>, String) {
    const CORPUS: &str = "000000122046.jpg";
    if let Ok(jpeg) = std::fs::read(testdata_path(CORPUS)) {
        return (jpeg, CORPUS.to_owned());
    }
    let base = testdata(ZIDANE);
    let thumbnail = testdata("coco_422_odd.jpg");
    let size = peek_info(&thumbnail).expect("thumbnail header");
    let (w, h) = (size.width as u32, size.height as u32);
    let row_bytes = (w * 24).div_ceil(32) * 4;

    let mut resource = Vec::new();
    for field in [1, w, h, row_bytes, row_bytes * h, thumbnail.len() as u32] {
        resource.extend_from_slice(&field.to_be_bytes());
    }
    resource.extend_from_slice(&24u16.to_be_bytes());
    resource.extend_from_slice(&1u16.to_be_bytes());
    resource.extend_from_slice(&thumbnail);

    let mut payload = b"Photoshop 3.0\0".to_vec();
    payload.extend_from_slice(b"8BIM");
    payload.extend_from_slice(&0x040Cu16.to_be_bytes());
    payload.extend_from_slice(&[0, 0]);
    payload.extend_from_slice(&(resource.len() as u32).to_be_bytes());
    payload.extend_from_slice(&resource);
    if payload.len() % 2 == 1 {
        payload.push(0);
    }
    let length = u16::try_from(payload.len() + 2).expect("the thumbnail fits one segment");

    // After the JFIF APP0 segment when the image starts with one.
    let at = if base[2..4] == [0xFF, 0xE0] {
        4 + usize::from(u16::from_be_bytes([base[4], base[5]]))
    } else {
        2
    };
    let mut jpeg = base[..at].to_vec();
    jpeg.extend_from_slice(&[0xFF, 0xED]);
    jpeg.extend_from_slice(&length.to_be_bytes());
    jpeg.extend_from_slice(&payload);
    jpeg.extend_from_slice(&base[at..]);
    (
        jpeg,
        format!("{ZIDANE} with coco_422_odd.jpg in an APP13 thumbnail resource"),
    )
}

#[cfg(all(target_os = "linux", feature = "nvjpeg"))]
mod nvjpeg {
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::path::Path;
    use std::sync::Arc;

    use edgefirst_codec::{peek_info, Codec, Direction, ImageDecoder, ImageLoad};
    use edgefirst_tensor::known_issue::probe::{self, Mode};
    use edgefirst_tensor::{CpuAccess, CudaGlOps, CudaHandle, PixelFormat, Tensor, TensorMemory};
    use libloading::Library;

    /// The CUDA install locations of nvJPEG.
    const INSTALL_PATHS: [&str; 5] = [
        "/usr/local/cuda/targets/aarch64-linux/lib/libnvjpeg.so.12",
        "/usr/local/cuda/targets/aarch64-linux/lib/libnvjpeg.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvjpeg.so.12",
        "/usr/local/cuda/lib64/libnvjpeg.so.12",
        "/usr/local/cuda/lib64/libnvjpeg.so",
    ];
    /// The names the default loader path resolves.
    const DEFAULT_PATH_NAMES: [&str; 2] = ["libnvjpeg.so.12", "libnvjpeg.so"];
    /// The entry points the codec needs.
    const ENTRY_POINTS: [&[u8]; 6] = [
        b"nvjpegCreateEx\0",
        b"nvjpegJpegStateCreate\0",
        b"nvjpegGetImageInfo\0",
        b"nvjpegDecode\0",
        b"nvjpegDestroy\0",
        b"nvjpegJpegStateDestroy\0",
    ];
    /// Entry points of libjpeg.
    const LIBJPEG_SYMBOLS: [&[u8]; 2] = [b"jpeg_read_header\0", b"jpeg_CreateDecompress\0"];
    /// `NVJPEG_BACKEND_HARDWARE` of `nvjpegBackend_t`.
    const NVJPEG_BACKEND_HARDWARE: c_int = 3;
    const ENABLE: &str = "EDGEFIRST_ENABLE_NVJPEG";

    #[repr(C)]
    struct DlInfo {
        file: *const c_char,
        base: *mut c_void,
        symbol: *const c_char,
        address: *mut c_void,
    }

    extern "C" {
        fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
    }

    /// What the dynamic loader gives for a library name.
    struct Loaded {
        /// The file a symbol of the library comes from.
        file: Option<String>,
        /// How many of [`ENTRY_POINTS`] it exports.
        entry_points: usize,
        /// Whether it exports a libjpeg entry point.
        libjpeg: bool,
    }

    impl Loaded {
        fn is_nvjpeg(&self) -> bool {
            self.entry_points == ENTRY_POINTS.len()
        }
    }

    /// The address of `symbol` in `lib`.
    fn address(lib: &Library, symbol: &[u8]) -> Option<*const c_void> {
        // SAFETY: the symbol is read as an address and never called.
        unsafe { lib.get::<*const c_void>(symbol) }
            .ok()
            .map(|s| *s)
            .filter(|p| !p.is_null())
    }

    /// The file `address` is mapped from.
    fn file_of(address: *const c_void) -> Option<String> {
        let mut info = DlInfo {
            file: std::ptr::null(),
            base: std::ptr::null_mut(),
            symbol: std::ptr::null(),
            address: std::ptr::null_mut(),
        };
        // SAFETY: `info` is a valid `Dl_info` for the call.
        if unsafe { dladdr(address, &mut info) } == 0 || info.file.is_null() {
            return None;
        }
        // SAFETY: `dli_fname` is a NUL-terminated string the loader owns.
        Some(
            unsafe { CStr::from_ptr(info.file) }
                .to_string_lossy()
                .into_owned(),
        )
    }

    /// Opens `name` as the dynamic loader resolves it. `None` when it does
    /// not load. The library stays loaded.
    fn load(name: &str) -> Option<Loaded> {
        // SAFETY: dlopen of a system library.
        let lib = unsafe { Library::new(name) }.ok()?;
        let entry: Vec<_> = ENTRY_POINTS
            .iter()
            .filter_map(|s| address(&lib, s))
            .collect();
        let libjpeg: Vec<_> = LIBJPEG_SYMBOLS
            .iter()
            .filter_map(|s| address(&lib, s))
            .collect();
        let file = entry.first().or(libjpeg.first()).and_then(|&a| file_of(a));
        std::mem::forget(lib);
        Some(Loaded {
            file,
            entry_points: entry.len(),
            libjpeg: !libjpeg.is_empty(),
        })
    }

    fn enabled() -> bool {
        std::env::var(ENABLE)
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    }

    pub fn default_path_library() {
        let bound = edgefirst_codec::nvjpeg_library();
        let installed: Vec<&str> = INSTALL_PATHS
            .into_iter()
            .filter(|p| Path::new(p).exists())
            .collect();
        let named: Vec<(&str, Option<Loaded>)> = DEFAULT_PATH_NAMES
            .into_iter()
            .map(|name| (name, load(name)))
            .collect();
        let plain_load_works = named
            .iter()
            .any(|(_, l)| l.as_ref().is_some_and(Loaded::is_nvjpeg));
        if installed.is_empty() && !plain_load_works {
            return probe::skip("no CUDA nvJPEG library on this host");
        }
        assert!(
            enabled(),
            "{ENABLE} is not set, so the loader did not look for nvJPEG"
        );

        probe::note(&format!("CUDA install paths present: {installed:?}"));
        let mut found = Vec::new();
        for (name, loaded) in &named {
            found.push(match loaded {
                None => format!("{name} does not load"),
                Some(l) => format!(
                    "{name} is {} with {} of {} nvJPEG entry points, libjpeg entry points {}",
                    l.file.as_deref().unwrap_or("an unnamed file"),
                    l.entry_points,
                    ENTRY_POINTS.len(),
                    if l.libjpeg { "present" } else { "absent" }
                ),
            });
        }
        let found = found.join("; ");
        probe::note(&format!("default loader path: {found}"));
        probe::note(&format!(
            "the loader bound {}",
            bound.unwrap_or("no library")
        ));
        probe::metric(
            "default_path_is_nvjpeg",
            f64::from(u8::from(plain_load_works)),
        );

        if bound.is_some() {
            return;
        }
        match probe::mode() {
            Mode::Off => probe::bug("default-path-not-nvjpeg", &found),
            Mode::On => panic!("no candidate exports the nvJPEG entry points ({found})"),
        }
    }

    /// Device memory from `cudaMalloc`, handed to a tensor as its CUDA
    /// mapping and freed when the tensor's handle drops.
    struct DeviceBuffer {
        free: unsafe extern "C" fn(*mut c_void) -> c_int,
        ptr: *mut c_void,
        len: usize,
    }

    // SAFETY: the pointer is CUDA device memory, valid from any thread of the
    // process, and freed once.
    unsafe impl Send for DeviceBuffer {}
    // SAFETY: as above; the buffer has no interior state.
    unsafe impl Sync for DeviceBuffer {}

    impl CudaGlOps for DeviceBuffer {
        fn map(&self, _resource: *mut c_void) -> Option<(*mut c_void, usize)> {
            Some((self.ptr, self.len))
        }

        fn unmap(&self, _resource: *mut c_void) {}

        fn unregister(&self, _resource: *mut c_void) {
            // SAFETY: `ptr` came from `cudaMalloc` and is freed once.
            unsafe { (self.free)(self.ptr) };
        }
    }

    /// A CUDA handle over `len` bytes of device memory allocated through the
    /// CUDA runtime at `runtime`.
    fn device_buffer(runtime: &Path, len: usize) -> CudaHandle {
        type Malloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
        type Free = unsafe extern "C" fn(*mut c_void) -> c_int;
        // SAFETY: the runtime the tensor crate already loaded.
        let lib = unsafe { Library::new(runtime) }.expect("the CUDA runtime loads");
        // SAFETY: the types match `cudaMalloc` and `cudaFree`.
        let (malloc, free): (Malloc, Free) = unsafe {
            (
                *lib.get(b"cudaMalloc\0").expect("cudaMalloc"),
                *lib.get(b"cudaFree\0").expect("cudaFree"),
            )
        };
        std::mem::forget(lib);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a valid out-pointer.
        let status = unsafe { malloc(&mut ptr, len) };
        assert_eq!(status, 0, "cudaMalloc({len})");
        CudaHandle::new_gl(ptr, len, Arc::new(DeviceBuffer { free, ptr, len }))
    }

    /// Reports the status of creating an nvJPEG handle on the hardware
    /// backend.
    fn note_hardware_backend() {
        type CreateEx = unsafe extern "C" fn(
            c_int,
            *const c_void,
            *const c_void,
            c_int,
            *mut *mut c_void,
        ) -> c_int;
        type Destroy = unsafe extern "C" fn(*mut c_void) -> c_int;
        for name in INSTALL_PATHS.into_iter().chain(["libnvjpeg.so.12"]) {
            // SAFETY: dlopen of a system library.
            let Ok(lib) = (unsafe { Library::new(name) }) else {
                continue;
            };
            // SAFETY: the types match `nvjpegCreateEx` and `nvjpegDestroy`.
            let symbols = unsafe {
                (
                    lib.get::<CreateEx>(b"nvjpegCreateEx\0").map(|s| *s),
                    lib.get::<Destroy>(b"nvjpegDestroy\0").map(|s| *s),
                )
            };
            std::mem::forget(lib);
            let (Ok(create), Ok(destroy)) = symbols else {
                continue;
            };
            let mut handle = std::ptr::null_mut();
            // SAFETY: a valid out-pointer; null allocators and no flags.
            let status = unsafe {
                create(
                    NVJPEG_BACKEND_HARDWARE,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    &mut handle,
                )
            };
            if status == 0 {
                // SAFETY: the handle was just created and is not used again.
                unsafe { destroy(handle) };
            }
            probe::note(&format!(
                "nvjpegCreateEx(NVJPEG_BACKEND_HARDWARE = {NVJPEG_BACKEND_HARDWARE}) from {name}: status {status}"
            ));
            probe::metric("hardware_backend_status", f64::from(status));
            return;
        }
        probe::note("no nvJPEG library to create the hardware backend with");
    }

    pub fn decode_benchmark() {
        if !edgefirst_tensor::is_cuda_available() {
            return probe::skip("no CUDA runtime");
        }
        let runtime = edgefirst_tensor::cuda_runtime_path().expect("a loaded CUDA runtime");
        note_hardware_backend();
        let engines: Vec<String> = edgefirst_codec::capabilities()
            .unwrap()
            .into_iter()
            .filter(|c| c.codec == Codec::Jpeg && c.direction == Direction::Decode)
            .map(|c| format!("{} ({})", c.engine, c.device))
            .collect();
        probe::note(&format!("JPEG decoders, in the order tried: {engines:?}"));
        probe::note("destination: a host image with cudaMalloc device memory attached");

        let with_nvjpeg = probe::mode() == Mode::Off;
        assert_eq!(
            edgefirst_codec::nvjpeg_available(),
            with_nvjpeg,
            "nvJPEG runs in the off mode only, which sets {ENABLE}=1"
        );
        for (name, metric) in [
            (super::ZIDANE, "median_ms"),
            ("zidane_444.jpg", "median_ms_444"),
        ] {
            let jpeg = super::testdata(name);
            let size = peek_info(&jpeg).expect("JPEG header");
            let mut dst = Tensor::<u8>::image(
                size.width,
                size.height,
                PixelFormat::Rgb,
                Some(TensorMemory::Mem),
                CpuAccess::ReadWrite,
            )
            .expect("host image");
            let row = (size.width * 3).next_multiple_of(64);
            dst.set_cuda_handle(device_buffer(runtime, row * size.height));

            let mut decoder = ImageDecoder::new();
            let info = dst.load_image(&mut decoder, &jpeg).expect("decode");
            probe::note(&format!(
                "{name}: {}x{} decoded as {:?}",
                info.width, info.height, info.format
            ));
            assert_eq!(
                info.format == PixelFormat::Rgb,
                with_nvjpeg,
                "{name}: nvJPEG decodes to Rgb, the other engines to the JPEG's own format"
            );
            let ms = probe::median_ms(5, 50, || {
                dst.load_image(&mut decoder, &jpeg).expect("decode");
            });
            probe::metric(metric, ms);
        }
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/318
#[test]
#[ignore = "known-issue probe"]
fn known_issue_nvjpeg_default_path_library() {
    #[cfg(all(target_os = "linux", feature = "nvjpeg"))]
    nvjpeg::default_path_library();
    #[cfg(not(all(target_os = "linux", feature = "nvjpeg")))]
    probe::skip("nvJPEG is loaded on Linux only");
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/345
#[test]
#[ignore = "known-issue probe"]
fn known_issue_nvjpeg_decode_on_cuda_cores() {
    #[cfg(all(target_os = "linux", feature = "nvjpeg"))]
    nvjpeg::decode_benchmark();
    #[cfg(not(all(target_os = "linux", feature = "nvjpeg")))]
    probe::skip("nvJPEG is loaded on Linux only");
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/322
#[test]
#[ignore = "known-issue probe"]
fn known_issue_media_foundation_held_samples() {
    const HOLD: usize = 30;
    let _sessions = sessions::take(1);
    let _ = logs();
    if !edgefirst_tensor::is_gpu_buffer_available() {
        return probe::skip("no GPU buffer allocator");
    }
    let config = DecoderConfig::h264().with_output(OutputPool::Allocate { count: HOLD });
    let mut decoder = match VideoDecoder::new(config) {
        Ok(d) => d,
        Err(CodecError::NoDevice(why)) => return probe::skip(&why),
        Err(e) => panic!("decoder open failed: {e}"),
    };
    let device = decoder.device();
    if decoder.engine() != Engine::MediaFoundation || !device.contains("DXVA") {
        return probe::skip(&format!(
            "the decoder is {device}, not Media Foundation on DXVA"
        ));
    }
    probe::note(&format!("decoder {device}"));

    let stream = testdata(MAIN_BFRAMES);
    let units: Vec<&[u8]> = access_units(&stream).collect();
    assert!(units.len() <= HOLD, "the pool holds every picture");
    let frames = |events: Vec<DecodeEvent>| -> Vec<DecodedFrame> {
        events
            .into_iter()
            .filter_map(|e| match e {
                DecodeEvent::Frame(f) => Some(f),
                DecodeEvent::Reconfigured(_) => None,
            })
            .collect()
    };

    // Every picture is held until the stream has been drained.
    let mut held = Vec::new();
    let mut held_error = None;
    for (i, au) in units.iter().enumerate() {
        match decoder.decode(au, i as u64) {
            Ok(events) => held.extend(frames(events)),
            Err(e) => {
                held_error = Some(format!("access unit {i}: {e}"));
                break;
            }
        }
    }
    if held_error.is_none() {
        match decoder.flush() {
            Ok(events) => held.extend(frames(events)),
            Err(e) => held_error = Some(format!("flush: {e}")),
        }
    }
    let while_held = held.len();
    drop(held);
    // What the first pass left in the decoder is discarded.
    if let Err(e) = decoder.flush() {
        probe::note(&format!("flush after the frames dropped: {e}"));
    }

    // The same stream again, each picture dropped as it arrives.
    let mut after_release = 0;
    let mut release_error = None;
    for (i, au) in units.iter().enumerate() {
        match decoder.decode(au, 1000 + i as u64) {
            Ok(events) => after_release += frames(events).len(),
            Err(e) => {
                release_error = Some(format!("access unit {i}: {e}"));
                break;
            }
        }
    }
    if release_error.is_none() {
        match decoder.flush() {
            Ok(events) => after_release += frames(events).len(),
            Err(e) => release_error = Some(format!("flush: {e}")),
        }
    }

    probe::metric("pictures_while_held", while_held as f64);
    probe::metric("pictures_after_release", after_release as f64);
    let detail = format!(
        "{while_held} of {} pictures with every one held ({}), then {after_release} of {} once they were dropped ({})",
        units.len(),
        held_error.as_deref().unwrap_or("no error"),
        units.len(),
        release_error.as_deref().unwrap_or("no error"),
    );
    probe::note(&detail);
    let stalled = while_held != units.len() || held_error.is_some();
    let resumed = after_release == units.len() && release_error.is_none();
    match (stalled, resumed) {
        (false, true) => {}
        (true, true) if probe::mode() == Mode::Off => {
            probe::note("the decoder stopped while its samples were held and resumed afterwards");
        }
        (true, false) if probe::mode() == Mode::Off => {
            probe::bug("decoder-stopped-for-good", &detail)
        }
        _ => panic!("{detail}"),
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/328
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mxc_jpeg_markers_in_appn() {
    let _sessions = sessions::take(1);
    let log = logs();
    let Some(device) = v4l2_jpeg_decoder() else {
        return probe::skip("no V4L2 JPEG decoder");
    };
    if !edgefirst_tensor::is_gpu_buffer_available() {
        return probe::skip("no DMA-BUF heap");
    }
    probe::note(&format!("decoder {}", describe(&device)));

    let plain = testdata(ZIDANE);
    let (jpeg, what) = jpeg_with_markers_in_appn();
    probe::note(&format!("image: {what}, {} bytes", jpeg.len()));

    let mut cpu = ImageDecoder::new();
    cpu.set_engine(Engine::Cpu);
    let want = decode_jpeg(&mut cpu, &jpeg).expect("CPU decode");

    let mut decoder = ImageDecoder::new();
    decoder.set_engine(Engine::V4l2);
    decode_jpeg(&mut decoder, &plain).expect("the decoder takes a JPEG without APPn segments");

    let start = Instant::now();
    let decoded = decode_jpeg(&mut decoder, &jpeg);
    let elapsed = start.elapsed();
    probe::metric("decode_ms", elapsed.as_secs_f64() * 1e3);
    let error = match decoded {
        Ok(got) => {
            let (mean, max) = difference(&want, &got);
            probe::note(&format!(
                "decoded on the device: mean difference {mean:.3}, largest {max} against the CPU"
            ));
            assert!(
                mean < 3.0,
                "the device decoded another picture (mean difference {mean:.3}, largest {max})"
            );
            return;
        }
        Err(e) => e,
    };
    let reason = log
        .find("jpeg decode refused: ")
        .unwrap_or_else(|| "no reason logged".into());
    let recovered = match decode_jpeg(&mut decoder, &plain) {
        Ok(_) => "the decoder takes the next JPEG".to_owned(),
        Err(e) => format!("the next JPEG fails too: {e}"),
    };
    let detail = format!("{error} after {elapsed:.1?} ({reason}); {recovered}");
    if reason.contains("timeout") && elapsed >= Duration::from_millis(1500) {
        probe::bug("decode-timeout", &detail);
    }
    panic!("{detail}");
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/335
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mxc_jpeg_event_drain() {
    const LIMIT: Duration = Duration::from_secs(15);
    let _sessions = sessions::take(1);
    let _ = logs();
    let Some(device) = v4l2_jpeg_decoder() else {
        return probe::skip("no V4L2 JPEG decoder");
    };
    if !edgefirst_tensor::is_gpu_buffer_available() {
        return probe::skip("no DMA-BUF heap");
    }
    probe::note(&format!("decoder {}", describe(&device)));

    // A stream set up, set up again for another subsampling, and once more.
    let images = [ZIDANE, "zidane_444.jpg", ZIDANE].map(|name| (name, testdata(name)));
    let (done, result) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut decoder = ImageDecoder::new();
        decoder.set_engine(Engine::V4l2);
        let outcomes: Vec<(&str, Result<(), String>)> = images
            .iter()
            .map(|(name, jpeg)| {
                let outcome = decode_jpeg(&mut decoder, jpeg)
                    .map(|_| ())
                    .map_err(|e| e.to_string());
                (*name, outcome)
            })
            .collect();
        let _ = done.send(outcomes);
    });
    let outcomes = match result.recv_timeout(LIMIT) {
        Ok(outcomes) => outcomes,
        Err(_) => probe::bug(
            "decode-never-returns",
            &format!("three decodes did not finish within {LIMIT:?}"),
        ),
    };
    for (name, outcome) in &outcomes {
        probe::note(&format!("{name}: {outcome:?}"));
    }
    assert!(
        outcomes[0].1.is_ok(),
        "the device did not decode {}: {:?}",
        outcomes[0].0,
        outcomes[0].1
    );
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/329
#[test]
#[ignore = "known-issue probe"]
fn known_issue_wave6_resume_after_drain() {
    const FRAMES: usize = 5;
    const RESUMING: &str = "resuming with V4L2_ENC_CMD_START";
    let _sessions = sessions::take(1);
    let log = logs();
    let config = EncoderConfig::h264(640, 480, edgefirst_tensor::PixelFormat::Nv12, 30.0);
    let Some(mut enc) = open_encoder(config).expect("encoder open") else {
        return;
    };
    let src = nv12(640, 480);
    let off = probe::mode() == Mode::Off;

    let first = encode_frames(&mut enc, &src, FRAMES, 0, None);
    let resumed = log.find(RESUMING).is_some();
    let first = match first {
        Ok(frames) => frames,
        Err(e) if resumed => probe::bug(
            "no-resume-after-drain",
            &format!("V4L2_ENC_CMD_START after the drain: {e}"),
        ),
        Err(e) => panic!("first stream: {e}"),
    };
    assert_eq!(first.len(), FRAMES, "first stream");
    if off && !resumed {
        return probe::skip("the encoder has no VIDIOC_ENCODER_CMD, so nothing resumes it");
    }

    let start = Instant::now();
    let second = encode_frames(&mut enc, &src, FRAMES, 100, None);
    probe::metric("second_stream_ms", start.elapsed().as_secs_f64() * 1e3);
    let failure = match &second {
        Ok(frames) if frames.len() == FRAMES => None,
        Ok(frames) => Some(format!(
            "{} of {FRAMES} access units after the flush",
            frames.len()
        )),
        Err(e) => Some(format!("no access units after the flush: {e}")),
    };
    if let Some(failure) = failure {
        if off {
            probe::bug("no-resume-after-drain", &failure);
        }
        panic!("{failure}");
    }
    let second = second.expect("checked above");
    assert_eq!(second.last().map(|f| f.pts), Some(100 + FRAMES as u64 - 1));
    probe::metric("second_stream_first_bytes", second[0].data.len() as f64);
    probe::note(&format!(
        "the stream after the flush starts with NAL types {:?}, key frame {}",
        nal_types(&second[0].data),
        second[0].keyframe
    ));
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/330
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vsi_capture_format_resets_profile() {
    /// `profile_idc` of Baseline and Constrained Baseline.
    const BASELINE: u8 = 66;
    let _sessions = sessions::take(1);
    let log = logs();
    for (profile, profile_idc) in [(H264Profile::High, 100), (H264Profile::Main, 77)] {
        let mut config = EncoderConfig::h264(1280, 720, edgefirst_tensor::PixelFormat::Nv12, 30.0);
        config.profile = Some(profile);
        let mut enc = match open_encoder(config) {
            Ok(Some(enc)) => enc,
            Ok(None) => return,
            Err(CodecError::InvalidConfig(why)) => {
                probe::note(&format!("{profile:?} refused: {why}"));
                continue;
            }
            Err(e) => panic!("encoder open failed: {e}"),
        };
        if probe::mode() == Mode::On {
            probe::note(&format!(
                "the device changed a coding control at the CAPTURE format: {}",
                log.find("after the CAPTURE format, setting it again")
                    .unwrap_or_else(|| "no".into())
            ));
        }
        let src = nv12(1280, 720);
        let out = encode_frames(&mut enc, &src, 3, 0, None).expect("encode");
        let got = out
            .first()
            .and_then(|f| sps_profile(&f.data))
            .expect("the first access unit carries an SPS");
        probe::metric("profile_idc", f64::from(got));
        if got == profile_idc {
            return;
        }
        let detail =
            format!("asked for {profile:?} ({profile_idc}), the SPS has profile_idc {got}");
        if got == BASELINE {
            probe::bug("profile-reset", &detail);
        }
        panic!("{detail}");
    }
    probe::skip("the encoder takes neither the High nor the Main profile");
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/331
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vsi_forced_idr_parameter_sets() {
    const FRAMES: usize = 16;
    const FORCED: usize = 7;
    let _sessions = sessions::take(1);
    let _ = logs();
    let config = EncoderConfig::h264(1280, 720, edgefirst_tensor::PixelFormat::Nv12, 30.0);
    let Some(mut enc) = open_encoder(config).expect("encoder open") else {
        return;
    };
    let src = nv12(1280, 720);
    let out = encode_frames(&mut enc, &src, FRAMES, 0, Some(FORCED)).expect("encode");
    assert_eq!(out.len(), FRAMES, "every frame comes back once");

    let types = nal_types(&out[0].data);
    assert!(
        types.contains(&5) && types.contains(&7) && types.contains(&8),
        "the first frame is an IDR with SPS and PPS: NAL types {types:?}"
    );
    // The frames that are IDR pictures: the first and the forced one only,
    // when the forced frame falls inside a GOP.
    let idrs: Vec<u64> = out
        .iter()
        .filter(|f| nal_types(&f.data).contains(&5))
        .map(|f| f.pts)
        .collect();
    probe::note(&format!("IDR frames: {idrs:?}"));
    let forced = out
        .iter()
        .find(|f| f.pts == FORCED as u64)
        .expect("the forced frame comes back");
    let types = nal_types(&forced.data);
    probe::note(&format!("forced frame {FORCED}: NAL types {types:?}"));
    assert!(
        idrs.iter().all(|&pts| pts == 0 || pts == FORCED as u64),
        "the device's GOP is shorter than {FRAMES} frames, so frame {FORCED} may start one: IDR frames {idrs:?}"
    );
    assert!(
        types.contains(&5),
        "forced frame {FORCED} is not an IDR: NAL types {types:?}"
    );
    if !(types.contains(&7) && types.contains(&8)) {
        probe::bug(
            "forced-idr-without-parameter-sets",
            &format!("frame {FORCED} of a GOP has NAL types {types:?}"),
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/332
#[test]
#[ignore = "known-issue probe"]
fn known_issue_wave6_capture_buffer_grant() {
    const COUNT: usize = 33;
    let _sessions = sessions::take(1);
    let _ = logs();
    let stream = testdata(MAIN_BFRAMES);

    // What the device grants a pool with no frame for the caller to hold.
    let smallest = {
        let config = DecoderConfig::h264().with_output(OutputPool::Allocate { count: 0 });
        let Some(mut decoder) = open_decoder(config) else {
            return;
        };
        access_units(&stream)
            .enumerate()
            .find_map(|(i, au)| {
                decoder
                    .decode(au, i as u64)
                    .expect("decode")
                    .into_iter()
                    .find_map(|e| match e {
                        DecodeEvent::Reconfigured(info) => Some(info.buffers),
                        DecodeEvent::Frame(_) => None,
                    })
            })
            .expect("the stream reports its format")
    };
    probe::metric("smallest_pool_buffers", smallest as f64);

    let config = DecoderConfig::h264().with_output(OutputPool::Allocate { count: COUNT });
    let Some(mut decoder) = open_decoder(config) else {
        return;
    };
    let mut held = Vec::new();
    let mut granted = None;
    let mut exhausted = None;
    for (i, au) in access_units(&stream).enumerate() {
        match decoder.decode(au, i as u64) {
            Ok(events) => {
                for event in events {
                    match event {
                        DecodeEvent::Reconfigured(info) => granted = Some(info.buffers),
                        DecodeEvent::Frame(f) => held.push(f),
                    }
                }
            }
            Err(CodecError::PoolExhausted { held, pool }) => {
                exhausted = Some(format!(
                    "access unit {i} met PoolExhausted with {held} of {pool} buffers held"
                ));
                break;
            }
            Err(CodecError::InvalidConfig(why)) if why.contains("granted") => {
                assert_eq!(
                    probe::mode(),
                    Mode::On,
                    "the grant was checked with the check turned off: {why}"
                );
                probe::note(&format!("refused: {why}"));
                return;
            }
            Err(e) => panic!("decode: {e}"),
        }
    }
    let granted = granted.expect("the stream reports its format");
    probe::metric("granted_buffers", granted as f64);
    let detail = format!(
        "a pool of {COUNT} was granted {granted} buffers, a pool of 0 {smallest}; {} pictures held; {}",
        held.len(),
        exhausted.as_deref().unwrap_or("the pool never ran out")
    );
    probe::note(&detail);
    if granted <= smallest {
        probe::bug("grant-is-device-minimum", &detail);
    }
    if probe::mode() == Mode::On {
        assert!(exhausted.is_none(), "{detail}");
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/333
#[test]
#[ignore = "known-issue probe"]
fn known_issue_msm_vidc_encoder_session_leak() {
    /// The debugfs directory with one `inst_*` entry per driver session.
    const SESSIONS: &str = "/sys/kernel/debug/msm_vidc/core";
    /// More opens than the driver has sessions.
    const OPENS: usize = 40;
    let _sessions = sessions::take(1);
    let _ = logs();
    if !edgefirst_tensor::is_gpu_buffer_available() {
        return probe::skip("no DMA-BUF heap");
    }
    let Some(node) = capabilities()
        .unwrap()
        .into_iter()
        .find(|c| {
            c.engine == Engine::V4l2 && c.codec == Codec::H264 && c.direction == Direction::Encode
        })
        .map(|c| c.device)
    else {
        return probe::skip("no V4L2 H.264 encoder");
    };
    let device = describe(&node);
    probe::note(&format!("encoder {device}"));

    let listed = || {
        std::fs::read_dir(SESSIONS).ok().map(|dir| {
            dir.flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("inst_"))
                .count()
        })
    };
    // The sessions the driver still gives out: how many opens of the node
    // succeed at once. `None` when every one does.
    let free = || {
        let mut files = Vec::new();
        for _ in 0..OPENS {
            match std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&node)
            {
                Ok(f) => files.push(f),
                Err(e) => {
                    probe::note(&format!("open {} of {node}: {e}", files.len() + 1));
                    return Some(files.len());
                }
            }
        }
        None
    };
    let by_list = listed().is_some();
    if !by_list && !device.contains("msm_vidc") {
        return probe::skip(&format!(
            "{SESSIONS} is not readable and the encoder is not msm_vidc"
        ));
    }
    let before = if by_list { listed() } else { free() };
    let Some(before) = before else {
        return probe::skip(&format!(
            "{SESSIONS} is not readable and {OPENS} opens of {node} all succeed"
        ));
    };

    // One encoder, dropped with a frame encoded and its stream not drained.
    {
        let config = EncoderConfig::h264(320, 240, edgefirst_tensor::PixelFormat::Nv12, 30.0);
        let Some(mut enc) = open_encoder(config).expect("encoder open") else {
            return;
        };
        let src = nv12(320, 240);
        paint(&src, 0);
        enc.encode(&src, &FrameOptions::default()).expect("encode");
    }

    let leaked = if by_list {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let now = listed().expect("the session list stays readable");
            if now <= before || Instant::now() >= deadline {
                break now.saturating_sub(before);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    } else {
        before.saturating_sub(free().expect("the session limit stays in reach"))
    };
    probe::metric("leaked_sessions", leaked as f64);
    let detail = format!(
        "{leaked} session left by one dropped encoder ({} before it, counted by {})",
        before,
        if by_list {
            "the debugfs list"
        } else {
            "opens of the node"
        }
    );
    probe::note(&detail);
    if leaked > 0 {
        probe::bug("session-leaked", &detail);
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/334
#[test]
#[ignore = "known-issue probe"]
fn known_issue_msm_vidc_source_change_with_last_buffer() {
    let _sessions = sessions::take(1);
    let _ = logs();
    let Some(mut decoder) = open_decoder(DecoderConfig::h264()) else {
        return;
    };
    let stream = testdata(RESOLUTION_CHANGE);
    let mut sizes = Vec::new();
    let mut formats = Vec::new();
    let mut pts = Vec::new();
    let mut take = |events: Vec<DecodeEvent>| {
        for event in events {
            match event {
                DecodeEvent::Frame(f) => {
                    let t = f.tensor();
                    sizes.push((t.width().unwrap(), t.height().unwrap()));
                    pts.push(f.pts());
                }
                DecodeEvent::Reconfigured(info) => formats.push((info.width, info.height)),
            }
        }
    };
    let stall = |at: &str, e: CodecError| -> ! {
        match e {
            CodecError::Timeout(_) | CodecError::PoolExhausted { .. } => {
                probe::bug("resolution-change-stall", &format!("{at}: {e}"))
            }
            e => panic!("{at}: {e}"),
        }
    };
    let mut units = 0;
    for (i, au) in access_units(&stream).enumerate() {
        match decoder.decode(au, i as u64) {
            Ok(events) => take(events),
            Err(e) => stall(&format!("access unit {i}"), e),
        }
        units += 1;
    }
    match decoder.flush() {
        Ok(events) => take(events),
        Err(e) => stall("flush", e),
    }

    assert_eq!(formats, vec![(640, 480), (1280, 720)]);
    assert_eq!(sizes.len(), units, "one picture per access unit");
    assert!(sizes[..10].iter().all(|&s| s == (640, 480)), "{sizes:?}");
    assert!(sizes[10..].iter().all(|&s| s == (1280, 720)), "{sizes:?}");
    pts.sort_unstable();
    assert_eq!(pts, (0..units as u64).collect::<Vec<_>>());
}
