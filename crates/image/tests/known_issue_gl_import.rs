// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Hardware probes for the known issues in the GL backend's DMA-BUF import
//! and render paths.
//!
//! Each probe drives a `GLProcessorThreaded` directly and compares its output
//! with the CPU backend's. A probe reads its mode from the environment and
//! never sets a variable.

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(all(target_os = "linux", feature = "opengl"))]

use std::io::{Read, Seek};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::OpenOptionsExt;
use std::sync::{Mutex, Once};

use edgefirst_image::{
    CPUProcessor, ComputeBackend, Error, GLProcessorThreaded, ImageProcessor, ImageProcessorConfig,
    ImageProcessorTrait,
};
use edgefirst_tensor::known_issue::probe::{self, Mode};
use edgefirst_tensor::{
    ColorEncoding, ColorRange, Colorimetry, CpuAccess, DType, PixelFormat, PlaneDescriptor, Region,
    Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};

/// The mean colour error, in levels, above which GL output counts as wrong.
const WRONG_MEAN: f64 = 6.0;

/// The mean luma error, in levels, above which an NV12 destination counts as
/// wrong.
const WRONG_LUMA_MEAN: f64 = 4.0;

/// The plane-offset alignment the Mali and Adreno imports need.
const OFFSET_ALIGN: usize = 64;

static LOG_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Keeps the log lines the probes report.
struct LogCapture;

impl log::Log for LogCapture {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Debug
    }

    fn log(&self, record: &log::Record) {
        const KEPT: [&str; 10] = [
            "GL_RENDERER",
            "verify_dma_buf_roundtrip",
            "EDGEFIRST_",
            "DMA-buf verification",
            "GLConverter created",
            "attachment mode",
            "import natively",
            "EGL image creation failed",
            "EGLImage creation failed",
            "destination import refused",
        ];
        let line = record.args().to_string();
        if KEPT.iter().any(|k| line.contains(k)) {
            LOG_LINES.lock().unwrap().push(line);
        }
    }

    fn flush(&self) {}
}

/// The captured log lines that contain `needle`.
fn logged(needle: &str) -> Vec<String> {
    LOG_LINES
        .lock()
        .unwrap()
        .iter()
        .filter(|l| l.contains(needle))
        .cloned()
        .collect()
}

/// The number of log lines captured so far.
fn log_mark() -> usize {
    LOG_LINES.lock().unwrap().len()
}

/// The log lines captured after `mark` that contain `needle`.
fn logged_since(mark: usize, needle: &str) -> Vec<String> {
    LOG_LINES.lock().unwrap()[mark..]
        .iter()
        .filter(|l| l.contains(needle))
        .cloned()
        .collect()
}

/// Reports each distinct captured log line that contains `needle` as a note.
fn note_logged(needle: &str) {
    let mut seen = Vec::new();
    for line in logged(needle) {
        if !seen.contains(&line) {
            probe::note(&line);
            seen.push(line);
        }
    }
}

/// A GL processor, or `None` after a skip report when the host has none.
fn gl_or_skip() -> Option<GLProcessorThreaded> {
    static CAPTURE: Once = Once::new();
    CAPTURE.call_once(|| {
        if log::set_logger(&LogCapture).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
    });
    match GLProcessorThreaded::new(None) {
        Ok(gl) => {
            note_logged("GL_RENDERER");
            note_logged("GLConverter created");
            Some(gl)
        }
        Err(e) => {
            probe::skip(&format!("no GL backend: {e}"));
            None
        }
    }
}

/// A `w`x`h` DMA-BUF image, or `None` after a skip report when the host
/// serves none.
fn dma_image(w: usize, h: usize, fmt: PixelFormat) -> Option<TensorDyn> {
    match TensorDyn::image(
        w,
        h,
        fmt,
        DType::U8,
        Some(TensorMemory::DmaBuf),
        CpuAccess::ReadWrite,
    ) {
        Ok(t) if t.memory() == TensorMemory::DmaBuf => Some(t),
        Ok(t) => {
            probe::skip(&format!(
                "a {w}x{h} {fmt:?} DMA-BUF request landed on {:?}",
                t.memory()
            ));
            None
        }
        Err(e) => {
            probe::skip(&format!("no DMA-BUF for a {w}x{h} {fmt:?} image: {e}"));
            None
        }
    }
}

/// A DMA-BUF of `bytes` bytes, or `None` after a skip report when the host
/// serves none.
fn dma_buffer(bytes: usize) -> Option<TensorDyn> {
    match TensorDyn::new(&[bytes], DType::U8, Some(TensorMemory::DmaBuf), None) {
        Ok(b) if b.memory() == TensorMemory::DmaBuf => Some(b),
        Ok(b) => {
            probe::skip(&format!(
                "a {bytes}-byte DMA-BUF request landed on {:?}",
                b.memory()
            ));
            None
        }
        Err(e) => {
            probe::skip(&format!("no {bytes}-byte DMA-BUF: {e}"));
            None
        }
    }
}

/// A `w`x`h` image in host memory.
fn mem_image(w: usize, h: usize, fmt: PixelFormat) -> TensorDyn {
    TensorDyn::image(
        w,
        h,
        fmt,
        DType::U8,
        Some(TensorMemory::Mem),
        CpuAccess::ReadWrite,
    )
    .expect("host image")
}

fn bt601_limited() -> Colorimetry {
    Colorimetry::default()
        .with_encoding(ColorEncoding::Bt601)
        .with_range(ColorRange::Limited)
}

/// The RGBA of the test picture at (`x`, `y`) of a `w`x`h` frame. No colour
/// channel is below 32.
fn rgba_at(x: usize, y: usize, w: usize, h: usize) -> [u8; 4] {
    [
        (32 + 191 * x / (w - 1)) as u8,
        (32 + 191 * y / (h - 1)) as u8,
        (255 - 191 * (x + y) / (w + h - 2)) as u8,
        255,
    ]
}

/// The Y, U, V of the test picture at luma position (`x`, `y`) of a `w`x`h`
/// frame.
fn yuv_at(x: usize, y: usize, w: usize, h: usize) -> [u8; 3] {
    [
        (16 + 219 * (x + y) / (w + h - 2)) as u8,
        (88 + 80 * y / (h - 1)) as u8,
        (168 - 80 * x / (w - 1)) as u8,
    ]
}

/// Writes the test picture into a packed `Rgb` or `Rgba` image.
fn fill_rgb(t: &TensorDyn) {
    let (w, h) = (t.width().unwrap(), t.height().unwrap());
    let channels = t.format().unwrap().channels();
    let stride = t.effective_row_stride().unwrap_or(w * channels);
    let mut m = t.map_bytes(CpuAccess::ReadWrite).expect("map image");
    let s = m.as_mut_slice();
    for y in 0..h {
        for x in 0..w {
            s[y * stride + x * channels..][..channels]
                .copy_from_slice(&rgba_at(x, y, w, h)[..channels]);
        }
    }
}

/// Writes one semi-planar frame of the test picture into `bytes`: `w`x`h`
/// luma at `stride`, then the interleaved chroma of `fmt`. `mirrored` writes
/// the picture rotated by 180 degrees.
fn write_semi_planar(
    bytes: &mut [u8],
    fmt: PixelFormat,
    (w, h): (usize, usize),
    stride: usize,
    mirrored: bool,
) {
    let layout = fmt.chroma_layout().expect("semi-planar format");
    let at = |x: usize, y: usize| {
        if mirrored {
            yuv_at(w - 1 - x, h - 1 - y, w, h)
        } else {
            yuv_at(x, y, w, h)
        }
    };
    for y in 0..h {
        for x in 0..w {
            bytes[y * stride + x] = at(x, y)[0];
        }
    }
    let chroma = &mut bytes[stride * h..];
    let pitch = stride * layout.uv_rows_per_luma;
    let chroma_w = w.div_ceil(1 << layout.shift_x);
    let chroma_h = h.div_ceil(1 << layout.shift_y);
    for cy in 0..chroma_h {
        for cx in 0..chroma_w {
            let [_, u, v] = at(cx << layout.shift_x, cy << layout.shift_y);
            chroma[cy * pitch + 2 * cx] = u;
            chroma[cy * pitch + 2 * cx + 1] = v;
        }
    }
}

/// Writes the test picture into a single-buffer `Nv12`, `Nv16` or `Nv24`
/// image and tags it BT.601 limited range.
fn fill_semi_planar(t: &mut TensorDyn, mirrored: bool) {
    let (w, h) = (t.width().unwrap(), t.height().unwrap());
    let fmt = t.format().unwrap();
    let stride = t.effective_row_stride().unwrap_or(w);
    {
        let mut m = t.map_bytes(CpuAccess::ReadWrite).expect("map image");
        write_semi_planar(m.as_mut_slice(), fmt, (w, h), stride, mirrored);
    }
    t.set_colorimetry(Some(bt601_limited()));
}

/// Writes the test picture into a `Yuyv` or `Vyuy` image and tags it BT.601
/// limited range.
fn fill_packed_422(t: &mut TensorDyn) {
    let (w, h) = (t.width().unwrap(), t.height().unwrap());
    let vyuy = t.format() == Some(PixelFormat::Vyuy);
    let stride = t.effective_row_stride().unwrap_or(w * 2);
    {
        let mut m = t.map_bytes(CpuAccess::ReadWrite).expect("map image");
        let s = m.as_mut_slice();
        for y in 0..h {
            for x in (0..w).step_by(2) {
                let [y0, u, v] = yuv_at(x, y, w, h);
                let [y1, _, _] = yuv_at(x + 1, y, w, h);
                let pair = if vyuy { [v, y0, u, y1] } else { [y0, u, y1, v] };
                s[y * stride + 2 * x..][..4].copy_from_slice(&pair);
            }
        }
    }
    t.set_colorimetry(Some(bt601_limited()));
}

/// The first `rows` rows of `t`, `row_bytes` each, without row padding.
fn rows_of(t: &TensorDyn, row_bytes: usize, rows: usize) -> Vec<u8> {
    let stride = t.effective_row_stride().unwrap_or(row_bytes);
    let m = t.map_bytes(CpuAccess::Read).expect("map for read");
    let s = m.as_slice();
    (0..rows)
        .flat_map(|y| s[y * stride..y * stride + row_bytes].iter().copied())
        .collect()
}

/// The RGBA pixels of `t`.
fn rgba_of(t: &TensorDyn) -> Vec<u8> {
    let (w, h) = (t.width().unwrap(), t.height().unwrap());
    rows_of(t, w * 4, h)
}

/// The CPU backend's conversion of `src` to a `w`x`h` RGBA image.
fn cpu_rgba(src: &TensorDyn, w: usize, h: usize) -> Vec<u8> {
    let mut dst = mem_image(w, h, PixelFormat::Rgba);
    CPUProcessor::new()
        .convert(src, &mut dst, None)
        .expect("CPU reference convert");
    rgba_of(&dst)
}

/// How far GL output is from its reference.
#[derive(Debug, Clone, Copy)]
struct Diff {
    /// The largest colour-channel difference.
    max: u8,
    /// The mean colour-channel difference.
    mean: f64,
    /// The fraction of pixels whose colour channels are all zero.
    zeros: f64,
}

impl Diff {
    /// Compares the first `colour` channels of each `channels`-byte pixel.
    fn of(got: &[u8], want: &[u8], channels: usize, colour: usize) -> Self {
        assert_eq!(got.len(), want.len(), "compared buffers differ in size");
        let (mut max, mut sum, mut zeros) = (0u8, 0u64, 0usize);
        let pixels = got.len() / channels;
        for (g, w) in got.chunks_exact(channels).zip(want.chunks_exact(channels)) {
            for (a, b) in g[..colour].iter().zip(&w[..colour]) {
                let d = a.abs_diff(*b);
                max = max.max(d);
                sum += u64::from(d);
            }
            zeros += usize::from(g[..colour].iter().all(|&v| v == 0));
        }
        Self {
            max,
            mean: sum as f64 / (pixels * colour) as f64,
            zeros: zeros as f64 / pixels as f64,
        }
    }

    /// The comparison of two RGBA buffers, alpha excluded.
    fn rgba(got: &[u8], want: &[u8]) -> Self {
        Self::of(got, want, 4, 3)
    }

    fn describe(&self) -> String {
        format!(
            "max diff {}, mean diff {:.2}, zero pixels {:.1}%",
            self.max,
            self.mean,
            self.zeros * 100.0
        )
    }
}

/// How a GL processor has fed its sources and destinations so far.
#[derive(Debug, Clone, Copy)]
struct Feeds {
    /// Sources sampled through a DMA-BUF import.
    imports: u64,
    /// Sources uploaded from the CPU or a PBO.
    uploads: u64,
    /// Source imports that were attempted and declined.
    declines: u64,
    /// Destination imports that fell back.
    dst_fallbacks: u64,
    /// Lookups of the import cache the external sampler and the native
    /// packed-RGB import use.
    sampler_lookups: u64,
    /// Lookups of the R8-view import cache.
    r8_lookups: u64,
    /// Lookups of the chroma-view import cache.
    chroma_lookups: u64,
}

impl Feeds {
    fn now(gl: &GLProcessorThreaded) -> Self {
        let c = gl.convert_stats().expect("convert stats");
        let e = gl.egl_cache_stats().expect("import cache stats");
        Self {
            imports: c.src_imports,
            uploads: c.src_uploads + c.src_pbo_uploads,
            declines: c.zero_copy_declines,
            dst_fallbacks: c.dst_import_fallbacks,
            sampler_lookups: e.src.hits + e.src.misses,
            r8_lookups: e.nv_r8.hits + e.nv_r8.misses,
            chroma_lookups: e.nv_uv.hits + e.nv_uv.misses,
        }
    }

    /// The feeds made after `before`.
    fn since(gl: &GLProcessorThreaded, before: Self) -> Self {
        let now = Self::now(gl);
        Self {
            imports: now.imports - before.imports,
            uploads: now.uploads - before.uploads,
            declines: now.declines - before.declines,
            dst_fallbacks: now.dst_fallbacks - before.dst_fallbacks,
            sampler_lookups: now.sampler_lookups - before.sampler_lookups,
            r8_lookups: now.r8_lookups - before.r8_lookups,
            chroma_lookups: now.chroma_lookups - before.chroma_lookups,
        }
    }

    /// Whether every source was sampled through the external-sampler or
    /// native import and none through the R8 view or an upload.
    fn sampler_only(&self) -> bool {
        self.sampler_lookups > 0 && self.r8_lookups == 0 && self.declines == 0 && self.uploads == 0
    }
}

/// Whether `gl` samples DMA-BUF sources through an import. Reports a skip and
/// returns `false` when it uploads them.
fn imports_dma_or_skip(gl: &mut GLProcessorThreaded) -> bool {
    let Some(src) = dma_image(320, 240, PixelFormat::Rgba) else {
        return false;
    };
    fill_rgb(&src);
    let mut dst = mem_image(320, 240, PixelFormat::Rgba);
    let before = Feeds::now(gl);
    gl.convert(&src, &mut dst, None)
        .expect("GL convert of an RGBA DMA-BUF source");
    if Feeds::since(gl, before).imports == 0 {
        probe::skip(
            "the GL backend does not import DMA-BUF sources on this host \
             (its transfer backend is not dmabuf)",
        );
        return false;
    }
    true
}

/// Converts `src` into `dst` on GL. Returns `false` after a note when the
/// workaround is on and GL declines with a message containing `on_decline`.
///
/// # Panics
///
/// On every other GL error.
fn gl_convert(
    gl: &mut GLProcessorThreaded,
    src: &TensorDyn,
    dst: &mut TensorDyn,
    on_decline: Option<&str>,
) -> bool {
    settle(gl.convert(src, dst, None), on_decline)
}

/// The outcome of a GL convert, as [`gl_convert`] reports it.
fn settle(result: Result<(), Error>, on_decline: Option<&str>) -> bool {
    match result {
        Ok(()) => true,
        Err(Error::NotSupported(m))
            if probe::mode() == Mode::On && on_decline.is_some_and(|n| m.contains(n)) =>
        {
            probe::note(&format!(
                "the GL backend declined and leaves the conversion to the next backend: {m}"
            ));
            false
        }
        Err(e) => {
            note_logged("mage creation failed");
            panic!("GL convert failed: {e}")
        }
    }
}

/// [`gl_convert`] into an NV12 destination. On a GPU whose policy is not to
/// render NV12 destinations it passes the decline to `absent` and returns
/// `false`.
fn gl_convert_to_nv12(
    gl: &mut GLProcessorThreaded,
    src: &TensorDyn,
    dst: &mut TensorDyn,
    on_decline: &str,
    absent: fn(&str),
) -> bool {
    match gl.convert(src, dst, None) {
        Err(Error::NotSupported(m)) if m.contains("NV12 destinations on this GPU") => {
            absent(&m);
            false
        }
        result => settle(result, Some(on_decline)),
    }
}

/// Fails with `token` when the workaround is off, and with a plain panic when
/// it is on.
fn wrong(token: &str, detail: &str) -> ! {
    if probe::mode() == Mode::Off {
        probe::bug(token, detail)
    }
    panic!("wrong GL output with the workaround on: {detail}")
}

/// A two-buffer `w`x`h` NV12 image of the test picture: luma and chroma in
/// separate DMA-BUFs. `None` after a skip report when the host serves none.
fn two_buffer_nv12(w: usize, h: usize) -> Option<TensorDyn> {
    let alloc = |rows: usize, name: &str| match Tensor::<u8>::new(
        &[rows, w],
        Some(TensorMemory::DmaBuf),
        Some(name),
    ) {
        Ok(t) if t.memory() == TensorMemory::DmaBuf => Some(t),
        Ok(t) => {
            probe::skip(&format!("a DMA-BUF request landed on {:?}", t.memory()));
            None
        }
        Err(e) => {
            probe::skip(&format!("no DMA-BUF for an NV12 plane: {e}"));
            None
        }
    };
    let luma = alloc(h, "luma")?;
    let chroma = alloc(h / 2, "chroma")?;
    let mut frame = vec![0u8; w * h * 3 / 2];
    write_semi_planar(&mut frame, PixelFormat::Nv12, (w, h), w, false);
    luma.map().expect("map luma").as_mut_slice()[..w * h].copy_from_slice(&frame[..w * h]);
    chroma.map().expect("map chroma").as_mut_slice()[..w * h / 2].copy_from_slice(&frame[w * h..]);
    let mut image = Tensor::<u8>::from_planes(luma, chroma, PixelFormat::Nv12)
        .map(TensorDyn::from)
        .expect("two-buffer NV12 image");
    image.set_colorimetry(Some(bt601_limited()));
    Some(image)
}

/// A `w`x`h` NV12 frame of the test picture at a plane offset that is not
/// 64-byte aligned inside a larger DMA-BUF, with that offset.
fn nv12_at_unaligned_offset(w: usize, h: usize) -> Option<(TensorDyn, usize)> {
    let mut src = dma_image(w, h * 3, PixelFormat::Nv12)?;
    let stride = src.effective_row_stride().unwrap_or(w);
    let frame = stride * h * 3 / 2;
    let offset = frame.next_multiple_of(OFFSET_ALIGN) + OFFSET_ALIGN / 2;
    {
        let mut m = src.map_bytes(CpuAccess::ReadWrite).expect("map frames");
        let s = m.as_mut_slice();
        s.fill(0);
        write_semi_planar(&mut s[offset..], PixelFormat::Nv12, (w, h), stride, false);
    }
    src.set_logical_shape(&[h * 3 / 2, w])
        .expect("one frame's geometry");
    src.set_plane_offset(offset);
    src.set_colorimetry(Some(bt601_limited()));
    assert_eq!(src.plane_offset(), Some(offset), "the plane offset is set");
    assert_eq!(src.height(), Some(h), "the frame is {h} rows");
    assert_ne!(offset % OFFSET_ALIGN, 0, "the plane offset is unaligned");
    Some((src, offset))
}

/// Converts an NV12 DMA-BUF frame at an unaligned plane offset on GL and
/// returns a finding when the output differs from the CPU's. `None` after a
/// skip report.
fn nv12_offset_source_finding(gl: &mut GLProcessorThreaded) -> Option<Vec<String>> {
    let (w, h) = (640, 480);
    let (src, offset) = nv12_at_unaligned_offset(w, h)?;
    let want = cpu_rgba(&src, w, h);
    let mut dst = mem_image(w, h, PixelFormat::Rgba);
    let before = Feeds::now(gl);
    gl_convert(gl, &src, &mut dst, None);
    let took = Feeds::since(gl, before);
    let d = Diff::rgba(&rgba_of(&dst), &want);
    probe::note(&format!(
        "NV12 source at plane offset {offset}: imports {}, uploads {}, {}",
        took.imports,
        took.uploads,
        d.describe()
    ));
    if probe::mode() == Mode::Off {
        assert!(
            took.imports > 0 && took.declines == 0,
            "the NV12 source at offset {offset} was not imported with the workaround off: {took:?}"
        );
    }
    Some(if d.mean > WRONG_MEAN {
        vec![format!(
            "NV12 source at plane offset {offset}: {}",
            d.describe()
        )]
    } else {
        Vec::new()
    })
}

/// New kernel log records, read from `/dev/kmsg`.
struct KernelLog(Option<std::fs::File>);

impl KernelLog {
    /// Opens the kernel log at its end. Reads nothing when the log cannot be
    /// opened.
    fn open() -> Self {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open("/dev/kmsg")
            .ok()
            .filter(|mut f| f.seek(std::io::SeekFrom::End(0)).is_ok());
        Self(file)
    }

    /// The messages logged since the last call, or `None` when the log
    /// cannot be read.
    fn drain(&mut self) -> Option<Vec<String>> {
        let file = self.0.as_mut()?;
        let mut messages = Vec::new();
        let mut record = [0u8; 8192];
        loop {
            match file.read(&mut record) {
                Ok(0) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&record[..n]);
                    let message = text.split_once(';').map_or("", |(_, m)| m);
                    messages.push(message.lines().next().unwrap_or("").to_string());
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.raw_os_error() == Some(libc::EPIPE) => {}
                Err(_) => return None,
            }
        }
        Some(messages)
    }
}

/// A DMA-BUF exported from a DRM dumb buffer of `width`x`height` 32-bit
/// pixels on the first card node that creates one, with its row pitch.
fn drm_dumb_dmabuf(width: u32, height: u32) -> Result<(OwnedFd, usize), String> {
    #[repr(C)]
    #[derive(Default)]
    struct CreateDumb {
        height: u32,
        width: u32,
        bpp: u32,
        flags: u32,
        handle: u32,
        pitch: u32,
        size: u64,
    }
    #[repr(C)]
    struct PrimeHandle {
        handle: u32,
        flags: u32,
        fd: i32,
    }
    #[repr(C)]
    struct DestroyDumb {
        handle: u32,
    }
    const MODE_CREATE_DUMB: libc::c_ulong = 0xC020_64B2;
    const MODE_DESTROY_DUMB: libc::c_ulong = 0xC004_64B4;
    const PRIME_HANDLE_TO_FD: libc::c_ulong = 0xC00C_642D;

    let mut last = String::from("no /dev/dri/card* node");
    for index in 0..4 {
        let path = format!("/dev/dri/card{index}");
        let card = match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
        {
            Ok(card) => card,
            Err(e) => {
                last = format!("{path}: {e}");
                continue;
            }
        };
        let mut create = CreateDumb {
            height,
            width,
            bpp: 32,
            ..Default::default()
        };
        // SAFETY: `create` is the argument block of this ioctl and outlives the call.
        if unsafe { libc::ioctl(card.as_raw_fd(), MODE_CREATE_DUMB as _, &mut create) } != 0 {
            last = format!(
                "{path}: creating a dumb buffer failed: {}",
                std::io::Error::last_os_error()
            );
            continue;
        }
        let mut prime = PrimeHandle {
            handle: create.handle,
            flags: (libc::O_CLOEXEC | libc::O_RDWR) as u32,
            fd: -1,
        };
        // SAFETY: `prime` is the argument block of this ioctl and outlives the call.
        let exported =
            unsafe { libc::ioctl(card.as_raw_fd(), PRIME_HANDLE_TO_FD as _, &mut prime) } == 0;
        let export_error = std::io::Error::last_os_error();
        let mut destroy = DestroyDumb {
            handle: create.handle,
        };
        // SAFETY: `destroy` is the argument block of this ioctl and outlives the call.
        unsafe { libc::ioctl(card.as_raw_fd(), MODE_DESTROY_DUMB as _, &mut destroy) };
        if !exported {
            last = format!("{path}: exporting the dumb buffer failed: {export_error}");
            continue;
        }
        // SAFETY: the export returned a new fd this process owns.
        let fd = unsafe { OwnedFd::from_raw_fd(prime.fd) };
        return Ok((fd, create.pitch as usize));
    }
    Err(last)
}

/// A CPU-only image processor, used to import foreign DMA-BUFs as images.
fn importer() -> ImageProcessor {
    ImageProcessor::with_config(ImageProcessorConfig {
        backend: ComputeBackend::Cpu,
        ..Default::default()
    })
    .expect("CPU image processor")
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/304
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vivante_yuyv_to_nv12_luma() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    gl.set_soft_declines(false).expect("soft declines off");
    let (sw, sh, dw, dh) = (1280, 720, 640, 360);
    let Some(mut src) = dma_image(sw, sh, PixelFormat::Yuyv) else {
        return;
    };
    fill_packed_422(&mut src);
    let Some(mut dst) = dma_image(dw, dh, PixelFormat::Nv12) else {
        return;
    };
    dst.set_colorimetry(Some(bt601_limited()));
    let mut reference = mem_image(dw, dh, PixelFormat::Nv12);
    reference.set_colorimetry(Some(bt601_limited()));
    CPUProcessor::new()
        .convert(&src, &mut reference, None)
        .expect("CPU reference convert");

    let before = Feeds::now(&gl);
    if !gl_convert_to_nv12(
        &mut gl,
        &src,
        &mut dst,
        "does not render NV12 destinations from",
        probe::skip,
    ) {
        return;
    }
    let took = Feeds::since(&gl, before);
    assert!(
        took.imports > 0 && took.dst_fallbacks == 0,
        "the YUYV source was not rendered into the NV12 DMA-BUF from an import: {took:?}"
    );
    let (got, want) = (
        rows_of(&dst, dw, dh * 3 / 2),
        rows_of(&reference, dw, dh * 3 / 2),
    );
    let luma = Diff::of(&got[..dw * dh], &want[..dw * dh], 1, 1);
    let chroma = Diff::of(&got[dw * dh..], &want[dw * dh..], 1, 1);
    probe::metric("luma_mean_diff", luma.mean);
    probe::metric("luma_max_diff", f64::from(luma.max));
    probe::metric("chroma_mean_diff", chroma.mean);
    if luma.mean > WRONG_LUMA_MEAN {
        wrong(
            "wrong-luma",
            &format!(
                "{sw}x{sh} YUYV to {dw}x{dh} NV12: luma {}; chroma mean diff {:.2}",
                luma.describe(),
                chroma.mean
            ),
        );
    }
}

/// Converts a `size` DMA-BUF of `fmt` to RGBA on `gl`. Returns the difference
/// from the CPU conversion and the feeds the convert made, or `None` after a
/// skip report when the buffer cannot be allocated.
fn packed_422_through_gl(
    gl: &mut GLProcessorThreaded,
    fmt: PixelFormat,
    (w, h): (usize, usize),
) -> Option<Result<(Diff, Feeds), Error>> {
    let mut src = dma_image(w, h, fmt)?;
    fill_packed_422(&mut src);
    let want = cpu_rgba(&src, w, h);
    let mut dst = mem_image(w, h, PixelFormat::Rgba);
    let before = Feeds::now(gl);
    Some(
        gl.convert(&src, &mut dst, None)
            .map(|()| (Diff::rgba(&rgba_of(&dst), &want), Feeds::since(gl, before))),
    )
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/305
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vyuy_dmabuf_import() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    let mut missampled = Vec::new();
    let mut refused = 0;
    for size in [(640, 480), (1280, 720), (1920, 1080)] {
        let (w, h) = size;
        let Some(control) = packed_422_through_gl(&mut gl, PixelFormat::Yuyv, size) else {
            return;
        };
        let baseline = match control {
            Ok((d, took)) if took.imports > 0 && took.declines == 0 => {
                probe::note(&format!("YUYV {w}x{h} control, imported: {}", d.describe()));
                probe::metric(&format!("yuyv_mean_diff_{w}x{h}"), d.mean);
                d.mean
            }
            Ok(_) => {
                probe::note(&format!(
                    "no YUYV {w}x{h} control: the driver refused the YUYV DMA-BUF import"
                ));
                0.0
            }
            Err(e) => {
                probe::note(&format!("no YUYV {w}x{h} control: GL convert failed: {e}"));
                0.0
            }
        };
        let mark = log_mark();
        let Some(vyuy) = packed_422_through_gl(&mut gl, PixelFormat::Vyuy, size) else {
            return;
        };
        let refusals = logged_since(mark, "mage creation failed");
        let (d, took) = match vyuy {
            Ok(converted) => converted,
            Err(Error::NotSupported(m))
                if probe::mode() == Mode::On && m.contains("doesn't support") =>
            {
                probe::note(&format!(
                    "the GL backend declined and leaves the conversion to the next backend: {m}"
                ));
                return;
            }
            Err(e) if !refusals.is_empty() => {
                probe::note(&format!(
                    "VYUY {w}x{h}: the driver refused the import ({}); GL convert returned: {e}",
                    refusals.join("; ")
                ));
                refused += 1;
                continue;
            }
            Err(e) => panic!("GL convert of the VYUY {w}x{h} DMA-BUF failed: {e}"),
        };
        probe::note(&format!(
            "VYUY {w}x{h}: imports {}, {}",
            took.imports,
            d.describe()
        ));
        probe::metric(&format!("vyuy_mean_diff_{w}x{h}"), d.mean);
        if took.imports == 0 || took.declines > 0 {
            probe::note(&format!(
                "VYUY {w}x{h}: the driver refused the import: {took:?}"
            ));
            refused += 1;
        } else if d.mean > baseline + WRONG_MEAN {
            missampled.push(format!(
                "{w}x{h} VYUY import: {}; YUYV control mean diff {baseline:.2}",
                d.describe()
            ));
        }
    }
    probe::metric("vyuy_imports_refused", f64::from(refused));
    if !missampled.is_empty() {
        wrong("vyuy-missampled", &missampled.join("; "));
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/306
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mali_unaligned_offset_import() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    let mut zeros = Vec::new();
    let mut other = Vec::new();
    for (pw, ph, region) in [
        (64, 64, Region::new(8, 8, 16, 16)),
        (640, 480, Region::new(8, 8, 320, 240)),
    ] {
        let Some(parent) = dma_image(pw, ph, PixelFormat::Rgba) else {
            return;
        };
        fill_rgb(&parent);
        let view = parent.view(region).expect("source view");
        let offset = view.plane_offset().unwrap_or(0);
        assert_ne!(
            offset % OFFSET_ALIGN,
            0,
            "the view's plane offset {offset} is unaligned"
        );
        let (x0, y0, w, h) = (region.x, region.y, region.width, region.height);
        let want: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).flat_map(move |x| rgba_at(x0 + x, y0 + y, pw, ph)))
            .collect();
        let mut dst = mem_image(w, h, PixelFormat::Rgba);
        let before = Feeds::now(&gl);
        gl_convert(&mut gl, &view, &mut dst, None);
        let took = Feeds::since(&gl, before);
        let d = Diff::rgba(&rgba_of(&dst), &want);
        let case = format!(
            "{w}x{h} RGBA view at ({x0},{y0}) of {pw}x{ph}, plane offset {offset}: {}",
            d.describe()
        );
        probe::note(&format!("{case}; imports {}", took.imports));
        if probe::mode() == Mode::Off {
            assert!(
                took.imports > 0 && took.declines == 0,
                "the view was not imported with the workaround off: {took:?}"
            );
        }
        if d.zeros > 0.5 {
            zeros.push(case);
        } else if d.max > 1 {
            other.push(case);
        }
    }
    let Some(nv12) = nv12_offset_source_finding(&mut gl) else {
        return;
    };
    other.extend(nv12);
    if !zeros.is_empty() {
        zeros.extend(other);
        wrong("zeros-sampled", &zeros.join("; "));
    }
    if !other.is_empty() {
        wrong("wrong-pixels", &other.join("; "));
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/306
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mali_unaligned_offset_destination() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    const W: usize = 16;
    const H: usize = 16;
    const PITCH: usize = 256;
    const BLANK: u8 = 0x55;
    let src = mem_image(W, H, PixelFormat::Rgba);
    fill_rgb(&src);
    let want = cpu_rgba(&src, W, H);
    let mut faults = Vec::new();
    let mut other = Vec::new();
    for offset in [2048 + 4, 2048 + 32] {
        let Some(buffer) = dma_buffer(offset + H * PITCH) else {
            return;
        };
        {
            let mut m = buffer.map_bytes(CpuAccess::Write).expect("map buffer");
            m.as_mut_slice().fill(BLANK);
        }
        let plane = PlaneDescriptor::new(buffer.dmabuf().expect("DMA-BUF fd"))
            .expect("plane descriptor")
            .with_stride(PITCH)
            .with_offset(offset);
        let mut dst = importer()
            .import_image(plane, None, W, H, PixelFormat::Rgba, DType::U8, None)
            .expect("destination import");
        let lookups = |gl: &GLProcessorThreaded| {
            let e = gl.egl_cache_stats().expect("import cache stats");
            e.dst.hits + e.dst.misses
        };
        let before = (Feeds::now(&gl), lookups(&gl));
        let result = gl.convert(&src, &mut dst, None);
        let took = Feeds::since(&gl, before.0);
        let imported = lookups(&gl) - before.1;
        let case = format!("{W}x{H} RGBA destination at plane offset {offset}");
        probe::note(&format!(
            "{case}: {}; destination imports {imported}, fallbacks {}",
            match &result {
                Ok(()) => "converted".to_owned(),
                Err(e) => e.to_string(),
            },
            took.dst_fallbacks
        ));
        if probe::mode() == Mode::Off && result.is_ok() {
            assert!(
                imported > 0 && took.dst_fallbacks == 0,
                "the destination was not imported with the workaround off"
            );
        }
        if let Err(e) = result {
            faults.push(format!("{case}: {e}"));
            continue;
        }
        let got = rgba_of(&dst);
        let d = Diff::rgba(&got, &want);
        if d.max > 1 {
            other.push(format!("{case}: {}", d.describe()));
        }
    }
    if !faults.is_empty() {
        faults.extend(other);
        wrong("destination-fault", &faults.join("; "));
    }
    if !other.is_empty() {
        wrong("wrong-pixels", &other.join("; "));
    }
}

/// A destination that renders `w`x`h` pixels of `fmt` at byte `offset` of
/// `buffer`.
fn destination_at(
    buffer: &TensorDyn,
    offset: usize,
    w: usize,
    h: usize,
    fmt: PixelFormat,
) -> TensorDyn {
    let plane = PlaneDescriptor::new(buffer.dmabuf().expect("DMA-BUF fd"))
        .expect("plane descriptor")
        .with_offset(offset);
    importer()
        .import_image(plane, None, w, h, fmt, DType::U8, None)
        .expect("destination import")
}

/// Converts the host RGBA test picture into `dst` on GL and returns the
/// destination import fallbacks the convert took.
fn render_test_picture(gl: &mut GLProcessorThreaded, dst: &mut TensorDyn) -> u64 {
    let (w, h) = (dst.width().unwrap(), dst.height().unwrap());
    let src = mem_image(w, h, PixelFormat::Rgba);
    fill_rgb(&src);
    let before = Feeds::now(gl);
    gl_convert(gl, &src, dst, None);
    Feeds::since(gl, before).dst_fallbacks
}

/// The difference between `rendered`, `w`x`h` pixels of `channels` bytes at
/// `stride`, and the test picture.
fn picture_diff(rendered: &[u8], w: usize, h: usize, channels: usize, stride: usize) -> Diff {
    let got: Vec<u8> = (0..h)
        .flat_map(|y| {
            rendered[y * stride..y * stride + w * channels]
                .iter()
                .copied()
        })
        .collect();
    let want: Vec<u8> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| rgba_at(x, y, w, h).into_iter().take(channels)))
        .collect();
    Diff::of(&got, &want, channels, 3)
}

/// Whether a destination fell back because its FBO attachment failed with
/// `GL_OUT_OF_MEMORY`, going by the `refusals` logged for it.
fn out_of_memory_attach(fallbacks: u64, refusals: &[String]) -> bool {
    fallbacks > 0 && refusals.iter().any(|r| r.contains("0x505"))
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/307
#[test]
#[ignore = "known-issue probe"]
fn known_issue_mali_texture_fbo_attachment() {
    if !std::path::Path::new("/dev/neutron0").exists() {
        probe::skip("no /dev/neutron0: not an i.MX 95 with the Neutron NPU");
        return;
    }
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    note_logged("attachment mode");
    let renderbuffer = !logged("attachment mode: renderbuffer").is_empty();
    assert_eq!(
        renderbuffer,
        probe::mode() == Mode::On,
        "EDGEFIRST_OPENGL_RENDERSURFACE=1 must be set with the workaround on and unset with it off"
    );

    const BUFFER_BYTES: usize = 10_276_864;
    const TENSOR_OFFSET: usize = 3_450_400;
    let (w, h) = (640, 640);
    let mut symptom = Vec::new();
    let mut failures = Vec::new();

    for fmt in [PixelFormat::Rgba, PixelFormat::Rgb] {
        let Some(buffer) = dma_buffer(BUFFER_BYTES) else {
            return;
        };
        let mut dst = destination_at(&buffer, TENSOR_OFFSET, w, h, fmt);
        let mark = log_mark();
        let fallbacks = render_test_picture(&mut gl, &mut dst);
        let refusals = logged_since(mark, "destination import refused");
        let channels = fmt.channels();
        let d = {
            let m = buffer.map_bytes(CpuAccess::Read).expect("map buffer");
            picture_diff(&m.as_slice()[TENSOR_OFFSET..], w, h, channels, w * channels)
        };
        let case = format!(
            "dma_heap buffer of {BUFFER_BYTES} bytes, {fmt:?} {w}x{h} at offset {TENSOR_OFFSET}: \
             destination import fallbacks {fallbacks}, {}; {}",
            d.describe(),
            refusals.join(" | ")
        );
        probe::note(&case);
        if out_of_memory_attach(fallbacks, &refusals) {
            symptom.push(case);
        } else if fallbacks > 0 || d.max > 2 {
            failures.push(case);
        }
    }

    match drm_dumb_dmabuf(w as u32, h as u32) {
        Err(e) => probe::note(&format!("no DRM dumb buffer destination: {e}")),
        Ok((fd, pitch)) => {
            let plane = PlaneDescriptor::new(fd.as_fd())
                .expect("plane descriptor")
                .with_stride(pitch);
            let mut dst = importer()
                .import_image(plane, None, w, h, PixelFormat::Rgba, DType::U8, None)
                .expect("dumb buffer import");
            let mark = log_mark();
            let fallbacks = render_test_picture(&mut gl, &mut dst);
            let refusals = logged_since(mark, "destination import refused");
            let pixels = match dst.map_bytes(CpuAccess::Read) {
                Ok(m) => picture_diff(m.as_slice(), w, h, 4, pitch).describe(),
                Err(e) => format!("pixels not read: {e}"),
            };
            let case = format!(
                "DRM dumb buffer, Rgba {w}x{h}, pitch {pitch}: destination import fallbacks \
                 {fallbacks}, {pixels}; {}",
                refusals.join(" | ")
            );
            probe::note(&case);
            if out_of_memory_attach(fallbacks, &refusals) {
                symptom.push(case);
            }
        }
    }

    probe::metric("out_of_memory_attachments", symptom.len() as f64);
    if !symptom.is_empty() {
        symptom.extend(failures);
        wrong("texture-attach-refused", &symptom.join("; "));
    }
    assert!(
        failures.is_empty(),
        "the dma_heap destinations were not rendered zero-copy and correctly: {}",
        failures.join("; ")
    );
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/310
#[test]
#[ignore = "known-issue probe"]
fn known_issue_adreno_native_bg24_import() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    note_logged("import natively");
    let (w, h) = (1024, 768);
    let Some(src) = dma_image(w, h, PixelFormat::Rgb) else {
        return;
    };
    fill_rgb(&src);
    let stride = src.effective_row_stride().unwrap_or(w * 3);
    let buffer_bytes = {
        // SAFETY: `stat` is plain data; `fstat` fills it for a valid fd.
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        let fd = src.dmabuf().expect("DMA-BUF fd");
        // SAFETY: `fd` is open and `stat` outlives the call.
        if unsafe { libc::fstat(fd.as_raw_fd(), &mut stat) } == 0 {
            stat.st_size as usize
        } else {
            0
        }
    };
    let page = 4096;
    probe::note(&format!(
        "Rgb {w}x{h}: pitch {stride}, image bytes {}, DMA-BUF bytes {buffer_bytes}; the image \
         ends on a page boundary: {}, at the end of the buffer: {}",
        stride * h,
        (stride * h).is_multiple_of(page),
        stride * h == buffer_bytes
    ));

    let mut kernel_log = KernelLog::open();
    kernel_log.drain();
    let mut findings = Vec::new();
    let mut native = true;
    for (dw, dh) in [(w, h), (w / 2, h / 2)] {
        let want = cpu_rgba(&src, dw, dh);
        let mut dst = mem_image(dw, dh, PixelFormat::Rgba);
        let before = Feeds::now(&gl);
        gl_convert(&mut gl, &src, &mut dst, None);
        let took = Feeds::since(&gl, before);
        native &= took.sampler_only();
        let d = Diff::rgba(&rgba_of(&dst), &want);
        probe::note(&format!(
            "Rgb {w}x{h} to Rgba {dw}x{dh}: native import lookups {}, R8-view lookups {}, {}",
            took.sampler_lookups,
            took.r8_lookups,
            d.describe()
        ));
        if d.mean > WRONG_MEAN {
            findings.push(format!("Rgb {w}x{h} to Rgba {dw}x{dh}: {}", d.describe()));
        }
        let ms = probe::median_ms(2, 20, || {
            gl.convert(&src, &mut dst, None).expect("GL convert");
        });
        probe::metric(&format!("convert_ms_{dw}x{dh}"), ms);
    }
    if probe::mode() == Mode::Off {
        assert!(
            native,
            "the native BG24 import did not feed the source with the workaround off"
        );
    }
    match kernel_log.drain() {
        Some(messages) => {
            let faults: Vec<&String> = messages
                .iter()
                .filter(|m| {
                    let m = m.to_ascii_lowercase();
                    (m.contains("kgsl") || m.contains("adreno")) && m.contains("fault")
                })
                .collect();
            probe::metric("kernel_gpu_fault_records", faults.len() as f64);
            if let Some(first) = faults.first() {
                wrong(
                    "kgsl-page-fault",
                    &format!("{} kernel GPU fault records; first: {first}", faults.len()),
                );
            }
        }
        None => probe::note(
            "the kernel log cannot be read from /dev/kmsg here: read dmesg for kgsl GPU page \
             faults logged during this probe",
        ),
    }
    if !findings.is_empty() {
        wrong("wrong-pixels", &findings.join("; "));
    }
}

/// Renders the test picture into an RGBA destination at an unaligned base
/// offset of a DMA-BUF canvas and returns a finding when the tile is wrong
/// or misplaced. `None` after a skip report.
fn unaligned_destination_finding(gl: &mut GLProcessorThreaded) -> Option<Vec<String>> {
    const BLANK: u8 = 0x55;
    let (cw, ch, w, h) = (640, 480, 320, 240);
    let canvas = dma_image(cw, ch, PixelFormat::Rgba)?;
    let pitch = canvas.effective_row_stride().unwrap_or(cw * 4);
    let offset = 8 * pitch + 8 * 4;
    assert_ne!(offset % OFFSET_ALIGN, 0, "the base offset is unaligned");
    canvas
        .map_bytes(CpuAccess::ReadWrite)
        .expect("map canvas")
        .as_mut_slice()
        .fill(BLANK);
    let plane = PlaneDescriptor::new(canvas.dmabuf().expect("DMA-BUF fd"))
        .expect("plane descriptor")
        .with_stride(pitch)
        .with_offset(offset);
    let mut dst = importer()
        .import_image(plane, None, w, h, PixelFormat::Rgba, DType::U8, None)
        .expect("destination import");
    let fallbacks = render_test_picture(gl, &mut dst);
    let m = canvas.map_bytes(CpuAccess::Read).expect("map canvas");
    let out = m.as_slice();
    let d = picture_diff(&out[offset..], w, h, 4, pitch);
    let origin_written = out[..4] != [BLANK; 4];
    probe::note(&format!(
        "Rgba destination at base offset {offset}: destination import fallbacks {fallbacks}, \
         canvas origin written: {origin_written}, {}",
        d.describe()
    ));
    Some(if d.max > 2 || origin_written {
        vec![format!(
            "Rgba destination at base offset {offset}: canvas origin written: {origin_written}, {}",
            d.describe()
        )]
    } else {
        Vec::new()
    })
}

/// Renders the test picture into an NV12 destination whose chroma plane is
/// at an unaligned offset and returns a finding when it differs from the
/// CPU's. `None` after a skip report.
fn unaligned_nv12_destination_finding(gl: &mut GLProcessorThreaded) -> Option<Vec<String>> {
    let (w, h) = (640, 480);
    let chroma_offset = w * h + OFFSET_ALIGN / 2;
    let bytes = chroma_offset + w * h / 2;
    let buffer = dma_buffer(bytes)?;
    let plane = |offset: usize| {
        PlaneDescriptor::new(buffer.dmabuf().expect("DMA-BUF fd"))
            .expect("plane descriptor")
            .with_stride(w)
            .with_offset(offset)
    };
    let mut dst = importer()
        .import_image(
            plane(0),
            Some(plane(chroma_offset)),
            w,
            h,
            PixelFormat::Nv12,
            DType::U8,
            Some(bt601_limited()),
        )
        .expect("NV12 destination import");
    let src = mem_image(w, h, PixelFormat::Rgba);
    fill_rgb(&src);
    let mut reference = mem_image(w, h, PixelFormat::Nv12);
    reference.set_colorimetry(Some(bt601_limited()));
    CPUProcessor::new()
        .convert(&src, &mut reference, None)
        .expect("CPU reference convert");
    let want = rows_of(&reference, w, h * 3 / 2);
    if !gl_convert_to_nv12(gl, &src, &mut dst, "unaligned plane offset", probe::note) {
        return Some(Vec::new());
    }
    let m = buffer.map_bytes(CpuAccess::Read).expect("map buffer");
    let out = m.as_slice();
    let luma = Diff::of(&out[..w * h], &want[..w * h], 1, 1);
    let chroma = Diff::of(&out[chroma_offset..][..w * h / 2], &want[w * h..], 1, 1);
    probe::note(&format!(
        "NV12 destination with chroma at offset {chroma_offset}: luma mean diff {:.2}, chroma \
         mean diff {:.2}",
        luma.mean, chroma.mean
    ));
    Some(if luma.mean > WRONG_MEAN || chroma.mean > WRONG_MEAN {
        vec![format!(
            "NV12 destination with chroma at offset {chroma_offset}: luma {}; chroma {}",
            luma.describe(),
            chroma.describe()
        )]
    } else {
        Vec::new()
    })
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/311
#[test]
#[ignore = "known-issue probe"]
fn known_issue_adreno_unaligned_offset_import() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    gl.set_soft_declines(false).expect("soft declines off");
    let mut findings = Vec::new();
    for check in [
        nv12_offset_source_finding,
        unaligned_destination_finding,
        unaligned_nv12_destination_finding,
    ] {
        let Some(found) = check(&mut gl) else { return };
        findings.extend(found);
    }
    if !findings.is_empty() {
        wrong("misplaced-offset", &findings.join("; "));
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/312
#[test]
#[ignore = "known-issue probe"]
fn known_issue_adreno_two_buffer_nv12_import() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    let (w, h) = (640, 480);
    let Some(src) = two_buffer_nv12(w, h) else {
        return;
    };
    let want = cpu_rgba(&src, w, h);
    let mut dst = mem_image(w, h, PixelFormat::Rgba);
    let before = Feeds::now(&gl);
    if !gl_convert(&mut gl, &src, &mut dst, Some("separate DMA-BUF")) {
        return;
    }
    let took = Feeds::since(&gl, before);
    let d = Diff::rgba(&rgba_of(&dst), &want);
    probe::note(&format!(
        "two-buffer NV12 {w}x{h}: imports {}, external-sampler lookups {}, {}",
        took.imports,
        took.sampler_lookups,
        d.describe()
    ));
    probe::metric("mean_diff", d.mean);
    assert!(
        took.imports > 0 && took.declines == 0,
        "the two-buffer NV12 source was not imported: {took:?}"
    );
    if d.mean > WRONG_MEAN {
        wrong("second-buffer-not-imported", &d.describe());
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/313
// known-issue: https://github.com/EdgeFirstAI/hal/issues/379
#[test]
#[ignore = "known-issue probe"]
fn known_issue_egl_image_sibling_orphan() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    let (w, h, rounds) = (640, 480, 6u64);
    let Some(mut imported) = dma_image(w, h, PixelFormat::Nv12) else {
        return;
    };
    fill_semi_planar(&mut imported, false);
    let mut uploaded = mem_image(w, h, PixelFormat::Nv12);
    fill_semi_planar(&mut uploaded, true);
    let imported_bytes = rows_of(&imported, w, h * 3 / 2);

    let mut findings = Vec::new();
    let before = Feeds::now(&gl);
    for (dw, dh) in [(w, h), (w / 2, h / 2)] {
        let want_imported = cpu_rgba(&imported, dw, dh);
        let want_uploaded = cpu_rgba(&uploaded, dw, dh);
        let mut dst = mem_image(dw, dh, PixelFormat::Rgba);
        for round in 0..rounds {
            for (name, src, want) in [
                ("imported", &imported, &want_imported),
                ("uploaded", &uploaded, &want_uploaded),
            ] {
                gl_convert(&mut gl, src, &mut dst, None);
                let d = Diff::rgba(&rgba_of(&dst), want);
                if d.mean > WRONG_MEAN {
                    findings.push(format!(
                        "round {round}, {name} NV12 {w}x{h} to Rgba {dw}x{dh}: {}",
                        d.describe()
                    ));
                }
            }
            if rows_of(&imported, w, h * 3 / 2) != imported_bytes {
                findings.push(format!(
                    "round {round}, Rgba {dw}x{dh}: the upload changed the imported DMA-BUF"
                ));
                imported
                    .map_bytes(CpuAccess::ReadWrite)
                    .expect("map image")
                    .as_mut_slice()
                    .fill(0);
                fill_semi_planar(&mut imported, false);
            }
        }
    }
    let took = Feeds::since(&gl, before);
    probe::note(&format!(
        "{} alternations: imports {}, uploads {}, R8-view lookups {}, chroma-view lookups {}",
        rounds * 2,
        took.imports,
        took.uploads,
        took.r8_lookups,
        took.chroma_lookups
    ));
    assert!(
        took.imports >= rounds * 2 && took.uploads >= rounds * 2 && took.r8_lookups >= rounds * 2,
        "the sources did not alternate between an R8-view import and an upload: {took:?}"
    );
    probe::metric("wrong_frames", findings.len() as f64);
    if !findings.is_empty() {
        findings.truncate(6);
        wrong("upload-after-import-wrong", &findings.join("; "));
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/317
#[test]
#[ignore = "known-issue probe"]
fn known_issue_nv16_nv24_dmabuf_sampler_import() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    note_logged("EDGEFIRST_NV_CONVERT_PATH");
    let mut missampled = Vec::new();
    let mut refused = Vec::new();
    for (w, h) in [(640, 480), (1280, 720), (1920, 1080)] {
        let mut baseline = 0.0;
        for fmt in [PixelFormat::Nv12, PixelFormat::Nv16, PixelFormat::Nv24] {
            let Some(mut src) = dma_image(w, h, fmt) else {
                return;
            };
            fill_semi_planar(&mut src, false);
            let want = cpu_rgba(&src, w, h);
            let mut dst = mem_image(w, h, PixelFormat::Rgba);
            let before = Feeds::now(&gl);
            gl_convert(&mut gl, &src, &mut dst, None);
            let took = Feeds::since(&gl, before);
            let d = Diff::rgba(&rgba_of(&dst), &want);
            let route = if took.sampler_only() {
                "external sampler"
            } else if took.declines > 0 {
                "import refused, uploaded"
            } else if took.r8_lookups > 0 {
                "R8 view and shader"
            } else {
                "upload"
            };
            let case = format!("{fmt:?} {w}x{h} through the {route}: {}", d.describe());
            probe::note(&case);
            probe::metric(&format!("{fmt:?}_mean_diff_{w}x{h}").to_lowercase(), d.mean);
            if fmt == PixelFormat::Nv12 {
                baseline = d.mean;
                continue;
            }
            if took.declines > 0 {
                refused.push(format!("{fmt:?} {w}x{h}"));
            } else if probe::mode() == Mode::Off && !took.sampler_only() {
                panic!(
                    "the external sampler did not draw the source with the workaround off: {case}"
                );
            } else if d.mean > baseline + WRONG_MEAN {
                missampled.push(format!("{case}; NV12 control mean diff {baseline:.2}"));
            }
        }
    }
    note_logged("mage creation failed");
    probe::metric("imports_refused", refused.len() as f64);
    if !refused.is_empty() {
        probe::note(&format!(
            "the driver refused the two-plane import of {}",
            refused.join(", ")
        ));
    }
    if !missampled.is_empty() {
        wrong("nv-fourcc-missampled", &missampled.join("; "));
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/319
#[test]
#[ignore = "known-issue probe"]
fn known_issue_geforce_dmabuf_render_readback() {
    let Some(mut gl) = gl_or_skip() else { return };
    note_logged("verify_dma_buf_roundtrip");
    note_logged("DMA-buf verification");
    note_logged("EDGEFIRST_FORCE_TRANSFER");
    let downgraded = !logged("DMA-buf verification failed").is_empty();
    probe::metric("roundtrip_downgraded", f64::from(u8::from(downgraded)));

    let (w, h, rounds) = (640, 480, 8);
    let before = Feeds::now(&gl);
    // Wrong rounds and the worst zero-pixel fraction, per destination kind.
    let mut dma_dst = (0u32, 0.0f64);
    let mut host_dst = (0u32, 0.0f64);
    let mut worst = None;
    for _ in 0..rounds {
        for (tally, to_dma) in [(&mut dma_dst, true), (&mut host_dst, false)] {
            let Some(src) = dma_image(w, h, PixelFormat::Rgba) else {
                return;
            };
            fill_rgb(&src);
            let want = cpu_rgba(&src, w, h);
            let mut dst = if to_dma {
                let Some(dst) = dma_image(w, h, PixelFormat::Rgba) else {
                    return;
                };
                dst
            } else {
                mem_image(w, h, PixelFormat::Rgba)
            };
            gl_convert(&mut gl, &src, &mut dst, None);
            let d = Diff::rgba(&rgba_of(&dst), &want);
            if d.max > 2 {
                tally.0 += 1;
                tally.1 = tally.1.max(d.zeros);
                if worst.is_none_or(|w: Diff| d.mean > w.mean) {
                    worst = Some(d);
                }
            }
        }
    }
    let took = Feeds::since(&gl, before);
    note_logged("destination import refused");
    probe::note(&format!(
        "{rounds} rounds of Rgba {w}x{h} from a new DMA-BUF: source imports {}, source uploads \
         {}, destination import fallbacks {}",
        took.imports, took.uploads, took.dst_fallbacks
    ));
    probe::metric("dmabuf_transfer", f64::from(u8::from(took.imports > 0)));
    probe::metric("dst_import_fallbacks", took.dst_fallbacks as f64);
    probe::metric("wrong_rounds_dmabuf_destination", f64::from(dma_dst.0));
    probe::metric("worst_zero_fraction_dmabuf_destination", dma_dst.1);
    probe::metric("wrong_rounds_host_destination", f64::from(host_dst.0));
    probe::metric("worst_zero_fraction_host_destination", host_dst.1);
    if probe::mode() == Mode::Off {
        assert!(
            took.imports > 0,
            "EDGEFIRST_FORCE_TRANSFER=dmabuf did not put the sources on a DMA-BUF import: {took:?}"
        );
    }
    if let Some(worst) = worst {
        wrong(
            "dmabuf-reads-back-zeros",
            &format!(
                "wrong output in {} of {rounds} converts into a DMA-BUF and {} of {rounds} into \
                 host memory; worst: {}; destination import fallbacks {}",
                dma_dst.0,
                host_dst.0,
                worst.describe(),
                took.dst_fallbacks
            ),
        );
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/347
#[test]
#[ignore = "known-issue probe"]
fn known_issue_vivante_packed_rgb_row_limit() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    note_logged("import natively");
    let (w, h, dw, dh) = (3840, 2160, 1280, 720);
    let Some(src) = dma_image(w, h, PixelFormat::Rgb) else {
        return;
    };
    fill_rgb(&src);
    let row_bytes = src.effective_row_stride().unwrap_or(w * 3);
    let mut dst = mem_image(dw, dh, PixelFormat::Rgba);
    let before = Feeds::now(&gl);
    match gl.convert(&src, &mut dst, None) {
        Ok(()) => {}
        Err(Error::NotSupported(m)) if m.contains("cannot be imported zero-copy") => {
            let detail = format!("Rgb {w}x{h}, {row_bytes}-texel rows: {m}");
            if probe::mode() == Mode::Off {
                probe::bug("r8-import-refused", &detail);
            }
            probe::note(&format!(
                "the R8 import was refused and the conversion is left to the CPU: {detail}"
            ));
            return;
        }
        Err(e) => panic!("GL convert failed: {e}"),
    }
    let took = Feeds::since(&gl, before);
    let d = Diff::rgba(&rgba_of(&dst), &cpu_rgba(&src, dw, dh));
    probe::note(&format!(
        "Rgb {w}x{h}, {row_bytes}-texel rows, imported: native import lookups {}, R8-view \
         lookups {}, {}",
        took.sampler_lookups,
        took.r8_lookups,
        d.describe()
    ));
    probe::metric("mean_diff", d.mean);
    assert!(
        took.imports > 0 && took.declines == 0 && took.uploads == 0,
        "the Rgb source was not imported: {took:?}"
    );
    assert!(
        d.mean <= WRONG_MEAN,
        "the imported Rgb source converts wrongly: {}",
        d.describe()
    );
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/372
#[test]
#[ignore = "known-issue probe"]
fn known_issue_powervr_clear_only_pass() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !logged("GL_RENDERER")
        .iter()
        .any(|l| l.to_ascii_lowercase().contains("powervr"))
    {
        probe::skip("GL_RENDERER is not a PowerVR GPU");
        return;
    }
    let (w, h) = (320, 240);
    let mut findings = Vec::new();
    for round in 0..3 {
        let Some(mut dst) = dma_image(w, h, PixelFormat::Rgba) else {
            return;
        };
        dst.as_u8()
            .unwrap()
            .map_mut()
            .unwrap()
            .as_mut_slice()
            .fill(0xA5);
        gl.draw_decoded_masks(&mut dst, &[], &[], Default::default())
            .expect("mask draw");
        let m = dst.as_u8().unwrap().map().unwrap();
        let stale = m.as_slice().iter().filter(|&&b| b != 0).count();
        if stale > 0 {
            findings.push(format!(
                "clear-only pass {round}: {stale} of {} bytes not cleared",
                w * h * 4
            ));
        }
    }
    probe::note(&format!(
        "three clear-only mask draws into {w}x{h} Rgba DMA-BUF images"
    ));
    if !findings.is_empty() {
        wrong("stale-pixels", &findings.join("; "));
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/373
#[test]
#[ignore = "known-issue probe"]
fn known_issue_powervr_bg24_render_target() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !logged("GL_RENDERER")
        .iter()
        .any(|l| l.to_ascii_lowercase().contains("powervr"))
    {
        probe::skip("GL_RENDERER is not a PowerVR GPU");
        return;
    }
    let (w, h) = (256, 256);
    let Some(mut dst) = dma_image(w, h, PixelFormat::Rgb) else {
        return;
    };
    dst.as_u8()
        .unwrap()
        .map_mut()
        .unwrap()
        .as_mut_slice()
        .fill(0xA5);
    gl.draw_decoded_masks(&mut dst, &[], &[], Default::default())
        .expect("mask draw");
    let m = dst.as_u8().unwrap().map().unwrap();
    let stale = m.as_slice().iter().filter(|&&b| b != 0).count();
    probe::note(&format!(
        "a clear-only mask draw into a {w}x{h} Rgb DMA-BUF image"
    ));
    if stale > 0 {
        wrong(
            "stale-pixels",
            &format!("{stale} of {} bytes not cleared", w * h * 3),
        );
    }
}

/// Whether the logged `GL_RENDERER` names a Mesa software rasterizer.
fn mesa_software_rasterizer() -> bool {
    logged("GL_RENDERER").iter().any(|l| {
        let l = l.to_ascii_lowercase();
        ["llvmpipe", "softpipe", "swrast"]
            .iter()
            .any(|r| l.contains(r))
    })
}

/// Renders the test picture into `dst` and returns a finding when the
/// rendered `w`x`h` RGBA pixels differ from it.
fn software_raster_finding(gl: &mut GLProcessorThreaded, dst: &mut TensorDyn) -> Option<String> {
    let (w, h) = (dst.width().unwrap(), dst.height().unwrap());
    let pitch = dst.effective_row_stride().unwrap_or(w * 4);
    render_test_picture(gl, dst);
    let m = dst.map_bytes(CpuAccess::Read).expect("map destination");
    let d = picture_diff(m.as_slice(), w, h, 4, pitch);
    (d.max > 2).then(|| format!("Rgba {w}x{h} at pitch {pitch}: {}", d.describe()))
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/365
#[test]
#[ignore = "known-issue probe"]
fn known_issue_software_raster_dmabuf_destination() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !mesa_software_rasterizer() {
        probe::skip("GL_RENDERER is not a Mesa software rasterizer");
        return;
    }
    if !imports_dma_or_skip(&mut gl) {
        return;
    }
    let mut findings = Vec::new();
    let (w, h, rounds) = (601, 399, 10);
    for _ in 0..rounds {
        let Some(mut dst) = dma_image(w, h, PixelFormat::Rgba) else {
            return;
        };
        findings.extend(software_raster_finding(&mut gl, &mut dst));
    }
    probe::note(&format!(
        "{rounds} Rgba {w}x{h} DMA-BUF destinations rendered without a fault"
    ));
    let (w, h, pitch) = (321, 240, 321 * 4);
    let mut dst = match TensorDyn::image_with_stride(
        w,
        h,
        PixelFormat::Rgba,
        DType::U8,
        pitch,
        Some(TensorMemory::DmaBuf),
        CpuAccess::ReadWrite,
    ) {
        Ok(t) if t.memory() == TensorMemory::DmaBuf => t,
        other => {
            probe::skip(&format!(
                "no {w}x{h} Rgba DMA-BUF at pitch {pitch}: {:?}",
                other.map(|t| t.memory())
            ));
            return;
        }
    };
    findings.extend(software_raster_finding(&mut gl, &mut dst));
    probe::note(&format!(
        "an Rgba {w}x{h} DMA-BUF destination at pitch {pitch} rendered without a fault"
    ));
    if !findings.is_empty() {
        wrong("wrong-pixels", &findings.join("; "));
    }
}

/// The largest difference between the planar `F16` image `dst` and the
/// test picture scaled to `[0, 1]`.
fn planar_f16_picture_error(dst: &TensorDyn) -> f32 {
    let (w, h) = (dst.width().unwrap(), dst.height().unwrap());
    let m = dst
        .as_f16()
        .expect("F16 tensor")
        .map()
        .expect("map destination");
    let got = m.as_slice();
    let mut max = 0.0f32;
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let want = f32::from(rgba_at(x, y, w, h)[c]) / 255.0;
                max = max.max((got[(c * h + y) * w + x].to_f32() - want).abs());
            }
        }
    }
    max
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/365
#[test]
#[ignore = "known-issue probe"]
fn known_issue_software_raster_float_destination() {
    let Some(mut gl) = gl_or_skip() else { return };
    if !mesa_software_rasterizer() {
        probe::skip("GL_RENDERER is not a Mesa software rasterizer");
        return;
    }
    let (w, h, rounds) = (640, 481, 10);
    let src = mem_image(w, h, PixelFormat::Rgba);
    fill_rgb(&src);
    let mut findings = Vec::new();
    let mut rendered = 0;
    for _ in 0..rounds {
        let mut dst = match TensorDyn::image(
            w,
            h,
            PixelFormat::PlanarRgb,
            DType::F16,
            Some(TensorMemory::DmaBuf),
            CpuAccess::ReadWrite,
        ) {
            Ok(t) if t.memory() == TensorMemory::DmaBuf => t,
            other => {
                probe::skip(&format!(
                    "no {w}x{h} PlanarRgb F16 DMA-BUF: {:?}",
                    other.map(|t| t.memory())
                ));
                return;
            }
        };
        if !gl_convert(
            &mut gl,
            &src,
            &mut dst,
            Some("software rasterizer cannot render"),
        ) {
            continue;
        }
        rendered += 1;
        let err = planar_f16_picture_error(&dst);
        if err > 1.0 / 128.0 {
            findings.push(format!("PlanarRgb F16 {w}x{h}: max error {err}"));
        }
    }
    probe::note(&format!(
        "{rendered} of {rounds} PlanarRgb F16 {w}x{h} DMA-BUF destinations rendered on GL \
         without a fault"
    ));
    if probe::mode() == Mode::Off && rendered == 0 {
        panic!("the GL float route rendered no destination with the workaround off");
    }
    if !findings.is_empty() {
        wrong("wrong-pixels", &findings.join("; "));
    }
}
