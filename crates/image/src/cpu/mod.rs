// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::{
    Error, Flip, FunctionTimer, ImageProcessorTrait, Rect, ResolvedCrop, Result, Rotation,
};
use edgefirst_tensor::scratch::{
    BufferCounters, BufferMemory, BufferStats, ScratchImage, ScratchVec,
};
use edgefirst_tensor::{
    DType, PixelFormat, Tensor, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
};
use edgefirst_tensor::{DetectBox, ProtoData, Segmentation};

mod convert;
mod masks;
mod mm21;
mod normalize;
mod resize;
mod simd;
mod tests;

/// One detection of a fused proto mask draw: its coefficients, colour, alpha and box in destination pixels.
struct MaskSpan<'a> {
    coeff: &'a [f32],
    color: [u8; 4],
    alpha: u16,
    x: (usize, usize),
    y: (usize, usize),
}

/// The layout of a proto tensor: proto `p` at `(y, x)` is at `(y * width + x) * pixel + p * proto`.
#[derive(Debug, Clone, Copy)]
struct ProtoGrid {
    height: usize,
    width: usize,
    count: usize,
    pixel: usize,
    proto: usize,
}

/// The two proto rows one destination row samples: their indices and the weight of the second.
#[derive(Debug, Clone, Copy)]
struct ProtoRows {
    y0: usize,
    y1: usize,
    fy: f32,
}

/// The four protos positions one destination pixel samples, as offsets of proto 0, and their weights.
#[derive(Debug, Clone, Copy)]
struct ProtoTaps {
    base: [usize; 4],
    weight: [f32; 4],
}

impl ProtoGrid {
    fn new(
        layout: edgefirst_tensor::ProtoLayout,
        height: usize,
        width: usize,
        count: usize,
    ) -> Self {
        let (pixel, proto) = match layout {
            edgefirst_tensor::ProtoLayout::Nhwc => (count, 1),
            edgefirst_tensor::ProtoLayout::Nchw => (1, height * width),
        };
        ProtoGrid {
            height,
            width,
            count,
            pixel,
            proto,
        }
    }

    /// The proto rows around the proto-space row coordinate `py`.
    #[inline(always)]
    fn rows(&self, py: f32) -> ProtoRows {
        let y0 = (py.floor() as isize).clamp(0, self.height as isize - 1) as usize;
        ProtoRows {
            y0,
            y1: (y0 + 1).min(self.height - 1),
            fy: py - py.floor(),
        }
    }

    /// The bilinear taps of the proto-space column coordinate `px` on `rows`.
    #[inline(always)]
    fn taps(&self, px: f32, rows: ProtoRows) -> ProtoTaps {
        let x0 = (px.floor() as isize).clamp(0, self.width as isize - 1) as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let fx = px - px.floor();
        let fy = rows.fy;
        let stride_y = self.width * self.pixel;
        ProtoTaps {
            base: [
                rows.y0 * stride_y + x0 * self.pixel,
                rows.y0 * stride_y + x1 * self.pixel,
                rows.y1 * stride_y + x0 * self.pixel,
                rows.y1 * stride_y + x1 * self.pixel,
            ],
            weight: [
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ],
        }
    }

    /// The dot product of `coeff` with the protos interpolated at `taps`, or `None` when contiguous protos end before a tap.
    #[inline(always)]
    fn logit<P: Copy>(
        &self,
        protos: &[P],
        taps: &ProtoTaps,
        coeff: &[f32],
        load_f32: impl Fn(&P, f32) -> f32 + Copy,
    ) -> Option<f32> {
        let [b00, b10, b01, b11] = taps.base;
        let [w00, w10, w01, w11] = taps.weight;
        let mut acc = 0.0_f32;
        if self.proto == 1 {
            let s00 = protos.get(b00..b00 + self.count)?;
            let s10 = protos.get(b10..b10 + self.count)?;
            let s01 = protos.get(b01..b01 + self.count)?;
            let s11 = protos.get(b11..b11 + self.count)?;
            let values = s00.iter().zip(s10).zip(s01.iter().zip(s11));
            for (&c, ((p00, p10), (p01, p11))) in coeff.iter().zip(values) {
                let v00 = load_f32(p00, 0.0);
                let v10 = load_f32(p10, 0.0);
                let v01 = load_f32(p01, 0.0);
                let v11 = load_f32(p11, 0.0);
                let val = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
                acc += c * val;
            }
        } else {
            for p in 0..self.count {
                let v00 = load_f32(&protos[b00 + p * self.proto], 0.0);
                let v10 = load_f32(&protos[b10 + p * self.proto], 0.0);
                let v01 = load_f32(&protos[b01 + p * self.proto], 0.0);
                let v11 = load_f32(&protos[b11 + p * self.proto], 0.0);
                let val = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
                acc += coeff[p] * val;
            }
        }
        Some(acc)
    }
}

/// Whether the `f32` sigmoid of `logit` is not below one half.
#[inline(always)]
fn sigmoid_reaches_half(logit: f32) -> bool {
    if logit < SIGMOID_BELOW_HALF {
        return false;
    }
    // A negative or NaN logit is decided by its rounded sigmoid.
    let unsettled = logit < 0.0 || logit.is_nan();
    !(unsettled && 1.0 / (1.0 + (-logit).exp()) < 0.5)
}

/// Blends `color` at `alpha` over the first three bytes of `pixel`.
#[inline(always)]
fn blend_mask_pixel(pixel: &mut [u8], color: [u8; 4], alpha: u16) {
    for c in 0..3 {
        pixel[c] = ((color[c] as u16 * alpha + pixel[c] as u16 * (255 - alpha)) / 255) as u8;
    }
}

/// Whether the slowest CPU of this machine has under four fifths of the capacity, or of the top frequency, of the fastest.
fn cores_differ() -> bool {
    static DIFFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DIFFER.get_or_init(|| {
        let spread = |leaf: &str| {
            let (mut low, mut high) = (u64::MAX, 0u64);
            for cpu in 0..1024 {
                let path = format!("/sys/devices/system/cpu/cpu{cpu}/{leaf}");
                let Ok(text) = std::fs::read_to_string(path) else {
                    break;
                };
                if let Ok(value) = text.trim().parse::<u64>() {
                    low = low.min(value);
                    high = high.max(value);
                }
            }
            low.saturating_mul(5) < high.saturating_mul(4)
        };
        cfg!(any(target_os = "linux", target_os = "android"))
            && (spread("cpu_capacity") || spread("cpufreq/cpuinfo_max_freq"))
    })
}

/// Logits below this have a sigmoid below one half in `f32`.
const SIGMOID_BELOW_HALF: f32 = -1.0e-6;

/// Box pixels above which the fused proto mask draw runs its rows in parallel.
const PARALLEL_MASK_PIXELS: usize = 4096;

/// Resolved colorimetry parameters for a format conversion, computed once at
/// the dispatch site (`convert_impl`) from the appropriate tensor:
/// - YUV→RGB conversions use the **source** tensor's colorimetry.
/// - RGB→YUV conversions use the **destination** tensor's colorimetry.
///
/// `matrix`/`range` feed the `yuv` crate kernels; `src_full_range`/
/// `dst_full_range` gate the hand-rolled luma (limited↔full) expansion in the
/// grey/luma copy helpers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColorParams {
    /// Matrix resolved from the YUV side (src for decode, dst for encode).
    pub matrix: yuv::YuvStandardMatrix,
    /// Range resolved from the YUV side (src for decode, dst for encode).
    pub range: yuv::YuvRange,
    /// The same matrix/range in HAL's own terms; the hand-rolled fixed-point
    /// encoders draw their `(kr, kb)` weights and luma/chroma swings from them.
    pub encoding: edgefirst_tensor::ColorEncoding,
    pub range_kind: edgefirst_tensor::ColorRange,
    /// True when the **source** tensor's resolved range is full (decode-side
    /// luma extraction: copy luma directly instead of limited→full expansion).
    pub src_full_range: bool,
    /// True when the **destination** tensor's resolved range is full
    /// (encode-side luma copies).
    pub dst_full_range: bool,
}

impl ColorParams {
    /// Parameters of one resolved `(encoding, range)` on both sides.
    pub(crate) fn uniform(
        encoding: edgefirst_tensor::ColorEncoding,
        range: edgefirst_tensor::ColorRange,
    ) -> Self {
        let full = range == edgefirst_tensor::ColorRange::Full;
        ColorParams {
            matrix: crate::colorimetry::yuv_matrix(encoding),
            range: crate::colorimetry::yuv_range(range),
            encoding,
            range_kind: range,
            src_full_range: full,
            dst_full_range: full,
        }
    }
}

/// CPUConverter implements the ImageProcessor trait using the fallback CPU
/// implementation for image processing.
#[derive(Debug)]
pub struct CPUProcessor {
    resizer: fast_image_resize::Resizer,
    resizer_counters: BufferCounters,
    resizer_envelope: resize::ResizeEnvelope,
    /// Vertically resampled rows of a resize on CPUs of unequal capacity.
    resize_rows: ScratchVec<u8>,
    /// Whether two-axis bilinear resizes take the path that cuts large ones into bands for CPUs of unequal capacity.
    uneven_cores: bool,
    options: fast_image_resize::ResizeOptions,
    colors: [[u8; 4]; 20],
    /// Bounding-box outline thickness in pixels; never 0.
    box_line_width: usize,
    /// U8 image in the destination's format and size for the U8→float widen
    /// path.
    widen_scratch: ScratchImage,
    /// Tight copy of a padded resize source.
    resize_destride_scratch: ScratchVec<u8>,
    /// Tight resize output for a padded destination, copied into the
    /// destination at its stride.
    resize_dst_destride_scratch: ScratchVec<u8>,
    /// Resize output of a rotated or flipped resize, before the rotate or flip.
    flip_rotate_scratch: ScratchVec<u8>,
    /// One row strip of packed RGB for the fused NV→planar path
    /// (`convert_nv_to_planar_fused`).
    nv_strip_scratch: ScratchVec<u8>,
    /// Tight copy of the current strip's luma rows for the fused NV→planar
    /// path's region case.
    nv_strip_y_pack: ScratchVec<u8>,
    /// Same as [`Self::nv_strip_y_pack`], for the chroma (UV) rows.
    nv_strip_uv_pack: ScratchVec<u8>,
    /// One f32 row for the normalized F16 output path.
    normalize_row_scratch: ScratchVec<f32>,
    /// Test-only counter of `convert` calls that took the fused NV→planar
    /// strip path (`convert_nv_to_planar_fused`). Read via
    /// [`Self::fused_hits`].
    #[cfg(test)]
    fused_hits: u64,
    /// Test-only record of the dimensions of the pre-resize intermediate the
    /// most recent `convert_u8` call used, or `None` when that call did not
    /// need one. Reset at the top of every `convert_u8`.
    #[cfg(test)]
    last_tmp_dims: Option<(usize, usize)>,
    /// Pre-resize format-convert intermediate of the multi-step convert
    /// pipeline. Contents are not zeroed between uses.
    convert_tmp: ScratchImage,
    /// Resized intermediate of the multi-step convert pipeline. Contents are
    /// not zeroed between uses.
    convert_tmp2: ScratchImage,
    /// Crop-sized copy in the source's own pixel format, holding the
    /// halo-grown crop rectangle extracted by [`Self::extract_nv_region`].
    convert_src_sub: ScratchImage,
    /// Tight RGBA copy of a BGRA source, holding the source with its red and
    /// blue channels swapped.
    bgra_src_scratch: ScratchImage,
    /// RGB intermediate of a packed YUV source converted to a planar
    /// destination.
    packed_yuv_rgb: ScratchImage,
    /// RGBA copy of a BGRA source converted by [`Self::convert_format_pf`].
    bgra_rgba: ScratchImage,
    /// NV12 copy of an MM21 source, holding the source with its tiles
    /// rearranged into rows.
    mm21_nv12: ScratchImage,
}

/// Name of the resizer's internal buffers in [`CPUProcessor::buffer_stats`].
const RESIZER: &str = "resizer";

impl CPUProcessor {
    /// A processor resampling with `options`, holding no buffers.
    fn with_options(options: fast_image_resize::ResizeOptions) -> Self {
        let resizer_counters = BufferCounters::new(RESIZER, BufferMemory::Heap);
        Self {
            resizer: fast_image_resize::Resizer::new(),
            resizer_counters,
            resizer_envelope: resize::ResizeEnvelope::default(),
            resize_rows: ScratchVec::new("resize_rows"),
            uneven_cores: cores_differ(),
            options,
            colors: crate::DEFAULT_COLORS_U8,
            box_line_width: crate::DEFAULT_BOX_LINE_WIDTH as usize,
            widen_scratch: ScratchImage::new("widen_scratch"),
            resize_destride_scratch: ScratchVec::new("resize_destride_scratch"),
            resize_dst_destride_scratch: ScratchVec::new("resize_dst_destride_scratch"),
            flip_rotate_scratch: ScratchVec::new("flip_rotate"),
            nv_strip_scratch: ScratchVec::new("nv_strip_scratch"),
            nv_strip_y_pack: ScratchVec::new("nv_strip_y_pack"),
            nv_strip_uv_pack: ScratchVec::new("nv_strip_uv_pack"),
            normalize_row_scratch: ScratchVec::new("normalize_row_scratch"),
            #[cfg(test)]
            fused_hits: 0,
            #[cfg(test)]
            last_tmp_dims: None,
            convert_tmp: ScratchImage::new("convert_tmp"),
            convert_tmp2: ScratchImage::new("convert_tmp2"),
            convert_src_sub: ScratchImage::new("convert_src_sub"),
            bgra_src_scratch: ScratchImage::new("bgra_src_scratch"),
            packed_yuv_rgb: ScratchImage::new("packed_yuv_rgb"),
            bgra_rgba: ScratchImage::new("bgra_rgba"),
            mm21_nv12: ScratchImage::new("mm21_nv12"),
        }
    }

    /// Usage of every buffer this processor holds, attributed to backend
    /// `"cpu"`: one entry per buffer, the resampler's internal buffers as
    /// `"resizer"` with the bytes of its retained intermediate buffers.
    ///
    /// A buffer grows to the largest width and the largest height a convert
    /// path has requested of it, and is reused for any request within both.
    /// To pre-allocate, the caller warms each convert path up with converts
    /// of the largest frame, of a crop offset one pixel from the frame origin
    /// and one pixel short of the frame on each axis, and of a strict
    /// sub-region crop of near-full size; later converts of smaller crops
    /// then allocate nothing.
    pub fn buffer_stats(&self) -> Vec<BufferStats> {
        const BACKEND: &str = "cpu";
        #[allow(
            clippy::disallowed_macros,
            reason = "one entry per buffer field, a fixed count"
        )]
        let stats = vec![
            self.resizer_counters.stats(BACKEND),
            self.resize_rows.stats(BACKEND),
            self.widen_scratch.stats(BACKEND),
            self.resize_destride_scratch.stats(BACKEND),
            self.resize_dst_destride_scratch.stats(BACKEND),
            self.flip_rotate_scratch.stats(BACKEND),
            self.nv_strip_scratch.stats(BACKEND),
            self.nv_strip_y_pack.stats(BACKEND),
            self.nv_strip_uv_pack.stats(BACKEND),
            self.normalize_row_scratch.stats(BACKEND),
            self.convert_tmp.stats(BACKEND),
            self.convert_tmp2.stats(BACKEND),
            self.convert_src_sub.stats(BACKEND),
            self.bgra_src_scratch.stats(BACKEND),
            self.packed_yuv_rgb.stats(BACKEND),
            self.bgra_rgba.stats(BACKEND),
            self.mm21_nv12.stats(BACKEND),
        ];
        stats
    }

    /// Frees every buffer this processor holds and recreates the resampler.
    /// Allocation and use counts are kept. The next convert allocates the
    /// buffers it needs again; see [`Self::buffer_stats`] for warming up.
    pub fn release_buffers(&mut self) {
        self.resizer = fast_image_resize::Resizer::new();
        self.resizer_envelope.reset();
        self.resize_rows.release();
        self.resizer_counters.record_release();
        self.widen_scratch.release();
        self.resize_destride_scratch.release();
        self.resize_dst_destride_scratch.release();
        self.flip_rotate_scratch.release();
        self.nv_strip_scratch.release();
        self.nv_strip_y_pack.release();
        self.nv_strip_uv_pack.release();
        self.normalize_row_scratch.release();
        self.convert_tmp.release();
        self.convert_tmp2.release();
        self.convert_src_sub.release();
        self.bgra_src_scratch.release();
        self.packed_yuv_rgb.release();
        self.bgra_rgba.release();
        self.mm21_nv12.release();
    }
}

// A clone starts with no buffers.
impl Clone for CPUProcessor {
    fn clone(&self) -> Self {
        let mut clone = Self::with_options(self.options);
        clone.colors = self.colors;
        clone.box_line_width = self.box_line_width;
        clone
    }
}

unsafe impl Send for CPUProcessor {}
unsafe impl Sync for CPUProcessor {}

impl Default for CPUProcessor {
    fn default() -> Self {
        Self::new_bilinear()
    }
}

/// Write the base layer of `dst` before mask rendering.
///
/// - `background == Some(bg)` → copy bg → dst (after shape / format
///   validation).
/// - `background == None` → fill dst with 0x00 (transparent black).
fn prepare_dst_base_cpu(dst: &mut TensorDyn, background: Option<&TensorDyn>) -> Result<()> {
    match background {
        Some(bg) => {
            if bg.shape() != dst.shape() {
                return Err(Error::InvalidShape(
                    "background shape does not match dst".into(),
                ));
            }
            if bg.format() != dst.format() {
                return Err(Error::InvalidShape(
                    "background pixel format does not match dst".into(),
                ));
            }
            let bg_u8 = bg.as_typed::<u8>().ok_or(Error::NotAnImage)?;
            let dst_u8 = dst.as_typed_mut::<u8>().ok_or(Error::NotAnImage)?;
            // Row-wise copy: `bg` and `dst` each have their own row stride.
            CPUProcessor::copy_image(bg_u8, dst_u8)?;
        }
        None => {
            let dst_u8 = dst.as_typed_mut::<u8>().ok_or(Error::NotAnImage)?;
            let mut dst_map = dst_u8.map_mut()?;
            dst_map.as_mut_slice().fill(0);
        }
    }
    Ok(())
}

/// Whether a source-crop origin is chroma-aligned for the fused NV→planar
/// strip path: NV12 (4:2:0) needs an even `left` and `top`, NV16 (4:2:2) an
/// even `left`, and NV24 (4:4:4) has no constraint.
fn chroma_alignment_ok(fmt: PixelFormat, r: Rect) -> bool {
    match fmt {
        PixelFormat::Nv12 => r.left.is_multiple_of(2) && r.top.is_multiple_of(2),
        PixelFormat::Nv16 => r.left.is_multiple_of(2),
        PixelFormat::Nv24 => true,
        _ => false,
    }
}

/// The product of `factors`, an element count to allocate.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with `usize::MAX` bytes when the product
/// overflows `usize`.
fn alloc_len(factors: &[usize]) -> Result<usize> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or(Error::AllocationFailed { bytes: usize::MAX })
}

/// A `Vec` of `value` repeated the product of `dims` times.
///
/// # Errors
///
/// [`Error::AllocationFailed`] when the allocation fails or its size
/// overflows `usize`.
fn filled<T: Clone>(dims: &[usize], value: T) -> Result<Vec<T>> {
    Ok(edgefirst_tensor::alloc::try_vec_filled(
        alloc_len(dims)?,
        value,
    )?)
}

/// Compute row stride for a packed-format Tensor<u8> image given its format.
fn row_stride_for(width: usize, fmt: PixelFormat) -> usize {
    use edgefirst_tensor::PixelLayout;
    match fmt.layout() {
        PixelLayout::Packed => width * fmt.channels(),
        PixelLayout::Planar | PixelLayout::SemiPlanar => width,
        _ => width,
    }
}

/// Read the effective row stride from a tensor, falling back to the computed
/// minimum stride if the tensor has no explicit stride set.
fn tensor_row_stride(tensor: &Tensor<u8>) -> usize {
    tensor.effective_row_stride().unwrap_or_else(|| {
        let w = tensor.width().unwrap_or(0);
        let fmt = tensor.format().unwrap_or(PixelFormat::Rgb);
        row_stride_for(w, fmt)
    })
}

/// The luma and chroma row strides of a semi-planar tensor: each plane's
/// explicit stride, else the width rounded up to even.
pub(crate) fn semi_planar_strides(tensor: &Tensor<u8>) -> (usize, usize) {
    let default = tensor.width().unwrap_or(0).next_multiple_of(2);
    let luma = tensor.effective_row_stride().unwrap_or(default);
    let chroma = tensor
        .chroma()
        .map_or(luma, |c| c.effective_row_stride().unwrap_or(default));
    (luma, chroma)
}

/// The `(rows, row_bytes)` of an image tensor's **logical** pixel surface: how
/// many rows a converter may write, and how many bytes of each row are pixels.
///
/// The bytes between `row_bytes` and [`tensor_row_stride`] are padding or, for
/// a [`Tensor::view`](edgefirst_tensor::Tensor::view) destination, the parent
/// image's neighbouring columns.
fn logical_surface(tensor: &Tensor<u8>) -> Result<(usize, usize)> {
    use edgefirst_tensor::PixelLayout;
    let fmt = tensor.format().ok_or(Error::NotAnImage)?;
    let w = tensor.width().ok_or(Error::NotAnImage)?;
    let h = tensor.height().ok_or(Error::NotAnImage)?;
    Ok(match fmt.layout() {
        PixelLayout::Packed => (h, w * fmt.channels()),
        PixelLayout::Planar => (fmt.channels() * h, w),
        PixelLayout::SemiPlanar => (fmt.combined_plane_height(h).unwrap_or(h), w),
        // Any other layout: one row per shape row at the tensor's own pitch.
        _ => (h, row_stride_for(w, fmt)),
    })
}

/// Iterate `(src_row, dst_row)` pairs over a pair of image surfaces, each row
/// clipped to its own logical width.
///
/// Callers must have validated both surfaces with [`guard_plane`] first.
fn packed_row_pairs<'s, 'd>(
    src: &'s [u8],
    src_stride: usize,
    src_row_bytes: usize,
    dst: &'d mut [u8],
    dst_stride: usize,
    dst_row_bytes: usize,
    rows: usize,
) -> impl Iterator<Item = (&'s [u8], &'d mut [u8])> {
    src.chunks(src_stride)
        .zip(dst.chunks_mut(dst_stride))
        .take(rows)
        .map(move |(s, d)| (&s[..src_row_bytes], &mut d[..dst_row_bytes]))
}

/// Split a contiguous semi-planar (NV12/NV16/NV24) tensor's mapped bytes into
/// `(luma, chroma)` planes at the `stride * src_h` boundary. Returns
/// `Error::InvalidShape` when the map does not hold the full combined plane.
fn split_semi_planar(
    bytes: &[u8],
    stride: usize,
    src_h: usize,
    fmt: PixelFormat,
) -> Result<(&[u8], &[u8])> {
    let total_h = fmt.combined_plane_height(src_h).unwrap_or(src_h);
    let need = stride.checked_mul(total_h).ok_or_else(|| {
        Error::InvalidShape(format!(
            "{fmt:?} plane size overflow (stride={stride}, h={src_h})"
        ))
    })?;
    if bytes.len() < need {
        return Err(Error::InvalidShape(format!(
            "{fmt:?} source has {} bytes but needs {need} (stride={stride}, h={src_h})",
            bytes.len()
        )));
    }
    Ok(bytes.split_at(stride * src_h))
}

/// Mutable mirror of [`split_semi_planar`]: split a contiguous semi-planar
/// destination's mapped bytes into `(luma, chroma)` planes at the
/// `stride * dst_h` boundary. Returns `Error::InvalidShape` when the map does
/// not hold the full combined plane.
fn split_semi_planar_mut(
    bytes: &mut [u8],
    stride: usize,
    dst_h: usize,
    fmt: PixelFormat,
) -> Result<(&mut [u8], &mut [u8])> {
    let total_h = fmt.combined_plane_height(dst_h).unwrap_or(dst_h);
    let need = stride.checked_mul(total_h).ok_or_else(|| {
        Error::InvalidShape(format!(
            "{fmt:?} plane size overflow (stride={stride}, combined_h={total_h})"
        ))
    })?;
    if bytes.len() < need {
        return Err(Error::InvalidShape(format!(
            "{fmt:?} destination has {} bytes but needs {need} (stride={stride}, combined_h={total_h})",
            bytes.len()
        )));
    }
    Ok(bytes.split_at_mut(stride * dst_h))
}

/// Validate that a mapped plane buffer of `buf_len` bytes can hold `rows` rows
/// of `stride` bytes each, with `row_bytes` valid bytes per row. Returns
/// `Error::InvalidShape` otherwise. `what` labels the buffer in the error
/// message.
fn guard_plane(
    buf_len: usize,
    stride: usize,
    rows: usize,
    row_bytes: usize,
    what: &str,
) -> Result<()> {
    let need = stride.checked_mul(rows).ok_or_else(|| {
        Error::InvalidShape(format!(
            "{what} plane size overflow (stride={stride}, rows={rows})"
        ))
    })?;
    if row_bytes > stride || buf_len < need {
        return Err(Error::InvalidShape(format!(
            "{what} buffer too small: {buf_len} bytes, need {need} (stride={stride}, rows={rows}, row_bytes={row_bytes})"
        )));
    }
    Ok(())
}

/// Apply XOR 0x80 bias to color channels only, preserving alpha.
///
/// Matches GL int8 shader behavior: `vec4(int8_bias(c.rgb), c.a)`.
/// For formats without alpha, XORs every byte.
pub(crate) fn apply_int8_xor_bias(data: &mut [u8], fmt: PixelFormat) {
    use edgefirst_tensor::PixelLayout;
    if !fmt.has_alpha() {
        for b in data.iter_mut() {
            *b ^= 0x80;
        }
    } else if fmt.layout() == PixelLayout::Planar {
        // Planar with alpha (e.g. PlanarRgba): XOR color planes, skip alpha plane.
        let channels = fmt.channels();
        let plane_size = data.len() / channels;
        for b in data[..plane_size * (channels - 1)].iter_mut() {
            *b ^= 0x80;
        }
    } else {
        // Packed with alpha (Rgba, Bgra): XOR color bytes, skip alpha byte.
        let channels = fmt.channels();
        for pixel in data.chunks_exact_mut(channels) {
            for b in &mut pixel[..channels - 1] {
                *b ^= 0x80;
            }
        }
    }
}

/// Row-confined [`apply_int8_xor_bias`] for a destination whose row pitch may
/// exceed its pixel bytes. The `I8` post-pass of the CPU convert and of the
/// G2D blit.
pub(crate) fn apply_int8_xor_bias_rows(tensor: &mut Tensor<u8>, fmt: PixelFormat) -> Result<()> {
    use edgefirst_tensor::PixelLayout;
    let (rows, row_bytes) = logical_surface(tensor)?;
    let stride = tensor_row_stride(tensor);
    // A planar alpha channel is a whole trailing plane: the rows to bias are
    // the leading `channels - 1` planes.
    let color_rows = if fmt.has_alpha() && fmt.layout() == PixelLayout::Planar {
        rows / fmt.channels() * (fmt.channels() - 1)
    } else {
        rows
    };
    // A packed row skips its alpha byte; a planar colour row is biased whole.
    let row_fmt = if fmt.layout() == PixelLayout::Planar {
        PixelFormat::Grey
    } else {
        fmt
    };
    let mut map = tensor.map_mut()?;
    let buf = map.as_mut_slice();
    guard_plane(buf.len(), stride, rows, row_bytes, "int8 bias dst")?;
    for row in buf.chunks_mut(stride).take(color_rows) {
        apply_int8_xor_bias(&mut row[..row_bytes], row_fmt);
    }
    Ok(())
}

impl CPUProcessor {
    /// Creates a new CPUConverter with bilinear resizing.
    pub fn new() -> Self {
        Self::new_bilinear()
    }

    /// The resampler for `mode`. Bilinear takes two taps per axis at every
    /// scale.
    fn resize_alg(mode: crate::Interpolation) -> fast_image_resize::ResizeAlg {
        match mode.supported() {
            crate::Interpolation::Nearest => fast_image_resize::ResizeAlg::Nearest,
            _ => {
                fast_image_resize::ResizeAlg::Interpolation(fast_image_resize::FilterType::Bilinear)
            }
        }
    }

    /// Creates a new CPUConverter with bilinear resizing.
    fn new_bilinear() -> Self {
        Self::with_interpolation(crate::Interpolation::Bilinear)
    }

    /// Creates a new CPUConverter resampling with `mode`.
    fn with_interpolation(mode: crate::Interpolation) -> Self {
        let options = fast_image_resize::ResizeOptions::new()
            .resize_alg(Self::resize_alg(mode))
            .use_alpha(false);
        log::debug!("CPUConverter created");
        Self::with_options(options)
    }

    /// Sets how resizing converts resample (see [`crate::Interpolation`]):
    /// nearest-neighbour, or the bilinear filter of [`Self::new`].
    pub fn set_interpolation(&mut self, mode: crate::Interpolation) {
        self.options = self.options.clone().resize_alg(Self::resize_alg(mode));
    }

    /// Creates a new CPUConverter with nearest neighbor resizing.
    pub fn new_nearest() -> Self {
        Self::with_interpolation(crate::Interpolation::Nearest)
    }

    /// Test-only accessor for the `fused_hits` counter.
    #[cfg(test)]
    pub(super) fn fused_hits(&self) -> u64 {
        self.fused_hits
    }

    /// Test-only accessor for the dimensions of the pre-resize intermediate the
    /// last `convert_u8` allocated.
    #[cfg(test)]
    pub(super) fn last_tmp_dims(&self) -> Option<(usize, usize)> {
        self.last_tmp_dims
    }

    pub(crate) fn support_conversion_pf(src: PixelFormat, dst: PixelFormat) -> bool {
        use PixelFormat::*;
        if src == Mm21 {
            return Self::support_conversion_pf(Nv12, dst);
        }
        matches!(
            (src, dst),
            (Nv12, Rgb)
                | (Nv12, Nv12)
                | (Nv12, Rgba)
                | (Nv12, Grey)
                | (Nv16, Rgb)
                | (Nv16, Rgba)
                | (Nv16, Bgra)
                | (Nv24, Rgb)
                | (Nv24, Rgba)
                | (Nv24, Grey)
                | (Nv24, Bgra)
                | (Yuyv, Rgb)
                | (Yuyv, Rgba)
                | (Yuyv, Grey)
                | (Yuyv, Yuyv)
                | (Yuyv, PlanarRgb)
                | (Yuyv, PlanarRgba)
                | (Yuyv, Nv16)
                | (Yuyv, Nv12)
                | (Vyuy, Rgb)
                | (Vyuy, Rgba)
                | (Vyuy, Grey)
                | (Vyuy, Vyuy)
                | (Vyuy, PlanarRgb)
                | (Vyuy, PlanarRgba)
                | (Vyuy, Nv16)
                | (Vyuy, Nv12)
                | (Rgba, Rgb)
                | (Rgba, Rgba)
                | (Rgba, Grey)
                | (Rgba, Yuyv)
                | (Rgba, PlanarRgb)
                | (Rgba, PlanarRgba)
                | (Rgba, Nv16)
                | (Rgba, Nv12)
                | (Rgb, Rgb)
                | (Rgb, Rgba)
                | (Rgb, Grey)
                | (Rgb, Yuyv)
                | (Rgb, PlanarRgb)
                | (Rgb, PlanarRgba)
                | (Rgb, Nv16)
                | (Rgb, Nv12)
                | (Grey, Rgb)
                | (Grey, Rgba)
                | (Grey, Grey)
                | (Grey, Yuyv)
                | (Grey, PlanarRgb)
                | (Grey, PlanarRgba)
                | (Grey, Nv16)
                | (Grey, Nv12)
                | (Nv12, Bgra)
                | (Yuyv, Bgra)
                | (Vyuy, Bgra)
                | (Rgba, Bgra)
                | (Rgb, Bgra)
                | (Grey, Bgra)
                | (Bgra, Bgra)
                | (Bgra, Rgb)
                | (Bgra, Rgba)
                | (Bgra, Grey)
                | (Bgra, Yuyv)
                | (Bgra, PlanarRgb)
                | (Bgra, PlanarRgba)
                | (Bgra, Nv16)
                | (Bgra, Nv12)
                | (PlanarRgb, Rgb)
                | (PlanarRgb, Rgba)
                | (PlanarRgba, Rgb)
                | (PlanarRgba, Rgba)
                | (PlanarRgb, Bgra)
                | (PlanarRgba, Bgra)
        )
    }

    /// Format conversion dispatch for Tensor<u8> with PixelFormat metadata.
    pub(crate) fn convert_format_pf(
        &mut self,
        src: &Tensor<u8>,
        dst: &mut Tensor<u8>,
        src_fmt: PixelFormat,
        dst_fmt: PixelFormat,
        cp: ColorParams,
    ) -> Result<()> {
        let _timer = FunctionTimer::new(format!(
            "ImageProcessor::convert_format {} to {}",
            src_fmt, dst_fmt,
        ));

        use PixelFormat::*;
        match (src_fmt, dst_fmt) {
            (Nv12, Rgb) => Self::convert_nv12_to_rgb(src, dst, cp),
            (Nv12, Nv12) => Self::convert_nv12_to_nv12(src, dst),
            (Nv12, Rgba) => Self::convert_nv12_to_rgba(src, dst, cp),
            (Nv12, Grey) => Self::convert_nv12_to_grey(src, dst, cp),
            (Yuyv, Rgb) => Self::convert_yuyv_to_rgb(src, dst, cp),
            (Yuyv, Rgba) => Self::convert_yuyv_to_rgba(src, dst, cp),
            (Yuyv, Grey) => Self::convert_yuyv_to_grey(src, dst, cp),
            (Yuyv, Yuyv) => Self::copy_image(src, dst),
            (Yuyv, PlanarRgb) => self.convert_yuyv_to_8bps(src, dst, cp),
            (Yuyv, PlanarRgba) => self.convert_yuyv_to_prgba(src, dst, cp),
            (Yuyv, Nv16) => Self::convert_yuyv_to_nv16(src, dst),
            (Yuyv, Nv12) => Self::convert_yuyv_to_nv12(src, dst),
            (Vyuy, Rgb) => Self::convert_vyuy_to_rgb(src, dst, cp),
            (Vyuy, Rgba) => Self::convert_vyuy_to_rgba(src, dst, cp),
            (Vyuy, Grey) => Self::convert_vyuy_to_grey(src, dst, cp),
            (Vyuy, Vyuy) => Self::copy_image(src, dst),
            (Vyuy, PlanarRgb) => self.convert_vyuy_to_8bps(src, dst, cp),
            (Vyuy, PlanarRgba) => self.convert_vyuy_to_prgba(src, dst, cp),
            (Vyuy, Nv16) => Self::convert_vyuy_to_nv16(src, dst),
            (Vyuy, Nv12) => Self::convert_vyuy_to_nv12(src, dst),
            (Rgba, Rgb) => Self::convert_rgba_to_rgb(src, dst),
            (Rgba, Rgba) => Self::copy_image(src, dst),
            (Rgba, Grey) => Self::convert_rgba_to_grey(src, dst),
            (Rgba, Yuyv) => Self::convert_rgba_to_yuyv(src, dst, cp),
            (Rgba, PlanarRgb) => Self::convert_rgba_to_8bps(src, dst),
            (Rgba, PlanarRgba) => Self::convert_rgba_to_prgba(src, dst),
            (Rgba, Nv16) => Self::convert_rgba_to_nv16(src, dst, cp),
            (Rgba, Nv12) => Self::convert_rgba_to_nv12(src, dst, cp),
            (Rgb, Rgb) => Self::copy_image(src, dst),
            (Rgb, Rgba) => Self::convert_rgb_to_rgba(src, dst),
            (Rgb, Grey) => Self::convert_rgb_to_grey(src, dst),
            (Rgb, Yuyv) => Self::convert_rgb_to_yuyv(src, dst, cp),
            (Rgb, PlanarRgb) => Self::convert_rgb_to_8bps(src, dst),
            (Rgb, PlanarRgba) => Self::convert_rgb_to_prgba(src, dst),
            (Rgb, Nv16) => Self::convert_rgb_to_nv16(src, dst, cp),
            (Rgb, Nv12) => Self::convert_rgb_to_nv12(src, dst, cp),
            (Grey, Rgb) => Self::convert_grey_to_rgb(src, dst),
            (Grey, Rgba) => Self::convert_grey_to_rgba(src, dst),
            (Grey, Grey) => Self::copy_image(src, dst),
            (Grey, Yuyv) => Self::convert_grey_to_yuyv(src, dst, cp),
            (Grey, PlanarRgb) => Self::convert_grey_to_8bps(src, dst),
            (Grey, PlanarRgba) => Self::convert_grey_to_prgba(src, dst),
            (Grey, Nv16) => Self::convert_grey_to_nv16(src, dst, cp),
            (Grey, Nv12) => Self::convert_grey_to_nv12(src, dst, cp),

            (Nv16, Rgb) => Self::convert_nv16_to_rgb(src, dst, cp),
            (Nv16, Rgba) => Self::convert_nv16_to_rgba(src, dst, cp),
            (Nv24, Rgb) => Self::convert_nv24_to_rgb(src, dst, cp),
            (Nv24, Rgba) => Self::convert_nv24_to_rgba(src, dst, cp),
            (Nv24, Grey) => Self::convert_nv24_to_grey(src, dst, cp),
            (PlanarRgb, Rgb) => Self::convert_8bps_to_rgb(src, dst),
            (PlanarRgb, Rgba) => Self::convert_8bps_to_rgba(src, dst),
            (PlanarRgba, Rgb) => Self::convert_prgba_to_rgb(src, dst),
            (PlanarRgba, Rgba) => Self::convert_prgba_to_rgba(src, dst),

            // BGRA destination: convert to RGBA layout, then swap R and B
            (Bgra, Bgra) => Self::copy_image(src, dst),
            (Mm21, d) if Self::support_conversion_pf(Nv12, d) => {
                let nv12 = self.detile_mm21(src)?;
                self.convert_format_pf(&nv12, dst, Nv12, d, cp)
            }
            (Bgra, d) if Self::support_conversion_pf(Bgra, d) => {
                let mut rgba = Self::scratch_image(
                    &mut self.bgra_rgba,
                    src.width().ok_or(Error::NotAnImage)?,
                    src.height().ok_or(Error::NotAnImage)?,
                    Rgba,
                )?;
                Self::swizzle_bgra_to_rgba(src, &mut rgba)?;
                self.convert_format_pf(&rgba, dst, Rgba, d, cp)
            }
            (Nv12, Bgra) => {
                Self::convert_nv12_to_rgba(src, dst, cp)?;
                Self::swizzle_rb_4chan(dst)
            }
            (Nv16, Bgra) => {
                Self::convert_nv16_to_rgba(src, dst, cp)?;
                Self::swizzle_rb_4chan(dst)
            }
            (Nv24, Bgra) => {
                Self::convert_nv24_to_rgba(src, dst, cp)?;
                Self::swizzle_rb_4chan(dst)
            }
            (Yuyv, Bgra) => {
                Self::convert_yuyv_to_rgba(src, dst, cp)?;
                Self::swizzle_rb_4chan(dst)
            }
            (Vyuy, Bgra) => {
                Self::convert_vyuy_to_rgba(src, dst, cp)?;
                Self::swizzle_rb_4chan(dst)
            }
            (Rgba, Bgra) => Self::swizzle_bgra_to_rgba(src, dst),
            (Rgb, Bgra) => {
                Self::convert_rgb_to_rgba(src, dst)?;
                Self::swizzle_rb_4chan(dst)
            }
            (Grey, Bgra) => {
                Self::convert_grey_to_rgba(src, dst)?;
                Self::swizzle_rb_4chan(dst)
            }
            (PlanarRgb, Bgra) => {
                Self::convert_8bps_to_rgba(src, dst)?;
                Self::swizzle_rb_4chan(dst)
            }
            (PlanarRgba, Bgra) => {
                Self::convert_prgba_to_rgba(src, dst)?;
                Self::swizzle_rb_4chan(dst)
            }

            (s, d) => Err(Error::NotSupported(format!("Conversion from {s} to {d}",))),
        }
    }

    #[cfg_attr(not(any(test, target_os = "linux")), allow(dead_code))]
    /// Tensor<u8>-based fill_image_outside_crop. `device_interior` marks an
    /// interior a device rendered, which makes this border a partial write.
    pub(crate) fn fill_image_outside_crop_u8(
        dst: &mut Tensor<u8>,
        rgba: [u8; 4],
        crop: Rect,
        device_interior: bool,
    ) -> Result<()> {
        // The YUV fill encoding is resolved from the destination tensor.
        // RGB/Grey fills ignore these params.
        let cm = crate::colorimetry::resolve_colorimetry(dst.colorimetry(), dst.height());
        let cp = ColorParams::uniform(cm.encoding.unwrap(), cm.range.unwrap());
        Self::fill_image_outside_crop_with_params(dst, rgba, crop, device_interior, cp)
    }

    /// As [`Self::fill_image_outside_crop_u8`], encoding a YUV fill colour
    /// with `cp`.
    pub(crate) fn fill_image_outside_crop_with_params(
        dst: &mut Tensor<u8>,
        rgba: [u8; 4],
        crop: Rect,
        device_interior: bool,
        cp: ColorParams,
    ) -> Result<()> {
        let dst_fmt = dst.format().unwrap();
        let dst_w = dst.width().unwrap();
        let dst_h = dst.height().unwrap();
        if dst_fmt == PixelFormat::Nv12 {
            let yuyv = Self::rgba_to_yuyv(rgba, cp);
            return Self::with_nv12_dst_mapped(
                dst,
                device_interior,
                |luma, luma_stride, chroma, chroma_stride| {
                    Self::fill_image_outside_crop_yuv_planes(
                        (luma, luma_stride),
                        (chroma, chroma_stride),
                        (dst_w, dst_h),
                        yuyv[0],
                        [yuyv[1], yuyv[3]],
                        crop,
                        2,
                    )
                },
            );
        }
        let dst_stride = tensor_row_stride(dst);
        let mut dst_map = if device_interior {
            dst.map_for_partial_write()?
        } else {
            dst.map_for_write()?
        };
        let dst_tup = (dst_map.as_mut_slice(), dst_w, dst_h, dst_stride);
        Self::fill_outside_crop_dispatch(dst_tup, dst_fmt, rgba, crop, cp)
    }

    /// Common fill dispatch by format. The tuple is
    /// `(bytes, logical_width, logical_height, row_stride)`; the stride is the
    /// destination's byte pitch.
    fn fill_outside_crop_dispatch(
        dst: (&mut [u8], usize, usize, usize),
        fmt: PixelFormat,
        rgba: [u8; 4],
        crop: Rect,
        cp: ColorParams,
    ) -> Result<()> {
        use PixelFormat::*;
        match fmt {
            Rgba => Self::fill_image_outside_crop_(dst, rgba, crop),
            Bgra => Self::fill_image_outside_crop_(dst, [rgba[2], rgba[1], rgba[0], rgba[3]], crop),
            Rgb => Self::fill_image_outside_crop_(dst, Self::rgba_to_rgb(rgba), crop),
            Grey => Self::fill_image_outside_crop_(dst, Self::rgba_to_grey(rgba), crop),
            Yuyv => {
                let (bytes, w, h, stride) = dst;
                let yuyv = Self::rgba_to_yuyv(rgba, cp);
                // Fills the 4-byte [Y0,U,Y1,V] macropixels that cover no part
                // of the crop.
                let left = crop.left / 2;
                let right = crop.left + crop.width;
                Self::fill_image_outside_crop_(
                    (&mut *bytes, w / 2, h, stride),
                    yuyv,
                    Rect::new(left, crop.top, right.div_ceil(2) - left, crop.height),
                )?;
                // A macropixel straddling the crop's left or right edge keeps
                // its chroma, and its pixel outside the crop takes the fill luma.
                let edges = [
                    (crop.left % 2 == 1).then(|| crop.left - 1),
                    (right % 2 == 1 && right < w).then_some(right),
                ];
                for y in crop.top..(crop.top + crop.height).min(h) {
                    for x in edges.iter().flatten() {
                        bytes[y * stride + x * 2] = yuyv[0];
                    }
                }
                // An odd width leaves a trailing unpaired pixel whose 2 bytes are
                // [Y, U]. It is filled on every row where the last column lies
                // outside the crop.
                if w % 2 == 1 {
                    let last = w - 1;
                    let col_outside = last < crop.left || last >= crop.left + crop.width;
                    for y in 0..h {
                        let row_outside = y < crop.top || y >= crop.top + crop.height;
                        if row_outside || col_outside {
                            let off = y * stride + last * 2;
                            bytes[off] = yuyv[0];
                            bytes[off + 1] = yuyv[1];
                        }
                    }
                }
                Ok(())
            }
            PlanarRgb => Self::fill_image_outside_crop_planar(dst, Self::rgba_to_rgb(rgba), crop),
            PlanarRgba => Self::fill_image_outside_crop_planar(dst, rgba, crop),
            Nv16 => {
                let yuyv = Self::rgba_to_yuyv(rgba, cp);
                Self::fill_image_outside_crop_yuv_semiplanar(
                    dst,
                    yuyv[0],
                    [yuyv[1], yuyv[3]],
                    crop,
                    1,
                )
            }
            _ => Err(Error::Internal(format!(
                "Found unexpected destination {fmt}",
            ))),
        }
    }
}

/// Colour parameters for a convert from `src` to `dst`, resolved once from
/// each tensor's effective colorimetry.
fn color_params(src: &TensorDyn, dst: &TensorDyn) -> (ColorParams, ColorParams) {
    // YUV→RGB conversions take their matrix/range from the source; RGB→YUV
    // conversions from the destination.
    let src_cm = crate::colorimetry::effective_colorimetry(src);
    let dst_cm = crate::colorimetry::effective_colorimetry(dst);
    let src_full = src_cm.range == Some(edgefirst_tensor::ColorRange::Full);
    let dst_full = dst_cm.range == Some(edgefirst_tensor::ColorRange::Full);
    let src_params = ColorParams {
        matrix: crate::colorimetry::yuv_matrix(src_cm.encoding.unwrap()),
        range: crate::colorimetry::yuv_range(src_cm.range.unwrap()),
        encoding: src_cm.encoding.unwrap(),
        range_kind: src_cm.range.unwrap(),
        src_full_range: src_full,
        dst_full_range: dst_full,
    };
    let dst_params = ColorParams {
        matrix: crate::colorimetry::yuv_matrix(dst_cm.encoding.unwrap()),
        range: crate::colorimetry::yuv_range(dst_cm.range.unwrap()),
        encoding: dst_cm.encoding.unwrap(),
        range_kind: dst_cm.range.unwrap(),
        src_full_range: src_full,
        dst_full_range: dst_full,
    };
    (src_params, dst_params)
}

/// `ReadWrite` when a convert writes only part of `dst` and keeps the rest (a
/// view, or a placement with no fill colour), else `None`.
fn partial_dst_access(dst: &TensorDyn, crop: &ResolvedCrop) -> edgefirst_tensor::CpuAccess {
    let full = |r: &Rect| {
        r.left == 0 && r.top == 0 && Some(r.width) == dst.width() && Some(r.height) == dst.height()
    };
    let keeps_outside = crop.dst_color.is_none() && crop.dst_rect.is_some_and(|r| !full(&r));
    if dst.is_view() || keeps_outside {
        edgefirst_tensor::CpuAccess::ReadWrite
    } else {
        edgefirst_tensor::CpuAccess::None
    }
}

/// The CPU access a CPU convert from a `src` source needs on a `dst_fmt`/
/// `dst_dtype` destination it writes directly (not through the normalization
/// scratch): `ReadWrite` when a pass reads back what was written — the `I8`
/// bias, the BGRA swizzle — else `Write`. `src: None` assumes any source.
pub(crate) fn convert_dst_access(
    src: Option<PixelFormat>,
    dst_fmt: PixelFormat,
    dst_dtype: DType,
) -> edgefirst_tensor::CpuAccess {
    use edgefirst_tensor::CpuAccess;
    let swizzles = dst_fmt == PixelFormat::Bgra && src != Some(PixelFormat::Bgra);
    match dst_dtype {
        DType::I8 => CpuAccess::ReadWrite,
        DType::U8 if swizzles => CpuAccess::ReadWrite,
        _ => CpuAccess::Write,
    }
}

/// Checks the CPU access a mask draw needs: read and write on `dst`, read on
/// the background.
fn require_draw_access(dst: &TensorDyn, background: Option<&TensorDyn>) -> Result<()> {
    dst.cpu_access()
        .require(edgefirst_tensor::CpuAccess::ReadWrite)?;
    if let Some(bg) = background {
        bg.cpu_access().require(edgefirst_tensor::CpuAccess::Read)?;
    }
    Ok(())
}

impl ImageProcessorTrait for CPUProcessor {
    fn convert(
        &mut self,
        src: &TensorDyn,
        dst: &mut TensorDyn,
        options: Option<crate::ConvertOptions>,
    ) -> Result<()> {
        src.cpu_access()
            .require(edgefirst_tensor::CpuAccess::Read)?;
        dst.cpu_access()
            .require(edgefirst_tensor::CpuAccess::Write)?;
        let options = options.unwrap_or_default();
        let (rotation, flip, crop) = (
            options.get_rotation(),
            options.get_flip(),
            options.get_crop(),
        );
        let crop = crop.resolve(
            src.width().unwrap_or(0),
            src.height().unwrap_or(0),
            dst.width().unwrap_or(0),
            dst.height().unwrap_or(0),
            options.get_placement(),
        )?;
        dst.cpu_access().require(partial_dst_access(dst, &crop))?;
        let output_map = crate::options::output_map_for(&options, dst, crop.dst_rect.is_some())?;
        if output_map.is_none() {
            if let Some(dst_fmt) = dst.format() {
                dst.cpu_access()
                    .require(convert_dst_access(src.format(), dst_fmt, dst.dtype()))?;
            }
        }
        let processor_options = self.options;
        if let Some(mode) = options.get_interpolation() {
            self.options = self.options.resize_alg(Self::resize_alg(mode));
        }
        let result = match output_map {
            None => self.convert_impl(src, dst, rotation, flip, crop),
            Some((map, pad_output)) => {
                self.convert_mapped(src, dst, rotation, flip, crop, &map, pad_output)
            }
        };
        self.options = processor_options;
        result?;
        crate::colorimetry::tag_yuv_destination(dst);
        Ok(())
    }

    fn draw_decoded_masks(
        &mut self,
        dst: &mut TensorDyn,
        detect: &[DetectBox],
        segmentation: &[Segmentation],
        overlay: crate::MaskOverlay<'_>,
    ) -> Result<()> {
        // Writes the base layer (background copy or zero fill), then the masks.
        require_draw_access(dst, overlay.background)?;
        prepare_dst_base_cpu(dst, overlay.background)?;
        let dst = dst.as_typed_mut::<u8>().ok_or(Error::NotAnImage)?;
        self.draw_decoded_masks_impl(
            dst,
            detect,
            segmentation,
            overlay.opacity,
            overlay.color_mode,
        )
    }

    fn draw_proto_masks(
        &mut self,
        dst: &mut TensorDyn,
        detect: &[DetectBox],
        proto_data: &ProtoData,
        overlay: crate::MaskOverlay<'_>,
    ) -> Result<()> {
        require_draw_access(dst, overlay.background)?;
        prepare_dst_base_cpu(dst, overlay.background)?;
        let dst = dst.as_typed_mut::<u8>().ok_or(Error::NotAnImage)?;
        self.draw_proto_masks_impl(
            dst,
            detect,
            proto_data,
            overlay.opacity,
            overlay.content_region,
            overlay.color_mode,
        )
    }

    fn set_class_colors(&mut self, colors: &[[u8; 4]]) -> Result<()> {
        for (c, new_c) in self.colors.iter_mut().zip(colors.iter()) {
            *c = *new_c;
        }
        Ok(())
    }

    fn set_box_line_width(&mut self, width: u32) -> Result<()> {
        crate::check_box_line_width(width)?;
        self.box_line_width = usize::try_from(width).unwrap_or(usize::MAX);
        Ok(())
    }
}

// Internal methods — dtype-aware dispatch layer.
impl CPUProcessor {
    /// Convert into a u8 scratch, then map it into `dst` with `map`, and
    /// overwrite the letterbox band with `pad_output` when set.
    #[allow(clippy::too_many_arguments)]
    fn convert_mapped(
        &mut self,
        src: &TensorDyn,
        dst: &mut TensorDyn,
        rotation: Rotation,
        flip: Flip,
        crop: ResolvedCrop,
        map: &crate::options::OutputMap,
        pad_output: Option<[f32; 4]>,
    ) -> Result<()> {
        let src_u8 = src
            .as_typed::<u8>()
            .ok_or_else(|| Error::NotSupported(format!("dtype {} source", src.dtype())))?;
        let src_fmt = src.format().ok_or(Error::NotAnImage)?;
        let dst_fmt = dst.format().ok_or(Error::NotAnImage)?;
        let dw = dst.width().ok_or(Error::NotAnImage)?;
        let dh = dst.height().ok_or(Error::NotAnImage)?;
        let mut tmp = self.widen_view(dw, dh, dst_fmt)?;
        let (src_params, dst_params) = color_params(src, dst);
        let tmp_u8 = tmp.as_typed_mut::<u8>().unwrap();
        self.convert_u8(
            src_u8, tmp_u8, src_fmt, dst_fmt, rotation, flip, crop, src_params, dst_params,
        )?;
        normalize::write_mapped(
            tmp.as_typed::<u8>().unwrap(),
            dst,
            map,
            &mut self.normalize_row_scratch,
        )?;
        if let (Some(pad), Some(rect)) = (pad_output, crop.dst_rect) {
            let values = map.pad_values([0; 4], Some(pad));
            normalize::fill_outside(dst, rect, values)?;
        }
        Ok(())
    }

    /// A `w` x `h` U8 image in `fmt` over the widen scratch.
    fn widen_view(&mut self, w: usize, h: usize, fmt: PixelFormat) -> Result<TensorDyn> {
        Ok(self.widen_scratch.view(
            w,
            h,
            fmt,
            DType::U8,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?)
    }

    /// Top-level conversion dispatcher: handles dtype combinations.
    pub(crate) fn convert_impl(
        &mut self,
        src: &TensorDyn,
        dst: &mut TensorDyn,
        rotation: Rotation,
        flip: Flip,
        crop: ResolvedCrop,
    ) -> Result<()> {
        let src_fmt = src.format().ok_or(Error::NotAnImage)?;
        let dst_fmt = dst.format().ok_or(Error::NotAnImage)?;

        let (src_params, dst_params) = color_params(src, dst);
        match (src.dtype(), dst.dtype()) {
            (DType::U8, DType::U8) => {
                let src = src.as_typed::<u8>().unwrap();
                let dst = dst.as_typed_mut::<u8>().unwrap();
                self.convert_u8(
                    src, dst, src_fmt, dst_fmt, rotation, flip, crop, src_params, dst_params,
                )
            }
            (DType::U8, DType::I8) => {
                // Int8 output: the i8 destination is converted into as u8, then
                // XOR 0x80 is applied in place.
                let src_u8 = src.as_typed::<u8>().unwrap();
                let dst_i8 = dst.as_typed_mut::<i8>().unwrap();
                // SAFETY: `Tensor<i8>` and `Tensor<u8>` are layout-identical.
                let dst_u8 = unsafe { &mut *(dst_i8 as *mut Tensor<i8> as *mut Tensor<u8>) };
                self.convert_u8(
                    src_u8, dst_u8, src_fmt, dst_fmt, rotation, flip, crop, src_params, dst_params,
                )?;
                apply_int8_xor_bias_rows(dst_u8, dst_fmt)
            }
            (DType::U8, d @ (DType::F32 | DType::F16)) => {
                let src_u8 = src.as_typed::<u8>().unwrap();
                let dw = dst.width().ok_or(Error::NotAnImage)?;
                let dh = dst.height().ok_or(Error::NotAnImage)?;
                let mut tmp = self.widen_view(dw, dh, dst_fmt)?;
                {
                    let tmp_u8 = tmp.as_typed_mut::<u8>().unwrap();
                    self.convert_u8(
                        src_u8, tmp_u8, src_fmt, dst_fmt, rotation, flip, crop, src_params,
                        dst_params,
                    )?;
                }
                // Widens the u8 scratch into the float destination row by row at
                // the destination's own pitch.
                {
                    let tmp_u8 = tmp.as_typed::<u8>().unwrap();
                    let (rows, row_len) = logical_surface(tmp_u8)?;
                    let src_stride = tensor_row_stride(tmp_u8);
                    let dst_stride_bytes = dst.effective_row_stride().ok_or(Error::NotAnImage)?;
                    let src_map = tmp_u8.map_read()?;
                    guard_plane(
                        src_map.as_slice().len(),
                        src_stride,
                        rows,
                        row_len,
                        "widen src",
                    )?;
                    let src_rows = src_map.as_slice().chunks(src_stride).take(rows);
                    let elem = d.size();
                    if !dst_stride_bytes.is_multiple_of(elem) {
                        return Err(Error::InvalidShape(format!(
                            "{d} destination row stride {dst_stride_bytes} is not a multiple of \
                             the element size {elem}"
                        )));
                    }
                    let dst_stride = dst_stride_bytes / elem;
                    match d {
                        DType::F32 => {
                            let dst_t = dst.as_typed_mut::<f32>().unwrap();
                            let mut dst_map = dst_t.map_for_write()?;
                            // Counted in elements, not bytes.
                            guard_plane(
                                dst_map.as_slice().len(),
                                dst_stride,
                                rows,
                                row_len,
                                "widen f32 dst",
                            )?;
                            // u8→f32 `/255` widen.
                            for (s, dr) in
                                src_rows.zip(dst_map.as_mut_slice().chunks_mut(dst_stride))
                            {
                                simd::widen_u8_to_f32_norm(s, &mut dr[..row_len]);
                            }
                        }
                        DType::F16 => {
                            let dst_t = dst.as_typed_mut::<half::f16>().unwrap();
                            let mut dst_map = dst_t.map_for_write()?;
                            guard_plane(
                                dst_map.as_slice().len(),
                                dst_stride,
                                rows,
                                row_len,
                                "widen f16 dst",
                            )?;
                            // u8→f16 `/255` widen.
                            for (s, dr) in
                                src_rows.zip(dst_map.as_mut_slice().chunks_mut(dst_stride))
                            {
                                simd::widen_u8_to_f16_norm(s, &mut dr[..row_len]);
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                Ok(())
            }
            (s, d) => Err(Error::NotSupported(format!("dtype {s} -> {d}",))),
        }
    }

    /// A `w` x `h` U8 image in `fmt` over `scratch`, in host memory.
    /// An NV12 copy of the MM21 image `src`, in the processor's scratch.
    fn detile_mm21(&mut self, src: &Tensor<u8>) -> Result<Tensor<u8>> {
        let nv12 = Self::scratch_image(
            &mut self.mm21_nv12,
            src.width().ok_or(Error::NotAnImage)?,
            src.height().ok_or(Error::NotAnImage)?,
            PixelFormat::Nv12,
        )?;
        Self::detile_mm21_to_nv12(src, &nv12)?;
        Ok(nv12)
    }

    fn scratch_image(
        scratch: &mut ScratchImage,
        w: usize,
        h: usize,
        fmt: PixelFormat,
    ) -> Result<Tensor<u8>> {
        let image = scratch.view(
            w,
            h,
            fmt,
            DType::U8,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        image
            .into_u8()
            .map_err(|_| Error::Internal("a U8 scratch image has another dtype".into()))
    }

    /// The source sub-rectangle to convert into the pre-resize intermediate for
    /// a cropped convert: the crop grown by the resize filter's halo (see
    /// [`Self::filter_halo`]) and clamped to the frame.
    ///
    /// `None` (whole frame) for an uncropped convert, a crop covering the whole
    /// frame, a source format outside the semi-planar NV family, and a resize
    /// algorithm whose filter reach is not modelled.
    fn pre_resize_region(
        &self,
        src_fmt: PixelFormat,
        (src_w, src_h): (usize, usize),
        (dst_w, dst_h): (usize, usize),
        rotation: Rotation,
        crop: ResolvedCrop,
    ) -> Option<Rect> {
        use PixelFormat::{Nv12, Nv16, Nv24};

        if !matches!(src_fmt, Nv12 | Nv16 | Nv24) {
            return None;
        }
        let r = crop.src_rect?;
        let full_src = Rect {
            left: 0,
            top: 0,
            width: src_w,
            height: src_h,
        };
        if r == full_src {
            return None;
        }

        // A quarter turn swaps which destination extent each source axis is
        // scaled onto; the filter halo depends on that scale factor.
        let d = crop.dst_rect.unwrap_or(Rect {
            left: 0,
            top: 0,
            width: dst_w,
            height: dst_h,
        });
        let (dst_x, dst_y) = match rotation {
            Rotation::None | Rotation::Rotate180 => (d.width, d.height),
            Rotation::Clockwise90 | Rotation::CounterClockwise90 => (d.height, d.width),
        };
        let halo_x = self.filter_halo(r.width, dst_x)?;
        let halo_y = self.filter_halo(r.height, dst_y)?;

        let mut left = r.left.saturating_sub(halo_x);
        let mut top = r.top.saturating_sub(halo_y);
        let mut right = (r.left + r.width + halo_x).min(src_w);
        let mut bottom = (r.top + r.height + halo_y).min(src_h);

        // NV12 subsamples chroma on both axes, NV16 on the horizontal one: the
        // origin snaps down and the far edge up to a chroma sample boundary.
        let (align_x, align_y) = match src_fmt {
            Nv12 => (2, 2),
            Nv16 => (2, 1),
            _ => (1, 1),
        };
        left -= left % align_x;
        top -= top % align_y;
        right = right.next_multiple_of(align_x).min(src_w);
        bottom = bottom.next_multiple_of(align_y).min(src_h);

        let grown = Rect {
            left,
            top,
            width: right - left,
            height: bottom - top,
        };
        // `None` when the grown rect is the whole frame.
        (grown != full_src).then_some(grown)
    }

    /// U8-to-U8 conversion: the full format conversion + resize pipeline.
    #[allow(clippy::too_many_arguments)]
    fn convert_u8(
        &mut self,
        src: &Tensor<u8>,
        dst: &mut Tensor<u8>,
        src_fmt: PixelFormat,
        dst_fmt: PixelFormat,
        rotation: Rotation,
        flip: Flip,
        crop: ResolvedCrop,
        src_params: ColorParams,
        dst_params: ColorParams,
    ) -> Result<()> {
        use PixelFormat::*;

        #[cfg(test)]
        {
            self.last_tmp_dims = None;
        }

        let src_w = src.width().unwrap();
        let src_h = src.height().unwrap();
        let dst_w = dst.width().unwrap();
        let dst_h = dst.height().unwrap();

        crop.check_crop_dims(src_w, src_h, dst_w, dst_h)?;

        if dst_fmt == Nv12 && (!dst_w.is_multiple_of(2) || !dst_h.is_multiple_of(2)) {
            return Err(Error::NotSupported(format!(
                "NV12 destination must have even width and height, got {dst_w}x{dst_h}"
            )));
        }

        let need_resize_flip_rotation = rotation != Rotation::None
            || flip != Flip::None
            || src_w != dst_w
            || src_h != dst_h
            || crop.src_rect.is_some_and(|c| {
                c != Rect {
                    left: 0,
                    top: 0,
                    width: src_w,
                    height: src_h,
                }
            })
            || crop.dst_rect.is_some_and(|c| {
                c != Rect {
                    left: 0,
                    top: 0,
                    width: dst_w,
                    height: dst_h,
                }
            });

        if src_fmt == Mm21 {
            let nv12 = self.detile_mm21(src)?;
            return self.convert_u8(
                &nv12, dst, Nv12, dst_fmt, rotation, flip, crop, src_params, dst_params,
            );
        }

        if src_fmt == Bgra && dst_fmt != Bgra && Self::support_conversion_pf(Bgra, dst_fmt) {
            let mut rgba =
                Self::scratch_image(&mut self.bgra_src_scratch, src_w, src_h, PixelFormat::Rgba)?;
            Self::swizzle_bgra_to_rgba(src, &mut rgba)?;
            return self.convert_u8(
                &rgba, dst, Rgba, dst_fmt, rotation, flip, crop, src_params, dst_params,
            );
        }

        // Determine intermediate format for the resize step
        let intermediate = match (src_fmt, dst_fmt) {
            (Nv12, Rgb) => Rgb,
            (Nv12, Nv12) => Rgba,
            (Nv12, Rgba) => Rgba,
            (Nv12, Grey) => Grey,
            (Nv12, Yuyv) => Rgba,
            (Nv12, Nv16) => Rgba,
            (Nv12, PlanarRgb) => Rgb,
            (Nv12, PlanarRgba) => Rgba,
            (Nv16 | Nv24, Nv12) => Rgba,
            (Nv16, PlanarRgb) => Rgb,
            (Nv16, PlanarRgba) => Rgba,
            (Nv24, PlanarRgb) => Rgb,
            (Nv24, PlanarRgba) => Rgba,
            (Yuyv, Rgb) => Rgb,
            (Yuyv, Rgba) => Rgba,
            (Yuyv, Grey) => Grey,
            (Yuyv, Yuyv) => Rgba,
            (Yuyv, PlanarRgb) => Rgb,
            (Yuyv, PlanarRgba) => Rgba,
            (Yuyv, Nv16) => Rgba,
            (Yuyv | Vyuy, Nv12) => Rgba,
            (Vyuy, Rgb) => Rgb,
            (Vyuy, Rgba) => Rgba,
            (Vyuy, Grey) => Grey,
            (Vyuy, Vyuy) => Rgba,
            (Vyuy, PlanarRgb) => Rgb,
            (Vyuy, PlanarRgba) => Rgba,
            (Vyuy, Nv16) => Rgba,
            (Rgba, Rgb) => Rgba,
            (Rgba, Rgba) => Rgba,
            (Rgba, Grey) => Grey,
            (Rgba, Yuyv) => Rgba,
            (Rgba, PlanarRgb) => Rgba,
            (Rgba, PlanarRgba) => Rgba,
            (Rgba, Nv16) => Rgba,
            (Rgba, Nv12) => Rgba,
            (Rgb, Rgb) => Rgb,
            (Rgb, Rgba) => Rgb,
            (Rgb, Grey) => Grey,
            (Rgb, Yuyv) => Rgb,
            (Rgb, PlanarRgb) => Rgb,
            (Rgb, PlanarRgba) => Rgb,
            (Rgb, Nv16) => Rgb,
            (Rgb, Nv12) => Rgb,
            (Grey, Rgb) => Rgb,
            (Grey, Rgba) => Rgba,
            (Grey, Grey) => Grey,
            (Grey, Yuyv) => Grey,
            (Grey, PlanarRgb) => Grey,
            (Grey, PlanarRgba) => Grey,
            (Grey, Nv16) => Grey,
            (Grey, Nv12) if crop.dst_color.is_some() => Rgb,
            (Grey, Nv12) => Grey,
            (Nv12, Bgra) => Rgba,
            (Yuyv, Bgra) => Rgba,
            (Vyuy, Bgra) => Rgba,
            (Rgba, Bgra) => Rgba,
            (Rgb, Bgra) => Rgb,
            (Grey, Bgra) => Grey,
            (Bgra, Bgra) => Bgra,
            (Nv16, Rgb) => Rgb,
            (Nv16, Rgba) => Rgba,
            (Nv16, Bgra) => Rgba,
            (Nv24, Rgb) => Rgb,
            (Nv24, Rgba) => Rgba,
            (Nv24, Grey) => Grey,
            (Nv24, Bgra) => Rgba,
            (PlanarRgb, Rgb) => Rgb,
            (PlanarRgb, Rgba) => Rgb,
            (PlanarRgb, Bgra) => Rgb,
            (PlanarRgba, Rgb) => Rgba,
            (PlanarRgba, Rgba) => Rgba,
            (PlanarRgba, Bgra) => Rgba,
            (s, d) => {
                return Err(Error::NotSupported(format!("Conversion from {s} to {d}",)));
            }
        };

        // The colorimetry of a single conversion comes from its YUV side: the
        // source for YUV→RGB, the destination for RGB→YUV.
        let direct_is_yuv_src = src_fmt.is_yuv();
        let direct_params = if direct_is_yuv_src {
            src_params
        } else {
            dst_params
        };
        // A YUV→YUV pair is converted directly only between equal codings;
        // otherwise it is decoded to the intermediate and re-encoded.
        let recodes_yuv = direct_is_yuv_src
            && dst_fmt.is_yuv()
            && (src_params.encoding, src_params.range_kind)
                != (dst_params.encoding, dst_params.range_kind);
        if recodes_yuv && dst_fmt == Vyuy {
            return Err(Error::NotSupported(format!(
                "Conversion from {src_fmt} to {dst_fmt} between different colorimetries"
            )));
        }

        // Fused NV→planar: decodes the YUV source into packed RGB one row strip
        // at a time and deinterleaves each strip into the destination planes.
        // Taken by the whole-frame case (no crop, dst == src size) and by a
        // scale-identity source crop (crop size == destination size, no
        // rotate/flip, full destination placement, chroma-aligned origin). Any
        // other shape continues to the general pipeline below.
        let full_dst_rect = Rect {
            left: 0,
            top: 0,
            width: dst_w,
            height: dst_h,
        };
        let fused_region = if rotation != Rotation::None || flip != Flip::None {
            None
        } else {
            match crop.src_rect {
                None if src_w == dst_w && src_h == dst_h => Some(None),
                None => None,
                Some(r)
                    if r.width == dst_w
                        && r.height == dst_h
                        && crop.dst_rect.is_none_or(|d| d == full_dst_rect)
                        && chroma_alignment_ok(src_fmt, r) =>
                {
                    Some(Some(r))
                }
                Some(_) => None,
            }
        };
        if let Some(region) = fused_region {
            if matches!(src_fmt, Nv12 | Nv16 | Nv24) && matches!(dst_fmt, PlanarRgb | PlanarRgba) {
                #[cfg(test)]
                {
                    self.fused_hits += 1;
                }
                return self.convert_nv_to_planar_fused(
                    src,
                    dst,
                    src_fmt,
                    dst_fmt,
                    direct_params,
                    region,
                );
            }
        }

        // check if a direct conversion can be done
        if !need_resize_flip_rotation
            && !recodes_yuv
            && Self::support_conversion_pf(src_fmt, dst_fmt)
        {
            return self.convert_format_pf(src, dst, src_fmt, dst_fmt, direct_params);
        }

        if dst_fmt == Yuyv && !dst_w.is_multiple_of(2) {
            return Err(Error::NotSupported(format!(
                "{} destination must have width divisible by 2",
                dst_fmt,
            )));
        }

        // For a cropped convert the pre-resize intermediate is sized to the crop
        // grown by the resize filter's halo (see `pre_resize_region`).
        let pre_region = if intermediate != src_fmt {
            self.pre_resize_region(src_fmt, (src_w, src_h), (dst_w, dst_h), rotation, crop)
        } else {
            None
        };

        // The pre-resize intermediate; its contents are not zeroed.
        let tmp_holder: Option<Tensor<u8>> = if intermediate != src_fmt {
            let _s = tracing::trace_span!(
                "image.convert.cpu.format_convert",
                from = ?src_fmt,
                to = ?intermediate,
                pass = "pre_resize",
            )
            .entered();
            let (tmp_w, tmp_h) = pre_region.map_or((src_w, src_h), |g| (g.width, g.height));
            let mut t = Self::scratch_image(&mut self.convert_tmp, tmp_w, tmp_h, intermediate)?;
            #[cfg(test)]
            {
                self.last_tmp_dims = Some((tmp_w, tmp_h));
            }
            match pre_region {
                Some(g) => {
                    let mut sub =
                        Self::scratch_image(&mut self.convert_src_sub, g.width, g.height, src_fmt)?;
                    {
                        let _s = tracing::trace_span!(
                            "image.convert.cpu.extract_region",
                            region_w = g.width,
                            region_h = g.height,
                        )
                        .entered();
                        Self::extract_nv_region(src, &mut sub, src_fmt, g)?;
                    }
                    self.convert_format_pf(&sub, &mut t, src_fmt, intermediate, src_params)?;
                }
                None => self.convert_format_pf(src, &mut t, src_fmt, intermediate, src_params)?,
            }
            Some(t)
        } else {
            None
        };

        // The intermediate starts at `grown`'s origin: the source crop is rebased
        // into its coordinates for the resize step.
        let crop = match (pre_region, crop.src_rect) {
            (Some(g), Some(r)) => ResolvedCrop {
                src_rect: Some(Rect {
                    left: r.left - g.left,
                    top: r.top - g.top,
                    ..r
                }),
                ..crop
            },
            _ => crop,
        };
        let (tmp, tmp_fmt): (&Tensor<u8>, PixelFormat) = match &tmp_holder {
            Some(t) => (t, intermediate),
            None => (src, src_fmt),
        };

        debug_assert!(matches!(tmp_fmt, Rgb | Rgba | Grey | Bgra));
        if tmp_fmt == dst_fmt {
            let _s = tracing::trace_span!("image.convert.cpu.resize_flip_rotate").entered();
            self.resize_flip_rotate_pf(tmp, dst, dst_fmt, rotation, flip, crop)?;
        } else if !need_resize_flip_rotation {
            let _s = tracing::trace_span!(
                "image.convert.cpu.format_convert",
                from = ?tmp_fmt,
                to = ?dst_fmt,
                pass = "direct",
            )
            .entered();
            self.convert_format_pf(tmp, dst, tmp_fmt, dst_fmt, dst_params)?;
        } else {
            let mut tmp2 = Self::scratch_image(&mut self.convert_tmp2, dst_w, dst_h, tmp_fmt)?;
            if crop.dst_rect.is_some_and(|c| {
                c != Rect {
                    left: 0,
                    top: 0,
                    width: dst_w,
                    height: dst_h,
                }
            }) && crop.dst_color.is_none()
            {
                self.convert_format_pf(dst, &mut tmp2, dst_fmt, tmp_fmt, dst_params)?;
            }
            {
                let _s = tracing::trace_span!("image.convert.cpu.resize_flip_rotate").entered();
                self.resize_flip_rotate_pf(tmp, &mut tmp2, tmp_fmt, rotation, flip, crop)?;
            }
            // Fills the intermediate outside the placement with the fill colour.
            if let (Some(dst_rect), Some(dst_color)) = (crop.dst_rect, crop.dst_color) {
                if dst_rect != Rect::new(0, 0, dst_w, dst_h) {
                    Self::fill_image_outside_crop_with_params(
                        &mut tmp2, dst_color, dst_rect, false, dst_params,
                    )?;
                }
            }
            {
                let _s = tracing::trace_span!(
                    "image.convert.cpu.format_convert",
                    from = ?tmp_fmt,
                    to = ?dst_fmt,
                    pass = "post_resize",
                )
                .entered();
                self.convert_format_pf(&tmp2, dst, tmp_fmt, dst_fmt, dst_params)?;
            }
        }

        if let (Some(dst_rect), Some(dst_color)) = (crop.dst_rect, crop.dst_color) {
            let full_rect = Rect {
                left: 0,
                top: 0,
                width: dst_w,
                height: dst_h,
            };
            if dst_rect != full_rect {
                Self::fill_image_outside_crop_with_params(
                    dst, dst_color, dst_rect, false, dst_params,
                )?;
            }
        }

        Ok(())
    }

    fn draw_decoded_masks_impl(
        &mut self,
        dst: &mut Tensor<u8>,
        detect: &[DetectBox],
        segmentation: &[Segmentation],
        opacity: f32,
        color_mode: crate::ColorMode,
    ) -> Result<()> {
        let dst_fmt = dst.format().ok_or(Error::NotAnImage)?;
        if !matches!(dst_fmt, PixelFormat::Rgba | PixelFormat::Rgb) {
            return Err(crate::Error::NotSupported(
                "CPU image rendering only supports RGBA or RGB images".to_string(),
            ));
        }

        let _timer = FunctionTimer::new("CPUProcessor::draw_decoded_masks");

        let dst_w = dst.width().unwrap();
        let dst_h = dst.height().unwrap();
        let dst_rs = tensor_row_stride(dst);
        let dst_c = dst_fmt.channels();

        let mut map = dst.map_mut()?;
        let dst_slice = map.as_mut_slice();

        self.render_box(
            dst_w, dst_h, dst_rs, dst_c, dst_slice, detect, opacity, color_mode,
        )?;

        if segmentation.is_empty() {
            return Ok(());
        }

        // Rank check before indexing shape()[2].
        if let Some(bad) = segmentation
            .iter()
            .find(|s| s.segmentation.shape().len() != 3)
        {
            return Err(crate::Error::InvalidShape(format!(
                "segmentation must be [H, W, C], got {:?}",
                bad.segmentation.shape()
            )));
        }

        // Semantic segmentation (e.g. ModelPack) has C > 1 (multi-class),
        // instance segmentation (e.g. YOLO) has C = 1 (binary per-instance).
        let is_semantic = segmentation[0].segmentation.shape()[2] > 1;

        if is_semantic {
            self.render_modelpack_segmentation(
                dst_w,
                dst_h,
                dst_rs,
                dst_c,
                dst_slice,
                &segmentation[0],
                opacity,
            )?;
        } else {
            for (idx, (seg, det)) in segmentation.iter().zip(detect).enumerate() {
                let color_index = color_mode.index(idx, det.label);
                self.render_yolo_segmentation(
                    dst_w,
                    dst_h,
                    dst_rs,
                    dst_c,
                    dst_slice,
                    seg,
                    color_index,
                    opacity,
                )?;
            }
        }

        Ok(())
    }

    fn draw_proto_masks_impl(
        &mut self,
        dst: &mut Tensor<u8>,
        detect: &[DetectBox],
        proto_data: &ProtoData,
        opacity: f32,
        content_region: Option<[f32; 4]>,
        color_mode: crate::ColorMode,
    ) -> Result<()> {
        let dst_fmt = dst.format().ok_or(Error::NotAnImage)?;
        if !matches!(dst_fmt, PixelFormat::Rgba | PixelFormat::Rgb) {
            return Err(crate::Error::NotSupported(
                "CPU image rendering only supports RGBA or RGB images".to_string(),
            ));
        }

        let _timer = FunctionTimer::new("CPUProcessor::draw_proto_masks");

        let dst_w = dst.width().unwrap();
        let dst_h = dst.height().unwrap();
        let dst_rs = tensor_row_stride(dst);
        let channels = dst_fmt.channels();

        let mut map = dst.map_mut()?;
        let dst_slice = map.as_mut_slice();

        self.render_box(
            dst_w, dst_h, dst_rs, channels, dst_slice, detect, opacity, color_mode,
        )?;

        if detect.is_empty() {
            return Ok(());
        }
        let proto_shape = proto_data.protos.shape();
        if proto_shape.len() != 3 {
            return Err(Error::InvalidShape(format!(
                "protos tensor must be rank-3, got {proto_shape:?}"
            )));
        }
        let layout = proto_data.layout;
        let (proto_h, proto_w, num_protos) = match layout {
            edgefirst_tensor::ProtoLayout::Nhwc => (proto_shape[0], proto_shape[1], proto_shape[2]),
            edgefirst_tensor::ProtoLayout::Nchw => (proto_shape[1], proto_shape[2], proto_shape[0]),
        };
        let coeff_shape = proto_data.mask_coefficients.shape();
        if coeff_shape.len() != 2 {
            return Err(Error::InvalidShape(format!(
                "mask_coefficients tensor must be rank-2, got {coeff_shape:?}"
            )));
        }
        // No detections: nothing to render.
        if coeff_shape[0] == 0 {
            return Ok(());
        }
        if coeff_shape[1] != num_protos {
            return Err(Error::InvalidShape(format!(
                "mask_coefficients second dimension must match num_protos \
                 ({num_protos}), got {coeff_shape:?}"
            )));
        }

        // Widen coefficients to f32 once; shape [N, num_protos].
        let coeff_f32: Vec<f32> = match proto_data.mask_coefficients.dtype() {
            DType::F32 => {
                let t = proto_data.mask_coefficients.as_typed::<f32>().expect("F32");
                let m = t.map_read()?;
                edgefirst_tensor::alloc::try_to_vec(m.as_slice())?
            }
            DType::F16 => {
                let t = proto_data
                    .mask_coefficients
                    .as_typed::<half::f16>()
                    .expect("F16");
                let m = t.map_read()?;
                edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|v| v.to_f32()))?
            }
            DType::I8 => {
                let t = proto_data.mask_coefficients.as_typed::<i8>().expect("I8");
                let m = t.map_read()?;
                if let Some(q) = t.quantization()? {
                    use edgefirst_tensor::QuantMode;
                    let (scale, zp) = match q.mode() {
                        QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
                        QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
                        other => {
                            return Err(Error::NotSupported(format!(
                                "I8 mask_coefficients quantization mode {other:?} not supported"
                            )));
                        }
                    };
                    edgefirst_tensor::alloc::try_collect(
                        m.as_slice().iter().map(|&v| (v as f32 - zp) * scale),
                    )?
                } else {
                    edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|&v| v as f32))?
                }
            }
            DType::I16 => {
                let t = proto_data.mask_coefficients.as_typed::<i16>().expect("I16");
                let m = t.map_read()?;
                if let Some(q) = t.quantization()? {
                    use edgefirst_tensor::QuantMode;
                    let (scale, zp) = match q.mode() {
                        QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
                        QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
                        other => {
                            return Err(Error::NotSupported(format!(
                                "I16 mask_coefficients quantization mode {other:?} not supported"
                            )));
                        }
                    };
                    edgefirst_tensor::alloc::try_collect(
                        m.as_slice().iter().map(|&v| (v as f32 - zp) * scale),
                    )?
                } else {
                    edgefirst_tensor::alloc::try_collect(m.as_slice().iter().map(|&v| v as f32))?
                }
            }
            other => {
                return Err(Error::InvalidShape(format!(
                    "mask_coefficients dtype {other:?} not supported"
                )));
            }
        };

        // Precompute letterbox scale/offset for output-pixel → proto-pixel mapping.
        let (lx0, lx_range, ly0, ly_range) = match content_region {
            Some([lx0, ly0, lx1, ly1]) => (lx0, lx1 - lx0, ly0, ly1 - ly0),
            None => (0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32),
        };

        // Per-dtype dispatch. Map protos once, call the inner draw loop
        // with a dtype-specialized loader closure.
        match proto_data.protos.dtype() {
            DType::F32 => {
                let t = proto_data.protos.as_typed::<f32>().expect("F32");
                let m = t.map_read()?;
                self.draw_proto_masks_inner(
                    dst_slice,
                    dst_w,
                    dst_h,
                    dst_rs,
                    channels,
                    detect,
                    m.as_slice(),
                    &coeff_f32,
                    proto_h,
                    proto_w,
                    num_protos,
                    layout,
                    opacity,
                    (lx0, lx_range, ly0, ly_range),
                    color_mode,
                    0.0_f32,
                    |p: &f32, _| *p,
                );
            }
            DType::F16 => {
                let t = proto_data.protos.as_typed::<half::f16>().expect("F16");
                let m = t.map_read()?;
                self.draw_proto_masks_inner(
                    dst_slice,
                    dst_w,
                    dst_h,
                    dst_rs,
                    channels,
                    detect,
                    m.as_slice(),
                    &coeff_f32,
                    proto_h,
                    proto_w,
                    num_protos,
                    layout,
                    opacity,
                    (lx0, lx_range, ly0, ly_range),
                    color_mode,
                    0.0_f32,
                    |p: &half::f16, _| p.to_f32(),
                );
            }
            DType::I8 => {
                use edgefirst_tensor::QuantMode;
                let t = proto_data.protos.as_typed::<i8>().expect("I8");
                let m = t.map_read()?;
                let quant = t.quantization()?.ok_or_else(|| {
                    Error::InvalidShape("I8 protos require quantization metadata".into())
                })?;
                let (scale, zp) = match quant.mode() {
                    QuantMode::PerTensor { scale, zero_point } => (scale, zero_point as f32),
                    QuantMode::PerTensorSymmetric { scale } => (scale, 0.0),
                    QuantMode::PerChannel { axis, .. }
                    | QuantMode::PerChannelSymmetric { axis, .. } => {
                        return Err(Error::NotSupported(format!(
                            "per-channel quantization (axis={axis}) in draw_proto_masks \
                             CPU path not yet supported"
                        )));
                    }
                };
                self.draw_proto_masks_inner(
                    dst_slice,
                    dst_w,
                    dst_h,
                    dst_rs,
                    channels,
                    detect,
                    m.as_slice(),
                    &coeff_f32,
                    proto_h,
                    proto_w,
                    num_protos,
                    layout,
                    opacity,
                    (lx0, lx_range, ly0, ly_range),
                    color_mode,
                    scale,
                    move |p: &i8, _| (*p as f32) - zp,
                );
            }
            other => {
                return Err(Error::InvalidShape(format!(
                    "proto tensor dtype {other:?} not supported"
                )));
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_proto_masks_inner<P: Copy + Sync>(
        &self,
        dst_slice: &mut [u8],
        dst_w: usize,
        dst_h: usize,
        dst_rs: usize,
        channels: usize,
        detect: &[DetectBox],
        protos: &[P],
        coeff_all_f32: &[f32],
        proto_h: usize,
        proto_w: usize,
        num_protos: usize,
        layout: edgefirst_tensor::ProtoLayout,
        opacity: f32,
        letterbox_xy: (f32, f32, f32, f32),
        color_mode: crate::ColorMode,
        acc_scale: f32,
        load_f32: impl Fn(&P, f32) -> f32 + Copy + Sync,
    ) {
        use rayon::prelude::*;

        let (lx0, lx_range, ly0, ly_range) = letterbox_xy;
        let grid = ProtoGrid::new(layout, proto_h, proto_w, num_protos);
        if dst_rs == 0 || protos.len() < proto_h * proto_w * num_protos {
            return;
        }

        let span = |idx: usize, det: &DetectBox| {
            let color_index = color_mode.index(idx, det.label);
            let color = self.colors[color_index % self.colors.len()];
            let alpha = if opacity == 1.0 {
                color[3] as u16
            } else {
                (color[3] as f32 * opacity).round() as u16
            };
            MaskSpan {
                coeff: &coeff_all_f32[idx * num_protos..(idx + 1) * num_protos],
                color,
                alpha,
                x: (
                    (dst_w as f32 * det.bbox.xmin).round() as usize,
                    ((dst_w as f32 * det.bbox.xmax).round() as usize).min(dst_w),
                ),
                y: (
                    (dst_h as f32 * det.bbox.ymin).round() as usize,
                    ((dst_h as f32 * det.bbox.ymax).round() as usize).min(dst_h),
                ),
            }
        };
        let spans = || detect.iter().enumerate().map(|(idx, det)| span(idx, det));

        let draw_row = |y: usize, row: &mut [u8]| {
            let py = (ly0 + (y as f32 / dst_h as f32) * ly_range) * proto_h as f32 - 0.5;
            let down = grid.rows(py);
            for span in spans().filter(|s| y >= s.y.0 && y < s.y.1) {
                for x in span.x.0..span.x.1 {
                    let px = (lx0 + (x as f32 / dst_w as f32) * lx_range) * proto_w as f32 - 0.5;
                    let taps = grid.taps(px, down);
                    let Some(acc) = grid.logit(protos, &taps, span.coeff, load_f32) else {
                        continue;
                    };
                    // `acc_scale == 0.0` means no scaling (f32/f16); a non-zero
                    // scale is applied once (i8 with per-tensor quant).
                    let final_acc = if acc_scale == 0.0 {
                        acc
                    } else {
                        acc_scale * acc
                    };
                    if sigmoid_reaches_half(final_acc) {
                        blend_mask_pixel(&mut row[x * channels..], span.color, span.alpha);
                    }
                }
            }
        };

        let first = spans().map(|s| s.y.0).min().unwrap_or(0).min(dst_h);
        let last = spans().map(|s| s.y.1).max().unwrap_or(0).min(dst_h);
        let pixels: usize = spans()
            .map(|s| s.x.1.saturating_sub(s.x.0) * s.y.1.saturating_sub(s.y.0))
            .sum();
        if pixels < PARALLEL_MASK_PIXELS || rayon::current_num_threads() < 2 {
            dst_slice
                .chunks_mut(dst_rs)
                .enumerate()
                .take(last)
                .skip(first)
                .for_each(|(y, row)| draw_row(y, row));
        } else {
            dst_slice
                .par_chunks_mut(dst_rs)
                .enumerate()
                .take(last)
                .skip(first)
                .for_each(|(y, row)| draw_row(y, row));
        }
    }
}
