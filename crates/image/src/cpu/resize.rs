// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Flip, FunctionTimer, Rect, ResolvedCrop, Result, Rotation};
use edgefirst_tensor::{PixelFormat, Tensor, TensorMapTrait, TensorTrait};
use ndarray::{ArrayView3, ArrayViewMut3};
use rayon::iter::IndexedParallelIterator;

use super::{tensor_row_stride, CPUProcessor};
use edgefirst_tensor::scratch::{BufferCounters, ScratchVec};

/// Pixels at and above which a flip or rotation copies its rows in parallel.
const PARALLEL_WALK_PIXELS: usize = 1 << 17;

/// Destination rows a quarter-turn copy fills together.
const WALK_TILE_ROWS: usize = 8;

/// Maps destination pixel `(y, x)` of a flip or rotation to source pixel `origin + y * row_step + x * col_step`.
#[derive(Debug, Clone, Copy)]
struct PixelWalk {
    origin: isize,
    row_step: isize,
    col_step: isize,
    rows: usize,
    cols: usize,
}

impl PixelWalk {
    /// Reverses the order of the rows.
    fn invert_rows(&mut self) {
        self.origin += (self.rows as isize - 1) * self.row_step;
        self.row_step = -self.row_step;
    }

    /// Reverses the order of the columns.
    fn invert_cols(&mut self) {
        self.origin += (self.cols as isize - 1) * self.col_step;
        self.col_step = -self.col_step;
    }

    /// Exchanges rows and columns.
    fn transpose(&mut self) {
        std::mem::swap(&mut self.row_step, &mut self.col_step);
        std::mem::swap(&mut self.rows, &mut self.cols);
    }

    /// Source pixel index of destination `(y, x)`.
    fn at(&self, y: usize, x: usize) -> usize {
        (self.origin + y as isize * self.row_step + x as isize * self.col_step) as usize
    }

    /// Runs `f(first_row, band)` over bands of `tile` destination rows, in parallel for a large image.
    fn bands(
        &self,
        dst: &mut [u8],
        dst_stride: usize,
        tile: usize,
        f: impl Fn(usize, &mut [u8]) + Sync,
    ) {
        use rayon::{iter::ParallelIterator, prelude::ParallelSliceMut};
        let rows = self.rows;
        let run = |(band, out): (usize, &mut [u8])| {
            if band * tile < rows {
                f(band * tile, out);
            }
        };
        if self.rows * self.cols < PARALLEL_WALK_PIXELS || rayon::current_num_threads() < 2 {
            dst.chunks_mut(dst_stride * tile).enumerate().for_each(run);
        } else {
            dst.par_chunks_mut(dst_stride * tile)
                .enumerate()
                .for_each(run);
        }
    }

    /// Copies `N`-byte pixels from `src` into `dst`, whose rows are `dst_stride` bytes apart.
    fn copy<const N: usize>(&self, src: &[u8], dst: &mut [u8], dst_stride: usize) {
        let (src, _) = src.as_chunks::<N>();
        match self.col_step {
            1 => self.bands(dst, dst_stride, 1, |y, out| self.copy_row(src, y, out)),
            -1 => self.bands(dst, dst_stride, 1, |y, out| {
                self.copy_row_reversed(src, y, out)
            }),
            _ => self.bands(dst, dst_stride, WALK_TILE_ROWS, |y, out| {
                self.copy_quarter_turn_tile(src, y, out, dst_stride)
            }),
        }
    }

    /// Copies destination row `y`, whose pixels are consecutive in `src`, into `out`.
    #[inline(always)]
    fn copy_row<const N: usize>(&self, src: &[[u8; N]], y: usize, out: &mut [u8]) {
        let first = self.at(y, 0);
        let (out, _) = out.as_chunks_mut::<N>();
        if let (Some(out), Some(line)) =
            (out.get_mut(..self.cols), src.get(first..first + self.cols))
        {
            out.copy_from_slice(line);
        }
    }

    /// Copies destination row `y`, whose pixels are consecutive in `src` in reverse order, into `out`.
    #[inline(always)]
    fn copy_row_reversed<const N: usize>(&self, src: &[[u8; N]], y: usize, out: &mut [u8]) {
        let last = self.at(y, self.cols - 1);
        let (out, _) = out.as_chunks_mut::<N>();
        if let (Some(out), Some(line)) = (out.get_mut(..self.cols), src.get(last..last + self.cols))
        {
            for (d, s) in out.iter_mut().zip(line.iter().rev()) {
                *d = *s;
            }
        }
    }

    /// Copies the tile of destination rows from `y` of a quarter turn into `out`, whose rows are `dst_stride` bytes apart.
    #[inline(always)]
    fn copy_quarter_turn_tile<const N: usize>(
        &self,
        src: &[[u8; N]],
        y: usize,
        out: &mut [u8],
        dst_stride: usize,
    ) {
        let tile = WALK_TILE_ROWS.min(self.rows - y);
        let ascending = self.row_step > 0;
        for x in 0..self.cols {
            let low = self.at(y, x).min(self.at(y + tile - 1, x));
            let Some(run) = src.get(low..low + tile) else {
                return;
            };
            for (r, row) in out.chunks_mut(dst_stride).take(tile).enumerate() {
                let pixel = if ascending { run[r] } else { run[tile - 1 - r] };
                if let Some(d) = row.get_mut(x * N..x * N + N) {
                    d.copy_from_slice(&pixel);
                }
            }
        }
    }

    /// Copies `pixel`-byte pixels from `src` into `dst`, whose rows are `dst_stride` bytes apart.
    fn copy_any(&self, src: &[u8], dst: &mut [u8], dst_stride: usize, pixel: usize) {
        let cols = self.cols;
        self.bands(dst, dst_stride, 1, |y, out| {
            for (x, d) in out.chunks_exact_mut(pixel).take(cols).enumerate() {
                let at = self.at(y, x) * pixel;
                if let Some(s) = src.get(at..at + pixel) {
                    d.copy_from_slice(s);
                }
            }
        });
    }
}

/// The reach of `filter`'s kernel in source pixels at unit scale, or `None`
/// for a filter that is not modelled.
fn filter_support(filter: fast_image_resize::FilterType) -> Option<f64> {
    use fast_image_resize::FilterType;
    Some(match filter {
        FilterType::Box => 0.5,
        FilterType::Bilinear | FilterType::Hamming => 1.0,
        FilterType::CatmullRom | FilterType::Mitchell => 2.0,
        FilterType::Gaussian | FilterType::Lanczos3 => 3.0,
        FilterType::Custom(f) => f.support(),
        _ => return None,
    })
}

/// The extent of one resize, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ResizeSpan {
    /// Width of the source image the crop is taken from.
    pub src_w: usize,
    /// Left edge of the source region resampled.
    pub left: usize,
    /// Width and height of the source region resampled.
    pub crop: (usize, usize),
    /// Width and height of the destination region written.
    pub dst: (usize, usize),
    /// Bytes per pixel.
    pub pixel: usize,
}

/// The span of source columns the resampler's bilinear interpolation reads
/// for `dst_w` output pixels over the `crop_w` columns from `left` of a
/// `src_w`-wide source: from the first output pixel's first tap of non-zero
/// weight to the last output pixel's last.
fn bilinear_columns(src_w: usize, left: usize, crop_w: usize, dst_w: usize) -> usize {
    let scale = crop_w as f64 / dst_w as f64;
    let taps = |out_x: usize| -> (usize, usize) {
        let in_center = left as f64 + (out_x as f64 + 0.5) * scale;
        let x_min = (in_center - 1.0).floor().max(0.0) as usize;
        let x_max = (in_center + 1.0).ceil().min(src_w as f64) as usize;
        let center = in_center - 0.5;
        let zero = |x: usize| (x as f64 - center).abs() >= 1.0;
        let mut start = x_min;
        while start < x_max && zero(start) {
            start += 1;
        }
        let mut end = x_max;
        while end > start && zero(end - 1) {
            end -= 1;
        }
        (start, end)
    };
    let (first, _) = taps(0);
    let (_, last) = taps(dst_w - 1);
    last.saturating_sub(first)
}

/// The bytes of intermediate image the resampler needs for `span` under
/// `algorithm`: the bilinear interpolation's size, and zero for a resize
/// along one axis or under any other algorithm.
///
/// # Errors
///
/// [`Error::AllocationFailed`] with `usize::MAX` bytes when the size overflows.
pub(super) fn intermediate_bytes(
    span: ResizeSpan,
    algorithm: fast_image_resize::ResizeAlg,
) -> Result<usize> {
    use fast_image_resize::{FilterType, ResizeAlg};
    let ResizeSpan {
        src_w,
        left,
        crop: (crop_w, crop_h),
        dst: (dst_w, dst_h),
        pixel,
    } = span;
    if dst_w == crop_w || dst_h == crop_h || dst_w == 0 || dst_h == 0 {
        return Ok(0);
    }
    let columns = match algorithm {
        ResizeAlg::Interpolation(FilterType::Bilinear) => {
            bilinear_columns(src_w, left, crop_w, dst_w)
        }
        _ => return Ok(0),
    };
    columns
        .checked_mul(dst_h)
        .and_then(|n| n.checked_mul(pixel))
        .and_then(|n| n.checked_add(pixel))
        .ok_or(Error::AllocationFailed { bytes: usize::MAX })
}

/// The largest coefficient tables the resampler has been reserved memory for.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct ResizeEnvelope {
    table_bytes: usize,
}

impl ResizeEnvelope {
    /// Forgets the recorded envelope.
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Reserves, then frees, the memory the resampler is about to allocate
    /// for `span` under `algorithm`, given the `held` bytes of intermediate
    /// buffer it retains.
    ///
    /// When the intermediate image of a two-pass resize (see
    /// [`intermediate_bytes`]) exceeds `held`, the reservation is the larger
    /// of that image and twice `held`, which is how far the resampler grows
    /// its buffer, plus the per-output-pixel tables of each resampled axis.
    /// Otherwise it is the tables alone, and only when they exceed every
    /// earlier reservation. A resize that copies the region reserves nothing.
    ///
    /// # Errors
    ///
    /// [`Error::AllocationFailed`] when the reservation cannot be made or
    /// overflows; the envelope is unchanged.
    pub(super) fn reserve(
        &mut self,
        span: ResizeSpan,
        held: usize,
        algorithm: fast_image_resize::ResizeAlg,
    ) -> Result<()> {
        use fast_image_resize::ResizeAlg;
        let overflow = || Error::AllocationFailed { bytes: usize::MAX };
        let ResizeSpan {
            crop: (crop_w, crop_h),
            dst: (dst_w, dst_h),
            ..
        } = span;
        let across = dst_w != crop_w;
        let down = dst_h != crop_h;
        if !across && !down {
            return Ok(());
        }

        let tables = match algorithm {
            ResizeAlg::Nearest => {
                // Column lookup of `usize` and a pair of row slices per row.
                let columns = dst_w.checked_mul(8).ok_or_else(overflow)?;
                let rows = dst_h.checked_mul(32).ok_or_else(overflow)?;
                columns.checked_add(rows).ok_or_else(overflow)?
            }
            ResizeAlg::Convolution(filter) | ResizeAlg::Interpolation(filter) => {
                let adaptive = matches!(algorithm, ResizeAlg::Convolution(_));
                let support = filter_support(filter).unwrap_or(3.0);
                // Per output pixel: the window of `f64` weights, a bound, the
                // 32-byte chunk and its `i16` weights, and a 24-byte chunk view.
                let axis = |crop: usize, dst: usize, resampled: bool| -> Option<usize> {
                    if !resampled {
                        return Some(0);
                    }
                    let scale = if adaptive {
                        (crop as f64 / dst.max(1) as f64).max(1.0)
                    } else {
                        1.0
                    };
                    let window = ((support * scale).ceil() as usize)
                        .checked_mul(2)?
                        .checked_add(1)?;
                    dst.checked_mul(window.checked_mul(10)?.checked_add(64)?)
                };
                axis(crop_w, dst_w, across)
                    .zip(axis(crop_h, dst_h, down))
                    .and_then(|(x, y)| x.checked_add(y))
                    .ok_or_else(overflow)?
            }
            _ => return Ok(()),
        };
        let temp = intermediate_bytes(span, algorithm)?;
        let tables = tables.max(self.table_bytes);
        let grows = temp > held;
        let bytes = if grows {
            temp.max(held.checked_mul(2).ok_or_else(overflow)?)
                .checked_add(tables)
                .ok_or_else(overflow)?
        } else if tables > self.table_bytes {
            tables
        } else {
            return Ok(());
        };
        let mut probe: Vec<u8> = Vec::new();
        probe
            .try_reserve_exact(bytes)
            .map_err(|_| Error::AllocationFailed { bytes })?;
        drop(probe);
        self.table_bytes = tables;
        Ok(())
    }
}

/// Records the resampler's retained buffers in `counters` when they changed.
fn record_resizer_buffers(resizer: &fast_image_resize::Resizer, counters: &mut BufferCounters) {
    let held = resizer.size_of_internal_buffers();
    if held != counters.stats("").bytes {
        counters.record_allocation(held);
    }
}

/// Destination pixels at and above which a two-axis bilinear resize on CPUs of unequal capacity runs in bands.
const PARALLEL_RESIZE_PIXELS: usize = 1 << 16;

/// Groups of rows the horizontal pass of a resize that runs in bands hands to the resampler.
const RESIZE_ROW_GROUPS: usize = 4;

/// Pixels in one band of the vertical pass of a resize that runs in bands.
const RESIZE_BAND_PIXELS: usize = 1 << 14;

/// Source positions and weights of one output sample of the bilinear resampler.
#[derive(Debug, Clone, Copy, Default)]
struct Taps {
    start: usize,
    size: usize,
    weights: [f64; 3],
}

/// One output sample's source position and fixed-point weights.
#[derive(Debug, Clone, Copy, Default)]
struct FixedTaps {
    start: usize,
    size: usize,
    weights: [i32; 3],
}

impl FixedTaps {
    /// These taps without the zero weights at either end.
    fn without_zero_ends(mut self) -> Self {
        while self.size > 0 && self.weights[self.size - 1] == 0 {
            self.size -= 1;
        }
        while self.size > 0 && self.weights[0] == 0 {
            self.weights.rotate_left(1);
            self.start += 1;
            self.size -= 1;
        }
        self
    }
}

/// The resampler's bilinear taps for output sample `out` of an axis of `in_size` samples read from `in0` at `scale` sources per output, or `None` when they span more than three sources.
fn bilinear_tap(in_size: usize, in0: f64, scale: f64, out: usize) -> Option<Taps> {
    let in_center = in0 + (out as f64 + 0.5) * scale;
    let min = (in_center - 1.0).floor().max(0.0) as usize;
    let max = (in_center + 1.0).ceil().min(in_size as f64) as usize;
    let center = in_center - 0.5;
    let mut tap = Taps {
        start: min,
        ..Taps::default()
    };
    let mut sum = 0.0f64;
    for x in min..max {
        let distance = (x as f64 - center).abs();
        let weight = if distance < 1.0 { 1.0 - distance } else { 0.0 };
        if x == tap.start && weight == 0.0 {
            tap.start += 1;
        } else {
            *tap.weights.get_mut(tap.size)? = weight;
            tap.size += 1;
            sum += weight;
        }
    }
    let pushed = tap.size;
    while tap.size > 0 && tap.weights[tap.size - 1] == 0.0 {
        tap.size -= 1;
    }
    if sum != 0.0 {
        for weight in &mut tap.weights[..pushed] {
            *weight /= sum;
        }
    }
    Some(tap)
}

/// What the resampler's bilinear taps for `out_size` samples over `in0..in1` of an axis of `in_size` samples span.
#[derive(Debug, Clone, Copy)]
struct TapSpan {
    /// Sources per output sample.
    scale: f64,
    /// First source any tap reads.
    first: usize,
    /// One past the last source any tap reads.
    end: usize,
    /// Bits of the fixed-point weights.
    precision: u32,
}

/// The span of the taps of an axis, or `None` for an axis the resampler does not resample with three-source taps.
fn bilinear_span(in_size: usize, in0: f64, in1: f64, out_size: usize) -> Option<TapSpan> {
    if in_size == 0 || out_size == 0 {
        return None;
    }
    let scale = (in1 - in0) / out_size as f64;
    if scale <= 0.0 || scale.is_nan() {
        return None;
    }
    let (mut first, mut end, mut max_weight) = (usize::MAX, 0usize, 0.0f64);
    for out in 0..out_size {
        let tap = bilinear_tap(in_size, in0, scale, out)?;
        first = first.min(tap.start);
        end = end.max(tap.start + tap.size);
        for weight in tap.weights {
            if weight > max_weight {
                max_weight = weight;
            }
        }
    }
    let mut precision = 0u32;
    for current in 0..22u32 {
        precision = current;
        let next = (max_weight * (1i32 << (precision + 1)) as f64).round() as i32;
        if next >= (1 << 15) {
            break;
        }
    }
    (precision > 0 && first < end).then_some(TapSpan {
        scale,
        first,
        end,
        precision,
    })
}

/// The source columns `first..end` a resize holds for its horizontal pass: the crop's columns and those the taps `across` read.
fn held_columns(span: ResizeSpan, across: &TapSpan) -> (usize, usize) {
    (
        across.first.min(span.left),
        across.end.max(span.left + span.crop.0),
    )
}

/// Whether the fixed-point horizontal taps of `span`, computed over only the columns `first..end`, are those computed over the whole source width, moved by `first`.
fn narrowed_taps_match(span: ResizeSpan, across: &TapSpan, (first, end): (usize, usize)) -> bool {
    let left = span.left as f64;
    let narrowed_left = (span.left - first) as f64;
    let narrowed = bilinear_span(
        end - first,
        narrowed_left,
        narrowed_left + span.crop.0 as f64,
        span.dst.0,
    );
    let Some(narrowed) = narrowed.filter(|n| n.precision == across.precision) else {
        return false;
    };
    (0..span.dst.0).all(|out| {
        let whole = bilinear_tap(span.src_w, left, across.scale, out);
        let moved = bilinear_tap(end - first, narrowed_left, narrowed.scale, out);
        let (Some(whole), Some(moved)) = (whole, moved) else {
            return false;
        };
        let whole = fixed_taps(&whole, across.precision).without_zero_ends();
        let moved = fixed_taps(&moved, across.precision).without_zero_ends();
        whole.start == moved.start + first
            && whole.size == moved.size
            && whole.weights[..whole.size] == moved.weights[..moved.size]
    })
}

/// The resampler's fixed-point form of `taps` at `precision` bits.
fn fixed_taps(taps: &Taps, precision: u32) -> FixedTaps {
    let scale = (1i32 << precision) as f64;
    FixedTaps {
        start: taps.start,
        size: taps.size,
        weights: taps.weights.map(|w| ((w * scale).round() as i16) as i32),
    }
}

/// Writes into `out` the vertical resample of the bytes from `offset` of the `src` rows of `row_bytes` bytes that `taps` names.
fn blend_rows(
    out: &mut [u8],
    src: &[u8],
    row_bytes: usize,
    offset: usize,
    taps: &FixedTaps,
    precision: u32,
) {
    let initial = 1i32 << (precision - 1);
    let row = |i: usize| {
        let at = (taps.start + i) * row_bytes + offset;
        src.get(at..at + out.len())
    };
    let clip = |v: i32| (v >> precision).clamp(0, 255) as u8;
    let [k0, k1, k2] = taps.weights;
    match taps.size {
        1 => {
            let Some(a) = row(0) else { return };
            for (o, &a) in out.iter_mut().zip(a) {
                *o = clip(initial + k0 * a as i32);
            }
        }
        2 => {
            let (Some(a), Some(b)) = (row(0), row(1)) else {
                return;
            };
            for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
                *o = clip(initial + k0 * a as i32 + k1 * b as i32);
            }
        }
        3 => {
            let (Some(a), Some(b), Some(c)) = (row(0), row(1), row(2)) else {
                return;
            };
            for (((o, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
                *o = clip(initial + k0 * a as i32 + k1 * b as i32 + k2 * c as i32);
            }
        }
        _ => out.fill(clip(initial)),
    }
}

/// The resampler, its counters and the buffers one resize uses.
struct Resampler<'a> {
    resizer: &'a mut fast_image_resize::Resizer,
    counters: &'a mut BufferCounters,
    envelope: &'a mut ResizeEnvelope,
    rows: &'a mut ScratchVec<u8>,
    uneven_cores: bool,
}

impl Resampler<'_> {
    /// Resamples the crop of `src_view` that `options` and `span` name, whose first row is `top`, into `rect` of the tight `width` x `height` image `buf`.
    #[allow(clippy::too_many_arguments)]
    fn run(
        self,
        src_view: &fast_image_resize::images::ImageRef<'_>,
        src: &[u8],
        top: usize,
        buf: &mut [u8],
        (width, height): (usize, usize),
        rect: Rect,
        span: ResizeSpan,
        options: &fast_image_resize::ResizeOptions,
    ) -> Result<()> {
        let src_h = src_view.height() as usize;
        let pixel_type = src_view.pixel_type();
        let banded = self.uneven_cores && {
            self.envelope.reserve(span, usize::MAX, options.algorithm)?;
            Self::in_bands(
                self.rows, src, src_h, top, buf, width, rect, span, options, pixel_type,
            )?
        };
        if !banded {
            let mut image = fast_image_resize::images::Image::from_slice_u8(
                width as u32,
                height as u32,
                buf,
                pixel_type,
            )?;
            let mut cropped = fast_image_resize::images::CroppedImageMut::new(
                &mut image,
                rect.left as u32,
                rect.top as u32,
                rect.width as u32,
                rect.height as u32,
            )?;
            self.envelope.reserve(
                span,
                self.resizer.size_of_internal_buffers(),
                options.algorithm,
            )?;
            // ABORT: the resampler's coefficient tables, reserved only when they exceed an earlier bound, and its per-chunk allocations abort if they fail.
            self.resizer.resize(src_view, &mut cropped, options)?;
        }
        self.counters.record_use();
        record_resizer_buffers(self.resizer, self.counters);
        Ok(())
    }

    /// Runs a two-axis bilinear resize with the resampler's arithmetic, a large one in row bands across the thread pool; `Ok(false)` when the resize is not one of those.
    #[allow(clippy::too_many_arguments)]
    fn in_bands(
        rows: &mut ScratchVec<u8>,
        src: &[u8],
        src_h: usize,
        top: usize,
        buf: &mut [u8],
        width: usize,
        rect: Rect,
        span: ResizeSpan,
        options: &fast_image_resize::ResizeOptions,
        pixel_type: fast_image_resize::PixelType,
    ) -> Result<bool> {
        let Some(plan) = BandPlan::new(src, src_h, top, buf.len(), width, rect, span, options)?
        else {
            return Ok(false);
        };
        let Some(region) = buf.get_mut(plan.region.clone()) else {
            return Ok(false);
        };
        let rows = rows.get(super::alloc_len(&[span.dst.1, plan.row_bytes])?)?;
        let threads = rayon::current_num_threads();
        let parallel =
            threads > 1 && span.dst.0.saturating_mul(span.dst.1) >= PARALLEL_RESIZE_PIXELS;
        plan.blend(src, rows, parallel);
        plan.resample_across(
            rows,
            region,
            options,
            pixel_type,
            parallel.then_some(threads),
        )?;
        Ok(true)
    }
}

/// The geometry of one two-axis bilinear resize that runs as a vertical pass into intermediate rows and a horizontal pass out of them.
struct BandPlan {
    /// The resize.
    span: ResizeSpan,
    /// First source row of the crop.
    top: usize,
    /// Rows of the source.
    src_h: usize,
    /// Width in pixels of the image the destination rows belong to.
    width: usize,
    /// First destination column written.
    out_left: usize,
    /// Bytes of the destination rows written.
    region: std::ops::Range<usize>,
    /// First source column held in the intermediate rows.
    first: usize,
    /// Columns held in the intermediate rows.
    columns: usize,
    /// Bytes in one intermediate row.
    row_bytes: usize,
    /// The vertical taps.
    down: TapSpan,
}

impl BandPlan {
    /// The plan of the resize `span` names, or `None` when it is not a two-axis bilinear resize that fits its buffers.
    #[allow(clippy::too_many_arguments)]
    fn new(
        src: &[u8],
        src_h: usize,
        top: usize,
        buf_len: usize,
        width: usize,
        rect: Rect,
        span: ResizeSpan,
        options: &fast_image_resize::ResizeOptions,
    ) -> Result<Option<Self>> {
        use fast_image_resize::{FilterType, ResizeAlg};
        let ResizeSpan {
            src_w,
            left,
            crop: (crop_w, crop_h),
            dst: (out_w, out_h),
            pixel,
        } = span;
        let bilinear = matches!(
            options.algorithm,
            ResizeAlg::Interpolation(FilterType::Bilinear)
        );
        if !bilinear
            || crop_w == out_w
            || crop_h == out_h
            || (out_w, out_h) != (rect.width, rect.height)
            || pixel == 0
        {
            return Ok(None);
        }
        let dst_stride = super::alloc_len(&[width, pixel])?;
        let region = rect.top.saturating_mul(dst_stride)
            ..super::alloc_len(&[rect.top.saturating_add(out_h), dst_stride])?;
        let fits = left.checked_add(crop_w).is_some_and(|end| end <= src_w)
            && top.checked_add(crop_h).is_some_and(|end| end <= src_h)
            && rect.left.checked_add(out_w).is_some_and(|end| end <= width)
            && src.len() >= super::alloc_len(&[src_h, src_w, pixel])?
            && region.end <= buf_len;
        let across = bilinear_span(src_w, left as f64, left as f64 + crop_w as f64, out_w);
        let down = bilinear_span(src_h, top as f64, top as f64 + crop_h as f64, out_h);
        let (Some(across), Some(down)) = (across, down) else {
            return Ok(None);
        };
        if !fits || across.end > src_w || down.end > src_h {
            return Ok(None);
        }
        let held = held_columns(span, &across);
        let narrow = held != (0, src_w) && narrowed_taps_match(span, &across, held);
        let (first, columns) = if narrow {
            (held.0, held.1 - held.0)
        } else {
            (0, src_w)
        };
        Ok(Some(BandPlan {
            span,
            top,
            src_h,
            width,
            out_left: rect.left,
            region,
            first,
            columns,
            row_bytes: super::alloc_len(&[columns, pixel])?,
            down,
        }))
    }

    /// Writes the vertical resample of the held columns of `src` into `rows`, in bands across the thread pool when `parallel` is set.
    fn blend(&self, src: &[u8], rows: &mut [u8], parallel: bool) {
        use rayon::iter::{IndexedParallelIterator, ParallelIterator};
        use rayon::slice::ParallelSliceMut;

        let src_row_bytes = self.span.src_w * self.span.pixel;
        let offset = self.first * self.span.pixel;
        let band = RESIZE_BAND_PIXELS.div_ceil(self.columns.max(1)).max(1);
        let blend = |(index, out): (usize, &mut [u8])| {
            for (line, y) in out.chunks_mut(self.row_bytes).zip(index * band..) {
                if let Some(taps) = bilinear_tap(self.src_h, self.top as f64, self.down.scale, y) {
                    let taps = fixed_taps(&taps, self.down.precision);
                    blend_rows(line, src, src_row_bytes, offset, &taps, self.down.precision);
                }
            }
        };
        if parallel {
            rows.par_chunks_mut(band * self.row_bytes)
                .enumerate()
                .for_each(blend);
        } else {
            rows.chunks_mut(band * self.row_bytes)
                .enumerate()
                .for_each(blend);
        }
    }

    /// Resamples `rows` across into `region`: in row groups across a pool of `threads` threads, or in one call when `threads` is `None`.
    fn resample_across(
        &self,
        rows: &[u8],
        region: &mut [u8],
        options: &fast_image_resize::ResizeOptions,
        pixel_type: fast_image_resize::PixelType,
        threads: Option<usize>,
    ) -> Result<()> {
        use rayon::iter::{IndexedParallelIterator, ParallelIterator};
        use rayon::slice::{ParallelSlice, ParallelSliceMut};

        let ResizeSpan {
            left,
            crop: (crop_w, _),
            dst: (out_w, out_h),
            pixel,
            ..
        } = self.span;
        let dst_stride = self.width * pixel;
        let resample = |resizer: &mut fast_image_resize::Resizer,
                        (from, to): (&[u8], &mut [u8])| {
            let lines = (from.len() / self.row_bytes) as u32;
            let from = fast_image_resize::images::ImageRef::new(
                self.columns as u32,
                lines,
                from,
                pixel_type,
            )?;
            let mut image = fast_image_resize::images::Image::from_slice_u8(
                self.width as u32,
                lines,
                to,
                pixel_type,
            )?;
            let mut cropped = fast_image_resize::images::CroppedImageMut::new(
                &mut image,
                self.out_left as u32,
                0,
                out_w as u32,
                lines,
            )?;
            let across = options.crop((left - self.first) as f64, 0.0, crop_w as f64, lines as f64);
            // ABORT: the resampler's coefficient tables, reserved only when they exceed an earlier bound, and its per-chunk allocations abort if they fail.
            resizer.resize(&from, &mut cropped, &across)?;
            Ok::<(), Error>(())
        };
        let Some(threads) = threads else {
            return resample(&mut fast_image_resize::Resizer::new(), (rows, region));
        };
        let band = out_h
            .div_ceil(RESIZE_ROW_GROUPS)
            .next_multiple_of(threads * 4);
        rows.par_chunks(band * self.row_bytes)
            .zip(region.par_chunks_mut(band * dst_stride))
            .try_for_each_init(fast_image_resize::Resizer::new, resample)
    }
}

impl CPUProcessor {
    /// Flip and rotate the tight `src_map` into `dst_map`, whose rows are
    /// `dst_stride` bytes apart. Bytes past each row's `dst_w * dst_c` are not
    /// written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flip_rotate_ndarray_pf(
        src_map: &[u8],
        dst_map: &mut [u8],
        dst_w: usize,
        dst_h: usize,
        dst_c: usize,
        dst_stride: usize,
        rotation: Rotation,
        flip: Flip,
    ) -> Result<(), crate::Error> {
        use ndarray::ShapeBuilder;
        if dst_stride < dst_w * dst_c {
            return Err(Error::InvalidShape(format!(
                "flip/rotate: a {dst_stride}-byte row stride is shorter than a {dst_w}-pixel row of {dst_c} bytes per pixel"
            )));
        }
        ArrayViewMut3::from_shape(
            (dst_h, dst_w, dst_c).strides((dst_stride, dst_c, 1)),
            &mut *dst_map,
        )?;
        let (src_h, src_w) = match rotation {
            Rotation::None | Rotation::Rotate180 => (dst_h, dst_w),
            Rotation::Clockwise90 | Rotation::CounterClockwise90 => (dst_w, dst_h),
        };
        ArrayView3::from_shape((src_h, src_w, dst_c), src_map)?;
        if dst_h == 0 || dst_w == 0 || dst_c == 0 {
            return Ok(());
        }

        let mut walk = PixelWalk {
            origin: 0,
            row_step: src_w as isize,
            col_step: 1,
            rows: src_h,
            cols: src_w,
        };
        match flip {
            Flip::None => {}
            Flip::Vertical => walk.invert_rows(),
            Flip::Horizontal => walk.invert_cols(),
        }
        match rotation {
            Rotation::None => {}
            Rotation::Clockwise90 => {
                walk.transpose();
                walk.invert_cols();
            }
            Rotation::Rotate180 => {
                walk.invert_rows();
                walk.invert_cols();
            }
            Rotation::CounterClockwise90 => {
                walk.transpose();
                walk.invert_rows();
            }
        }

        match dst_c {
            4 => walk.copy::<4>(src_map, dst_map, dst_stride),
            3 => walk.copy::<3>(src_map, dst_map, dst_stride),
            2 => walk.copy::<2>(src_map, dst_map, dst_stride),
            1 => walk.copy::<1>(src_map, dst_map, dst_stride),
            _ => walk.copy_any(src_map, dst_map, dst_stride, dst_c),
        }

        Ok(())
    }

    /// How many extra source pixels the configured resize filter can read
    /// beyond each edge of the crop rect along one axis, when `src_extent`
    /// cropped source pixels are resampled to `dst_extent` destination pixels.
    ///
    /// With `scale = src_extent / dst_extent` the kernel radius is
    /// `support * max(scale, 1)` for `Convolution` (adaptive kernel size) and
    /// `support` for `Interpolation` (fixed kernel), and the window for the
    /// first/last output pixel reaches `ceil(radius - scale / 2)` pixels
    /// outside an integer-aligned crop edge. The filter supports are `Box` 0.5,
    /// `Bilinear`/`Hamming` 1, `CatmullRom`/`Mitchell` 2, `Gaussian`/`Lanczos3`
    /// 3, read from `self.options.algorithm`.
    ///
    /// The result is never zero (see `HALO_SLACK`).
    ///
    /// Returns `None` when the reach is not modelled (`SuperSampling`, or an
    /// unknown filter or algorithm).
    pub(super) fn filter_halo(&self, src_extent: usize, dst_extent: usize) -> Option<usize> {
        use fast_image_resize::ResizeAlg;

        /// One spare pixel added to every modelled reach; the halo is never zero.
        const HALO_SLACK: usize = 1;

        let (support, adaptive_kernel) = match self.options.algorithm {
            // Nearest samples one source pixel per output pixel: zero reach.
            ResizeAlg::Nearest => (0.0, false),
            ResizeAlg::Convolution(f) => (filter_support(f)?, true),
            ResizeAlg::Interpolation(f) => (filter_support(f)?, false),
            _ => return None,
        };
        if src_extent == 0 || dst_extent == 0 {
            return Some(HALO_SLACK);
        }

        let scale = src_extent as f64 / dst_extent as f64;
        let radius = support * if adaptive_kernel { scale.max(1.0) } else { 1.0 };
        let reach = (radius - scale / 2.0).ceil();
        if !reach.is_finite() {
            return None;
        }
        Some(reach.max(0.0) as usize + HALO_SLACK)
    }

    /// Resize/flip/rotate with explicit PixelFormat (used by convert_u8).
    pub(super) fn resize_flip_rotate_pf(
        &mut self,
        src: &Tensor<u8>,
        dst: &mut Tensor<u8>,
        fmt: PixelFormat,
        rotation: Rotation,
        flip: Flip,
        crop: ResolvedCrop,
    ) -> Result<()> {
        let src_w = src.width().unwrap();
        let src_h = src.height().unwrap();
        let dst_w = dst.width().unwrap();
        let dst_h = dst.height().unwrap();
        let channels = fmt.channels();
        let _timer = FunctionTimer::new(format!(
            "ImageProcessor::resize_flip_rotate {}x{} to {}x{} {}",
            src_w, src_h, dst_w, dst_h, fmt,
        ));

        let src_type = match channels {
            1 => fast_image_resize::PixelType::U8,
            3 => fast_image_resize::PixelType::U8x3,
            4 => fast_image_resize::PixelType::U8x4,
            _ => {
                return Err(Error::NotImplemented(
                    "Unsupported source image format".to_string(),
                ));
            }
        };

        let actual_src_stride = tensor_row_stride(src);
        let tight_stride = src_w * channels;
        // A source with a stride larger than the tight row is copied
        // row-by-row into a tight scratch. The source is mapped read-only.
        let src_map = src.map_read()?;
        let src_for_proc: &[u8] = if actual_src_stride != tight_stride {
            let tight = self
                .resize_destride_scratch
                .get(super::alloc_len(&[src_h, tight_stride])?)?;
            let src_slice = src_map.as_slice();
            for row in 0..src_h {
                let src_row =
                    &src_slice[row * actual_src_stride..row * actual_src_stride + tight_stride];
                tight[row * tight_stride..(row + 1) * tight_stride].copy_from_slice(src_row);
            }
            tight
        } else {
            src_map.as_slice()
        };
        // Pixels outside a placement with no fill colour are kept: a partial-write map.
        let keeps_outside = crop.dst_color.is_none() && !Self::covers(crop.dst_rect, dst_w, dst_h);
        let mut dst_map = if keeps_outside {
            dst.map_for_partial_write()?
        } else {
            dst.map_for_write()?
        };

        // known-issue: https://github.com/EdgeFirstAI/hal/issues/338
        // FIXME: fast_image_resize does not clamp its filter kernel at crop
        // boundaries; taps can sample 1-2 pixels beyond the crop rect.
        let options = if let Some(crop) = crop.src_rect {
            self.options.crop(
                crop.left as f64,
                crop.top as f64,
                crop.width as f64,
                crop.height as f64,
            )
        } else {
            self.options
        };

        let mut dst_rect = crop.dst_rect.unwrap_or(Rect {
            left: 0,
            top: 0,
            width: dst_w,
            height: dst_h,
        });

        // adjust crop box for rotation/flip
        Self::adjust_dest_rect_for_rotate_flip_dims(&mut dst_rect, dst_w, dst_h, rotation, flip);

        let dst_rs = tensor_row_stride(dst);
        let span = ResizeSpan {
            src_w,
            left: crop.src_rect.map_or(0, |r| r.left),
            crop: crop
                .src_rect
                .map_or((src_w, src_h), |r| (r.width, r.height)),
            dst: (dst_rect.width, dst_rect.height),
            pixel: channels,
        };

        let src_top = crop.src_rect.map_or(0, |r| r.top);
        let needs_resize = src_w != dst_w
            || src_h != dst_h
            || !Self::covers(crop.src_rect, src_w, src_h)
            || !Self::covers(crop.dst_rect, dst_w, dst_h);

        if needs_resize {
            // A read-only `ImageRef` over the source.
            let src_view = fast_image_resize::images::ImageRef::new(
                src_w as u32,
                src_h as u32,
                src_for_proc,
                src_type,
            )?;

            match (rotation, flip) {
                (Rotation::None, Flip::None) => {
                    let tight_dst_stride = dst_w * channels;
                    // A padded destination (a pitch-aligned DMA tensor, a narrow `view()`) resizes through a tight scratch.
                    if dst_rs != tight_dst_stride {
                        Self::resize_into_padded_dst(
                            Resampler {
                                resizer: &mut self.resizer,
                                counters: &mut self.resizer_counters,
                                envelope: &mut self.resizer_envelope,
                                rows: &mut self.resize_rows,
                                uneven_cores: self.uneven_cores,
                            },
                            &mut self.resize_dst_destride_scratch,
                            &src_view,
                            (src_for_proc, src_top),
                            &mut dst_map,
                            (dst_w, dst_h, dst_rs, channels),
                            (dst_rect, span),
                            &options,
                            keeps_outside,
                        )?;
                    } else {
                        Resampler {
                            resizer: &mut self.resizer,
                            counters: &mut self.resizer_counters,
                            envelope: &mut self.resizer_envelope,
                            rows: &mut self.resize_rows,
                            uneven_cores: self.uneven_cores,
                        }
                        .run(
                            &src_view,
                            src_for_proc,
                            src_top,
                            &mut dst_map,
                            (dst_w, dst_h),
                            dst_rect,
                            span,
                            &options,
                        )?;
                    }
                }
                (Rotation::Clockwise90, _) | (Rotation::CounterClockwise90, _) => {
                    let tmp = Self::flip_rotate_buffer(
                        &mut self.flip_rotate_scratch,
                        (dst_h, dst_w, channels),
                        dst_rect,
                    )?;
                    Resampler {
                        resizer: &mut self.resizer,
                        counters: &mut self.resizer_counters,
                        envelope: &mut self.resizer_envelope,
                        rows: &mut self.resize_rows,
                        uneven_cores: self.uneven_cores,
                    }
                    .run(
                        &src_view,
                        src_for_proc,
                        src_top,
                        tmp,
                        (dst_h, dst_w),
                        dst_rect,
                        span,
                        &options,
                    )?;
                    Self::flip_rotate_ndarray_pf(
                        tmp,
                        &mut dst_map,
                        dst_w,
                        dst_h,
                        channels,
                        dst_rs,
                        rotation,
                        flip,
                    )?;
                }
                (Rotation::None, _) | (Rotation::Rotate180, _) => {
                    let tmp = Self::flip_rotate_buffer(
                        &mut self.flip_rotate_scratch,
                        (dst_w, dst_h, channels),
                        dst_rect,
                    )?;
                    Resampler {
                        resizer: &mut self.resizer,
                        counters: &mut self.resizer_counters,
                        envelope: &mut self.resizer_envelope,
                        rows: &mut self.resize_rows,
                        uneven_cores: self.uneven_cores,
                    }
                    .run(
                        &src_view,
                        src_for_proc,
                        src_top,
                        tmp,
                        (dst_w, dst_h),
                        dst_rect,
                        span,
                        &options,
                    )?;
                    Self::flip_rotate_ndarray_pf(
                        tmp,
                        &mut dst_map,
                        dst_w,
                        dst_h,
                        channels,
                        dst_rs,
                        rotation,
                        flip,
                    )?;
                }
            }
        } else {
            Self::flip_rotate_ndarray_pf(
                src_for_proc,
                &mut dst_map,
                dst_w,
                dst_h,
                channels,
                dst_rs,
                rotation,
                flip,
            )?;
        }
        Ok(())
    }

    /// Whether `rect` is absent or spans the whole `w`×`h` image.
    fn covers(rect: Option<Rect>, w: usize, h: usize) -> bool {
        rect.is_none_or(|r| r.left == 0 && r.top == 0 && r.width == w && r.height == h)
    }

    /// Resize into the `dst_rect` of a padded destination through a tight
    /// scratch, then copy it back at the real stride. `keep_outside` seeds the
    /// scratch from `dst` so pixels outside `dst_rect` survive; otherwise the
    /// scratch starts zeroed.
    #[allow(clippy::too_many_arguments)]
    fn resize_into_padded_dst(
        resampler: Resampler<'_>,
        scratch: &mut ScratchVec<u8>,
        src_view: &fast_image_resize::images::ImageRef<'_>,
        (src, src_top): (&[u8], usize),
        dst_map: &mut [u8],
        (dst_w, dst_h, dst_rs, channels): (usize, usize, usize, usize),
        (dst_rect, span): (Rect, ResizeSpan),
        options: &fast_image_resize::ResizeOptions,
        keep_outside: bool,
    ) -> Result<()> {
        let tight = dst_w * channels;
        let scratch = scratch.get(super::alloc_len(&[dst_h, tight])?)?;
        if keep_outside {
            for row in 0..dst_h {
                scratch[row * tight..(row + 1) * tight]
                    .copy_from_slice(&dst_map[row * dst_rs..row * dst_rs + tight]);
            }
        } else {
            scratch.fill(0);
        }
        resampler.run(
            src_view,
            src,
            src_top,
            scratch,
            (dst_w, dst_h),
            dst_rect,
            span,
            options,
        )?;
        for row in 0..dst_h {
            dst_map[row * dst_rs..row * dst_rs + tight]
                .copy_from_slice(&scratch[row * tight..(row + 1) * tight]);
        }
        Ok(())
    }

    /// The `width` x `height` image of `channels`-byte pixels a rotated or
    /// flipped resize writes `rect` of, over `scratch`, with every byte
    /// outside `rect` zero.
    fn flip_rotate_buffer(
        scratch: &mut ScratchVec<u8>,
        (width, height, channels): (usize, usize, usize),
        rect: Rect,
    ) -> Result<&mut [u8]> {
        let row = super::alloc_len(&[width, channels])?;
        let buf = scratch.get(super::alloc_len(&[height, row])?)?;
        if row == 0 {
            return Ok(buf);
        }
        let left = rect.left.min(width) * channels;
        let right = rect.left.saturating_add(rect.width).min(width) * channels;
        let top = rect.top.min(height);
        let bottom = rect.top.saturating_add(rect.height).min(height);
        for (y, r) in buf.chunks_exact_mut(row).enumerate() {
            if y < top || y >= bottom {
                r.fill(0);
            } else {
                r[..left].fill(0);
                r[right..].fill(0);
            }
        }
        Ok(buf)
    }

    fn adjust_dest_rect_for_rotate_flip_dims(
        crop: &mut Rect,
        dst_w: usize,
        dst_h: usize,
        rot: Rotation,
        flip: Flip,
    ) {
        match rot {
            Rotation::None => {}
            Rotation::Clockwise90 => {
                *crop = Rect {
                    left: crop.top,
                    top: dst_w - crop.left - crop.width,
                    width: crop.height,
                    height: crop.width,
                }
            }
            Rotation::Rotate180 => {
                *crop = Rect {
                    left: dst_w - crop.left - crop.width,
                    top: dst_h - crop.top - crop.height,
                    width: crop.width,
                    height: crop.height,
                }
            }
            Rotation::CounterClockwise90 => {
                *crop = Rect {
                    left: dst_h - crop.top - crop.height,
                    top: crop.left,
                    width: crop.height,
                    height: crop.width,
                }
            }
        }

        // The rect is now in the frame of the image before rotation.
        let (frame_w, frame_h) = match rot {
            Rotation::Clockwise90 | Rotation::CounterClockwise90 => (dst_h, dst_w),
            Rotation::None | Rotation::Rotate180 => (dst_w, dst_h),
        };
        match flip {
            Flip::None => {}
            Flip::Vertical => crop.top = frame_h - crop.top - crop.height,
            Flip::Horizontal => crop.left = frame_w - crop.left - crop.width,
        }
    }

    /// Fill the letterbox border of one image surface with `pix`. Rows advance
    /// by `dst_stride`, and each row is clipped to its own `dst_width * N`
    /// pixel bytes.
    pub(super) fn fill_image_outside_crop_<const N: usize>(
        (dst, dst_width, dst_height, dst_stride): (&mut [u8], usize, usize, usize),
        pix: [u8; N],
        crop: Rect,
    ) -> Result<()> {
        use rayon::{iter::ParallelIterator, prelude::ParallelSliceMut};

        let row_bytes = dst_width * N;
        super::guard_plane(
            dst.len(),
            dst_stride,
            dst_height,
            row_bytes,
            "letterbox fill",
        )?;

        let left = crop.left.min(dst_width);
        let right = (crop.left + crop.width).min(dst_width);
        let bottom = crop.top + crop.height;

        dst.par_chunks_mut(dst_stride)
            .take(dst_height)
            .enumerate()
            .for_each(|(y, row)| {
                let px = row[..row_bytes].as_chunks_mut::<N>().0;
                let border = if y < crop.top || y >= bottom {
                    // Whole row is above/below the content.
                    &mut px[..]
                } else {
                    for p in &mut px[..left] {
                        *p = pix;
                    }
                    &mut px[right..]
                };
                for p in border {
                    *p = pix;
                }
            });

        Ok(())
    }

    /// Planar variant: each of the `N` planes is `dst_height` rows of
    /// `dst_stride` bytes, and gets the border of its own channel value.
    pub(super) fn fill_image_outside_crop_planar<const N: usize>(
        (dst, dst_width, dst_height, dst_stride): (&mut [u8], usize, usize, usize),
        pix: [u8; N],
        crop: Rect,
    ) -> Result<()> {
        use rayon::{iter::ParallelIterator, prelude::ParallelSliceMut};

        let plane = dst_stride.checked_mul(dst_height).ok_or_else(|| {
            Error::InvalidShape(format!(
                "planar fill plane size overflow (stride={dst_stride}, h={dst_height})"
            ))
        })?;
        // Requires all `N` planes up front.
        let need = plane.saturating_mul(N);
        if dst.len() < need {
            return Err(Error::InvalidShape(format!(
                "planar fill dst {} bytes < {N} planes of {plane} (stride={dst_stride}, \
                 h={dst_height})",
                dst.len()
            )));
        }

        dst.par_chunks_exact_mut(plane)
            .zip(pix)
            .try_for_each(|(s, p)| {
                Self::fill_image_outside_crop_::<1>(
                    (s, dst_width, dst_height, dst_stride),
                    [p],
                    crop,
                )
            })
    }

    /// Fills the border of a semi-planar YUV surface whose chroma plane has
    /// one row per `luma_rows_per_chroma_row` luma rows and one UV pair per
    /// two luma columns. The chroma pairs covering any part of `crop` are kept.
    pub(super) fn fill_image_outside_crop_yuv_semiplanar(
        (dst, dst_width, dst_height, dst_stride): (&mut [u8], usize, usize, usize),
        y: u8,
        uv: [u8; 2],
        crop: Rect,
        luma_rows_per_chroma_row: usize,
    ) -> Result<()> {
        // Checks that the buffer holds the luma plane before splitting.
        let luma = dst_stride.checked_mul(dst_height).ok_or_else(|| {
            Error::InvalidShape(format!(
                "semiplanar fill luma size overflow (stride={dst_stride}, h={dst_height})"
            ))
        })?;
        if dst.len() < luma {
            return Err(Error::InvalidShape(format!(
                "semiplanar fill dst {} bytes < luma plane {luma} (stride={dst_stride}, \
                 h={dst_height})",
                dst.len()
            )));
        }
        let (y_plane, uv_plane) = dst.split_at_mut(luma);
        Self::fill_image_outside_crop_yuv_planes(
            (y_plane, dst_stride),
            (uv_plane, dst_stride),
            (dst_width, dst_height),
            y,
            uv,
            crop,
            luma_rows_per_chroma_row,
        )
    }

    /// As [`Self::fill_image_outside_crop_yuv_semiplanar`] with the luma and
    /// chroma planes given separately as `(bytes, stride)`.
    pub(super) fn fill_image_outside_crop_yuv_planes(
        (luma, luma_stride): (&mut [u8], usize),
        (chroma, chroma_stride): (&mut [u8], usize),
        (dst_width, dst_height): (usize, usize),
        y: u8,
        uv: [u8; 2],
        crop: Rect,
        luma_rows_per_chroma_row: usize,
    ) -> Result<()> {
        Self::fill_image_outside_crop_::<1>((luma, dst_width, dst_height, luma_stride), [y], crop)?;
        let rows = luma_rows_per_chroma_row;
        let top = crop.top / rows;
        let left = crop.left / 2;
        let chroma_crop = Rect {
            left,
            top,
            width: (crop.left + crop.width).div_ceil(2) - left,
            height: (crop.top + crop.height).div_ceil(rows) - top,
        };
        Self::fill_image_outside_crop_::<2>(
            (
                chroma,
                dst_width / 2,
                dst_height.div_ceil(rows),
                chroma_stride,
            ),
            uv,
            chroma_crop,
        )
    }
}
