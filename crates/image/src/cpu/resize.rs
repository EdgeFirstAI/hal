// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Flip, FunctionTimer, Rect, ResolvedCrop, Result, Rotation};
use edgefirst_tensor::{PixelFormat, Tensor, TensorMapTrait, TensorTrait};
use ndarray::{ArrayView3, ArrayViewMut3, Axis};
use rayon::iter::IndexedParallelIterator;

use super::{tensor_row_stride, CPUProcessor};
use edgefirst_tensor::scratch::{BufferCounters, ScratchVec};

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

/// The bytes of intermediate buffer the resampler retains, as last recorded.
fn held_buffers(counters: &BufferCounters) -> usize {
    counters.stats("").bytes
}

/// Records the resampler's retained buffers in `counters` when they changed.
fn record_resizer_buffers(resizer: &fast_image_resize::Resizer, counters: &mut BufferCounters) {
    let held = resizer.size_of_internal_buffers();
    if held != counters.stats("").bytes {
        counters.record_allocation(held);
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
        let mut dst_view = ArrayViewMut3::from_shape(
            (dst_h, dst_w, dst_c).strides((dst_stride, dst_c, 1)),
            dst_map,
        )?;
        let mut src_view = match rotation {
            Rotation::None | Rotation::Rotate180 => {
                ArrayView3::from_shape((dst_h, dst_w, dst_c), src_map)?
            }
            Rotation::Clockwise90 | Rotation::CounterClockwise90 => {
                ArrayView3::from_shape((dst_w, dst_h, dst_c), src_map)?
            }
        };

        match flip {
            Flip::None => {}
            Flip::Vertical => {
                src_view.invert_axis(Axis(0));
            }
            Flip::Horizontal => {
                src_view.invert_axis(Axis(1));
            }
        }

        match rotation {
            Rotation::None => {}
            Rotation::Clockwise90 => {
                src_view.swap_axes(0, 1);
                src_view.invert_axis(Axis(1));
            }
            Rotation::Rotate180 => {
                src_view.invert_axis(Axis(0));
                src_view.invert_axis(Axis(1));
            }
            Rotation::CounterClockwise90 => {
                src_view.swap_axes(0, 1);
                src_view.invert_axis(Axis(0));
            }
        }

        dst_view.assign(&src_view);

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
                            (
                                &mut self.resizer,
                                &mut self.resizer_counters,
                                &mut self.resizer_envelope,
                            ),
                            &mut self.resize_dst_destride_scratch,
                            &src_view,
                            &mut dst_map,
                            (dst_w, dst_h, dst_rs, channels),
                            (dst_rect, span),
                            &options,
                            keeps_outside,
                        )?;
                    } else {
                        let mut dst_view = fast_image_resize::images::Image::from_slice_u8(
                            dst_w as u32,
                            dst_h as u32,
                            &mut dst_map,
                            src_type,
                        )?;

                        let mut dst_view = fast_image_resize::images::CroppedImageMut::new(
                            &mut dst_view,
                            dst_rect.left as u32,
                            dst_rect.top as u32,
                            dst_rect.width as u32,
                            dst_rect.height as u32,
                        )?;

                        self.resizer_envelope.reserve(
                            span,
                            held_buffers(&self.resizer_counters),
                            self.options.algorithm,
                        )?;
                        self.resizer_counters.record_use();
                        // ABORT: the resampler's coefficient tables, reserved only when they exceed an earlier bound, and its per-chunk allocations abort if they fail.
                        self.resizer.resize(&src_view, &mut dst_view, &options)?;
                        record_resizer_buffers(&self.resizer, &mut self.resizer_counters);
                    }
                }
                (Rotation::Clockwise90, _) | (Rotation::CounterClockwise90, _) => {
                    let tmp = Self::flip_rotate_buffer(
                        &mut self.flip_rotate_scratch,
                        (dst_h, dst_w, channels),
                        dst_rect,
                    )?;
                    let mut tmp_view = fast_image_resize::images::Image::from_slice_u8(
                        dst_h as u32,
                        dst_w as u32,
                        tmp,
                        src_type,
                    )?;

                    let mut tmp_view = fast_image_resize::images::CroppedImageMut::new(
                        &mut tmp_view,
                        dst_rect.left as u32,
                        dst_rect.top as u32,
                        dst_rect.width as u32,
                        dst_rect.height as u32,
                    )?;

                    self.resizer_envelope.reserve(
                        span,
                        held_buffers(&self.resizer_counters),
                        self.options.algorithm,
                    )?;
                    self.resizer_counters.record_use();
                    // ABORT: the resampler's coefficient tables, reserved only when they exceed an earlier bound, and its per-chunk allocations abort if they fail.
                    self.resizer.resize(&src_view, &mut tmp_view, &options)?;
                    record_resizer_buffers(&self.resizer, &mut self.resizer_counters);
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
                    let mut tmp_view = fast_image_resize::images::Image::from_slice_u8(
                        dst_w as u32,
                        dst_h as u32,
                        tmp,
                        src_type,
                    )?;

                    let mut tmp_view = fast_image_resize::images::CroppedImageMut::new(
                        &mut tmp_view,
                        dst_rect.left as u32,
                        dst_rect.top as u32,
                        dst_rect.width as u32,
                        dst_rect.height as u32,
                    )?;

                    self.resizer_envelope.reserve(
                        span,
                        held_buffers(&self.resizer_counters),
                        self.options.algorithm,
                    )?;
                    self.resizer_counters.record_use();
                    // ABORT: the resampler's coefficient tables, reserved only when they exceed an earlier bound, and its per-chunk allocations abort if they fail.
                    self.resizer.resize(&src_view, &mut tmp_view, &options)?;
                    record_resizer_buffers(&self.resizer, &mut self.resizer_counters);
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
        (resizer, counters, envelope): (
            &mut fast_image_resize::Resizer,
            &mut BufferCounters,
            &mut ResizeEnvelope,
        ),
        scratch: &mut ScratchVec<u8>,
        src_view: &fast_image_resize::images::ImageRef<'_>,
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
        let mut image = fast_image_resize::images::Image::from_slice_u8(
            dst_w as u32,
            dst_h as u32,
            scratch,
            src_view.pixel_type(),
        )?;
        let mut cropped = fast_image_resize::images::CroppedImageMut::new(
            &mut image,
            dst_rect.left as u32,
            dst_rect.top as u32,
            dst_rect.width as u32,
            dst_rect.height as u32,
        )?;
        envelope.reserve(span, held_buffers(counters), options.algorithm)?;
        counters.record_use();
        // ABORT: the resampler's coefficient tables, reserved only when they exceed an earlier bound, and its per-chunk allocations abort if they fail.
        resizer.resize(src_view, &mut cropped, options)?;
        record_resizer_buffers(resizer, counters);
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
