// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Flip, FunctionTimer, Rect, ResolvedCrop, Result, Rotation};
use edgefirst_tensor::{PixelFormat, Tensor, TensorMapTrait, TensorTrait};
use ndarray::{ArrayView3, ArrayViewMut3, Axis};
use rayon::iter::IndexedParallelIterator;

use super::{tensor_row_stride, CPUProcessor};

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
        use fast_image_resize::{FilterType, ResizeAlg};

        /// One spare pixel added to every modelled reach; the halo is never zero.
        const HALO_SLACK: usize = 1;

        fn support(filter: FilterType) -> Option<f64> {
            Some(match filter {
                FilterType::Box => 0.5,
                FilterType::Bilinear | FilterType::Hamming => 1.0,
                FilterType::CatmullRom | FilterType::Mitchell => 2.0,
                FilterType::Gaussian | FilterType::Lanczos3 => 3.0,
                FilterType::Custom(f) => f.support(),
                _ => return None,
            })
        }

        let (support, adaptive_kernel) = match self.options.algorithm {
            // Nearest samples one source pixel per output pixel: zero reach.
            ResizeAlg::Nearest => (0.0, false),
            ResizeAlg::Convolution(f) => (support(f)?, true),
            ResizeAlg::Interpolation(f) => (support(f)?, false),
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
        // `destrided` records whether the scratch was populated this call.
        let destrided = actual_src_stride != tight_stride;
        if destrided {
            let need = src_h * tight_stride;
            // Only grown.
            if self.resize_destride_scratch.len() < need {
                self.resize_destride_scratch.resize(need, 0u8);
            }
            let src_slice = src_map.as_slice();
            for row in 0..src_h {
                let src_row =
                    &src_slice[row * actual_src_stride..row * actual_src_stride + tight_stride];
                self.resize_destride_scratch[row * tight_stride..(row + 1) * tight_stride]
                    .copy_from_slice(src_row);
            }
        }
        let src_for_proc: &[u8] = if destrided {
            &self.resize_destride_scratch[..src_h * tight_stride]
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
                            &mut self.resizer,
                            &mut self.resize_dst_destride_scratch,
                            &src_view,
                            &mut dst_map,
                            (dst_w, dst_h, dst_rs, channels),
                            dst_rect,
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

                        self.resizer.resize(&src_view, &mut dst_view, &options)?;
                    }
                }
                (Rotation::Clockwise90, _) | (Rotation::CounterClockwise90, _) => {
                    let mut tmp = vec![0; dst_w * dst_h * channels];
                    let mut tmp_view = fast_image_resize::images::Image::from_slice_u8(
                        dst_h as u32,
                        dst_w as u32,
                        &mut tmp,
                        src_type,
                    )?;

                    let mut tmp_view = fast_image_resize::images::CroppedImageMut::new(
                        &mut tmp_view,
                        dst_rect.left as u32,
                        dst_rect.top as u32,
                        dst_rect.width as u32,
                        dst_rect.height as u32,
                    )?;

                    self.resizer.resize(&src_view, &mut tmp_view, &options)?;
                    Self::flip_rotate_ndarray_pf(
                        &tmp,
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
                    let mut tmp = vec![0; dst_w * dst_h * channels];
                    let mut tmp_view = fast_image_resize::images::Image::from_slice_u8(
                        dst_w as u32,
                        dst_h as u32,
                        &mut tmp,
                        src_type,
                    )?;

                    let mut tmp_view = fast_image_resize::images::CroppedImageMut::new(
                        &mut tmp_view,
                        dst_rect.left as u32,
                        dst_rect.top as u32,
                        dst_rect.width as u32,
                        dst_rect.height as u32,
                    )?;

                    self.resizer.resize(&src_view, &mut tmp_view, &options)?;
                    Self::flip_rotate_ndarray_pf(
                        &tmp,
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
        resizer: &mut fast_image_resize::Resizer,
        scratch: &mut Vec<u8>,
        src_view: &fast_image_resize::images::ImageRef<'_>,
        dst_map: &mut [u8],
        (dst_w, dst_h, dst_rs, channels): (usize, usize, usize, usize),
        dst_rect: Rect,
        options: &fast_image_resize::ResizeOptions,
        keep_outside: bool,
    ) -> Result<()> {
        let tight = dst_w * channels;
        scratch.clear();
        scratch.resize(dst_h * tight, 0u8);
        if keep_outside {
            for row in 0..dst_h {
                scratch[row * tight..(row + 1) * tight]
                    .copy_from_slice(&dst_map[row * dst_rs..row * dst_rs + tight]);
            }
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
        resizer.resize(src_view, &mut cropped, options)?;
        for row in 0..dst_h {
            dst_map[row * dst_rs..row * dst_rs + tight]
                .copy_from_slice(&scratch[row * tight..(row + 1) * tight]);
        }
        Ok(())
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
