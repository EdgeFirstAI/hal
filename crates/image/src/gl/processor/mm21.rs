// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use edgefirst_tensor::{
    PixelFormat, Tensor, TensorMapTrait, TensorMemory, TensorTrait, TileLayout,
};

use super::super::cache::BufferImportKey;
use super::super::platform::{GlPlatform, Platform};
use super::super::resources::UploadSource;
use super::super::shaders::check_gl_error;
use super::super::RegionOfInterest;
use super::{
    nv_colorimetry, rejects_unaligned_import_offset, GLProcessorST, NvConvertPath, NvSampleRect,
    NvSampling, PlatformHandle, DMA_IMPORT_OFFSET_ALIGN,
};
use crate::{Error, Flip};

/// Bytes in one MM21 luma tile.
const LUMA_TILE_BYTES: usize = TileLayout::MM21.luma_bytes();
/// Bytes in one MM21 chroma tile.
const CHROMA_TILE_BYTES: usize = LUMA_TILE_BYTES / 2;

/// How the two planes of an MM21 image are held as R8 textures: each
/// texture row holds `1 << group` tiles, in raster order. Both planes hold
/// the same number of tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Mm21Layout {
    /// Tiles across one image row.
    pub(crate) tile_cols: usize,
    /// Tiles in one plane.
    pub(crate) tiles: usize,
    /// log2 of the tiles per texture row.
    pub(crate) group: u32,
}

impl Mm21Layout {
    /// The layout of an MM21 image `height` rows tall with a `row_stride`-byte
    /// row stride, grouping the fewest tiles per texture row that divide the
    /// plane's tiles and keep both texture dimensions within
    /// `max_texture_size`.
    ///
    /// # Errors
    ///
    /// [`Error::NotSupported`] if the stride is not a whole number of tiles or
    /// no grouping fits.
    pub(crate) fn new(
        height: usize,
        row_stride: usize,
        max_texture_size: usize,
    ) -> Result<Self, Error> {
        if row_stride == 0 || !row_stride.is_multiple_of(TileLayout::MM21.width) {
            return Err(Error::NotSupported(format!(
                "MM21 row stride {row_stride} is not a whole number of tiles"
            )));
        }
        let tile_cols = row_stride / TileLayout::MM21.width;
        let (luma_rows, _) = PixelFormat::Mm21
            .tile_padded_rows(height)
            .ok_or(Error::NotAnImage)?;
        let tiles = tile_cols * (luma_rows / TileLayout::MM21.luma_height);
        if tiles == 0 {
            return Err(Error::NotSupported(format!(
                "an MM21 image {height} rows tall has no tiles"
            )));
        }
        (0..=tiles.trailing_zeros())
            .map(|group| Self {
                tile_cols,
                tiles,
                group,
            })
            .take_while(|l| l.luma_dims().0 <= max_texture_size)
            .find(|l| l.luma_dims().1 <= max_texture_size)
            .ok_or_else(|| {
                Error::NotSupported(format!(
                    "an MM21 image of {tiles} tiles does not fit a \
                     {max_texture_size}-texel texture"
                ))
            })
    }

    /// Texel width and height of the luma texture.
    pub(crate) fn luma_dims(&self) -> (usize, usize) {
        (LUMA_TILE_BYTES << self.group, self.tiles >> self.group)
    }

    /// Texel width and height of the chroma texture.
    pub(crate) fn chroma_dims(&self) -> (usize, usize) {
        (CHROMA_TILE_BYTES << self.group, self.tiles >> self.group)
    }
}

impl GLProcessorST {
    /// Render the MM21 image `src` into the bound FBO at `dst_roi`: its two
    /// planes as tiled R8 textures, imported from the source's DMA-BUFs where
    /// the platform can, else uploaded from a CPU map.
    ///
    /// # Errors
    ///
    /// [`Error::NotSupported`] when the planes neither import nor map for
    /// reading, or do not fit a texture.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_mm21_source(
        &mut self,
        src: &Tensor<u8>,
        src_rect: NvSampleRect,
        dst_roi: RegionOfInterest,
        rotation_offset: usize,
        flip: Flip,
        is_int8: bool,
        luma_only: bool,
        convert_span: &tracing::Span,
    ) -> Result<(), Error> {
        let src_w = src.width().ok_or(Error::NotAnImage)?;
        let src_h = src.height().ok_or(Error::NotAnImage)?;
        let chroma = src.chroma().ok_or(Error::NotAnImage)?;
        let stride = src.effective_row_stride().ok_or(Error::NotAnImage)?;
        let max_texture_size = self.max_texture_size;
        let layout = Mm21Layout::new(src_h, stride, max_texture_size)?;
        let key = BufferImportKey::from_tensor(src, PixelFormat::Mm21, false);

        let imported = if Platform::MM21_IMPORT
            && self.gl_context.transfer_backend.is_zero_copy()
            && src.memory() == TensorMemory::DmaBuf
        {
            match self.get_or_create_mm21_egl_images(src, &layout) {
                Ok(handles) => Some(handles),
                Err(e) => {
                    self.convert_stats.zero_copy_declines += 1;
                    log::debug!("MM21 plane import failed ({e}); uploading");
                    None
                }
            }
        } else {
            None
        };
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/313
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/379
        let recreate = imported.is_none() && self.recreates_uploaded_nv_textures();
        if imported.is_none() && !src.cpu_access().reads() {
            return Err(Error::NotSupported(
                "an MM21 source that neither imports nor maps for reading; converting on \
                 the CPU"
                    .into(),
            ));
        }
        let (luma_dims, chroma_dims) = (layout.luma_dims(), layout.chroma_dims());
        let bilinear =
            src_rect.resample && self.interpolation.supported() == crate::Interpolation::Bilinear;
        let sampling = if bilinear {
            NvSampling::Shader
        } else {
            NvSampling::Single
        };
        let program = sampling.program(is_int8);
        let colorimetry = nv_colorimetry(src.colorimetry(), src.height());
        let (prog, state) = self.mm21_programs[program].get()?;
        let prog_id = prog.id;
        let locs = state.locs;
        let upload_colorimetry = state.last_colorimetry.get() != Some(colorimetry)
            || state.last_luma_only.get() != luma_only;

        // SAFETY: on the GL thread with the context current; every texture and
        // import bound here lives until the draw returns.
        unsafe {
            edgefirst_gl::gl::UseProgram(prog_id);
            for (unit, plane, dims) in [
                (edgefirst_gl::gl::TEXTURE0, src, luma_dims),
                (edgefirst_gl::gl::TEXTURE1, chroma, chroma_dims),
            ] {
                let texture = if unit == edgefirst_gl::gl::TEXTURE0 {
                    &mut self.mm21_luma_texture
                } else {
                    &mut self.mm21_chroma_texture
                };
                if recreate {
                    texture.recreate();
                }
                edgefirst_gl::gl::ActiveTexture(unit);
                edgefirst_gl::gl::BindTexture(edgefirst_gl::gl::TEXTURE_2D, texture.id);
                super::super::core::set_tex_filter_clamp(
                    edgefirst_gl::gl::TEXTURE_2D,
                    edgefirst_gl::gl::NEAREST,
                );
                match imported {
                    Some((luma, chroma)) => {
                        let handle = if unit == edgefirst_gl::gl::TEXTURE0 {
                            luma
                        } else {
                            chroma
                        };
                        texture.bind_egl_image(&self.gl_context, key, handle)?;
                    }
                    None => {
                        let map = plane.map_read()?;
                        texture.upload(
                            edgefirst_gl::gl::TEXTURE_2D,
                            dims.0,
                            dims.1,
                            edgefirst_gl::gl::RED,
                            dims.0 * dims.1,
                            UploadSource::Bytes(map.as_slice()),
                        )?;
                    }
                }
                check_gl_error(function!(), line!())?;
            }
            edgefirst_gl::gl::ActiveTexture(edgefirst_gl::gl::TEXTURE0);

            edgefirst_gl::gl::Uniform2i(locs.img_size, src_w as i32, src_h as i32);
            edgefirst_gl::gl::Uniform1i(locs.tile_cols, layout.tile_cols as i32);
            edgefirst_gl::gl::Uniform1i(locs.tile_group, layout.group as i32);
            edgefirst_gl::gl::Uniform4i(
                locs.src_rect,
                src_rect.left as i32,
                src_rect.top as i32,
                src_rect.right as i32 - 1,
                src_rect.bottom as i32 - 1,
            );
            if upload_colorimetry {
                let coeffs = crate::colorimetry::yuv_to_rgb_coeffs(colorimetry.0, colorimetry.1);
                let coeffs = if luma_only {
                    coeffs.luma_only()
                } else {
                    coeffs
                };
                edgefirst_gl::gl::Uniform1f(locs.y_offset, coeffs.y_offset);
                edgefirst_gl::gl::Uniform1f(locs.y_scale, coeffs.y_scale);
                edgefirst_gl::gl::Uniform1f(locs.c_vr, coeffs.c_vr);
                edgefirst_gl::gl::Uniform1f(locs.c_ug, coeffs.c_ug);
                edgefirst_gl::gl::Uniform1f(locs.c_vg, coeffs.c_vg);
                edgefirst_gl::gl::Uniform1f(locs.c_ub, coeffs.c_ub);
            }

            let drawn = self.draw_sample_rect_quad(
                src_rect,
                (src_w, src_h),
                dst_roi,
                rotation_offset,
                flip,
            );
            edgefirst_gl::gl::ActiveTexture(edgefirst_gl::gl::TEXTURE1);
            edgefirst_gl::gl::BindTexture(edgefirst_gl::gl::TEXTURE_2D, 0);
            edgefirst_gl::gl::ActiveTexture(edgefirst_gl::gl::TEXTURE0);
            drawn?;
        }
        check_gl_error(function!(), line!())?;
        if upload_colorimetry {
            let state = self.mm21_programs[program].state()?;
            state.last_colorimetry.set(Some(colorimetry));
            state.last_luma_only.set(luma_only);
        }
        if imported.is_some() {
            self.convert_stats.src_imports += 1;
            convert_span.record("src_feed", "import");
        } else {
            self.convert_stats.src_uploads += 1;
            convert_span.record("src_feed", "upload");
        }
        self.last_nv_sampling = Some(sampling);
        self.last_nv_convert_path = NvConvertPath::ShaderR8;
        Ok(())
    }

    /// The luma and chroma imports of an MM21 DMA-BUF source in `layout`,
    /// cached in `tiled_egl_cache`.
    fn get_or_create_mm21_egl_images(
        &mut self,
        src: &Tensor<u8>,
        layout: &Mm21Layout,
    ) -> Result<(PlatformHandle, PlatformHandle), Error> {
        Platform::validate_import_identity(src, "MM21 source")?;
        let chroma = src.chroma().ok_or(Error::NotAnImage)?;
        for offset in [src.plane_offset(), chroma.plane_offset()] {
            let offset = offset.unwrap_or(0);
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/306
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/311
            if rejects_unaligned_import_offset(self.misplaces_unaligned_offsets(), offset) {
                return Err(Error::NotSupported(format!(
                    "MM21 plane offset {offset} is not {DMA_IMPORT_OFFSET_ALIGN}-byte aligned"
                )));
            }
        }
        let key = BufferImportKey::from_tensor(src, PixelFormat::Mm21, false);
        if let Some((luma, chroma)) = self.tiled_egl_cache.lookup(&key) {
            return Ok((
                Platform::import_handle(luma),
                Platform::import_handle(chroma),
            ));
        }
        let (luma, chroma) = Platform::import_buffer_mm21(&self.gl_context, src, layout)?;
        self.mm21_luma_texture.invalidate_egl_binding();
        self.mm21_chroma_texture.invalidate_egl_binding();
        let handles = (
            Platform::import_handle(&luma),
            Platform::import_handle(&chroma),
        );
        self.tiled_egl_cache.insert(key, (luma, chroma), None);
        Ok(handles)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageProcessorTrait;
    use edgefirst_tensor::{
        ColorEncoding, ColorRange, Colorimetry, CpuAccess, DType, TensorDyn, TileLayout,
    };

    /// A BT.601 full-range NV12 test pattern in host memory, and the same
    /// image as MM21 with a `stride`-byte row stride in `memory`, or `None`
    /// when a GPU buffer cannot be allocated on a host without that backing.
    ///
    /// # Panics
    ///
    /// When host memory, or a GPU buffer on a host with that backing, cannot
    /// be allocated.
    fn nv12_and_mm21(
        w: usize,
        h: usize,
        stride: usize,
        memory: TensorMemory,
    ) -> Option<(TensorDyn, TensorDyn)> {
        let chroma_h = h.div_ceil(2);
        let luma: Vec<u8> = (0..h * w)
            .map(|i| ((i % w) * 255 / w + (i / w) * 3 + (i * 37 % 23)) as u8)
            .collect();
        let uv: Vec<u8> = (0..chroma_h * w)
            .map(|i| (64 + (i % w) * 128 / w + (i / w) * 2 + (i * 11 % 7)) as u8)
            .collect();
        let colorimetry = Some(
            Colorimetry::default()
                .with_encoding(ColorEncoding::Bt601)
                .with_range(ColorRange::Full),
        );
        let mut nv12 = Tensor::<u8>::image(
            w,
            h,
            PixelFormat::Nv12,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .unwrap();
        {
            let mut map = nv12.map_mut().unwrap();
            let bytes = map.as_mut_slice();
            let pitch = bytes.len() / (h + chroma_h);
            for (row, px) in luma.chunks(w).chain(uv.chunks(w)).enumerate() {
                bytes[row * pitch..row * pitch + w].copy_from_slice(px);
            }
        }
        nv12.set_colorimetry(colorimetry);
        let tile = |px: &[u8], rows: usize, tile_h: usize| -> Option<Tensor<u8>> {
            let t = Tensor::<u8>::new(&[rows.next_multiple_of(tile_h), stride], Some(memory), None);
            let mut t = match memory {
                TensorMemory::Mem => t.expect("MM21 plane in host memory"),
                _ => crate::test_support::gpu_buffer_allocated(t, "MM21 plane")?,
            };
            {
                let mut map = t.map_mut().unwrap();
                let out = map.as_mut_slice();
                for y in 0..rows {
                    for x in 0..w {
                        let at = (y / tile_h) * stride * tile_h
                            + (x / TileLayout::MM21.width) * TileLayout::MM21.width * tile_h
                            + (y % tile_h) * TileLayout::MM21.width
                            + x % TileLayout::MM21.width;
                        out[at] = px[y * w + x];
                    }
                }
            }
            t.set_logical_shape(&[rows, w]).unwrap();
            t.set_row_stride_unchecked(stride);
            Some(t)
        };
        let mut mm21 = Tensor::from_planes(
            tile(&luma, h, TileLayout::MM21.luma_height)?,
            tile(&uv, chroma_h, TileLayout::MM21.chroma_height)?,
            PixelFormat::Mm21,
        )
        .unwrap();
        mm21.set_colorimetry(colorimetry);
        Some((TensorDyn::from(nv12), TensorDyn::from(mm21)))
    }

    /// Where two images of the same format differ most: the byte index, the
    /// image length in bytes, and the byte of `a` and of `b` there, or `None`
    /// when they are identical.
    fn largest_diff(a: &TensorDyn, b: &TensorDyn) -> Option<(usize, usize, u8, u8)> {
        let read = |t: &TensorDyn| -> Vec<u8> {
            match t.dtype() {
                DType::I8 => {
                    let t = t.as_i8().unwrap();
                    let map = t.map_read().unwrap();
                    map.as_slice().iter().map(|&v| v as u8).collect()
                }
                _ => t.as_u8().unwrap().map_read().unwrap().as_slice().to_vec(),
            }
        };
        let (a, b) = (read(a), read(b));
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(&b)
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .max_by_key(|(_, (x, y))| x.abs_diff(**y))
            .map(|(at, (&x, &y))| (at, a.len(), x, y))
    }

    #[test]
    fn mm21_draws_as_the_nv12_it_tiles() {
        let worker = match crate::opengl_headless::GLProcessorThreaded::new(None) {
            Ok(worker) => worker,
            Err(e) => {
                crate::test_support::report_skip(&format!("GL not available: {e}"));
                return;
            }
        };
        let cases = [
            (PixelFormat::Rgba, DType::U8, 1),
            (PixelFormat::Grey, DType::U8, 1),
            (PixelFormat::Rgba, DType::U8, 2),
            (PixelFormat::Rgb, DType::I8, 2),
            (PixelFormat::PlanarRgb, DType::U8, 1),
        ];
        let memories: &[TensorMemory] = if cfg!(target_os = "linux") {
            &[TensorMemory::Mem, TensorMemory::DmaBuf]
        } else {
            &[TensorMemory::Mem]
        };
        for &memory in memories {
            for (w, h, stride) in [(320, 240, 320), (200, 90, 256)] {
                let Some((nv12, mm21)) = nv12_and_mm21(w, h, stride, memory) else {
                    crate::test_support::report_skip(&format!("no {memory:?} MM21 planes"));
                    continue;
                };
                for (fmt, dtype, shrink) in cases {
                    let (dw, dh) = (w / shrink, h / shrink);
                    let image = || {
                        TensorDyn::image(dw, dh, fmt, dtype, Some(memory), CpuAccess::ReadWrite)
                            .unwrap()
                    };
                    let (mut want, mut got) = (image(), image());
                    worker.with_st(|gl| {
                        gl.nv_hw_filter = false;
                        gl.convert(&nv12, &mut want, None).unwrap();
                        gl.convert(&mm21, &mut got, None).unwrap();
                        assert_eq!(gl.last_nv_convert_path, NvConvertPath::ShaderR8);
                    });
                    if let Some((at, len, nv12_byte, mm21_byte)) = largest_diff(&want, &got) {
                        panic!(
                            "{memory:?} {w}x{h} stride {stride} to {fmt:?} {dtype:?} {dw}x{dh}: \
                             byte {at} of {len}: the MM21 draw wrote {mm21_byte}, the NV12 draw \
                             wrote {nv12_byte}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mm21_layout_keeps_one_tile_per_row_when_it_fits() {
        let l = Mm21Layout::new(1080, 1920, 8192).unwrap();
        assert_eq!((l.tile_cols, l.tiles, l.group), (120, 4080, 0));
        assert_eq!(l.luma_dims(), (512, 4080));
        assert_eq!(l.chroma_dims(), (256, 4080));
    }

    #[test]
    fn mm21_layout_groups_tiles_to_fit_the_texture_limit() {
        let l = Mm21Layout::new(2160, 3840, 8192).unwrap();
        assert_eq!((l.tile_cols, l.tiles, l.group), (240, 16320, 1));
        assert_eq!(l.luma_dims(), (1024, 8160));
        assert_eq!(l.chroma_dims(), (512, 8160));
    }

    #[test]
    fn mm21_layout_groups_by_the_plane_tile_count() {
        let l = Mm21Layout::new(2160, 3856, 8192).unwrap();
        assert_eq!((l.tile_cols, l.tiles, l.group), (241, 16388, 2));
        assert_eq!(l.luma_dims(), (2048, 4097));
        assert_eq!(l.chroma_dims(), (1024, 4097));
    }

    #[test]
    fn mm21_layout_refuses_what_no_grouping_fits() {
        let err = Mm21Layout::new(2144, 3856, 8192).unwrap_err();
        assert!(matches!(err, Error::NotSupported(_)), "{err:?}");
        let err = Mm21Layout::new(2160, 3856, 1024).unwrap_err();
        assert!(matches!(err, Error::NotSupported(_)), "{err:?}");
        let err = Mm21Layout::new(64, 40, 8192).unwrap_err();
        assert!(matches!(err, Error::NotSupported(_)), "{err:?}");
    }
}
