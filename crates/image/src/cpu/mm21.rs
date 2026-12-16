// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};
use edgefirst_tensor::{Tensor, TensorMapTrait, TensorTrait, TileLayout};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use super::CPUProcessor;

/// Copies `rows` rows of `row_bytes` bytes from a plane of `tile_h`-row
/// MM21 tiles, `src_stride` bytes per image row, into a linear plane.
///
/// # Errors
///
/// [`Error::InvalidShape`] if either slice is too short for the geometry.
pub(super) fn detile_plane(
    src: &[u8],
    src_stride: usize,
    tile_h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    rows: usize,
    row_bytes: usize,
) -> Result<()> {
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    let tile_rows = rows.div_ceil(tile_h);
    let tile_row_bytes = src_stride * tile_h;
    if row_bytes > src_stride
        || src.len() < tile_rows * tile_row_bytes
        || dst_stride < row_bytes
        || dst.len() < (rows - 1) * dst_stride + row_bytes
    {
        return Err(Error::InvalidShape(format!(
            "MM21 plane of {rows}x{row_bytes} bytes does not fit a {}-byte tiled source \
             (stride {src_stride}) or a {}-byte destination (stride {dst_stride})",
            src.len(),
            dst.len()
        )));
    }
    const WIDTH: usize = TileLayout::MM21.width;
    let tile_bytes = WIDTH * tile_h;
    dst.par_chunks_mut(dst_stride)
        .take(rows)
        .enumerate()
        .for_each(|(y, out)| {
            let base = (y / tile_h) * tile_row_bytes + (y % tile_h) * WIDTH;
            let (whole, tail) = out[..row_bytes].as_chunks_mut::<WIDTH>();
            for (tx, chunk) in whole.iter_mut().enumerate() {
                let at = base + tx * tile_bytes;
                chunk.copy_from_slice(&src[at..at + WIDTH]);
            }
            if !tail.is_empty() {
                let at = base + whole.len() * tile_bytes;
                tail.copy_from_slice(&src[at..at + tail.len()]);
            }
        });
    Ok(())
}

impl CPUProcessor {
    /// Copies an MM21 image into an NV12 image of the same size.
    ///
    /// # Errors
    ///
    /// [`Error::NotAnImage`] if `src` is not a multiplane MM21 image, and
    /// [`Error::InvalidShape`] if a plane is too small for its tiles.
    pub(super) fn detile_mm21_to_nv12(src: &Tensor<u8>, dst: &Tensor<u8>) -> Result<()> {
        let chroma = src.chroma().ok_or(Error::NotAnImage)?;
        let w = src.width().ok_or(Error::NotAnImage)?;
        let h = src.height().ok_or(Error::NotAnImage)?;
        let (stride, _) = super::semi_planar_strides(src);
        let luma_map = src.map_read()?;
        let chroma_map = chroma.map_read()?;
        Self::with_nv12_dst(dst, |y, y_stride, uv, uv_stride| {
            detile_plane(
                luma_map.as_slice(),
                stride,
                TileLayout::MM21.luma_height,
                y,
                y_stride,
                h,
                w,
            )?;
            detile_plane(
                chroma_map.as_slice(),
                stride,
                TileLayout::MM21.chroma_height,
                uv,
                uv_stride,
                h.div_ceil(2),
                w.next_multiple_of(2),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiles a linear plane `rows` tall and `stride` wide into MM21 order.
    fn tile_plane(linear: &[u8], stride: usize, rows: usize, tile_h: usize) -> Vec<u8> {
        let padded = rows.next_multiple_of(tile_h);
        let mut out = vec![0u8; padded * stride];
        for y in 0..rows {
            for x in 0..stride {
                let at = (y / tile_h) * stride * tile_h
                    + (x / TileLayout::MM21.width) * TileLayout::MM21.width * tile_h
                    + (y % tile_h) * TileLayout::MM21.width
                    + x % TileLayout::MM21.width;
                out[at] = linear[y * stride + x];
            }
        }
        out
    }

    #[test]
    fn detile_plane_inverts_the_tile_order() {
        let (stride, rows) = (48, 70);
        let linear: Vec<u8> = (0..stride * rows).map(|i| (i * 7 % 251) as u8).collect();
        let tiled = tile_plane(&linear, stride, rows, TileLayout::MM21.luma_height);
        let mut out = vec![0u8; stride * rows];
        detile_plane(
            &tiled,
            stride,
            TileLayout::MM21.luma_height,
            &mut out,
            stride,
            rows,
            stride,
        )
        .unwrap();
        assert_eq!(out, linear);
    }

    #[test]
    fn detile_plane_writes_only_the_row_bytes() {
        let (stride, rows, width) = (32, 16, 20);
        let linear: Vec<u8> = (0..stride * rows).map(|i| (i % 253) as u8).collect();
        let tiled = tile_plane(&linear, stride, rows, TileLayout::MM21.chroma_height);
        let mut out = vec![0xAAu8; 24 * rows];
        detile_plane(
            &tiled,
            stride,
            TileLayout::MM21.chroma_height,
            &mut out,
            24,
            rows,
            width,
        )
        .unwrap();
        for y in 0..rows {
            assert_eq!(
                out[y * 24..y * 24 + width],
                linear[y * stride..y * stride + width]
            );
            assert!(out[y * 24 + width..(y + 1) * 24].iter().all(|&b| b == 0xAA));
        }
    }

    #[test]
    fn detile_plane_refuses_a_source_without_its_last_tile_row() {
        let tiled = vec![0u8; 32 * 16];
        let mut out = vec![0u8; 32 * 20];
        let err = detile_plane(
            &tiled,
            32,
            TileLayout::MM21.chroma_height,
            &mut out,
            32,
            20,
            32,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidShape(_)), "{err:?}");
    }
}
