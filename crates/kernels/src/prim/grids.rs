// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Pre-computed per-FPN-level anchor centres.

use crate::alloc::try_vec_with_capacity;
use crate::{KernelError, Result};

/// The `(grid_x, grid_y)` centre arrays of one level.
pub type AnchorGrid = (Box<[f32]>, Box<[f32]>);

/// Build row-major `(grid_x, grid_y)` arrays of length `h*w` with centres
/// at `+0.5` (Ultralytics convention).  Indexing: `[y * w + x]`. Output
/// is in grid units; caller multiplies by stride during dist2bbox.
///
/// # Errors
///
/// [`KernelError::AllocationFailed`] when either array cannot be allocated or
/// `h * w` overflows.
#[inline]
pub fn make_anchor_grid(h: usize, w: usize) -> Result<AnchorGrid> {
    let n = h
        .checked_mul(w)
        .ok_or(KernelError::AllocationFailed { bytes: usize::MAX })?;
    let mut gx = try_vec_with_capacity(n)?;
    let mut gy = try_vec_with_capacity(n)?;
    for y in 0..h {
        for x in 0..w {
            gx.push(x as f32 + 0.5);
            gy.push(y as f32 + 0.5);
        }
    }
    Ok((gx.into_boxed_slice(), gy.into_boxed_slice()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_anchor_grid_2x2_centres_at_half_offset() {
        let (gx, gy) = make_anchor_grid(2, 2).unwrap();
        // Row-major (y-outer, x-inner): centres (0.5,0.5), (1.5,0.5), (0.5,1.5), (1.5,1.5)
        assert_eq!(&*gx, &[0.5_f32, 1.5, 0.5, 1.5]);
        assert_eq!(&*gy, &[0.5_f32, 0.5, 1.5, 1.5]);
    }

    #[test]
    fn make_anchor_grid_lengths_match_h_times_w() {
        for (h, w) in [(80, 80), (40, 40), (20, 20), (1, 1), (3, 5)] {
            let (gx, gy) = make_anchor_grid(h, w).unwrap();
            assert_eq!(gx.len(), h * w);
            assert_eq!(gy.len(), h * w);
        }
    }

    #[test]
    fn make_anchor_grid_zero_size_is_empty() {
        let (gx, gy) = make_anchor_grid(0, 5).unwrap();
        assert!(gx.is_empty());
        assert!(gy.is_empty());
    }

    #[test]
    fn make_anchor_grid_refuses_an_impossible_size() {
        assert_eq!(
            make_anchor_grid(usize::MAX, 2),
            Err(KernelError::AllocationFailed { bytes: usize::MAX })
        );
        assert!(matches!(
            make_anchor_grid(1 << 31, 1 << 31),
            Err(KernelError::AllocationFailed { .. })
        ));
    }
}
