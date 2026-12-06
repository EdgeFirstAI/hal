// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! SAHI-style input tiling: grid, plan, and GPU blit.

use std::ffi::{c_char, c_int, c_void};

use edgefirst_decoder_abi::{EfTilePlacement, TilePlacement};
use edgefirst_image::{tile_grid, TileSpec, TilingConfig};
use edgefirst_tensor::TensorMemory;
use edgefirst_tensor_ffi::EfTensor;

use crate::last_error::{fail, invalid, shield_ptr, shield_status, shield_value, shield_void};
use crate::processor::{
    access_arg, dtype_arg, options_from, pixel_format_arg, processor_mut, processor_ref,
    with_src_dst, EfConvertOptions, EfImageProcessor,
};

/// Static tiling geometry. Seed with [`ef_tiling_config_default`].
///
/// How each tile is converted (fit, letterbox placement and pad,
/// normalization) is the `const ef_convert_options *` the tiling functions
/// take beside it; `NULL` stretches each tile with the default mapping.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EfTilingConfig {
    pub tile_w: usize,
    pub tile_h: usize,
    pub overlap_ratio: f32,
}

/// The Rust config: `c`'s geometry converted with `o`, or the default
/// options for `NULL`. `EINVAL` for a `NULL` config or an invalid one.
///
/// # Safety
/// `c` must be `NULL` or readable; `o` must be `NULL` or a live handle.
unsafe fn tiling_config_from(
    c: *const EfTilingConfig,
    o: *const EfConvertOptions,
    what: &str,
) -> Result<TilingConfig, c_int> {
    // SAFETY: the caller's contract.
    let Some(c) = (unsafe { c.as_ref() }) else {
        return Err(invalid(&format!("{what}: the config is NULL")));
    };
    let mut cfg = TilingConfig::new(c.tile_w, c.tile_h).with_overlap(c.overlap_ratio);
    // SAFETY: the caller's contract.
    if let Some(options) = unsafe { options_from(o) } {
        cfg = cfg.with_options(options);
    }
    cfg.validate().map_err(|e| fail(what, &e))?;
    Ok(cfg)
}

/// One tile's native-frame crop and grid coordinates.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EfTileSpec {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub index: usize,
    pub row: usize,
    pub col: usize,
}

impl From<&TileSpec> for EfTileSpec {
    fn from(t: &TileSpec) -> Self {
        Self {
            x: t.source.x as u32,
            y: t.source.y as u32,
            width: t.source.width as u32,
            height: t.source.height as u32,
            index: t.index,
            row: t.row,
            col: t.col,
        }
    }
}

/// Opaque list of tile specs.
pub struct EfTileSpecList {
    specs: Vec<TileSpec>,
}

/// Opaque list of tile placements.
pub struct EfTilePlacementList {
    placements: Vec<TilePlacement>,
}

/// Box `placements` as a list handle.
fn placement_list(placements: Vec<TilePlacement>) -> *mut EfTilePlacementList {
    Box::into_raw(Box::new(EfTilePlacementList { placements }))
}

/// Deploy defaults: tile size = model input, overlap 0.2.
///
/// @return the config, or an all-zero config with `errno` `EIO` on an
/// internal error.
#[no_mangle]
pub extern "C" fn ef_tiling_config_default(tile_w: usize, tile_h: usize) -> EfTilingConfig {
    let zero = EfTilingConfig {
        tile_w: 0,
        tile_h: 0,
        overlap_ratio: 0.0,
    };
    shield_value(zero, || {
        let cfg = TilingConfig::new(tile_w, tile_h);
        Ok(EfTilingConfig {
            tile_w: cfg.tile_w,
            tile_h: cfg.tile_h,
            overlap_ratio: cfg.overlap_ratio,
        })
    })
}

/// EvenDist tile grid. Free with [`ef_tile_spec_list_free`].
///
/// @return the list, or `NULL` with `errno` set: `EINVAL` for a zero tile
/// size or an overlap outside `[0, 1)`, `ENOMEM` when the grid cannot be
/// allocated, `EIO` on an internal error.
#[no_mangle]
pub extern "C" fn ef_tile_grid(
    frame_h: usize,
    frame_w: usize,
    tile_h: usize,
    tile_w: usize,
    overlap_ratio: f32,
) -> *mut EfTileSpecList {
    const WHAT: &str = "ef_tile_grid";
    shield_ptr(|| {
        if tile_w == 0 || tile_h == 0 || !(0.0..1.0).contains(&overlap_ratio) {
            return Err(invalid(&format!(
                "{WHAT}: tile {tile_w}x{tile_h} with overlap {overlap_ratio}"
            )));
        }
        let specs = tile_grid(frame_h, frame_w, tile_h, tile_w, overlap_ratio)
            .map_err(|e| fail(WHAT, &e))?;
        Ok(Box::into_raw(Box::new(EfTileSpecList { specs })))
    })
}

/// Number of tile specs.
///
/// @return the count, or 0 with `errno` set: `EINVAL` for `NULL`, `EIO` on
/// an internal error. 0 is also a count: set `errno` to 0 before the call
/// to tell the two apart.
///
/// # Safety
/// `list` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_tile_spec_list_len(list: *const EfTileSpecList) -> usize {
    shield_value(0, || {
        // SAFETY: the caller's contract.
        unsafe { list.as_ref() }
            .map(|l| l.specs.len())
            .ok_or_else(|| invalid("ef_tile_spec_list_len: the list is NULL"))
    })
}

/// Copy one tile spec into `out`.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument or an
/// `index` past the end, `EIO` on an internal error.
///
/// # Safety
/// `list` must be `NULL` or live; `out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_tile_spec_list_get(
    list: *const EfTileSpecList,
    index: usize,
    out: *mut EfTileSpec,
) -> c_int {
    const WHAT: &str = "ef_tile_spec_list_get";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let (Some(list), Some(out)) = (unsafe { list.as_ref() }, unsafe { out.as_mut() }) else {
            return Err(invalid(&format!("{WHAT}: the list or out is NULL")));
        };
        let spec = list
            .specs
            .get(index)
            .ok_or_else(|| invalid(&format!("{WHAT}: index {index} is past the end")))?;
        *out = EfTileSpec::from(spec);
        Ok(())
    })
}

/// Free a tile-spec list. `NULL` is a no-op.
///
/// A failure sets `errno` to `EIO` and records `"internal error"`.
///
/// # Safety
/// `list` must be `NULL` or have come from this library, and must not be
/// used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ef_tile_spec_list_free(list: *mut EfTileSpecList) {
    shield_void(|| {
        if !list.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(list) });
        }
    });
}

/// Number of tile placements.
///
/// @return the count, or 0 with `errno` set: `EINVAL` for `NULL`, `EIO` on
/// an internal error. 0 is also a count: set `errno` to 0 before the call
/// to tell the two apart.
///
/// # Safety
/// `list` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_tile_placement_list_len(list: *const EfTilePlacementList) -> usize {
    shield_value(0, || {
        // SAFETY: the caller's contract.
        unsafe { list.as_ref() }
            .map(|l| l.placements.len())
            .ok_or_else(|| invalid("ef_tile_placement_list_len: the list is NULL"))
    })
}

/// Copy one tile placement into `out`.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for a `NULL` argument or an
/// `index` past the end, `EIO` on an internal error.
///
/// # Safety
/// `list` must be `NULL` or live; `out` `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_tile_placement_list_get(
    list: *const EfTilePlacementList,
    index: usize,
    out: *mut EfTilePlacement,
) -> c_int {
    const WHAT: &str = "ef_tile_placement_list_get";
    shield_status(|| {
        // SAFETY: the caller's contract.
        let (Some(list), Some(out)) = (unsafe { list.as_ref() }, unsafe { out.as_mut() }) else {
            return Err(invalid(&format!("{WHAT}: the list or out is NULL")));
        };
        let placement = list
            .placements
            .get(index)
            .ok_or_else(|| invalid(&format!("{WHAT}: index {index} is past the end")))?;
        *out = EfTilePlacement::from(placement);
        Ok(())
    })
}

/// Free a tile-placement list. `NULL` is a no-op.
///
/// A failure sets `errno` to `EIO` and records `"internal error"`.
///
/// # Safety
/// `list` must be `NULL` or have come from this library, and must not be
/// used afterwards.
#[no_mangle]
pub unsafe extern "C" fn ef_tile_placement_list_free(list: *mut EfTilePlacementList) {
    shield_void(|| {
        if !list.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(list) });
        }
    });
}

/// Allocate a tall packed batch that stacks `n` tiles.
///
/// The declared access is widened as for `ef_image_processor_create_image`;
/// any predicted CPU write is added as `EF_CPU_ACCESS_READ_WRITE`.
///
/// @return a tensor the caller owns, or `NULL` with `errno` set: `EINVAL`
/// for a `NULL` argument, an unknown `format`, `dtype` or `access`, or an
/// invalid config; the codes `ef_image_processor_create_image` sets
/// otherwise.
///
/// # Safety
/// `p` and `config` must be `NULL` or live; `format` `NULL` or a
/// NUL-terminated wire code.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_alloc_tile_batch(
    p: *mut EfImageProcessor,
    n: usize,
    config: *const EfTilingConfig,
    format: *const c_char,
    dtype: u32,
    storage: u32,
    access: u32,
) -> *mut EfTensor {
    const WHAT: &str = "ef_image_processor_alloc_tile_batch";
    shield_ptr(|| unsafe {
        let proc = processor_mut(p, WHAT)?;
        let cfg = tiling_config_from(config, std::ptr::null(), WHAT)?;
        let fmt = pixel_format_arg(format, WHAT)?;
        let dt = dtype_arg(dtype, WHAT)?;
        let acc = access_arg(access, WHAT)?;
        let mem = TensorMemory::from_code(storage);
        proc.alloc_tile_batch(n, &cfg, fmt, dt, mem, acc)
            .map(edgefirst_tensor::TensorDyn::into_raw)
            .map_err(|e| fail(WHAT, &e))
    })
}

/// Plan tile placements for a frame. Free with [`ef_tile_placement_list_free`].
///
/// `options` (`NULL` for a plain stretch) are the convert options every tile
/// is rendered with; a letterboxing one gives each placement a content
/// region. Pass the same options to [`ef_image_processor_tile_into`] or
/// [`ef_image_processor_tile_one`].
///
/// @return the list, or `NULL` with `errno` set: `EINVAL` for a `NULL`
/// argument, a zero tile size, an overlap outside `[0, 1)`, or options that
/// rotate or flip; `ENOMEM` when an allocation fails; `EIO` on an internal
/// error.
///
/// # Safety
/// `p` and `config` must be `NULL` or live; `options` `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_plan_tiles(
    p: *mut EfImageProcessor,
    src_w: usize,
    src_h: usize,
    config: *const EfTilingConfig,
    options: *const EfConvertOptions,
) -> *mut EfTilePlacementList {
    const WHAT: &str = "ef_image_processor_plan_tiles";
    shield_ptr(|| unsafe {
        let proc = processor_ref(p, WHAT)?;
        let cfg = tiling_config_from(config, options, WHAT)?;
        proc.plan_tiles(src_w, src_h, &cfg)
            .map(placement_list)
            .map_err(|e| fail(WHAT, &e))
    })
}

/// Render every tile of `src` into `dst`, each converted with `options`
/// (`NULL` for a plain stretch) sampling the tile's crop.
///
/// @return a placement list to free with [`ef_tile_placement_list_free`], or
/// `NULL` with `errno` set: `EINVAL` for bad arguments or options that rotate
/// or flip, `EACCES` when a tensor's declared CPU access does not cover the
/// CPU pass, otherwise the values `ef_image_processor_convert` sets.
///
/// # Safety
/// Pointers must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_tile_into(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    config: *const EfTilingConfig,
    options: *const EfConvertOptions,
) -> *mut EfTilePlacementList {
    const WHAT: &str = "ef_image_processor_tile_into";
    shield_ptr(|| unsafe {
        processor_mut(p, WHAT)?;
        let cfg = tiling_config_from(config, options, WHAT)?;
        with_src_dst(WHAT, p, src, dst, |proc, s, d| proc.tile_into(s, d, &cfg)).map(placement_list)
    })
}

/// Platforms: Linux, macOS, iOS, Android.
///
/// Render every tile of `src` into `dst` as [`ef_image_processor_tile_into`]
/// does, returning a sync-fence fd instead of blocking on the GPU.
///
/// `*fence_fd` receives a descriptor the caller owns and must close, or `-1`
/// when the tiles completed synchronously, as they do where the platform has
/// no native fence. Linux and Android return a descriptor where the EGL
/// display has `EGL_ANDROID_native_fence_sync`; macOS and iOS return `-1`.
///
/// The fence also covers the GPU's reads of `src`: keep the source
/// unmodified, and do not hand its buffer back to its producer (a V4L2
/// capture queue, for example), until the fence signals.
///
/// @return a placement list to free with [`ef_tile_placement_list_free`], or
/// `NULL` with `errno` set: the values [`ef_image_processor_tile_into`]
/// sets, `EINVAL` for a `NULL` `fence_fd`, and `ENOTSUP` off Unix.
/// `*fence_fd` is `-1` on failure.
///
/// # Safety
/// Pointers must be `NULL` or live; `fence_fd` must be `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_tile_into_fence(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    config: *const EfTilingConfig,
    options: *const EfConvertOptions,
    fence_fd: *mut c_int,
) -> *mut EfTilePlacementList {
    const WHAT: &str = "ef_image_processor_tile_into_fence";
    shield_ptr(|| unsafe {
        if !fence_fd.is_null() {
            *fence_fd = -1;
        }
        processor_mut(p, WHAT)?;
        if config.is_null() || fence_fd.is_null() {
            return Err(invalid(&format!("{WHAT}: config or fence_fd is NULL")));
        }
        #[cfg(not(unix))]
        {
            let _ = (src, dst, options);
            crate::last_error::set_last_error(&format!("{WHAT}: not supported off Unix"));
            Err(libc::ENOTSUP)
        }
        #[cfg(unix)]
        {
            let cfg = tiling_config_from(config, options, WHAT)?;
            let (placements, fence) = with_src_dst(WHAT, p, src, dst, |proc, s, d| {
                proc.tile_into_with_fence(s, d, &cfg)
            })?;
            if let Some(owned) = fence {
                use std::os::fd::IntoRawFd;
                *fence_fd = owned.into_raw_fd();
            }
            Ok(placement_list(placements))
        }
    })
}

/// Platforms: Windows.
///
/// Render every tile of `src` into `dst` as [`ef_image_processor_tile_into`]
/// does, returning an event handle instead of blocking on the GPU. The event
/// is set when every tile is complete; the caller owns it and closes it with
/// `CloseHandle`. `*fence` is `NULL` when the tiles completed synchronously,
/// as they do where this display has no fence.
///
/// The fence also covers the GPU's reads of `src`: keep the source
/// unmodified, and do not hand its buffer back to its producer (a V4L2
/// capture queue, for example), until the fence signals.
///
/// @return a placement list to free with [`ef_tile_placement_list_free`], or
/// `NULL` with `errno` set: the values [`ef_image_processor_tile_into`]
/// sets, `EINVAL` for a `NULL` `fence`, and `ENOTSUP` off Windows. `*fence`
/// is `NULL` on failure.
///
/// # Safety
/// Pointers must be `NULL` or live; `fence` must be `NULL` or writable.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_tile_into_fence_handle(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    config: *const EfTilingConfig,
    options: *const EfConvertOptions,
    fence: *mut *mut c_void,
) -> *mut EfTilePlacementList {
    const WHAT: &str = "ef_image_processor_tile_into_fence_handle";
    shield_ptr(|| unsafe {
        if !fence.is_null() {
            *fence = std::ptr::null_mut();
        }
        processor_mut(p, WHAT)?;
        if config.is_null() || fence.is_null() {
            return Err(invalid(&format!("{WHAT}: config or fence is NULL")));
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (src, dst, options);
            crate::last_error::set_last_error(&format!("{WHAT}: not supported off Windows"));
            Err(libc::ENOTSUP)
        }
        #[cfg(target_os = "windows")]
        {
            let cfg = tiling_config_from(config, options, WHAT)?;
            let (placements, event) = with_src_dst(WHAT, p, src, dst, |proc, s, d| {
                proc.tile_into_with_fence(s, d, &cfg)
            })?;
            if let Some(owned) = event {
                use std::os::windows::io::IntoRawHandle;
                *fence = owned.into_raw_handle();
            }
            Ok(placement_list(placements))
        }
    })
}

/// Render one planned tile of `src` into `dst`, converted with `options`
/// (`NULL` for a plain stretch) sampling the tile's crop.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for bad arguments or options
/// that rotate or flip, otherwise the values `ef_image_processor_convert`
/// sets (`EACCES` for a refused CPU access).
///
/// # Safety
/// Pointers must be `NULL` or live.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_tile_one(
    p: *mut EfImageProcessor,
    src: *const EfTensor,
    dst: *mut EfTensor,
    placement: *const EfTilePlacement,
    config: *const EfTilingConfig,
    options: *const EfConvertOptions,
) -> c_int {
    const WHAT: &str = "ef_image_processor_tile_one";
    shield_status(|| unsafe {
        processor_mut(p, WHAT)?;
        let Some(placement) = placement.as_ref() else {
            return Err(invalid(&format!("{WHAT}: the placement is NULL")));
        };
        let cfg = tiling_config_from(config, options, WHAT)?;
        let place: TilePlacement = placement.into();
        with_src_dst(WHAT, p, src, dst, |proc, s, d| {
            proc.tile_one(s, d, &place, &cfg)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processor::{
        ef_convert_options_free, ef_convert_options_new, ef_convert_options_set_letterbox,
        ef_convert_options_set_letterbox_placement, ef_convert_options_set_rotation,
        ef_image_processor_free, ef_image_processor_new_with_backend,
    };
    use edgefirst_tensor::{DType, PixelFormat};

    #[test]
    fn the_default_config_is_the_rust_default() {
        let c = ef_tiling_config_default(640, 480);
        let want = TilingConfig::new(640, 480);
        assert_eq!(
            (c.tile_w, c.tile_h, c.overlap_ratio),
            (640, 480, want.overlap_ratio)
        );
        assert_eq!(std::mem::size_of::<EfTilingConfig>(), 24);
    }

    #[test]
    fn plan_tiles_carries_the_options_content_region() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null(), "the CPU backend exists everywhere");
        let cfg = ef_tiling_config_default(640, 640);
        unsafe {
            let plain = ef_image_processor_plan_tiles(p, 1500, 400, &cfg, std::ptr::null());
            assert!(!plain.is_null());
            let mut place = std::mem::zeroed::<EfTilePlacement>();
            assert_eq!(ef_tile_placement_list_get(plain, 0, &mut place), 0);
            assert_eq!(place.has_content_region, 0, "a stretch fills the tile");
            ef_tile_placement_list_free(plain);

            let o = ef_convert_options_new();
            assert_eq!(
                ef_convert_options_set_letterbox(o, [114u8, 114, 114, 255].as_ptr()),
                0
            );
            assert_eq!(ef_convert_options_set_letterbox_placement(o, 1), 0);
            let boxed = ef_image_processor_plan_tiles(p, 1500, 400, &cfg, o);
            assert!(!boxed.is_null());
            let n = ef_tile_placement_list_len(boxed);
            assert!(n >= 3);
            for i in 0..n {
                assert_eq!(ef_tile_placement_list_get(boxed, i, &mut place), 0);
                assert_eq!(place.has_content_region, 1, "tile {i}");
                assert_eq!(place.content_region, [0.0, 0.0, 1.0, 0.625], "tile {i}");
            }
            ef_tile_placement_list_free(boxed);

            assert_eq!(ef_convert_options_set_rotation(o, 1), 0);
            errno::set_errno(errno::Errno(0));
            assert!(ef_image_processor_plan_tiles(p, 1500, 400, &cfg, o).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL, "tiles cannot rotate");
            ef_convert_options_free(o);

            let bad = EfTilingConfig {
                overlap_ratio: 1.0,
                ..cfg
            };
            assert!(ef_image_processor_plan_tiles(p, 1500, 400, &bad, std::ptr::null()).is_null());
            ef_image_processor_free(p);
        }
    }

    /// The CPU-backed RGBA images the fenced tiling tests convert between.
    fn rgba_image(width: usize, height: usize) -> *mut EfTensor {
        use edgefirst_tensor::{CpuAccess, TensorDyn};
        TensorDyn::image(
            width,
            height,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .unwrap()
        .into_raw()
    }

    #[test]
    fn tile_into_fence_refuses_null_arguments_and_clears_the_fence() {
        let cfg = ef_tiling_config_default(16, 16);
        unsafe {
            let mut fd: c_int = 7;
            errno::set_errno(errno::Errno(0));
            assert!(ef_image_processor_tile_into_fence(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut(),
                &cfg,
                std::ptr::null(),
                &mut fd,
            )
            .is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert_eq!(fd, -1, "a refused call clears the fence");

            let p = ef_image_processor_new_with_backend(1);
            assert!(!p.is_null(), "the CPU backend exists everywhere");
            errno::set_errno(errno::Errno(0));
            assert!(ef_image_processor_tile_into_fence(
                p,
                std::ptr::null(),
                std::ptr::null_mut(),
                &cfg,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
            .is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);

            let mut fence: *mut c_void = std::ptr::dangling_mut();
            errno::set_errno(errno::Errno(0));
            assert!(ef_image_processor_tile_into_fence_handle(
                p,
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                &mut fence,
            )
            .is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            assert!(fence.is_null(), "a refused call clears the fence");
            errno::set_errno(errno::Errno(0));
            assert!(ef_image_processor_tile_into_fence_handle(
                p,
                std::ptr::null(),
                std::ptr::null_mut(),
                &cfg,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
            .is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);
            ef_image_processor_free(p);
        }
    }

    #[test]
    fn tile_into_fence_on_the_cpu_returns_the_placements_and_no_fence() {
        let p = ef_image_processor_new_with_backend(1);
        assert!(!p.is_null(), "the CPU backend exists everywhere");
        let cfg = EfTilingConfig {
            overlap_ratio: 0.0,
            ..ef_tiling_config_default(16, 16)
        };
        unsafe {
            let src = rgba_image(32, 16);
            let dst = rgba_image(16, 32);
            let mut fd: c_int = 7;
            errno::set_errno(errno::Errno(0));
            let list =
                ef_image_processor_tile_into_fence(p, src, dst, &cfg, std::ptr::null(), &mut fd);
            if cfg!(unix) {
                assert!(!list.is_null(), "errno {}", errno::errno().0);
                assert_eq!(fd, -1, "the CPU backend completes the tiles synchronously");
                assert_eq!(ef_tile_placement_list_len(list), 2);
                ef_tile_placement_list_free(list);
            } else {
                assert!(list.is_null());
                assert_eq!(errno::errno().0, libc::ENOTSUP);
                assert_eq!(fd, -1);
            }

            let mut fence: *mut c_void = std::ptr::dangling_mut();
            errno::set_errno(errno::Errno(0));
            let list = ef_image_processor_tile_into_fence_handle(
                p,
                src,
                dst,
                &cfg,
                std::ptr::null(),
                &mut fence,
            );
            if cfg!(windows) {
                assert!(!list.is_null(), "errno {}", errno::errno().0);
                assert!(
                    fence.is_null(),
                    "the CPU backend completes the tiles synchronously"
                );
                assert_eq!(ef_tile_placement_list_len(list), 2);
                ef_tile_placement_list_free(list);
            } else {
                assert!(list.is_null());
                assert_eq!(errno::errno().0, libc::ENOTSUP);
                assert!(fence.is_null());
            }
            edgefirst_tensor_ffi::ef_tensor_free(src);
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            ef_image_processor_free(p);
        }
    }
}
