// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

#![cfg(target_os = "linux")]

use crate::colorimetry::{effective_colorimetry, same_yuv_coding, tag_yuv_destination};
use crate::{CPUProcessor, Error, Flip, ImageProcessorTrait, ResolvedCrop, Result, Rotation};
use edgefirst_tensor::{
    ColorEncoding, ColorRange, Colorimetry, DType, PixelFormat, Tensor, TensorDyn, TensorMemory,
    TensorTrait,
};
use four_char_code::FourCharCode;
use g2d_sys::{G2DFormat, G2DPhysical, G2DSurface, G2D};
use std::{os::fd::AsRawFd, time::Instant};

/// Colorimetry-eligibility predicate for the G2D backend.
///
/// The G2D binding selects only the BT.601 and BT.709 limited-range matrices.
/// A YUV conversion whose resolved range is `Full`, and any `Bt2020`-encoded
/// conversion, is declined.
///
/// `src_is_yuv` is `true` when the conversion has a YUV side whose colorimetry
/// matters (YUV→RGB uses the source colorimetry, RGB→YUV uses the destination).
/// For RGB→RGB only the BT.2020 restriction applies.
pub(crate) fn g2d_can_handle(cm: &Colorimetry, src_is_yuv: bool) -> bool {
    // Declines full-range YUV and BT.2020.
    !(src_is_yuv && cm.range == Some(ColorRange::Full))
        && cm.encoding != Some(ColorEncoding::Bt2020)
}

/// The G2D library, as the loader is asked for it.
pub(crate) const G2D_LIBRARY: &str = "libg2d.so.2";

/// The source formats G2D blits from.
const G2D_SOURCES: [PixelFormat; 4] = [
    PixelFormat::Rgba,
    PixelFormat::Yuyv,
    PixelFormat::Nv12,
    PixelFormat::Bgra,
];

/// Whether G2D blits a `src` image into a `dst` image. VYUY is absent.
fn g2d_supports(src: PixelFormat, dst: PixelFormat) -> bool {
    use PixelFormat::*;
    matches!(
        (src, dst),
        (Rgba | Yuyv | Nv12, Rgba | Yuyv | Rgb | Bgra) | (Bgra, Bgra)
    )
}

/// The CPU access G2D needs on a `format`/`dtype` destination in `memory`,
/// or `None` when G2D does not take it (see [`g2d_post_pass_access`]).
pub(crate) fn dst_cpu_access(
    memory: TensorMemory,
    format: PixelFormat,
    dtype: DType,
) -> Option<edgefirst_tensor::CpuAccess> {
    let takes = memory == TensorMemory::DmaBuf
        && matches!(dtype, DType::U8 | DType::I8)
        && G2D_SOURCES.iter().any(|&s| g2d_supports(s, format));
    takes.then(|| g2d_post_pass_access(format, dtype, true))
}

/// The CPU access G2D's own post-passes need on a destination: `ReadWrite`
/// for `I8` (the bias reads back the blit) and for an `Rgb` letterbox border
/// (a CPU fill), else `None`.
pub(crate) fn g2d_post_pass_access(
    format: PixelFormat,
    dtype: DType,
    fills_border: bool,
) -> edgefirst_tensor::CpuAccess {
    use edgefirst_tensor::CpuAccess;
    if dtype == DType::I8 || (fills_border && format == PixelFormat::Rgb) {
        CpuAccess::ReadWrite
    } else {
        CpuAccess::None
    }
}

/// Whether `crop` fills a letterbox border around a partial placement in a
/// `dst_w`x`dst_h` destination.
fn fills_border(crop: &ResolvedCrop, dst_w: usize, dst_h: usize) -> bool {
    crop.dst_color.is_some()
        && crop
            .dst_rect
            .is_some_and(|r| r.left != 0 || r.top != 0 || r.width != dst_w || r.height != dst_h)
}

/// Refuse a destination whose declared CPU access does not cover G2D's
/// post-passes, before anything is blitted.
fn require_post_pass_access(dst: &TensorDyn, crop: &ResolvedCrop) -> Result<()> {
    let (Some(fmt), Some(w), Some(h)) = (dst.format(), dst.width(), dst.height()) else {
        return Ok(());
    };
    let needed = g2d_post_pass_access(fmt, dst.dtype(), fills_border(crop, w, h));
    Ok(dst.cpu_access().require(needed)?)
}

/// The libg2d format of a `fmt` image.
fn g2d_format(fmt: PixelFormat) -> Result<g2d_sys::g2d_format> {
    if fmt == PixelFormat::Bgra {
        return Ok(g2d_sys::g2d_format_G2D_BGRA8888);
    }
    Ok(G2DFormat::try_from(pixelfmt_to_fourcc(fmt))?.format())
}

/// Convert a PixelFormat to the G2D-compatible FourCharCode.
fn pixelfmt_to_fourcc(fmt: PixelFormat) -> FourCharCode {
    use four_char_code::four_char_code;
    match fmt {
        PixelFormat::Rgb => four_char_code!("RGB "),
        PixelFormat::Rgba => four_char_code!("RGBA"),
        PixelFormat::Bgra => four_char_code!("BGRA"),
        PixelFormat::Grey => four_char_code!("Y800"),
        PixelFormat::Yuyv => four_char_code!("YUYV"),
        PixelFormat::Vyuy => four_char_code!("VYUY"),
        PixelFormat::Nv12 => four_char_code!("NV12"),
        PixelFormat::Nv16 => four_char_code!("NV16"),
        // Planar formats map to RGBA.
        _ => four_char_code!("RGBA"),
    }
}

/// G2DConverter implements the ImageProcessor trait using the NXP G2D
/// library for hardware-accelerated image processing on i.MX platforms.
#[derive(Debug)]
pub struct G2DProcessor {
    /// Opened and closed under [`G2D_LIFECYCLE`].
    g2d: std::mem::ManuallyDrop<G2D>,
    interpolation: crate::Interpolation,
    soft_declines: bool,
    /// Whether chroma-subsampled blits are rounded up to even dimensions.
    even_chroma_blits: bool,
    /// Whether an RGBA to RGB rotation or flip into unpadded rows is declined.
    declines_unpadded_rgb_transforms: bool,
    /// Whether a rotation combined with a flip is declined.
    declines_rotation_with_flip: bool,
    /// Whether an `Rgb` destination must start on a
    /// [`RGB_DESTINATION_ALIGN`]-byte boundary of its DMA-BUF.
    aligned_rgb_destinations: bool,
    /// Whether a blit into an `Rgb` destination must cover whole rows of its
    /// image.
    whole_row_rgb_destinations: bool,
    /// The destination formats of an `Rgba` source G2D leads for.
    lead_formats: &'static [PixelFormat],
}

unsafe impl Send for G2DProcessor {}
unsafe impl Sync for G2DProcessor {}

/// The file names of the `libg2d*` libraries mapped into this process. Empty
/// when the process's mappings cannot be read.
fn mapped_g2d_library_names() -> Vec<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let mut names: Vec<String> = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter_map(|path| path.rsplit('/').next())
        .filter(|file| file.starts_with("libg2d"))
        .map(str::to_owned)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The implementation the mapped `libg2d*` file `names` identify
/// (`libg2d-<implementation>.so*`), or `None` when they name none, or more
/// than one.
fn g2d_implementation(names: &[String]) -> Option<&str> {
    let mut implementations = names
        .iter()
        .filter_map(|name| name.strip_prefix("libg2d-"))
        .filter_map(|rest| rest.split('.').next());
    let first = implementations.next()?;
    implementations.all(|other| other == first).then_some(first)
}

/// Whether the mapped `libg2d*` file `names` identify `implementation`, or
/// identify no single implementation.
fn may_be_g2d_implementation(names: &[String], implementation: &str) -> bool {
    g2d_implementation(names).is_none_or(|found| found == implementation)
}

/// The destination formats auto mode tries G2D for before OpenGL, given the
/// mapped `libg2d*` file `names`: `Rgb`, `Rgba` and `Bgra` for libg2d-viv,
/// `Rgb` for libg2d-dpu, and none otherwise.
fn lead_formats(names: &[String]) -> &'static [PixelFormat] {
    match g2d_implementation(names) {
        Some("viv") => &[PixelFormat::Rgb, PixelFormat::Rgba, PixelFormat::Bgra],
        Some("dpu") => &[PixelFormat::Rgb],
        _ => &[],
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/326
/// Whether chroma-subsampled blits need even dimensions, given the mapped
/// `libg2d*` file `names`: `true` for libg2d-dpu, and when no name tells the
/// implementation apart.
fn needs_even_chroma_blits(names: &[String]) -> bool {
    may_be_g2d_implementation(names, "dpu")
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/360
/// Whether an RGBA to RGB rotation or flip into unpadded rows is declined,
/// given the mapped `libg2d*` file `names`: `true` for libg2d-viv, and when no
/// name tells the implementation apart.
fn declines_unpadded_rgb_transforms(names: &[String]) -> bool {
    may_be_g2d_implementation(names, "viv")
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/361
/// Whether a rotation combined with a flip is declined, given the mapped
/// `libg2d*` file `names`: `true` for libg2d-dpu, and when no name tells the
/// implementation apart.
fn declines_rotation_with_flip(names: &[String]) -> bool {
    may_be_g2d_implementation(names, "dpu")
}

/// The byte alignment libg2d-viv requires of an `Rgb` destination's start.
const RGB_DESTINATION_ALIGN: usize = 64;

/// Whether an `Rgb` destination must start on a [`RGB_DESTINATION_ALIGN`]-byte
/// boundary, given the mapped `libg2d*` file `names`: `true` for libg2d-viv,
/// and when no name tells the implementation apart.
fn needs_aligned_rgb_destinations(names: &[String]) -> bool {
    may_be_g2d_implementation(names, "viv")
}

/// Whether a blit into the `Rgb` image `dst` at `dst_rect` (`None`: all of
/// `dst`) starts off a [`RGB_DESTINATION_ALIGN`]-byte boundary of its buffer.
fn is_unaligned_rgb_destination(dst: &TensorDyn, dst_rect: Option<crate::Rect>) -> bool {
    if dst.format() != Some(PixelFormat::Rgb) {
        return false;
    }
    let stride = dst.effective_row_stride().unwrap_or(0);
    let shift = dst_rect.map_or(0, |r| r.top * stride + r.left * 3);
    !(dst.plane_offset().unwrap_or(0) + shift).is_multiple_of(RGB_DESTINATION_ALIGN)
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/363
/// Whether a blit into an `Rgb` destination must cover whole rows of its
/// image, given the mapped `libg2d*` file `names`: `true` for libg2d-viv, and
/// when no name tells the implementation apart.
fn needs_whole_row_rgb_destinations(names: &[String]) -> bool {
    may_be_g2d_implementation(names, "viv")
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/363
/// Whether a blit into the `Rgb` image `dst` at `dst_rect` (`None`: all of
/// `dst`) covers less than whole rows of the image `dst` belongs to: it starts
/// right of column 0, or is narrower than the image's visible width.
fn is_partial_row_rgb_destination(dst: &TensorDyn, dst_rect: Option<crate::Rect>) -> bool {
    let (Some(PixelFormat::Rgb), Some(dst_w)) = (dst.format(), dst.width()) else {
        return false;
    };
    let (left, width) = dst_rect.map_or((0, dst_w), |r| (r.left, r.width));
    let (x, image_w) = dst
        .view_origin()
        .map_or((0, dst_w), |o| (o.x, o.parent_width));
    x + left != 0 || width != image_w
}

/// Whether a G2D leading for `lead_formats` leads for a `format`/`dtype`
/// destination in `memory`: a `u8` or `i8` DMA-BUF in one of the formats.
fn leads_into(
    lead_formats: &[PixelFormat],
    memory: TensorMemory,
    format: PixelFormat,
    dtype: DType,
) -> bool {
    memory == TensorMemory::DmaBuf
        && matches!(dtype, DType::U8 | DType::I8)
        && lead_formats.contains(&format)
}

/// Whether a G2D leading for `lead_formats` leads for converting `src` into
/// `dst` under `options`: a `u8` `Rgba` DMA-BUF source into a destination
/// [`leads_into`] covers, without resizing.
fn leads_with(
    lead_formats: &[PixelFormat],
    src: &TensorDyn,
    dst: &TensorDyn,
    options: &crate::ConvertOptions,
) -> bool {
    let (Some(src_w), Some(src_h), Some(dst_w), Some(dst_h), Some(dst_fmt)) = (
        src.width(),
        src.height(),
        dst.width(),
        dst.height(),
        dst.format(),
    ) else {
        return false;
    };
    src.format() == Some(PixelFormat::Rgba)
        && src.dtype() == DType::U8
        && src.memory() == TensorMemory::DmaBuf
        && leads_into(lead_formats, dst.memory(), dst_fmt, dst.dtype())
        && options
            .get_crop()
            .resolve(src_w, src_h, dst_w, dst_h, options.get_placement())
            .is_ok_and(|crop| !crop.resizes((src_w, src_h), (dst_w, dst_h), options.get_rotation()))
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/325
/// Serializes `g2d_open` and `g2d_close` across the process.
static G2D_LIFECYCLE: std::sync::Mutex<()> = std::sync::Mutex::new(());

// known-issue: https://github.com/EdgeFirstAI/hal/issues/325
/// Works around libg2d: the OpenCL helper threads `g2d_open` starts outlive `g2d_close`. Loads
/// [`G2D_LIBRARY`] once per process with `RTLD_NODELETE` and leaks the handle, so no `dlclose`
/// leaves those threads in unmapped code. Does nothing if the library is absent.
fn keep_g2d_library_loaded() {
    static LOADED: std::sync::Once = std::sync::Once::new();
    LOADED.call_once(|| {
        // SAFETY: loading runs the library's initializers, as `G2D::new` does.
        let lib = unsafe {
            libloading::os::unix::Library::open(
                Some(G2D_LIBRARY),
                libc::RTLD_LAZY | libc::RTLD_NODELETE,
            )
        };
        if let Ok(lib) = lib {
            std::mem::forget(lib);
        }
    });
}

impl Drop for G2DProcessor {
    // known-issue: https://github.com/EdgeFirstAI/hal/issues/325
    fn drop(&mut self) {
        let _lifecycle = (!edgefirst_tensor::known_issue::workaround_part_off(325, "lock"))
            .then(|| G2D_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: `g2d` is dropped once, here, and not used afterwards.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.g2d) };
    }
}

impl G2DProcessor {
    /// Creates a new G2DConverter instance.
    ///
    /// Each `convert()` call programs the colorspace matrix from the resolved
    /// colorimetry of the YUV side of that conversion. Full-range YUV and
    /// BT.2020 conversions are declined.
    pub fn new() -> Result<Self> {
        let g2d = {
            // known-issue: https://github.com/EdgeFirstAI/hal/issues/325
            let _lifecycle = (!edgefirst_tensor::known_issue::workaround_part_off(325, "lock"))
                .then(|| G2D_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner()));
            if !edgefirst_tensor::known_issue::workaround_part_off(325, "pin") {
                keep_g2d_library_loaded();
            }
            G2D::new(G2D_LIBRARY)?
        };
        let names = mapped_g2d_library_names();
        let mut processor = Self {
            g2d: std::mem::ManuallyDrop::new(g2d),
            interpolation: crate::Interpolation::default(),
            soft_declines: true,
            even_chroma_blits: needs_even_chroma_blits(&names),
            declines_unpadded_rgb_transforms: declines_unpadded_rgb_transforms(&names),
            declines_rotation_with_flip: declines_rotation_with_flip(&names),
            aligned_rgb_destinations: needs_aligned_rgb_destinations(&names),
            whole_row_rgb_destinations: needs_whole_row_rgb_destinations(&names),
            lead_formats: lead_formats(&names),
        };
        // Initial matrix; every `convert()` programs its own.
        processor.g2d.set_bt601_colorspace()?;

        log::debug!(
            "G2DConverter created with version {:?}",
            processor.g2d.version()
        );
        Ok(processor)
    }

    /// Whether G2D returns `NotSupported` for conversions the CPU runs exactly,
    /// so a caller with a CPU fallback can take them. On by default. With it
    /// off, a YUV-to-YUV conversion into an untagged destination whose
    /// colorimetry would differ from the source's is written in the source's
    /// colorimetry and tagged with it.
    pub fn set_soft_declines(&mut self, enabled: bool) {
        self.soft_declines = enabled;
    }

    /// Test hook: whether soft declines apply.
    #[cfg(test)]
    pub(crate) fn soft_declines(&self) -> bool {
        self.soft_declines
    }

    /// Sets how resizing converts resample (see [`crate::Interpolation`]).
    /// Under [`crate::Interpolation::Nearest`] G2D declines converts that
    /// resize.
    pub fn set_interpolation(&mut self, mode: crate::Interpolation) {
        self.interpolation = mode;
    }

    /// Whether auto mode tries G2D before OpenGL for a `format`/`dtype`
    /// destination in `memory`, for some source.
    pub(crate) fn leads_into(
        &self,
        memory: TensorMemory,
        format: PixelFormat,
        dtype: DType,
    ) -> bool {
        memory == TensorMemory::DmaBuf
            && matches!(dtype, DType::U8 | DType::I8)
            && self.lead_formats.contains(&format)
    }

    /// Whether auto mode tries G2D before OpenGL for converting `src` into
    /// `dst` under `options` (see [`leads_with`]), excluding an `Rgb`
    /// destination this library declines.
    pub(crate) fn leads(
        &self,
        src: &TensorDyn,
        dst: &TensorDyn,
        options: &crate::ConvertOptions,
    ) -> bool {
        leads_with(self.lead_formats, src, dst, options)
            && self.rgb_destination_decline(dst, None).is_none()
    }

    /// The reason an `Rgb` destination `dst`, blitted at `dst_rect` (`None`:
    /// all of `dst`), is declined, or `None` when it is not.
    fn rgb_destination_decline(
        &self,
        dst: &TensorDyn,
        dst_rect: Option<crate::Rect>,
    ) -> Option<String> {
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/363
        if self.whole_row_rgb_destinations
            && is_partial_row_rgb_destination(dst, dst_rect)
            && !edgefirst_tensor::known_issue::workaround_off(363)
        {
            return Some(
                "G2D: libg2d-viv writes RGB rows out to the row pitch; a destination \
                 narrower than whole rows of its image goes to GL/CPU"
                    .into(),
            );
        }
        if self.aligned_rgb_destinations && is_unaligned_rgb_destination(dst, dst_rect) {
            return Some(format!(
                "G2D: libg2d-viv refuses an RGB destination that does not start on a \
                 {RGB_DESTINATION_ALIGN}-byte boundary"
            ));
        }
        None
    }

    /// Returns the G2D library version as defined by _G2D_VERSION in the shared
    /// library.
    pub fn version(&self) -> g2d_sys::Version {
        self.g2d.version()
    }

    fn convert_impl(
        &mut self,
        src_dyn: &TensorDyn,
        dst_dyn: &mut TensorDyn,
        rotation: Rotation,
        flip: Flip,
        crop: ResolvedCrop,
    ) -> Result<()> {
        let _span = tracing::trace_span!(
            "image.convert.g2d",
            src_fmt = ?src_dyn.format(),
            dst_fmt = ?dst_dyn.format(),
        )
        .entered();
        if log::log_enabled!(log::Level::Trace) {
            log::trace!(
                "G2D convert: {:?}({:?}/{:?}) → {:?}({:?}/{:?})",
                src_dyn.format(),
                src_dyn.dtype(),
                src_dyn.memory(),
                dst_dyn.format(),
                dst_dyn.dtype(),
                dst_dyn.memory(),
            );
        }

        if src_dyn.dtype() != DType::U8 {
            return Err(Error::NotSupported(
                "G2D only supports u8 source tensors".to_string(),
            ));
        }
        let is_int8_dst = dst_dyn.dtype() == DType::I8;
        if dst_dyn.dtype() != DType::U8 && !is_int8_dst {
            return Err(Error::NotSupported(
                "G2D only supports u8 or i8 destination tensors".to_string(),
            ));
        }

        let src_fmt = src_dyn.format().ok_or(Error::NotAnImage)?;
        let dst_fmt = dst_dyn.format().ok_or(Error::NotAnImage)?;

        if !g2d_supports(src_fmt, dst_fmt) {
            return Err(Error::NotSupported(format!(
                "G2D does not support {src_fmt} to {dst_fmt} conversion"
            )));
        }
        require_post_pass_access(dst_dyn, &crop)?;
        if let Some(why) = self.rgb_destination_decline(dst_dyn, crop.dst_rect) {
            return Err(Error::NotSupported(why));
        }
        let transformed = rotation != Rotation::None || flip != Flip::None;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/360
        if self.declines_unpadded_rgb_transforms
            && transformed
            && (src_fmt, dst_fmt) == (PixelFormat::Rgba, PixelFormat::Rgb)
            && dst_dyn.effective_row_stride() == dst_dyn.width().map(|w| w * 3)
            && !edgefirst_tensor::known_issue::workaround_off(360)
        {
            return Err(Error::NotSupported(
                "G2D: libg2d-viv does not rotate or flip RGBA into unpadded RGB rows; \
                 deferring to GL/CPU"
                    .into(),
            ));
        }
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/361
        if self.declines_rotation_with_flip
            && rotation != Rotation::None
            && flip != Flip::None
            && !edgefirst_tensor::known_issue::workaround_off(361)
        {
            return Err(Error::NotSupported(
                "G2D: libg2d-dpu does not combine a rotation with a flip; deferring to GL/CPU"
                    .into(),
            ));
        }

        // ── Per-conversion colorspace matrix ─────────────────────────
        // Programs the matrix for the colorimetry of the YUV side of this
        // conversion: the source for YUV→RGB, the destination for RGB→YUV.
        // RGB→RGB leaves the matrix untouched. Full-range YUV and BT.2020 are
        // declined.
        // A YUV→YUV pair is written in the source's coding. When the
        // destination's coding differs, a tagged destination is declined, and
        // an untagged one is declined while soft declines are on, otherwise
        // tagged with the source's colorimetry after the blit.
        let src_is_yuv = src_fmt.is_yuv();
        let dst_is_yuv = dst_fmt.is_yuv();
        let mut dst_tag = None;
        if src_is_yuv && dst_is_yuv {
            let src_cm = effective_colorimetry(src_dyn);
            if !same_yuv_coding(&src_cm, &effective_colorimetry(dst_dyn)) {
                if dst_dyn.colorimetry().is_some() || self.soft_declines {
                    return Err(Error::NotSupported(format!(
                        "G2D cannot convert {src_fmt} to {dst_fmt} between different colorimetries"
                    )));
                }
                dst_tag = Some(src_cm);
            }
        }
        if src_is_yuv || dst_is_yuv {
            let cm = if src_is_yuv {
                effective_colorimetry(src_dyn)
            } else {
                effective_colorimetry(dst_dyn)
            };
            if !g2d_can_handle(&cm, true) {
                return Err(Error::NotSupported(format!(
                    "G2D cannot express colorimetry {:?}/{:?} (matrix-only, \
                     no range control, no BT.2020)",
                    cm.encoding, cm.range
                )));
            }
            match cm.encoding {
                Some(ColorEncoding::Bt601) => self.g2d.set_bt601_colorspace()?,
                Some(ColorEncoding::Bt709) => self.g2d.set_bt709_colorspace()?,
                // Any other encoding uses the BT.709 matrix.
                _ => self.g2d.set_bt709_colorspace()?,
            }
        }

        let src = src_dyn.as_typed::<u8>().unwrap();
        // An i8 destination is blitted as u8; the XOR 0x80 post-pass follows
        // the blit.
        let dst = if is_int8_dst {
            // SAFETY: `Tensor<i8>` and `Tensor<u8>` have identical memory layout.
            // The reinterpreted reference does not outlive `dst_dyn` and is not
            // stored.
            let i8_tensor = dst_dyn.as_typed_mut::<i8>().unwrap();
            unsafe { &mut *(i8_tensor as *mut Tensor<i8> as *mut Tensor<u8>) }
        } else {
            dst_dyn.as_typed_mut::<u8>().unwrap()
        };

        let mut src_surface = tensor_to_g2d_surface(src)?;
        let mut dst_surface = tensor_to_g2d_surface(dst)?;

        src_surface.rot = match flip {
            Flip::None => g2d_sys::g2d_rotation_G2D_ROTATION_0,
            Flip::Vertical => g2d_sys::g2d_rotation_G2D_FLIP_V,
            Flip::Horizontal => g2d_sys::g2d_rotation_G2D_FLIP_H,
        };

        dst_surface.rot = match rotation {
            Rotation::None => g2d_sys::g2d_rotation_G2D_ROTATION_0,
            Rotation::Clockwise90 => g2d_sys::g2d_rotation_G2D_ROTATION_90,
            Rotation::Rotate180 => g2d_sys::g2d_rotation_G2D_ROTATION_180,
            Rotation::CounterClockwise90 => g2d_sys::g2d_rotation_G2D_ROTATION_270,
        };

        if let Some(crop_rect) = crop.src_rect {
            src_surface.left = crop_rect.left as i32;
            src_surface.top = crop_rect.top as i32;
            src_surface.right = (crop_rect.left + crop_rect.width) as i32;
            src_surface.bottom = (crop_rect.top + crop_rect.height) as i32;
        }

        let dst_w = dst.width().unwrap();
        let dst_h = dst.height().unwrap();

        // Clears the destination with the letterbox color before blitting the
        // image into the sub-region. `g2d_clear` does not take
        // 3-byte-per-pixel formats; those are filled on the CPU after the blit.
        let needs_clear = fills_border(&crop, dst_w, dst_h);

        if needs_clear && dst_fmt != PixelFormat::Rgb {
            if let Some(dst_color) = crop.dst_color {
                let start = Instant::now();
                self.g2d.clear(&mut dst_surface, dst_color)?;
                log::trace!("g2d clear takes {:?}", start.elapsed());
            }
        }

        if let Some(crop_rect) = crop.dst_rect {
            // The stride is in pixels; times bytes-per-pixel (channels() for u8
            // data) gives the byte offset.
            dst_surface.planes[0] += ((crop_rect.top * dst_surface.stride as usize
                + crop_rect.left)
                * dst_fmt.channels()) as u64;

            dst_surface.right = crop_rect.width as i32;
            dst_surface.bottom = crop_rect.height as i32;
            dst_surface.width = crop_rect.width as i32;
            dst_surface.height = crop_rect.height as i32;
        }

        // known-issue: https://github.com/EdgeFirstAI/hal/issues/326
        // ── i.MX95 DPU even-dimension workaround ──────────────────────────
        // On libg2d-dpu, when either side is a chroma-subsampled YUV format,
        // both blit rectangles are rounded up to even on each subsampled axis.
        // The width pad writes one extra destination column and the height pad
        // one extra destination row, each applied only when the destination
        // owns it; otherwise G2D declines.
        let (sx_src, sy_src) = chroma_subsample_shifts(src_fmt);
        let (sx_dst, sy_dst) = chroma_subsample_shifts(dst_fmt);
        let pad_w = (sx_src | sx_dst) > 0;
        let pad_h = (sy_src | sy_dst) > 0;
        if (pad_w || pad_h)
            && self.even_chroma_blits
            && !edgefirst_tensor::known_issue::workaround_off(326)
        {
            check_even_chroma_geometry(
                (sx_src > 0, sy_src > 0),
                (sx_dst > 0, sy_dst > 0),
                (src_surface.left, src_surface.top),
                crop.dst_rect.map(|r| (r.left as i32, r.top as i32)),
                (src_surface.right, src_surface.bottom),
                (dst_surface.right, dst_surface.bottom),
                transformed,
            )?;
            // SAFETY: `sysconf` reads a system constant.
            let page = match unsafe { libc::sysconf(libc::_SC_PAGESIZE) } {
                n if n > 0 => n as usize,
                _ => 4096,
            };
            check_even_chroma_padding(
                dst_fmt,
                pad_w,
                pad_h,
                &PaddedDestination {
                    right: dst_surface.right,
                    bottom: dst_surface.bottom,
                    stride: dst_surface.stride,
                    rows: dst_h,
                    base: dst.plane_offset().unwrap_or(0),
                    page,
                    whole: crop.dst_rect.is_none() && !dst.is_view(),
                },
            )?;
            if pad_w {
                src_surface.right = even(src_surface.right);
                src_surface.width = even(src_surface.width);
                dst_surface.right = even(dst_surface.right);
                dst_surface.width = even(dst_surface.width);
            }
            if pad_h {
                src_surface.bottom = even(src_surface.bottom);
                src_surface.height = even(src_surface.height);
                dst_surface.bottom = even(dst_surface.bottom);
                dst_surface.height = even(dst_surface.height);
            }
        }

        log::trace!("G2D blit: {src_fmt}→{dst_fmt} int8={is_int8_dst}");
        self.g2d.blit(&src_surface, &dst_surface)?;
        self.g2d.finish()?;
        log::trace!("G2D blit complete");

        // CPU fill for RGB888.
        if needs_clear && dst_fmt == PixelFormat::Rgb {
            if let (Some(dst_color), Some(dst_rect)) = (crop.dst_color, crop.dst_rect) {
                let start = Instant::now();
                CPUProcessor::fill_image_outside_crop_u8(dst, dst_color, dst_rect, true)?;
                log::trace!("cpu fill takes {:?}", start.elapsed());
            }
        }

        // Applies XOR 0x80 for int8 output (u8→i8 bias conversion), confined to
        // each row's pixel bytes.
        if is_int8_dst {
            let start = Instant::now();
            crate::cpu::apply_int8_xor_bias_rows(dst, dst_fmt)?;
            log::trace!("g2d int8 XOR 0x80 post-pass takes {:?}", start.elapsed());
        }

        if dst_tag.is_some() {
            dst_dyn.set_colorimetry(dst_tag);
        }
        Ok(())
    }
}

impl ImageProcessorTrait for G2DProcessor {
    fn convert(
        &mut self,
        src: &TensorDyn,
        dst: &mut TensorDyn,
        options: Option<crate::ConvertOptions>,
    ) -> Result<()> {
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
        if crate::options::output_map_for(&options, dst, crop.dst_rect.is_some())?.is_some() {
            return Err(Error::NotSupported(
                "G2D does not normalize or quantize; GL or CPU maps the output".into(),
            ));
        }
        if options
            .get_interpolation()
            .unwrap_or(self.interpolation)
            .supported()
            == crate::Interpolation::Nearest
            && crop.resizes(
                (src.width().unwrap_or(0), src.height().unwrap_or(0)),
                (dst.width().unwrap_or(0), dst.height().unwrap_or(0)),
                rotation,
            )
        {
            return Err(Error::NotSupported(
                "G2D scales with a fixed filter; Interpolation::Nearest resizes elsewhere".into(),
            ));
        }
        self.convert_impl(src, dst, rotation, flip, crop)?;
        tag_yuv_destination(dst);
        Ok(())
    }

    fn draw_decoded_masks(
        &mut self,
        dst: &mut TensorDyn,
        detect: &[crate::DetectBox],
        segmentation: &[crate::Segmentation],
        overlay: crate::MaskOverlay<'_>,
    ) -> Result<()> {
        // G2D produces the frame (background or cleared canvas) only;
        // detections return `NotImplemented`.
        if !detect.is_empty() || !segmentation.is_empty() {
            return Err(Error::NotImplemented(
                "G2D does not support drawing detection or segmentation overlays".to_string(),
            ));
        }
        draw_empty_frame_g2d(&mut self.g2d, dst, overlay.background)
    }

    fn draw_proto_masks(
        &mut self,
        dst: &mut TensorDyn,
        detect: &[crate::DetectBox],
        _proto_data: &crate::ProtoData,
        overlay: crate::MaskOverlay<'_>,
    ) -> Result<()> {
        // G2D handles empty-detection frames only.
        if !detect.is_empty() {
            return Err(Error::NotImplemented(
                "G2D does not support drawing detection or segmentation overlays".to_string(),
            ));
        }
        draw_empty_frame_g2d(&mut self.g2d, dst, overlay.background)
    }

    fn set_class_colors(&mut self, _: &[[u8; 4]]) -> Result<()> {
        Err(Error::NotImplemented(
            "G2D does not support setting colors for rendering detection or segmentation overlays"
                .to_string(),
        ))
    }

    fn set_box_line_width(&mut self, _: u32) -> Result<()> {
        Err(Error::NotImplemented(
            "G2D does not support setting the box line width for rendering detection overlays"
                .to_string(),
        ))
    }
}

/// Produce the zero-detection frame on `dst` using G2D hardware ops.
///
/// `background == None` → `g2d_clear(dst, 0x00000000)`: fills the
/// destination with transparent black.
///
/// `background == Some(bg)` → `g2d_blit(bg → dst)`: a 1:1 same-format
/// copy of bg into dst.
///
/// Both paths `finish()` before returning.
fn draw_empty_frame_g2d(
    g2d: &mut G2D,
    dst_dyn: &mut TensorDyn,
    background: Option<&TensorDyn>,
) -> Result<()> {
    if dst_dyn.dtype() != DType::U8 {
        return Err(Error::NotSupported(
            "G2D only supports u8 destination tensors".to_string(),
        ));
    }
    let dst = dst_dyn.as_typed_mut::<u8>().ok_or(Error::NotAnImage)?;

    // The destination must be DMA memory.
    if TensorTrait::memory(dst) != TensorMemory::DmaBuf {
        return Err(Error::NotImplemented(
            "g2d only supports Dma memory".to_string(),
        ));
    }

    let mut dst_surface = tensor_to_g2d_surface(dst)?;

    match background {
        None => {
            // No background: hardware clear to transparent black.
            let start = Instant::now();
            g2d.clear(&mut dst_surface, [0, 0, 0, 0])?;
            g2d.finish()?;
            log::trace!("g2d clear (empty frame) takes {:?}", start.elapsed());
        }
        Some(bg_dyn) => {
            // Background: hardware blit bg → dst, after checking that shape
            // and format match.
            if bg_dyn.shape() != dst.shape() {
                return Err(Error::InvalidShape(
                    "background shape does not match dst".into(),
                ));
            }
            if bg_dyn.format() != dst.format() {
                return Err(Error::InvalidShape(
                    "background pixel format does not match dst".into(),
                ));
            }
            if bg_dyn.dtype() != DType::U8 {
                return Err(Error::NotSupported(
                    "G2D only supports u8 background tensors".to_string(),
                ));
            }
            let bg = bg_dyn.as_typed::<u8>().ok_or(Error::NotAnImage)?;
            // The background must be DMA memory.
            if TensorTrait::memory(bg) != TensorMemory::DmaBuf {
                return Err(Error::NotImplemented(
                    "g2d background must be Dma-backed".to_string(),
                ));
            }
            let src_surface = tensor_to_g2d_surface(bg)?;
            let start = Instant::now();
            g2d.blit(&src_surface, &dst_surface)?;
            g2d.finish()?;
            log::trace!("g2d blit (bg→dst) takes {:?}", start.elapsed());
        }
    }
    Ok(())
}

/// `v` rounded up to even.
fn even(v: i32) -> i32 {
    v + (v & 1)
}

/// The destination of a blit whose rectangles are rounded up to even.
struct PaddedDestination {
    /// Right edge of the destination rectangle, in pixels.
    right: i32,
    /// Bottom edge of the destination rectangle, in rows.
    bottom: i32,
    /// Row stride of the destination surface, in pixels.
    stride: i32,
    /// Rows of the destination image.
    rows: usize,
    /// Byte offset of the destination image in its DMA buffer.
    base: usize,
    /// Page size, in bytes.
    page: usize,
    /// Whether the blit targets a whole image: no destination rectangle and
    /// no view.
    whole: bool,
}

/// Checks that `dst` owns the extra column (`pad_w`) and row (`pad_h`) an
/// even-rounded blit into it writes.
///
/// # Errors
///
/// [`Error::NotSupported`] when the blit needs an extra row and `dst` is not
/// a whole image or the row lies past its page-rounded mapping, or when it
/// needs an extra column and `dst` is not a whole image or the column lies
/// past its row stride.
// known-issue: https://github.com/EdgeFirstAI/hal/issues/326
/// Checks a blit's geometry against what the even-dimension padding can fix.
///
/// `src_sub` and `dst_sub` say which axes (x, y) of each side are
/// chroma-subsampled. `src_origin` and `dst_origin` are the blit rectangles'
/// top-left corners (`None` for a whole destination), `src_end` and `dst_end`
/// their right and bottom edges, and `transformed` whether the blit rotates
/// or flips.
///
/// # Errors
///
/// [`Error::NotSupported`] when an origin is odd on a subsampled axis of its
/// side, or when an edge is odd on an axis subsampled on either side and the
/// blit rotates or flips.
fn check_even_chroma_geometry(
    src_sub: (bool, bool),
    dst_sub: (bool, bool),
    src_origin: (i32, i32),
    dst_origin: Option<(i32, i32)>,
    src_end: (i32, i32),
    dst_end: (i32, i32),
    transformed: bool,
) -> Result<()> {
    let odd = |v: i32| v % 2 != 0;
    let (dst_left, dst_top) = dst_origin.unwrap_or((0, 0));
    let odd_origin = (src_sub.0 && odd(src_origin.0))
        || (src_sub.1 && odd(src_origin.1))
        || (dst_sub.0 && odd(dst_left))
        || (dst_sub.1 && odd(dst_top));
    if odd_origin {
        return Err(Error::NotSupported(
            "G2D: a chroma-subsampled blit rectangle starts at an odd pixel, which the \
             i.MX95 DPU even-dimension workaround cannot pad; deferring to GL/CPU"
                .into(),
        ));
    }
    let (sub_x, sub_y) = (src_sub.0 || dst_sub.0, src_sub.1 || dst_sub.1);
    let odd_end = (sub_x && (odd(src_end.0) || odd(dst_end.0)))
        || (sub_y && (odd(src_end.1) || odd(dst_end.1)));
    if odd_end && transformed {
        return Err(Error::NotSupported(
            "G2D: the i.MX95 DPU even-dimension workaround does not pad a rotated or \
             flipped blit; deferring to GL/CPU"
                .into(),
        ));
    }
    Ok(())
}

fn check_even_chroma_padding(
    dst_fmt: PixelFormat,
    pad_w: bool,
    pad_h: bool,
    dst: &PaddedDestination,
) -> Result<()> {
    if pad_h && even(dst.bottom) != dst.bottom {
        let row_bytes = dst.stride as usize * dst_fmt.channels();
        let mapped = (dst.base + row_bytes * dst.rows).next_multiple_of(dst.page);
        let needed = dst.base + row_bytes * even(dst.bottom) as usize;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/326
        if !dst.whole || needed > mapped {
            return Err(Error::NotSupported(format!(
                "G2D: odd-height {dst_fmt} destination cannot hold the padding \
                 row for the i.MX95 DPU even-dimension workaround; deferring to \
                 GL/CPU"
            )));
        }
    }
    if pad_w && even(dst.right) != dst.right && (!dst.whole || even(dst.right) > dst.stride) {
        return Err(Error::NotSupported(format!(
            "G2D: odd-width {dst_fmt} destination cannot hold the padding \
             column for the i.MX95 DPU even-dimension workaround; deferring to \
             GL/CPU"
        )));
    }
    Ok(())
}

/// Chroma subsampling of `fmt` as `(shift_x, shift_y)` — 1 = half resolution on
/// that axis, 0 = full.
fn chroma_subsample_shifts(fmt: PixelFormat) -> (u32, u32) {
    match fmt.chroma_layout() {
        Some(cl) => (cl.shift_x, cl.shift_y),
        // Packed 4:2:2 (YUYV / VYUY) subsample horizontally; all other packed
        // formats (RGB/RGBA/BGRA/Grey) are full-resolution.
        None if matches!(fmt, PixelFormat::Yuyv | PixelFormat::Vyuy) => (1, 0),
        None => (0, 0),
    }
}

/// Build a `G2DSurface` from a `Tensor<u8>` that carries pixel-format metadata.
///
/// The tensor must be backed by DMA memory and must have a pixel format set.
fn tensor_to_g2d_surface(img: &Tensor<u8>) -> Result<G2DSurface> {
    let fmt = img.format().ok_or(Error::NotAnImage)?;
    let fd = img
        .dmabuf()
        .map_err(|e| Error::NotImplemented(format!("g2d only supports Dma memory ({e})")))?;
    let phys: G2DPhysical = fd.as_raw_fd().try_into()?;

    // NV12 is a two-plane format: planes[0] = Y plane start, planes[1] = UV
    // plane start. `plane_offset` is the byte offset within the DMA-BUF where
    // pixel data starts and is added to the physical address.
    let base_addr = phys.address();
    let luma_offset = img.plane_offset().unwrap_or(0) as u64;
    let planes = if fmt == PixelFormat::Nv12 {
        if img.is_multiplane() {
            // Multiplane: UV in separate DMA-BUF, get its physical address
            let chroma = img.chroma().unwrap();
            let chroma_fd = chroma.dmabuf().map_err(|e| {
                Error::NotImplemented(format!("g2d multiplane chroma must be DMA-backed ({e})"))
            })?;
            let uv_phys: G2DPhysical = chroma_fd.as_raw_fd().try_into()?;
            let chroma_offset = img.chroma().and_then(|c| c.plane_offset()).unwrap_or(0) as u64;
            [
                base_addr + luma_offset,
                uv_phys.address() + chroma_offset,
                0,
            ]
        } else {
            let w = img.width().unwrap();
            let h = img.height().unwrap();
            let stride = img.effective_row_stride().unwrap_or(w.next_multiple_of(2));
            let uv_offset = (luma_offset as usize + stride * h) as u64;
            [base_addr + luma_offset, base_addr + uv_offset, 0]
        }
    } else {
        [base_addr + luma_offset, 0, 0]
    };

    let w = img.width().unwrap();
    let h = img.height().unwrap();

    // G2D stride is in pixels: `effective_row_stride()` bytes divided by the
    // bytes-per-pixel.
    let stride_pixels = match img.effective_row_stride() {
        Some(s) => {
            let channels = fmt.channels();
            if s % channels != 0 {
                return Err(Error::NotImplemented(
                    "g2d requires row stride to be a multiple of bytes-per-pixel".to_string(),
                ));
            }
            s / channels
        }
        None => w,
    };

    Ok(G2DSurface {
        planes,
        format: g2d_format(fmt)?,
        left: 0,
        top: 0,
        right: w as i32,
        bottom: h as i32,
        stride: stride_pixels as i32,
        width: w as i32,
        height: h as i32,
        blendfunc: 0,
        clrcolor: 0,
        rot: 0,
        global_alpha: 0,
    })
}

#[cfg(test)]
mod g2d_predicate_tests {
    use super::*;
    use edgefirst_tensor::{ColorEncoding, ColorRange, Colorimetry};

    /// A destination on 4096-byte pages starting at byte 0 of its buffer.
    fn padded(right: i32, bottom: i32, stride: i32, whole: bool) -> PaddedDestination {
        PaddedDestination {
            right,
            bottom,
            stride,
            rows: bottom as usize,
            base: 0,
            page: 4096,
            whole,
        }
    }

    /// The `NotSupported` message of a declined padding.
    fn declined(r: Result<()>) -> String {
        match r {
            Err(Error::NotSupported(why)) => why,
            other => panic!("expected NotSupported, got {other:?}"),
        }
    }

    #[test]
    fn even_destinations_need_no_padding() {
        let dst = padded(320, 100, 320, false);
        assert!(check_even_chroma_padding(PixelFormat::Rgba, true, true, &dst).is_ok());
    }

    #[test]
    fn unsubsampled_axes_are_not_checked() {
        let dst = padded(321, 101, 321, false);
        assert!(check_even_chroma_padding(PixelFormat::Rgba, false, false, &dst).is_ok());
    }

    #[test]
    fn an_odd_height_pads_into_the_mapping() {
        // 101 rows of 1280 bytes end 1792 bytes short of a page boundary.
        let dst = padded(320, 101, 320, true);
        assert!(check_even_chroma_padding(PixelFormat::Rgba, false, true, &dst).is_ok());
    }

    #[test]
    fn an_odd_height_declines_past_the_mapping() {
        // 101 rows of 4096 bytes end on a page boundary.
        let dst = padded(1024, 101, 1024, true);
        let why = declined(check_even_chroma_padding(
            PixelFormat::Rgba,
            false,
            true,
            &dst,
        ));
        assert!(why.contains("odd-height"), "{why}");
    }

    #[test]
    fn an_odd_height_counts_the_buffer_offset() {
        // The image starts 1024 bytes into its buffer, so its 101 rows of
        // 1280 bytes end 768 bytes short of a page boundary.
        let dst = PaddedDestination {
            base: 1024,
            ..padded(320, 101, 320, true)
        };
        let why = declined(check_even_chroma_padding(
            PixelFormat::Rgba,
            false,
            true,
            &dst,
        ));
        assert!(why.contains("odd-height"), "{why}");
    }

    #[test]
    fn an_odd_height_declines_on_a_partial_destination() {
        let dst = padded(320, 101, 320, false);
        let why = declined(check_even_chroma_padding(
            PixelFormat::Rgba,
            false,
            true,
            &dst,
        ));
        assert!(why.contains("odd-height"), "{why}");
    }

    #[test]
    fn an_odd_width_pads_into_the_stride() {
        let dst = padded(321, 100, 384, true);
        assert!(check_even_chroma_padding(PixelFormat::Rgba, true, false, &dst).is_ok());
    }

    #[test]
    fn an_odd_width_declines_past_the_stride() {
        let dst = padded(321, 100, 321, true);
        let why = declined(check_even_chroma_padding(
            PixelFormat::Rgba,
            true,
            false,
            &dst,
        ));
        assert!(why.contains("odd-width"), "{why}");
    }

    #[test]
    fn an_odd_width_declines_on_a_partial_destination() {
        let dst = padded(321, 100, 384, false);
        let why = declined(check_even_chroma_padding(
            PixelFormat::Rgba,
            true,
            false,
            &dst,
        ));
        assert!(why.contains("odd-width"), "{why}");
    }

    #[test]
    fn only_the_dpu_library_or_an_unnamed_one_needs_even_chroma_blits() {
        let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert!(needs_even_chroma_blits(&names(&["libg2d-dpu.so.2.6.0"])));
        assert!(!needs_even_chroma_blits(&names(&["libg2d-viv.so.2.6.0"])));
        assert!(!needs_even_chroma_blits(&names(&["libg2d-pxp.so.2.6.0"])));
        assert!(!needs_even_chroma_blits(&names(&[
            "libg2d-viv.so.2.6.0",
            "libg2d.so.2"
        ])));
        assert!(needs_even_chroma_blits(&names(&["libg2d.so.2"])));
        assert!(needs_even_chroma_blits(&[]));
    }

    #[test]
    fn transform_declines_follow_the_mapped_library() {
        let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let viv = names(&["libg2d-viv.so.2.6.0", "libg2d.so.2"]);
        let dpu = names(&["libg2d-dpu.so.2.6.0"]);
        let pxp = names(&["libg2d-pxp.so.2.6.0"]);
        let unnamed = names(&["libg2d.so.2"]);
        assert!(declines_unpadded_rgb_transforms(&viv));
        assert!(!declines_unpadded_rgb_transforms(&dpu));
        assert!(!declines_unpadded_rgb_transforms(&pxp));
        assert!(declines_unpadded_rgb_transforms(&unnamed));
        assert!(!declines_rotation_with_flip(&viv));
        assert!(declines_rotation_with_flip(&dpu));
        assert!(!declines_rotation_with_flip(&pxp));
        assert!(declines_rotation_with_flip(&unnamed));
        assert!(!declines_rotation_with_flip(&names(&["libg2d-dpux.so.1"])));
        let both = names(&["libg2d-dpu.so.2.6.0", "libg2d-viv.so.2.6.0"]);
        assert!(declines_unpadded_rgb_transforms(&both));
        assert!(declines_rotation_with_flip(&both));
    }

    #[test]
    fn g2d_leads_unscaled_rgba_dma_converts_into_its_formats() {
        use crate::{ConvertOptions, Crop, Region};
        if !edgefirst_tensor::is_dma_available() {
            eprintln!("WARNING: SKIPPED: G2D lead rule - no DMA heap");
            return;
        }
        let img = |w, h, format, dtype, memory| {
            TensorDyn::image(
                w,
                h,
                format,
                dtype,
                Some(memory),
                edgefirst_tensor::CpuAccess::ReadWrite,
            )
            .unwrap()
        };
        let dma = TensorMemory::DmaBuf;
        let rgb = [PixelFormat::Rgb];
        let src = img(640, 480, PixelFormat::Rgba, DType::U8, dma);
        let same = img(640, 480, PixelFormat::Rgb, DType::U8, dma);
        let same_i8 = img(640, 480, PixelFormat::Rgb, DType::I8, dma);
        let turned = img(480, 640, PixelFormat::Rgb, DType::U8, dma);
        let square = img(640, 640, PixelFormat::Rgb, DType::U8, dma);
        let small = img(320, 240, PixelFormat::Rgb, DType::U8, dma);
        let plain = ConvertOptions::new();
        let lead = |src: &TensorDyn, dst: &TensorDyn, options: ConvertOptions| {
            leads_with(&rgb, src, dst, &options)
        };

        assert!(lead(&src, &same, plain));
        assert!(lead(&src, &same_i8, plain.flip(crate::Flip::Horizontal)));
        assert!(lead(&src, &turned, plain.rotation(Rotation::Clockwise90)));
        assert!(lead(&src, &square, plain.letterbox([0, 0, 0, 255])));
        let crop = Crop::new().with_source(Some(Region::new(100, 80, 320, 240)));
        assert!(lead(&src, &small, plain.crop(crop)));

        assert!(!lead(&src, &small, plain));
        assert!(!lead(&src, &turned, plain));
        assert!(!leads_with(&[], &src, &same, &plain));
        let rgba_dst = img(640, 480, PixelFormat::Rgba, DType::U8, dma);
        assert!(!lead(&src, &rgba_dst, plain));
        let mem_src = img(640, 480, PixelFormat::Rgba, DType::U8, TensorMemory::Mem);
        assert!(!lead(&mem_src, &same, plain));
        let mem_dst = img(640, 480, PixelFormat::Rgb, DType::U8, TensorMemory::Mem);
        assert!(!lead(&src, &mem_dst, plain));
        let nv12 = img(640, 480, PixelFormat::Nv12, DType::U8, dma);
        assert!(!lead(&nv12, &same, plain));
    }

    #[test]
    fn only_the_viv_library_or_an_unnamed_one_needs_aligned_rgb_destinations() {
        let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert!(needs_aligned_rgb_destinations(&names(&[
            "libg2d-viv.so.2.6.0"
        ])));
        assert!(!needs_aligned_rgb_destinations(&names(&[
            "libg2d-dpu.so.2.6.0"
        ])));
        assert!(!needs_aligned_rgb_destinations(&names(&[
            "libg2d-pxp.so.2.6.0"
        ])));
        assert!(needs_aligned_rgb_destinations(&names(&["libg2d.so.2"])));
        assert!(needs_aligned_rgb_destinations(&[]));
    }

    #[test]
    fn rgb_destinations_off_a_64_byte_boundary_are_unaligned() {
        let image = |format: PixelFormat| {
            TensorDyn::image(
                600,
                400,
                format,
                DType::U8,
                Some(TensorMemory::Mem),
                edgefirst_tensor::CpuAccess::ReadWrite,
            )
            .unwrap()
        };
        let rgb = image(PixelFormat::Rgb);
        let stride = rgb.effective_row_stride().unwrap();
        assert!(!is_unaligned_rgb_destination(&rgb, None));
        assert!(is_unaligned_rgb_destination(
            &rgb,
            Some(crate::Rect::new(100, 0, 400, 400))
        ));
        assert!(!is_unaligned_rgb_destination(
            &rgb,
            Some(crate::Rect::new(64, 0, 472, 400))
        ));
        for (x, y, unaligned) in [
            (0, 0, false),
            (1, 0, true),
            (16, 0, true),
            (64, 0, false),
            (0, 1, stride % 64 != 0),
            (100, 100, true),
        ] {
            let view = rgb.view(crate::Region::new(x, y, 200, 100)).unwrap();
            assert_eq!(view.plane_offset().unwrap_or(0), y * stride + x * 3);
            assert_eq!(
                is_unaligned_rgb_destination(&view, None),
                unaligned,
                "view at ({x}, {y})"
            );
        }
        let rgba = image(PixelFormat::Rgba);
        assert!(!is_unaligned_rgb_destination(
            &rgba.view(crate::Region::new(1, 1, 200, 100)).unwrap(),
            None
        ));
    }

    #[test]
    fn only_the_viv_library_or_an_unnamed_one_needs_whole_row_rgb_destinations() {
        let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert!(needs_whole_row_rgb_destinations(&names(&[
            "libg2d-viv.so.2.6.0"
        ])));
        assert!(!needs_whole_row_rgb_destinations(&names(&[
            "libg2d-dpu.so.2.6.0"
        ])));
        assert!(!needs_whole_row_rgb_destinations(&names(&[
            "libg2d-pxp.so.2.6.0"
        ])));
        assert!(needs_whole_row_rgb_destinations(&names(&["libg2d.so.2"])));
        assert!(needs_whole_row_rgb_destinations(&[]));
    }

    #[test]
    fn rgb_destinations_narrower_than_whole_rows_are_partial() {
        let image = |format: PixelFormat| {
            TensorDyn::image(
                600,
                400,
                format,
                DType::U8,
                Some(TensorMemory::Mem),
                edgefirst_tensor::CpuAccess::ReadWrite,
            )
            .unwrap()
        };
        let rgb = image(PixelFormat::Rgb);
        assert!(!is_partial_row_rgb_destination(&rgb, None));
        assert!(!is_partial_row_rgb_destination(
            &rgb,
            Some(crate::Rect::new(0, 100, 600, 200))
        ));
        assert!(is_partial_row_rgb_destination(
            &rgb,
            Some(crate::Rect::new(100, 0, 400, 400))
        ));
        assert!(is_partial_row_rgb_destination(
            &rgb,
            Some(crate::Rect::new(0, 0, 599, 400))
        ));
        for (x, y, w, partial) in [
            (0, 100, 600, false),
            (0, 0, 200, true),
            (64, 300, 200, true),
            (64, 0, 536, true),
        ] {
            let view = rgb.view(crate::Region::new(x, y, w, 100)).unwrap();
            assert_eq!(
                is_partial_row_rgb_destination(&view, None),
                partial,
                "view at ({x}, {y}), {w} wide"
            );
        }
        let band = rgb.view(crate::Region::new(0, 100, 600, 200)).unwrap();
        assert!(is_partial_row_rgb_destination(
            &band,
            Some(crate::Rect::new(10, 0, 580, 200))
        ));
        let rgba = image(PixelFormat::Rgba);
        assert!(!is_partial_row_rgb_destination(
            &rgba.view(crate::Region::new(1, 1, 200, 100)).unwrap(),
            None
        ));
    }

    #[test]
    fn lead_formats_follow_the_mapped_library() {
        let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        assert_eq!(
            lead_formats(&names(&["libg2d-viv.so.2.6.0", "libg2d.so.2"])),
            &[PixelFormat::Rgb, PixelFormat::Rgba, PixelFormat::Bgra]
        );
        assert_eq!(
            lead_formats(&names(&["libg2d-dpu.so.2.6.0"])),
            &[PixelFormat::Rgb]
        );
        assert!(lead_formats(&names(&["libg2d-pxp.so.2.6.0"])).is_empty());
        assert!(lead_formats(&names(&["libg2d.so.2"])).is_empty());
        assert!(lead_formats(&names(&["libg2d-dpu.so.2", "libg2d-viv.so.2"])).is_empty());
        assert!(lead_formats(&[]).is_empty());
    }

    #[test]
    fn even_chroma_geometry_declines_odd_origins_and_padded_transforms() {
        let nv12 = (true, true);
        let rgb = (false, false);
        let check = |origin, end, transformed| {
            check_even_chroma_geometry(nv12, rgb, origin, None, end, end, transformed)
        };
        assert!(check((320, 40), (960, 680), false).is_ok());
        assert!(check((320, 40), (960, 680), true).is_ok());
        assert!(check((0, 0), (65, 64), false).is_ok());
        assert!(matches!(
            check((321, 40), (922, 440), false),
            Err(Error::NotSupported(_))
        ));
        assert!(matches!(
            check((320, 41), (920, 441), false),
            Err(Error::NotSupported(_))
        ));
        assert!(matches!(
            check((0, 0), (65, 64), true),
            Err(Error::NotSupported(_))
        ));
        assert!(matches!(
            check((0, 0), (64, 63), true),
            Err(Error::NotSupported(_))
        ));

        let yuyv = (true, false);
        assert!(check_even_chroma_geometry(
            rgb,
            yuyv,
            (0, 0),
            Some((3, 1)),
            (64, 64),
            (64, 64),
            false
        )
        .is_err());
        assert!(check_even_chroma_geometry(
            rgb,
            yuyv,
            (1, 1),
            Some((2, 1)),
            (64, 63),
            (64, 63),
            true
        )
        .is_ok());
    }

    #[test]
    fn g2d_declines_full_range_and_bt2020_yuv() {
        let full = Colorimetry::default()
            .with_range(ColorRange::Full)
            .with_encoding(ColorEncoding::Bt709);
        let lim = Colorimetry::default()
            .with_range(ColorRange::Limited)
            .with_encoding(ColorEncoding::Bt709);
        let bt2020 = Colorimetry::default()
            .with_range(ColorRange::Limited)
            .with_encoding(ColorEncoding::Bt2020);
        assert!(!g2d_can_handle(&full, true)); // full-range YUV → decline
        assert!(g2d_can_handle(&lim, true)); // limited 709 YUV → ok
        assert!(!g2d_can_handle(&bt2020, true)); // BT.2020 → decline
        assert!(g2d_can_handle(&full, false)); // no YUV side → rule N/A → ok
    }

    #[test]
    fn post_pass_access_covers_the_int8_bias_and_the_rgb_border() {
        use edgefirst_tensor::CpuAccess;
        let pass = g2d_post_pass_access;
        assert_eq!(
            pass(PixelFormat::Rgba, DType::I8, false),
            CpuAccess::ReadWrite
        );
        assert_eq!(
            pass(PixelFormat::Rgb, DType::I8, true),
            CpuAccess::ReadWrite
        );
        assert_eq!(pass(PixelFormat::Rgb, DType::U8, false), CpuAccess::None);
        assert_eq!(pass(PixelFormat::Rgba, DType::U8, true), CpuAccess::None);
        let dma = TensorMemory::DmaBuf;
        assert_eq!(
            dst_cpu_access(dma, PixelFormat::Bgra, DType::I8),
            Some(CpuAccess::ReadWrite)
        );
        assert_eq!(
            dst_cpu_access(dma, PixelFormat::Rgba, DType::U8),
            Some(CpuAccess::None)
        );
        assert_eq!(dst_cpu_access(dma, PixelFormat::Nv12, DType::U8), None);
        assert_eq!(dst_cpu_access(dma, PixelFormat::Rgba, DType::F32), None);
        assert_eq!(
            dst_cpu_access(TensorMemory::Mem, PixelFormat::Rgba, DType::U8),
            None
        );
        assert!(g2d_supports(PixelFormat::Nv12, PixelFormat::Rgb));
        assert!(!g2d_supports(PixelFormat::Bgra, PixelFormat::Rgba));
        assert!(!g2d_supports(PixelFormat::Vyuy, PixelFormat::Rgba));
    }

    /// A destination whose declaration cannot cover the post-passes is refused before any blit.
    #[test]
    fn post_passes_are_checked_against_the_destination_up_front() {
        use edgefirst_tensor::{CpuAccess, Error as TensorError};
        let image = |fmt, dtype, access| {
            TensorDyn::image(64, 48, fmt, dtype, Some(TensorMemory::Mem), access).unwrap()
        };
        let border = ResolvedCrop {
            src_rect: None,
            dst_rect: Some(crate::Rect::new(0, 8, 64, 32)),
            dst_color: Some([0, 0, 0, 255]),
        };
        let denied = |r: Result<()>, requested| match r {
            Err(Error::Tensor(TensorError::CpuAccessDenied { requested: r, .. })) => {
                assert_eq!(r, requested)
            }
            other => panic!("expected CpuAccessDenied, got {other:?}"),
        };
        let int8 = image(PixelFormat::Rgba, DType::I8, CpuAccess::Write);
        denied(
            require_post_pass_access(&int8, &ResolvedCrop::no_crop()),
            CpuAccess::ReadWrite,
        );
        let rgb = image(PixelFormat::Rgb, DType::U8, CpuAccess::None);
        denied(
            require_post_pass_access(&rgb, &border),
            CpuAccess::ReadWrite,
        );
        require_post_pass_access(&rgb, &ResolvedCrop::no_crop()).unwrap();
        let rgba = image(PixelFormat::Rgba, DType::U8, CpuAccess::None);
        require_post_pass_access(&rgba, &border).unwrap();
    }

    /// The `Rgb` border post-pass refuses a write-only destination.
    #[test]
    fn rgb_border_post_pass_needs_readwrite() {
        use edgefirst_tensor::CpuAccess;
        assert_eq!(
            g2d_post_pass_access(PixelFormat::Rgb, DType::U8, true),
            CpuAccess::ReadWrite
        );
        let border = ResolvedCrop {
            src_rect: None,
            dst_rect: Some(crate::Rect::new(8, 0, 48, 48)),
            dst_color: Some([0, 0, 0, 255]),
        };
        let image = |access| {
            TensorDyn::image(
                64,
                48,
                PixelFormat::Rgb,
                DType::U8,
                Some(TensorMemory::Mem),
                access,
            )
            .unwrap()
        };
        assert!(matches!(
            require_post_pass_access(&image(CpuAccess::Write), &border),
            Err(Error::Tensor(
                edgefirst_tensor::Error::CpuAccessDenied { .. }
            ))
        ));
        require_post_pass_access(&image(CpuAccess::ReadWrite), &border).unwrap();
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod g2d_tests {
    use super::*;
    use crate::test_support::is_dma_available;
    use crate::{CPUProcessor, G2DProcessor, ImageProcessorTrait};
    use edgefirst_tensor::{
        DType, PixelFormat, TensorDyn, TensorMapTrait, TensorMemory, TensorTrait,
    };
    use image::buffer::ConvertBuffer;

    /// The reason the G2D tests skip on this host, or `None` when G2D initialises.
    #[cfg(target_os = "linux")]
    fn g2d_skip_reason() -> Option<&'static str> {
        crate::test_support::g2d_skip_reason(G2DProcessor::new().is_ok())
    }

    /// Whether this host has a usable DMA heap and G2D; reports a skip when it has not.
    #[cfg(target_os = "linux")]
    fn dma_and_g2d_or_skip() -> bool {
        let why = if !is_dma_available() {
            "DMA not available"
        } else if let Some(why) = g2d_skip_reason() {
            why
        } else {
            return true;
        };
        crate::test_support::report_skip(&format!(
            "{}: {why}",
            crate::test_support::current_test()
        ));
        false
    }

    /// Reports a declined conversion as a skip and panics on any other error.
    #[cfg(target_os = "linux")]
    fn skip_decline_or_panic(i: PixelFormat, o: PixelFormat, res: Result<()>) {
        match res {
            Ok(()) => {}
            Err(e @ (Error::NotSupported(_) | Error::NotImplemented(_))) => {
                crate::test_support::report_skip(&format!(
                    "{}: {i} to {o} declined: {e:?}",
                    crate::test_support::current_test()
                ));
            }
            Err(e) => panic!("{i} to {o} failed: {e:?}"),
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_formats_no_resize() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        for i in [
            PixelFormat::Rgba,
            PixelFormat::Yuyv,
            PixelFormat::Rgb,
            PixelFormat::Grey,
            PixelFormat::Nv12,
        ] {
            for o in [
                PixelFormat::Rgba,
                PixelFormat::Yuyv,
                PixelFormat::Rgb,
                PixelFormat::Grey,
            ] {
                skip_decline_or_panic(i, o, test_g2d_format_no_resize_(i, o));
            }
        }
    }

    fn test_g2d_format_no_resize_(
        g2d_in_fmt: PixelFormat,
        g2d_out_fmt: PixelFormat,
    ) -> Result<(), crate::Error> {
        let dst_width = 1280;
        let dst_height = 720;
        let file = edgefirst_bench::testdata::read("zidane.jpg").to_vec();
        let src = crate::load_image_test_helper(&file, Some(PixelFormat::Rgb), None)?;

        let mut src2 = TensorDyn::image(
            1280,
            720,
            g2d_in_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;

        let mut cpu_converter = CPUProcessor::new();

        // Nv12 input is loaded from file.
        if g2d_in_fmt == PixelFormat::Nv12 {
            let nv12_bytes = edgefirst_bench::testdata::read("zidane.nv12");
            src2.as_typed::<u8>()
                .unwrap()
                .map()?
                .as_mut_slice()
                .copy_from_slice(&nv12_bytes);
        } else {
            cpu_converter.convert(&src, &mut src2, None)?;
        }

        let mut g2d_dst = TensorDyn::image(
            dst_width,
            dst_height,
            g2d_out_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut g2d_converter = G2DProcessor::new()?;
        let src2_dyn = src2;
        let mut g2d_dst_dyn = g2d_dst;
        g2d_converter.convert(&src2_dyn, &mut g2d_dst_dyn, None)?;
        g2d_dst = {
            let mut __t = g2d_dst_dyn.into_u8().unwrap();
            __t.set_format(g2d_out_fmt)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let mut cpu_dst = TensorDyn::image(
            dst_width,
            dst_height,
            PixelFormat::Rgb,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_converter.convert(&g2d_dst, &mut cpu_dst, None)?;

        compare_images(
            &src,
            &cpu_dst,
            0.98,
            &format!("{g2d_in_fmt}_to_{g2d_out_fmt}"),
        )
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_formats_with_resize() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        for i in [
            PixelFormat::Rgba,
            PixelFormat::Yuyv,
            PixelFormat::Rgb,
            PixelFormat::Grey,
            PixelFormat::Nv12,
        ] {
            for o in [
                PixelFormat::Rgba,
                PixelFormat::Yuyv,
                PixelFormat::Rgb,
                PixelFormat::Grey,
            ] {
                skip_decline_or_panic(i, o, test_g2d_format_with_resize_(i, o));
            }
        }
    }

    /// An unscaled `Rgba` to `Rgb` convert into a view of an `Rgb` DMA-BUF
    /// image matches the CPU, byte for byte across the whole image, for a view
    /// of whole rows, and for any other view either matches or is declined.
    #[test]
    #[cfg(target_os = "linux")]
    fn rgb_destination_views_match_the_cpu_or_are_declined() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        let (sw, sh) = (640usize, 480usize);
        let src = TensorDyn::image(
            sw,
            sh,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        {
            let u8s = src.as_typed::<u8>().unwrap();
            let mut map = u8s.map().unwrap();
            let stride = src.effective_row_stride().unwrap_or(sw * 4);
            for (y, row) in map
                .as_mut_slice()
                .chunks_exact_mut(stride)
                .take(sh)
                .enumerate()
            {
                for (x, px) in row[..sw * 4].chunks_exact_mut(4).enumerate() {
                    px.copy_from_slice(&[
                        (x * 7 + y) as u8,
                        (y * 5 + x / 3) as u8,
                        ((x ^ y) * 3) as u8,
                        255,
                    ]);
                }
            }
        }
        let crop = |w| {
            crate::ConvertOptions::new()
                .crop(crate::Crop::new().with_source(Some(crate::Region::new(0, 30, w, 100))))
        };
        let mut cpu = CPUProcessor::new();
        let mut g2d = G2DProcessor::new().unwrap();
        let image = || {
            let t = TensorDyn::image(
                600,
                400,
                PixelFormat::Rgb,
                DType::U8,
                Some(TensorMemory::DmaBuf),
                edgefirst_tensor::CpuAccess::ReadWrite,
            )
            .unwrap();
            t.as_typed::<u8>()
                .unwrap()
                .map()
                .unwrap()
                .as_mut_slice()
                .fill(77);
            t
        };
        let stride = image().effective_row_stride().unwrap();
        for (x, y, w) in [
            (0usize, 0usize, 600usize),
            (0, 1, 600),
            (0, 100, 600),
            (0, 300, 600),
            (0, 0, 200),
            (64, 0, 200),
            (64, 64, 200),
            (1, 0, 200),
            (16, 0, 200),
            (100, 100, 200),
        ] {
            let region = crate::Region::new(x, y, w, 100);
            let options = crop(w);
            let whole_rows =
                x == 0 && w == 600 && (y * stride).is_multiple_of(RGB_DESTINATION_ALIGN);
            let want = image();
            cpu.convert(&src, &mut want.view(region).unwrap(), Some(options))
                .unwrap();
            let got = image();
            match g2d.convert(&src, &mut got.view(region).unwrap(), Some(options)) {
                Ok(()) => {}
                Err(Error::NotSupported(why)) if !whole_rows => {
                    crate::test_support::report_skip(&format!(
                        "{}: view at ({x}, {y}) declined: {why}",
                        crate::test_support::current_test()
                    ));
                    continue;
                }
                Err(e) => panic!("{w}-wide view at ({x}, {y}): {e:?}"),
            }
            let visible = |t: &TensorDyn| {
                let map = t.as_u8().unwrap().map().unwrap();
                map.as_slice()
                    .chunks(stride)
                    .take(400)
                    .flat_map(|row| row[..600 * 3].to_vec())
                    .collect::<Vec<u8>>()
            };
            let (got, want) = (visible(&got), visible(&want));
            let max = got
                .iter()
                .zip(&want)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert_eq!(
                max, 0,
                "{w}-wide view at ({x}, {y}): G2D is {max} levels from the CPU"
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_formats_with_resize_dst_crop() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        for i in [
            PixelFormat::Rgba,
            PixelFormat::Yuyv,
            PixelFormat::Rgb,
            PixelFormat::Grey,
            PixelFormat::Nv12,
        ] {
            for o in [
                PixelFormat::Rgba,
                PixelFormat::Yuyv,
                PixelFormat::Rgb,
                PixelFormat::Grey,
            ] {
                skip_decline_or_panic(i, o, test_g2d_format_with_resize_dst_crop(i, o));
            }
        }
    }

    fn test_g2d_format_with_resize_(
        g2d_in_fmt: PixelFormat,
        g2d_out_fmt: PixelFormat,
    ) -> Result<(), crate::Error> {
        let dst_width = 600;
        let dst_height = 400;
        let file = edgefirst_bench::testdata::read("zidane.jpg").to_vec();
        let src = crate::load_image_test_helper(&file, Some(PixelFormat::Rgb), None)?;

        let mut cpu_converter = CPUProcessor::new();

        let mut reference = TensorDyn::image(
            dst_width,
            dst_height,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_converter.convert(&src, &mut reference, None)?;

        let mut src2 = TensorDyn::image(
            1280,
            720,
            g2d_in_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;

        // Nv12 input is loaded from file.
        if g2d_in_fmt == PixelFormat::Nv12 {
            let nv12_bytes = edgefirst_bench::testdata::read("zidane.nv12");
            src2.as_typed::<u8>()
                .unwrap()
                .map()?
                .as_mut_slice()
                .copy_from_slice(&nv12_bytes);
        } else {
            cpu_converter.convert(&src, &mut src2, None)?;
        }

        let mut g2d_dst = TensorDyn::image(
            dst_width,
            dst_height,
            g2d_out_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut g2d_converter = G2DProcessor::new()?;
        let src2_dyn = src2;
        let mut g2d_dst_dyn = g2d_dst;
        g2d_converter.convert(&src2_dyn, &mut g2d_dst_dyn, None)?;
        g2d_dst = {
            let mut __t = g2d_dst_dyn.into_u8().unwrap();
            __t.set_format(g2d_out_fmt)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let mut cpu_dst = TensorDyn::image(
            dst_width,
            dst_height,
            PixelFormat::Rgb,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_converter.convert(&g2d_dst, &mut cpu_dst, None)?;

        compare_images(
            &reference,
            &cpu_dst,
            0.98,
            &format!("{g2d_in_fmt}_to_{g2d_out_fmt}_resized"),
        )
    }

    fn test_g2d_format_with_resize_dst_crop(
        g2d_in_fmt: PixelFormat,
        g2d_out_fmt: PixelFormat,
    ) -> Result<(), crate::Error> {
        let dst_width = 600;
        let dst_height = 400;
        // The destination sub-rectangle is a `view()` of the destination. Region
        // is (x=left, y=top, width, height).
        let region = crate::Region::new(100, 100, 200, 100);
        let file = edgefirst_bench::testdata::read("zidane.jpg").to_vec();
        let src = crate::load_image_test_helper(&file, Some(PixelFormat::Rgb), None)?;

        let mut cpu_converter = CPUProcessor::new();

        let reference = TensorDyn::image(
            dst_width,
            dst_height,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        reference
            .as_typed::<u8>()
            .unwrap()
            .map()
            .unwrap()
            .as_mut_slice()
            .fill(128);
        cpu_converter.convert(&src, &mut reference.view(region)?, None)?;

        let mut src2 = TensorDyn::image(
            1280,
            720,
            g2d_in_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;

        // Nv12 input is loaded from file.
        if g2d_in_fmt == PixelFormat::Nv12 {
            let nv12_bytes = edgefirst_bench::testdata::read("zidane.nv12");
            src2.as_typed::<u8>()
                .unwrap()
                .map()?
                .as_mut_slice()
                .copy_from_slice(&nv12_bytes);
        } else {
            cpu_converter.convert(&src, &mut src2, None)?;
        }

        let mut g2d_dst = TensorDyn::image(
            dst_width,
            dst_height,
            g2d_out_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        g2d_dst
            .as_typed::<u8>()
            .unwrap()
            .map()
            .unwrap()
            .as_mut_slice()
            .fill(128);
        let mut g2d_converter = G2DProcessor::new()?;
        let src2_dyn = src2;
        let g2d_dst_dyn = g2d_dst;
        g2d_converter.convert(&src2_dyn, &mut g2d_dst_dyn.view(region)?, None)?;
        g2d_dst = {
            let mut __t = g2d_dst_dyn.into_u8().unwrap();
            __t.set_format(g2d_out_fmt)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let mut cpu_dst = TensorDyn::image(
            dst_width,
            dst_height,
            PixelFormat::Rgb,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_converter.convert(&g2d_dst, &mut cpu_dst, None)?;

        let name = format!("{g2d_in_fmt}_to_{g2d_out_fmt}_resized_dst_crop");
        compare_images(&reference, &cpu_dst, 0.98, &name)?;

        let mut whole = TensorDyn::image(
            region.width,
            region.height,
            g2d_out_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        g2d_converter.convert(&src2_dyn, &mut whole, None)?;
        let mut whole_rgb = TensorDyn::image(
            region.width,
            region.height,
            PixelFormat::Rgb,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_converter.convert(&whole, &mut whole_rgb, None)?;
        compare_images(
            &whole_rgb,
            &cpu_dst.view(region)?,
            0.999,
            &format!("{name}_region"),
        )?;
        let surround = max_diff_outside(&reference, &cpu_dst, region);
        if surround > 4 {
            return Err(Error::Internal(format!(
                "{name}: pixels outside the region differ by up to {surround}"
            )));
        }
        Ok(())
    }

    /// G2D takes a HAL-allocated `Rgb` DMA destination at widths whose natural row is not 64-byte aligned, and its output matches the CPU's.
    #[test]
    #[cfg(target_os = "linux")]
    fn g2d_converts_into_hal_allocated_rgb_destinations() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        for (width, height) in [(224, 224), (416, 416), (600, 400)] {
            skip_decline_or_panic(
                PixelFormat::Rgba,
                PixelFormat::Rgb,
                g2d_rgb_destination_matches_cpu(width, height),
            );
        }
    }

    #[cfg(target_os = "linux")]
    fn g2d_rgb_destination_matches_cpu(width: usize, height: usize) -> Result<(), crate::Error> {
        let file = edgefirst_bench::testdata::read("zidane.jpg").to_vec();
        let src = crate::load_image_test_helper(
            &file,
            Some(PixelFormat::Rgba),
            Some(TensorMemory::DmaBuf),
        )?;

        let mut g2d_dst = TensorDyn::image(
            width,
            height,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let stride = g2d_dst.effective_row_stride().unwrap();
        assert!(
            stride.is_multiple_of(64) && stride.is_multiple_of(3),
            "{width}x{height} Rgb: a {stride} B stride is not a multiple of 64 and of 3"
        );
        let surface =
            tensor_to_g2d_surface(g2d_dst.as_typed::<u8>().unwrap()).unwrap_or_else(|e| {
                panic!("{width}x{height} Rgb at a {stride} B stride was refused: {e:?}")
            });
        assert_eq!(surface.stride as usize * 3, stride);

        let mut g2d_converter = G2DProcessor::new()?;
        g2d_converter.convert(&src, &mut g2d_dst, None)?;

        let mut cpu_dst = TensorDyn::image(
            width,
            height,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        CPUProcessor::new().convert(&src, &mut cpu_dst, None)?;

        compare_images(
            &g2d_dst,
            &cpu_dst,
            0.97,
            &format!("g2d_rgb_destination_{width}x{height}"),
        )
    }

    /// The image's bytes without row padding.
    fn packed_bytes(img: &TensorDyn) -> Vec<u8> {
        let t = img.as_typed::<u8>().unwrap();
        let mut out = vec![0u8; t.shape().iter().product::<usize>()];
        t.copy_to_flat(&mut out).unwrap();
        out
    }

    /// The largest channel difference between two RGB images outside `region`.
    fn max_diff_outside(a: &TensorDyn, b: &TensorDyn, region: crate::Region) -> u8 {
        let width = a.width().unwrap();
        let (a, b) = (packed_bytes(a), packed_bytes(b));
        let inside = |x: usize, y: usize| {
            (region.x..region.x + region.width).contains(&x)
                && (region.y..region.y + region.height).contains(&y)
        };
        a.chunks_exact(3)
            .zip(b.chunks_exact(3))
            .enumerate()
            .filter(|(i, _)| !inside(i % width, i / width))
            .flat_map(|(_, (p, q))| p.iter().zip(q).map(|(c, d)| c.abs_diff(*d)))
            .max()
            .unwrap_or(0)
    }

    fn compare_images(
        img1: &TensorDyn,
        img2: &TensorDyn,
        threshold: f64,
        name: &str,
    ) -> Result<(), crate::Error> {
        assert_eq!(img1.height(), img2.height(), "Heights differ");
        assert_eq!(img1.width(), img2.width(), "Widths differ");
        assert_eq!(
            img1.format().unwrap(),
            img2.format().unwrap(),
            "PixelFormat differ"
        );
        assert!(
            matches!(img1.format().unwrap(), PixelFormat::Rgb | PixelFormat::Rgba),
            "format must be Rgb or Rgba for comparison"
        );
        let image1 = match img1.format().unwrap() {
            PixelFormat::Rgb => image::RgbImage::from_vec(
                img1.width().unwrap() as u32,
                img1.height().unwrap() as u32,
                packed_bytes(img1),
            )
            .unwrap(),
            PixelFormat::Rgba => image::RgbaImage::from_vec(
                img1.width().unwrap() as u32,
                img1.height().unwrap() as u32,
                packed_bytes(img1),
            )
            .unwrap()
            .convert(),

            _ => unreachable!(),
        };

        let image2 = match img2.format().unwrap() {
            PixelFormat::Rgb => image::RgbImage::from_vec(
                img2.width().unwrap() as u32,
                img2.height().unwrap() as u32,
                packed_bytes(img2),
            )
            .unwrap(),
            PixelFormat::Rgba => image::RgbaImage::from_vec(
                img2.width().unwrap() as u32,
                img2.height().unwrap() as u32,
                packed_bytes(img2),
            )
            .unwrap()
            .convert(),

            _ => unreachable!(),
        };

        let similarity = image_compare::rgb_similarity_structure(
            &image_compare::Algorithm::RootMeanSquared,
            &image1,
            &image2,
        )
        .expect("Image Comparison failed");

        if similarity.score < threshold {
            image1.save(format!("{name}_1.png")).unwrap();
            image2.save(format!("{name}_2.png")).unwrap();
            return Err(Error::Internal(format!(
                "{name}: converted image and target image have similarity score too low: {} < {}",
                similarity.score, threshold
            )));
        }
        Ok(())
    }

    // =========================================================================
    // PixelFormat::Nv12 Reference Validation Tests
    // These tests compare G2D PixelFormat::Nv12 conversions against ffmpeg-generated references
    // =========================================================================

    fn load_raw_image(
        width: usize,
        height: usize,
        format: PixelFormat,
        memory: Option<TensorMemory>,
        bytes: &[u8],
    ) -> Result<TensorDyn, crate::Error> {
        let img = TensorDyn::image(
            width,
            height,
            format,
            DType::U8,
            memory,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut map = img.as_typed::<u8>().unwrap().map()?;
        let dst = map.as_mut_slice();
        if bytes.len() > dst.len() {
            return Err(crate::Error::InvalidShape(format!(
                "load_raw_image: {} input bytes exceed {}-byte image buffer",
                bytes.len(),
                dst.len()
            )));
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(img)
    }

    /// Test G2D PixelFormat::Nv12→PixelFormat::Rgba conversion against ffmpeg reference
    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_nv12_to_rgba_reference() -> Result<(), crate::Error> {
        if !dma_and_g2d_or_skip() {
            return Ok(());
        }
        let src = load_raw_image(
            1280,
            720,
            PixelFormat::Nv12,
            Some(TensorMemory::DmaBuf),
            &edgefirst_bench::testdata::read("camera720p.nv12"),
        )?;

        let reference = load_raw_image(
            1280,
            720,
            PixelFormat::Rgba,
            None,
            &edgefirst_bench::testdata::read("camera720p.rgba"),
        )?;

        let mut dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut g2d = G2DProcessor::new()?;
        let src_dyn = src;
        let mut dst_dyn = dst;
        g2d.convert(&src_dyn, &mut dst_dyn, None)?;
        dst = {
            let mut __t = dst_dyn.into_u8().unwrap();
            __t.set_format(PixelFormat::Rgba)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let cpu_dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgba,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_dst
            .as_typed::<u8>()
            .unwrap()
            .map()?
            .as_mut_slice()
            .copy_from_slice(dst.as_typed::<u8>().unwrap().map()?.as_slice());

        compare_images(&reference, &cpu_dst, 0.98, "g2d_nv12_to_rgba_reference")
    }

    /// Test G2D PixelFormat::Nv12→PixelFormat::Rgb conversion against ffmpeg reference
    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_nv12_to_rgb_reference() -> Result<(), crate::Error> {
        if !dma_and_g2d_or_skip() {
            return Ok(());
        }
        let src = load_raw_image(
            1280,
            720,
            PixelFormat::Nv12,
            Some(TensorMemory::DmaBuf),
            &edgefirst_bench::testdata::read("camera720p.nv12"),
        )?;

        let reference = load_raw_image(
            1280,
            720,
            PixelFormat::Rgb,
            None,
            &edgefirst_bench::testdata::read("camera720p.rgb"),
        )?;

        let mut dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut g2d = G2DProcessor::new()?;
        let src_dyn = src;
        let mut dst_dyn = dst;
        g2d.convert(&src_dyn, &mut dst_dyn, None)?;
        dst = {
            let mut __t = dst_dyn.into_u8().unwrap();
            __t.set_format(PixelFormat::Rgb)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let cpu_dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgb,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_dst
            .as_typed::<u8>()
            .unwrap()
            .map()?
            .as_mut_slice()
            .copy_from_slice(dst.as_typed::<u8>().unwrap().map()?.as_slice());

        compare_images(&reference, &cpu_dst, 0.98, "g2d_nv12_to_rgb_reference")
    }

    /// Test G2D PixelFormat::Yuyv→PixelFormat::Rgba conversion against ffmpeg reference
    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_yuyv_to_rgba_reference() -> Result<(), crate::Error> {
        if !dma_and_g2d_or_skip() {
            return Ok(());
        }
        let src = load_raw_image(
            1280,
            720,
            PixelFormat::Yuyv,
            Some(TensorMemory::DmaBuf),
            &edgefirst_bench::testdata::read("camera720p.yuyv"),
        )?;

        let reference = load_raw_image(
            1280,
            720,
            PixelFormat::Rgba,
            None,
            &edgefirst_bench::testdata::read("camera720p.rgba"),
        )?;

        let mut dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut g2d = G2DProcessor::new()?;
        let src_dyn = src;
        let mut dst_dyn = dst;
        g2d.convert(&src_dyn, &mut dst_dyn, None)?;
        dst = {
            let mut __t = dst_dyn.into_u8().unwrap();
            __t.set_format(PixelFormat::Rgba)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let cpu_dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgba,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_dst
            .as_typed::<u8>()
            .unwrap()
            .map()?
            .as_mut_slice()
            .copy_from_slice(dst.as_typed::<u8>().unwrap().map()?.as_slice());

        compare_images(&reference, &cpu_dst, 0.98, "g2d_yuyv_to_rgba_reference")
    }

    /// Test G2D PixelFormat::Yuyv→PixelFormat::Rgb conversion against ffmpeg reference
    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_yuyv_to_rgb_reference() -> Result<(), crate::Error> {
        if !dma_and_g2d_or_skip() {
            return Ok(());
        }
        let src = load_raw_image(
            1280,
            720,
            PixelFormat::Yuyv,
            Some(TensorMemory::DmaBuf),
            &edgefirst_bench::testdata::read("camera720p.yuyv"),
        )?;

        let reference = load_raw_image(
            1280,
            720,
            PixelFormat::Rgb,
            None,
            &edgefirst_bench::testdata::read("camera720p.rgb"),
        )?;

        let mut dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgb,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut g2d = G2DProcessor::new()?;
        let src_dyn = src;
        let mut dst_dyn = dst;
        g2d.convert(&src_dyn, &mut dst_dyn, None)?;
        dst = {
            let mut __t = dst_dyn.into_u8().unwrap();
            __t.set_format(PixelFormat::Rgb)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let cpu_dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgb,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        cpu_dst
            .as_typed::<u8>()
            .unwrap()
            .map()?
            .as_mut_slice()
            .copy_from_slice(dst.as_typed::<u8>().unwrap().map()?.as_slice());

        compare_images(&reference, &cpu_dst, 0.98, "g2d_yuyv_to_rgb_reference")
    }

    /// G2D src→Bgra equals G2D src→Rgba with R and B swapped for RGBA, YUYV and NV12 sources, and a BGRA source is copied unchanged.
    #[test]
    #[cfg(target_os = "linux")]
    fn test_g2d_bgra_no_resize() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        for src_fmt in [
            PixelFormat::Rgba,
            PixelFormat::Yuyv,
            PixelFormat::Nv12,
            PixelFormat::Bgra,
        ] {
            test_g2d_bgra_no_resize_(src_fmt).unwrap_or_else(|e| {
                panic!("{src_fmt} to PixelFormat::Bgra failed: {e:?}");
            });
        }
    }

    fn test_g2d_bgra_no_resize_(g2d_in_fmt: PixelFormat) -> Result<(), crate::Error> {
        let file = edgefirst_bench::testdata::read("zidane.jpg").to_vec();
        let src = crate::load_image_test_helper(&file, Some(PixelFormat::Rgb), None)?;

        let mut src2 = TensorDyn::image(
            1280,
            720,
            g2d_in_fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let mut cpu_converter = CPUProcessor::new();

        if g2d_in_fmt == PixelFormat::Nv12 {
            let nv12_bytes = edgefirst_bench::testdata::read("zidane.nv12");
            src2.as_typed::<u8>()
                .unwrap()
                .map()?
                .as_mut_slice()
                .copy_from_slice(&nv12_bytes);
        } else {
            cpu_converter.convert(&src, &mut src2, None)?;
        }

        let mut g2d = G2DProcessor::new()?;

        let mut bgra_dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Bgra,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let src2_dyn = src2;
        let mut bgra_dst_dyn = bgra_dst;
        g2d.convert(&src2_dyn, &mut bgra_dst_dyn, None)?;
        bgra_dst = {
            let mut __t = bgra_dst_dyn.into_u8().unwrap();
            __t.set_format(PixelFormat::Bgra)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let src2 = {
            let mut __t = src2_dyn.into_u8().unwrap();
            __t.set_format(g2d_in_fmt)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        if g2d_in_fmt == PixelFormat::Bgra {
            let src_map = src2.as_typed::<u8>().unwrap().map()?;
            let dst_map = bgra_dst.as_typed::<u8>().unwrap().map()?;
            assert!(
                src_map.as_slice() == dst_map.as_slice(),
                "BGRA to PixelFormat::Bgra: the copy differs from its source",
            );
            return Ok(());
        }

        let mut rgba_dst = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        let src2_dyn2 = src2;
        let mut rgba_dst_dyn = rgba_dst;
        g2d.convert(&src2_dyn2, &mut rgba_dst_dyn, None)?;
        rgba_dst = {
            let mut __t = rgba_dst_dyn.into_u8().unwrap();
            __t.set_format(PixelFormat::Rgba)
                .map_err(|e| crate::Error::Internal(e.to_string()))?;
            TensorDyn::from(__t)
        };

        let bgra_cpu = TensorDyn::image(
            1280,
            720,
            PixelFormat::Bgra,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        bgra_cpu
            .as_typed::<u8>()
            .unwrap()
            .map()?
            .as_mut_slice()
            .copy_from_slice(bgra_dst.as_typed::<u8>().unwrap().map()?.as_slice());

        let rgba_cpu = TensorDyn::image(
            1280,
            720,
            PixelFormat::Rgba,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        rgba_cpu
            .as_typed::<u8>()
            .unwrap()
            .map()?
            .as_mut_slice()
            .copy_from_slice(rgba_dst.as_typed::<u8>().unwrap().map()?.as_slice());

        let bgra_map = bgra_cpu.as_typed::<u8>().unwrap().map()?;
        let rgba_map = rgba_cpu.as_typed::<u8>().unwrap().map()?;
        let bgra_buf = bgra_map.as_slice();
        let rgba_buf = rgba_map.as_slice();

        assert_eq!(bgra_buf.len(), rgba_buf.len());
        for (i, (bc, rc)) in bgra_buf
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_buf.as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(
                bc[0], rc[2],
                "{g2d_in_fmt} to PixelFormat::Bgra: pixel {i} B mismatch",
            );
            assert_eq!(
                bc[1], rc[1],
                "{g2d_in_fmt} to PixelFormat::Bgra: pixel {i} G mismatch",
            );
            assert_eq!(
                bc[2], rc[0],
                "{g2d_in_fmt} to PixelFormat::Bgra: pixel {i} R mismatch",
            );
            assert_eq!(
                bc[3], rc[3],
                "{g2d_in_fmt} to PixelFormat::Bgra: pixel {i} A mismatch",
            );
        }
        Ok(())
    }

    // =========================================================================
    // tensor_to_g2d_surface offset & stride unit tests
    // =========================================================================

    /// Builds a DMA-backed Tensor<u8> with an optional plane_offset and an
    /// optional row stride, and returns its G2DSurface.
    fn surface_for(
        width: usize,
        height: usize,
        fmt: PixelFormat,
        offset: Option<usize>,
        row_stride: Option<usize>,
    ) -> Result<G2DSurface, crate::Error> {
        use edgefirst_tensor::TensorMemory;
        let mut t = Tensor::<u8>::image(
            width,
            height,
            fmt,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )?;
        if let Some(o) = offset {
            t.set_plane_offset(o);
        }
        if let Some(s) = row_stride {
            t.set_row_stride_unchecked(s);
        }
        tensor_to_g2d_surface(&t)
    }

    #[test]
    fn g2d_surface_single_plane_no_offset() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        let s = surface_for(640, 480, PixelFormat::Rgba, None, None).unwrap();
        assert_ne!(s.planes[0], 0);
        assert_eq!(s.stride, 640);
    }

    #[test]
    fn g2d_surface_single_plane_with_offset() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        use edgefirst_tensor::TensorMemory;
        let mut t = Tensor::<u8>::image(
            640,
            480,
            PixelFormat::Rgba,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let s0 = tensor_to_g2d_surface(&t).unwrap();
        t.set_plane_offset(4096);
        let s1 = tensor_to_g2d_surface(&t).unwrap();
        assert_eq!(s1.planes[0], s0.planes[0] + 4096);
    }

    #[test]
    fn g2d_surface_single_plane_zero_offset() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        use edgefirst_tensor::TensorMemory;
        let mut t = Tensor::<u8>::image(
            640,
            480,
            PixelFormat::Rgba,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let s_none = tensor_to_g2d_surface(&t).unwrap();
        t.set_plane_offset(0);
        let s_zero = tensor_to_g2d_surface(&t).unwrap();
        assert_eq!(s_none.planes[0], s_zero.planes[0]);
    }

    #[test]
    fn g2d_surface_stride_rgba() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        // Default stride: width in pixels = 640
        let s_default = surface_for(640, 480, PixelFormat::Rgba, None, None).unwrap();
        assert_eq!(s_default.stride, 640);

        // Custom stride: 2816 bytes / 4 channels = 704 pixels
        let s_custom = surface_for(640, 480, PixelFormat::Rgba, None, Some(2816)).unwrap();
        assert_eq!(s_custom.stride, 704);
    }

    #[test]
    fn g2d_surface_stride_rgb() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        let s_default = surface_for(640, 480, PixelFormat::Rgb, None, None).unwrap();
        assert_eq!(s_default.stride, 640);

        // Padded: 1980 bytes / 3 channels = 660 pixels
        let s_custom = surface_for(640, 480, PixelFormat::Rgb, None, Some(1980)).unwrap();
        assert_eq!(s_custom.stride, 660);
    }

    #[test]
    fn g2d_surface_stride_grey() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        let s = match surface_for(640, 480, PixelFormat::Grey, None, Some(1024)) {
            Ok(s) => s,
            Err(e @ crate::Error::G2D(..)) => {
                crate::test_support::report_skip(&format!(
                    "g2d_surface_stride_grey: this G2D does not support Y800: {e:?}"
                ));
                return;
            }
            Err(e) => panic!("unexpected error: {e:?}"),
        };
        // Grey: 1 channel. stride in bytes = stride in pixels
        assert_eq!(s.stride, 1024);
    }

    #[test]
    fn g2d_surface_contiguous_nv12_offset() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        use edgefirst_tensor::TensorMemory;
        let mut t = Tensor::<u8>::image(
            640,
            480,
            PixelFormat::Nv12,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let s0 = tensor_to_g2d_surface(&t).unwrap();

        t.set_plane_offset(8192);
        let s1 = tensor_to_g2d_surface(&t).unwrap();

        assert_eq!(s1.planes[0], s0.planes[0] + 8192);
        // UV plane = base + offset + stride * height
        assert_eq!(s1.planes[1], s0.planes[1] + 8192);
    }

    #[test]
    fn g2d_surface_contiguous_nv12_stride() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        // NV12: 1 byte per pixel for Y. stride 640 bytes = 640 pixels.
        let s = surface_for(640, 480, PixelFormat::Nv12, None, None).unwrap();
        assert_eq!(s.stride, 640);

        // Padded stride: 1024 bytes = 1024 pixels (NV12 channels = 1)
        let s_padded = surface_for(640, 480, PixelFormat::Nv12, None, Some(1024)).unwrap();
        assert_eq!(s_padded.stride, 1024);
    }

    #[test]
    fn g2d_surface_multiplane_nv12_offset() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        use edgefirst_tensor::TensorMemory;

        let mut luma =
            Tensor::<u8>::new(&[480, 640], Some(TensorMemory::DmaBuf), Some("luma")).unwrap();
        let mut chroma =
            Tensor::<u8>::new(&[240, 640], Some(TensorMemory::DmaBuf), Some("chroma")).unwrap();

        // Baseline physical addresses with no offsets.
        let luma_base = {
            let dma = luma.as_dma().unwrap();
            let phys: G2DPhysical = dma.fd.as_raw_fd().try_into().unwrap();
            phys.address()
        };
        let chroma_base = {
            let dma = chroma.as_dma().unwrap();
            let phys: G2DPhysical = dma.fd.as_raw_fd().try_into().unwrap();
            phys.address()
        };

        luma.set_plane_offset(4096);
        chroma.set_plane_offset(2048);
        let combined = Tensor::<u8>::from_planes(luma, chroma, PixelFormat::Nv12).unwrap();
        let s = tensor_to_g2d_surface(&combined).unwrap();

        assert_eq!(s.planes[0], luma_base + 4096);
        assert_eq!(s.planes[1], chroma_base + 2048);
    }

    // =========================================================================
    // Odd-dimension end-to-end cells
    // =========================================================================

    /// Fill a Nv12 tensor (any memory type) with a patterned, stride-aware
    /// synthetic image that varies in both X and Y.
    ///
    /// Pattern: `Y(r,c) = (r*3 + c*5) % 256`
    /// Chroma column `cc`, chroma row `cr_row` (NV12: 4:2:0 — half in both dims):
    ///   `Cb = (cc*7 + cr_row*11 + 40) % 256`
    ///   `Cr = (cc*13 + cr_row*3 + 80) % 256`
    #[cfg(target_os = "linux")]
    fn fill_patterned_nv12(t: &TensorDyn) {
        let w = t.width().unwrap();
        let h = t.height().unwrap();
        let stride = t.effective_row_stride().unwrap();

        // NV12 (4:2:0): chroma is ceil(H/2) rows of W/2 pairs.
        let chroma_h = h.div_ceil(2);
        let chroma_w = w.div_ceil(2);

        let bound = t.as_typed::<u8>().unwrap();
        let mut m = bound.map().unwrap();
        let buf = m.as_mut_slice();
        let uv_start = stride * h;

        // Luma: diagonal gradient.
        for r in 0..h {
            for c in 0..w {
                buf[r * stride + c] = ((r * 3 + c * 5) % 256) as u8;
            }
        }
        // Chroma: UV row pitch == stride for NV12.
        for cr_row in 0..chroma_h {
            for cc in 0..chroma_w {
                let cb_val = ((cc * 7 + cr_row * 11 + 40) % 256) as u8;
                let cr_val = ((cc * 13 + cr_row * 3 + 80) % 256) as u8;
                let uv_byte = uv_start + cr_row * stride + cc * 2;
                buf[uv_byte] = cb_val;
                buf[uv_byte + 1] = cr_val;
            }
        }
    }

    /// Compare a G2D RGBA `u8` DMA tensor against a CPU RGBA `u8` reference,
    /// reading both at their real `effective_row_stride`.
    ///
    /// Returns `(max_diff, first_pixel_over_threshold)`.
    #[cfg(target_os = "linux")]
    fn compare_g2d_vs_cpu_rgba(
        g2d_dst: &TensorDyn,
        cpu_dst: &TensorDyn,
        w: usize,
        h: usize,
        tol: u32,
    ) -> (u32, Option<(usize, usize, usize)>) {
        let channels = 4usize; // RGBA
        let g2d_t = g2d_dst.as_typed::<u8>().unwrap();
        let cpu_t = cpu_dst.as_typed::<u8>().unwrap();
        let g2d_stride = g2d_t.effective_row_stride().unwrap_or(w * channels);
        let cpu_stride = cpu_t.effective_row_stride().unwrap_or(w * channels);
        let g2d_map = g2d_t.map().unwrap();
        let cpu_map = cpu_t.map().unwrap();
        let g2d_px = g2d_map.as_slice();
        let cpu_px = cpu_map.as_slice();
        let mut max_diff = 0u32;
        let mut first_fail: Option<(usize, usize, usize)> = None;
        for row in 0..h {
            for col in 0..w {
                for ch in 0..3usize {
                    // RGB channels only.
                    let gi = row * g2d_stride + col * channels + ch;
                    let ci = row * cpu_stride + col * channels + ch;
                    let d = (g2d_px[gi] as i32 - cpu_px[ci] as i32).unsigned_abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    if first_fail.is_none() && d > tol {
                        first_fail = Some((col, row, ch));
                    }
                }
            }
        }
        (max_diff, first_fail)
    }

    // -------------------------------------------------------------------------
    // NV12 odd-W (65×64) → RGBA via G2D vs CPU reference
    // -------------------------------------------------------------------------

    /// NV12 odd-width (65×64) → RGBA via G2D matches the CPU reference on RGB channels.
    #[test]
    #[cfg(target_os = "linux")]
    fn nv12_odd_w_g2d_vs_cpu() {
        if !is_dma_available() {
            crate::test_support::report_skip("nv12_odd_w_g2d_vs_cpu - DMA not available");
            return;
        }
        if let Some(why) = crate::test_support::g2d_skip_reason(true) {
            crate::test_support::report_skip(&format!("nv12_odd_w_g2d_vs_cpu - {why}"));
            return;
        }
        let (w, h) = (65usize, 64usize);

        let src_dma = TensorDyn::image(
            w,
            h,
            PixelFormat::Nv12,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let src_mem = TensorDyn::image(
            w,
            h,
            PixelFormat::Nv12,
            DType::U8,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        fill_patterned_nv12(&src_dma);
        fill_patterned_nv12(&src_mem);

        let mut cpu_dst = TensorDyn::image(
            w,
            h,
            PixelFormat::Rgba,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        CPUProcessor::new()
            .convert(&src_mem, &mut cpu_dst, None)
            .unwrap();

        let mut g2d_dst = TensorDyn::image(
            w,
            h,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let mut g2d = match G2DProcessor::new() {
            Ok(g) => g,
            Err(e) => {
                crate::test_support::g2d_required_or(false);
                crate::test_support::report_skip(&format!(
                    "nv12_odd_w_g2d_vs_cpu - G2D not available: {e}"
                ));
                return;
            }
        };

        g2d.convert(&src_dma, &mut g2d_dst, None)
            .unwrap_or_else(|e| {
                panic!("G2D rejected odd-width (65) NV12 source: {e}");
            });

        // known-issue: https://github.com/EdgeFirstAI/hal/issues/349
        let tol = 4u32;
        let (max_diff, first_fail) = compare_g2d_vs_cpu_rgba(&g2d_dst, &cpu_dst, w, h, tol);
        eprintln!("NV12 odd-W G2D vs CPU: max_diff={max_diff}");
        if max_diff > tol {
            eprintln!(
                "WARNING: NV12 odd-W G2D vs CPU max_diff={max_diff} > {tol} \
                 (G2D fixed-point rounding; first bad at {first_fail:?})"
            );
        }
        assert!(
            max_diff <= 35,
            "gross NV12 odd-W G2D vs CPU mismatch max_diff={max_diff} (>35); first bad at {first_fail:?}"
        );
    }

    // -------------------------------------------------------------------------
    // NV12 odd-both (65×63) → RGBA via G2D vs CPU reference
    // -------------------------------------------------------------------------

    /// NV12 odd-width and odd-height (65×63) → RGBA via G2D matches the CPU reference on RGB channels.
    #[test]
    #[cfg(target_os = "linux")]
    fn nv12_odd_both_g2d_vs_cpu() {
        if !is_dma_available() {
            crate::test_support::report_skip("nv12_odd_both_g2d_vs_cpu - DMA not available");
            return;
        }
        if let Some(why) = crate::test_support::g2d_skip_reason(true) {
            crate::test_support::report_skip(&format!("nv12_odd_both_g2d_vs_cpu - {why}"));
            return;
        }
        let (w, h) = (65usize, 63usize);

        let src_dma = TensorDyn::image(
            w,
            h,
            PixelFormat::Nv12,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let src_mem = TensorDyn::image(
            w,
            h,
            PixelFormat::Nv12,
            DType::U8,
            Some(TensorMemory::Mem),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        fill_patterned_nv12(&src_dma);
        fill_patterned_nv12(&src_mem);

        let mut cpu_dst = TensorDyn::image(
            w,
            h,
            PixelFormat::Rgba,
            DType::U8,
            None,
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        CPUProcessor::new()
            .convert(&src_mem, &mut cpu_dst, None)
            .unwrap();

        let mut g2d_dst = TensorDyn::image(
            w,
            h,
            PixelFormat::Rgba,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .unwrap();
        let mut g2d = match G2DProcessor::new() {
            Ok(g) => g,
            Err(e) => {
                crate::test_support::g2d_required_or(false);
                crate::test_support::report_skip(&format!(
                    "nv12_odd_both_g2d_vs_cpu - G2D not available: {e}"
                ));
                return;
            }
        };

        g2d.convert(&src_dma, &mut g2d_dst, None)
            .unwrap_or_else(|e| {
                panic!("G2D rejected odd-both (65×63) NV12 source: {e}");
            });

        // known-issue: https://github.com/EdgeFirstAI/hal/issues/349
        let tol = 4u32;
        let (max_diff, first_fail) = compare_g2d_vs_cpu_rgba(&g2d_dst, &cpu_dst, w, h, tol);
        eprintln!("NV12 odd-both G2D vs CPU: max_diff={max_diff}");
        if max_diff > tol {
            eprintln!(
                "WARNING: NV12 odd-both G2D vs CPU max_diff={max_diff} > {tol} \
                 (G2D fixed-point rounding; first bad at {first_fail:?})"
            );
        }
        assert!(
            max_diff <= 35,
            "gross NV12 odd-both G2D vs CPU mismatch max_diff={max_diff} (>35); first bad at {first_fail:?}"
        );
    }
    /// The `I8` bias post-pass changes only each row's pixel bytes and leaves the row padding untouched.
    #[test]
    #[cfg(target_os = "linux")]
    fn g2d_int8_dst_biases_only_the_pixel_bytes_at_the_declared_stride() {
        if !dma_and_g2d_or_skip() {
            return;
        }
        const W: usize = 64;
        const H: usize = 16;
        const POISON: u8 = 0xAB;
        let fmt = PixelFormat::Rgba;
        let bpp = fmt.channels();
        let row_bytes = W * bpp;
        // 64 bytes of pad past the pixels.
        let stride = row_bytes + 64;

        let src = TensorDyn::image(
            W,
            H,
            fmt,
            DType::U8,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .expect("DMA source");
        {
            let t = src.as_typed::<u8>().unwrap();
            let s = t.effective_row_stride().unwrap();
            let mut m = t.map().unwrap();
            let buf = m.as_mut_slice();
            for y in 0..H {
                for i in 0..row_bytes {
                    buf[y * s + i] = (y * 31 + i * 7) as u8;
                }
            }
        }

        let mut u8_dst = TensorDyn::image_with_stride(
            W,
            H,
            fmt,
            DType::U8,
            stride,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .expect("padded U8 destination");
        let mut i8_dst = TensorDyn::image_with_stride(
            W,
            H,
            fmt,
            DType::I8,
            stride,
            Some(TensorMemory::DmaBuf),
            edgefirst_tensor::CpuAccess::ReadWrite,
        )
        .expect("padded I8 destination");
        assert_eq!(i8_dst.effective_row_stride(), Some(stride));
        // Both destinations are poisoned.
        u8_dst
            .as_typed::<u8>()
            .unwrap()
            .map()
            .unwrap()
            .as_mut_slice()
            .fill(POISON);
        i8_dst
            .as_typed::<i8>()
            .unwrap()
            .map()
            .unwrap()
            .as_mut_slice()
            .fill(POISON as i8);

        let mut g2d = G2DProcessor::new().unwrap();
        g2d.convert(&src, &mut u8_dst, None).expect("U8 blit");
        g2d.convert(&src, &mut i8_dst, None).expect("I8 blit");

        let u8_stride = u8_dst.effective_row_stride().unwrap();
        let want = u8_dst
            .as_typed::<u8>()
            .unwrap()
            .map()
            .unwrap()
            .as_slice()
            .to_vec();
        let got: Vec<u8> = i8_dst
            .as_typed::<i8>()
            .unwrap()
            .map()
            .unwrap()
            .as_slice()
            .iter()
            .map(|&v| v as u8)
            .collect();
        assert!(
            got.len() >= H * stride && want.len() >= H * u8_stride,
            "a {stride} B pitch over {H} rows needs {} B, mapped {} (I8) and {} (U8)",
            H * stride,
            got.len(),
            want.len()
        );
        // The `U8` destination's pad still holds the poison.
        for y in 0..H {
            assert!(
                want[y * u8_stride + row_bytes..(y + 1) * u8_stride]
                    .iter()
                    .all(|&b| b == POISON),
                "row {y}: the G2D blit itself wrote past the pixels; the I8 \
                 assertions below cannot separate that from the bias pass"
            );
        }
        for y in 0..H {
            for x in 0..W {
                for c in 0..bpp {
                    let g = got[y * stride + x * bpp + c];
                    let w = want[y * u8_stride + x * bpp + c];
                    let expect = if c == bpp - 1 { w } else { w ^ 0x80 };
                    assert_eq!(g, expect, "pixel ({x},{y}) channel {c}");
                }
            }
            assert!(
                got[y * stride + row_bytes..(y + 1) * stride]
                    .iter()
                    .all(|&b| b == POISON),
                "row {y}: the padding past the pixels was biased"
            );
        }
    }
}
