// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Draw and materialize masks from boxes + mask bytes or proto tensors.

use std::ffi::c_int;
use std::mem::ManuallyDrop;

use edgefirst_decoder_abi::{EfDetectBox, EfSegmentation};
use edgefirst_image::{ColorMode, ImageProcessorTrait, MaskOverlay, MaskResolution};
use edgefirst_tensor::alloc::{try_push, try_vec_with_capacity};
use edgefirst_tensor::{
    BoundingBox, CpuAccess, DType, DetectBox, ProtoData, ProtoLayout, Segmentation, TensorDyn,
};
use edgefirst_tensor_ffi::EfTensor;

use crate::last_error::{
    fail, fail_tensor, invalid, shield_const_ptr, shield_ptr, shield_status, shield_value,
    shield_void,
};
use crate::processor::{processor_mut, with_tensor, with_tensor_mut, EfImageProcessor};

/// A normalized `[xmin, ymin, xmax, ymax]` content region, or `None` for `NULL`.
///
/// # Safety
/// `ptr` must be `NULL` or four readable floats.
unsafe fn content_region_from(ptr: *const f32) -> Option<[f32; 4]> {
    // SAFETY: the caller's contract.
    unsafe { ptr.cast::<[f32; 4]>().as_ref() }.copied()
}

/// Copy `n` caller boxes. `NULL` or zero is no boxes; `ENOMEM` when the copy
/// cannot be allocated.
///
/// # Safety
/// `ptr` must be `NULL` or `n` readable boxes.
unsafe fn boxes_from(
    ptr: *const EfDetectBox,
    n: usize,
    what: &str,
) -> Result<Vec<DetectBox>, c_int> {
    if ptr.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    let mut out = try_vec_with_capacity(n).map_err(|e| fail_tensor(what, e))?;
    // SAFETY: the caller's contract.
    let raw = unsafe { std::slice::from_raw_parts(ptr, n) };
    out.extend(raw.iter().map(|b| DetectBox {
        bbox: BoundingBox {
            xmin: b.xmin,
            ymin: b.ymin,
            xmax: b.xmax,
            ymax: b.ymax,
        },
        score: b.score,
        label: b.label as usize,
    }));
    Ok(out)
}

/// Wrap `n` caller masks. `NULL` or zero is no masks; `EINVAL` for a mask
/// with no bytes or a zero size, `ENOMEM` when the list cannot be allocated.
///
/// # Safety
/// `ptr` must be `NULL` or `n` readable masks, each over `width * height`
/// bytes.
unsafe fn segs_from(
    ptr: *const EfSegmentation,
    n: usize,
    what: &str,
) -> Result<Vec<Segmentation>, c_int> {
    if ptr.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    let mut out = try_vec_with_capacity(n).map_err(|e| fail_tensor(what, e))?;
    // SAFETY: the caller's contract.
    let raw = unsafe { std::slice::from_raw_parts(ptr, n) };
    for (i, s) in raw.iter().enumerate() {
        if s.mask.is_null() || s.width == 0 || s.height == 0 {
            return Err(invalid(&format!("{what}: mask {i} is NULL or empty")));
        }
        let h = s.height as usize;
        let w = s.width as usize;
        let cap = h.saturating_mul(w);
        // SAFETY: the caller's contract: `cap` bytes at `s.mask`.
        let td = unsafe {
            TensorDyn::from_raw_host_with_capacity(
                s.mask as *mut u8,
                &[h, w, 1],
                cap,
                DType::U8,
                None,
            )
        }
        .map_err(|e| fail_tensor(what, e))?;
        out.push(Segmentation {
            xmin: s.xmin,
            ymin: s.ymin,
            xmax: s.xmax,
            ymax: s.ymax,
            segmentation: td,
        });
    }
    Ok(out)
}

/// Borrow the caller's proto and coefficient tensors. `EINVAL` for `NULL` or
/// an unknown layout.
///
/// # Safety
/// `protos` and `coeffs` must be `NULL` or live handles.
unsafe fn proto_from(
    protos: *mut EfTensor,
    coeffs: *mut EfTensor,
    layout: u32,
    what: &str,
) -> Result<ManuallyDrop<ProtoData>, c_int> {
    if protos.is_null() || coeffs.is_null() {
        return Err(invalid(&format!("{what}: protos or coeffs is NULL")));
    }
    let layout = match layout {
        0 => ProtoLayout::Nhwc,
        1 => ProtoLayout::Nchw,
        _ => return Err(invalid(&format!("{what}: unknown layout {layout}"))),
    };
    // SAFETY: the caller's contract; the `ManuallyDrop` keeps the caller's
    // references.
    Ok(ManuallyDrop::new(ProtoData {
        protos: unsafe { TensorDyn::from_raw(protos) },
        mask_coefficients: unsafe { TensorDyn::from_raw(coeffs) },
        layout,
    }))
}

/// Run `body` on the processor and `dst`, with `background` as the overlay's
/// base layer.
///
/// # Safety
/// `p`, `dst` and `background` must be `NULL` or live.
#[allow(clippy::too_many_arguments)]
unsafe fn draw_with_overlay<F>(
    what: &str,
    p: *mut EfImageProcessor,
    dst: *mut EfTensor,
    background: *const EfTensor,
    opacity: f32,
    content_region: Option<[f32; 4]>,
    color_mode: ColorMode,
    body: F,
) -> Result<(), c_int>
where
    F: FnOnce(
        &mut edgefirst_image::ImageProcessor,
        &mut TensorDyn,
        MaskOverlay<'_>,
    ) -> Result<(), edgefirst_image::Error>,
{
    // SAFETY: the caller's contract.
    let proc = unsafe { processor_mut(p, what) }?;
    let run = |d: &mut TensorDyn, bg: Option<&TensorDyn>| {
        let overlay = MaskOverlay {
            background: bg,
            opacity: opacity.clamp(0.0, 1.0),
            content_region,
            color_mode,
        };
        body(proc, d, overlay).map_err(|e| fail(what, &e))
    };
    // SAFETY: the caller's contract.
    unsafe {
        if background.is_null() {
            with_tensor_mut(dst, what, "dst", |d| run(d, None))?
        } else {
            with_tensor(background, what, "background", |bg| {
                with_tensor_mut(dst, what, "dst", |d| run(d, Some(bg)))
            })??
        }
    }
}

/// Check the processor, destination, background and colour mode a draw
/// takes, before anything is copied.
fn draw_args(
    what: &str,
    p: *mut EfImageProcessor,
    dst: *mut EfTensor,
    background: *const EfTensor,
    color_mode: u32,
) -> Result<ColorMode, c_int> {
    if p.is_null() || dst.is_null() {
        return Err(invalid(&format!("{what}: the processor or dst is NULL")));
    }
    if std::ptr::eq(background, dst as *const _) {
        return Err(invalid(&format!(
            "{what}: background and dst are the same tensor"
        )));
    }
    ColorMode::from_code(color_mode)
        .ok_or_else(|| invalid(&format!("{what}: unknown colour mode {color_mode}")))
}

/// Draw boxes and decoded masks onto `dst`.
///
/// On Windows the destination's `ef_tensor_gpu_completion` reflects this draw
/// afterwards, as it does after a convert.
///
/// A `BGRA` background onto a zero-copy destination (a D3D11 texture, an
/// IOSurface, a dma-buf) fails with `ENOTSUP`.
///
/// `content_region` is `NULL` or four floats: where the image sits in the
/// model input as normalized `[xmin, ymin, xmax, ymax]`
/// (`ef_convert_options_content_region`), used to map boxes and masks back
/// to the image.
///
/// `color_mode` is an `EF_COLOR_MODE_*` code; any other value is `EINVAL`.
/// A CPU draw into a `dst` not declared `EF_CPU_ACCESS_READ_WRITE`, or with a
/// `background` not declared readable, is `EACCES`.
///
/// @return 0, or -1 with `errno` set: `EINVAL` for an invalid argument or
/// aliased buffers, `ENOTSUP` for a format no backend draws, `EACCES` as
/// above, `ENOMEM` when an allocation fails, otherwise `EIO` or the
/// backend's errno.
///
/// # Safety
/// `p`, `dst` and `background` must be `NULL` or live; `boxes` `NULL` or
/// `n_boxes` boxes; `masks` `NULL` or `n_masks` masks, each over
/// `width * height` bytes; `content_region` `NULL` or four floats.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_draw_decoded_masks(
    p: *mut EfImageProcessor,
    dst: *mut EfTensor,
    boxes: *const EfDetectBox,
    n_boxes: usize,
    masks: *const EfSegmentation,
    n_masks: usize,
    background: *const EfTensor,
    opacity: f32,
    content_region: *const f32,
    color_mode: u32,
) -> c_int {
    const WHAT: &str = "ef_image_processor_draw_decoded_masks";
    shield_status(|| unsafe {
        let mode = draw_args(WHAT, p, dst, background, color_mode)?;
        let detect = boxes_from(boxes, n_boxes, WHAT)?;
        let segs = segs_from(masks, n_masks, WHAT)?;
        let region = content_region_from(content_region);
        draw_with_overlay(
            WHAT,
            p,
            dst,
            background,
            opacity,
            region,
            mode,
            |proc, d, overlay| proc.draw_decoded_masks(d, &detect, &segs, overlay),
        )
    })
}

/// Draw proto masks onto `dst`. `protos` and `coeffs` are borrowed, not taken.
///
/// On Windows the destination's `ef_tensor_gpu_completion` reflects this draw
/// afterwards, as it does after a convert.
///
/// The same `BGRA` background restriction, `content_region`, `color_mode`
/// validation, `EACCES` rule and return values as
/// `ef_image_processor_draw_decoded_masks`; `EINVAL` also for a `NULL`
/// `protos` or `coeffs` or a `layout` other than 0 (NHWC) or 1 (NCHW).
///
/// # Safety
/// Tensor handles must be `NULL` or live for the call; `boxes` `NULL` or
/// `n_boxes` boxes; `content_region` `NULL` or four floats.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_draw_proto_masks(
    p: *mut EfImageProcessor,
    dst: *mut EfTensor,
    boxes: *const EfDetectBox,
    n_boxes: usize,
    protos: *mut EfTensor,
    coeffs: *mut EfTensor,
    layout: u32,
    background: *const EfTensor,
    opacity: f32,
    content_region: *const f32,
    color_mode: u32,
) -> c_int {
    const WHAT: &str = "ef_image_processor_draw_proto_masks";
    shield_status(|| unsafe {
        let mode = draw_args(WHAT, p, dst, background, color_mode)?;
        let proto = proto_from(protos, coeffs, layout, WHAT)?;
        let detect = boxes_from(boxes, n_boxes, WHAT)?;
        let region = content_region_from(content_region);
        draw_with_overlay(
            WHAT,
            p,
            dst,
            background,
            opacity,
            region,
            mode,
            |proc, d, overlay| proc.draw_proto_masks(d, &detect, &proto, overlay),
        )
    })
}

/// Owned list of materialized masks.
pub struct EfMaskList {
    masks: Vec<Segmentation>,
    views: Option<Vec<EfSegmentation>>,
    pins: Vec<edgefirst_tensor::HostPin<'static>>,
}

/// Materialize per-instance masks from proto tensors. `content_region` as
/// for `ef_image_processor_draw_decoded_masks`.
///
/// @return a list to free with [`ef_mask_list_free`], or `NULL` with `errno`
/// set: `EINVAL` for a `NULL` processor, boxes, `protos` or `coeffs` or an
/// unknown `layout`, `ENOMEM` when an allocation fails, otherwise `EIO` or
/// the backend's errno.
///
/// # Safety
/// Handles must be `NULL` or live; `boxes` `NULL` or `n_boxes` boxes;
/// `content_region` `NULL` or four floats.
#[no_mangle]
pub unsafe extern "C" fn ef_image_processor_materialize_masks(
    p: *mut EfImageProcessor,
    boxes: *const EfDetectBox,
    n_boxes: usize,
    protos: *mut EfTensor,
    coeffs: *mut EfTensor,
    layout: u32,
    content_region: *const f32,
) -> *mut EfMaskList {
    const WHAT: &str = "ef_image_processor_materialize_masks";
    shield_ptr(|| unsafe {
        let proc = processor_mut(p, WHAT)?;
        if boxes.is_null() {
            return Err(invalid(&format!("{WHAT}: boxes is NULL")));
        }
        let proto = proto_from(protos, coeffs, layout, WHAT)?;
        let detect = boxes_from(boxes, n_boxes, WHAT)?;
        let region = content_region_from(content_region);
        let masks = proc
            .materialize_masks(&detect, &proto, region, MaskResolution::Proto)
            .map_err(|e| fail(WHAT, &e))?;
        Ok(Box::into_raw(Box::new(EfMaskList {
            masks,
            views: None,
            pins: Vec::new(),
        })))
    })
}

/// Number of masks.
///
/// @return the count, or 0 with `errno` set: `EINVAL` for `NULL`, `EIO` on
/// an internal error. 0 is also a count: set `errno` to 0 before the call
/// to tell the two apart.
///
/// # Safety
/// `l` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_mask_list_len(l: *const EfMaskList) -> usize {
    shield_value(0, || {
        // SAFETY: the caller's contract.
        unsafe { l.as_ref() }
            .map(|l| l.masks.len())
            .ok_or_else(|| invalid("ef_mask_list_len: the list is NULL"))
    })
}

/// Borrow the masks as `ef_mask_list_len` `ef_segmentation` values, valid
/// until the list is freed. An empty list returns a non-`NULL` pointer that
/// must not be dereferenced.
///
/// @return the masks, or `NULL` with `errno` set: `EINVAL` for `NULL`,
/// `EACCES` when a mask cannot be read on the CPU, `ENOMEM` when an
/// allocation fails, `EIO` on any other failure or an internal error.
///
/// # Safety
/// `l` must be `NULL` or a live handle from this library.
#[no_mangle]
pub unsafe extern "C" fn ef_mask_list_data(l: *mut EfMaskList) -> *const EfSegmentation {
    const WHAT: &str = "ef_mask_list_data";
    shield_const_ptr(|| {
        // SAFETY: the caller's contract.
        let Some(list) = (unsafe { l.as_mut() }) else {
            return Err(invalid(&format!("{WHAT}: the list is NULL")));
        };
        if list.views.is_none() {
            let n = list.masks.len();
            let mut views = try_vec_with_capacity(n).map_err(|e| fail_tensor(WHAT, e))?;
            let mut pins = try_vec_with_capacity(n).map_err(|e| fail_tensor(WHAT, e))?;
            for m in &list.masks {
                let pin = m
                    .segmentation
                    .pin_host(CpuAccess::Read)
                    .map_err(|e| fail_tensor(WHAT, e))?;
                let shape = m.segmentation.shape();
                let (h, w) = if shape.len() >= 2 {
                    (shape[0], shape[1])
                } else {
                    (0, 0)
                };
                try_push(
                    &mut views,
                    EfSegmentation {
                        xmin: m.xmin,
                        ymin: m.ymin,
                        xmax: m.xmax,
                        ymax: m.ymax,
                        mask: pin.as_mut_ptr(),
                        width: w as u32,
                        height: h as u32,
                    },
                )
                .map_err(|e| fail_tensor(WHAT, e))?;
                try_push(&mut pins, pin).map_err(|e| fail_tensor(WHAT, e))?;
            }
            list.pins = pins;
            list.views = Some(views);
        }
        Ok(list.views.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()))
    })
}

/// Free a mask list. `NULL` is a no-op.
///
/// A failure sets `errno` to `EIO` and records `"internal error"`.
///
/// # Safety
/// `l` must be `NULL` or have come from this library, and must not be used
/// afterwards.
#[no_mangle]
pub unsafe extern "C" fn ef_mask_list_free(l: *mut EfMaskList) {
    shield_void(|| {
        if !l.is_null() {
            // SAFETY: the caller's contract; the handle came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(l) });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::last_error::outcome;
    use edgefirst_tensor::TensorMemory;

    #[test]
    fn an_unknown_color_mode_is_einval() {
        // Non-null handles that are never dereferenced.
        let p = std::ptr::NonNull::<EfImageProcessor>::dangling().as_ptr();
        let dst = std::ptr::NonNull::<EfTensor>::dangling().as_ptr();
        let rc = unsafe {
            ef_image_processor_draw_decoded_masks(
                p,
                dst,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1.0,
                std::ptr::null(),
                ColorMode::all().len() as u32,
            )
        };
        assert_eq!(outcome(rc), libc::EINVAL);
    }

    #[test]
    fn a_box_count_too_large_to_copy_is_enomem_with_its_size() {
        let p = crate::processor::ef_image_processor_new_with_backend(1);
        assert!(!p.is_null(), "the CPU backend exists everywhere");
        let dst = TensorDyn::image(
            16,
            16,
            edgefirst_tensor::PixelFormat::Rgba,
            DType::U8,
            Some(edgefirst_tensor::TensorMemory::Mem),
            CpuAccess::ReadWrite,
        )
        .unwrap()
        .into_raw();
        let n_boxes = 1usize << 50;
        // Never read: the copy is refused before the boxes are touched.
        let boxes = std::ptr::NonNull::<EfDetectBox>::dangling().as_ptr();
        let rc = unsafe {
            ef_image_processor_draw_decoded_masks(
                p,
                dst,
                boxes,
                n_boxes,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1.0,
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(outcome(rc), libc::ENOMEM);
        assert_eq!(
            unsafe { crate::last_error::ef_image_last_error_bytes() },
            n_boxes * std::mem::size_of::<DetectBox>()
        );
        unsafe {
            edgefirst_tensor_ffi::ef_tensor_free(dst);
            crate::processor::ef_image_processor_free(p);
        }
    }

    #[test]
    fn each_draw_composites_into_its_own_destination() {
        use edgefirst_tensor::{PixelFormat, TensorMapTrait, TensorTrait};
        let bg_px = [10u8, 20, 30, 200];
        let mut proc = edgefirst_image::ImageProcessor::new().expect("processor");
        let bg = TensorDyn::image(
            32,
            32,
            PixelFormat::Rgba,
            DType::U8,
            None,
            CpuAccess::ReadWrite,
        )
        .expect("background");
        bg.as_u8()
            .unwrap()
            .map()
            .unwrap()
            .as_mut_slice()
            .chunks_exact_mut(4)
            .for_each(|px| px.copy_from_slice(&bg_px));
        for draw in 0..8 {
            let mut dst = proc
                .create_image(
                    32,
                    32,
                    PixelFormat::Rgba,
                    DType::U8,
                    None,
                    CpuAccess::ReadWrite,
                )
                .expect("destination");
            let overlay = MaskOverlay {
                background: Some(&bg),
                ..Default::default()
            };
            proc.draw_decoded_masks(&mut dst, &[], &[], overlay)
                .expect("draw");
            let map = dst.as_u8().unwrap().map().unwrap();
            assert!(
                map.as_slice().chunks_exact(4).all(|px| px == bg_px),
                "draw {draw} left its destination without the background"
            );
        }
    }

    /// A u8 `[h, w, 1]` mask tensor with the CPU access `access`.
    fn mask(h: usize, w: usize, access: CpuAccess) -> TensorDyn {
        let mut t =
            TensorDyn::new(&[h, w, 1], DType::U8, Some(TensorMemory::Mem), None).expect("mask");
        t.restrict_cpu_access(access);
        t
    }

    fn list_of(masks: Vec<TensorDyn>) -> EfMaskList {
        EfMaskList {
            masks: masks
                .into_iter()
                .map(|segmentation| Segmentation {
                    xmin: 0.0,
                    ymin: 0.0,
                    xmax: 1.0,
                    ymax: 1.0,
                    segmentation,
                })
                .collect(),
            views: None,
            pins: Vec::new(),
        }
    }

    fn proto_tensors() -> (*mut EfTensor, *mut EfTensor) {
        let protos = TensorDyn::new(&[160, 160, 32], DType::F32, Some(TensorMemory::Mem), None)
            .expect("protos");
        let coeffs =
            TensorDyn::new(&[2, 32], DType::F32, Some(TensorMemory::Mem), None).expect("coeffs");
        (protos.into_raw(), coeffs.into_raw())
    }

    fn full_frame_boxes() -> [EfDetectBox; 2] {
        [
            EfDetectBox {
                xmin: 0.0,
                ymin: 0.0,
                xmax: 1.0,
                ymax: 1.0,
                score: 0.9,
                label: 0,
            },
            EfDetectBox {
                xmin: 0.25,
                ymin: 0.25,
                xmax: 0.75,
                ymax: 0.75,
                score: 0.8,
                label: 1,
            },
        ]
    }

    #[test]
    fn materialize_masks_follows_its_contract() {
        let p = crate::processor::ef_image_processor_new_with_backend(1);
        assert!(!p.is_null(), "the CPU backend exists everywhere");
        let (protos, coeffs) = proto_tensors();
        let boxes = full_frame_boxes();
        let null = std::ptr::null::<f32>();
        unsafe {
            let l =
                ef_image_processor_materialize_masks(p, boxes.as_ptr(), 2, protos, coeffs, 0, null);
            assert!(!l.is_null());
            assert_eq!(ef_mask_list_len(l), 2);
            assert!(!ef_mask_list_data(l).is_null());
            ef_mask_list_free(l);

            let none = std::ptr::null_mut::<EfTensor>();
            for (pp, b, pr, co, layout) in [
                (std::ptr::null_mut(), boxes.as_ptr(), protos, coeffs, 0),
                (p, std::ptr::null(), protos, coeffs, 0),
                (p, boxes.as_ptr(), none, coeffs, 0),
                (p, boxes.as_ptr(), protos, none, 0),
                (p, boxes.as_ptr(), protos, coeffs, 2),
            ] {
                errno::set_errno(errno::Errno(0));
                assert!(
                    ef_image_processor_materialize_masks(pp, b, 2, pr, co, layout, null).is_null()
                );
                assert_eq!(errno::errno().0, libc::EINVAL);
            }

            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("one-thread pool");
            let (p_addr, b_addr) = (p as usize, boxes.as_ptr() as usize);
            let (pr_addr, co_addr) = (protos as usize, coeffs as usize);
            let (refused, code, bytes) = pool.install(move || {
                let _armed = crate::test_alloc::fail_from(16 * 1024);
                errno::set_errno(errno::Errno(0));
                let l = ef_image_processor_materialize_masks(
                    p_addr as *mut EfImageProcessor,
                    b_addr as *const EfDetectBox,
                    2,
                    pr_addr as *mut EfTensor,
                    co_addr as *mut EfTensor,
                    0,
                    std::ptr::null(),
                );
                (
                    l.is_null(),
                    errno::errno().0,
                    crate::last_error::ef_image_last_error_bytes(),
                )
            });
            assert!(refused);
            assert_eq!(code, libc::ENOMEM);
            assert!(bytes >= 16 * 1024, "{bytes}");

            edgefirst_tensor_ffi::ef_tensor_free(protos);
            edgefirst_tensor_ffi::ef_tensor_free(coeffs);
            crate::processor::ef_image_processor_free(p);
        }
    }

    #[test]
    fn mask_list_len_follows_its_contract() {
        unsafe {
            let l = list_of(vec![mask(2, 2, CpuAccess::ReadWrite)]);
            errno::set_errno(errno::Errno(libc::EEXIST));
            assert_eq!(ef_mask_list_len(&l), 1);
            assert_eq!(errno::errno().0, libc::EEXIST, "success leaves errno");
            assert_eq!(ef_mask_list_len(&list_of(Vec::new())), 0);
            assert_eq!(errno::errno().0, libc::EEXIST);
            errno::set_errno(errno::Errno(0));
            assert_eq!(ef_mask_list_len(std::ptr::null()), 0);
            assert_eq!(errno::errno().0, libc::EINVAL);
        }
    }

    #[test]
    fn mask_list_data_follows_its_contract() {
        unsafe {
            let mut l = list_of(vec![mask(2, 3, CpuAccess::ReadWrite)]);
            let views = ef_mask_list_data(&mut l);
            assert!(!views.is_null());
            assert_eq!(((*views).width, (*views).height), (3, 2));
            assert_eq!(ef_mask_list_data(&mut l), views, "the views are made once");

            let mut empty = list_of(Vec::new());
            errno::set_errno(errno::Errno(libc::EEXIST));
            assert!(!ef_mask_list_data(&mut empty).is_null());
            assert_eq!(errno::errno().0, libc::EEXIST);

            errno::set_errno(errno::Errno(0));
            assert!(ef_mask_list_data(std::ptr::null_mut()).is_null());
            assert_eq!(errno::errno().0, libc::EINVAL);

            let mut unreadable = list_of(vec![mask(2, 2, CpuAccess::Write)]);
            errno::set_errno(errno::Errno(0));
            assert!(ef_mask_list_data(&mut unreadable).is_null());
            assert_eq!(errno::errno().0, libc::EACCES);

            let n = 2048;
            let mut many = list_of((0..n).map(|_| mask(1, 1, CpuAccess::ReadWrite)).collect());
            let refused = {
                let _armed = crate::test_alloc::fail_from(64 * 1024);
                errno::set_errno(errno::Errno(0));
                ef_mask_list_data(&mut many)
            };
            assert!(refused.is_null());
            assert_eq!(errno::errno().0, libc::ENOMEM);
            assert_eq!(
                crate::last_error::ef_image_last_error_bytes(),
                n * std::mem::size_of::<EfSegmentation>()
            );
            let views = ef_mask_list_data(&mut many);
            assert!(!views.is_null(), "a refused call can be made again");
            assert_eq!((*views.add(n - 1)).width, 1);
        }
    }
}
