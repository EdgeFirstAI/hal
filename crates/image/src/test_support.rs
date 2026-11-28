// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Test-only helpers: skip reporting and the allocation policy live in the
//! shared `outcome` file; this module adds the DMA and G2D probes.

#[path = "../../tensor/tests/support/outcome.rs"]
#[allow(dead_code)]
mod outcome;
#[allow(unused_imports)]
pub(crate) use outcome::{allocated, current_test, report_skip, Expect};

#[path = "../../tensor/tests/support/dma_require.rs"]
#[allow(dead_code)]
mod dma_require;

/// [`edgefirst_tensor::is_dma_available`] under the `HAL_TEST_REQUIRE_DMA=1`
/// policy: on a lane that requires a DMA heap, an unavailable one fails the
/// calling test.
pub(crate) fn is_dma_available() -> bool {
    dma_require::decide(
        edgefirst_tensor::is_dma_available(),
        dma_require::required(),
        &current_test(),
        "no usable DMA heap (no /dev/dma_heap node, or it is not openable by this user)",
    )
}

/// [`edgefirst_tensor::is_gpu_buffer_available`], under the `HAL_TEST_REQUIRE_DMA=1` policy on Linux
/// where the buffers are DMA-BUFs.
#[cfg_attr(not(feature = "opengl"), allow(dead_code))]
pub(crate) fn is_gpu_buffer_available() -> bool {
    #[cfg(target_os = "linux")]
    return is_dma_available();
    #[cfg(not(target_os = "linux"))]
    edgefirst_tensor::is_gpu_buffer_available()
}

/// Unwraps a DMA-BUF allocation: it must succeed when the heap probe (under
/// `HAL_TEST_REQUIRE_DMA`) says the heap is usable, and may fail with a warning otherwise.
pub(crate) fn dma_allocated<T, E: std::fmt::Debug>(result: Result<T, E>, what: &str) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(e) => allocated(Err(e), what, outcome::expect_dma(is_dma_available())),
    }
}

/// Unwraps a zero-copy GPU buffer allocation (DMA-BUF, IOSurface or D3D11): it must succeed when
/// [`is_gpu_buffer_available`] reports the backing, and may fail with a warning otherwise.
#[cfg_attr(not(feature = "opengl"), allow(dead_code))]
pub(crate) fn gpu_buffer_allocated<T, E: std::fmt::Debug>(
    result: Result<T, E>,
    what: &str,
) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(e) => {
            let expect = if is_gpu_buffer_available() {
                Expect::Succeeds
            } else {
                Expect::MayFail("no zero-copy GPU buffer backing on this host")
            };
            allocated(Err(e), what, expect)
        }
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/327
/// Why a G2D test skips on this host, or `None` when it runs.
///
/// `HAL_TEST_SKIP_G2D=1` skips G2D on a SoC where `libg2d.so.2` loads but G2D
/// is not supported (i.MX 95). Otherwise applies the `HAL_TEST_REQUIRE_G2D=1`
/// policy to `available`.
///
/// # Panics
///
/// When `HAL_TEST_REQUIRE_G2D=1` and `available` is `false`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn g2d_skip_reason(available: bool) -> Option<&'static str> {
    let skip = std::env::var("HAL_TEST_SKIP_G2D").as_deref() == Ok("1");
    let required = std::env::var("HAL_TEST_REQUIRE_G2D").as_deref() == Ok("1");
    g2d_skip_decide(available, skip, required, &current_test())
}

const G2D_UNSUPPORTED: &str = "G2D not supported on this SoC (HAL_TEST_SKIP_G2D=1)";
const G2D_MISSING: &str = "G2D library (libg2d.so.2) not available";

fn g2d_skip_decide(
    available: bool,
    skip: bool,
    required: bool,
    what: &str,
) -> Option<&'static str> {
    if skip {
        return Some(G2D_UNSUPPORTED);
    }
    (!g2d_decide(available, required, what)).then_some(G2D_MISSING)
}

/// Applies the `HAL_TEST_REQUIRE_G2D=1` policy to a G2D availability probe.
///
/// # Panics
///
/// When `HAL_TEST_REQUIRE_G2D=1` and `available` is `false`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn g2d_required_or(available: bool) -> bool {
    let required = std::env::var("HAL_TEST_REQUIRE_G2D").as_deref() == Ok("1");
    g2d_decide(available, required, &current_test())
}

fn g2d_decide(available: bool, required: bool, what: &str) -> bool {
    assert!(
        available || !required,
        "HAL_TEST_REQUIRE_G2D=1 but {what} would have skipped while reporting success: \
         libg2d.so.2 did not load or G2D failed to initialize"
    );
    available
}

#[test]
fn g2d_policy_skips_unless_required() {
    assert!(g2d_decide(true, true, "t"));
    assert!(g2d_decide(true, false, "t"));
    assert!(!g2d_decide(false, false, "t"));
    let required_but_missing = std::panic::catch_unwind(|| g2d_decide(false, true, "t"));
    assert!(required_but_missing.is_err());
}

#[test]
fn g2d_skip_wins_over_availability() {
    assert_eq!(
        g2d_skip_decide(true, true, false, "t"),
        Some(G2D_UNSUPPORTED)
    );
    assert_eq!(
        g2d_skip_decide(false, true, true, "t"),
        Some(G2D_UNSUPPORTED)
    );
    assert_eq!(g2d_skip_decide(true, false, true, "t"), None);
    assert_eq!(g2d_skip_decide(false, false, false, "t"), Some(G2D_MISSING));
}

/// Background of the box-outline fixture; its alpha is not 255.
pub(crate) const BOX_BG: [u8; 4] = [10, 20, 30, 200];
/// Side of the square box-outline fixture.
pub(crate) const BOX_DIM: usize = 32;

/// Draws one box over [`BOX_BG`] with `processor` using `color`, `width`
/// (`None` keeps the processor's) and `opacity`, and returns the RGBA
/// pixels. The box is the middle half of a [`BOX_DIM`]-square image.
pub(crate) fn draw_box_fixture(
    processor: &mut dyn crate::ImageProcessorTrait,
    color: [u8; 4],
    width: Option<u32>,
    opacity: f32,
) -> Vec<u8> {
    use edgefirst_tensor::{CpuAccess, DType, PixelFormat, TensorDyn, TensorMapTrait, TensorTrait};

    let image = || {
        TensorDyn::image(
            BOX_DIM,
            BOX_DIM,
            PixelFormat::Rgba,
            DType::U8,
            None,
            CpuAccess::ReadWrite,
        )
        .unwrap()
    };
    let bg = image();
    {
        let bg_u8 = bg.as_typed::<u8>().unwrap();
        let mut map = bg_u8.map_mut().unwrap();
        for px in map.as_mut_slice().chunks_exact_mut(4) {
            px.copy_from_slice(&BOX_BG);
        }
    }
    let mut dst = image();
    processor.set_class_colors(&[color]).unwrap();
    if let Some(width) = width {
        processor.set_box_line_width(width).unwrap();
    }
    let detect = edgefirst_tensor::DetectBox {
        bbox: [0.25, 0.25, 0.75, 0.75].into(),
        score: 0.9,
        label: 0,
    };
    processor
        .draw_decoded_masks(
            &mut dst,
            &[detect],
            &[],
            crate::MaskOverlay::new()
                .with_background(&bg)
                .with_opacity(opacity),
        )
        .unwrap();
    let dst_u8 = dst.as_typed::<u8>().unwrap();
    let mut flat = vec![0u8; BOX_DIM * BOX_DIM * 4];
    dst_u8.copy_to_flat(&mut flat).unwrap();
    flat
}

/// The fixture's pixel at `(x, y)`.
pub(crate) fn box_px(flat: &[u8], x: usize, y: usize) -> [u8; 4] {
    let o = (y * BOX_DIM + x) * 4;
    flat[o..o + 4].try_into().unwrap()
}

/// The x coordinates on row `y` whose pixel differs from [`BOX_BG`].
pub(crate) fn box_drawn_columns(flat: &[u8], y: usize) -> Vec<usize> {
    (0..BOX_DIM)
        .filter(|&x| box_px(flat, x, y) != BOX_BG)
        .collect()
}

/// The y coordinates in column `x` whose pixel differs from [`BOX_BG`].
pub(crate) fn box_drawn_rows(flat: &[u8], x: usize) -> Vec<usize> {
    (0..BOX_DIM)
        .filter(|&y| box_px(flat, x, y) != BOX_BG)
        .collect()
}

/// `color` blended over [`BOX_BG`] with coverage `alpha / 255`, keeping the
/// background's alpha.
pub(crate) fn box_blend(color: [u8; 4], alpha: u16) -> [u8; 4] {
    let mix = |c: u8, d: u8| ((c as u16 * alpha + d as u16 * (255 - alpha)) / 255) as u8;
    [
        mix(color[0], BOX_BG[0]),
        mix(color[1], BOX_BG[1]),
        mix(color[2], BOX_BG[2]),
        BOX_BG[3],
    ]
}

/// The columns (on a middle row) or rows (in a middle column) a `width`-pixel
/// outline of the fixture's box covers: `width` pixels outside each edge,
/// clipped at the image border.
pub(crate) fn box_expected_span(width: usize) -> Vec<usize> {
    let (lo, hi) = (BOX_DIM / 4, BOX_DIM * 3 / 4);
    (lo.saturating_sub(width)..lo)
        .chain(hi..(hi + width).min(BOX_DIM))
        .collect()
}

#[cfg(target_os = "macos")]
pub(crate) use corevideo::{corevideo_buffer, CoreVideoBuffer};

#[cfg(target_os = "macos")]
mod corevideo {
    use std::ffi::c_void;

    type CFTypeRef = *const c_void;

    #[repr(C)]
    struct CFDictionaryKeyCallBacks {
        _opaque: [usize; 6],
    }

    #[repr(C)]
    struct CFDictionaryValueCallBacks {
        _opaque: [usize; 5],
    }

    #[allow(clippy::duplicated_attributes)]
    #[link(name = "CoreVideo", kind = "framework")]
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCVPixelBufferIOSurfacePropertiesKey: CFTypeRef;
        static kCFTypeDictionaryKeyCallBacks: CFDictionaryKeyCallBacks;
        static kCFTypeDictionaryValueCallBacks: CFDictionaryValueCallBacks;

        fn CFDictionaryCreate(
            allocator: CFTypeRef,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            count: isize,
            key_callbacks: *const CFDictionaryKeyCallBacks,
            value_callbacks: *const CFDictionaryValueCallBacks,
        ) -> CFTypeRef;
        fn CFRelease(object: CFTypeRef);

        fn CVPixelBufferCreate(
            allocator: CFTypeRef,
            width: usize,
            height: usize,
            pixel_format: u32,
            attributes: CFTypeRef,
            out: *mut *mut c_void,
        ) -> i32;
        fn CVPixelBufferGetIOSurface(buffer: *mut c_void) -> *mut c_void;
        fn CVPixelBufferLockBaseAddress(buffer: *mut c_void, flags: u64) -> i32;
        fn CVPixelBufferUnlockBaseAddress(buffer: *mut c_void, flags: u64) -> i32;
        fn CVPixelBufferGetPlaneCount(buffer: *mut c_void) -> usize;
        fn CVPixelBufferGetBaseAddress(buffer: *mut c_void) -> *mut c_void;
        fn CVPixelBufferGetBytesPerRow(buffer: *mut c_void) -> usize;
        fn CVPixelBufferGetHeight(buffer: *mut c_void) -> usize;
        fn CVPixelBufferGetBaseAddressOfPlane(buffer: *mut c_void, plane: usize) -> *mut c_void;
        fn CVPixelBufferGetBytesPerRowOfPlane(buffer: *mut c_void, plane: usize) -> usize;
        fn CVPixelBufferGetHeightOfPlane(buffer: *mut c_void, plane: usize) -> usize;
        fn CVPixelBufferRelease(buffer: *mut c_void);
    }

    /// An IOSurface-backed CoreVideo pixel buffer, released on drop.
    pub(crate) struct CoreVideoBuffer {
        buffer: *mut c_void,
    }

    /// Creates an IOSurface-backed CoreVideo buffer of the four-character
    /// pixel format `fourcc`.
    pub(crate) fn corevideo_buffer(
        width: usize,
        height: usize,
        fourcc: &[u8; 4],
    ) -> CoreVideoBuffer {
        let mut buffer: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            let empty = CFDictionaryCreate(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            let key = kCVPixelBufferIOSurfacePropertiesKey;
            let attributes = CFDictionaryCreate(
                std::ptr::null(),
                &key,
                &empty,
                1,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            let rc = CVPixelBufferCreate(
                std::ptr::null(),
                width,
                height,
                u32::from_be_bytes(*fourcc),
                attributes,
                &mut buffer,
            );
            CFRelease(attributes);
            CFRelease(empty);
            rc
        };
        assert_eq!(rc, 0, "CVPixelBufferCreate failed (rc={rc})");
        assert!(!buffer.is_null());
        CoreVideoBuffer { buffer }
    }

    impl CoreVideoBuffer {
        /// The backing `IOSurfaceRef`, valid while this buffer lives.
        pub(crate) fn surface(&self) -> *mut c_void {
            let surface = unsafe { CVPixelBufferGetIOSurface(self.buffer) };
            assert!(!surface.is_null(), "pixel buffer has no IOSurface");
            surface
        }

        /// Calls `f(plane, row, bytes)` for every row of every plane, where
        /// `bytes` is the whole row at the plane's pitch. A non-planar buffer
        /// is plane 0.
        pub(crate) fn fill_rows(&self, mut f: impl FnMut(usize, usize, &mut [u8])) {
            unsafe {
                assert_eq!(CVPixelBufferLockBaseAddress(self.buffer, 0), 0);
                let planes = CVPixelBufferGetPlaneCount(self.buffer);
                let layout: Vec<(*mut u8, usize, usize)> = if planes == 0 {
                    vec![(
                        CVPixelBufferGetBaseAddress(self.buffer) as *mut u8,
                        CVPixelBufferGetBytesPerRow(self.buffer),
                        CVPixelBufferGetHeight(self.buffer),
                    )]
                } else {
                    (0..planes)
                        .map(|p| {
                            (
                                CVPixelBufferGetBaseAddressOfPlane(self.buffer, p) as *mut u8,
                                CVPixelBufferGetBytesPerRowOfPlane(self.buffer, p),
                                CVPixelBufferGetHeightOfPlane(self.buffer, p),
                            )
                        })
                        .collect()
                };
                for (plane, &(base, pitch, rows)) in layout.iter().enumerate() {
                    for row in 0..rows {
                        let bytes = std::slice::from_raw_parts_mut(base.add(row * pitch), pitch);
                        f(plane, row, bytes);
                    }
                }
                assert_eq!(CVPixelBufferUnlockBaseAddress(self.buffer, 0), 0);
            }
        }

        /// Calls `f` with the bytes from the end of plane 0's last row to the
        /// start of plane 1. Panics on a buffer with fewer than two planes.
        pub(crate) fn between_planes(&self, f: impl FnOnce(&mut [u8])) {
            unsafe {
                assert_eq!(CVPixelBufferLockBaseAddress(self.buffer, 0), 0);
                assert!(CVPixelBufferGetPlaneCount(self.buffer) >= 2);
                let end = (CVPixelBufferGetBaseAddressOfPlane(self.buffer, 0) as *mut u8).add(
                    CVPixelBufferGetBytesPerRowOfPlane(self.buffer, 0)
                        * CVPixelBufferGetHeightOfPlane(self.buffer, 0),
                );
                let next = CVPixelBufferGetBaseAddressOfPlane(self.buffer, 1) as *mut u8;
                let len = (next as usize)
                    .checked_sub(end as usize)
                    .expect("plane 1 starts before plane 0 ends");
                f(std::slice::from_raw_parts_mut(end, len));
                assert_eq!(CVPixelBufferUnlockBaseAddress(self.buffer, 0), 0);
            }
        }
    }

    impl Drop for CoreVideoBuffer {
        fn drop(&mut self) {
            unsafe { CVPixelBufferRelease(self.buffer) };
        }
    }
}

/// Block until `fence` signals; panics when it has not signalled within five seconds.
pub(crate) fn wait_completion_fence(fence: crate::CompletionFence) {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut pfd = libc::pollfd {
            fd: fence.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` names a descriptor `fence` keeps open for the call.
        let ready = unsafe { libc::poll(&mut pfd, 1, 5000) };
        assert_eq!(ready, 1, "the fence did not signal within 5 seconds");
        assert_eq!(
            pfd.revents & (libc::POLLIN | libc::POLLERR | libc::POLLHUP | libc::POLLNVAL),
            libc::POLLIN,
            "the fence descriptor polled as {:#x}, not readable",
            pfd.revents
        );
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        #[link(name = "kernel32")]
        extern "system" {
            fn WaitForSingleObject(handle: *mut std::ffi::c_void, milliseconds: u32) -> u32;
        }
        // SAFETY: `fence` owns a live Win32 event handle for the call.
        let waited = unsafe { WaitForSingleObject(fence.as_raw_handle() as _, 5000) };
        assert_eq!(waited, 0, "the fence was not set within 5 seconds");
    }
}
