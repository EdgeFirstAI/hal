// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Shared utilities for image processing benchmarks.
#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![allow(dead_code, unused_imports)]

use edgefirst_tensor::PixelFormat;
use std::path::Path;
use std::sync::{LazyLock, OnceLock};

#[cfg(target_os = "linux")]
use edgefirst_image::G2DProcessor;
#[cfg(target_os = "linux")]
use edgefirst_tensor::{DType, TensorDyn, TensorMemory};

// Re-export the benchmark harness from the shared crate.
pub use edgefirst_bench::{run_bench, BenchResult, BenchSuite};

// =============================================================================
// Hardware Availability Cache
// =============================================================================

static G2D_AVAILABLE: OnceLock<bool> = OnceLock::new();
#[cfg(all(target_os = "linux", feature = "opengl"))]
static OPENGL_AVAILABLE: OnceLock<bool> = OnceLock::new();

// =============================================================================
// Hardware Detection
// =============================================================================

/// Check if DMA memory allocation is available on this system.
#[cfg(target_os = "linux")]
pub fn dma_available() -> bool {
    TensorDyn::image(
        64,
        64,
        PixelFormat::Rgba,
        DType::U8,
        Some(TensorMemory::DmaBuf),
        edgefirst_tensor::CpuAccess::ReadWrite,
    )
    .is_ok()
}

#[cfg(not(target_os = "linux"))]
pub fn dma_available() -> bool {
    false
}

/// Check if G2D hardware acceleration is available.
#[cfg(target_os = "linux")]
pub fn g2d_available() -> bool {
    *G2D_AVAILABLE.get_or_init(|| dma_available() && G2DProcessor::new().is_ok())
}

#[cfg(not(target_os = "linux"))]
pub fn g2d_available() -> bool {
    false
}

/// Check if OpenGL hardware acceleration is available.
#[cfg(all(target_os = "linux", feature = "opengl"))]
pub fn opengl_available() -> bool {
    use edgefirst_image::GLProcessorThreaded;
    *OPENGL_AVAILABLE.get_or_init(|| dma_available() && GLProcessorThreaded::new(None).is_ok())
}

#[cfg(not(all(target_os = "linux", feature = "opengl")))]
pub fn opengl_available() -> bool {
    false
}

// =============================================================================
// Test Data
// =============================================================================

/// Locate a test file in the testdata directory, handling different working
/// directories.
pub fn find_testdata_path(filename: &str) -> std::path::PathBuf {
    // Honor EDGEFIRST_TESTDATA_DIR first.
    if let Ok(dir) = std::env::var("EDGEFIRST_TESTDATA_DIR") {
        let path = Path::new(&dir).join(filename);
        if path.exists() {
            return path;
        }
    }

    let candidates = [
        Path::new("testdata").join(filename),
        Path::new("../testdata").join(filename),
        Path::new("../../testdata").join(filename),
        Path::new("../../../testdata").join(filename),
    ];

    for path in &candidates {
        if path.exists() {
            return path.clone();
        }
    }

    panic!("Unable to locate test file: {filename}");
}

/// Get the human-readable name for a PixelFormat.
pub fn format_name(f: PixelFormat) -> &'static str {
    match f {
        PixelFormat::Yuyv => "YUYV",
        PixelFormat::Vyuy => "VYUY",
        PixelFormat::Nv12 => "NV12",
        PixelFormat::Rgb => "RGB",
        PixelFormat::Rgba => "RGBA",
        PixelFormat::PlanarRgb => "8BPS",
        PixelFormat::Bgra => "BGRA",
        PixelFormat::Nv16 => "NV16",
        PixelFormat::Nv24 => "NV24",
        PixelFormat::Grey => "GREY",
        _ => "???",
    }
}

// =============================================================================
// Letterbox Calculation
// =============================================================================

/// Calculate letterbox dimensions to fit source into destination while
/// preserving aspect ratio.
///
/// Returns (left_offset, top_offset, scaled_width, scaled_height).
pub fn calculate_letterbox(
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (usize, usize, usize, usize) {
    let src_aspect = src_w as f64 / src_h as f64;
    let dst_aspect = dst_w as f64 / dst_h as f64;

    let (new_w, new_h) = if src_aspect > dst_aspect {
        let new_h = (dst_w as f64 / src_aspect).round() as usize;
        (dst_w, new_h)
    } else {
        let new_w = (dst_h as f64 * src_aspect).round() as usize;
        (new_w, dst_h)
    };

    let left = (dst_w - new_w) / 2;
    let top = (dst_h - new_h) / 2;

    (left, top, new_w, new_h)
}

// =============================================================================
// Benchmark Configuration
// =============================================================================

/// Configuration for a single benchmark case.
#[derive(Clone)]
pub struct BenchConfig {
    pub in_w: usize,
    pub in_h: usize,
    pub out_w: usize,
    pub out_h: usize,
    pub in_fmt: PixelFormat,
    pub out_fmt: PixelFormat,
}

impl BenchConfig {
    /// Create a new benchmark configuration.
    pub fn new(
        in_w: usize,
        in_h: usize,
        out_w: usize,
        out_h: usize,
        in_fmt: PixelFormat,
        out_fmt: PixelFormat,
    ) -> Self {
        Self {
            in_w,
            in_h,
            out_w,
            out_h,
            in_fmt,
            out_fmt,
        }
    }

    /// Generate a human-readable benchmark ID.
    pub fn id(&self) -> String {
        if self.in_w == self.out_w && self.in_h == self.out_h {
            format!(
                "{}x{}/{}->{}",
                self.in_w,
                self.in_h,
                format_name(self.in_fmt),
                format_name(self.out_fmt)
            )
        } else {
            format!(
                "{}x{}/{}->{}x{}/{}",
                self.in_w,
                self.in_h,
                format_name(self.in_fmt),
                self.out_w,
                self.out_h,
                format_name(self.out_fmt)
            )
        }
    }

    /// Calculate throughput in bytes based on input size.
    pub fn throughput(&self) -> u64 {
        let bytes = match self.in_fmt {
            PixelFormat::Yuyv | PixelFormat::Vyuy => self.in_w * self.in_h * 2,
            PixelFormat::Nv12 => self.in_w * self.in_h * 3 / 2,
            PixelFormat::Nv16 => self.in_w * self.in_h * 2, // 4:2:2 like YUYV
            PixelFormat::Rgb | PixelFormat::PlanarRgb => self.in_w * self.in_h * 3,
            PixelFormat::Rgba => self.in_w * self.in_h * 4,
            PixelFormat::Bgra => self.in_w * self.in_h * 4,
            PixelFormat::Grey => self.in_w * self.in_h,
            _ => self.in_w * self.in_h,
        };
        bytes as u64
    }
}

// =============================================================================
// Test Data (loaded from testdata/ at first access; resolution via
// EDGEFIRST_TESTDATA_DIR or workspace fallback — see edgefirst_bench::testdata)
// =============================================================================

pub static CAMERA_720P_YUYV: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera720p.yuyv"));
pub static CAMERA_720P_VYUY: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera720p.vyuy"));
pub static CAMERA_720P_NV12: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera720p.nv12"));
pub static CAMERA_720P_RGB: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera720p.rgb"));
pub static CAMERA_VGA_YUYV: LazyLock<Vec<u8>> = LazyLock::new(|| {
    (0..640u32 * 480 * 2)
        .map(|i| (i.wrapping_mul(31) >> 3) as u8)
        .collect()
});
pub static CAMERA_1080P_YUYV: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera1080p.yuyv"));
pub static CAMERA_1080P_NV12: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera1080p.nv12"));
pub static CAMERA_1080P_RGB: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera1080p.rgb"));
pub static CAMERA_1080P_VYUY: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera1080p.vyuy"));
pub static CAMERA_4K_YUYV: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera4k.yuyv"));
pub static CAMERA_4K_VYUY: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera4k.vyuy"));
pub static CAMERA_4K_NV12: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera4k.nv12"));
pub static CAMERA_4K_RGB: LazyLock<Vec<u8>> =
    LazyLock::new(|| edgefirst_bench::testdata::read("camera4k.rgb"));

// NV16 is 4:2:2 semi-planar: Y plane (W*H) + interleaved UV plane (W*H).
// Synthetic mid-gray data.
static CAMERA_1080P_NV16: LazyLock<Vec<u8>> = LazyLock::new(|| vec![128u8; 1920 * 1080 * 2]);

// RGBA synthetic mid-gray data for format conversion benchmarks (e.g. RGBA ->
// BGRA, RGBA -> GREY).
static CAMERA_1080P_RGBA: LazyLock<Vec<u8>> = LazyLock::new(|| vec![128u8; 1920 * 1080 * 4]);

/// Get embedded test data for a given resolution and format.
pub fn get_test_data(width: usize, height: usize, format: PixelFormat) -> &'static [u8] {
    match (width, height, format) {
        (1280, 720, PixelFormat::Yuyv) => &CAMERA_720P_YUYV,
        (1280, 720, PixelFormat::Vyuy) => &CAMERA_720P_VYUY,
        (1280, 720, PixelFormat::Nv12) => &CAMERA_720P_NV12,
        (1280, 720, PixelFormat::Rgb) => &CAMERA_720P_RGB,
        (640, 480, PixelFormat::Yuyv) => &CAMERA_VGA_YUYV,
        (1920, 1080, PixelFormat::Yuyv) => &CAMERA_1080P_YUYV,
        (1920, 1080, PixelFormat::Vyuy) => &CAMERA_1080P_VYUY,
        (1920, 1080, PixelFormat::Nv12) => &CAMERA_1080P_NV12,
        (1920, 1080, PixelFormat::Nv16) => &CAMERA_1080P_NV16,
        (1920, 1080, PixelFormat::Rgb) => &CAMERA_1080P_RGB,
        (1920, 1080, PixelFormat::Rgba) => &CAMERA_1080P_RGBA,
        (3840, 2160, PixelFormat::Yuyv) => &CAMERA_4K_YUYV,
        (3840, 2160, PixelFormat::Vyuy) => &CAMERA_4K_VYUY,
        (3840, 2160, PixelFormat::Nv12) => &CAMERA_4K_NV12,
        (3840, 2160, PixelFormat::Rgb) => &CAMERA_4K_RGB,
        _ => panic!("No test data for {}x{} {:?}", width, height, format),
    }
}
