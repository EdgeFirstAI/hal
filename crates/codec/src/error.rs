// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! Error types for the codec crate.

use std::fmt;

/// A specific image-format feature that the codec does not implement.
///
/// Carried by [`CodecError::Unsupported`]: the data is well-formed but uses
/// a feature the codec does not decode. Corrupt data is
/// [`CodecError::InvalidData`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnsupportedFeature {
    /// JPEG SOF2 (progressive baseline).
    ProgressiveJpeg,
    /// JPEG SOF1 (extended sequential, Huffman coded).
    ExtendedSequentialJpeg,
    /// JPEG SOF9/SOF10/SOF11/SOF13/SOF14/SOF15 (arithmetic coding, in all
    /// sequential/progressive/lossless/hierarchical flavours).
    ArithmeticCodedJpeg,
    /// JPEG SOF3 (lossless predictive).
    LosslessJpeg,
    /// JPEG SOF5/SOF6/SOF7 (hierarchical).
    HierarchicalJpeg,
    /// JPEG sample precision other than 8 bits per channel.
    JpegPrecision {
        /// The unsupported precision reported in the SOF marker.
        bits: u8,
    },
    /// JPEG with a component count other than 1 (greyscale) or 3 (YCbCr).
    JpegComponentCount {
        /// The unsupported component count reported in the SOF marker.
        components: u8,
    },
    /// PNG data was recognised but the `png` feature is disabled in this build.
    PngNotEnabled,
    /// JPEG chroma subsampling configuration where a chroma component is
    /// sampled at a higher rate than luma along some axis.
    JpegChromaSubsampling,
    /// An engine that cannot encode or decode a codec, or, for
    /// [`Engine::Auto`](crate::Engine::Auto), no engine on this machine that
    /// can.
    Codec {
        /// The compressed format asked for.
        codec: crate::Codec,
        /// Encoding or decoding.
        direction: crate::Direction,
        /// The engine asked for.
        engine: crate::Engine,
    },
    /// Buffers to decode into that the device does not import. On the
    /// Synaptics SL1680 every buffer must be a DMA-BUF from a cust DMA heap
    /// (`CMA-CUST-reserved`, `system_cust`, `system-cust-uncached`), and the
    /// process needs read and write access to `/dev/berlin-bm`.
    DmaBufImport,
}

impl fmt::Display for UnsupportedFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProgressiveJpeg => write!(f, "progressive JPEG (SOF2)"),
            Self::ExtendedSequentialJpeg => {
                write!(f, "extended sequential JPEG (SOF1)")
            }
            Self::ArithmeticCodedJpeg => write!(
                f,
                "arithmetic-coded JPEG (SOF9/SOF10/SOF11/SOF13/SOF14/SOF15)"
            ),
            Self::LosslessJpeg => write!(f, "lossless JPEG (SOF3)"),
            Self::HierarchicalJpeg => write!(f, "hierarchical JPEG (SOF5/SOF6/SOF7)"),
            Self::JpegPrecision { bits } => {
                write!(f, "JPEG sample precision {bits} (only 8-bit is supported)")
            }
            Self::JpegComponentCount { components } => {
                write!(
                    f,
                    "JPEG component count {components} (only 1 or 3 are supported)"
                )
            }
            Self::PngNotEnabled => write!(
                f,
                "PNG decoding is not enabled in this build (enable the `png` feature)"
            ),
            Self::JpegChromaSubsampling => {
                write!(f, "JPEG chroma subsampling that exceeds luma sampling rate")
            }
            Self::Codec {
                codec,
                direction,
                engine: crate::Engine::Auto,
            } => write!(f, "{direction} {codec}: no codec engine here can"),
            Self::Codec {
                codec,
                direction,
                engine,
            } => write!(f, "{direction} {codec} on the {engine} engine"),
            Self::DmaBufImport => write!(f, "decoding into buffers the device does not import"),
        }
    }
}

/// Errors from image decoding and video encoding and decoding.
#[derive(Debug)]
pub enum CodecError {
    /// Image dimensions exceed the tensor's capacity.
    InsufficientCapacity {
        /// (width, height) of the decoded image.
        image: (usize, usize),
        /// (width, height) capacity of the destination tensor.
        tensor: (usize, usize),
    },
    /// The tensor's element type is not supported for image decoding.
    UnsupportedDtype(edgefirst_tensor::DType),
    /// The requested pixel format is not supported for this image type.
    UnsupportedFormat(edgefirst_tensor::PixelFormat),
    /// The request is well-formed but not supported: image data using a
    /// feature this decoder does not implement, or a codec the chosen engine
    /// cannot run ([`UnsupportedFeature::Codec`]). The carried
    /// [`UnsupportedFeature`] says which.
    Unsupported(UnsupportedFeature),
    /// The image data is corrupted, truncated, or not a recognized format.
    InvalidData(String),
    /// I/O error reading image data.
    Io(std::io::Error),
    /// An error from the tensor subsystem.
    Tensor(edgefirst_tensor::Error),
    /// No device can do what was asked, for example no hardware video
    /// encoder.
    NoDevice(String),
    /// A configuration the codec or the device rejects.
    InvalidConfig(String),
    /// A source frame that does not match the configuration.
    InvalidInput(String),
    /// A device operation failed.
    Device {
        /// The operation, for example `VIDIOC_QBUF`.
        op: String,
        /// The operating system error.
        source: std::io::Error,
    },
    /// The device did not finish an operation in time.
    Timeout(String),
    /// A video decoder has nowhere to decode to: the caller holds the
    /// frames in its output buffers. Dropping decoded frames gives their
    /// buffers back; a larger pool lets the caller hold more at once.
    PoolExhausted {
        /// Output buffers held by frames the caller has not dropped.
        held: usize,
        /// Output buffers in the pool.
        pool: usize,
    },
    /// An allocation of `bytes` bytes failed, or its size overflowed `usize`
    /// (reported as `usize::MAX`).
    AllocationFailed {
        /// The requested size in bytes.
        bytes: usize,
    },
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientCapacity { image, tensor } => write!(
                f,
                "image dimensions {}×{} exceed tensor capacity {}×{}",
                image.0, image.1, tensor.0, tensor.1,
            ),
            Self::UnsupportedDtype(dt) => {
                write!(f, "unsupported tensor dtype {dt:?} for image decode")
            }
            Self::UnsupportedFormat(pf) => {
                write!(f, "unsupported pixel format {pf:?} for image decode")
            }
            Self::Unsupported(feat) => write!(f, "unsupported: {feat}"),
            Self::InvalidData(msg) => write!(f, "invalid image data: {msg}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Tensor(e) => write!(f, "tensor error: {e}"),
            Self::NoDevice(what) => write!(f, "no device: {what}"),
            Self::InvalidConfig(what) => write!(f, "invalid configuration: {what}"),
            Self::InvalidInput(what) => write!(f, "invalid input: {what}"),
            Self::Device { op, source } => write!(f, "{op} failed: {source}"),
            Self::Timeout(what) => write!(f, "timed out: {what}"),
            Self::PoolExhausted { held, pool } => write!(
                f,
                "{held} of {pool} decoder output buffers are held by frames not yet dropped"
            ),
            Self::AllocationFailed { bytes } => write!(f, "cannot allocate {bytes} bytes"),
        }
    }
}

impl std::error::Error for CodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Tensor(e) => Some(e),
            Self::Device { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl CodecError {
    /// The [`CpuAccessDenied`](edgefirst_tensor::Error::CpuAccessDenied)
    /// refusal this error carries, if any.
    pub fn cpu_access_denied(&self) -> Option<&edgefirst_tensor::Error> {
        match self {
            Self::Tensor(e) => e.cpu_access_denied(),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CodecError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<edgefirst_tensor::Error> for CodecError {
    fn from(e: edgefirst_tensor::Error) -> Self {
        match e {
            edgefirst_tensor::Error::AllocationFailed { bytes } => Self::AllocationFailed { bytes },
            e => Self::Tensor(e),
        }
    }
}

#[cfg(feature = "png")]
impl From<zune_png::error::PngDecodeErrors> for CodecError {
    fn from(e: zune_png::error::PngDecodeErrors) -> Self {
        Self::InvalidData(format!("PNG: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_allocation_failure_converts_to_allocation_failed() {
        let e = CodecError::from(edgefirst_tensor::Error::AllocationFailed { bytes: 42 });
        assert!(matches!(e, CodecError::AllocationFailed { bytes: 42 }));
        let e = CodecError::from(edgefirst_tensor::Error::InvalidSize(3));
        assert!(matches!(
            e,
            CodecError::Tensor(edgefirst_tensor::Error::InvalidSize(3))
        ));
    }
}
