// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    NotFound(String),
    Library(libloading::Error),
    JpegEncoding(jpeg_encoder::EncodingError),
    #[cfg(feature = "codec")]
    Codec(edgefirst_codec::CodecError),
    ResizeImageBuffer(fast_image_resize::ImageBufferError),
    Resize(fast_image_resize::ResizeError),
    Yuv(yuv::YuvError),
    #[cfg(target_os = "linux")]
    G2D(g2d_sys::Error),
    Tensor(edgefirst_tensor::Error),
    NotImplemented(String),
    NotSupported(String),
    InvalidShape(String),
    /// Two tensor arguments that must be distinct reference the same
    /// underlying buffer (e.g. `dst` and `background` in a draw call).
    AliasedBuffers(String),
    #[cfg(feature = "opengl")]
    EGL(edgefirst_egl::Error),
    GLVersion(String),
    #[cfg(feature = "opengl")]
    EGLLoad(edgefirst_egl::LoadError<libloading::Error>),
    #[cfg(target_os = "linux")]
    #[cfg(feature = "opengl")]
    GbmInvalidFd(gbm::InvalidFdError),
    #[cfg(target_os = "linux")]
    #[cfg(feature = "opengl")]
    GbmFrontBuffer(gbm::FrontBufferError),
    OpenGl(String),
    Internal(String),
    CropInvalid(String),
    /// Convert options that cannot apply to the destination (normalization
    /// coefficients, quantization).
    InvalidOptions(String),
    ForcedBackendUnavailable(String),
    /// A GPU backend declined a convert and the CPU fallback was refused
    /// because a tensor's declared CPU access does not cover it.
    CpuFallbackDenied {
        /// Why each GPU backend declined, as `backend: reason` entries.
        declined: String,
        /// The CPU backend's refusal, an
        /// [`edgefirst_tensor::Error::CpuAccessDenied`].
        denied: edgefirst_tensor::Error,
    },
    NoConverter,
    NotAnImage,
    UnsupportedFormat(String),
    /// An allocation of `bytes` bytes failed, or its size overflowed `usize`
    /// (reported as `usize::MAX`).
    AllocationFailed {
        /// The requested size in bytes.
        bytes: usize,
    },
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Error::Io(err)
    }
}

impl From<libloading::Error> for Error {
    fn from(err: libloading::Error) -> Self {
        Error::Library(err)
    }
}

impl From<jpeg_encoder::EncodingError> for Error {
    fn from(err: jpeg_encoder::EncodingError) -> Self {
        Error::JpegEncoding(err)
    }
}

#[cfg(feature = "codec")]
impl From<edgefirst_codec::CodecError> for Error {
    fn from(err: edgefirst_codec::CodecError) -> Self {
        match err {
            edgefirst_codec::CodecError::AllocationFailed { bytes }
            | edgefirst_codec::CodecError::Tensor(edgefirst_tensor::Error::AllocationFailed {
                bytes,
            }) => Error::AllocationFailed { bytes },
            err => Error::Codec(err),
        }
    }
}

impl From<fast_image_resize::ImageBufferError> for Error {
    fn from(err: fast_image_resize::ImageBufferError) -> Self {
        Error::ResizeImageBuffer(err)
    }
}

impl From<fast_image_resize::ResizeError> for Error {
    fn from(err: fast_image_resize::ResizeError) -> Self {
        Error::Resize(err)
    }
}

impl From<yuv::YuvError> for Error {
    fn from(err: yuv::YuvError) -> Self {
        Error::Yuv(err)
    }
}

#[cfg(target_os = "linux")]
impl From<g2d_sys::Error> for Error {
    fn from(err: g2d_sys::Error) -> Self {
        Error::G2D(err)
    }
}

impl From<edgefirst_tensor::Error> for Error {
    fn from(err: edgefirst_tensor::Error) -> Self {
        match err {
            edgefirst_tensor::Error::AllocationFailed { bytes } => {
                Error::AllocationFailed { bytes }
            }
            err => Error::Tensor(err),
        }
    }
}

#[cfg(feature = "opengl")]
impl From<edgefirst_egl::Error> for Error {
    fn from(err: edgefirst_egl::Error) -> Self {
        Error::EGL(err)
    }
}

#[cfg(feature = "opengl")]
impl From<edgefirst_egl::LoadError<libloading::Error>> for Error {
    fn from(err: edgefirst_egl::LoadError<libloading::Error>) -> Self {
        Error::EGLLoad(err)
    }
}

#[cfg(target_os = "linux")]
#[cfg(feature = "opengl")]
impl From<gbm::InvalidFdError> for Error {
    fn from(err: gbm::InvalidFdError) -> Self {
        Error::GbmInvalidFd(err)
    }
}

#[cfg(target_os = "linux")]
#[cfg(feature = "opengl")]
impl From<gbm::FrontBufferError> for Error {
    fn from(err: gbm::FrontBufferError) -> Self {
        Error::GbmFrontBuffer(err)
    }
}

#[cfg(target_os = "linux")]
#[cfg(feature = "opengl")]
impl From<edgefirst_gl::Error> for Error {
    fn from(err: edgefirst_gl::Error) -> Self {
        Error::OpenGl(err.to_string())
    }
}

impl From<ndarray::ShapeError> for Error {
    fn from(err: ndarray::ShapeError) -> Self {
        Error::Internal(format!("{err}"))
    }
}

impl From<fast_image_resize::CropBoxError> for Error {
    fn from(err: fast_image_resize::CropBoxError) -> Self {
        Error::Internal(format!("{err}"))
    }
}

impl Error {
    /// The [`CpuAccessDenied`](edgefirst_tensor::Error::CpuAccessDenied)
    /// refusal this error carries, if any: directly, inside a
    /// [`CpuFallbackDenied`](Error::CpuFallbackDenied), or from a codec.
    pub fn cpu_access_denied(&self) -> Option<&edgefirst_tensor::Error> {
        match self {
            Error::Tensor(e) => e.cpu_access_denied(),
            Error::CpuFallbackDenied { denied, .. } => Some(denied),
            #[cfg(feature = "codec")]
            Error::Codec(e) => e.cpu_access_denied(),
            _ => None,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Tensor(e) => write!(f, "Tensor({e})"),
            Error::CpuFallbackDenied { declined, denied } => write!(
                f,
                "the GPU path declined this convert ({declined}) and the CPU fallback \
                 was refused: {denied}"
            ),
            _ => write!(f, "{self:?}"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_allocation_failure_converts_to_allocation_failed() {
        let e = Error::from(edgefirst_tensor::Error::AllocationFailed { bytes: 42 });
        assert!(matches!(e, Error::AllocationFailed { bytes: 42 }));
        let e = Error::from(edgefirst_tensor::Error::InvalidSize(3));
        assert!(matches!(
            e,
            Error::Tensor(edgefirst_tensor::Error::InvalidSize(3))
        ));
    }

    #[cfg(feature = "codec")]
    #[test]
    fn codec_allocation_failure_converts_to_allocation_failed() {
        use edgefirst_codec::CodecError;
        let e = Error::from(CodecError::AllocationFailed { bytes: 42 });
        assert!(matches!(e, Error::AllocationFailed { bytes: 42 }));
        let e = Error::from(CodecError::Tensor(
            edgefirst_tensor::Error::AllocationFailed { bytes: 43 },
        ));
        assert!(matches!(e, Error::AllocationFailed { bytes: 43 }));
        let e = Error::from(CodecError::Tensor(edgefirst_tensor::Error::InvalidSize(3)));
        assert!(matches!(
            e,
            Error::Codec(CodecError::Tensor(edgefirst_tensor::Error::InvalidSize(3)))
        ));
    }

    #[test]
    fn test_image_error_display() {
        let e = Error::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "file missing",
        ));
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("Io") && msg.contains("file missing"),
            "unexpected Io message: {msg}"
        );

        let e = Error::NotFound("texture.png".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("NotFound") && msg.contains("texture.png"),
            "unexpected NotFound message: {msg}"
        );

        let e = Error::Tensor(edgefirst_tensor::Error::InvalidSize(42));
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("Tensor") && msg.contains("InvalidSize"),
            "unexpected Tensor message: {msg}"
        );

        let e = Error::NotImplemented("webp".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("NotImplemented") && msg.contains("webp"),
            "unexpected NotImplemented message: {msg}"
        );

        let e = Error::NotSupported("bmp format".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("NotSupported") && msg.contains("bmp format"),
            "unexpected NotSupported message: {msg}"
        );

        let e = Error::InvalidShape("wrong dims".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("InvalidShape") && msg.contains("wrong dims"),
            "unexpected InvalidShape message: {msg}"
        );

        let e = Error::GLVersion("4.5 required".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("GLVersion") && msg.contains("4.5 required"),
            "unexpected GLVersion message: {msg}"
        );

        let e = Error::OpenGl("shader compile failed".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("OpenGl") && msg.contains("shader compile failed"),
            "unexpected OpenGl message: {msg}"
        );

        let e = Error::Internal("unexpected state".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("Internal") && msg.contains("unexpected state"),
            "unexpected Internal message: {msg}"
        );

        let e = Error::CropInvalid("out of bounds".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("CropInvalid") && msg.contains("out of bounds"),
            "unexpected CropInvalid message: {msg}"
        );

        let e = Error::ForcedBackendUnavailable("g2d".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("ForcedBackendUnavailable") && msg.contains("g2d"),
            "unexpected ForcedBackendUnavailable message: {msg}"
        );

        let e = Error::NoConverter;
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("NoConverter"),
            "unexpected NoConverter message: {msg}"
        );

        let e = Error::NotAnImage;
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("NotAnImage"),
            "unexpected NotAnImage message: {msg}"
        );

        let e = Error::UnsupportedFormat("tiff".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("UnsupportedFormat") && msg.contains("tiff"),
            "unexpected UnsupportedFormat message: {msg}"
        );
    }
}
