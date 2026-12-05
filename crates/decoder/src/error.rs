// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! [`DecoderError`] and the [`DecoderResult`] alias returned across the crate.

use core::fmt;

/// `Result` alias defaulting the error type to [`DecoderError`].
pub type DecoderResult<T, E = DecoderError> = std::result::Result<T, E>;

#[derive(Debug)]
pub enum DecoderError {
    /// An internal error occurred
    Internal(String),
    /// An operation was requested that is not supported
    NotSupported(String),
    /// An invalid tensor shape was given
    InvalidShape(String),
    /// An error occurred while parsing YAML
    Yaml(serde_yaml::Error),
    /// An error occurred while parsing JSON
    Json(serde_json::Error),
    /// Attempted to build a decoder without configuration
    NoConfig,
    /// The provided decoder configuration was invalid
    InvalidConfig(String),
    /// An error occurred with ndarray shape operations
    NDArrayShape(ndarray::ShapeError),
    /// Schema-declared per-scale child dtype != bound tensor dtype at run time.
    DtypeMismatch {
        expected: edgefirst_tensor::DType,
        actual: edgefirst_tensor::DType,
        role: &'static str,
        level: usize,
    },
    /// Integer tensor bound to a role that requires dequantization, but the
    /// tensor carries no `Quantization` metadata. The upstream inference layer
    /// must call `tensor.set_quantization(...)` before invoking the decoder,
    /// or callers may use `per_scale::apply_schema_quant()` as a fallback.
    QuantMissing {
        dtype: edgefirst_tensor::DType,
        role: &'static str,
        level: usize,
    },
    /// A dispatch variant was constructed but no concrete kernel matched
    /// it.
    KernelDispatchUnreachable(String),
    /// `EDGEFIRST_DECODER_FORCE_KERNEL` requested a tier whose features
    /// the running CPU doesn't support.
    ForcedKernelUnavailable {
        tier: &'static str,
        missing_feature: &'static str,
    },
    /// A caller tensor refused the operation, e.g. a CPU access its declared
    /// [`CpuAccess`](edgefirst_tensor::CpuAccess) does not cover.
    Tensor(edgefirst_tensor::Error),
    /// An allocation of `bytes` bytes failed, or its size overflowed `usize`
    /// (reported as `usize::MAX`).
    AllocationFailed {
        /// The requested size in bytes.
        bytes: usize,
    },
}

impl fmt::Display for DecoderError {
    /// Formats the error for display
    /// # Arguments
    /// * `f` - The formatter to write to
    /// # Returns
    /// A result indicating success or failure
    /// # Examples
    /// ```rust
    /// use edgefirst_decoder::DecoderError;
    /// let err = DecoderError::InvalidConfig("The config was invalid".to_string());
    /// println!("{}", err);
    /// ```
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecoderError::Tensor(e) => write!(f, "Tensor({e})"),
            DecoderError::AllocationFailed { bytes } => write!(f, "cannot allocate {bytes} bytes"),
            _ => write!(f, "{self:?}"),
        }
    }
}

impl std::error::Error for DecoderError {}

impl DecoderError {
    /// The [`CpuAccessDenied`](edgefirst_tensor::Error::CpuAccessDenied)
    /// refusal this error carries, if any.
    pub fn cpu_access_denied(&self) -> Option<&edgefirst_tensor::Error> {
        match self {
            DecoderError::Tensor(e) => e.cpu_access_denied(),
            _ => None,
        }
    }

    /// A failed map: a `CpuAccessDenied` refusal stays typed as
    /// [`DecoderError::Tensor`], an allocation failure becomes
    /// [`DecoderError::AllocationFailed`], any other error goes through `other`.
    pub(crate) fn from_map(
        e: edgefirst_tensor::Error,
        other: impl FnOnce(edgefirst_tensor::Error) -> DecoderError,
    ) -> DecoderError {
        match e {
            e @ edgefirst_tensor::Error::CpuAccessDenied { .. } => DecoderError::Tensor(e),
            edgefirst_tensor::Error::AllocationFailed { bytes } => {
                DecoderError::AllocationFailed { bytes }
            }
            e => other(e),
        }
    }
}

impl From<edgefirst_tensor::Error> for DecoderError {
    fn from(err: edgefirst_tensor::Error) -> Self {
        match err {
            edgefirst_tensor::Error::AllocationFailed { bytes } => {
                DecoderError::AllocationFailed { bytes }
            }
            err => DecoderError::Tensor(err),
        }
    }
}

impl From<edgefirst_kernels::KernelError> for DecoderError {
    fn from(err: edgefirst_kernels::KernelError) -> Self {
        use edgefirst_kernels::KernelError;
        match err {
            KernelError::AllocationFailed { bytes } => DecoderError::AllocationFailed { bytes },
            KernelError::ForcedTierUnavailable {
                tier,
                missing_feature,
            } => DecoderError::ForcedKernelUnavailable {
                tier,
                missing_feature,
            },
            KernelError::Unsupported(m) => DecoderError::NotSupported(m.into_owned()),
            err => DecoderError::Internal(err.to_string()),
        }
    }
}

#[cfg(feature = "tracker")]
impl From<edgefirst_tracker::TrackerError> for DecoderError {
    fn from(err: edgefirst_tracker::TrackerError) -> Self {
        match err {
            edgefirst_tracker::TrackerError::AllocationFailed { bytes } => {
                DecoderError::AllocationFailed { bytes }
            }
            err => DecoderError::Internal(err.to_string()),
        }
    }
}

impl From<serde_yaml::Error> for DecoderError {
    fn from(err: serde_yaml::Error) -> Self {
        DecoderError::Yaml(err)
    }
}

impl From<serde_json::Error> for DecoderError {
    fn from(err: serde_json::Error) -> Self {
        DecoderError::Json(err)
    }
}

impl From<ndarray::ShapeError> for DecoderError {
    fn from(err: ndarray::ShapeError) -> Self {
        DecoderError::NDArrayShape(err)
    }
}

/// Formats the shapes of tensors as a list.
pub(crate) struct Shapes<'a, 'b>(pub(crate) &'a [&'b edgefirst_tensor::TensorDyn]);

impl std::fmt::Debug for Shapes<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|t| t.shape()))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_allocation_failure_converts_to_allocation_failed() {
        let e = DecoderError::from(edgefirst_tensor::Error::AllocationFailed { bytes: 42 });
        assert!(matches!(e, DecoderError::AllocationFailed { bytes: 42 }));
        assert_eq!(e.to_string(), "cannot allocate 42 bytes");
        let e = DecoderError::from_map(
            edgefirst_tensor::Error::AllocationFailed { bytes: 7 },
            |e| DecoderError::Internal(e.to_string()),
        );
        assert!(matches!(e, DecoderError::AllocationFailed { bytes: 7 }));
        let e = DecoderError::from(edgefirst_tensor::Error::InvalidSize(3));
        assert!(matches!(
            e,
            DecoderError::Tensor(edgefirst_tensor::Error::InvalidSize(3))
        ));
    }

    #[test]
    fn kernel_errors_convert_by_kind() {
        use edgefirst_kernels::KernelError;
        assert!(matches!(
            DecoderError::from(KernelError::AllocationFailed { bytes: 9 }),
            DecoderError::AllocationFailed { bytes: 9 }
        ));
        assert!(matches!(
            DecoderError::from(KernelError::ForcedTierUnavailable {
                tier: "a",
                missing_feature: "b",
            }),
            DecoderError::ForcedKernelUnavailable {
                tier: "a",
                missing_feature: "b",
            }
        ));
        assert!(matches!(
            DecoderError::from(KernelError::Unsupported("x".into())),
            DecoderError::NotSupported(m) if m == "x"
        ));
        assert!(matches!(
            DecoderError::from(KernelError::InvalidArgument("y")),
            DecoderError::Internal(m) if m == "invalid argument: y"
        ));
    }

    #[cfg(feature = "tracker")]
    #[test]
    fn tracker_allocation_failure_converts_to_allocation_failed() {
        let e = DecoderError::from(edgefirst_tracker::TrackerError::AllocationFailed { bytes: 5 });
        assert!(matches!(e, DecoderError::AllocationFailed { bytes: 5 }));
    }

    #[test]
    fn test_decoder_error_display() {
        let e = DecoderError::Internal("something broke".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("Internal") && msg.contains("something broke"),
            "unexpected Internal message: {msg}"
        );

        let e = DecoderError::NotSupported("yolov99".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("NotSupported") && msg.contains("yolov99"),
            "unexpected NotSupported message: {msg}"
        );

        let e = DecoderError::InvalidShape("expected 3D".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("InvalidShape") && msg.contains("expected 3D"),
            "unexpected InvalidShape message: {msg}"
        );

        let e = DecoderError::NoConfig;
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("NoConfig"),
            "unexpected NoConfig message: {msg}"
        );

        let e = DecoderError::InvalidConfig("missing field".to_string());
        let msg = e.to_string();
        assert!(!msg.is_empty());
        assert!(
            msg.contains("InvalidConfig") && msg.contains("missing field"),
            "unexpected InvalidConfig message: {msg}"
        );
    }
}
