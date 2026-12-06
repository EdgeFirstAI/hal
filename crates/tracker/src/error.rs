// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! [`TrackerError`], returned by fallible [`Tracker`](crate::Tracker) methods.

use core::fmt;

/// Errors returned by [`Tracker`](crate::Tracker) methods.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TrackerError {
    /// An allocation of `bytes` bytes failed, or its size overflowed `usize`
    /// (reported as `usize::MAX`).
    AllocationFailed {
        /// The requested size in bytes.
        bytes: usize,
    },
}

impl fmt::Display for TrackerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AllocationFailed { bytes } => write!(f, "cannot allocate {bytes} bytes"),
        }
    }
}

impl std::error::Error for TrackerError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_failure_displays_its_size() {
        assert_eq!(
            TrackerError::AllocationFailed { bytes: 12 }.to_string(),
            "cannot allocate 12 bytes"
        );
    }
}
