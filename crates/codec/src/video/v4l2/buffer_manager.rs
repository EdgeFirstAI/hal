// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! The Synaptics VPU buffer manager, `/dev/berlin-bm`.
//!
//! The SL1680 VPU takes a DMA-BUF only once it is registered here. Only
//! buffers from the `*-cust*` DMA heaps register; the registration lasts as
//! long as the DMA-BUF. The encoder also needs physically contiguous memory,
//! which [`CONTIGUOUS_HEAP`] provides.

use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
use std::sync::Once;

/// Path of the buffer manager's device node.
const PATH: &str = "/dev/berlin-bm";
/// The DMA heap of physically contiguous buffers that register.
pub(crate) const CONTIGUOUS_HEAP: &str = "CMA-CUST-reserved";

/// `struct bm_fb_data` of the vendor's `uapi/bm.h`.
#[repr(C)]
#[derive(Default)]
struct FbData {
    fd: u32,
    flags: u32,
    fb_type: u32,
    y_size: u32,
    phy_addr: u64,
    len: u64,
    mem_id: u64,
}

const _: () = assert!(std::mem::size_of::<FbData>() == 40);

/// `BM_IOC_ALLOC_PT`: `_IOWR('B', 1, struct bm_fb_data)`.
const BM_IOC_ALLOC_PT: u64 =
    (3 << 30) | ((std::mem::size_of::<FbData>() as u64) << 16) | (0x42 << 8) | 1;

/// What a codec does without the buffer manager.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Without {
    /// The encoder copies every source into its own buffers.
    SourceCopies,
    /// The decoder writes only to its own buffers.
    OwnBuffers,
}

impl Without {
    /// Logs at info, once per process for each `self`, that `path` cannot
    /// be opened and what runs instead.
    fn note(self, path: &str, e: &io::Error) {
        static SOURCE_COPIES: Once = Once::new();
        static OWN_BUFFERS: Once = Once::new();
        let (once, consequence, purpose) = match self {
            Self::SourceCopies => (
                &SOURCE_COPIES,
                "the SL1680 encoder copies every source into its own buffers",
                "encode sources in place",
            ),
            Self::OwnBuffers => (
                &OWN_BUFFERS,
                "the SL1680 decoder writes only to buffers it allocates and refuses a provided \
                 pool",
                "decode into provided buffers",
            ),
        };
        once.call_once(|| {
            log::info!(
                "cannot open {path} ({e}): {consequence}; grant this process read and write \
                 access to {path} (the video group) to {purpose}"
            )
        });
    }
}

// known-issue: https://github.com/EdgeFirstAI/hal/issues/374
/// An open buffer manager, and the [`CONTIGUOUS_HEAP`] when it was opened
/// with [`Self::open_with_contiguous_heap`].
#[derive(Debug)]
pub(crate) struct BufferManager {
    node: File,
    heap: Option<dma_heap::Heap>,
}

impl BufferManager {
    /// Opens the buffer manager. When it cannot be opened, logs at info,
    /// once per process for each `without`, what runs instead.
    pub fn open(without: Without) -> Option<Self> {
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(PATH)
        {
            Ok(node) => Some(Self { node, heap: None }),
            Err(e) => {
                without.note(PATH, &e);
                None
            }
        }
    }

    /// Opens the buffer manager and the [`CONTIGUOUS_HEAP`]. When either
    /// cannot be opened, logs at info, once per process, that the encoder
    /// copies every source.
    pub fn open_with_contiguous_heap() -> Option<Self> {
        let mut manager = Self::open(Without::SourceCopies)?;
        let path = format!("/dev/dma_heap/{CONTIGUOUS_HEAP}");
        match dma_heap::Heap::new(dma_heap::HeapKind::Custom(path.clone().into())) {
            Ok(heap) => {
                manager.heap = Some(heap);
                Some(manager)
            }
            Err(e) => {
                Without::SourceCopies.note(&path, &e);
                None
            }
        }
    }

    /// Registers the DMA-BUF `fd`; registering it again does nothing.
    ///
    /// # Errors
    ///
    /// `EBADF` when `fd` is not a DMA-BUF from a cust heap, and the ioctl's
    /// error otherwise.
    pub fn register(&self, fd: BorrowedFd<'_>) -> io::Result<()> {
        let mut data = FbData {
            fd: fd.as_raw_fd() as u32,
            ..FbData::default()
        };
        // SAFETY: `data` is a valid bm_fb_data for the duration of the call.
        let ret = unsafe { libc::ioctl(self.node.as_raw_fd(), BM_IOC_ALLOC_PT as _, &mut data) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Allocates `len` bytes from [`CONTIGUOUS_HEAP`] and registers them.
    ///
    /// # Errors
    ///
    /// `Unsupported` when the manager was opened without the heap, and the
    /// allocation's or the registration's error otherwise.
    pub fn allocate_contiguous(&self, len: usize) -> io::Result<OwnedFd> {
        let heap = self.heap.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                format!("{CONTIGUOUS_HEAP} is not open"),
            )
        })?;
        let fd = heap.allocate(len)?;
        self.register(std::os::fd::AsFd::as_fd(&fd))?;
        Ok(fd)
    }
}

/// The name of the exporter of the DMA-BUF `fd` (for a DMA heap buffer, the
/// heap's name).
pub(crate) fn exporter(fd: BorrowedFd<'_>) -> Option<String> {
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", fd.as_raw_fd())).ok()?;
    exp_name(&info).map(str::to_owned)
}

/// The `exp_name` field of a DMA-BUF's fdinfo.
fn exp_name(fdinfo: &str) -> Option<&str> {
    fdinfo
        .lines()
        .find_map(|l| l.strip_prefix("exp_name:"))
        .map(str::trim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsFd;

    #[test]
    fn the_registration_ioctl_matches_the_vendor_header() {
        assert_eq!(BM_IOC_ALLOC_PT, 0xc028_4201);
    }

    #[test]
    fn the_exporter_is_the_fdinfo_exp_name() {
        let info = "pos:\t0\nflags:\t02000002\nmnt_id:\t17\nino:\t1059\nsize:\t614400\n\
                    count:\t1\nexp_name:\tCMA-CUST-reserved\nname:\t\n";
        assert_eq!(exp_name(info), Some("CMA-CUST-reserved"));
        assert_eq!(exp_name("pos:\t0\nflags:\t02\n"), None);
    }

    #[test]
    fn a_heap_buffer_names_its_heap() {
        const TEST: &str = "a_heap_buffer_names_its_heap";
        let fd = match dma_heap::Heap::new(dma_heap::HeapKind::System)
            .and_then(|heap| heap.allocate(4096))
        {
            Ok(fd) => fd,
            Err(e) => {
                eprintln!("WARNING: SKIPPED: {TEST} - no system heap buffer: {e}");
                return;
            }
        };
        assert_eq!(exporter(fd.as_fd()).as_deref(), Some("system"));
    }

    #[test]
    fn a_missing_node_opens_no_buffer_manager() {
        if std::path::Path::new(PATH).exists() {
            return;
        }
        assert!(BufferManager::open(Without::SourceCopies).is_none());
        assert!(BufferManager::open(Without::OwnBuffers).is_none());
        assert!(BufferManager::open_with_contiguous_heap().is_none());
    }

    #[test]
    fn a_file_that_is_not_a_dma_buf_has_no_exporter() {
        let f = File::open("/dev/null").unwrap();
        assert_eq!(exporter(f.as_fd()), None);
    }

    #[test]
    fn a_node_that_is_not_the_buffer_manager_refuses_registration() {
        let bm = BufferManager {
            node: std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/null")
                .unwrap(),
            heap: None,
        };
        let f = File::open("/dev/null").unwrap();
        assert!(bm.register(f.as_fd()).is_err());
    }

    #[test]
    fn a_manager_without_the_heap_allocates_nothing() {
        let bm = BufferManager {
            node: File::open("/dev/null").unwrap(),
            heap: None,
        };
        let e = bm.allocate_contiguous(4096).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::Unsupported);
    }
}
