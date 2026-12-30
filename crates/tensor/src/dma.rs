// SPDX-FileCopyrightText: Copyright 2025 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

use crate::{
    error::{Error, Result},
    TensorMemory, TensorTrait,
};
use num_traits::Num;
use std::{
    fmt,
    num::NonZero,
    os::fd::{AsRawFd, OwnedFd},
};

/// Derive a [`crate::BufferIdentity`] from an fd's `(st_dev, st_ino)`. `dup`
/// preserves the inode, so every process holding the buffer derives the same
/// identity.
#[allow(clippy::unnecessary_cast)]
fn identity_from_stat(stat: &nix::sys::stat::FileStat) -> crate::BufferIdentity {
    let key = ((stat.st_dev as u64) << 32) ^ (stat.st_ino as u64);
    crate::BufferIdentity::derived(crate::IdentityKind::DmaBuf, key)
}

/// A tensor backed by DMA (Direct Memory Access) memory.
///
/// On Linux, a self-allocated (dma_heap) buffer gets a DRM PRIME attachment,
/// with which `DMA_BUF_IOCTL_SYNC` maintains CPU cache coherency. An imported
/// DMA-BUF fd gets no DRM attachment.
#[derive(Debug)]
pub struct DmaTensor<T>
where
    T: Num + Clone + fmt::Debug + Send + Sync,
{
    pub name: String,
    pub fd: OwnedFd,
    pub shape: Vec<usize>,
    pub _marker: std::marker::PhantomData<T>,
    #[cfg(target_os = "linux")]
    _drm_attachment: Option<crate::dmabuf::DrmAttachment>,
    identity: crate::BufferIdentity,
    /// Actual buffer size in bytes (from fstat at creation time).
    /// May be larger than shape.product() * sizeof(T) for externally
    /// allocated buffers with row padding.
    pub(crate) buf_size: usize,
    /// Byte offset into the DMA buffer where the tensor data begins.
    /// Set via `Tensor::set_plane_offset` for sub-region imports.
    pub(crate) mmap_offset: usize,
    /// Whether this tensor was created via `from_fd()` (imported from an
    /// external allocator). Propagated through `try_clone()`. DRM PRIME import
    /// failures for an imported tensor are logged at DEBUG rather than WARN. It
    /// does not gate CPU mapping.
    #[cfg(target_os = "linux")]
    pub(crate) is_imported: bool,
    /// Which heap the memory came from, as far as this crate knows: CMA,
    /// the system heap, or `Unknown` for an imported fd.
    pub(crate) contiguity: crate::Contiguity,
    /// The host mapping of the whole buffer, made by the first CPU map and kept until drop.
    mapping: std::sync::OnceLock<std::sync::Arc<crate::pin::MmapOwner>>,
    /// Set while a live map uses the kept mapping.
    mapping_in_use: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

unsafe impl<T> Send for DmaTensor<T> where T: Num + Clone + fmt::Debug + Send + Sync {}
/// Paths of the CMA heaps, the physically contiguous DMA heaps the CPU maps
/// cached, in the order a contiguous request tries them. The kernel names its
/// default CMA area `linux,cma` when the device tree declares it and
/// `reserved` when the `cma=` command-line parameter sizes it; Rockchip
/// kernels name it `cma`.
#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) const CMA_HEAP_PATHS: [&str; 3] = [
    "/dev/dma_heap/linux,cma",
    "/dev/dma_heap/reserved",
    "/dev/dma_heap/cma",
];

/// The CMA heaps a request that does not need contiguous memory tries before
/// the system heap.
#[cfg(all(target_os = "linux", not(miri)))]
const ORDINARY_CMA_HEAP_PATHS: [&str; 1] = ["/dev/dma_heap/linux,cma"];

/// Paths of the CMA heap the CPU maps uncached (write-combined), in the
/// order they are tried.
#[cfg(all(target_os = "linux", not(miri)))]
const UNCACHED_CMA_HEAP_PATHS: [&str; 2] = [
    "/dev/dma_heap/linux,cma-uncached",
    "/dev/dma_heap/cma-uncached",
];

/// The first heap of `paths` that opens, with its path. When none opens, the
/// error of a heap node that exists but cannot be opened, else `NotFound`;
/// the error names every path tried.
#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) fn open_cma_heap(
    paths: &[&'static str],
) -> std::io::Result<(dma_heap::Heap, &'static str)> {
    let mut error: Option<std::io::Error> = None;
    for &path in paths {
        match dma_heap::Heap::new(dma_heap::HeapKind::Custom(path.into())) {
            Ok(heap) => return Ok((heap, path)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                error.get_or_insert(e);
            }
        }
    }
    let tried = paths.join(", ");
    Err(match error {
        Some(e) => std::io::Error::new(e.kind(), format!("no CMA heap opens ({tried}): {e}")),
        None => std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no CMA heap exists ({tried})"),
        ),
    })
}

/// Which heaps a DMA-BUF allocation may come from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HeapPolicy {
    /// Physically contiguous memory only: the CMA heaps, never the system
    /// heap.
    pub(crate) contiguous: bool,
    /// Prefer the uncached CMA heap. For buffers the CPU never reads.
    pub(crate) uncached: bool,
}

impl HeapPolicy {
    /// The policy for a buffer declared with `access`: uncached when the
    /// declaration excludes CPU reads (`None`, `Write`).
    pub(crate) fn for_access(access: crate::CpuAccess, contiguous: bool) -> Self {
        Self {
            contiguous,
            uncached: !access.reads(),
        }
    }
}

/// The error for a heap's refusal of `size` bytes: [`Error::AllocationFailed`]
/// for `ENOMEM`, else `e`.
#[cfg(all(target_os = "linux", not(miri)))]
fn heap_error(e: std::io::Error, size: usize) -> Error {
    if e.raw_os_error() == Some(libc::ENOMEM) {
        Error::AllocationFailed { bytes: size }
    } else {
        Error::IoError(e)
    }
}

/// Allocate `size` bytes of DMA-BUF: from the uncached CMA heap first when
/// `policy.uncached` and the system has one, then from the `linux,cma` heap
/// when there is one, and from the system heap when there is none or the CMA
/// pool cannot fit the buffer. With `policy.contiguous`, from the CMA heaps
/// only, under any of the names in [`CMA_HEAP_PATHS`]. When both heaps
/// fail, the CMA heap's error is the one reported. A heap's `ENOMEM` is
/// reported as [`Error::AllocationFailed`].
#[cfg(all(target_os = "linux", not(miri)))]
fn heap_allocate(
    size: usize,
    policy: HeapPolicy,
) -> Result<(std::os::fd::OwnedFd, crate::Contiguity)> {
    #[cfg(test)]
    if test_hooks::REFUSE_HEAPS.get() {
        return Err(Error::AllocationFailed { bytes: size });
    }
    heap_allocate_from(size, policy, &UNCACHED_CMA_HEAP_PATHS)
}

#[cfg(test)]
pub(crate) use test_hooks::{ForbidHeaps, RefuseHeaps};

#[cfg(test)]
mod test_hooks {
    #![cfg_attr(miri, allow(dead_code))]

    use std::cell::Cell;

    thread_local! {
        pub(super) static REFUSE_HEAPS: Cell<bool> = const { Cell::new(false) };
        pub(super) static FORBID_HEAPS: Cell<bool> = const { Cell::new(false) };
    }

    /// While a value is alive, opening a DMA heap on the creating thread
    /// panics.
    pub(crate) struct ForbidHeaps(());

    impl ForbidHeaps {
        pub(crate) fn new() -> Self {
            FORBID_HEAPS.set(true);
            Self(())
        }
    }

    impl Drop for ForbidHeaps {
        fn drop(&mut self) {
            FORBID_HEAPS.set(false);
        }
    }

    /// Bytes the kernel reports available (`MemAvailable`), or `None` when
    /// `/proc/meminfo` does not say.
    pub(crate) fn available_memory() -> Option<usize> {
        std::fs::read_to_string("/proc/meminfo")
            .ok()?
            .lines()
            .find_map(|l| l.strip_prefix("MemAvailable:"))?
            .trim()
            .trim_end_matches("kB")
            .trim()
            .parse::<usize>()
            .ok()
            .map(|kb| kb.saturating_mul(1024))
    }

    /// Panics when `size` is more than half the available memory.
    pub(crate) fn assert_fits_available_memory(size: usize) {
        if let Some(available) = available_memory() {
            assert!(
                size <= available / 2,
                "a test requested {size} bytes from a DMA heap, more than half of the \
                 {available} bytes available"
            );
        }
    }

    /// While a value is alive, every DMA heap allocation on the creating
    /// thread fails with [`crate::Error::AllocationFailed`].
    pub(crate) struct RefuseHeaps(());

    impl RefuseHeaps {
        pub(crate) fn new() -> Self {
            REFUSE_HEAPS.set(true);
            Self(())
        }
    }

    impl Drop for RefuseHeaps {
        fn drop(&mut self) {
            REFUSE_HEAPS.set(false);
        }
    }
}

/// Physical memory in bytes, or `None` when the system does not report it.
#[cfg(all(target_os = "linux", not(miri)))]
fn physical_memory() -> Option<usize> {
    // SAFETY: sysconf reads system configuration and has no preconditions.
    let (pages, page) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    let pages = usize::try_from(pages).ok().filter(|&n| n > 0)?;
    let page = usize::try_from(page).ok().filter(|&n| n > 0)?;
    Some(pages.saturating_mul(page))
}

/// [`Error::AllocationFailed`] for a request larger than `physical` bytes.
#[cfg(all(target_os = "linux", not(miri)))]
fn check_fits_memory(size: usize, physical: Option<usize>) -> Result<()> {
    match physical {
        Some(total) if size > total => Err(Error::AllocationFailed { bytes: size }),
        _ => Ok(()),
    }
}

/// [`heap_allocate`] with the uncached heap at the first of `uncached_paths`
/// that opens. A request larger than physical memory fails with
/// [`Error::AllocationFailed`] without opening a heap.
#[cfg(all(target_os = "linux", not(miri)))]
fn heap_allocate_from(
    size: usize,
    policy: HeapPolicy,
    uncached_paths: &[&'static str],
) -> Result<(std::os::fd::OwnedFd, crate::Contiguity)> {
    use crate::Contiguity;
    check_fits_memory(size, physical_memory())?;
    #[cfg(test)]
    {
        test_hooks::assert_fits_available_memory(size);
        assert!(
            !test_hooks::FORBID_HEAPS.get(),
            "a DMA heap was opened for {size} bytes"
        );
    }
    let contiguous = policy.contiguous;

    if policy.uncached {
        match open_cma_heap(uncached_paths)
            .and_then(|(heap, path)| Ok((heap.allocate(size)?, path)))
        {
            Ok((fd, path)) => {
                log::debug!("allocated {size} bytes from {path}");
                return Ok((fd, Contiguity::Contiguous));
            }
            Err(e) => log::debug!(
                "no uncached heap in {uncached_paths:?} can allocate {size} bytes ({e}); \
                 trying the cached heaps"
            ),
        }
    }
    let cma_paths: &[&'static str] = if contiguous {
        &CMA_HEAP_PATHS
    } else {
        &ORDINARY_CMA_HEAP_PATHS
    };
    let cma_error = match open_cma_heap(cma_paths) {
        Ok((cma, path)) => match cma.allocate(size) {
            Ok(fd) => {
                log::debug!("allocated {size} bytes from {path}");
                return Ok((fd, Contiguity::Contiguous));
            }
            Err(e) => Some((e, path)),
        },
        Err(e) if contiguous => {
            return Err(std::io::Error::new(
                e.kind(),
                format!("physically contiguous memory requires a CMA heap: {e}"),
            )
            .into())
        }
        Err(_) => None,
    };
    if contiguous {
        let (e, path) = cma_error.expect("a CMA heap opened, so its allocation failed");
        if e.raw_os_error() == Some(libc::ENOMEM) {
            log::debug!("{path} cannot allocate {size} contiguous bytes: {e}");
            return Err(Error::AllocationFailed { bytes: size });
        }
        return Err(std::io::Error::new(
            e.kind(),
            format!(
                "the CMA heap {path} cannot allocate {size} bytes of physically \
                 contiguous memory: {e}"
            ),
        )
        .into());
    }
    let cma_error = cma_error.map(|(e, _)| e);
    let system = dma_heap::Heap::new(dma_heap::HeapKind::System);
    match (system, cma_error) {
        (Ok(system), None) => {
            let fd = system.allocate(size).map_err(|e| heap_error(e, size))?;
            log::debug!("allocated {size} bytes from the system heap");
            Ok((fd, Contiguity::NonContiguous))
        }
        (Ok(system), Some(cma_error)) => match system.allocate(size) {
            Ok(fd) => {
                log::debug!(
                    "CMA heap could not fit {size} bytes ({cma_error}); allocated from the \
                     system heap, which is not physically contiguous"
                );
                Ok((fd, Contiguity::NonContiguous))
            }
            Err(_) => Err(heap_error(cma_error, size)),
        },
        (Err(e), None) => Err(e.into()),
        (Err(_), Some(cma_error)) => Err(heap_error(cma_error, size)),
    }
}

unsafe impl<T> Sync for DmaTensor<T> where T: Num + Clone + fmt::Debug + Send + Sync {}

impl<T> TensorTrait<T> for DmaTensor<T>
where
    T: Num + Clone + fmt::Debug + Send + Sync,
{
    #[cfg(all(target_os = "linux", not(miri)))]
    fn new(shape: &[usize], name: Option<&str>) -> Result<Self> {
        use log::debug;
        use nix::sys::stat::fstat;

        let logical_size = crate::alloc::shape_bytes::<T>(shape)?;
        let shape = crate::alloc::try_to_vec(shape)?;
        let name = match name {
            Some(name) => name.to_owned(),
            None => {
                let uuid = uuid::Uuid::new_v4().as_simple().to_string();
                format!("/{}", &uuid[..16])
            }
        };

        let (dma_fd, contiguity) = heap_allocate(logical_size, HeapPolicy::default())?;
        let stat = fstat(&dma_fd)?;
        debug!("DMA memory stat: {stat:?}");
        let buf_size = if stat.st_size > 0 {
            std::cmp::max(stat.st_size as usize, logical_size)
        } else {
            logical_size
        };

        let drm_attachment = crate::dmabuf::DrmAttachment::new(&dma_fd, false);

        Ok(DmaTensor::<T> {
            name: name.to_owned(),
            fd: dma_fd,
            shape,
            _marker: std::marker::PhantomData,
            _drm_attachment: drm_attachment,
            identity: identity_from_stat(&stat),
            buf_size,
            mmap_offset: 0,
            is_imported: false,
            contiguity,
            mapping: std::sync::OnceLock::new(),
            mapping_in_use: Default::default(),
        })
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
    fn new(_shape: &[usize], _name: Option<&str>) -> Result<Self> {
        Err(Error::NotImplemented(
            "DMA tensor allocation is unavailable (not Linux, or running \
             under Miri, which cannot execute the real ioctls)"
                .to_owned(),
        ))
    }

    fn from_fd(fd: OwnedFd, shape: &[usize], name: Option<&str>) -> Result<Self> {
        if shape.is_empty() {
            return Err(Error::InvalidSize(0));
        }

        let logical_size = crate::ahardwarebuffer_layout::checked_shape_bytes::<T>(shape)?;
        if logical_size == 0 {
            return Err(Error::InvalidSize(0));
        }

        // One `fstat` provides both `buf_size` and the identity.
        let stat = nix::sys::stat::fstat(&fd)?;
        let buf_size = if stat.st_size > 0 && stat.st_size as usize >= logical_size {
            stat.st_size as usize
        } else {
            logical_size
        };

        // An imported DMA-BUF fd gets no DRM attachment.
        #[cfg(target_os = "linux")]
        let drm_attachment = None;

        Ok(DmaTensor {
            name: name.unwrap_or("").to_owned(),
            fd,
            shape: crate::alloc::try_to_vec(shape)?,
            _marker: std::marker::PhantomData,
            #[cfg(target_os = "linux")]
            _drm_attachment: drm_attachment,
            identity: identity_from_stat(&stat),
            buf_size,
            mmap_offset: 0,
            #[cfg(target_os = "linux")]
            is_imported: true,
            contiguity: crate::Contiguity::Unknown,
            mapping: std::sync::OnceLock::new(),
            mapping_in_use: Default::default(),
        })
    }

    fn clone_fd(&self) -> Result<OwnedFd> {
        Ok(self.fd.try_clone()?)
    }

    fn memory(&self) -> TensorMemory {
        TensorMemory::DmaBuf
    }

    fn name(&self) -> String {
        self.name.clone()
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn reshape(&mut self, shape: &[usize]) -> Result<()> {
        if shape.is_empty() {
            return Err(Error::InvalidSize(0));
        }

        let new_size = crate::ahardwarebuffer_layout::checked_shape_bytes::<T>(shape)?;
        if new_size != self.size() {
            return Err(Error::ShapeMismatch(format!(
                "Cannot reshape incompatible shape: {:?} to {:?}",
                self.shape, shape
            )));
        }

        self.shape = crate::alloc::try_to_vec(shape)?;
        Ok(())
    }

    fn map_with<'a>(&self, access: crate::CpuAccess) -> Result<crate::view::HostView<'a, T>>
    where
        T: 'a,
    {
        self.map_inner(None, access)
    }

    fn buffer_identity(&self) -> &crate::BufferIdentity {
        &self.identity
    }

    fn capacity_bytes(&self) -> usize {
        self.buf_size
    }

    fn set_logical_shape(&mut self, shape: &[usize]) -> Result<()> {
        if shape.is_empty() {
            return Err(Error::InvalidSize(0));
        }
        let needed = crate::ahardwarebuffer_layout::checked_shape_bytes::<T>(shape)?;
        if needed > self.buf_size {
            return Err(Error::InsufficientCapacity {
                needed,
                capacity: self.buf_size,
            });
        }
        self.shape = crate::alloc::try_to_vec(shape)?;
        Ok(())
    }

    /// Zero-copy sub-region view sharing this buffer's fd and
    /// [`BufferIdentity`](crate::BufferIdentity), positioned at `offset_bytes`
    /// from this tensor's own window with logical `shape`. The view maps
    /// `[abs_offset, abs_offset + shape.product()*size_of::<T>())` of the
    /// shared DMA-BUF.
    ///
    /// Linux only; on other platforms the trait's `NotImplemented` default
    /// applies.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidOperation`] if `offset_bytes` is mis-aligned for `T`.
    /// - [`Error::InsufficientCapacity`] if the window exceeds the buffer.
    #[cfg(target_os = "linux")]
    fn view(&self, offset_bytes: usize, shape: &[usize]) -> Result<Self> {
        if !offset_bytes.is_multiple_of(std::mem::align_of::<T>()) {
            return Err(Error::InvalidOperation(format!(
                "DmaTensor::view: offset {offset_bytes} not aligned to align_of::<T>()={}",
                std::mem::align_of::<T>()
            )));
        }
        let abs_offset = self
            .mmap_offset
            .checked_add(offset_bytes)
            .ok_or(Error::InvalidSize(offset_bytes))?;
        let logical = crate::ahardwarebuffer_layout::checked_shape_bytes::<T>(shape)?;
        let needed = abs_offset
            .checked_add(logical)
            .ok_or(Error::InvalidSize(logical))?;
        if needed > self.buf_size {
            return Err(Error::InsufficientCapacity {
                needed,
                capacity: self.buf_size,
            });
        }
        // `try_clone` preserves fd, identity and `buf_size`; set the logical
        // shape and absolute offset for this window.
        let mut v = self.try_clone()?;
        v.shape = crate::alloc::try_to_vec(shape)?;
        v.mmap_offset = abs_offset;
        Ok(v)
    }
}

impl<T> AsRawFd for DmaTensor<T>
where
    T: Num + Clone + fmt::Debug + Send + Sync,
{
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.fd.as_raw_fd()
    }
}

/// Keepalive that owns a DMA-BUF map's cache-coherency bracket:
/// `DMA_BUF_SYNC_START` on acquire and the matching `DMA_BUF_SYNC_END` on drop.
pub(crate) struct DmaSyncBracket {
    fd: std::os::fd::OwnedFd,
    access: crate::CpuAccess,
    _lease: Option<MappingLease>,
    _mapping: std::sync::Arc<crate::pin::MmapOwner>,
}

/// Sole use of a tensor's kept mapping, given up on drop.
#[derive(Debug)]
struct MappingLease(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl MappingLease {
    /// Takes the lease, or `None` while another holds it.
    fn take(flag: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> Option<Self> {
        use std::sync::atomic::Ordering;
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
            .then(|| MappingLease(flag.clone()))
    }
}

impl Drop for MappingLease {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

impl Drop for DmaSyncBracket {
    fn drop(&mut self) {
        // Same direction as the START sync.
        if let Err(e) = crate::dmabuf::sync_access(&self.fd, false, self.access) {
            log::error!("DMA_BUF_SYNC_END failed: {e}");
        }
    }
}

impl<T> DmaTensor<T>
where
    T: Num + Clone + Send + Sync + std::fmt::Debug + Send + Sync,
{
    /// Allocate a DMA-BUF with an explicit byte size that may exceed
    /// `shape.product() * sizeof(T)`.
    ///
    /// `shape` stores the logical dimensions `[height, width, channels]`; the
    /// row padding is carried by `Tensor::row_stride` and is visible to the
    /// CPU mapping, which spans the full `byte_size` bytes.
    ///
    /// Errors:
    /// - `InvalidArgument` if `byte_size < shape.product() * sizeof(T)`
    /// - `AllocationFailed` if the DMA heaps are out of memory
    /// - `IoError` if the DMA-heap allocation fails otherwise
    #[cfg(all(target_os = "linux", not(edgefirst_tensor_dynamic), not(miri)))]
    pub(crate) fn new_with_byte_size(
        shape: &[usize],
        byte_size: usize,
        name: Option<&str>,
        policy: HeapPolicy,
    ) -> Result<Self> {
        use log::debug;
        use nix::sys::stat::fstat;

        // Logical byte size, with checked arithmetic.
        let logical_elems = shape
            .iter()
            .copied()
            .try_fold(1usize, |acc, dim| acc.checked_mul(dim))
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "DmaTensor::new_with_byte_size: shape.product() overflows usize \
                     (shape={shape:?})"
                ))
            })?;
        let logical_size = logical_elems
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "DmaTensor::new_with_byte_size: logical_elems {logical_elems} × \
                     sizeof::<T>={} overflows usize (shape={shape:?})",
                    std::mem::size_of::<T>()
                ))
            })?;
        if byte_size < logical_size {
            return Err(Error::InvalidArgument(format!(
                "DmaTensor::new_with_byte_size: byte_size {byte_size} < logical {logical_size} \
                 (shape={shape:?}, sizeof::<T>={})",
                std::mem::size_of::<T>()
            )));
        }
        let name = match name {
            Some(name) => name.to_owned(),
            None => {
                let uuid = uuid::Uuid::new_v4().as_simple().to_string();
                format!("/{}", &uuid[..16])
            }
        };

        let shape = crate::alloc::try_to_vec(shape)?;
        let (dma_fd, contiguity) = heap_allocate(byte_size, policy)?;
        let stat = fstat(&dma_fd)?;
        debug!("DMA padded memory stat: {stat:?}");
        let buf_size = if stat.st_size > 0 {
            std::cmp::max(stat.st_size as usize, byte_size)
        } else {
            byte_size
        };

        let drm_attachment = crate::dmabuf::DrmAttachment::new(&dma_fd, false);

        Ok(DmaTensor::<T> {
            name,
            fd: dma_fd,
            shape,
            _marker: std::marker::PhantomData,
            _drm_attachment: drm_attachment,
            identity: identity_from_stat(&stat),
            buf_size,
            mmap_offset: 0,
            is_imported: false,
            contiguity,
            mapping: std::sync::OnceLock::new(),
            mapping_in_use: Default::default(),
        })
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
    pub(crate) fn new_with_byte_size(
        _shape: &[usize],
        _byte_size: usize,
        _name: Option<&str>,
        _policy: HeapPolicy,
    ) -> Result<Self> {
        Err(Error::NotImplemented(
            "DMA tensor allocation is unavailable (not Linux, or running \
             under Miri, which cannot execute the real ioctls)"
                .to_owned(),
        ))
    }

    /// Map this DMA tensor with an explicit total byte size: the returned view
    /// exposes the full `byte_size` bytes via `as_slice()`/`as_mut_slice()`,
    /// not just the shape-derived logical count.
    #[cfg(not(edgefirst_tensor_dynamic))]
    pub(crate) fn map_with_byte_size<'a>(
        &self,
        byte_size: usize,
        access: crate::CpuAccess,
    ) -> Result<crate::view::HostView<'a, T>>
    where
        T: 'a,
    {
        self.map_inner(Some(byte_size), access)
    }

    pub fn try_clone(&self) -> Result<Self> {
        let fd = self.clone_fd()?;
        // An imported fd gets no DRM attachment.
        #[cfg(target_os = "linux")]
        let drm_attachment = if self.is_imported {
            None
        } else {
            crate::dmabuf::DrmAttachment::new(&fd, false)
        };
        Ok(Self {
            name: self.name.clone(),
            fd,
            shape: self.shape.clone(),
            _marker: std::marker::PhantomData,
            #[cfg(target_os = "linux")]
            _drm_attachment: drm_attachment,
            identity: self.identity.clone(),
            buf_size: self.buf_size,
            mmap_offset: self.mmap_offset,
            #[cfg(target_os = "linux")]
            is_imported: self.is_imported,
            contiguity: self.contiguity,
            mapping: std::sync::OnceLock::new(),
            mapping_in_use: Default::default(),
        })
    }
}

impl<T> DmaTensor<T>
where
    T: Num + Clone + fmt::Debug + Send + Sync,
{
    /// Validate the window a map would expose, before any syscall.
    fn check_map_window(&self, byte_size_override: Option<usize>) -> Result<()> {
        let t_size = std::mem::size_of::<T>();
        let logical_size = self.shape.iter().product::<usize>() * t_size;
        if logical_size == 0 {
            return Err(Error::InvalidSize(0));
        }
        let total_needed = self
            .mmap_offset
            .checked_add(logical_size)
            .ok_or(Error::InvalidSize(0))?;
        if total_needed > self.buf_size {
            return Err(Error::InvalidSize(total_needed));
        }
        if !self.mmap_offset.is_multiple_of(std::mem::align_of::<T>()) {
            return Err(Error::InvalidOperation(format!(
                "DMA map: offset {} not aligned to align_of::<T>()={}",
                self.mmap_offset,
                std::mem::align_of::<T>()
            )));
        }
        if let Some(byte_size) = byte_size_override {
            if byte_size == 0 {
                return Err(Error::InvalidSize(0));
            }
            if !byte_size.is_multiple_of(t_size) {
                return Err(Error::InvalidOperation(format!(
                    "DMA map: byte_size {byte_size} is not a multiple of size_of::<T>()={t_size}"
                )));
            }
            if self.mmap_offset.saturating_add(byte_size) > self.buf_size {
                return Err(Error::InvalidSize(byte_size));
            }
        }
        Ok(())
    }

    /// Shared map constructor: [`check_map_window`](Self::check_map_window),
    /// then a sync-bracketed pin.
    fn map_inner<'a>(
        &self,
        byte_size_override: Option<usize>,
        access: crate::CpuAccess,
    ) -> Result<crate::view::HostView<'a, T>>
    where
        T: 'a,
    {
        self.check_map_window(byte_size_override)?;
        Ok(crate::view::HostView::new(
            self.scoped_pin(access)?,
            self.shape.clone(),
            byte_size_override,
            access,
        ))
    }

    /// A new host mapping of the whole buffer.
    fn new_mapping(&self) -> crate::Result<std::sync::Arc<crate::pin::MmapOwner>> {
        let mmap_size = self.buf_size;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/308
        let _mapping_guard = crate::pin::cpu_mapping_shared();
        let ptr = unsafe {
            nix::sys::mman::mmap(
                None,
                NonZero::new(mmap_size).ok_or(Error::InvalidSize(mmap_size))?,
                nix::sys::mman::ProtFlags::PROT_READ | nix::sys::mman::ProtFlags::PROT_WRITE,
                nix::sys::mman::MapFlags::MAP_SHARED,
                &self.fd,
                0,
            )?
        };
        let base = std::ptr::NonNull::new(ptr.as_ptr()).ok_or(Error::InvalidSize(mmap_size))?;
        Ok(std::sync::Arc::new(crate::pin::MmapOwner::new(
            base, mmap_size,
        )))
    }

    /// The kept host mapping of the whole buffer: mapped on the first call and shared by every later one.
    fn host_mapping(&self) -> crate::Result<std::sync::Arc<crate::pin::MmapOwner>> {
        if let Some(mapping) = self.mapping.get() {
            return Ok(mapping.clone());
        }
        let mapping = self.new_mapping()?;
        Ok(self.mapping.get_or_init(|| mapping).clone())
    }

    /// The mapping one CPU map reads and writes through: the kept mapping with its lease when no live map holds it, and a mapping of its own otherwise.
    fn leased_mapping(
        &self,
    ) -> crate::Result<(std::sync::Arc<crate::pin::MmapOwner>, Option<MappingLease>)> {
        match MappingLease::take(&self.mapping_in_use) {
            Some(lease) => Ok((self.host_mapping()?, Some(lease))),
            None => Ok((self.new_mapping()?, None)),
        }
    }

    /// Map for CPU access: pin the address and open the coherency window.
    /// Issues `DMA_BUF_SYNC_START` now and the matching `DMA_BUF_SYNC_END` when
    /// the returned pin's keepalive drops.
    pub(crate) fn scoped_pin<'a>(
        &self,
        access: crate::CpuAccess,
    ) -> crate::Result<crate::pin::HostPin<'a>>
    where
        T: 'a,
    {
        let mmap_size = self.buf_size;
        let (mapping, lease) = self.leased_mapping()?;

        let fd = self.fd.try_clone()?;
        crate::dmabuf::sync_access(&fd, true, access).map_err(Error::NixError)?;

        let data = unsafe { mapping.base().add(self.mmap_offset) };
        let len = mmap_size.saturating_sub(self.mmap_offset);
        let keepalive = std::sync::Arc::new(DmaSyncBracket {
            fd,
            access,
            _lease: lease,
            _mapping: mapping,
        });
        Ok(crate::pin::HostPin::new(keepalive, data, len))
    }

    /// Establish a persistent host mapping over this DMA-BUF. Performs no sync
    /// bracketing; callers bracket with
    /// [`Tensor::sync_for_cpu`](crate::Tensor::sync_for_cpu).
    #[cfg(not(edgefirst_tensor_dynamic))]
    pub(crate) fn host_pin<'a>(&self) -> crate::Result<crate::pin::HostPin<'a>>
    where
        T: 'a,
    {
        let mmap_size = self.buf_size;
        // known-issue: https://github.com/EdgeFirstAI/hal/issues/308
        let _mapping_guard = crate::pin::cpu_mapping_shared();
        let ptr = unsafe {
            nix::sys::mman::mmap(
                None,
                NonZero::new(mmap_size).ok_or(Error::InvalidSize(mmap_size))?,
                nix::sys::mman::ProtFlags::PROT_READ | nix::sys::mman::ProtFlags::PROT_WRITE,
                nix::sys::mman::MapFlags::MAP_SHARED,
                &self.fd,
                0,
            )?
        };
        let base = std::ptr::NonNull::new(ptr.as_ptr()).ok_or(Error::InvalidSize(mmap_size))?;
        let mapping = std::sync::Arc::new(crate::pin::MmapOwner::new(base, mmap_size));

        // The mmap base plus this tensor's offset.
        let data = unsafe { mapping.base().add(self.mmap_offset) };
        // Everything addressable from this tensor's offset; `Tensor::pin_host`
        // narrows to the logical extent.
        let len = mmap_size.saturating_sub(self.mmap_offset);
        Ok(crate::pin::HostPin::new(mapping, data, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuAccess, TensorMapTrait};
    use std::os::fd::FromRawFd;

    /// A fd backed by /dev/null: `fstat` reports `st_size == 0`, and every
    /// window check fires before any fd-specific syscall.
    fn dummy_fd() -> OwnedFd {
        OwnedFd::from(std::fs::File::open("/dev/null").expect("open /dev/null"))
    }

    /// An anonymous memory file of `len` bytes: mmap-able, a real `st_size`,
    /// but not a dma-buf, so sync ioctls on it fail with `ENOTTY`.
    fn memfd(len: usize, fill: impl Fn(usize) -> u8) -> OwnedFd {
        use std::io::Write;
        let raw = unsafe { libc::memfd_create(c"dma-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(
            raw >= 0,
            "memfd_create: {}",
            std::io::Error::last_os_error()
        );
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        let bytes: Vec<u8> = (0..len).map(fill).collect();
        std::fs::File::from(fd.try_clone().expect("dup"))
            .write_all(&bytes)
            .expect("fill memfd");
        fd
    }

    fn zeroed_stat() -> nix::sys::stat::FileStat {
        // SAFETY: `libc::stat` is plain old data; all-zero is a valid value.
        unsafe { std::mem::zeroed() }
    }

    /// `st_dev` lands in the high half and `st_ino` is XORed in: an inode
    /// whose bit 32 overlaps the device's bit 0 cancels it.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn identity_from_stat_folds_the_device_into_the_high_half() {
        let mut st = zeroed_stat();
        st.st_dev = 1;
        st.st_ino = (1 << 32) | 5;
        let id = identity_from_stat(&st);
        assert_eq!(id.kind(), crate::IdentityKind::DmaBuf);
        assert_eq!(
            id.id(),
            crate::BufferIdentity::derived(crate::IdentityKind::DmaBuf, 5).id()
        );

        st.st_dev = 2;
        st.st_ino = 3;
        assert_eq!(
            identity_from_stat(&st).id(),
            crate::BufferIdentity::derived(crate::IdentityKind::DmaBuf, (2 << 32) | 3).id()
        );
    }

    #[test]
    fn from_fd_records_name_shape_capacity_and_fd() {
        let fd = dummy_fd();
        let raw = fd.as_raw_fd();
        let t = DmaTensor::<u8>::from_fd(fd, &[4096], Some("imported")).expect("import");
        assert_eq!(t.name(), "imported");
        assert_eq!(t.shape(), &[4096]);
        assert_eq!(t.capacity_bytes(), 4096);
        assert_eq!(t.as_raw_fd(), raw);
        assert_eq!(t.memory(), TensorMemory::DmaBuf);
    }

    #[test]
    fn from_fd_rejects_empty_and_zero_sized_shapes() {
        assert!(matches!(
            DmaTensor::<u8>::from_fd(dummy_fd(), &[], None),
            Err(Error::InvalidSize(0))
        ));
        assert!(matches!(
            DmaTensor::<u32>::from_fd(dummy_fd(), &[4, 0], None),
            Err(Error::InvalidSize(0))
        ));
    }

    /// Capacity is the fd's `st_size` when that covers the logical size, and
    /// the logical size otherwise (including kernels reporting 0).
    #[test]
    fn from_fd_capacity_is_the_fstat_size_only_when_it_covers_the_shape() {
        let bigger = DmaTensor::<u32>::from_fd(memfd(8192, |_| 0), &[1024], None).unwrap();
        assert_eq!(bigger.capacity_bytes(), 8192);

        let smaller = DmaTensor::<u32>::from_fd(memfd(1000, |_| 0), &[1024], None).unwrap();
        assert_eq!(smaller.capacity_bytes(), 4096);

        let unsized_fd = DmaTensor::<u32>::from_fd(dummy_fd(), &[1024], None).unwrap();
        assert_eq!(unsized_fd.capacity_bytes(), 4096);
    }

    #[test]
    fn shapes_whose_byte_size_overflows_are_refused() {
        let wraps_to_16 = [usize::MAX / 2 + 9, 2];
        assert!(matches!(
            DmaTensor::<u8>::from_fd(dummy_fd(), &wraps_to_16, None),
            Err(Error::InvalidShape(_))
        ));
        let mut t = DmaTensor::<u8>::from_fd(memfd(16, |_| 0), &[16], None).unwrap();
        assert!(matches!(
            t.reshape(&wraps_to_16),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            t.set_logical_shape(&wraps_to_16),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            t.view(0, &wraps_to_16),
            Err(Error::InvalidShape(_))
        ));
        assert_eq!(t.shape(), &[16]);
    }

    #[test]
    fn distinct_segments_get_distinct_identities_and_a_dup_keeps_its_own() {
        let a_fd = memfd(64, |_| 0);
        let a = DmaTensor::<u8>::from_fd(a_fd.try_clone().unwrap(), &[64], None).unwrap();
        let again = DmaTensor::<u8>::from_fd(a_fd, &[64], None).unwrap();
        let b = DmaTensor::<u8>::from_fd(memfd(64, |_| 0), &[64], None).unwrap();
        assert_eq!(a.buffer_identity().id(), again.buffer_identity().id());
        assert_ne!(a.buffer_identity().id(), b.buffer_identity().id());
    }

    #[test]
    fn reshape_keeps_the_byte_size_of_a_multi_byte_element() {
        let mut t = DmaTensor::<u32>::from_fd(dummy_fd(), &[1024], None).unwrap();
        t.reshape(&[32, 32]).expect("same element count");
        assert_eq!(t.shape(), &[32, 32]);
        assert!(matches!(t.reshape(&[7]), Err(Error::ShapeMismatch(_))));
        assert!(matches!(t.reshape(&[]), Err(Error::InvalidSize(0))));
        assert_eq!(t.shape(), &[32, 32], "a refused reshape leaves the shape");
    }

    #[test]
    fn set_logical_shape_is_bounded_by_capacity_in_bytes() {
        let mut t = DmaTensor::<u32>::from_fd(dummy_fd(), &[1024], None).unwrap();
        t.set_logical_shape(&[512]).expect("shrink");
        t.set_logical_shape(&[1024]).expect("exact fit");
        match t.set_logical_shape(&[1025]) {
            Err(Error::InsufficientCapacity { needed, capacity }) => {
                assert_eq!((needed, capacity), (4100, 4096));
            }
            other => panic!("expected InsufficientCapacity, got {other:?}"),
        }
        assert_eq!(t.shape(), &[1024]);
        assert!(matches!(
            t.set_logical_shape(&[]),
            Err(Error::InvalidSize(0))
        ));
    }

    #[test]
    fn view_checks_alignment_and_the_byte_window() {
        let t = DmaTensor::<u32>::from_fd(dummy_fd(), &[1024], Some("p")).unwrap();

        let v = t.view(4, &[1023]).expect("exact fit at an aligned offset");
        assert_eq!(v.shape(), &[1023]);
        assert_eq!(v.mmap_offset, 4);
        assert_eq!(v.capacity_bytes(), 4096);
        assert_eq!(v.name(), "p");
        assert_eq!(v.buffer_identity().id(), t.buffer_identity().id());
        let nested = v.view(4, &[1022]).expect("nested view composes");
        assert_eq!(nested.mmap_offset, 8);

        assert!(matches!(t.view(2, &[1]), Err(Error::InvalidOperation(_))));
        match t.view(4, &[1024]) {
            Err(Error::InsufficientCapacity { needed, capacity }) => {
                assert_eq!((needed, capacity), (4100, 4096));
            }
            other => panic!("expected InsufficientCapacity, got {other:?}"),
        }
    }

    #[test]
    fn map_window_checks_for_a_multi_byte_element() {
        let mut t = DmaTensor::<u32>::from_fd(dummy_fd(), &[1024], None).unwrap();
        assert!(t.check_map_window(None).is_ok(), "exact fit");
        assert!(t.check_map_window(Some(4096)).is_ok(), "override exact fit");
        assert!(matches!(
            t.check_map_window(Some(0)),
            Err(Error::InvalidSize(0))
        ));
        assert!(matches!(
            t.check_map_window(Some(6)),
            Err(Error::InvalidOperation(_))
        ));
        assert!(matches!(
            t.check_map_window(Some(4100)),
            Err(Error::InvalidSize(4100))
        ));

        t.shape = vec![1023];
        t.mmap_offset = 4;
        assert!(
            t.check_map_window(None).is_ok(),
            "aligned offset, exact fit"
        );
        assert!(t.check_map_window(Some(4092)).is_ok());
        assert!(matches!(
            t.check_map_window(Some(4096)),
            Err(Error::InvalidSize(4096))
        ));

        t.mmap_offset = 2;
        assert!(matches!(
            t.check_map_window(None),
            Err(Error::InvalidOperation(_))
        ));

        t.mmap_offset = 0;
        t.shape = vec![1024];
        t.buf_size = 1024;
        assert!(matches!(
            t.check_map_window(None),
            Err(Error::InvalidSize(4096))
        ));
    }

    #[test]
    fn map_window_checks_accept_any_offset_for_a_byte_element() {
        let mut t = DmaTensor::<u8>::from_fd(dummy_fd(), &[4095], None).unwrap();
        t.buf_size = 4096;
        t.mmap_offset = 1;
        assert!(t.check_map_window(None).is_ok());
        assert!(t.check_map_window(Some(3)).is_ok());
    }

    /// offset + logical_size exceeds buf_size — must return InvalidSize.
    #[test]
    fn test_dma_map_offset_exceeds_buf_size() {
        let fd = dummy_fd();
        let mut t = DmaTensor::<u8>::from_fd(fd, &[4096], None).expect("import");
        t.buf_size = 4096;
        t.mmap_offset = 4096;
        let result = t.map_inner(None, CpuAccess::ReadWrite);
        match result {
            Err(Error::InvalidSize(n)) => assert_eq!(n, 8192),
            other => panic!("expected InvalidSize(8192), got {other:?}"),
        }
    }

    /// Offset not aligned to align_of::<T>() — must return InvalidOperation.
    #[test]
    fn test_dma_map_misaligned_offset() {
        let fd = dummy_fd();
        let mut t = DmaTensor::<u32>::from_fd(fd, &[1024], None).expect("import");
        t.buf_size = 8192;
        t.mmap_offset = 3;
        let result = t.map_inner(None, CpuAccess::ReadWrite);
        assert!(
            matches!(result, Err(Error::InvalidOperation(_))),
            "expected InvalidOperation for misaligned offset, got {result:?}"
        );
    }

    /// offset + logical_size overflows usize — must return InvalidSize(0).
    #[test]
    fn test_dma_map_offset_overflow() {
        let fd = dummy_fd();
        let mut t = DmaTensor::<u8>::from_fd(fd, &[1], None).expect("import");
        t.buf_size = 4096;
        t.mmap_offset = usize::MAX;
        let result = t.map_inner(None, CpuAccess::ReadWrite);
        match result {
            Err(Error::InvalidSize(n)) => assert_eq!(n, 0),
            other => panic!("expected InvalidSize(0), got {other:?}"),
        }
    }

    /// `host_pin` over a memfd starts at the tensor's offset and spans the rest
    /// of the buffer.
    #[test]
    fn host_pin_of_an_imported_segment_is_offset_adjusted_and_readable() {
        let fd = memfd(8192, |i| (i % 251) as u8);
        let mut t = DmaTensor::<u8>::from_fd(fd, &[8192], None).unwrap();
        t.mmap_offset = 16;
        let pin = t.host_pin().expect("pin");
        assert_eq!(pin.len(), 8192 - 16);
        let bytes = unsafe { pin.as_slice() };
        assert_eq!(bytes[0], 16);
        assert_eq!(bytes[300 - 16], (300 % 251) as u8);
    }

    /// The kept mapping is made once for a tensor; a clone makes its own.
    #[test]
    fn the_host_mapping_is_made_once_per_tensor() {
        let t = DmaTensor::<u8>::from_fd(memfd(8192, |i| i as u8), &[8192], None).unwrap();
        let first = t.host_mapping().unwrap();
        let second = t.host_mapping().unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(unsafe { *first.base().add(5000) }, (5000usize % 256) as u8);
        let clone = t.try_clone().unwrap();
        let other = clone.host_mapping().unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &other));
        assert_ne!(first.base(), other.base());
    }

    /// One live map holds the kept mapping; a map made while it lives gets a mapping of its own at another address, and the kept mapping is handed out again once the first is dropped.
    #[test]
    fn overlapping_maps_never_share_an_address() {
        let t = DmaTensor::<u8>::from_fd(memfd(8192, |i| i as u8), &[8192], None).unwrap();
        let (kept, lease) = t.leased_mapping().unwrap();
        assert!(lease.is_some());
        let (own, no_lease) = t.leased_mapping().unwrap();
        assert!(no_lease.is_none());
        assert_ne!(kept.base(), own.base());
        let (third, none) = t.leased_mapping().unwrap();
        assert!(none.is_none());
        assert_ne!(third.base(), kept.base());
        assert_ne!(third.base(), own.base());
        assert_eq!(unsafe { *own.base().add(300) }, (300usize % 256) as u8);
        drop(lease);
        let (again, lease) = t.leased_mapping().unwrap();
        assert!(lease.is_some());
        assert!(std::sync::Arc::ptr_eq(&kept, &again));
    }

    /// A map that fails gives the kept mapping back.
    #[test]
    fn a_failed_map_releases_the_kept_mapping() {
        let t = DmaTensor::<u8>::from_fd(memfd(4096, |_| 0), &[4096], None).unwrap();
        assert!(t.map_with(CpuAccess::Read).is_err());
        let (_, lease) = t.leased_mapping().unwrap();
        assert!(lease.is_some());
    }

    /// On a DMA heap, maps taken one after another share an address and two live maps do not; a write through either is read through the other.
    #[test]
    #[cfg(not(miri))]
    fn live_maps_of_a_dma_buffer_have_distinct_addresses() {
        const NAME: &str = "live_maps_of_a_dma_buffer_have_distinct_addresses";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        let t = DmaTensor::<u8>::new(&[4096], None).expect("dma tensor");
        let first = {
            let mut map = t.map_with(CpuAccess::ReadWrite).expect("map");
            map.as_mut_slice()[7] = 41;
            map.as_slice().as_ptr()
        };
        let mut one = t.map_with(CpuAccess::ReadWrite).expect("map");
        assert_eq!(one.as_slice().as_ptr(), first);
        let two = t.map_with(CpuAccess::Read).expect("map while mapped");
        assert_ne!(two.as_slice().as_ptr(), first);
        one.as_mut_slice()[7] = 42;
        drop(one);
        assert_eq!(two.as_slice()[7], 42);
        drop(two);
        let three = t.map_with(CpuAccess::Read).expect("map");
        assert_eq!(three.as_slice().as_ptr(), first);
    }

    /// A map over a fd that is not a dma-buf fails on the START sync.
    #[test]
    fn map_of_a_fd_that_is_not_a_dma_buf_fails_on_the_start_sync() {
        let t = DmaTensor::<u8>::from_fd(memfd(4096, |_| 0), &[4096], None).unwrap();
        let before = crate::dmabuf::SYNC_CALLS.with(|c| c.get());
        match t.map_with(CpuAccess::Read) {
            Err(Error::NixError(nix::errno::Errno::ENOTTY)) => {}
            other => panic!("expected NixError(ENOTTY), got {other:?}"),
        }
        let after = crate::dmabuf::SYNC_CALLS.with(|c| c.get());
        assert_eq!(
            (after.0 - before.0, after.1 - before.1),
            (1, 0),
            "a failed START must not be followed by an END"
        );
    }

    #[test]
    #[cfg(not(miri))]
    fn new_with_byte_size_refuses_a_byte_size_below_the_shape() {
        assert!(matches!(
            DmaTensor::<u32>::new_with_byte_size(&[10], 39, None, HeapPolicy::default()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            DmaTensor::<u8>::new_with_byte_size(&[usize::MAX, 2], 1, None, HeapPolicy::default()),
            Err(Error::InvalidArgument(_))
        ));
    }

    /// A buffer larger than the CMA pool is allocated from the system heap.
    #[test]
    #[cfg(not(miri))]
    fn a_buffer_larger_than_the_cma_pool_comes_from_the_system_heap() {
        const NAME: &str = "a_buffer_larger_than_the_cma_pool_comes_from_the_system_heap";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        let heaps = [
            open_cma_heap(&CMA_HEAP_PATHS).is_ok(),
            dma_heap::Heap::new(dma_heap::HeapKind::System).is_ok(),
        ];
        if heaps != [true, true] {
            crate::test_support::report_skip(&format!(
                "{NAME} - needs both the CMA and the system heap (CMA, system: {heaps:?})"
            ));
            return;
        }
        let Some(cma_total) = small_cma_pool(NAME) else {
            return;
        };
        let size = cma_total + (4 << 20);
        let t = DmaTensor::<u8>::new(&[size], None)
            .unwrap_or_else(|e| panic!("{size} B, past the {cma_total} B CMA pool: {e}"));
        assert!(fstat_size(&t.fd) >= size);
        assert_eq!(t.contiguity, crate::Contiguity::NonContiguous);
    }

    /// The CMA pool size from `/proc/meminfo`, when it is between 1 and
    /// 256 MB so a test can allocate past it; otherwise reports a skip.
    fn small_cma_pool(name: &str) -> Option<usize> {
        let cma_total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| {
                m.lines()
                    .find_map(|l| l.strip_prefix("CmaTotal:"))
                    .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<usize>().ok())
            })
            .map_or(0, |kb| kb * 1024);
        if cma_total == 0 || cma_total > 256 << 20 {
            crate::test_support::report_skip(&format!(
                "{name} - CMA pool is {} MB; the test exceeds pools of 1-256 MB",
                cma_total >> 20
            ));
            return None;
        }
        Some(cma_total)
    }

    fn cma_heap_present() -> bool {
        open_cma_heap(&CMA_HEAP_PATHS).is_ok()
    }

    fn names_a_cma_heap(message: &str) -> bool {
        CMA_HEAP_PATHS.iter().any(|path| message.contains(path))
    }

    /// With no node present, the error is `NotFound` and names every path.
    #[test]
    #[cfg(not(miri))]
    fn open_heap_names_every_path_it_tried() {
        let paths = [
            "/dev/dma_heap/no-such-heap-a",
            "/dev/dma_heap/no-such-heap-b",
        ];
        let Err(e) = open_cma_heap(&paths) else {
            panic!("a heap opened");
        };
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
        for path in paths {
            assert!(e.to_string().contains(path), "{path} missing from: {e}");
        }
    }

    /// A node that exists but does not open is passed over for the next.
    #[test]
    #[cfg(not(miri))]
    fn open_heap_tries_the_next_node_after_one_that_does_not_open() {
        let (_, path) = open_cma_heap(&["/dev/null/heap", "/dev/null"]).expect("second node");
        assert_eq!(path, "/dev/null");
    }

    /// When no node opens, the error is that of the node that exists but
    /// does not open, and names every path.
    #[test]
    #[cfg(not(miri))]
    fn open_heap_reports_the_node_that_does_not_open() {
        let paths = ["/dev/null/heap", "/dev/dma_heap/no-such-heap"];
        let Err(e) = open_cma_heap(&paths) else {
            panic!("a heap opened");
        };
        assert_ne!(e.kind(), std::io::ErrorKind::NotFound);
        for path in paths {
            assert!(e.to_string().contains(path), "{path} missing from: {e}");
        }
    }

    const CONTIGUOUS: HeapPolicy = HeapPolicy {
        contiguous: true,
        uncached: false,
    };

    /// The exporter a dma-buf fd reports in `/proc/self/fdinfo` (the heap's
    /// name), or `None` on a kernel that does not report one.
    fn exporter(fd: &OwnedFd) -> Option<String> {
        use std::os::fd::AsRawFd;
        let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", fd.as_raw_fd())).ok()?;
        info.lines()
            .find_map(|l| l.strip_prefix("exp_name:"))
            .map(|n| n.trim().to_owned())
    }

    /// Hardware-only and write-only declarations select the uncached heap;
    /// declarations that read do not.
    #[test]
    fn only_declarations_without_reads_are_uncached() {
        for (access, uncached) in [
            (CpuAccess::None, true),
            (CpuAccess::Write, true),
            (CpuAccess::Read, false),
            (CpuAccess::ReadWrite, false),
        ] {
            assert_eq!(
                HeapPolicy::for_access(access, false),
                HeapPolicy {
                    contiguous: false,
                    uncached
                },
                "{access:?}"
            );
        }
        assert!(HeapPolicy::for_access(CpuAccess::None, true).contiguous);
    }

    /// An uncached request is served from the uncached CMA heap when it can
    /// allocate and from the cached heaps otherwise; a cached request never
    /// comes from the uncached heap.
    #[test]
    #[cfg(not(miri))]
    fn uncached_requests_are_served_and_cached_ones_never_uncached() {
        const NAME: &str = "uncached_requests_are_served_and_cached_ones_never_uncached";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        let uncached = HeapPolicy {
            contiguous: false,
            uncached: true,
        };
        let (fd, contiguity) = heap_allocate(4096, uncached).expect("uncached request");
        match exporter(&fd) {
            Some(name) if name.ends_with("cma-uncached") => {
                assert_eq!(contiguity, crate::Contiguity::Contiguous)
            }
            Some(name) => crate::test_support::report_skip(&format!(
                "{NAME} - the uncached heap did not serve the request ({name}), \
                 so only the fallback ran"
            )),
            None => crate::test_support::report_skip(&format!(
                "{NAME} - the kernel names no dma-buf exporter"
            )),
        }
        let (fd, _) = heap_allocate(4096, HeapPolicy::default()).expect("cached request");
        if let Some(name) = exporter(&fd) {
            assert!(!name.ends_with("-uncached"), "exporter {name}");
        }
    }

    /// Without a usable uncached heap an uncached request falls back to the
    /// cached heaps, keeping the contiguous rule.
    #[test]
    #[cfg(not(miri))]
    fn uncached_requests_fall_back_to_the_cached_heaps() {
        const NAME: &str = "uncached_requests_fall_back_to_the_cached_heaps";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        let missing = ["/dev/dma_heap/no-such-uncached-heap"];
        let uncached = HeapPolicy {
            contiguous: false,
            uncached: true,
        };
        let (fd, _) = heap_allocate_from(4096, uncached, &missing).expect("fallback");
        if let Some(name) = exporter(&fd) {
            assert!(!name.ends_with("-uncached"), "exporter {name}");
        }
        let contiguous = HeapPolicy {
            contiguous: true,
            uncached: true,
        };
        match heap_allocate_from(4096, contiguous, &missing) {
            Ok((fd, contiguity)) => {
                assert!(cma_heap_present(), "contiguous memory without a CMA heap");
                assert_eq!(contiguity, crate::Contiguity::Contiguous);
                if let Some(name) = exporter(&fd) {
                    assert!(
                        CMA_HEAP_PATHS
                            .iter()
                            .any(|p| p.ends_with(&format!("/{name}"))),
                        "exporter {name}"
                    );
                }
            }
            Err(e) => assert!(
                names_a_cma_heap(&e.to_string()),
                "error does not name the CMA heap: {e}"
            ),
        }
    }

    /// A contiguous request never falls back to the system heap: past the
    /// CMA pool it fails with an allocation failure of the requested size.
    #[test]
    #[cfg(not(miri))]
    fn a_contiguous_buffer_larger_than_the_cma_pool_fails() {
        const NAME: &str = "a_contiguous_buffer_larger_than_the_cma_pool_fails";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        if !cma_heap_present() {
            crate::test_support::report_skip(&format!("{NAME} - no CMA heap"));
            return;
        }
        let Some(cma_total) = small_cma_pool(NAME) else {
            return;
        };
        let size = cma_total + (4 << 20);
        match DmaTensor::<u8>::new_with_byte_size(&[size], size, None, CONTIGUOUS) {
            Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, size),
            Err(e) => panic!("expected AllocationFailed, got {e:?}"),
            Ok(_) => panic!("a contiguous buffer past the CMA pool must not be allocated"),
        }
    }

    /// Holds CMA allocations of `chunk` bytes until the heap refuses one with
    /// `ENOMEM`, or `None` after reporting a skip when `limit` buffers did not
    /// exhaust it.
    fn exhaust_cma(name: &str, chunk: usize, limit: usize) -> Option<Vec<OwnedFd>> {
        let (cma, _) = open_cma_heap(&CMA_HEAP_PATHS).expect("CMA heap");
        let mut held = Vec::new();
        while held.len() < limit {
            match cma.allocate(chunk) {
                Ok(fd) => held.push(fd),
                Err(e) if e.raw_os_error() == Some(libc::ENOMEM) => return Some(held),
                Err(e) => panic!("CMA allocation of {chunk} bytes: {e}"),
            }
        }
        crate::test_support::report_skip(&format!(
            "{name} - {limit} CMA buffers of {chunk} bytes did not exhaust the heap"
        ));
        None
    }

    /// A request larger than physical memory is an allocation failure of its
    /// size under every heap policy, and no heap is opened for it.
    #[test]
    #[cfg(not(miri))]
    fn a_request_larger_than_physical_memory_never_opens_a_heap() {
        let size = physical_memory().expect("physical memory") + 4096;
        let _forbid = super::ForbidHeaps::new();
        for contiguous in [false, true] {
            for uncached in [false, true] {
                let policy = HeapPolicy {
                    contiguous,
                    uncached,
                };
                match heap_allocate(size, policy) {
                    Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, size, "{policy:?}"),
                    Err(e) => panic!("{policy:?}: expected AllocationFailed, got {e:?}"),
                    Ok(_) => panic!("{policy:?}: allocated {size} bytes"),
                }
            }
        }
        match DmaTensor::<u8>::new(&[size], None) {
            Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, size),
            Err(e) => panic!("expected AllocationFailed, got {e:?}"),
            Ok(_) => panic!("allocated {size} bytes"),
        }
        match crate::Tensor::<u8>::new(&[1 << 50], None, None) {
            Err(Error::AllocationFailed { bytes }) => assert_eq!(bytes, 1 << 50),
            Err(e) => panic!("expected AllocationFailed, got {e:?}"),
            Ok(_) => panic!("allocated 1 PiB"),
        }
    }

    /// A test's DMA request larger than half the available memory panics
    /// before a heap is opened.
    #[test]
    #[cfg(not(miri))]
    fn a_test_request_past_half_the_available_memory_panics() {
        assert!(
            super::test_hooks::available_memory().is_some(),
            "MemAvailable"
        );
        let size = physical_memory().expect("physical memory");
        let _forbid = super::ForbidHeaps::new();
        let caught = std::panic::catch_unwind(|| heap_allocate(size, HeapPolicy::default()));
        let payload = caught.expect_err("the request must panic");
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(message.contains("more than half"), "{message}");
    }

    #[test]
    #[cfg(not(miri))]
    fn only_a_request_past_physical_memory_is_refused() {
        assert!(check_fits_memory(4096, Some(4096)).is_ok());
        assert!(matches!(
            check_fits_memory(4097, Some(4096)),
            Err(Error::AllocationFailed { bytes: 4097 })
        ));
        assert!(check_fits_memory(usize::MAX, None).is_ok());
    }

    /// A heap's `ENOMEM` is an allocation failure of the requested size; any
    /// other error stays an I/O error.
    #[test]
    #[cfg(not(miri))]
    fn heap_errors_map_enomem_to_allocation_failure() {
        assert!(matches!(
            heap_error(std::io::Error::from_raw_os_error(libc::ENOMEM), 4096),
            Error::AllocationFailed { bytes: 4096 }
        ));
        assert!(matches!(
            heap_error(std::io::Error::from_raw_os_error(libc::EACCES), 4096),
            Error::IoError(e) if e.raw_os_error() == Some(libc::EACCES)
        ));
    }

    /// With the CMA heap exhausted, a DMA tensor comes from the system heap
    /// (or fails with an allocation failure without one), and a contiguous
    /// DMA-BUF image fails with an allocation failure.
    ///
    /// Run alone by `scripts/test-dma-exhaustion.sh`.
    #[test]
    #[cfg(not(miri))]
    #[ignore = "exhausts the CMA heap for every process on the system"]
    fn an_exhausted_cma_heap_falls_through_and_refuses_contiguous_images() {
        use crate::{DType, ImageDesc, PixelFormat, Tensor, TensorMemory};
        const NAME: &str = "an_exhausted_cma_heap_falls_through_and_refuses_contiguous_images";
        const CHUNK: usize = 1 << 20;
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        if !cma_heap_present() {
            crate::test_support::report_skip(&format!("{NAME} - no CMA heap"));
            return;
        }
        let Some(cma_total) = small_cma_pool(NAME) else {
            return;
        };
        let Some(held) = exhaust_cma(NAME, CHUNK, cma_total / CHUNK + 1) else {
            return;
        };

        let explicit = Tensor::<u8>::new(&[CHUNK], Some(TensorMemory::DmaBuf), None);
        let contiguous = Tensor::<u8>::image_desc(
            &ImageDesc::new(512, 512, PixelFormat::Rgba, DType::U8)
                .with_memory(Some(TensorMemory::DmaBuf))
                .with_contiguous(true),
        );
        drop(held);

        if dma_heap::Heap::new(dma_heap::HeapKind::System).is_ok() {
            let explicit = explicit.expect("a DMA tensor with the CMA heap exhausted");
            assert_eq!(explicit.size(), CHUNK);
            assert_eq!(explicit.memory(), TensorMemory::DmaBuf);
            assert_eq!(explicit.contiguity(), crate::Contiguity::NonContiguous);
        } else {
            assert!(
                matches!(explicit, Err(Error::AllocationFailed { .. })),
                "{:?}",
                explicit.map(|t| t.memory())
            );
        }
        match contiguous {
            Err(Error::AllocationFailed { bytes }) => assert!(bytes >= CHUNK, "{bytes} bytes"),
            Err(e) => panic!("expected AllocationFailed, got {e:?}"),
            Ok(_) => panic!("a contiguous image was allocated from an exhausted CMA heap"),
        }
    }

    /// A contiguous request is served by the CMA heap, or fails naming it.
    #[test]
    #[cfg(not(miri))]
    fn a_contiguous_request_comes_from_the_cma_heap_or_fails() {
        const NAME: &str = "a_contiguous_request_comes_from_the_cma_heap_or_fails";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        match DmaTensor::<u8>::new_with_byte_size(&[4096], 4096, None, CONTIGUOUS) {
            Ok(t) => {
                assert!(cma_heap_present(), "contiguous memory without a CMA heap");
                assert_eq!(t.contiguity, crate::Contiguity::Contiguous);
            }
            Err(e) => assert!(
                names_a_cma_heap(&e.to_string()),
                "error does not name the CMA heap: {e}"
            ),
        }
    }

    /// Self-allocated memory reports the heap that served it, a clone keeps
    /// it, and the same buffer imported through its fd is `Unknown`.
    #[test]
    #[cfg(not(miri))]
    fn dma_allocations_report_their_heap_and_imports_are_unknown() {
        const NAME: &str = "dma_allocations_report_their_heap_and_imports_are_unknown";
        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        let t = DmaTensor::<u8>::new(&[4096], None).expect("alloc");
        if cma_heap_present() {
            assert_ne!(t.contiguity, crate::Contiguity::Unknown);
        } else {
            assert_eq!(t.contiguity, crate::Contiguity::NonContiguous);
        }
        assert_eq!(t.try_clone().expect("clone").contiguity, t.contiguity);
        let imported = DmaTensor::<u8>::from_fd(t.clone_fd().expect("clone_fd"), &[4096], None)
            .expect("import");
        assert_eq!(imported.contiguity, crate::Contiguity::Unknown);
    }

    /// The public request: `ImageDesc::with_contiguous` through
    /// `Tensor::image_desc`, and its rejection with non-DMA memory.
    #[test]
    #[cfg(not(miri))]
    fn dma_image_desc_contiguous_request() {
        use crate::{DType, ImageDesc, PixelFormat, Tensor, TensorMemory};
        const NAME: &str = "dma_image_desc_contiguous_request";

        let host = ImageDesc::new(64, 64, PixelFormat::Rgba, DType::U8)
            .with_memory(Some(TensorMemory::Mem))
            .with_contiguous(true);
        assert!(matches!(
            Tensor::<u8>::image_desc(&host),
            Err(Error::InvalidArgument(_))
        ));

        if !crate::test_support::dma_or_skip(NAME) {
            return;
        }
        let desc = ImageDesc::new(64, 64, PixelFormat::Rgba, DType::U8).with_contiguous(true);
        match Tensor::<u8>::image_desc(&desc) {
            Ok(t) => {
                assert!(cma_heap_present(), "contiguous memory without a CMA heap");
                assert_eq!(t.memory(), TensorMemory::DmaBuf);
                assert_eq!(t.contiguity(), crate::Contiguity::Contiguous);
            }
            Err(e) => assert!(names_a_cma_heap(&e.to_string()), "{e}"),
        }
    }

    fn fstat_size(fd: &OwnedFd) -> usize {
        nix::sys::stat::fstat(fd).expect("fstat").st_size as usize
    }

    /// Capacity reports the page-rounded size the kernel allocated, not the
    /// request.
    #[test]
    #[cfg(not(miri))]
    fn heap_allocation_capacity_is_the_fstat_size() {
        if !crate::test_support::dma_or_skip("heap_allocation_capacity_is_the_fstat_size") {
            return;
        }
        let t = DmaTensor::<u8>::new(&[1000], Some("heap")).expect("alloc");
        assert_eq!(t.name(), "heap");
        assert_eq!(t.capacity_bytes(), fstat_size(&t.fd));
        assert!(t.capacity_bytes() >= 1000);

        let padded =
            DmaTensor::<u32>::new_with_byte_size(&[10, 25], 1000, None, HeapPolicy::default())
                .expect("alloc");
        assert_eq!(padded.shape(), &[10, 25]);
        assert_eq!(padded.capacity_bytes(), fstat_size(&padded.fd));
        assert!(padded.capacity_bytes() > 1000, "page rounding");
        assert!(padded.name().starts_with('/'), "generated name");
    }

    /// Every map issues exactly one START and, when the view drops, exactly
    /// one END.
    #[test]
    #[cfg(not(miri))]
    fn a_map_brackets_with_one_start_and_one_end_sync() {
        if !crate::test_support::dma_or_skip("a_map_brackets_with_one_start_and_one_end_sync") {
            return;
        }
        let t = DmaTensor::<u32>::new(&[256], None).expect("alloc");
        let before = crate::dmabuf::SYNC_CALLS.with(|c| c.get());
        {
            let mut m = t.map_with(CpuAccess::ReadWrite).expect("map");
            assert_eq!(m.as_slice().len(), 256);
            m.as_mut_slice()[255] = 0xDEAD_BEEF;
            let mid = crate::dmabuf::SYNC_CALLS.with(|c| c.get());
            assert_eq!((mid.0 - before.0, mid.1 - before.1), (1, 0));
        }
        let after = crate::dmabuf::SYNC_CALLS.with(|c| c.get());
        assert_eq!((after.0 - before.0, after.1 - before.1), (1, 1));

        let wide = t
            .map_with_byte_size(t.capacity_bytes(), CpuAccess::Read)
            .expect("map the whole buffer");
        assert_eq!(wide.as_slice().len(), t.capacity_bytes() / 4);
        assert_eq!(wide.as_slice()[255], 0xDEAD_BEEF);
    }

    #[test]
    fn test_dma_map_with_offset() {
        use crate::{Tensor, TensorMemory, TensorTrait};

        if !crate::test_support::dma_or_skip("test_dma_map_with_offset") {
            return;
        }
        let total_size: usize = 4096 * 4;
        let offset: usize = 4096;
        let data_size: usize = 4096;

        let large_buf = Tensor::<u8>::new(&[total_size], Some(TensorMemory::DmaBuf), None)
            .expect("DMA allocation");

        {
            let mut map = large_buf.map().unwrap();
            map.as_mut_slice().fill(0xAA);
        }

        let fd = large_buf.clone_fd().unwrap();
        let mut offset_tensor = Tensor::<u8>::from_fd(fd, &[data_size], None).unwrap();
        offset_tensor.set_plane_offset(offset);

        let mut map = offset_tensor.map().unwrap();
        let slice = map.as_mut_slice();

        assert_eq!(slice.len(), data_size);
        assert!(
            slice.iter().all(|&b| b == 0xAA),
            "Offset tensor map should see sentinel data at offset"
        );

        slice.fill(0xBB);
        drop(map);

        {
            let map = large_buf.map().unwrap();
            let buf = map.as_slice();
            assert!(
                buf[..offset].iter().all(|&b| b == 0xAA),
                "Data before offset should be unchanged"
            );
            assert!(
                buf[offset..offset + data_size].iter().all(|&b| b == 0xBB),
                "Data at offset should be 0xBB"
            );
        }
    }
}
